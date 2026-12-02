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

"""Robustness tests for generalized batch split (`enable_batch_split`).

Covers padding-aware routing (`token_mask`), selective remat and bf16 in the inhomogeneous engine, which models sow
routed-bias updates, the warnings logged when batch split falls back to the regular scan, and unit tests for
layer-argument splitting, EP SparseCore selection, the quantized combine backward, and the overlap-transform hook.
"""

from __future__ import annotations

import contextlib
import functools
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import linen as nn
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.common.common_types import (
    DECODING_ACTIVE_SEQUENCE_INDICATOR,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_TRAIN,
    ShardMode,
)
from maxtext.configs import pyconfig
from maxtext.layers import batch_split
from maxtext.layers import batch_split_inhomogeneous
from maxtext.layers import fsdp_prefetch
from maxtext.layers import fsdp_prefetch_overlap_transform
from maxtext.layers import moe
from maxtext.layers import quantizations
from maxtext.layers.embeddings import Embed
from maxtext.layers.nnx_decoders import NNXDecoder
from maxtext.utils import max_logging
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
import tests.unit.batch_split_inhomogeneous_test as bsit
import tests.unit.batch_split_test as bst
from tests.utils.test_helpers import get_test_config_path

_HOMOGENEOUS = "homogeneous"
_NESTED = "nested"


def _padded_segment_ids(batch: int, seq_len: int) -> np.ndarray:
  """Segment ids with fully and partially padded rows (0 marks padding).

  Each device holds two consecutive rows and batch split puts the first in microbatch 0 and the second in
  microbatch 1. Rows `4k + 1` are fully padded and rows `4k + 3` partially padded, while microbatch-0 rows are at
  most half padded, so the two microbatches hold different numbers of valid sequences and tokens.

  Args:
    batch: Global batch size.
    seq_len: Sequence length.

  Returns:
    An int32 `(batch, seq_len)` array.
  """
  seg = np.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR, dtype=np.int32)
  for row in range(batch):
    if row % 4 == 1:
      seg[row, :] = 0
    elif row % 4 == 2:
      seg[row, seq_len // 2 :] = 0
    elif row % 4 == 3:
      seg[row, 1:] = 0
  return seg


def _build_decoder_and_inputs(cfg, mesh, segment_ids: np.ndarray | None, force_dropless: bool = False):
  """Builds a sharded NNXDecoder, shared embedding, and token inputs for `cfg`.

  `force_dropless` marks every `RoutedMoE` like the dropless retry program of `moe_dropless_fallback='step'`.
  """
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
  if force_dropless:
    for _, module in nnx.iter_graph(decoder):
      if isinstance(module, moe.RoutedMoE):
        module.force_dropless = True
  if cfg.dropout_rate == 0.0:
    nnx.pop(decoder, nnx.RngState, nnx.RngCount)
  decoder = bst._shard_nnx_module(decoder, mesh)  # pylint: disable=protected-access
  shared_emb = bst._shard_nnx_module(shared_emb, mesh)  # pylint: disable=protected-access

  batch = cfg.global_batch_size_to_train_on
  seq_len = cfg.max_target_length
  ids = jax.random.randint(jax.random.PRNGKey(42), (batch, seq_len), 0, cfg.vocab_size)
  if segment_ids is None:
    seg = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR, dtype=jnp.int32)
  else:
    seg = jnp.asarray(segment_ids, dtype=jnp.int32)
  positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None], (batch, seq_len))
  if cfg.shard_mode == ShardMode.EXPLICIT:
    batch_pspec = sharding.logical_to_mesh_axes(
        ("activation_batch", "activation_length"), mesh, rules=cfg.logical_axis_rules
    )
    data_sharding = jax.sharding.NamedSharding(mesh, batch_pspec)
    ids = jax.device_put(ids, data_sharding)
    seg = jax.device_put(seg, data_sharding)
    positions = jax.device_put(positions, data_sharding)
  return decoder, shared_emb, ids, seg, positions


def _make_loss_fn(cfg, graphdef, state, *, shared_emb, ids, seg, positions):
  """Returns `loss_fn(params) -> (loss, intermediates)` folding sown `moe_lb_loss` into the loss."""

  def loss_fn(p):
    m = nnx.merge(graphdef, p, state, copy=True)
    logits, _, _ = m(
        shared_emb,
        ids,
        positions,
        decoder_segment_ids=seg,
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

  return loss_fn


def _run_loss_and_grads(cfg, segment_ids: np.ndarray | None = None, force_dropless: bool = False):
  """Runs a jitted forward+backward pass on NNXDecoder and returns `(loss, grads, inter_dict)`."""
  mesh = maxtext_utils.get_mesh_from_config(cfg)
  with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
    decoder, shared_emb, ids, seg, positions = _build_decoder_and_inputs(cfg, mesh, segment_ids, force_dropless)
    graphdef, params, state = nnx.split(decoder, nnx.Param, ...)
    loss_fn = _make_loss_fn(cfg, graphdef, state, shared_emb=shared_emb, ids=ids, seg=seg, positions=positions)
    (loss, inter_dict), grads = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(params)
    return np.asarray(loss), grads, inter_dict


def _trace_forward(cfg) -> None:
  """Traces (without compiling) the decoder forward pass, which is where batch split decides to fall back."""
  mesh = maxtext_utils.get_mesh_from_config(cfg)
  with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
    decoder, shared_emb, ids, seg, positions = _build_decoder_and_inputs(cfg, mesh, None)
    graphdef, params, state = nnx.split(decoder, nnx.Param, ...)
    jax.eval_shape(
        _make_loss_fn(cfg, graphdef, state, shared_emb=shared_emb, ids=ids, seg=seg, positions=positions), params
    )


def _aux_values(inter: dict, key: str) -> list[np.ndarray]:
  return [
      np.asarray(v[0] if isinstance(v, tuple) else v)
      for v in bst._find_by_suffix(inter, key)  # pylint: disable=protected-access
  ]


def _make_mixtral_config(**overrides):
  """Builds a tiny Mixtral config for 4+ device (DP=auto, FSDP=2, EP=2) CPU tests."""
  defaults = {
      "model_name": "mixtral-8x22b",
      "decoder_block": "mixtral",
      "override_model_config": True,
      "run_name": "batch_split_robustness_mixtral_test",
      "base_emb_dim": 32,
      "base_mlp_dim": 32,
      "base_moe_mlp_dim": 32,
      "base_num_query_heads": 4,
      "base_num_kv_heads": 2,
      "head_dim": 8,
      "vocab_size": 64,
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "shared_experts": 0,
      "load_balance_loss_weight": 0.05,
      "base_num_decoder_layers": 4,
      "num_decoder_layers": 4,
      "max_target_length": 8,
      "per_device_batch_size": 2.0,
      "ici_data_parallelism": -1,
      "ici_fsdp_parallelism": 2,
      "ici_expert_parallelism": 2,
      "ici_tensor_parallelism": 1,
      "scan_layers": True,
      "param_scan_axis": 1,
      "sparse_matmul": True,
      "use_ring_of_experts": True,
      "use_ragged_sort": False,
      "megablox": False,
      "use_tokamax_gmm": False,
      "capacity_factor": -1,
      "attention": "dot_product",
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "remat_policy": "full",
      "dropout_rate": 0.0,
      "shard_mode": "explicit",
      "prefetch_fsdp_weights": False,
      "prefetch_fsdp_defer_grad_reduce_scatter": False,
      "enable_batch_split": False,
  }
  defaults.update(overrides)
  args = ["", get_test_config_path()]
  for k, v in defaults.items():
    args.append(f"{k}={v}")
  return pyconfig.initialize(args)


def _make_dense_llama_config(**overrides):
  """Builds a tiny dense Llama config (no MoE, so no batch-split adapter)."""
  defaults = {
      "model_name": "llama3.1-8b",
      "decoder_block": "llama2",
      "override_model_config": True,
      "run_name": "batch_split_robustness_dense_test",
      "base_emb_dim": 32,
      "base_mlp_dim": 64,
      "base_num_query_heads": 4,
      "base_num_kv_heads": 2,
      "head_dim": 8,
      "vocab_size": 64,
      "base_num_decoder_layers": 2,
      "num_decoder_layers": 2,
      "max_target_length": 8,
      "per_device_batch_size": 2.0,
      "ici_data_parallelism": -1,
      "ici_fsdp_parallelism": 2,
      "ici_expert_parallelism": 2,
      "ici_tensor_parallelism": 1,
      "scan_layers": True,
      "use_ring_of_experts": True,
      "attention": "dot_product",
      "dtype": "float32",
      "weight_dtype": "float32",
      "dropout_rate": 0.0,
      "shard_mode": "explicit",
      "enable_batch_split": True,
  }
  defaults.update(overrides)
  args = ["", get_test_config_path()]
  for k, v in defaults.items():
    args.append(f"{k}={v}")
  return pyconfig.initialize(args)


class _ParityTestBase(parameterized.TestCase):
  """Shared parity assertion for regular vs batch-split runs."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest(f"Requires at least 4 simulated CPU devices, got {jax.device_count()}")

  def _assert_parity(
      self,
      ref_cfg,
      bs_cfg,
      *,
      engine: str,
      segment_ids: np.ndarray | None = None,
      rtol: float = 2e-4,
      atol: float = 2e-5,
      loss_rtol: float = 1e-5,
      loss_atol: float = 1e-6,
      aux_rtol: float = 1e-5,
      aux_atol: float = 1e-6,
      expect_bias_updates: bool | None = None,
  ):
    """Asserts batch split engages and matches the reference loss, gradients, `moe_lb_loss`, `moe_bias_updates`.

    Args:
      ref_cfg: Reference config (`enable_batch_split=False`).
      bs_cfg: Batch-split config (`enable_batch_split=True`).
      engine: `_HOMOGENEOUS` or `_NESTED`, the batch-split pipeline that must engage exactly once.
      segment_ids: Optional `(batch, seq)` segment ids (0 = padding) fed to both runs.
      rtol: Relative gradient tolerance.
      atol: Absolute gradient tolerance.
      loss_rtol: Relative loss tolerance.
      loss_atol: Absolute loss tolerance.
      aux_rtol: Relative `moe_lb_loss` tolerance.
      aux_atol: Absolute `moe_lb_loss` and `moe_bias_updates` tolerance.
      expect_bias_updates: If set, whether both runs must sow `moe_bias_updates`; defaults to
        `routed_bias and routed_bias_update_rate > 0`.
    """
    ref_loss, ref_grads, ref_inter = _run_loss_and_grads(ref_cfg, segment_ids)
    with (
        mock.patch.object(
            batch_split,
            "_custom_vjp_batch_split_pipeline",
            wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
        ) as homogeneous_spy,
        mock.patch.object(
            batch_split_inhomogeneous,
            "_custom_vjp_nested_batch_split",
            wraps=batch_split_inhomogeneous._custom_vjp_nested_batch_split,  # pylint: disable=protected-access
        ) as nested_spy,
    ):
      bs_loss, bs_grads, bs_inter = _run_loss_and_grads(bs_cfg, segment_ids)

    used_spy, other_spy = (homogeneous_spy, nested_spy) if engine == _HOMOGENEOUS else (nested_spy, homogeneous_spy)
    self.assertEqual(used_spy.call_count, 1, f"The {engine} batch-split pipeline did not engage.")
    self.assertEqual(other_spy.call_count, 0)

    np.testing.assert_allclose(bs_loss, ref_loss, rtol=loss_rtol, atol=loss_atol)
    ref_items, ref_def = jax.tree_util.tree_flatten_with_path(ref_grads)
    bs_items, bs_def = jax.tree_util.tree_flatten_with_path(bs_grads)
    self.assertEqual(ref_def, bs_def)
    for (p, r), (_, b) in zip(ref_items, bs_items):
      self.assertEqual(r.shape, b.shape, f"Grad shape mismatch at {jax.tree_util.keystr(p)}")
      np.testing.assert_allclose(
          np.asarray(b, dtype=np.float32),
          np.asarray(r, dtype=np.float32),
          rtol=rtol,
          atol=atol,
          err_msg=f"Grad mismatch at {jax.tree_util.keystr(p)} (shape={r.shape})",
      )

    if bs_cfg.load_balance_loss_weight > 0.0:
      ref_lbs, bs_lbs = _aux_values(ref_inter, "moe_lb_loss"), _aux_values(bs_inter, "moe_lb_loss")
      self.assertNotEmpty(bs_lbs)
      self.assertEqual(len(ref_lbs), len(bs_lbs))
      for r, b in zip(ref_lbs, bs_lbs):
        self.assertEqual(r.shape, b.shape)
        np.testing.assert_allclose(b, r, rtol=aux_rtol, atol=aux_atol, err_msg="moe_lb_loss mismatch")

    if expect_bias_updates is None:
      expect_bias_updates = bool(bs_cfg.routed_bias) and bs_cfg.routed_bias_update_rate > 0.0
    ref_bu, bs_bu = _aux_values(ref_inter, "moe_bias_updates"), _aux_values(bs_inter, "moe_bias_updates")
    if expect_bias_updates:
      self.assertNotEmpty(bs_bu)
      self.assertEqual(len(ref_bu), len(bs_bu))
      for r, b in zip(ref_bu, bs_bu):
        self.assertEqual(r.shape, b.shape)
        np.testing.assert_allclose(b, r, rtol=0.0, atol=aux_atol, err_msg="moe_bias_updates mismatch")
    else:
      self.assertEmpty(ref_bu, "The regular path unexpectedly sowed moe_bias_updates.")
      self.assertEmpty(bs_bu, "Batch split sowed moe_bias_updates although the regular path does not.")
    return ref_inter, bs_inter


class BatchSplitTokenMaskParityTest(_ParityTestBase):
  """`moe_exclude_padding_from_routing` parity with unequal valid tokens and sequences per microbatch."""

  @parameterized.named_parameters(
      ("switch_topk_before_ep_all_gather", "softmax", False, True),
      ("switch_topk_after_ep_all_gather", "softmax", False, False),
      ("megatron_sigmoid", "sigmoid", True, True),
  )
  def test_deepseek3_padding_lb_loss_and_bias_updates(self, score_func, megatron, topk_before_ep_all_gather):
    common = {
        "num_moe_layers": 3,
        "shard_mode": "explicit",
        "moe_exclude_padding_from_routing": True,
        "load_balance_loss_weight": 0.05,
        "routed_score_func": score_func,
        "moe_use_megatron_seq_aux_loss": megatron,
        "moe_topk_before_ep_all_gather": topk_before_ep_all_gather,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
    }
    ref_cfg = bst._make_dsv3_config(enable_batch_split=False, **common)  # pylint: disable=protected-access
    bs_cfg = bst._make_dsv3_config(enable_batch_split=True, **common)  # pylint: disable=protected-access
    seg = _padded_segment_ids(ref_cfg.global_batch_size_to_train_on, ref_cfg.max_target_length)
    self._assert_parity(ref_cfg, bs_cfg, engine=_HOMOGENEOUS, segment_ids=seg)

  def test_gemma4_padding_lb_loss(self):
    common = {
        "num_blocks": 1,
        "shard_mode": "explicit",
        "moe_exclude_padding_from_routing": True,
        "load_balance_loss_weight": 0.05,
        "moe_topk_before_ep_all_gather": True,
    }
    ref_cfg = bsit._make_gemma4_config(enable_batch_split=False, **common)  # pylint: disable=protected-access
    bs_cfg = bsit._make_gemma4_config(enable_batch_split=True, **common)  # pylint: disable=protected-access
    seg = _padded_segment_ids(ref_cfg.global_batch_size_to_train_on, ref_cfg.max_target_length)
    self._assert_parity(ref_cfg, bs_cfg, engine=_NESTED, segment_ids=seg)


_CUSTOM_REMAT = {
    "decoder_layer_input": "device",
    "context": "device",
    "out_proj": "device",
    "query_proj": "device",
    "mlpwi_0": "device",
    "mlpwo": "device",
    "moe_routing_maps": "device",
}


class BatchSplitInhomogeneousRobustnessTest(_ParityTestBase):
  """Selective remat, bf16 and routed-bias sow rules in the nested (inhomogeneous) engine."""

  @parameterized.named_parameters(
      ("qwen3_5_minimal_with_context", "qwen3_5", "minimal_with_context"),
      ("qwen3_5_custom", "qwen3_5", "custom"),
      ("gemma4_minimal_with_context", "gemma4", "minimal_with_context"),
      ("gemma4_custom", "gemma4", "custom"),
  )
  def test_selective_remat_parity(self, model: str, remat_policy: str):
    common = {"shard_mode": "explicit", "remat_policy": remat_policy, "load_balance_loss_weight": 0.01}
    if remat_policy == "custom":
      common |= _CUSTOM_REMAT
    if model == "qwen3_5":
      make = bsit._make_qwen_hybrid_config  # pylint: disable=protected-access
      extra = {"num_blocks": 2, "cycle": 4}
      if remat_policy == "custom":
        extra["gdn"] = "device"
    else:
      make = bsit._make_gemma4_config  # pylint: disable=protected-access
      extra = {"num_blocks": 1, "moe_topk_before_ep_all_gather": True}
    ref_cfg = make(enable_batch_split=False, prefetch_fsdp_weights=False, **extra, **common)
    bs_cfg = make(
        enable_batch_split=True,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        **extra,
        **common,
    )
    self._assert_parity(ref_cfg, bs_cfg, engine=_NESTED)

  def test_qwen3_5_bf16_float32_weight_sum(self):
    # pdbs=4 keeps the per-device microbatch batch at 2. With a microbatch batch of 1, the regular GDN chunked kernel
    # compiles a different bf16 reduction than at batch >= 2, and the tiny GDN amplifies that 1-ulp gap. Batch split
    # matches the unsplit model run on the same half-batches bitwise, so this is not a batch-split difference.
    common = {
        "num_blocks": 2,
        "cycle": 4,
        "dtype": "bfloat16",
        "float32_weight_sum": True,
        "per_device_batch_size": 4.0,
        "shard_mode": "explicit",
        "load_balance_loss_weight": 0.01,
    }
    ref_cfg = bsit._make_qwen_hybrid_config(enable_batch_split=False, **common)  # pylint: disable=protected-access
    bs_cfg = bsit._make_qwen_hybrid_config(enable_batch_split=True, **common)  # pylint: disable=protected-access
    # bf16 weight gradients are summed per microbatch, so only the backward reduction order differs.
    self._assert_parity(ref_cfg, bs_cfg, engine=_NESTED, rtol=2e-2, atol=2e-2, loss_rtol=0.0, loss_atol=0.0)

  def test_gemma4_bf16_parity(self):
    common = {"num_blocks": 1, "dtype": "bfloat16", "shard_mode": "explicit", "load_balance_loss_weight": 0.01}
    self._assert_parity(
        bsit._make_gemma4_config(enable_batch_split=False, **common),  # pylint: disable=protected-access
        bsit._make_gemma4_config(enable_batch_split=True, **common),  # pylint: disable=protected-access
        engine=_NESTED,
        rtol=1e-2,
        atol=1e-3,
        aux_rtol=1e-3,
        aux_atol=1e-4,
    )


class BatchSplitBiasUpdateSowTest(_ParityTestBase):
  """Batch split sows `moe_bias_updates` only for models whose regular path sows them."""

  def test_only_models_whose_regular_path_sows_opt_in(self):
    # Automatic boundary tracing records `moe_bias_updates` only for layers whose regular path actually sows them.
    # Verify Mixtral (which ignores routed bias updates on its regular path) does not sow them under batch split.
    common = {
        "shard_mode": "explicit",
        "load_balance_loss_weight": 0.05,
    }
    self._assert_parity(
        _make_mixtral_config(enable_batch_split=False, **common),
        _make_mixtral_config(enable_batch_split=True, **common),
        engine=_HOMOGENEOUS,
        expect_bias_updates=False,
    )

  def test_routed_bias_updates_rejected_for_mixtral(self):
    with self.assertRaisesRegex(ValueError, "Loss-free load balancing"):
      _make_mixtral_config(enable_batch_split=True, routed_bias=True, routed_bias_update_rate=0.01)

  def test_deepseek3_sows_bias_updates(self):
    common = {"num_moe_layers": 2, "shard_mode": "explicit", "routed_bias": True, "routed_bias_update_rate": 0.01}
    self._assert_parity(
        bst._make_dsv3_config(enable_batch_split=False, **common),  # pylint: disable=protected-access
        bst._make_dsv3_config(enable_batch_split=True, **common),  # pylint: disable=protected-access
        engine=_HOMOGENEOUS,
        expect_bias_updates=True,
    )


class BatchSplitFallbackWarningTest(parameterized.TestCase):
  """Falling back to the regular scan logs a warning that names the reason."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest(f"Requires at least 4 simulated CPU devices, got {jax.device_count()}")

  def _fallback_warnings(self, cfg) -> list[str]:
    """Traces `cfg` and returns the batch-split fallback warnings; asserts batch split never engaged."""
    with (
        mock.patch.object(batch_split, "_FALLBACK_WARNED", set()),
        mock.patch.object(max_logging, "warning") as warning,
        mock.patch.object(
            batch_split,
            "_custom_vjp_batch_split_pipeline",
            wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
        ) as homogeneous_spy,
        mock.patch.object(
            batch_split_inhomogeneous,
            "_custom_vjp_nested_batch_split",
            wraps=batch_split_inhomogeneous._custom_vjp_nested_batch_split,  # pylint: disable=protected-access
        ) as nested_spy,
    ):
      _trace_forward(cfg)
    self.assertEqual(homogeneous_spy.call_count + nested_spy.call_count, 0)
    msgs = [str(c.args[0]) for c in warning.call_args_list if c.args]
    return [m for m in msgs if m.startswith("enable_batch_split=True: not batch-splitting")]

  def _assert_warns(self, cfg, *expected_substrings: str):
    """Asserts one fallback warning contains all `expected_substrings`."""
    msgs = self._fallback_warnings(cfg)
    self.assertTrue(
        any(all(e in m for e in expected_substrings) for m in msgs),
        f"No fallback warning mentions all of {expected_substrings}: {msgs}",
    )

  def test_dense_model_warns_no_routed_moe(self):
    self._assert_warns(_make_dense_llama_config(), "has no RoutedMoE call (dense layer)")

  def test_per_device_batch_size_one_warns_odd_local_batch(self):
    cfg = bst._make_dsv3_config(  # pylint: disable=protected-access
        num_moe_layers=2, enable_batch_split=True, per_device_batch_size=1.0
    )
    self._assert_warns(cfg, "DeepSeekMoELayer", "the per-device batch 1 is not even and >= 2")

  def test_dropout_warns_and_unsupported_reasons_names_it(self):
    cfg = bst._make_dsv3_config(  # pylint: disable=protected-access
        num_moe_layers=2, enable_batch_split=True, dropout_rate=0.1
    )
    reasons_by_layer = {}
    real_unsupported_reasons = batch_split.unsupported_reasons

    def _record(layers, config=None):
      reasons = real_unsupported_reasons(layers, config)
      reasons_by_layer[type(layers).__name__] = reasons
      return reasons

    with mock.patch.object(batch_split, "unsupported_reasons", side_effect=_record):
      self._assert_warns(cfg, "DeepSeekMoELayer requires dropout_rate=0")
    self.assertIn("DeepSeekMoELayer requires dropout_rate=0", reasons_by_layer["DeepSeekMoELayer"])

  def test_dropless_fallback_layer_warns(self):
    cfg = bst._make_dsv3_config(  # pylint: disable=protected-access
        num_moe_layers=2,
        enable_batch_split=True,
        dtype="bfloat16",
        use_ragged_sort=True,
        ragged_buffer_factor=1.0,
        moe_dropless_fallback="layer",
    )
    self._assert_warns(cfg, "DeepSeekMoELayer requires moe_dropless_fallback!='layer'")

  def test_supported_moe_stack_does_not_warn(self):
    cfg = bst._make_dsv3_config(num_moe_layers=2, enable_batch_split=True)  # pylint: disable=protected-access
    with (
        mock.patch.object(batch_split, "_FALLBACK_WARNED", set()),
        mock.patch.object(max_logging, "warning") as warning,
    ):
      _trace_forward(cfg)
    msgs = [str(c.args[0]) for c in warning.call_args_list if c.args]
    # Only the dense first layer (no adapter) may fall back; the MoE stack must batch-split.
    self.assertEmpty([m for m in msgs if "not batch-splitting DeepSeekMoELayer" in m])


_NUM_DEVICES = 4
_GLOBAL_BATCH = 8
_SEQ = 3
_RULES = (
    ("activation_batch", "data"),
    ("activation_length", None),
    ("activation_embed", None),
)


def _make_1d_mesh(axis_name: str) -> jax.sharding.Mesh:
  return jax.make_mesh(
      (_NUM_DEVICES,),
      (axis_name,),
      axis_types=(jax.sharding.AxisType.Auto,),
      devices=jax.devices()[:_NUM_DEVICES],
  )


class _DummyLayer:
  """Stand-in decoder layer whose `__call__` signature drives the batch-major name matching."""

  def __call__(self, inputs, decoder_segment_ids, decoder_positions, *, extra=None):
    del inputs, decoder_segment_ids, decoder_positions, extra


class SplitMicrobatchLayerArgsTest(parameterized.TestCase):
  """`batch_split.split_microbatch_layer_args` classifies and splits decoder layer call arguments."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < _NUM_DEVICES:
      self.skipTest(f"needs >= {_NUM_DEVICES} devices")
    self.mesh = _make_1d_mesh("data")
    self.config = types.SimpleNamespace(shard_mode=ShardMode.AUTO, logical_axis_rules=_RULES)
    self.batch_sharding = NamedSharding(self.mesh, P("data"))
    self.x_in = jax.device_put(jnp.zeros((_GLOBAL_BATCH, _SEQ, 2), jnp.float32), self.batch_sharding)

  def _batch_major_int(self, offset: int = 0) -> jax.Array:
    arr = jnp.arange(_GLOBAL_BATCH * _SEQ, dtype=jnp.int32).reshape(_GLOBAL_BATCH, _SEQ) + offset
    return jax.device_put(arr, self.batch_sharding)

  def _split(self, args, kwargs):
    with nn_partitioning.axis_rules(_RULES):
      return batch_split.split_microbatch_layer_args(
          _DummyLayer, self.x_in, args, kwargs, self.mesh, self.config, check_vma=False
      )

  def test_unknown_batch_major_kwarg_raises(self):
    seg = self._batch_major_int()
    with self.assertRaisesRegex(NotImplementedError, "'extra'.*not a known batch-major argument"):
      self._split((seg, seg), {"extra": self._batch_major_int()})

  def test_unnamed_extra_positional_batch_major_raises(self):
    seg = self._batch_major_int()
    with self.assertRaisesRegex(NotImplementedError, "not a known batch-major argument"):
      self._split((seg, seg, self._batch_major_int()), {})

  def test_float_known_batch_major_arg_raises(self):
    seg_f = self._batch_major_int().astype(jnp.float32)
    pos = self._batch_major_int()
    with self.assertRaisesRegex(NotImplementedError, "floating-point per-microbatch"):
      self._split((seg_f, pos), {})

  def test_float_non_batch_major_arg_raises(self):
    # A float table passed whole to both microbatches would also get a zero gradient, so it is rejected too.
    seg = self._batch_major_int()
    with self.assertRaisesRegex(NotImplementedError, "floating-point per-microbatch"):
      self._split((seg, seg), {"extra": jnp.ones((5,), jnp.float32)})

  def test_check_microbatch_leaves_nondifferentiable(self):
    batch_split._check_microbatch_leaves_nondifferentiable(  # pylint: disable=protected-access
        [jnp.zeros((2, 3), jnp.int32), jnp.zeros((0,), jnp.float32), jnp.zeros((2,), jnp.bool_), "static", 3]
    )
    with self.assertRaises(NotImplementedError):
      batch_split._check_microbatch_leaves_nondifferentiable([jnp.zeros((2, 3), jnp.bfloat16)])  # pylint: disable=protected-access

  def test_known_int_batch_major_args_split_per_shard(self):
    seg = self._batch_major_int()
    pos = self._batch_major_int(offset=100)
    args_leaves, _, kwargs_leaves, _, args_split, kwargs_split = self._split((seg,), {"decoder_positions": pos})
    self.assertLen(args_leaves, 1)
    self.assertLen(kwargs_leaves, 2)  # The kwarg key string and its array.
    local = _GLOBAL_BATCH // _NUM_DEVICES
    half = local // 2
    rows = np.arange(_GLOBAL_BATCH).reshape(_NUM_DEVICES, local)
    mb0_rows, mb1_rows = rows[:, :half].reshape(-1), rows[:, half:].reshape(-1)
    for (mb0, mb1, static), full in ((args_split, seg), (kwargs_split, pos)):
      l0, l1 = mb0[-1], mb1[-1]
      self.assertEqual(l0.shape, (_GLOBAL_BATCH // 2, _SEQ))
      self.assertEqual(l1.shape, (_GLOBAL_BATCH // 2, _SEQ))
      self.assertEqual(l0.dtype, jnp.int32)
      np.testing.assert_array_equal(np.asarray(l0), np.asarray(full)[mb0_rows])
      np.testing.assert_array_equal(np.asarray(l1), np.asarray(full)[mb1_rows])
      self.assertIsNone(static[-1])
      self.assertEqual(l0.sharding.spec[0], "data")

  def test_non_batch_major_arrays_passed_whole(self):
    seg = self._batch_major_int()
    table = jnp.arange(_GLOBAL_BATCH + 1, dtype=jnp.int32)
    scalar = jnp.asarray(7, jnp.int32)
    _, _, _, _, args_split, kwargs_split = self._split((seg, scalar), {"extra": table})
    mb0, mb1, static = args_split
    self.assertIs(mb0[1], scalar)
    self.assertIs(mb1[1], scalar)
    self.assertIsNone(static[1])
    mb0, mb1, static = kwargs_split
    self.assertIs(mb0[1], table)
    self.assertIs(mb1[1], table)
    self.assertIsNone(static[1])

  def test_non_arrays_are_static(self):
    seg = self._batch_major_int()
    args_leaves, args_treedef, kwargs_leaves, kwargs_treedef, args_split, kwargs_split = self._split(
        (seg, 3), {"extra": "foo"}
    )
    mb0, mb1, static = args_split
    self.assertEqual(static[1], 3)
    self.assertEqual(mb0[1].shape, (0,))
    self.assertEqual(mb1[1].shape, (0,))
    mb0, mb1, static = kwargs_split
    self.assertEqual(static, ["extra", "foo"])
    for leaf in mb0 + mb1:
      self.assertEqual(leaf.shape, (0,))
    self.assertEqual(jax.tree_util.tree_unflatten(args_treedef, args_leaves)[1], 3)
    self.assertEqual(dict(jax.tree_util.tree_unflatten(kwargs_treedef, kwargs_leaves)), {"extra": "foo"})


def _fake_mesh(device_kind: str):
  return types.SimpleNamespace(devices=np.array([types.SimpleNamespace(device_kind=device_kind)], dtype=object))


class BatchSplitEpSparseCoreIdTest(parameterized.TestCase):
  """`moe.batch_split_ep_sparse_core_id` picks the SparseCore not used by FSDP prefetch."""

  @parameterized.named_parameters(
      ("auto", -1, 0),
      ("explicit_sc0", 0, 0),
      ("explicit_sc1", 1, 1),
  )
  def test_tpu7x(self, requested, expected):
    cfg = types.SimpleNamespace(batch_split_ep_sparse_core_id=requested, prefetch_fsdp_weights=False)
    with mock.patch.object(moe, "_BATCH_SPLIT_SC_WARNED", set()), mock.patch.object(moe.max_logging, "warning") as warn:
      self.assertEqual(moe.batch_split_ep_sparse_core_id(cfg, _fake_mesh("TPU7x")), expected)
    warn.assert_not_called()

  def test_default_when_unset_is_auto(self):
    self.assertEqual(moe.batch_split_ep_sparse_core_id(types.SimpleNamespace(), _fake_mesh("TPU7x")), 0)

  def test_same_core_as_fsdp_prefetch_warns_once(self):
    cfg = types.SimpleNamespace(batch_split_ep_sparse_core_id=1, prefetch_fsdp_weights=True)
    with mock.patch.object(moe, "_BATCH_SPLIT_SC_WARNED", set()), mock.patch.object(moe.max_logging, "warning") as warn:
      self.assertEqual(moe.batch_split_ep_sparse_core_id(cfg, _fake_mesh("TPU7x")), 1)
      self.assertEqual(moe.batch_split_ep_sparse_core_id(cfg, _fake_mesh("TPU7x")), 1)
    warn.assert_called_once()
    self.assertIn("batch_split_ep_sparse_core_id=1", warn.call_args.args[0])

  def test_other_core_with_fsdp_prefetch_does_not_warn(self):
    cfg = types.SimpleNamespace(batch_split_ep_sparse_core_id=0, prefetch_fsdp_weights=True)
    with mock.patch.object(moe, "_BATCH_SPLIT_SC_WARNED", set()), mock.patch.object(moe.max_logging, "warning") as warn:
      self.assertEqual(moe.batch_split_ep_sparse_core_id(cfg, _fake_mesh("TPU7x")), 0)
    warn.assert_not_called()

  @parameterized.product(
      device_kind=("TPU v6 lite", "TPU v5 lite", "cpu"),
      requested=(-1, 0, 1),
  )
  def test_single_sparse_core_chips_never_pin(self, device_kind, requested):
    cfg = types.SimpleNamespace(batch_split_ep_sparse_core_id=requested, prefetch_fsdp_weights=True)
    with mock.patch.object(moe, "_BATCH_SPLIT_SC_WARNED", set()), mock.patch.object(moe.max_logging, "warning") as warn:
      self.assertIsNone(moe.batch_split_ep_sparse_core_id(cfg, _fake_mesh(device_kind)))
    warn.assert_not_called()


class EpCombineBwdAllGatherScTest(parameterized.TestCase):
  """`moe._ep_combine_bwd_all_gather_sc` matches the unsplit combine backward (`_all_gather_quantized_payload`)."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < _NUM_DEVICES:
      self.skipTest(f"needs >= {_NUM_DEVICES} devices")
    self.mesh = _make_1d_mesh("x")

  def _run(self, fn, g):
    sharded = jax.device_put(g, NamedSharding(self.mesh, P("x")))
    return jax.jit(jax.shard_map(fn, mesh=self.mesh, in_specs=P("x"), out_specs=P("x")))(sharded)

  def _g(self, local_shape, dtype):
    shape = (local_shape[0] * _NUM_DEVICES,) + tuple(local_shape[1:])
    g = jax.random.normal(jax.random.key(0), shape, jnp.float32) * 3.0
    return g.astype(dtype)

  @parameterized.product(
      method=("rowwise", "rowwise@e4m3", "fixed,4.0", "fixed,4.0@e4m3"),
      local_shape=((2, 4, 8), (2, 4, 2, 8)),
      dtype=(jnp.float32, jnp.bfloat16),
  )
  def test_matches_unsplit_quantized_all_gather(self, method, local_shape, dtype):
    g = self._g(local_shape, dtype)

    def split_fn(x):
      return moe._ep_combine_bwd_all_gather_sc(  # pylint: disable=protected-access
          x, "x", mesh=self.mesh, core_id=None, scatter_dimension=0, tiled=True, bwd_method=method
      )

    def unsplit_fn(x):
      return moe._all_gather_quantized_payload(  # pylint: disable=protected-access
          x, "x", axis=0, tiled=True, method=method, num_feature_axes=x.ndim - 2
      )

    got = self._run(split_fn, g)
    want = self._run(unsplit_fn, g)
    self.assertEqual(got.dtype, dtype)
    self.assertEqual(got.shape, (g.shape[0] * _NUM_DEVICES,) + g.shape[1:])
    np.testing.assert_array_equal(np.asarray(got.astype(jnp.float32)), np.asarray(want.astype(jnp.float32)))

  @parameterized.product(
      method=("rowwise", "rowwise@e4m3", "rowwise@e5m2", "fixed,4.0", "fixed,4.0@e4m3"),
      local_shape=((2, 4, 8), (2, 4, 2, 8)),
  )
  def test_defer_dequant_qvalue_dtype_follows_suffix(self, method, local_shape):
    g = self._g(local_shape, jnp.float32)
    expected_qtype = jnp.float8_e4m3fn if method.endswith("@e4m3") else jnp.float8_e5m2
    seen = []

    def deferred_fn(x):
      qvals, scale = moe._ep_combine_bwd_all_gather_sc(  # pylint: disable=protected-access
          x, "x", mesh=self.mesh, core_id=None, bwd_method=method, defer_dequant=True
      )
      seen.append((qvals.dtype, qvals.shape, scale.dtype, scale.ndim))
      return (qvals.astype(jnp.float32) * scale).astype(x.dtype)

    def eager_fn(x):
      return moe._ep_combine_bwd_all_gather_sc(  # pylint: disable=protected-access
          x, "x", mesh=self.mesh, core_id=None, bwd_method=method
      )

    got = self._run(deferred_fn, g)
    self.assertLen(seen, 1)
    qdtype, qshape, scale_dtype, scale_ndim = seen[0]
    self.assertEqual(qdtype, jnp.dtype(expected_qtype))
    self.assertEqual(qshape, (local_shape[0] * _NUM_DEVICES,) + tuple(local_shape[1:]))
    self.assertEqual(scale_dtype, jnp.float32)
    self.assertEqual(scale_ndim, 0 if method.startswith("fixed") else len(local_shape))
    np.testing.assert_array_equal(np.asarray(got), np.asarray(self._run(eager_fn, g)))

  def test_empty_method_is_plain_all_gather(self):
    g = self._g((2, 4, 8), jnp.bfloat16)
    got = self._run(
        functools.partial(
            moe._ep_combine_bwd_all_gather_sc, axis_name="x", mesh=self.mesh, core_id=None, bwd_method=""  # pylint: disable=protected-access
        ),
        g,
    )
    want = self._run(lambda x: jax.lax.all_gather(x, "x", axis=0, tiled=True), g)
    self.assertEqual(got.dtype, jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(got.astype(jnp.float32)), np.asarray(want.astype(jnp.float32)))
    np.testing.assert_array_equal(np.asarray(got[: g.shape[0]].astype(jnp.float32)), np.asarray(g.astype(jnp.float32)))


class OverlapTransformRegistrationTest(parameterized.TestCase):
  """The registered post-scheduler hook dispatches on the HLO markers."""

  def _callback_and_transform(self, stack):
    jex = stack.enter_context(mock.patch.object(fsdp_prefetch_overlap_transform, "jex_xla"))
    transform = stack.enter_context(
        mock.patch.object(fsdp_prefetch_overlap_transform, "fsdp_prefetch_overlap_transform", return_value=b"out")
    )
    fsdp_prefetch_overlap_transform.register_transform()
    jex.clear_hlo_module_transformation.assert_called_once()
    jex.register_hlo_module_transformation.assert_called_once()
    callback = jex.register_hlo_module_transformation.call_args.args[0]
    return callback, transform

  def _run(self, serialized_hlo: bytes):
    with contextlib.ExitStack() as stack:
      callback, transform = self._callback_and_transform(stack)
      return callback(serialized_hlo), transform

  def test_no_marker_returns_none(self):
    out, transform = self._run(b"HloModule jit_train_step, entry_computation_layout={}")
    self.assertIsNone(out)
    transform.assert_not_called()

  def test_fsdp_prefetch_only_is_legacy_mode(self):
    out, transform = self._run(b"...fsdp_prefetch...")
    self.assertEqual(out, b"out")
    transform.assert_called_once_with(b"...fsdp_prefetch...")

  def test_bare_batch_split_name_without_engine_marker_returns_none(self):
    out, transform = self._run(b"...batch_split...")
    self.assertIsNone(out)
    transform.assert_not_called()

  def test_fsdp_prefetch_and_bare_batch_split_is_legacy_mode(self):
    out, transform = self._run(b"fsdp_prefetch batch_split")
    self.assertEqual(out, b"out")
    transform.assert_called_once_with(b"fsdp_prefetch batch_split")

  def test_engine_marker_uses_compute_epochs(self):
    hlo = b"op_name=" + fsdp_prefetch_overlap_transform.BATCH_SPLIT_HLO_MARKER.encode() + b"/batch_split_fwd_layer"
    out, transform = self._run(hlo)
    self.assertEqual(out, b"out")
    transform.assert_called_once_with(hlo, use_compute_epochs=True, skip_unschedulable=True)

  def test_engine_marker_with_fsdp_prefetch_uses_compute_epochs(self):
    hlo = b"fsdp_prefetch " + fsdp_prefetch_overlap_transform.BATCH_SPLIT_HLO_MARKER.encode()
    out, transform = self._run(hlo)
    self.assertEqual(out, b"out")
    transform.assert_called_once_with(hlo, use_compute_epochs=True, skip_unschedulable=True)

  def _single_computation_module(self):
    """Returns a mock `(module, schedule)` with one entry computation holding one instruction."""
    inst = mock.MagicMock()
    inst.name = "p0"
    schedule = mock.MagicMock()
    schedule.sequence.return_value = [inst]
    entry = mock.MagicMock()
    entry.name = "main.1"
    module = mock.MagicMock()
    module.name = "test_mod"
    module.schedule.return_value = schedule
    module.to_string.return_value = "ENTRY %main.1 () -> ()"
    module.make_nonfusion_computations.return_value = [entry]
    module.computations.return_value = [entry]
    return module, schedule

  @parameterized.parameters(True, False)
  def test_transform_module_skip_unschedulable(self, skip_unschedulable: bool):
    """An unschedulable computation keeps XLA's schedule only with `skip_unschedulable`; otherwise it raises."""
    module, schedule = self._single_computation_module()
    with (
        mock.patch.object(fsdp_prefetch_overlap_transform, "_while_and_async_body_names", return_value=(set(), set())),
        mock.patch.object(fsdp_prefetch_overlap_transform, "_build_graph", return_value=mock.MagicMock()),
        mock.patch.object(
            fsdp_prefetch_overlap_transform,
            "reschedule",
            side_effect=fsdp_prefetch_overlap_transform.ScheduleTransformError("cannot move back to its queue cap"),
        ),
        mock.patch.object(max_logging, "warning") as warning,
    ):
      if skip_unschedulable:
        rewritten = fsdp_prefetch_overlap_transform.transform_module(
            module, use_compute_epochs=True, skip_unschedulable=True
        )
        self.assertEqual(rewritten, [])
        schedule.set_sequence.assert_not_called()
        warning.assert_called_once()
        self.assertIn("main.1", warning.call_args.args[0])
      else:
        with self.assertRaisesRegex(fsdp_prefetch_overlap_transform.ScheduleTransformError, "queue cap"):
          fsdp_prefetch_overlap_transform.transform_module(module, use_compute_epochs=True, skip_unschedulable=False)

  def test_transform_module_rewrites_schedulable_computation(self):
    module, schedule = self._single_computation_module()
    with (
        mock.patch.object(fsdp_prefetch_overlap_transform, "_while_and_async_body_names", return_value=(set(), set())),
        mock.patch.object(fsdp_prefetch_overlap_transform, "_build_graph", return_value=mock.MagicMock()),
        mock.patch.object(fsdp_prefetch_overlap_transform, "reschedule", return_value=("p0",)),
        mock.patch.object(fsdp_prefetch_overlap_transform, "validate_order"),
    ):
      rewritten = fsdp_prefetch_overlap_transform.transform_module(
          module, use_compute_epochs=True, skip_unschedulable=True
      )
    self.assertEqual(rewritten, ["main.1"])
    schedule.set_sequence.assert_called_once()

  def test_marker_constant_is_shared(self):
    self.assertEqual(batch_split.BATCH_SPLIT_HLO_MARKER, fsdp_prefetch_overlap_transform.BATCH_SPLIT_HLO_MARKER)
    self.assertNotIn(b"fsdp_prefetch", fsdp_prefetch_overlap_transform.BATCH_SPLIT_HLO_MARKER.encode())


def _fake_ep_mesh(dcn_axis: str | None, device_kind: str = "TPU7x"):
  """A 2x2 ("data", "expert") fake mesh whose devices change `slice_index` along `dcn_axis` (None: one slice)."""
  axes = ("data", "expert")
  devices = np.empty((2, 2), dtype=object)
  for i in range(2):
    for j in range(2):
      slice_index = {"data": i, "expert": j, None: 0}[dcn_axis]
      devices[i, j] = types.SimpleNamespace(slice_index=slice_index, device_kind=device_kind)
  return types.SimpleNamespace(axis_names=axes, devices=devices, shape={"data": 2, "expert": 2})


class BatchSplitEpCoreIdDcnTest(parameterized.TestCase):
  """`RoutedMoE._batch_split_ep_core_id` leaves EP collectives unpinned when an EP axis spans slices (DCN)."""

  def _core_id(self, ep_name, mesh, **config_overrides):
    config = types.SimpleNamespace(batch_split_ep_sparse_core_id=-1, prefetch_fsdp_weights=False, **config_overrides)
    stub = types.SimpleNamespace(_expert_parallelism_name=ep_name, mesh=mesh, config=config)
    with mock.patch.object(moe, "_BATCH_SPLIT_SC_WARNED", set()):
      return moe.RoutedMoE._batch_split_ep_core_id(stub)  # pylint: disable=protected-access

  @parameterized.named_parameters(
      ("single_slice", "expert", None, 0),
      ("dcn_data_ici_expert", "expert", "data", 0),
      ("dcn_expert", "expert", "expert", None),
      ("tuple_ep_axes_with_dcn_member", ("data", "expert"), "data", None),
  )
  def test_slice_index_detection(self, ep_name, dcn_axis, expected):
    self.assertEqual(self._core_id(ep_name, _fake_ep_mesh(dcn_axis)), expected)

  def test_dcn_expert_parallelism_config_unpins(self):
    self.assertIsNone(self._core_id("expert", _fake_ep_mesh(None), dcn_expert_parallelism=2))

  def test_single_sparse_core_chip_never_pins(self):
    self.assertIsNone(self._core_id("expert", _fake_ep_mesh(None, device_kind="TPU v6 lite")))

  def test_uses_dcn_axes_of_mesh_and_config(self):
    mesh, config = object(), types.SimpleNamespace()
    stub = types.SimpleNamespace(_expert_parallelism_name="expert", mesh=mesh, config=config)
    with (
        mock.patch.object(moe.fsdp_prefetch, "_dcn_mesh_axes", return_value=frozenset()) as dcn_axes,
        mock.patch.object(moe, "batch_split_ep_sparse_core_id", return_value=1) as core_id,
    ):
      self.assertEqual(moe.RoutedMoE._batch_split_ep_core_id(stub), 1)  # pylint: disable=protected-access
    dcn_axes.assert_called_once_with(mesh, config)
    core_id.assert_called_once_with(config, mesh)


class LayerArgsUnsupportedReasonTest(parameterized.TestCase):
  """`batch_split.layer_args_unsupported_reason` names call arguments that cannot be split, instead of raising."""

  def setUp(self):
    super().setUp()
    self.x_in = jnp.zeros((_GLOBAL_BATCH, _SEQ, 2), jnp.float32)
    self.seg = jnp.ones((_GLOBAL_BATCH, _SEQ), jnp.int32)

  def _reason(self, args, kwargs):
    return batch_split.layer_args_unsupported_reason(_DummyLayer, self.x_in, args, kwargs)

  def test_supported_args_return_none(self):
    self.assertIsNone(self._reason((self.seg, self.seg), {"extra": jnp.arange(5, dtype=jnp.int32)}))
    self.assertIsNone(self._reason((self.seg,), {"decoder_positions": self.seg, "extra": "static"}))

  def test_unknown_batch_major_arg(self):
    reason = self._reason((self.seg, self.seg), {"extra": jnp.ones((_GLOBAL_BATCH, 4), jnp.int32)})
    self.assertIsNotNone(reason)
    self.assertIn("'extra'", reason)
    self.assertIn("not a known batch-major argument", reason)

  def test_float_arg(self):
    reason = self._reason((self.seg, self.seg), {"extra": jnp.ones((5,), jnp.float32)})
    self.assertIsNotNone(reason)
    self.assertIn("'extra' is floating point", reason)

  def test_float_known_batch_major_arg(self):
    reason = self._reason((self.seg.astype(jnp.float32), self.seg), {})
    self.assertIsNotNone(reason)
    self.assertIn("'decoder_segment_ids' is floating point", reason)

  def test_kwargs_not_in_signature_are_ignored(self):
    class _NoKwargsLayer:

      def __call__(self, inputs, decoder_segment_ids):
        del inputs, decoder_segment_ids

    reason = batch_split.layer_args_unsupported_reason(
        _NoKwargsLayer, self.x_in, (self.seg,), {"page_state": jnp.ones((_GLOBAL_BATCH, 2), jnp.float32)}
    )
    self.assertIsNone(reason)


class BatchSplitUnsupportedLayerArgsFallbackTest(_ParityTestBase):
  """An unsupported decoder-layer argument falls back to the regular scan with a warning instead of raising."""

  def test_unknown_batch_major_arg_warns_and_matches_regular_scan(self):
    common = {"num_moe_layers": 2, "shard_mode": "explicit"}
    ref_cfg = bst._make_dsv3_config(enable_batch_split=False, **common)  # pylint: disable=protected-access
    bs_cfg = bst._make_dsv3_config(enable_batch_split=True, **common)  # pylint: disable=protected-access
    ref_loss, ref_grads, _ = _run_loss_and_grads(ref_cfg)
    # Treat `decoder_segment_ids` as unknown so the real decoder call carries an unsplittable batch-sized argument.
    batch_major = batch_split.BATCH_MAJOR_LAYER_ARGS - {"decoder_segment_ids"}
    with (
        mock.patch.object(batch_split, "BATCH_MAJOR_LAYER_ARGS", batch_major),
        mock.patch.object(batch_split, "_FALLBACK_WARNED", set()),
        mock.patch.object(max_logging, "warning") as warning,
        mock.patch.object(
            batch_split,
            "_custom_vjp_batch_split_pipeline",
            wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
        ) as homogeneous_spy,
    ):
      bs_loss, bs_grads, _ = _run_loss_and_grads(bs_cfg)
    self.assertEqual(homogeneous_spy.call_count, 0)
    msgs = [str(c.args[0]) for c in warning.call_args_list if c.args]
    self.assertTrue(
        any("not batch-splitting DeepSeekMoELayer" in m and "'decoder_segment_ids'" in m for m in msgs),
        f"No fallback warning names the unsupported argument: {msgs}",
    )
    np.testing.assert_array_equal(bs_loss, ref_loss)
    for r, b in zip(jax.tree_util.tree_leaves(ref_grads), jax.tree_util.tree_leaves(bs_grads)):
      np.testing.assert_array_equal(np.asarray(b), np.asarray(r))


def _dropless_step_dsv3_config(enable_batch_split: bool, ragged_buffer_factor: float, **overrides):
  # The ragged-sort path needs bf16 activations on CPU, so these tests use bf16 tolerances.
  return bst._make_dsv3_config(  # pylint: disable=protected-access
      num_moe_layers=2,
      shard_mode="explicit",
      dtype="bfloat16",
      use_ragged_sort=True,
      ragged_buffer_factor=ragged_buffer_factor,
      moe_dropless_fallback="step",
      enable_batch_split=enable_batch_split,
      **overrides,
  )


class BatchSplitDroplessStepFallbackTest(_ParityTestBase):
  """`moe_dropless_fallback='step'`: batch split engages and sows the same `moe_has_overflow` flags."""

  def _overflow_flags(self, cfg, *, engine: str = _HOMOGENEOUS, force_dropless: bool = False):
    """Runs `cfg` and returns `(loss, grads, overflow flags, batch-split pipeline calls)`."""
    target_mod, target_fn = (
        (batch_split, "_custom_vjp_batch_split_pipeline")
        if engine == _HOMOGENEOUS
        else (batch_split_inhomogeneous, "_custom_vjp_nested_batch_split")
    )
    with mock.patch.object(
        target_mod,
        target_fn,
        wraps=getattr(target_mod, target_fn),
    ) as spy:
      loss, grads, inter = _run_loss_and_grads(cfg, force_dropless=force_dropless)
    return loss, grads, _aux_values(inter, "moe_has_overflow"), spy.call_count

  def test_overflow_flags_match_regular_path(self):
    # A buffer of a quarter of the balanced size overflows on every device in both runs. The dropped tokens differ
    # between the full batch and the microbatches, so only the replay trigger (the flags) is compared.
    _, _, ref_flags, ref_calls = self._overflow_flags(_dropless_step_dsv3_config(False, 0.25))
    _, _, bs_flags, bs_calls = self._overflow_flags(_dropless_step_dsv3_config(True, 0.25))
    self.assertEqual((ref_calls, bs_calls), (0, 1))
    self.assertNotEmpty(bs_flags)
    self.assertEqual([f.shape for f in ref_flags], [f.shape for f in bs_flags])
    self.assertTrue(any(np.any(f) for f in ref_flags))
    for r, b in zip(ref_flags, bs_flags):
      np.testing.assert_array_equal(b, r)

  def test_large_buffer_no_overflow_and_parity(self):
    ref_cfg = _dropless_step_dsv3_config(False, 4.0)
    bs_cfg = _dropless_step_dsv3_config(True, 4.0)
    ref_inter, bs_inter = self._assert_parity(
        ref_cfg, bs_cfg, engine=_HOMOGENEOUS, rtol=2e-2, atol=2e-2, loss_rtol=1e-3, loss_atol=1e-4
    )
    ref_flags = _aux_values(ref_inter, "moe_has_overflow")
    bs_flags = _aux_values(bs_inter, "moe_has_overflow")
    self.assertNotEmpty(bs_flags)
    self.assertFalse(any(np.any(f) for f in ref_flags + bs_flags))

  def test_force_dropless_flags_all_false(self):
    # The dropless retry program (`force_dropless`) never overflows, even with a buffer that would.
    cfg = _dropless_step_dsv3_config(True, 0.25)
    _, _, flags, calls = self._overflow_flags(cfg, force_dropless=True)
    self.assertEqual(calls, 1)
    self.assertNotEmpty(flags)
    self.assertFalse(any(np.any(f) for f in flags))

  def test_inhomogeneous_gemma4_overflow_flags(self):
    common = {
        "num_blocks": 1,
        "shard_mode": "explicit",
        "dtype": "bfloat16",
        "use_ragged_sort": True,
        "ragged_buffer_factor": 0.25,
        "moe_dropless_fallback": "step",
    }
    _, _, ref_flags, ref_calls = self._overflow_flags(
        bsit._make_gemma4_config(enable_batch_split=False, **common),  # pylint: disable=protected-access
        engine=_NESTED,
    )
    _, _, bs_flags, bs_calls = self._overflow_flags(
        bsit._make_gemma4_config(enable_batch_split=True, **common),  # pylint: disable=protected-access
        engine=_NESTED,
    )
    self.assertEqual((ref_calls, bs_calls), (0, 1))
    self.assertNotEmpty(bs_flags)
    self.assertTrue(any(np.any(f) for f in ref_flags))
    self.assertTrue(any(np.any(f) for f in bs_flags))


def _make_qwen3_moe_config(**overrides):
  """Builds a tiny Qwen3-MoE config for 4+ device CPU tests."""
  defaults = {
      "model_name": "qwen3-235b-a22b",
      "decoder_block": "qwen3_moe",
      "override_model_config": True,
      "run_name": "batch_split_robustness_qwen3_moe_test",
      "base_emb_dim": 32,
      "base_mlp_dim": 32,
      "base_moe_mlp_dim": 32,
      "base_num_query_heads": 4,
      "base_num_kv_heads": 2,
      "head_dim": 8,
      "use_qk_norm": True,
      "vocab_size": 64,
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "shared_experts": 0,
      "norm_topk_prob": True,
      "load_balance_loss_weight": 0.05,
      "base_num_decoder_layers": 2,
      "num_decoder_layers": 2,
      "max_target_length": 8,
      "per_device_batch_size": 2.0,
      "ici_data_parallelism": -1,
      "ici_fsdp_parallelism": 2,
      "ici_expert_parallelism": 1,
      "ici_tensor_parallelism": 2,
      "scan_layers": True,
      "param_scan_axis": 1,
      "sparse_matmul": True,
      "use_ring_of_experts": True,
      "use_ragged_sort": False,
      "megablox": False,
      "use_tokamax_gmm": False,
      "capacity_factor": -1,
      "attention": "dot_product",
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "remat_policy": "full",
      "dropout_rate": 0.0,
      "shard_mode": "explicit",
      "prefetch_fsdp_weights": False,
      "prefetch_fsdp_defer_grad_reduce_scatter": False,
      "enable_batch_split": False,
  }
  defaults.update(overrides)
  args = ["", get_test_config_path()]
  for k, v in defaults.items():
    args.append(f"{k}={v}")
  return pyconfig.initialize(args)


class BatchSplitExplicitTensorParallelParityTest(_ParityTestBase):
  """Explicit tensor parallelism preserves `moe_in`'s `@tensor` sharding in the batch-split backward."""

  @parameterized.named_parameters(
      ("no_prefetch", False),
      ("with_prefetch", True),
  )
  def test_qwen3_moe_explicit_tp_parity(self, prefetch: bool):
    # EP=2 is required by `use_ring_of_experts=True`; auto-filling FSDP gives FSDP=1 on 4 devices and FSDP=2 on 8.
    common = {
        "ici_data_parallelism": 1,
        "ici_fsdp_parallelism": -1,
        "ici_expert_parallelism": 2,
        "ici_tensor_parallelism": 2,
        "shard_mode": "explicit",
    }
    ref_cfg = _make_qwen3_moe_config(
        enable_batch_split=False,
        prefetch_fsdp_weights=False,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
        **common,
    )
    bs_cfg = _make_qwen3_moe_config(
        enable_batch_split=True,
        prefetch_fsdp_weights=prefetch,
        prefetch_fsdp_defer_grad_reduce_scatter=prefetch,
        **common,
    )
    self._assert_parity(ref_cfg, bs_cfg, engine=_HOMOGENEOUS)


class BatchSplitModeAndDelayedScalingFallbackTest(parameterized.TestCase):
  """Non-train `model_mode` and delayed-scaling quantization state fall back cleanly with a warning."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest(f"Requires at least 4 simulated CPU devices, got {jax.device_count()}")

  def test_autoregressive_model_mode_warns_and_matches_regular_scan(self):
    common = {
        "num_moe_layers": 2,
        "shard_mode": "auto",
        "mla_naive_kvcache": False,
        "max_prefill_predict_length": 4,
        "max_target_length": 8,
        "per_device_batch_size": 2.0,
    }
    ref_cfg = bst._make_dsv3_config(enable_batch_split=False, **common)  # pylint: disable=protected-access
    bs_cfg = bst._make_dsv3_config(enable_batch_split=True, **common)  # pylint: disable=protected-access

    def _run_decode(cfg):
      mesh = maxtext_utils.get_mesh_from_config(cfg)
      with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
        decoder = NNXDecoder(
            config=cfg, mesh=mesh, model_mode=MODEL_MODE_AUTOREGRESSIVE, rngs=nnx.Rngs(params=0, dropout=1)
        )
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
        ids = jax.random.randint(jax.random.PRNGKey(42), (batch, 1), 0, cfg.vocab_size)
        positions = jnp.zeros((batch, 1), dtype=jnp.int32)
        logits, _, _ = decoder(
            shared_emb,
            ids,
            positions,
            decoder_segment_ids=None,
            deterministic=True,
            model_mode=MODEL_MODE_AUTOREGRESSIVE,
        )
        return np.asarray(logits)

    ref_logits = _run_decode(ref_cfg)
    with (
        mock.patch.object(batch_split, "_FALLBACK_WARNED", set()),
        mock.patch.object(max_logging, "warning") as warning,
        mock.patch.object(
            batch_split,
            "_custom_vjp_batch_split_pipeline",
            wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
        ) as homogeneous_spy,
    ):
      bs_logits = _run_decode(bs_cfg)

    self.assertEqual(homogeneous_spy.call_count, 0)
    msgs = [str(c.args[0]) for c in warning.call_args_list if c.args]
    self.assertTrue(
        any(
            "not batch-splitting DeepSeekMoELayer" in m and "model_mode='autoregressive' is not training" in m
            for m in msgs
        ),
        f"No fallback warning names non-train model_mode: {msgs}",
    )
    np.testing.assert_array_equal(bs_logits, ref_logits)

  def test_delayed_scaling_state_unsupported_reasons(self):
    class _StubMoE(moe.RoutedMoE):

      def __init__(self):  # pylint: disable=super-init-not-called
        pass

    class _MoELayer(nnx.Module):
      """Minimal MoE layer with optional delayed-scaling quantization state."""

      def __init__(self, with_delayed_scale: bool):
        self.routed_moe = _StubMoE()
        if with_delayed_scale:
          self.input_scale = quantizations._OVERWRITE_WITH_GRADIENT(  # pylint: disable=protected-access
              jnp.ones((1,), jnp.float32)
          )

    self.assertEqual(batch_split.unsupported_reasons(_MoELayer(with_delayed_scale=False)), [])
    reasons = batch_split.unsupported_reasons(_MoELayer(with_delayed_scale=True))
    self.assertLen(reasons, 1)
    self.assertIn("delayed-scaling quantization state", reasons[0])

  def test_delayed_scaling_state_decoder_warns_and_matches_regular_scan(self):
    common = {"num_moe_layers": 2, "shard_mode": "auto"}
    ref_cfg = bst._make_dsv3_config(enable_batch_split=False, **common)  # pylint: disable=protected-access
    bs_cfg = bst._make_dsv3_config(enable_batch_split=True, **common)  # pylint: disable=protected-access

    def _run_with_delayed_scale(cfg):
      mesh = maxtext_utils.get_mesh_from_config(cfg)
      with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
        decoder, shared_emb, ids, seg, positions = _build_decoder_and_inputs(cfg, mesh, None)
        decoder.moe_layers.delayed_scale = quantizations._OVERWRITE_WITH_GRADIENT(  # pylint: disable=protected-access
            jnp.ones((2, 1), jnp.float32)
        )
        graphdef, params, state = nnx.split(decoder, nnx.Param, ...)
        loss_fn = _make_loss_fn(cfg, graphdef, state, shared_emb=shared_emb, ids=ids, seg=seg, positions=positions)
        (loss, _), grads = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(params)
        return np.asarray(loss), grads

    ref_loss, ref_grads = _run_with_delayed_scale(ref_cfg)
    with (
        mock.patch.object(batch_split, "_FALLBACK_WARNED", set()),
        mock.patch.object(max_logging, "warning") as warning,
        mock.patch.object(
            batch_split,
            "_custom_vjp_batch_split_pipeline",
            wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
        ) as homogeneous_spy,
    ):
      bs_loss, bs_grads = _run_with_delayed_scale(bs_cfg)

    self.assertEqual(homogeneous_spy.call_count, 0)
    msgs = [str(c.args[0]) for c in warning.call_args_list if c.args]
    self.assertTrue(
        any("not batch-splitting DeepSeekMoELayer" in m and "delayed-scaling quantization state" in m for m in msgs),
        f"No fallback warning names delayed-scaling state: {msgs}",
    )
    np.testing.assert_array_equal(bs_loss, ref_loss)
    for r, b in zip(jax.tree_util.tree_leaves(ref_grads), jax.tree_util.tree_leaves(bs_grads)):
      np.testing.assert_array_equal(np.asarray(b), np.asarray(r))


class BatchSplitDcnFsdpUnpinTest(parameterized.TestCase):
  """Batch-split FSDP prefetch and reduce-scatter leave DCN FSDP axes unpinned across slices."""

  def test_reduce_scatter_and_replicated_all_reduce_unpin_dcn_axes(self):
    mesh = maxtext_utils.get_mesh_from_config(
        bst._make_dsv3_config(num_moe_layers=2, shard_mode="explicit")  # pylint: disable=protected-access
    )
    spec_fsdp = P("fsdp", None)
    active_batch = tuple(ax for ax in ("data", "fsdp", "expert") if mesh.shape.get(ax, 1) > 1)
    unred = NamedSharding(mesh, P(None, None, unreduced=frozenset(active_batch)))
    g_fsdp = jax.ShapeDtypeStruct((16, 128), jnp.bfloat16, sharding=unred)
    g_rep = jax.ShapeDtypeStruct((8, 128), jnp.float32, sharding=unred)

    def _run_rs(dcn_axes):
      calls = []
      orig_on_sc = fsdp_prefetch._on_sparse_core  # pylint: disable=protected-access

      def _spy(fn, core_id, x=None):
        calls.append(core_id)
        return orig_on_sc(fn, core_id, x)

      rs_fn = functools.partial(
          batch_split._batch_split_fsdp_reduce_scatter,  # pylint: disable=protected-access
          mesh=mesh,
          src_spec=spec_fsdp,
          gathered_spec=P(None, None),
          sparse_core_id=1,
          dcn_axes=dcn_axes,
      )
      with (
          jax.set_mesh(mesh),
          mock.patch.object(fsdp_prefetch, "_on_sparse_core", side_effect=_spy),
      ):
        jax.eval_shape(rs_fn, g_fsdp)
      return calls

    self.assertIn(1, _run_rs(frozenset()))
    self.assertEqual(_run_rs(frozenset({"fsdp"})), [None])

    def _run_rep(dcn_axes):
      seen_axes = []
      orig_on_sc = fsdp_prefetch._on_sparse_core  # pylint: disable=protected-access

      def _spy(fn, core_id, x=None):
        if core_id is not None:
          seen_axes.append(getattr(fn, "keywords", {}).get("axis_name"))
        return orig_on_sc(fn, core_id, x)

      rep_fn = functools.partial(
          batch_split._batch_split_replicated_all_reduce,  # pylint: disable=protected-access
          mesh=mesh,
          red_axes=active_batch,
          sparse_core_id=1,
          dcn_axes=dcn_axes,
      )
      with (
          jax.set_mesh(mesh),
          mock.patch.object(fsdp_prefetch, "_on_sparse_core", side_effect=_spy),
      ):
        jax.eval_shape(rep_fn, g_rep)
      return seen_axes

    ici_after = tuple(ax for ax in active_batch if ax != "fsdp")
    expected_ici = ici_after[0] if len(ici_after) == 1 else ici_after
    self.assertEqual(_run_rep(frozenset()), [active_batch])
    self.assertEqual(_run_rep(frozenset({"fsdp"})), [expected_ici])

  @parameterized.named_parameters(
      ("homogeneous", "homogeneous"),
      ("inhomogeneous", "inhomogeneous"),
  )
  def test_engine_threads_dcn_axes_and_unpins_fsdp(self, engine_kind: str):
    if engine_kind == "homogeneous":
      cfg = bst._make_dsv3_config(  # pylint: disable=protected-access
          num_moe_layers=2,
          shard_mode="explicit",
          prefetch_fsdp_weights=True,
          prefetch_fsdp_defer_grad_reduce_scatter=True,
          enable_batch_split=True,
      )
    else:
      cfg = bsit._make_gemma4_config(  # pylint: disable=protected-access
          num_blocks=1,
          shard_mode="explicit",
          prefetch_fsdp_weights=True,
          prefetch_fsdp_defer_grad_reduce_scatter=True,
          enable_batch_split=True,
      )

    ag_dcn_seen = []
    rs_dcn_seen = []
    rep_dcn_seen = []
    pinned_fsdp_calls = []
    orig_ag = fsdp_prefetch._apply_sharding_hint  # pylint: disable=protected-access
    orig_rs = batch_split._batch_split_fsdp_reduce_scatter  # pylint: disable=protected-access
    orig_rep = batch_split._batch_split_replicated_all_reduce  # pylint: disable=protected-access
    orig_on_sc = fsdp_prefetch._on_sparse_core  # pylint: disable=protected-access

    def _ag_spy(*args, **kwargs):
      ag_dcn_seen.append(kwargs.get("dcn_axes"))
      return orig_ag(*args, **kwargs)

    def _rs_spy(*args, **kwargs):
      rs_dcn_seen.append(kwargs.get("dcn_axes"))
      return orig_rs(*args, **kwargs)

    def _rep_spy(*args, **kwargs):
      rep_dcn_seen.append(kwargs.get("dcn_axes"))
      return orig_rep(*args, **kwargs)

    def _sc_spy(fn, core_id, x=None):
      if core_id is not None:
        ax = getattr(fn, "keywords", {}).get("axis_name")
        if ax is not None and (ax == "fsdp" or (isinstance(ax, tuple) and "fsdp" in ax)):
          pinned_fsdp_calls.append(ax)
      return orig_on_sc(fn, core_id, x)

    with (
        mock.patch.object(fsdp_prefetch, "_default_sparse_core_id", return_value=1),
        mock.patch.object(fsdp_prefetch, "_dcn_mesh_axes", return_value=frozenset({"fsdp"})),
        mock.patch.object(fsdp_prefetch, "_apply_sharding_hint", side_effect=_ag_spy),
        mock.patch.object(batch_split, "_batch_split_fsdp_reduce_scatter", side_effect=_rs_spy),
        mock.patch.object(batch_split, "_batch_split_replicated_all_reduce", side_effect=_rep_spy),
        mock.patch.object(fsdp_prefetch, "_on_sparse_core", side_effect=_sc_spy),
    ):
      if engine_kind == "homogeneous":
        mesh = maxtext_utils.get_mesh_from_config(cfg)
        with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
          decoder, shared_emb, ids, seg, positions = _build_decoder_and_inputs(cfg, mesh, None)
          graphdef, params, state = nnx.split(decoder, nnx.Param, ...)
          loss_fn = _make_loss_fn(cfg, graphdef, state, shared_emb=shared_emb, ids=ids, seg=seg, positions=positions)
          jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(params)
      else:
        bsit._run_loss_and_grads(cfg)  # pylint: disable=protected-access

    self.assertNotEmpty(ag_dcn_seen)
    self.assertTrue(all(ax == frozenset({"fsdp"}) for ax in ag_dcn_seen), ag_dcn_seen)
    self.assertNotEmpty(rs_dcn_seen)
    self.assertTrue(all(ax == frozenset({"fsdp"}) for ax in rs_dcn_seen), rs_dcn_seen)
    if rep_dcn_seen:
      self.assertTrue(all(ax == frozenset({"fsdp"}) for ax in rep_dcn_seen), rep_dcn_seen)
    self.assertEqual(pinned_fsdp_calls, [])


class BatchSplitHookAndPrefetchCarryTest(absltest.TestCase):
  """Tests for wgrad hook sharding checks and FSDP-only scan-carry weight splitting."""

  def test_hook_matches_cotangent_rejects_mismatched_sharding_and_accepts_reduced_pair(self):
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2),
        ("fsdp", "expert"),
        axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit),
    )
    # Matching deferred-RS pair: primal hook reduced on fsdp, cotangent unreduced on fsdp.
    hook_ok = jax.ShapeDtypeStruct(
        (8, 16), jnp.bfloat16, sharding=NamedSharding(mesh, P("expert", None, reduced={"fsdp"}))
    )
    cot_ok = jax.ShapeDtypeStruct(
        (8, 16), jnp.bfloat16, sharding=NamedSharding(mesh, P("expert", None, unreduced={"fsdp"}))
    )
    self.assertTrue(batch_split._hook_matches_cotangent(hook_ok, cot_ok))  # pylint: disable=protected-access

    # Mismatched sharding (prefetch=False + weight_dtype==dtype): hook is gathered on fsdp while
    # cotangent is sharded on (expert, fsdp). Must return False rather than crashing VJP trace.
    hook_gathered = jax.ShapeDtypeStruct((8, 16), jnp.bfloat16, sharding=NamedSharding(mesh, P("expert", None)))
    cot_sharded = jax.ShapeDtypeStruct((8, 16), jnp.bfloat16, sharding=NamedSharding(mesh, P(("expert", "fsdp"), None)))
    self.assertFalse(batch_split._hook_matches_cotangent(hook_gathered, cot_sharded))  # pylint: disable=protected-access

    # Trailing None normalization (`P("expert")` == `P("expert", None)`).
    hook_short = jax.ShapeDtypeStruct((8, 16), jnp.bfloat16, sharding=NamedSharding(mesh, P("expert")))
    self.assertTrue(batch_split._hook_matches_cotangent(hook_short, hook_gathered))  # pylint: disable=protected-access

  def test_weight_prefetch_ops_carries_only_fsdp_leaves(self):
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2),
        ("fsdp", "expert"),
        axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit),
    )
    tree = {
        "fsdp_w": jnp.zeros((4, 8), jnp.bfloat16),
        "rep_norm": jnp.zeros((8,), jnp.float32),
        "ep_only": jnp.zeros((4, 8), jnp.bfloat16),
    }
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    shardings = [
        NamedSharding(mesh, P("expert", None)),
        NamedSharding(mesh, P("fsdp", None)),
        NamedSharding(mesh, P(None)),
    ]
    # Note: tree_flatten sorts dict keys: ep_only, fsdp_w, rep_norm.
    # 1. prefetch=False -> zero carried leaves.
    wp_off = batch_split._make_weight_prefetch_ops(  # pylint: disable=protected-access
        treedef,
        len(leaves),
        use_fsdp_prefetch=False,
        layer_shardings=shardings,
        pin_layout_flags=(False,) * len(leaves),
        rep_red_axes=((), (), ()),
        mesh=mesh,
        shard_mode=ShardMode.EXPLICIT,
        debug_sharding=False,
        sparse_core_id=None,
        dcn_axes=frozenset(),
    )
    self.assertEqual(wp_off.carry_mask, (False, False, False))
    self.assertEqual(wp_off.extract_carried(tree), ())
    self.assertLen(wp_off.extract_local(tree), 3)

    # 2. prefetch=True -> only the FSDP-sharded leaf is carried; replicated/EP-only stay local.
    wp_on = batch_split._make_weight_prefetch_ops(  # pylint: disable=protected-access
        treedef,
        len(leaves),
        use_fsdp_prefetch=True,
        layer_shardings=shardings,
        pin_layout_flags=(False,) * len(leaves),
        rep_red_axes=((), (), ("fsdp", "expert")),
        mesh=mesh,
        shard_mode=ShardMode.EXPLICIT,
        debug_sharding=False,
        sparse_core_id=None,
        dcn_axes=frozenset(),
    )
    self.assertEqual(wp_on.carry_mask, (False, True, False))
    self.assertLen(wp_on.extract_carried(tree), 1)
    self.assertLen(wp_on.extract_local(tree), 2)


if __name__ == "__main__":
  absltest.main()
