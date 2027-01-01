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

"""CPU unit tests and negative controls for `tests.utils.deepseek_v41_frozen_topk`."""

from __future__ import annotations

import gc
import types
import unittest
from unittest import mock
from typing import Any
import weakref

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.layers import attention_deepseek41
from maxtext.layers import attentions
from maxtext.layers import moe
from maxtext.models import deepseek41
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from tests.utils import deepseek_v41_frozen_topk
from tests.utils import deepseek_v41_mm_testing as mm_testing
from tests.utils import forward_pass_logit_checker as fplc

pytestmark = pytest.mark.cpu_only


def _make_dummy_decoder_and_config(*, scan_layers: bool) -> tuple[types.SimpleNamespace, types.SimpleNamespace]:
  """Builds a lightweight 2-layer decoder stub supporting `scan_layers=True` and `scan_layers=False`."""

  def _mk():
    return types.SimpleNamespace(
        mlp=types.SimpleNamespace(MoeBlock_0=types.SimpleNamespace()),
        self_attention=types.SimpleNamespace(indexer=types.SimpleNamespace()),
    )

  cfg = types.SimpleNamespace(
      num_decoder_layers=2,
      num_experts_per_tok=2,
      num_experts=8,
      indexer_topk=3,
      compress_ratios=[1, 1],
      ds41_kv_source_layers=[0, 1],
      ds41_index_source_layers=[0, 1],
      ds41_candidate_source_layer=-1,
      ds41_engram_layers=[],
      scan_layers=bool(scan_layers),
  )
  decoder = types.SimpleNamespace()
  if scan_layers:
    decoder.segments_0 = types.SimpleNamespace(layers_0=_mk())
  else:
    for i in range(2):
      setattr(decoder, f"layers_{i}", _mk())
  return types.SimpleNamespace(decoder=decoder, mesh=None), cfg


def _reshard_to_abstract_mesh(model: nnx.Module, cfg: Any, mesh: jax.sharding.Mesh) -> None:
  """Re-shards `nnx.Param` and `moe.MoEBiasVar` leaves onto abstract model sharding."""
  _, abs_model = model_creation_utils.create_nnx_abstract_model(cfg, mesh=mesh)
  _, p_state, b_state, rest_state = nnx.split(model, nnx.Param, moe.MoEBiasVar, ...)
  _, abs_p_state, abs_b_state, _ = nnx.split(abs_model, nnx.Param, moe.MoEBiasVar, ...)
  p_sharded = jax.tree.map(lambda a, av: jax.device_put(a, av.sharding), p_state, abs_p_state)
  b_sharded = jax.tree.map(lambda a, av: jax.device_put(a, av.sharding), b_state, abs_b_state)
  nnx.update(model, p_sharded, b_sharded, rest_state)


def _copy_unscanned_to_scanned(mt_scanned: Any, mt_unscanned: Any, config: Any) -> None:
  """Copies unscanned weights and routing biases into a `scan_layers=True` model."""
  if config.use_multimodal:
    _, v_p, v_b, _ = nnx.split(mt_unscanned.vision_encoder, nnx.Param, moe.MoEBiasVar, ...)
    nnx.update(mt_scanned.vision_encoder, v_p, v_b)
  mt_scanned.token_embedder.embedding[...] = mt_unscanned.token_embedder.embedding[...]
  mt_scanned.decoder.decoder_norm.scale[...] = mt_unscanned.decoder.decoder_norm.scale[...]
  mt_scanned.decoder.logits_dense.kernel[...] = mt_unscanned.decoder.logits_dense.kernel[...]
  specs = deepseek41.build_layer_specs(config)
  scan_axis = config.param_scan_axis
  for k, segment in enumerate(deepseek41.build_segments(config)):
    group_params, group_biases = [], []
    for group in segment.groups:
      tmp_block = deepseek41.DeepSeek41Block(
          config=config,
          mesh=mt_scanned.mesh,
          model_mode=mt_scanned.decoder.model_mode,
          specs=tuple(specs[idx] for idx in group),
          quant=mt_scanned.quant,
          rngs=nnx.Rngs(params=0),
      )
      for j, layer_idx in enumerate(group):
        ul = getattr(mt_unscanned.decoder, f"layers_{layer_idx}")
        _, ps, bs, _ = nnx.split(ul, nnx.Param, moe.MoEBiasVar, ...)
        nnx.update(getattr(tmp_block, f"layers_{j}"), ps, bs)
      _, ps, bs, _ = nnx.split(tmp_block, nnx.Param, moe.MoEBiasVar, ...)
      group_params.append(nnx.to_pure_dict(ps))
      group_biases.append(nnx.to_pure_dict(bs))

    stacked_params = jax.tree.map(
        lambda *ls: jnp.moveaxis(jnp.stack(ls, axis=0), 0, scan_axis)
        if jnp.stack(ls, axis=0).ndim > scan_axis
        else jnp.stack(ls, axis=0),
        group_params[0],
        *group_params[1:],
    )
    stacked_biases = jax.tree.map(lambda *ls: jnp.stack(ls, axis=0), group_biases[0], *group_biases[1:])
    stack = getattr(mt_scanned.decoder, f"segments_{k}")
    gdef, sp, sb, so = nnx.split(stack, nnx.Param, moe.MoEBiasVar, ...)
    nnx.replace_by_pure_dict(sp, stacked_params)
    nnx.replace_by_pure_dict(sb, stacked_biases)
    setattr(mt_scanned.decoder, f"segments_{k}", nnx.merge(gdef, sp, sb, so))


def _capture_unscanned_routing(
    model: nnx.Module,
    cfg: Any,
    step_inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    short_seq_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Captures unperturbed logits plus MoE and Indexer top-k selections on an unscanned model."""
  ids_b, pos_b, seg_b, imgs_b, masks_b = step_inputs
  _, _, moe_layer_ids, _, _, idx_layer_ids = deepseek_v41_frozen_topk._collect_decoder_moe_and_indexer_targets(  # pylint: disable=protected-access
      model.decoder, cfg
  )
  sorted_moe_layers = sorted(moe_layer_ids)
  sorted_idx_layers = sorted(idx_layer_ids)
  cap_moe: list[np.ndarray] = []
  cap_idx: list[np.ndarray] = []
  orig_routing = moe.RoutedMoE.deepseek_routing
  orig_indexer_call = attention_deepseek41.DeepSeek41Indexer.__call__

  def _cap_routing(self_moe, gate_logits, pre_bias_logits):
    w, idx = orig_routing(self_moe, gate_logits, pre_bias_logits)
    cap_moe.append(np.asarray(idx[0, :short_seq_len, :], dtype=np.uint16))
    return w, idx

  def _cap_indexer(self_idx, x, qr, positions, shared, *, decoder_segment_ids=None):
    scores, reachable, _, num_c, _ = deepseek_v41_frozen_topk._compute_indexer_scores_and_reachability(  # pylint: disable=protected-access
        self_idx, x, qr, positions, shared, decoder_segment_ids=decoder_segment_ids
    )
    k = min(int(self_idx.index_topk), num_c)
    top_i = jax.lax.top_k(scores, k)[1]
    keep = jnp.take_along_axis(reachable, top_i, axis=-1)
    val = jnp.where(keep, top_i.astype(jnp.int32), jnp.int32(-1))
    if k < int(self_idx.index_topk):
      val = jnp.pad(val, ((0, 0), (0, 0), (0, int(self_idx.index_topk) - k)), constant_values=-1)
    cap_idx.append(np.asarray(val[0, :short_seq_len, :], dtype=np.int32))
    return orig_indexer_call(self_idx, x, qr, positions, shared, decoder_segment_ids=decoder_segment_ids)

  moe.RoutedMoE.deepseek_routing = _cap_routing  # type: ignore[method-assign]
  attention_deepseek41.DeepSeek41Indexer.__call__ = _cap_indexer  # type: ignore[method-assign]
  try:
    clean_logits = np.asarray(
        model(
            decoder_input_tokens=ids_b,
            decoder_positions=pos_b,
            decoder_segment_ids=seg_b,
            encoder_images=imgs_b,
            encoder_image_masks=masks_b,
            enable_dropout=False,
        )[0, :short_seq_len, :],
        dtype=np.float32,
    )
  finally:
    moe.RoutedMoE.deepseek_routing = orig_routing  # type: ignore[method-assign]
    attention_deepseek41.DeepSeek41Indexer.__call__ = orig_indexer_call  # type: ignore[method-assign]

  ref_moe = np.zeros((int(cfg.num_decoder_layers), short_seq_len, int(cfg.num_experts_per_tok)), dtype=np.uint16)
  for i, lid in enumerate(sorted_moe_layers):
    ref_moe[lid] = cap_moe[i]
  idx_0based = np.stack(cap_idx, axis=0)
  ref_idx_offset = np.where(idx_0based >= 0, idx_0based + short_seq_len, -1).astype(np.int32)
  return clean_logits, ref_moe, ref_idx_offset, np.asarray(sorted_idx_layers, dtype=np.int32)


class DeepSeekV41FrozenTopkTest(unittest.TestCase):
  """Focused bug-regression and parity unit tests for `deepseek_v41_frozen_topk`."""

  def setUp(self) -> None:
    super().setUp()
    deepseek_v41_frozen_topk.clear_frozen_topk_step_caches()

  def tearDown(self) -> None:
    deepseek_v41_frozen_topk.clear_frozen_topk_step_caches()
    super().tearDown()

  def test_ref_indexer_topk_coordinate_offset_normalization_red_to_green(self) -> None:
    """Verifies seq_len coordinate-offset normalization on compressed KV indices and fail-closed errors."""
    seq_len, padded_seq_len, batch_size, num_compressed, index_topk = 8, 8, 2, 4, 3
    layer_ids = np.array([0, 1], dtype=np.int32)
    tpu_idx_1b = np.array(
        [[0, -1, -1], [0, -1, -1], [0, 1, -1], [0, 1, -1], [0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 2, 3]],
        dtype=np.int32,
    )
    ref_idx_offset_1b = np.where(tpu_idx_1b >= 0, tpu_idx_1b + seq_len, -1).astype(np.int32)
    ref_indexer_topk_offset = np.stack([ref_idx_offset_1b, ref_idx_offset_1b], axis=0)
    self.assertTrue(bool(np.all(ref_indexer_topk_offset[ref_indexer_topk_offset >= 0] >= seq_len)))

    ref_moe = np.zeros((2, seq_len, 2), dtype=np.uint16)
    ref_moe[:, :, 0], ref_moe[:, :, 1] = 1, 3
    model_stub, cfg_stub = _make_dummy_decoder_and_config(scan_layers=False)
    idx_mod = model_stub.decoder.layers_0.self_attention.indexer
    idx_mod.index_topk, idx_mod.compress_ratio = index_topk, 2

    dummy_x = jnp.zeros((batch_size, padded_seq_len, 4), dtype=jnp.float32)
    dummy_qr = jnp.zeros((batch_size, padded_seq_len, 4), dtype=jnp.float32)
    dummy_pos = jnp.broadcast_to(jnp.arange(padded_seq_len, dtype=jnp.int32)[None, :], (batch_size, padded_seq_len))
    dummy_shared = {"index_k": jnp.zeros((batch_size, num_compressed, 4), dtype=jnp.float32)}

    def _fake_scores(self_idx, x, qr, positions, shared, *, decoder_segment_ids=None):
      del self_idx, x, qr, shared, decoder_segment_ids
      c_lens = (positions // 2) + 1
      reachable = jnp.arange(num_compressed)[None, None, :] < c_lens[..., None]
      sc = jnp.where(reachable, jnp.arange(num_compressed, dtype=jnp.float32)[None, None, :], -jnp.inf)
      return sc, reachable, c_lens, num_compressed, {}

    def _run_indexer_mask(tag: str) -> np.ndarray:
      with deepseek_v41_frozen_topk.frozen_topk_routing_context(
          model_stub,
          cfg_stub,
          ref_moe,
          sample_name=tag,
          seq_len=seq_len,
          batch_size=batch_size,
          padded_seq_len=padded_seq_len,
          raw_indexer_topk=ref_indexer_topk_offset,
          raw_indexer_layer_ids=layer_ids,
      ):
        m, _ = attention_deepseek41.DeepSeek41Indexer.__call__(  # pylint: disable=unnecessary-dunder-call
            idx_mod, dummy_x, dummy_qr, dummy_pos, dummy_shared, decoder_segment_ids=None
        )
        return np.asarray(m)

    # 1. RED: skipping offset normalization yields an all-False mask; 2. GREEN: selects exact compressed blocks.
    with mock.patch.object(
        deepseek_v41_frozen_topk, "_compute_indexer_scores_and_reachability", side_effect=_fake_scores
    ):
      with mock.patch.object(
          deepseek_v41_frozen_topk,
          "_normalize_ref_indexer_topk_slice",
          side_effect=lambda arr, s, **kw: np.asarray(arr, dtype=np.int32),
      ):
        self.assertEqual(int(np.sum(_run_indexer_mask("L1_red"))), 0)
      mask_green = _run_indexer_mask("L1_green")
      expected_mask = np.zeros((batch_size, padded_seq_len, num_compressed), dtype=bool)
      for pos_i in range(seq_len):
        for c_idx in tpu_idx_1b[pos_i]:
          if c_idx >= 0:
            expected_mask[:, pos_i, int(c_idx)] = True
      np.testing.assert_array_equal(np.asarray(mask_green, dtype=bool), expected_mask)

    # 3. Fail-closed negative controls: non-offset [0, seq_len) entries and all-(-1) layers name layer & count.
    norm_2d = deepseek_v41_frozen_topk._normalize_ref_indexer_topk_slice(  # pylint: disable=protected-access
        ref_idx_offset_1b, seq_len, layer_id=3
    )
    np.testing.assert_array_equal(norm_2d, tpu_idx_1b)

    bad_2d = ref_idx_offset_1b.copy()
    bad_2d[0, 0], bad_2d[2, 1], bad_2d[5, 0], bad_2d[5, 2], bad_2d[7, 1] = 0, 1, 3, 7, 2
    with self.assertRaisesRegex(ValueError, r"layer 7.*count=5"):
      deepseek_v41_frozen_topk._normalize_ref_indexer_topk_slice(bad_2d, seq_len, layer_id=7)  # pylint: disable=protected-access

    arr_3d = np.stack([ref_idx_offset_1b, ref_idx_offset_1b, ref_idx_offset_1b], axis=0)
    arr_3d[2, 1, 0], arr_3d[2, 3, 2], arr_3d[2, 6, 1] = 0, 4, 7
    with self.assertRaisesRegex(ValueError, r"layer 2.*count=3"):
      deepseek_v41_frozen_topk._normalize_ref_indexer_topk_slice(arr_3d, seq_len)  # pylint: disable=protected-access

    with self.assertRaisesRegex(ValueError, r"layer 5.*count=0"):
      deepseek_v41_frozen_topk._normalize_ref_indexer_topk_slice(  # pylint: disable=protected-access
          np.full((seq_len, 3), -1, dtype=np.int32), seq_len, layer_id=5
      )

    bad_raw = np.stack([ref_idx_offset_1b, ref_idx_offset_1b], axis=0)
    bad_raw[1, 0, 0], bad_raw[1, 4, 2] = 0, 6
    with self.assertRaisesRegex(ValueError, r"layer 14.*count=2"):
      deepseek_v41_frozen_topk.prepare_padded_ref_indexer_topk(
          bad_raw,
          np.array([0, 14], dtype=np.int32),
          sample_name="S_bad_offset",
          seq_len=seq_len,
          padded_seq_len=seq_len,
          batch_size=1,
          expected_layer_ids=[0, 14],
          index_topk=3,
      )

  def test_step_caches_use_weakref_gc_and_prevent_stale_id_reuse(self) -> None:
    """Verifies WeakKeyDictionary caches reclaim GC'd models/meshes, reject stale closures, and bound size."""

    class _TinyStepModel(nnx.Module):
      """Minimal NNX model for cache eviction testing."""

      def __init__(self, *, rngs: nnx.Rngs):
        self.embed = nnx.Embed(16, 4, rngs=rngs)

      def __call__(self, decoder_input_tokens: jax.Array, *_args, **_kwargs) -> jax.Array:
        return self.embed(decoder_input_tokens)

    devs = np.array(jax.devices())
    mesh1 = jax.sharding.Mesh(devs, ("data",))
    mesh2_shape = (2, -1) if devs.size >= 2 else (1, 1)
    mesh2 = jax.sharding.Mesh(devs.reshape(mesh2_shape), ("data", "model"))

    m1 = _TinyStepModel(rngs=nnx.Rngs(0))
    gdef1, state1 = nnx.split(m1)
    step_inputs = (jnp.ones((1, 4), dtype=jnp.int32), None, None, None, None)

    fn_f1 = deepseek_v41_frozen_topk.get_frozen_topk_step_fn(m1, mesh1, (), gdef1)
    self.assertEqual(fn_f1(state1, step_inputs)[0].shape, (1, 4, 4))

    fn_f2 = deepseek_v41_frozen_topk.get_frozen_topk_step_fn(m1, mesh2, (), gdef1)
    self.assertEqual(fn_f2(state1, step_inputs)[0].shape, (1, 4, 4))
    self.assertEqual(len(deepseek_v41_frozen_topk._FROZEN_TOPK_STEP_CACHE[m1]), 2)  # pylint: disable=protected-access

    mesh2_ref = weakref.ref(mesh2)
    del mesh2
    jax.clear_caches()
    gc.collect()
    self.assertIsNone(mesh2_ref())
    self.assertEqual(len(deepseek_v41_frozen_topk._FROZEN_TOPK_STEP_CACHE[m1]), 1)  # pylint: disable=protected-access
    with self.assertRaisesRegex(RuntimeError, "garbage collected"):
      fn_f2(state1, step_inputs)
    del fn_f2

    cap = deepseek_v41_frozen_topk._MAX_STEP_CACHE_ENTRIES_PER_MESH  # pylint: disable=protected-access
    for idx in range(cap + 5):
      _ = deepseek_v41_frozen_topk.get_frozen_topk_step_fn(m1, mesh1, (), f"gdef_{idx}")
    self.assertEqual(
        len(deepseek_v41_frozen_topk._FROZEN_TOPK_STEP_CACHE[m1][mesh1]), cap  # pylint: disable=protected-access
    )

    m1_ref = weakref.ref(m1)
    del fn_f1, state1, gdef1, m1
    jax.clear_caches()
    gc.collect()
    self.assertIsNone(m1_ref())
    self.assertEqual(len(deepseek_v41_frozen_topk._FROZEN_TOPK_STEP_CACHE), 0)  # pylint: disable=protected-access

    m2 = _TinyStepModel(rngs=nnx.Rngs(7))
    gdef2, state2 = nnx.split(m2)
    fn_m2 = deepseek_v41_frozen_topk.get_frozen_topk_step_fn(m2, mesh1, (), gdef2)
    self.assertEqual(fn_m2(state2, step_inputs)[0].shape, (1, 4, 4))
    del fn_m2, state2, gdef2
    deepseek_v41_frozen_topk.clear_frozen_topk_step_caches()
    self.assertEqual(len(deepseek_v41_frozen_topk._FROZEN_TOPK_STEP_CACHE), 0)  # pylint: disable=protected-access

  def test_frozen_step_fn_excludes_moe_bias_var_sharding(self) -> None:
    """Verifies `get_frozen_topk_step_fn` omits `MoEBiasVar` from updated state and preserves `P(None, None)`."""

    class _DummyMoEBiasModel(nnx.Module):
      """Minimal NNX model holding 2D MoEBiasVar leaves and a mutable trace Variable."""

      def __init__(self, bias_sharding: jax.sharding.NamedSharding, *, rngs: nnx.Rngs):
        self.embed = nnx.Embed(16, 4, rngs=rngs)
        self.bias = moe.MoEBiasVar(jax.device_put(jnp.zeros((2, 4), dtype=jnp.float32), bias_sharding))
        self.bias_vl = moe.MoEBiasVar(jax.device_put(jnp.ones((2, 4), dtype=jnp.float32), bias_sharding))
        self._mutable_trace = nnx.Variable(jnp.zeros((1, 2), dtype=jnp.int32))

      def __call__(self, decoder_input_tokens: jax.Array, *_args, **_kwargs) -> jax.Array:
        x = self.embed(decoder_input_tokens)
        self._mutable_trace.set_value(jnp.ones((1, 2), dtype=jnp.int32))
        return x + (self.bias.get_value()[0] + self.bias_vl.get_value()[0])[None, None, :]

    mesh = jax.sharding.Mesh(np.array(jax.devices()), ("data",))
    expected_spec = jax.sharding.PartitionSpec(None, None)
    model = _DummyMoEBiasModel(jax.sharding.NamedSharding(mesh, expected_spec), rngs=nnx.Rngs(0))
    step_args = (jnp.array([[1, 2, 3, 4]], dtype=jnp.int32), None, None, None, None)

    gdef, st = nnx.split(model)
    logits, captured = deepseek_v41_frozen_topk.get_frozen_topk_step_fn(model, mesh, None, gdef)(st, step_args)
    self.assertEqual(logits.shape, (1, 4, 4))
    self.assertEqual(len(jax.tree_util.tree_leaves(captured)), 1)
    nnx.update(model, deepseek_v41_frozen_topk._filter_captured_non_params(captured))  # pylint: disable=protected-access
    self.assertEqual(model.bias[...].sharding.spec, expected_spec)
    self.assertEqual(model.bias_vl[...].sharding.spec, expected_spec)

  def test_frozen_topk_indexer_scores_precision_highest_and_dense_prefix_padding(self) -> None:
    """Verifies Precision.HIGHEST + segment-0 masking, dense-prefix expert padding, and negative controls."""
    cfg = types.SimpleNamespace(
        indexer_n_heads=2,
        indexer_head_dim=8,
        indexer_topk=2,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        matmul_precision="default",
        shard_mode="auto",
        normalization_layer_epsilon=1e-6,
        ds41_candidate_topk_blocks=1,
        ds41_candidate_block_size=2,
        ds41_activation_quant=False,
        q_lora_rank=8,
        emb_dim=16,
        head_dim=8,
    )
    rotary = attention_deepseek41.DeepSeek41RotaryEmbedding(
        head_dim=8,
        partial_rotary_factor=1.0,
        rope_theta=10000.0,
        rope_type="default",
        rngs=nnx.Rngs(0),
    )
    idx_mod = attention_deepseek41.DeepSeek41Indexer(
        config=cfg,
        compress_ratio=2,
        owns_k=True,
        is_candidate_source=False,
        uses_candidates=False,
        rotary_embedding=rotary,
        kernel_init=attentions.nd_dense_init(1.0, "fan_in", "truncated_normal"),
        rngs=nnx.Rngs(params=0),
    )

    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.standard_normal((1, 4, 16)).astype(np.float32))
    qr = jnp.asarray(rng.standard_normal((1, 4, 8)).astype(np.float32))
    positions = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None, :], (1, 4))
    shared = {"index_k": jnp.asarray(rng.standard_normal((1, 2, 8)).astype(np.float32))}

    jaxpr_txt = str(
        jax.make_jaxpr(
            lambda x_, qr_, pos_, sh_: deepseek_v41_frozen_topk._compute_indexer_scores_and_reachability(  # pylint: disable=protected-access
                idx_mod, x_, qr_, pos_, sh_, decoder_segment_ids=jnp.zeros((1, 4), dtype=jnp.int32)
            )
        )(x, qr, positions, shared)
    )
    self.assertIn("HIGHEST", jaxpr_txt)

    scores, _, compress_lens, _, _ = deepseek_v41_frozen_topk._compute_indexer_scores_and_reachability(  # pylint: disable=protected-access
        idx_mod, x, qr, positions, shared, decoder_segment_ids=jnp.zeros((1, 4), dtype=jnp.int32)
    )
    self.assertTrue(bool(jnp.all(compress_lens == 0)))
    self.assertTrue(bool(jnp.all(scores == -jnp.inf)))

    seg_ids = jnp.array([[1, 1, 2, 2]], dtype=jnp.int32)
    scores_live, _, _, _, _ = deepseek_v41_frozen_topk._compute_indexer_scores_and_reachability(  # pylint: disable=protected-access
        idx_mod, x, qr, positions, shared, decoder_segment_ids=seg_ids
    )
    prod_mask, _ = idx_mod(x, qr, positions, shared, decoder_segment_ids=seg_ids)
    expected_topk = jax.lax.top_k(scores_live, 2)[1]
    prod_np = np.asarray(prod_mask, dtype=bool)
    for pos in range(4):
      for idx in expected_topk[0, pos].tolist():
        if np.isfinite(float(scores_live[0, pos, idx])):
          self.assertTrue(bool(prod_np[0, pos, idx]))

    ref_experts = np.zeros((3, 6, 2), dtype=np.uint16)
    ref_experts[1:, :, 0], ref_experts[1:, :, 1] = 0, 2
    padded = deepseek_v41_frozen_topk.prepare_padded_ref_topk_experts(
        ref_experts,
        sample_name="L1",
        num_layers=3,
        seq_len=6,
        padded_seq_len=10,
        batch_size=2,
        top_k=2,
        num_experts=4,
        moe_layer_ids=[1, 2],
    )
    self.assertEqual(padded.shape, (3, 2, 10, 2))
    np.testing.assert_array_equal(padded[1, 0, 6:, :], np.broadcast_to(np.array([0, 1]), (4, 2)))

    with self.assertRaises(ValueError):
      deepseek_v41_frozen_topk.validate_raw_ref_topk_experts(
          ref_experts.astype(np.float32), sample_name="L1", expected_seq_len=6
      )
    with self.assertRaises(ValueError):
      deepseek_v41_frozen_topk.validate_raw_ref_topk_experts(ref_experts[:, :-1, :], sample_name="L1", expected_seq_len=6)
    prep_kw = {
        "sample_name": "L1",
        "num_layers": 3,
        "seq_len": 6,
        "padded_seq_len": 10,
        "batch_size": 2,
        "top_k": 2,
        "num_experts": 4,
        "moe_layer_ids": [1, 2],
    }
    bad_oob = ref_experts.copy()
    bad_oob[1, 0, 0] = 4
    bad_dup = ref_experts.copy()
    bad_dup[1, 0, 1] = bad_dup[1, 0, 0]
    for bad in (bad_oob, bad_dup):
      with self.assertRaises(ValueError):
        deepseek_v41_frozen_topk.prepare_padded_ref_topk_experts(bad, **prep_kw)
    with self.assertRaises(ValueError):
      deepseek_v41_frozen_topk.extract_and_validate_frozen_topk_fields(
          {"ref_topk_experts": ref_experts},
          sample_name="M1",
          expected_seq_len=6,
          is_multimodal=True,
          require_frozen_topk=True,
      )

  def test_run_frozen_topk_forward_nnx_replays_moe_tie_cascade_scanned_and_unscanned(self) -> None:
    """Verifies FrozenTopK recovers clean logits under bias-induced tie cascade on scanned and unscanned layouts."""
    orig_matmul_precision = jax.config.jax_default_matmul_precision
    jax.config.update("jax_default_matmul_precision", "highest")
    self.addCleanup(jax.config.update, "jax_default_matmul_precision", orig_matmul_precision)

    short_seq_len, max_len, vocab_size, image_token_id, num_layers = 24, 32, 256, 250, 4
    rng = np.random.default_rng(2026)
    tokens_np = rng.integers(3, image_token_id, size=(short_seq_len,), dtype=np.int32)
    tokens_np[2:16] = image_token_id
    padded_4_slots = np.zeros((4, 35, 588), dtype=np.float32)
    padded_4_slots[0] = rng.standard_normal((35, 588)).astype(np.float32)
    image_mask_slot1 = np.array([1, 0, 0, 0], dtype=np.int32)

    num_devs = len(jax.devices())
    base_kw = {
        "param_scan_axis": 1,
        "vocab_size": vocab_size,
        "ds41_image_token_id": image_token_id,
        "base_num_decoder_layers": num_layers,
        "compress_ratios": [0, 2, 1, 1],
        "ds41_kv_source_layers": [1, 2],
        "ds41_index_source_layers": [1, 2, 3],
        "ds41_candidate_source_layer": 2,
        "ds41_candidate_topk_blocks": 2,
        "ds41_candidate_block_size": 2,
        "ds41_engram_layers": [1],
        "ds41_engram_compressed_vocab_size": 0,
        "tokenizer_path": mm_testing.OFFLINE_TOKENIZER_PATH,
        "dtype": "float32",
        "weight_dtype": "bfloat16",
        "dtype_mm": "float32",
        "matmul_precision": "highest",
        "remat_policy": "none",
        "ds41_activation_quant": False,
        "per_device_batch_size": 1.0,
        "ici_fsdp_parallelism": 2 if num_devs >= 2 else 1,
        "ici_expert_parallelism": 2 if num_devs >= 4 else 1,
        "num_hidden_layers_for_vit": 1,
        "hidden_size_for_vit": 32,
        "num_attention_heads_for_vit": 2,
        "intermediate_size_for_vit": 64,
        "base_emb_dim": 32,
        "base_num_query_heads": 2,
        "head_dim": 16,
        "qk_rope_head_dim": 4,
        "q_lora_rank": 8,
        "o_lora_rank": 4,
        "base_mlp_dim": 16,
        "base_moe_mlp_dim": 16,
        "indexer_n_heads": 4,
        "indexer_head_dim": 8,
        "max_target_length": max_len,
    }
    cfg_u = mm_testing.mini_vision_maxtext_config(scan_layers=False, **base_kw)
    cfg_s = mm_testing.mini_vision_maxtext_config(scan_layers=True, **base_kw)
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg_u), cfg_u.mesh_axes)
    m_u = model_creation_utils.from_config(cfg_u, mesh=mesh, rngs=nnx.Rngs(params=0), model_mode=MODEL_MODE_TRAIN)
    _reshard_to_abstract_mesh(m_u, cfg_u, mesh)
    m_s = model_creation_utils.from_config(cfg_s, mesh=mesh, rngs=nnx.Rngs(params=0), model_mode=MODEL_MODE_TRAIN)
    _copy_unscanned_to_scanned(m_s, m_u, cfg_s)
    _reshard_to_abstract_mesh(m_s, cfg_s, mesh)

    gbs = int(cfg_u.global_batch_size_to_train_on)
    ids_1 = np.zeros((1, max_len), dtype=np.int32)
    ids_1[0, :short_seq_len] = tokens_np
    ids_b = jnp.tile(jnp.asarray(ids_1, dtype=jnp.int32), (gbs, 1))
    pos_b = jnp.broadcast_to(jnp.arange(max_len, dtype=jnp.int32)[None, :], (gbs, max_len))
    seg_1 = np.zeros((1, max_len), dtype=np.int32)
    seg_1[0, :short_seq_len] = 1
    seg_b = jnp.tile(jnp.asarray(seg_1, dtype=jnp.int32), (gbs, 1))
    imgs_b = jnp.tile(jnp.asarray(padded_4_slots[None, ...], dtype=jnp.float32), (gbs, 1, 1, 1))
    masks_b = jnp.tile(jnp.asarray(image_mask_slot1[None, :], dtype=jnp.int32), (gbs, 1))

    clean_logits, ref_moe, ref_idx_offset, idx_lids = _capture_unscanned_routing(
        m_u, cfg_u, (ids_b, pos_b, seg_b, imgs_b, masks_b), short_seq_len
    )

    # Perturb router gate biases on BOTH models -> unforced routing diverges strongly across both layouts.
    bias_ramp = jnp.linspace(-30.0, 30.0, int(cfg_u.num_experts), dtype=jnp.float32)
    for lid in range(1, num_layers):
      layer_u = getattr(m_u.decoder, f"layers_{lid}")
      if hasattr(layer_u, "mlp") and hasattr(layer_u.mlp, "MoeBlock_0"):
        gu = layer_u.mlp.MoeBlock_0.gate
        gu.bias.set_value(jax.device_put(gu.bias[...] + bias_ramp, gu.bias[...].sharding))
        gu.bias_vl.set_value(jax.device_put(gu.bias_vl[...] - bias_ramp, gu.bias_vl[...].sharding))
    for sub_i in range(4):
      lattr = f"layers_{sub_i}"
      if hasattr(m_s.decoder.segments_0, lattr):
        sl = getattr(m_s.decoder.segments_0, lattr)
        if hasattr(sl, "mlp") and hasattr(sl.mlp, "MoeBlock_0"):
          gs = sl.mlp.MoeBlock_0.gate
          ds = jnp.broadcast_to(bias_ramp, gs.bias[...].shape)
          gs.bias.set_value(jax.device_put(gs.bias[...] + ds, gs.bias[...].sharding))
          gs.bias_vl.set_value(jax.device_put(gs.bias_vl[...] - ds, gs.bias_vl[...].sharding))

    bad_moe = ref_moe.copy()
    for p in range(short_seq_len):
      bad_moe[1, p, -1] = np.uint16(
          next(e for e in range(int(cfg_u.num_experts)) if e not in set(bad_moe[1, p].tolist()))
      )

    for label, mdl, cfg in (("unscanned", m_u, cfg_u), ("scanned", m_s, cfg_s)):
      with self.subTest(layout=label):
        unforced = np.asarray(
            mdl(
                decoder_input_tokens=ids_b,
                decoder_positions=pos_b,
                decoder_segment_ids=seg_b,
                encoder_images=imgs_b,
                encoder_image_masks=masks_b,
                enable_dropout=False,
            )[0, :short_seq_len, :],
            dtype=np.float32,
        )
        self.assertGreater(float(np.max(np.abs(unforced - clean_logits))), 1e-2)

        def _run_replay(experts_arr: np.ndarray, tag: str, cur_mdl=mdl, cur_cfg=cfg) -> np.ndarray:
          return np.asarray(
              deepseek_v41_frozen_topk.run_frozen_topk_forward_nnx(
                  cur_mdl,
                  cur_cfg,
                  mesh,
                  experts_arr,
                  sample_name=tag,
                  ids=ids_b,
                  decoder_positions=pos_b,
                  decoder_segment_ids=seg_b,
                  images=imgs_b,
                  image_masks=masks_b,
                  seq_len=short_seq_len,
                  raw_indexer_topk=ref_idx_offset,
                  raw_indexer_layer_ids=idx_lids,
              )[0, :short_seq_len, :],
              dtype=np.float32,
          )

        forced = _run_replay(ref_moe, f"M1_{label}")
        self.assertLessEqual(float(np.max(np.asarray(fplc.per_token_kl_2d(forced, clean_logits)))), 1e-7)
        np.testing.assert_allclose(forced, clean_logits, atol=1e-4, rtol=1e-4)
        wrong = _run_replay(bad_moe, f"M1_wrong_{label}")
        self.assertGreater(float(np.max(np.abs(wrong - clean_logits))), 1e-2)


if __name__ == "__main__":
  unittest.main()
