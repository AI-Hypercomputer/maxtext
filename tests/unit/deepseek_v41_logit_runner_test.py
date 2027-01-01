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

"""CPU parity test and negative controls for `tests.utils.deepseek_v41.logit_runner`."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import pickle
import shutil
import tempfile
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import jsonlines
import numpy as np
import pytest

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.layers import attention_deepseek41
from maxtext.layers import moe
from maxtext.models import deepseek41
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from tests.utils import deepseek_v41_frozen_topk
from tests.utils import deepseek_v41_mm_testing as mm_testing
from tests.utils.deepseek_v41 import logit_runner

pytestmark = pytest.mark.cpu_only

_THRESHOLDS_JSON_PATH = Path(__file__).resolve().parents[2] / "tests/end_to_end/tpu/deepseek/v4.1-flash/thresholds.json"


def _reshard_to_abstract_mesh(model: nnx.Module, cfg: object, mesh: jax.sharding.Mesh) -> None:
  """Re-shards `nnx.Param` and `moe.MoEBiasVar` leaves onto abstract model sharding."""
  _, abs_model = model_creation_utils.create_nnx_abstract_model(cfg, mesh=mesh)
  _, p_state, b_state, rest_state = nnx.split(model, nnx.Param, moe.MoEBiasVar, ...)
  _, abs_p_state, abs_b_state, _ = nnx.split(abs_model, nnx.Param, moe.MoEBiasVar, ...)
  p_sharded = jax.tree.map(lambda a, av: jax.device_put(a, av.sharding), p_state, abs_p_state)
  b_sharded = jax.tree.map(lambda a, av: jax.device_put(a, av.sharding), b_state, abs_b_state)
  nnx.update(model, p_sharded, b_sharded, rest_state)


def _copy_unscanned_to_scanned(mt_scanned, mt_unscanned, config) -> None:
  """Copies unscanned weights and routing biases into a `scan_layers=True` model."""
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


def _build_synthetic_vl_sample(*, seed: int, seq_len: int, vocab_size: int, image_token_id: int):
  """Builds synthetic multimodal input tokens, `token_types` (`{-1, 0, 1, 2, 3}`), and patch tensor."""
  n_vit_h, n_vit_w = 7, 5
  n_llm_h, n_llm_w = math.ceil(n_vit_h / 3), math.ceil(n_vit_w / 3)
  span_types = [0]
  for _ in range(n_llm_h):
    span_types.extend([1] * n_llm_w + [2])
  span_types.append(3)
  rng = np.random.default_rng(seed)
  tokens = rng.integers(3, vocab_size - 1, size=(seq_len,), dtype=np.int32)
  tokens = np.where(tokens >= image_token_id, tokens + 1, tokens)
  token_types = np.full((seq_len,), -1, dtype=np.int32)
  start = 2
  end = start + len(span_types)
  tokens[start:end] = image_token_id
  token_types[start:end] = np.asarray(span_types, dtype=np.int32)
  valid_patch = rng.standard_normal((n_vit_h * n_vit_w, 588)).astype(np.float32)
  return tokens, token_types, valid_patch


def _capture_unscanned_mm_and_routing(model, cfg, tokens, image_mask, padded_slots):
  """Runs clean unscanned forward and captures logits + MoE/Indexer top-k routing arrays."""
  seq_len = int(tokens.shape[0])
  max_len = int(cfg.max_target_length)
  gbs = int(cfg.global_batch_size_to_train_on)
  ids_1 = np.zeros((1, max_len), dtype=np.int32)
  ids_1[0, :seq_len] = tokens
  ids_b = jnp.tile(jnp.asarray(ids_1, dtype=jnp.int32), (gbs, 1))
  pos_b = jnp.broadcast_to(jnp.arange(max_len, dtype=jnp.int32)[None, :], (gbs, max_len))
  seg_b = jnp.broadcast_to((jnp.arange(max_len) < seq_len).astype(jnp.int32)[None, :], (gbs, max_len))
  imgs_b = jnp.tile(jnp.asarray(padded_slots[None, ...], dtype=jnp.float32), (gbs, 1, 1, 1))
  masks_b = jnp.tile(jnp.asarray(image_mask[None, :], dtype=jnp.int32), (gbs, 1))

  _, _, moe_lids, _, _, idx_lids = deepseek_v41_frozen_topk._collect_decoder_moe_and_indexer_targets(  # pylint: disable=protected-access
      model.decoder, cfg
  )
  sorted_moe, sorted_idx = sorted(moe_lids), sorted(idx_lids)
  cap_moe, cap_idx = [], []
  orig_r, orig_i = moe.RoutedMoE.deepseek_routing, attention_deepseek41.DeepSeek41Indexer.__call__

  def _cap_r(self_moe, gl, pbl):
    w, idx = orig_r(self_moe, gl, pbl)
    cap_moe.append(np.asarray(idx[0, :seq_len, :], dtype=np.uint16))
    return w, idx

  def _cap_i(self_idx, x, qr, positions, shared, *, decoder_segment_ids=None):
    sc, reach, _, nc, _ = deepseek_v41_frozen_topk._compute_indexer_scores_and_reachability(  # pylint: disable=protected-access
        self_idx, x, qr, positions, shared, decoder_segment_ids=decoder_segment_ids
    )
    k = min(int(self_idx.index_topk), nc)
    ti = jax.lax.top_k(sc, k)[1]
    keep = jnp.take_along_axis(reach, ti, axis=-1)
    val = jnp.where(keep, ti.astype(jnp.int32), jnp.int32(-1))
    if k < int(self_idx.index_topk):
      val = jnp.pad(val, ((0, 0), (0, 0), (0, int(self_idx.index_topk) - k)), constant_values=-1)
    cap_idx.append(np.asarray(val[0, :seq_len, :], dtype=np.int32))
    return orig_i(self_idx, x, qr, positions, shared, decoder_segment_ids=decoder_segment_ids)

  moe.RoutedMoE.deepseek_routing = _cap_r  # type: ignore[method-assign]
  attention_deepseek41.DeepSeek41Indexer.__call__ = _cap_i  # type: ignore[method-assign]
  try:
    clean_logits = np.asarray(
        model(
            decoder_input_tokens=ids_b,
            decoder_positions=pos_b,
            decoder_segment_ids=seg_b,
            encoder_images=imgs_b,
            encoder_image_masks=masks_b,
            enable_dropout=False,
        )[0, :seq_len, :],
        dtype=np.float32,
    )
  finally:
    moe.RoutedMoE.deepseek_routing = orig_r  # type: ignore[method-assign]
    attention_deepseek41.DeepSeek41Indexer.__call__ = orig_i  # type: ignore[method-assign]

  ref_moe = np.zeros((int(cfg.num_decoder_layers), seq_len, int(cfg.num_experts_per_tok)), dtype=np.uint16)
  for idx_i, lid in enumerate(sorted_moe):
    ref_moe[lid] = cap_moe[idx_i]
  idx_0based = np.stack(cap_idx, axis=0)
  ref_idx_offset = np.where(idx_0based >= 0, idx_0based + seq_len, -1).astype(np.int32)
  return clean_logits, ref_moe, np.asarray(sorted_idx, dtype=np.int32), ref_idx_offset


class DeepSeekV41LogitRunnerTest(unittest.TestCase):
  """Parity and negative-control verification for `tests.utils.deepseek_v41.logit_runner`."""

  def setUp(self) -> None:
    super().setUp()
    self._orig_prec = jax.config.jax_default_matmul_precision
    jax.config.update("jax_default_matmul_precision", "highest")
    self.addCleanup(jax.config.update, "jax_default_matmul_precision", self._orig_prec)
    self.tmp_root = Path(tempfile.mkdtemp(prefix="ds41_lr_test_"))
    self.addCleanup(shutil.rmtree, self.tmp_root, ignore_errors=True)

  def test_logit_runner_mm_padded_slots_text_scope_and_frozen_topk_negctls(self) -> None:
    """Verifies padded MM slots, text-only scope gating, FrozenTopK replay, and vision/position negative controls."""
    num_devs = len(jax.devices())
    max_len, seq_len, vocab_size, image_token_id = 40, 36, 4096, 4000
    base_kw = {
        "param_scan_axis": 1,
        "vocab_size": vocab_size,
        "ds41_image_token_id": image_token_id,
        "base_num_decoder_layers": 4,
        "compress_ratios": [0, 2, 1, 1],
        "ds41_kv_source_layers": [1, 2],
        "ds41_index_source_layers": [1, 2, 3],
        "ds41_candidate_source_layer": 2,
        "ds41_candidate_topk_blocks": 2,
        "ds41_candidate_block_size": 2,
        "ds41_engram_layers": [1],
        "ds41_engram_compressed_vocab_size": 0,
        "tokenizer_path": mm_testing.OFFLINE_TOKENIZER_PATH,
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
        "num_hidden_layers_for_vit": 1,
        "hidden_size_for_vit": 32,
        "num_attention_heads_for_vit": 2,
        "intermediate_size_for_vit": 64,
        "dtype": "float32",
        "weight_dtype": "bfloat16",
        "dtype_mm": "float32",
        "matmul_precision": "highest",
        "remat_policy": "none",
        "ds41_activation_quant": False,
        "per_device_batch_size": 1.0,
        "ici_fsdp_parallelism": 2 if num_devs >= 2 else 1,
        "ici_expert_parallelism": 2 if num_devs >= 4 else 1,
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

    tokens_np, token_types, valid_patch = _build_synthetic_vl_sample(
        seed=99, seq_len=seq_len, vocab_size=vocab_size, image_token_id=image_token_id
    )
    rng = np.random.default_rng(1234)
    padded_4_slots = np.zeros((4, valid_patch.shape[0], valid_patch.shape[1]), dtype=np.float32)
    padded_4_slots[0] = rng.standard_normal(valid_patch.shape).astype(np.float32) * 50.0
    padded_4_slots[1] = valid_patch
    image_mask_slot1 = np.array([0, 1, 0, 0], dtype=np.int32)
    mm_logits, ref_moe, idx_lids, ref_idx_offset = _capture_unscanned_mm_and_routing(
        m_u, cfg_u, tokens_np, image_mask_slot1, padded_4_slots
    )

    # Text-only sample + mm_logit.pkl + L1.npz with FrozenTopK arrays
    text_tokens = np.where(tokens_np[:12] == image_token_id, 5, tokens_np[:12]).astype(np.int32)
    t_ids, t_seg, t_pos, _, t_len, _, _, _ = logit_runner.get_data_with_masks(
        {"prompt": "short", "tokens": text_tokens.tolist(), "logits": np.zeros((12, vocab_size), dtype=np.float32)},
        cfg_u,
    )
    text_logits = np.asarray(
        m_u(
            decoder_input_tokens=jnp.asarray(t_ids),
            decoder_positions=jnp.asarray(t_pos),
            decoder_segment_ids=jnp.asarray(t_seg),
            enable_dropout=False,
        )[0, :t_len, :],
        dtype=np.float32,
    )
    text_jsonl = self.tmp_root / "text.jsonl"
    with jsonlines.open(text_jsonl, "w") as w:
      w.write({"name": "short_prompt", "prompt": "short", "tokens": text_tokens.tolist(), "logits": text_logits.tolist()})

    mm_dir = self.tmp_root / "mm_npz"
    mm_dir.mkdir(parents=True, exist_ok=True)
    l1_payload = {
        "sample_id": np.array("L1"),
        "tokens": tokens_np,
        "logits": mm_logits,
        "patches": padded_4_slots,
        "image_masks": image_mask_slot1,
        "token_types": token_types,
        "num_images": np.array(1, dtype=np.int32),
        "ref_topk_experts": ref_moe,
        "ref_indexer_layer_ids": idx_lids,
        "ref_indexer_topk": ref_idx_offset,
    }
    np.savez(mm_dir / "L1.npz", **l1_payload)

    mm_pkl = self.tmp_root / "mm_logit.pkl"
    pkl_rec = {"sample_id": "L1", "tokens": tokens_np.tolist(), "logits": mm_logits, "token_types": token_types}
    pkl_rec.update({"encoder_images": padded_4_slots, "encoder_image_masks": image_mask_slot1, "num_images": 1})
    with open(mm_pkl, "wb") as f:
      pickle.dump([pkl_rec], f)

    def _mk_args(mm_path: str, summary_name: str, *, text_path: str = "", req_ftk: bool = False):
      return argparse.Namespace(
          atol=None,
          rtol=1e-5,
          token_size=None,
          max_kl_div=None,
          golden_logits_path=text_path,
          mm_golden_logits_path=mm_path,
          thresholds_json=_THRESHOLDS_JSON_PATH.as_posix(),
          enable_long_text_gate=False,
          require_frozen_topk_gate=req_ftk,
          max_images_per_sample=4,
          summary_json=(self.tmp_root / summary_name).as_posix(),
          hf_model_path="",
          run_hf_model=False,
          clip_logits_epsilon=None,
          skip_first_token=False,
          ckpt_type="nnx",
          trust_remote_code=True,
          reference_model="",
      )

    # 1. Passing parity across text + MM npz (FrozenTopK active) and padded-slot mm_logit.pkl on scanned & unscanned
    for label, mdl, cfg in (("unscanned", m_u, cfg_u), ("scanned", m_s, cfg_s)):
      res = logit_runner.main(
          cfg,
          _mk_args(mm_dir.as_posix(), f"ok_{label}.json", text_path=text_jsonl.as_posix(), req_ftk=True),
          preloaded_model=mdl,
      )
      self.assertTrue(res["passed"])
      self.assertTrue(res["samples"][1]["frozen_topk_gate_active"])
      self.assertLessEqual(res["samples"][1]["text_positions_metrics"]["max_kl"], 1e-6)
      res_pkl = logit_runner.main(cfg, _mk_args(mm_pkl.as_posix(), f"pkl_{label}.json"), preloaded_model=mdl)
      self.assertTrue(res_pkl["passed"])

    # 2. Scope contract: corrupting frame/all image tokens passes text gate (while surfacing in image/all metrics);
    #    corrupting any text token or last-text top-10 fails with AssertionError.
    def _run_npz(subdir: str, **overrides):
      d = self.tmp_root / subdir
      d.mkdir(parents=True, exist_ok=True)
      np.savez(d / "L1.npz", **{**l1_payload, **overrides})
      return logit_runner.main(cfg_u, _mk_args(d.as_posix(), f"{subdir}_sum.json"), preloaded_model=m_u)

    frame_logits = mm_logits.copy()
    frame_logits[np.flatnonzero(np.isin(token_types, [0, 2, 3])), 0] += 25.0
    self.assertTrue(_run_npz("bad_frame", logits=frame_logits)["passed"])

    all_img_logits = mm_logits.copy()
    all_img_logits[np.flatnonzero(token_types != -1), 0] += 25.0
    all_img_res = _run_npz("bad_all_img", logits=all_img_logits)
    self.assertTrue(all_img_res["passed"])
    self.assertGreater(all_img_res["samples"][0]["image_positions_metrics"]["max_kl"], 1.0)
    self.assertGreater(all_img_res["samples"][0]["all_positions_metrics"]["max_kl"], 1.0)

    bad_txt_logits = mm_logits.copy()
    bad_txt_logits[int(np.flatnonzero(token_types == -1)[0]), 0] += 25.0
    with self.assertRaises(AssertionError):
      _run_npz("bad_text", logits=bad_txt_logits)

    bad_top10_logits = mm_logits.copy()
    bad_top10_logits[int(np.flatnonzero(token_types == -1)[-1]), :15] += np.linspace(50.0, 40.0, 15, dtype=np.float32)
    with self.assertRaises(AssertionError):
      _run_npz("bad_top10", logits=bad_top10_logits)

    # 3. Negative control: zeroing or scaling Vision Projector fails FrozenTopK primary gate across both layouts.
    for scale in (0.0, 2.0):
      for label, mdl, cfg in (("unscanned", m_u, cfg_u), ("scanned", m_s, cfg_s)):
        proj = mdl.vision_encoder.DeepSeek41VisionProjector_0
        saved = [
            (v, v[...]) for v in (proj.w2.kernel, proj.w2.bias, proj.image_start, proj.image_end, proj.image_newline)
        ]
        for v, orig in saved:
          v.set_value(jax.device_put((orig * jnp.float32(scale)).astype(orig.dtype), orig.sharding))
        try:
          with self.assertRaises(AssertionError):
            logit_runner.main(
                cfg, _mk_args(mm_dir.as_posix(), f"proj_{scale}_{label}.json", req_ftk=True), preloaded_model=mdl
            )
        finally:
          for v, orig in saved:
            v.set_value(orig)

    # 4. Negative control: shifting <|image|> token positions by +1 fails FrozenTopK primary gate.
    sh_tok = tokens_np.copy()
    sh_tt = token_types.copy()
    sh_tok[2:], sh_tok[1] = tokens_np[1:-1], tokens_np[-1]
    sh_tt[2:], sh_tt[1] = token_types[1:-1], token_types[-1]
    shifted_dir = self.tmp_root / "mm_shifted"
    shifted_dir.mkdir(parents=True, exist_ok=True)
    np.savez(shifted_dir / "L1.npz", **{**l1_payload, "tokens": sh_tok, "token_types": sh_tt})
    for label, mdl, cfg in (("unscanned", m_u, cfg_u), ("scanned", m_s, cfg_s)):
      with self.assertRaises(AssertionError):
        logit_runner.main(
            cfg, _mk_args(shifted_dir.as_posix(), f"shifted_{label}.json", req_ftk=True), preloaded_model=mdl
        )

    # 5. Negative controls: require_frozen_topk_gate=True rejects missing metadata; all-deferred long text fails closed.
    with self.assertRaisesRegex(ValueError, "FrozenTopK"):
      logit_runner.main(cfg_u, _mk_args(mm_pkl.as_posix(), "fail_req_ftk_pkl.json", req_ftk=True), preloaded_model=m_u)
    no_ftk_dir = self.tmp_root / "mm_no_ftk"
    no_ftk_dir.mkdir(parents=True, exist_ok=True)
    np.savez(no_ftk_dir / "L1.npz", **{k: v for k, v in l1_payload.items() if k != "ref_topk_experts"})
    with self.assertRaisesRegex(ValueError, "FrozenTopK|ref_"):
      logit_runner.main(cfg_u, _mk_args(no_ftk_dir.as_posix(), "fail_no_ftk.json", req_ftk=True), preloaded_model=m_u)
    long_jsonl = self.tmp_root / "long_only.jsonl"
    with jsonlines.open(long_jsonl, "w") as w:
      w.write({"name": "long_0", "tokens": [1] * 18, "logits": np.zeros((18, vocab_size), dtype=np.float32).tolist()})
    with self.assertRaisesRegex(ValueError, "Zero gated samples"):
      logit_runner.main(
          cfg_u, _mk_args("", "fail_all_deferred.json", text_path=long_jsonl.as_posix()), preloaded_model=m_u
      )


if __name__ == "__main__":
  unittest.main()
