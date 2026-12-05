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

"""CPU unit tests and negative controls for DeepSeek-V4.1-Flash logit, masked-prefill, and FrozenTopK runners."""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import math
import pickle
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import jsonlines
import numpy as np
import pytest
import scipy.special
import transformers
from flax import nnx

from tests.utils import (  # isort: skip
    deepseek_v41_frozen_topk,
    forward_pass_logit_checker,
)
from tests.utils.deepseek_v41 import logit_runner, masked_prefill_runner
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.layers import moe
from maxtext.models import deepseek41
from maxtext.utils import maxtext_utils, model_creation_utils


class _ArrayWrapper(np.ndarray):

  def numpy(self):
    return np.asarray(self)


def _wrap(arr):
  return arr.view(_ArrayWrapper)


class _ImageInput:
  """Minimal image input container for pure JAX test harness."""

  def __init__(self, start, patches, n_vit_h, n_vit_w, img_types):
    self.start = start
    self.patches = patches
    self.n_vit_h = n_vit_h
    self.n_vit_w = n_vit_w
    self.types = img_types


class _MiniVLBatch:

  def __init__(self, input_ids, token_types, patches_bnpd, images):
    self.input_ids = _wrap(input_ids)
    self.token_types = _wrap(token_types)
    self.patches_bnpd = _wrap(patches_bnpd)
    self.images = images


class _MultimodalShim:
  """Pure-JAX compatibility shim for multimodal reference utilities when PyTorch is absent."""

  MINI_GRID_PADDED = (7, 5)
  MINI_SEQ_LEN = 40
  MultimodalTransformer = object

  @staticmethod
  def mini_model_args(**kwargs):
    """Constructs minimal model configuration arguments for testing."""
    d = {
        "dtype": "fp32",
        "max_batch_size": 2,
        "max_seq_len": 64,
        "vocab_size": 129280,
        "dim": 64,
        "moe_inter_dim": 32,
        "n_layers": 14,
        "n_mtp_layers": 0,
        "n_heads": 4,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "n_activated_experts": 2,
        "image_token_id": 129264,
    }
    d.update(kwargs)
    return types.SimpleNamespace(**d)

  @staticmethod
  def build_mini_vl_batch(
      args=None,
      *,
      grid=(7, 5),
      batch_size=1,
      seq_len=40,
      span_starts=((2,),),
      seed=0,
      **kw,
  ):
    """Builds a synthetic mini VL batch with image tokens and patch embeddings."""
    del kw
    n_vit_h, n_vit_w = grid
    n_llm_h = math.ceil(n_vit_h / 3)
    n_llm_w = math.ceil(n_vit_w / 3)

    types_list = [0]
    for _ in range(n_llm_h):
      types_list.extend([1] * n_llm_w)
      types_list.append(2)
    types_list.append(3)
    span_len = len(types_list)

    vocab_size = getattr(args, "vocab_size", 129280)
    image_token_id = getattr(args, "image_token_id", 129264)

    rng = np.random.default_rng(seed)
    input_ids = rng.integers(3, vocab_size - 1, size=(batch_size, seq_len), dtype=np.int64)
    input_ids = np.where(input_ids >= image_token_id, input_ids + 1, input_ids)
    token_types = np.full((batch_size, seq_len), -1, dtype=np.int64)

    num_images_per_sample = len(span_starts[0])
    num_patches = n_vit_h * n_vit_w
    patches_bnpd = rng.standard_normal((batch_size, num_images_per_sample, num_patches, 588)).astype(np.float32)

    images = []
    for b in range(batch_size):
      sample_imgs = []
      for img_idx, start in enumerate(span_starts[b]):
        end = start + span_len
        input_ids[b, start:end] = image_token_id
        token_types[b, start:end] = types_list
        sample_imgs.append(
            _ImageInput(
                start=start,
                patches=_wrap(patches_bnpd[b, img_idx]),
                n_vit_h=n_vit_h,
                n_vit_w=n_vit_w,
                img_types=_wrap(np.array(types_list, dtype=np.int64)),
            )
        )
      images.append(sample_imgs)

    return _MiniVLBatch(input_ids, token_types, patches_bnpd, images)


try:
  import torch

  from tests.utils.deepseek_v41.reference import multimodal

  HAS_TORCH = True
except (ImportError, ModuleNotFoundError):
  torch = None  # type: ignore[assignment]
  multimodal = _MultimodalShim  # type: ignore[assignment]
  HAS_TORCH = False

from tests.utils import deepseek_v41_mm_testing as mm_testing

_REPO_ROOT = Path(__file__).resolve().parents[2]
_THRESHOLDS_JSON_PATH = _REPO_ROOT / "tests/end_to_end/tpu/deepseek/v4.1-flash/thresholds.json"


def _reshard_model_to_abstract_mesh(model: Any, config: Any, mesh: jax.sharding.Mesh) -> None:
  """Re-shards all `nnx.Param` and `moe.MoEBiasVar` leaves onto `create_nnx_abstract_model(config, mesh=mesh)`."""
  _, abs_model = model_creation_utils.create_nnx_abstract_model(config, mesh=mesh)
  _, p_state, b_state, rest_state = nnx.split(model, nnx.Param, moe.MoEBiasVar, ...)
  _, abs_p_state, abs_b_state, _ = nnx.split(abs_model, nnx.Param, moe.MoEBiasVar, ...)

  def _put_leaf(arr: Any, aval: Any) -> Any:
    return jax.device_put(arr, aval.sharding)

  p_sharded = jax.tree.map(_put_leaf, p_state, abs_p_state)
  b_sharded = jax.tree.map(_put_leaf, b_state, abs_b_state)
  nnx.update(model, p_sharded, b_sharded, rest_state)


def _perturb_row_to_target_kl(row_logits: np.ndarray, target_kl: float) -> np.ndarray:
  """Perturbs argmax logit in a copy of 1D `row_logits` via bisection to reach `KL(perturbed || orig) ~= target_kl`."""
  orig = np.asarray(row_logits, dtype=np.float32)
  argmax_idx = int(np.argmax(orig))
  orig_j = jnp.asarray(orig[None, :], dtype=jnp.float32)
  lo, hi = 0.0, 25.0
  best = orig.copy()
  for _ in range(32):
    mid = 0.5 * (lo + hi)
    cand = orig.copy()
    cand[argmax_idx] = orig[argmax_idx] + np.float32(mid)
    kl_val = float(
        masked_prefill_runner._compute_per_token_kl(  # pylint: disable=protected-access
            jnp.asarray(cand[None, :], dtype=jnp.float32), orig_j
        )[0]
    )
    best = cand
    if kl_val < target_kl:
      lo = mid
    else:
      hi = mid
  return best


def _copy_unscanned_to_scanned(mt_scanned: Any, mt_unscanned: Any, config: Any) -> None:
  """Copies weights from an unscanned MaxText model into a scanned MaxText model."""
  if config.use_multimodal:
    _, v_p, v_b, _ = nnx.split(mt_unscanned.vision_encoder, nnx.Param, moe.MoEBiasVar, ...)
    nnx.update(mt_scanned.vision_encoder, v_p, v_b)
  mt_scanned.token_embedder.embedding[...] = mt_unscanned.token_embedder.embedding[...]
  mt_scanned.decoder.decoder_norm.scale[...] = mt_unscanned.decoder.decoder_norm.scale[...]
  mt_scanned.decoder.logits_dense.kernel[...] = mt_unscanned.decoder.logits_dense.kernel[...]

  specs = deepseek41.build_layer_specs(config)
  scan_axis = config.param_scan_axis
  for k, segment in enumerate(deepseek41.build_segments(config)):
    group_params = []
    group_biases = []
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
        unscanned_layer = getattr(mt_unscanned.decoder, f"layers_{layer_idx}")
        _, p_state, b_state, _ = nnx.split(unscanned_layer, nnx.Param, moe.MoEBiasVar, ...)
        nnx.update(getattr(tmp_block, f"layers_{j}"), p_state, b_state)
      _, p_state, b_state, _ = nnx.split(tmp_block, nnx.Param, moe.MoEBiasVar, ...)
      group_params.append(nnx.to_pure_dict(p_state))
      group_biases.append(nnx.to_pure_dict(b_state))

    def _stack_param_leaves(*leaves: jax.Array) -> jax.Array:
      stacked = jnp.stack(leaves, axis=0)
      return jnp.moveaxis(stacked, 0, scan_axis) if stacked.ndim > scan_axis else stacked

    def _stack_bias_leaves(*leaves: jax.Array) -> jax.Array:
      return jnp.stack(leaves, axis=0)

    stacked_params = jax.tree.map(_stack_param_leaves, group_params[0], *group_params[1:])
    stacked_biases = jax.tree.map(_stack_bias_leaves, group_biases[0], *group_biases[1:])
    stack = getattr(mt_scanned.decoder, f"segments_{k}")
    graphdef, s_params, s_biases, s_other = nnx.split(stack, nnx.Param, moe.MoEBiasVar, ...)
    nnx.replace_by_pure_dict(s_params, stacked_params)
    nnx.replace_by_pure_dict(s_biases, stacked_biases)
    setattr(mt_scanned.decoder, f"segments_{k}", nnx.merge(graphdef, s_params, s_biases, s_other))


@pytest.mark.cpu_only
@pytest.mark.scheduled_only
class DeepSeekV41MultimodalE2EChecksTest(unittest.TestCase):
  """Verifies DeepSeek-V4.1 logit, masked-prefill, and FrozenTopK runners and negative controls."""

  @classmethod
  def setUpClass(cls) -> None:
    cls._orig_matmul_precision = jax.config.jax_default_matmul_precision
    jax.config.update("jax_default_matmul_precision", "highest")
    cls.addClassCleanup(jax.config.update, "jax_default_matmul_precision", cls._orig_matmul_precision)
    cls.tmp_root = Path(tempfile.mkdtemp(prefix="ds41_mm_unit_"))
    cls.addClassCleanup(shutil.rmtree, cls.tmp_root, ignore_errors=True)
    if HAS_TORCH:
      cls.tokenizer = transformers.AutoTokenizer.from_pretrained(mm_testing.TOKENIZER_PATH)
      cls.ref_args = multimodal.mini_model_args()
      cls.ref_mm = multimodal.build_multimodal_model(cls.ref_args, tokenizer=cls.tokenizer)
      multimodal.init_mini_reference(cls.ref_mm, seed=42)
      for layer in cls.ref_mm.layers:
        with torch.no_grad():
          layer.ffn.gate.bias.copy_(torch.linspace(-0.05, 0.05, cls.ref_args.n_routed_experts, dtype=torch.float32))
          if layer.ffn.gate.bias_vl is not None:
            layer.ffn.gate.bias_vl.copy_(torch.linspace(0.1, -0.1, cls.ref_args.n_routed_experts, dtype=torch.float32))
      with torch.no_grad():
        for name, param in cls.ref_mm.named_parameters():
          if name.endswith(".ffn.gate.bias") or name.endswith(".ffn.gate.bias_vl"):
            param.copy_(param.to(torch.float32))
          else:
            param.copy_(param.to(torch.bfloat16).to(torch.float32))

    else:
      cls.tokenizer = None
      cls.ref_args = _MultimodalShim.mini_model_args()
      cls.ref_mm = None

    num_devices = len(jax.devices())
    fsdp_par = 2 if num_devices >= 2 else 1
    ep_par = 2 if num_devices >= 4 else 1
    max_target_len = multimodal.MINI_SEQ_LEN if multimodal is not None else 40
    tok_kw = (
        {}
        if HAS_TORCH
        else {
            "tokenizer_path": mm_testing.OFFLINE_TOKENIZER_PATH,
            "ds41_engram_compressed_vocab_size": 0,
        }
    )
    cls.cfg_unscanned = mm_testing.mini_vision_maxtext_config(
        scan_layers=False,
        dtype="float32",
        weight_dtype="bfloat16",
        dtype_mm="float32",
        matmul_precision="highest",
        remat_policy="none",
        ds41_activation_quant=False,
        per_device_batch_size=1.0,
        ici_fsdp_parallelism=fsdp_par,
        ici_expert_parallelism=ep_par,
        max_target_length=max_target_len,
        **tok_kw,
    )
    cls.mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cls.cfg_unscanned), cls.cfg_unscanned.mesh_axes)
    cls.mt_unscanned = model_creation_utils.from_config(
        cls.cfg_unscanned,
        mesh=cls.mesh,
        rngs=nnx.Rngs(params=0),
        model_mode=MODEL_MODE_TRAIN,
    )
    if HAS_TORCH:
      mm_testing.copy_full_multimodal_model(cls.mt_unscanned, cls.ref_mm, cls.cfg_unscanned, jnp.bfloat16)
    _reshard_model_to_abstract_mesh(cls.mt_unscanned, cls.cfg_unscanned, cls.mesh)

    cls.cfg_scanned = mm_testing.mini_vision_maxtext_config(
        scan_layers=True,
        dtype="float32",
        weight_dtype="bfloat16",
        dtype_mm="float32",
        matmul_precision="highest",
        remat_policy="none",
        ds41_activation_quant=False,
        per_device_batch_size=1.0,
        ici_fsdp_parallelism=fsdp_par,
        ici_expert_parallelism=ep_par,
        max_target_length=max_target_len,
        **tok_kw,
    )
    cls.mt_scanned = model_creation_utils.from_config(
        cls.cfg_scanned,
        mesh=cls.mesh,
        rngs=nnx.Rngs(params=0),
        model_mode=MODEL_MODE_TRAIN,
    )
    if HAS_TORCH:
      mm_testing.copy_full_multimodal_model(cls.mt_scanned, cls.ref_mm, cls.cfg_scanned, jnp.bfloat16)
    else:
      _copy_unscanned_to_scanned(cls.mt_scanned, cls.mt_unscanned, cls.cfg_scanned)
    _reshard_model_to_abstract_mesh(cls.mt_scanned, cls.cfg_scanned, cls.mesh)

  @classmethod
  def tearDownClass(cls) -> None:
    jax.config.update("jax_default_matmul_precision", cls._orig_matmul_precision)
    shutil.rmtree(cls.tmp_root, ignore_errors=True)

  _text_gate_ctx_cache: dict[str, Any] | None = None
  _mm_slot_fixture_cache: dict[tuple[int, int, float], dict[str, Any]] = {}

  def _make_fwd_args(self, **overrides: Any) -> argparse.Namespace:
    """Builds default `logit_runner` CLI arguments with optional overrides."""
    defaults: dict[str, Any] = {
        "atol": None,
        "rtol": 1e-5,
        "token_size": None,
        "max_kl_div": 5e-3,
        "golden_logits_path": "",
        "mm_golden_logits_path": "",
        "thresholds_json": _THRESHOLDS_JSON_PATH.as_posix(),
        "enable_long_text_gate": False,
        "max_images_per_sample": 4,
        "summary_json": "",
        "hf_model_path": "",
        "run_hf_model": False,
        "output_logits_path": "",
        "gcs_output_logits_path": "",
        "clip_logits_epsilon": None,
        "skip_first_token": False,
        "ckpt_type": "nnx",
        "trust_remote_code": True,
        "reference_model": "",
        "require_frozen_topk_gate": False,
        "router_agreement_ulp_multiplier": deepseek_v41_frozen_topk.DEFAULT_ROUTER_AGREEMENT_ULP_MULTIPLIER,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)

  def _make_mp_args(self, **overrides: Any) -> argparse.Namespace:
    """Builds default `masked_prefill_runner` CLI arguments with optional overrides."""
    defaults: dict[str, Any] = {
        "atol": None,
        "min_cos_sim": 0.999,
        "token_size": None,
        "max_kl_div": 0.08,
        "golden_logits_path": "",
        "mm_golden_dir": "",
        "max_images_per_sample": 4,
        "output_json": "",
        "thresholds_json": _THRESHOLDS_JSON_PATH.as_posix(),
        "hf_model_path": "",
        "run_hf_model": False,
        "reference_model": "",
        "output_logits_path": "",
        "gcs_output_logits_path": "",
        "clip_logits_epsilon": None,
        "enforce_length_bucket_gates": True,
        "skip_first_token": False,
        "ckpt_type": "nnx",
        "trust_remote_code": True,
        "allow_reference_tie_branches": False,
        "tie_branch_dir": "",
        "tie_branch_max_ulp": 8.0,
        "require_frozen_topk_gate": False,
        "router_agreement_ulp_multiplier": deepseek_v41_frozen_topk.DEFAULT_ROUTER_AGREEMENT_ULP_MULTIPLIER,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)

  def _build_mm_slot_fixture(self, *, seed: int = 99, active_slot: int = 1, noise_scale: float = 50.0) -> dict[str, Any]:
    """Builds and caches a mini VL batch with 4 patch slots (`active_slot` valid) and reference logits."""
    cache_key = (int(seed), int(active_slot), float(noise_scale))
    if cache_key in type(self)._mm_slot_fixture_cache:
      return type(self)._mm_slot_fixture_cache[cache_key]
    batch = multimodal.build_mini_vl_batch(
        self.ref_args,
        grid=multimodal.MINI_GRID_PADDED,
        batch_size=1,
        span_starts=((2,),),
        seed=seed,
    )
    tokens_np = batch.input_ids.numpy().astype(np.int32)[0]
    valid_patch_0 = batch.patches_bnpd.numpy().astype(np.float32)[0]
    token_types = batch.token_types.numpy().astype(np.int32)[0]
    img_tok_id = int(self.cfg_unscanned.ds41_image_token_id)
    rng = np.random.default_rng(1234 if active_slot == 1 else 2026)
    padded_slots = np.zeros((4, valid_patch_0.shape[1], valid_patch_0.shape[2]), dtype=np.float32)
    for slot_idx in range(4):
      if slot_idx == active_slot:
        padded_slots[slot_idx] = valid_patch_0[0]
      else:
        padded_slots[slot_idx] = rng.standard_normal(valid_patch_0[0].shape).astype(np.float32) * noise_scale
    image_masks = np.zeros((4,), dtype=np.int32)
    image_masks[active_slot] = 1
    ids_j = jnp.asarray(tokens_np[None, :], dtype=jnp.int32)
    pos_j = jnp.arange(tokens_np.shape[0], dtype=jnp.int32)[None, :]
    seg_j = jnp.ones_like(ids_j, dtype=jnp.int32)
    mm_logits = np.asarray(
        self.mt_unscanned(
            decoder_input_tokens=ids_j,
            decoder_positions=pos_j,
            decoder_segment_ids=seg_j,
            encoder_images=jnp.asarray(padded_slots[None, ...], dtype=jnp.float32),
            encoder_image_masks=jnp.asarray(image_masks[None, :], dtype=jnp.int32),
            enable_dropout=False,
        )[0],
        dtype=np.float32,
    )
    text_tokens = np.where(tokens_np[:12] == img_tok_id, 5, tokens_np[:12]).astype(np.int32)
    t_ids, t_seg, t_pos, _, t_seq_len, _, _, _ = logit_runner.get_data_with_masks(
        {
            "prompt": "short_text_prompts",
            "tokens": text_tokens.tolist(),
            "logits": np.zeros((int(text_tokens.shape[0]), int(mm_logits.shape[-1])), dtype=np.float32),
        },
        self.cfg_unscanned,
    )
    text_logits = np.asarray(
        self.mt_unscanned(
            decoder_input_tokens=jnp.asarray(t_ids, dtype=jnp.int32),
            decoder_positions=jnp.asarray(t_pos, dtype=jnp.int32),
            decoder_segment_ids=jnp.asarray(t_seg, dtype=jnp.int32),
            encoder_images=None,
            encoder_image_masks=None,
            enable_dropout=False,
        )[0, :t_seq_len, :],
        dtype=np.float32,
    )
    fixture = {
        "tokens_np": tokens_np,
        "valid_patch_0": valid_patch_0,
        "token_types": token_types,
        "img_tok_id": img_tok_id,
        "padded_slots": padded_slots,
        "image_masks": image_masks,
        "mm_logits": mm_logits,
        "text_tokens": text_tokens,
        "text_logits": text_logits,
    }
    type(self)._mm_slot_fixture_cache[cache_key] = fixture
    return fixture

  def _run_fwd_single_npz(
      self,
      npz_subdir: str,
      *,
      use_text_path: bool = False,
      max_kl_div_override: float | None = 5e-3,
      base_dir: Path | None = None,
      **npz_kwargs: Any,
  ) -> dict[str, Any]:
    """Runs `logit_runner.main` on a single staged `.npz` file."""
    d = (base_dir if base_dir is not None else self.tmp_root) / npz_subdir
    d.mkdir(parents=True, exist_ok=True)
    f_path = d / "case.npz"
    np.savez(f_path, **npz_kwargs)
    local_args = self._make_fwd_args(
        max_kl_div=max_kl_div_override,
        summary_json=(d / "summary.json").as_posix(),
        golden_logits_path=f_path.as_posix() if use_text_path else "",
        mm_golden_logits_path="" if use_text_path else d.as_posix(),
    )
    return logit_runner.main(self.cfg_unscanned, local_args, preloaded_model=self.mt_unscanned)

  def _run_mp_single_npz(
      self,
      npz_subdir: str,
      *,
      use_text_path: bool = False,
      enforce_buckets: bool = True,
      max_kl_override: float = 0.08,
      **npz_kwargs: Any,
  ) -> Any:
    """Runs `masked_prefill_runner._main_impl` on a single staged `.npz` file."""
    d = self.tmp_root / npz_subdir
    d.mkdir(parents=True, exist_ok=True)
    f_path = d / "case.npz"
    np.savez(f_path, **npz_kwargs)
    local_args = self._make_mp_args(
        enforce_length_bucket_gates=enforce_buckets,
        max_kl_div=max_kl_override,
        output_json=(d / "summary.json").as_posix(),
        golden_logits_path=f_path.as_posix() if use_text_path else "",
        mm_golden_dir="" if use_text_path else d.as_posix(),
    )
    return masked_prefill_runner._main_impl(  # pylint: disable=protected-access
        self.cfg_unscanned,
        local_args,
        preloaded_model=self.mt_unscanned,
    )

  def test_logit_runner_mm_padded_slots_and_tier_routing(self) -> None:
    """Tests merged text+MM verification in `logit_runner` and `encoder_image_masks` routing."""
    batch = multimodal.build_mini_vl_batch(
        self.ref_args,
        grid=multimodal.MINI_GRID_PADDED,
        batch_size=1,
        span_starts=((2,),),
        seed=99,
    )
    tokens_np = batch.input_ids.numpy().astype(np.int32)[0]
    valid_patch_0 = batch.patches_bnpd.numpy().astype(np.float32)[0]  # [1, 35, 588]
    img_tok_id = int(self.cfg_unscanned.ds41_image_token_id)
    token_types = batch.token_types.numpy().astype(np.int32)[0]
    self.assertEqual(set(np.unique(token_types).tolist()), {-1, 0, 1, 2, 3})
    self.assertTrue(np.array_equal(token_types >= 0, tokens_np == img_tok_id))

    rng = np.random.default_rng(1234)
    fwd_dir = self.tmp_root / "fwd_checker_case"
    fwd_dir.mkdir(parents=True, exist_ok=True)

    # 1. Explicit test of padded-slot multimodal `mm_logit.pkl` entry (`encoder_images` [4, P, 588],
    #    `encoder_image_masks=[1, 0, 0, 0]`, `num_images=1`, `sample_id="L1"`, no `patches` or `name` key).
    u6a_pkl_patches = np.zeros((4, valid_patch_0.shape[1], valid_patch_0.shape[2]), dtype=np.float32)
    u6a_pkl_patches[0] = valid_patch_0[0]
    u6a_pkl_patches[1:] = (
        rng.standard_normal((3, valid_patch_0.shape[1], valid_patch_0.shape[2])).astype(np.float32) * 25.0
    )
    u6a_pkl_mask = np.array([1, 0, 0, 0], dtype=np.int32)

    ids_j = jnp.asarray(tokens_np[None, :], dtype=jnp.int32)
    pos_j = jnp.arange(tokens_np.shape[0], dtype=jnp.int32)[None, :]
    seg_j = jnp.ones_like(ids_j, dtype=jnp.int32)
    pkl_logits = np.asarray(
        self.mt_unscanned(
            decoder_input_tokens=ids_j,
            decoder_positions=pos_j,
            decoder_segment_ids=seg_j,
            encoder_images=jnp.asarray(u6a_pkl_patches[None, ...], dtype=jnp.float32),
            encoder_image_masks=jnp.asarray(u6a_pkl_mask[None, :], dtype=jnp.int32),
            enable_dropout=False,
        )[0],
        dtype=np.float32,
    )
    u6a_pkl_entry = {
        "sample_id": "L1",
        "prompt": "L1 prompt",
        "tokens": tokens_np.tolist(),
        "logits": pkl_logits,
        "token_types": token_types,
        "encoder_images": u6a_pkl_patches,
        "encoder_image_masks": u6a_pkl_mask,
        "pixel_values": u6a_pkl_patches,
        "grid_hw": np.array([[6, 6]], dtype=np.int32),
        "num_images": 1,
    }
    _, _, _, _, _, pkl_imgs, pkl_masks, _ = logit_runner.get_data_with_masks(
        u6a_pkl_entry, self.cfg_unscanned, max_images_per_sample=4
    )
    self.assertIsNotNone(pkl_imgs)
    self.assertIsNotNone(pkl_masks)
    self.assertTrue(np.all(np.asarray(pkl_masks)[:, 0] == 1))
    self.assertTrue(np.all(np.asarray(pkl_masks)[:, 1:] == 0))

    mm_logit_pkl_path = fwd_dir / "mm_logit.pkl"
    with open(mm_logit_pkl_path, "wb") as f:
      pickle.dump([u6a_pkl_entry], f)

    # 2. Build L1 .npz with 4 patch slots where slot 0 has large dummy noise (masked out by image_masks=[0, 1, 0, 0])
    #    and slot 1 holds the 1 valid image (`sum(image_masks) == num_images == 1`). If forward_pass_logit_checker
    #    drops encoder_image_masks, slot 0 noise is merged into the <|image|> span instead of slot 1, causing a
    #    massive KL divergence failure.
    padded_4_slots = np.zeros((4, valid_patch_0.shape[1], valid_patch_0.shape[2]), dtype=np.float32)
    padded_4_slots[0] = rng.standard_normal(valid_patch_0[0].shape).astype(np.float32) * 50.0
    padded_4_slots[1] = valid_patch_0[0]
    image_mask_slot1 = np.array([0, 1, 0, 0], dtype=np.int32)

    imgs_j = jnp.asarray(padded_4_slots[None, ...], dtype=jnp.float32)
    masks_j = jnp.asarray(image_mask_slot1[None, :], dtype=jnp.int32)

    mm_logits = np.asarray(
        self.mt_unscanned(
            decoder_input_tokens=ids_j,
            decoder_positions=pos_j,
            decoder_segment_ids=seg_j,
            encoder_images=imgs_j,
            encoder_image_masks=masks_j,
            enable_dropout=False,
        )[0],
        dtype=np.float32,
    )

    text_tokens = np.where(tokens_np[:12] == img_tok_id, 5, tokens_np[:12]).astype(np.int32)
    t_ids, t_seg, t_pos, _, t_seq_len, _, _, _ = logit_runner.get_data_with_masks(
        {
            "prompt": "short_text_prompts",
            "tokens": text_tokens.tolist(),
            "logits": np.zeros((int(text_tokens.shape[0]), int(mm_logits.shape[-1])), dtype=np.float32),
        },
        self.cfg_unscanned,
    )
    text_logits = np.asarray(
        self.mt_unscanned(
            decoder_input_tokens=jnp.asarray(t_ids, dtype=jnp.int32),
            decoder_positions=jnp.asarray(t_pos, dtype=jnp.int32),
            decoder_segment_ids=jnp.asarray(t_seg, dtype=jnp.int32),
            encoder_images=None,
            encoder_image_masks=None,
            enable_dropout=False,
        )[0, :t_seq_len, :],
        dtype=np.float32,
    )

    text_jsonl = fwd_dir / "text_goldens.jsonl"
    with jsonlines.open(text_jsonl, "w") as writer:
      writer.write(
          {
              "name": "short_text_prompts",
              "prompt": "short_text_prompts",
              "tokens": text_tokens.tolist(),
              "logits": text_logits.tolist(),
          }
      )

    mm_npz_dir = fwd_dir / "mm_npz"
    mm_npz_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        mm_npz_dir / "L1.npz",
        sample_id=np.array("L1"),
        tokens=tokens_np,
        logits=mm_logits,
        patches=padded_4_slots,
        image_masks=image_mask_slot1,
        grid_hw=np.array([[6, 6]], dtype=np.int32),
        token_types=token_types,
        num_images=np.array(1, dtype=np.int32),
    )

    summary_json = fwd_dir / "summary.json"
    test_args = argparse.Namespace(
        atol=None,
        rtol=1e-5,
        token_size=None,
        max_kl_div=5e-3,
        golden_logits_path=text_jsonl.as_posix(),
        mm_golden_logits_path=mm_npz_dir.as_posix(),
        thresholds_json=_THRESHOLDS_JSON_PATH.as_posix(),
        enable_long_text_gate=False,
        max_images_per_sample=4,
        summary_json=summary_json.as_posix(),
        hf_model_path="",
        run_hf_model=False,
        output_logits_path="",
        gcs_output_logits_path="",
        clip_logits_epsilon=None,
        skip_first_token=False,
        ckpt_type="nnx",
        trust_remote_code=True,
        reference_model="",
    )

    summary = logit_runner.main(
        self.cfg_unscanned,
        test_args,
        preloaded_model=self.mt_unscanned,
    )
    expected_img_tokens = int(np.sum(token_types >= 0))
    expected_txt_tokens = int(np.sum(token_types == -1))
    self.assertGreater(expected_img_tokens, int(np.sum(token_types == 1)))
    self.assertIsNotNone(summary)
    self.assertTrue(summary["passed"])
    self.assertTrue(summary["all_passed"])
    self.assertTrue(summary["text_only_summary"]["all_passed"])
    self.assertTrue(summary["multimodal_summary"]["all_passed"])
    self.assertEqual(summary["multimodal_summary"]["total_image_tokens"], expected_img_tokens)
    txt_rec = summary["samples"][0]
    self.assertEqual(txt_rec["image_token_count"], 0)
    self.assertEqual(txt_rec["text_token_count"], int(text_tokens.shape[0]))
    mm_rec = summary["samples"][1]
    self.assertEqual(mm_rec["name"], "L1")
    self.assertEqual(mm_rec["tier"], "mm_short_prompts")
    self.assertTrue(mm_rec["is_multimodal"])
    self.assertEqual(mm_rec["image_token_count"], expected_img_tokens)
    self.assertEqual(mm_rec["text_token_count"], expected_txt_tokens)
    self.assertEqual(mm_rec["all_positions_metrics"]["seq_len"], int(tokens_np.shape[0]))
    self.assertLessEqual(mm_rec["all_positions_metrics"]["max_kl"], 1e-6)
    self.assertEqual(mm_rec["all_positions_metrics"]["last_token_top10_matches"], 10)
    self.assertTrue(mm_rec["all_positions_gates"]["last_token_top10_matches_pass"])
    self.assertIsNotNone(mm_rec["text_positions_metrics"])
    self.assertEqual(mm_rec["text_positions_metrics"]["seq_len"], expected_txt_tokens)
    self.assertLessEqual(mm_rec["text_positions_metrics"]["max_kl"], 1e-6)
    self.assertIsNotNone(mm_rec["image_positions_metrics"])
    self.assertEqual(mm_rec["image_positions_metrics"]["seq_len"], expected_img_tokens)
    self.assertLessEqual(mm_rec["image_positions_metrics"]["max_kl"], 1e-6)
    self.assertEqual(
        mm_rec["frozen_topk_diagnostic"],
        {"ran": False, "reason": "text_positions_passed"},
    )

    # Verify padded-slot multimodal `mm_logit.pkl` end-to-end through `logit_runner.main`.
    pkl_args = copy.copy(test_args)
    pkl_args.golden_logits_path = ""
    pkl_args.mm_golden_logits_path = mm_logit_pkl_path.as_posix()
    summary_pkl = logit_runner.main(
        self.cfg_unscanned,
        pkl_args,
        preloaded_model=self.mt_unscanned,
    )
    self.assertIsNotNone(summary_pkl)
    self.assertTrue(summary_pkl["all_passed"])
    self.assertEqual(summary_pkl["samples"][0]["name"], "L1")
    self.assertEqual(summary_pkl["samples"][0]["tier"], "mm_short_prompts")

    # Verify short (<= 16) vs long (> 16) threshold tier routing.
    with open(_THRESHOLDS_JSON_PATH, "r", encoding="utf-8") as f:
      thresholds_cfg = json.load(f)
    t_short, spec_short = logit_runner.select_forward_threshold_spec(
        thresholds_cfg, sample_name="short_prompt", seq_len=12, is_mm_sample=False
    )
    self.assertEqual(t_short, "short_text_prompts")
    self.assertEqual(spec_short["max_kl"], 2e-7)
    t_long, spec_long = logit_runner.select_forward_threshold_spec(
        thresholds_cfg, sample_name="long_prompt", seq_len=462, is_mm_sample=False
    )
    self.assertEqual(t_long, "long_text_prompts")
    self.assertEqual(spec_long["max_kl"], 0.0212)

  def test_logit_runner_mm_token_types_and_mask_validation(self) -> None:
    """Tests logit_runner negative controls on corrupted logits, token_types, and image_masks."""
    fx = self._build_mm_slot_fixture(seed=99, active_slot=1, noise_scale=50.0)
    tokens_np, valid_patch_0, token_types = (
        fx["tokens_np"],
        fx["valid_patch_0"],
        fx["token_types"],
    )
    padded_4_slots, image_mask_slot1, mm_logits = fx["padded_slots"], fx["image_masks"], fx["mm_logits"]
    text_tokens, text_logits = fx["text_tokens"], fx["text_logits"]
    fwd_dir = self.tmp_root / "fwd_checker_neg_validation"
    fwd_dir.mkdir(parents=True, exist_ok=True)
    test_args = self._make_fwd_args(summary_json=(fwd_dir / "summary.json").as_posix())
    _run_fwd_single_npz = self._run_fwd_single_npz
    # Negative control 1: corrupted golden logits must fail KL gate.
    corrupt_npz_dir = fwd_dir / "mm_npz_corrupt"
    corrupt_npz_dir.mkdir(parents=True, exist_ok=True)
    bad_logits = mm_logits.copy()
    bad_logits[:, 0] += 25.0
    np.savez(
        corrupt_npz_dir / "L1.npz",
        sample_id=np.array("L1"),
        tokens=tokens_np,
        logits=bad_logits,
        patches=padded_4_slots,
        image_masks=image_mask_slot1,
        grid_hw=np.array([[6, 6]], dtype=np.int32),
        token_types=token_types,
        num_images=np.array(1, dtype=np.int32),
    )
    bad_args = copy.copy(test_args)
    bad_args.mm_golden_logits_path = corrupt_npz_dir.as_posix()
    with self.assertRaises(AssertionError):
      logit_runner.main(
          self.cfg_unscanned,
          bad_args,
          preloaded_model=self.mt_unscanned,
      )

    # Negative control 2: mismatched token_types length raises ValueError.
    bad_tt_dir = fwd_dir / "mm_npz_bad_tt"
    bad_tt_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        bad_tt_dir / "L1.npz",
        sample_id=np.array("L1"),
        tokens=tokens_np,
        logits=mm_logits,
        patches=padded_4_slots,
        image_masks=image_mask_slot1,
        grid_hw=np.array([[6, 6]], dtype=np.int32),
        token_types=token_types[:-3],
        num_images=np.array(1, dtype=np.int32),
    )
    bad_tt_args = copy.copy(test_args)
    bad_tt_args.mm_golden_logits_path = bad_tt_dir.as_posix()
    with self.assertRaises((ValueError, SystemExit)) as cm:
      logit_runner.main(
          self.cfg_unscanned,
          bad_tt_args,
          preloaded_model=self.mt_unscanned,
      )
    if isinstance(cm.exception, SystemExit):
      self.assertEqual(cm.exception.code, 42)

    # Negative control 3: sum(image_masks) != num_images raises ValueError.
    with self.assertRaises(ValueError):
      logit_runner.prepare_ds41_mm_inputs(
          {
              "sample_id": "L1",
              "patches": padded_4_slots,
              "image_masks": np.array([1, 1, 0, 0], dtype=np.int32),
              "num_images": 1,
          },
          4,
          max_images_per_sample=4,
      )

    # Multimodal sample with missing token_types raises ValueError.
    with self.assertRaises(ValueError):
      _run_fwd_single_npz(
          "neg_missing_tt",
          sample_id=np.array("L1"),
          tokens=tokens_np,
          logits=mm_logits,
          patches=padded_4_slots,
          image_masks=image_mask_slot1,
          num_images=np.array(1, dtype=np.int32),
      )

    # Out-of-range (4, -2) and non-integer (float32, bool) token_types raise ValueError naming {-1, 0, 1, 2, 3}.
    for bad_label, bad_tt_arr in (
        ("above_max_4", np.where(np.arange(token_types.shape[0]) == 0, 4, token_types).astype(np.int32)),
        ("below_min_neg2", np.where(np.arange(token_types.shape[0]) == 0, -2, token_types).astype(np.int32)),
        ("float32_dtype", token_types.astype(np.float32)),
        ("bool_dtype", (token_types >= 0)),
    ):
      with self.subTest(fwd_bad_tt=bad_label):
        with self.assertRaisesRegex(ValueError, r"\{-1, 0, 1, 2, 3\}"):
          _run_fwd_single_npz(
              f"neg_invalid_tt_{bad_label}",
              sample_id=np.array("L1"),
              tokens=tokens_np,
              logits=mm_logits,
              patches=padded_4_slots,
              image_masks=image_mask_slot1,
              token_types=bad_tt_arr,
              num_images=np.array(1, dtype=np.int32),
          )

    # Mismatch between token_types >= 0 and tokens == ds41_image_token_id raises ValueError.
    first_txt_pos = int(np.flatnonzero(token_types == -1)[0])
    first_img_pos = int(np.flatnonzero(token_types >= 0)[0])
    tt_txt_marked_img = token_types.copy()
    tt_txt_marked_img[first_txt_pos] = 0
    tt_img_marked_txt = token_types.copy()
    tt_img_marked_txt[first_img_pos] = -1
    for mismatch_name, bad_align_tt in (
        ("text_marked_img_start", tt_txt_marked_img),
        ("img_marked_text", tt_img_marked_txt),
    ):
      with self.subTest(fwd_align_mismatch=mismatch_name):
        with self.assertRaisesRegex(ValueError, "ds41_image_token_id"):
          _run_fwd_single_npz(
              f"neg_align_mismatch_{mismatch_name}",
              sample_id=np.array("L1"),
              tokens=tokens_np,
              logits=mm_logits,
              patches=padded_4_slots,
              image_masks=image_mask_slot1,
              token_types=bad_align_tt,
              num_images=np.array(1, dtype=np.int32),
          )

    # Multimodal sample with all-1 token_types (no -1 text positions) raises ValueError.
    with self.assertRaises(ValueError):
      _run_fwd_single_npz(
          "neg_all_one_tt",
          sample_id=np.array("L1"),
          tokens=tokens_np,
          logits=mm_logits,
          patches=padded_4_slots,
          image_masks=image_mask_slot1,
          token_types=np.ones_like(token_types, dtype=np.int32),
          num_images=np.array(1, dtype=np.int32),
      )

    # Text-only sample (_has_ds41_mm_images == False) declaring token_types >= 0 (0 or 1) raises ValueError.
    for bad_txt_label in (0, 1):
      text_bad_tt = np.full((int(text_tokens.shape[0]),), -1, dtype=np.int32)
      text_bad_tt[0] = bad_txt_label
      with self.assertRaises(ValueError):
        _run_fwd_single_npz(
            f"neg_text_with_img_tt_{bad_txt_label}",
            sample_id=np.array("short_text_prompts"),
            tokens=text_tokens,
            logits=text_logits,
            token_types=text_bad_tt,
        )

    # Non-binary image_masks ([-1, 2, 0, 0] with num_images=1) raises ValueError.
    with self.assertRaises(ValueError):
      logit_runner.prepare_ds41_mm_inputs(
          {
              "sample_id": "L1",
              "patches": padded_4_slots,
              "image_masks": np.array([-1, 2, 0, 0], dtype=np.int32),
              "num_images": 1,
          },
          4,
          max_images_per_sample=4,
      )
    with self.assertRaises(ValueError):
      _run_fwd_single_npz(
          "neg_nonbinary_mask",
          sample_id=np.array("L1"),
          tokens=tokens_np,
          logits=mm_logits,
          patches=padded_4_slots,
          image_masks=np.array([-1, 2, 0, 0], dtype=np.int32),
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )

    # Padded-slot image_masks ([0, 1, 0, 0] on n_img=1 patches [1, P, 588], num_images=1) raises ValueError.
    with self.assertRaises(ValueError):
      logit_runner.prepare_ds41_mm_inputs(
          {
              "sample_id": "L1",
              "patches": valid_patch_0,
              "image_masks": np.array([0, 1, 0, 0], dtype=np.int32),
              "num_images": 1,
          },
          4,
          max_images_per_sample=4,
      )
    with self.assertRaises(ValueError):
      _run_fwd_single_npz(
          "neg_padded_slot_mask",
          sample_id=np.array("L1"),
          tokens=tokens_np,
          logits=mm_logits,
          patches=valid_patch_0,
          image_masks=np.array([0, 1, 0, 0], dtype=np.int32),
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )

    # All-zero image_masks ([0, 0, 0, 0] with num_images=None) and n_img=0 raise ValueError.
    with self.assertRaises(ValueError):
      logit_runner.prepare_ds41_mm_inputs(
          {
              "sample_id": "L1",
              "patches": padded_4_slots,
              "image_masks": np.array([0, 0, 0, 0], dtype=np.int32),
          },
          4,
          max_images_per_sample=4,
      )
    with self.assertRaises(ValueError):
      logit_runner.prepare_ds41_mm_inputs(
          {
              "sample_id": "L1",
              "patches": np.zeros((0, valid_patch_0.shape[1], valid_patch_0.shape[2]), dtype=np.float32),
          },
          4,
          max_images_per_sample=4,
      )
    with self.assertRaises(ValueError):
      _run_fwd_single_npz(
          "neg_all_zero_mask",
          sample_id=np.array("L1"),
          tokens=tokens_np,
          logits=mm_logits,
          patches=padded_4_slots,
          image_masks=np.array([0, 0, 0, 0], dtype=np.int32),
          token_types=token_types,
      )

  def test_logit_runner_mm_text_only_gate_scope_and_top10(self) -> None:
    """Tests multimodal gating strictly on text_positions (-1) and last-token top-10."""
    fx = self._build_mm_slot_fixture(seed=99, active_slot=1, noise_scale=50.0)
    tokens_np, token_types = fx["tokens_np"], fx["token_types"]
    padded_4_slots, image_mask_slot1, mm_logits = fx["padded_slots"], fx["image_masks"], fx["mm_logits"]
    fwd_dir = self.tmp_root
    first_txt_pos = int(np.flatnonzero(token_types == -1)[0])
    _run_fwd_single_npz = self._run_fwd_single_npz
    # Qwen3-style multimodal gate scope on logit_runner (thresholds_json mode, max_kl_div=None):
    # Corrupting ONLY image tokens ({0, 2, 3} frame tokens OR all {0, 1, 2, 3} image tokens) PASSES overall because
    # multimodal gating is strictly on text_positions (-1), while surfacing spikes in image_positions_metrics and
    # all_positions_metrics and NOT triggering FrozenTopK; corrupting TEXT (-1) FAILS.
    fwd_frame_idx = np.flatnonzero(np.isin(token_types, [0, 2, 3]))
    self.assertGreater(len(fwd_frame_idx), 0)
    fwd_bad_frame_logits = mm_logits.copy()
    fwd_bad_frame_logits[fwd_frame_idx, 0] += 25.0
    fwd_frame_summary = _run_fwd_single_npz(
        "scope_corrupt_frame_tokens",
        max_kl_div_override=None,
        sample_id=np.array("L1"),
        tokens=tokens_np,
        logits=fwd_bad_frame_logits,
        patches=padded_4_slots,
        image_masks=image_mask_slot1,
        token_types=token_types,
        num_images=np.array(1, dtype=np.int32),
    )
    self.assertTrue(fwd_frame_summary["passed"])
    self.assertTrue(fwd_frame_summary["all_passed"])
    fwd_frame_rec = fwd_frame_summary["samples"][0]
    self.assertTrue(fwd_frame_rec["passed"])
    self.assertEqual(fwd_frame_rec["failure_reasons"], [])
    self.assertFalse(fwd_frame_rec["all_positions_gates"]["max_kl_pass"])
    self.assertGreater(fwd_frame_rec["all_positions_metrics"]["max_kl"], 1.0)
    self.assertGreater(fwd_frame_rec["image_positions_metrics"]["max_kl"], 1.0)
    self.assertTrue(all(fwd_frame_rec["text_positions_gates"].values()))
    self.assertLessEqual(fwd_frame_rec["text_positions_metrics"]["max_kl"], 1e-6)
    self.assertLessEqual(fwd_frame_rec["max_kl"], 1e-6)
    self.assertEqual(
        fwd_frame_rec["frozen_topk_diagnostic"],
        {"ran": False, "reason": "text_positions_passed"},
    )

    fwd_all_img_idx = np.flatnonzero(token_types != -1)
    self.assertGreater(len(fwd_all_img_idx), len(fwd_frame_idx))
    fwd_bad_all_img_logits = mm_logits.copy()
    fwd_bad_all_img_logits[fwd_all_img_idx, 0] += 25.0
    fwd_all_img_summary = _run_fwd_single_npz(
        "scope_corrupt_all_image_tokens",
        max_kl_div_override=None,
        sample_id=np.array("L1"),
        tokens=tokens_np,
        logits=fwd_bad_all_img_logits,
        patches=padded_4_slots,
        image_masks=image_mask_slot1,
        token_types=token_types,
        num_images=np.array(1, dtype=np.int32),
    )
    self.assertTrue(fwd_all_img_summary["passed"])
    self.assertTrue(fwd_all_img_summary["samples"][0]["passed"])
    self.assertGreater(fwd_all_img_summary["samples"][0]["image_positions_metrics"]["max_kl"], 1.0)
    self.assertGreater(fwd_all_img_summary["samples"][0]["all_positions_metrics"]["max_kl"], 1.0)
    self.assertLessEqual(fwd_all_img_summary["samples"][0]["text_positions_metrics"]["max_kl"], 1e-6)
    self.assertFalse(fwd_all_img_summary["samples"][0]["frozen_topk_diagnostic"]["ran"])

    fwd_bad_text_logits = mm_logits.copy()
    fwd_bad_text_logits[first_txt_pos, 0] += 25.0
    with self.assertRaises(AssertionError):
      _run_fwd_single_npz(
          "scope_corrupt_text_tokens",
          max_kl_div_override=None,
          sample_id=np.array("L1"),
          tokens=tokens_np,
          logits=fwd_bad_text_logits,
          patches=padded_4_slots,
          image_masks=image_mask_slot1,
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )
    with open(fwd_dir / "scope_corrupt_text_tokens" / "summary.json", "r", encoding="utf-8") as f:
      fwd_txt_summary = json.load(f)
    self.assertFalse(fwd_txt_summary["passed"])
    self.assertFalse(fwd_txt_summary["all_passed"])
    self.assertFalse(fwd_txt_summary["samples"][0]["text_positions_gates"]["max_kl_pass"])
    self.assertFalse(fwd_txt_summary["samples"][0]["all_positions_gates"]["max_kl_pass"])
    self.assertEqual(
        fwd_txt_summary["samples"][0]["frozen_topk_diagnostic"],
        {"ran": False, "reason": "missing_ref_topk_experts"},
    )

    # Verify last_token_top10_matches is gated on text_positions for multimodal mm_short_prompts samples:
    last_txt_pos = int(np.flatnonzero(token_types == -1)[-1])
    fwd_bad_top10_logits = mm_logits.copy()
    fwd_bad_top10_logits[last_txt_pos, :15] += np.linspace(50.0, 40.0, 15, dtype=np.float32)
    with self.assertRaises(AssertionError):
      _run_fwd_single_npz(
          "scope_corrupt_last_text_top10",
          max_kl_div_override=None,
          sample_id=np.array("L1"),
          tokens=tokens_np,
          logits=fwd_bad_top10_logits,
          patches=padded_4_slots,
          image_masks=image_mask_slot1,
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )
    with open(fwd_dir / "scope_corrupt_last_text_top10" / "summary.json", "r", encoding="utf-8") as f:
      fwd_top10_summary = json.load(f)
    self.assertFalse(fwd_top10_summary["samples"][0]["text_positions_gates"]["last_token_top10_matches_pass"])

  def test_logit_runner_mm_tie_flip_envelope_and_negative_controls(self) -> None:
    """Tests logit_runner tie-flip envelope scoping and aggregate no-envelope invariants."""
    fx = self._build_mm_slot_fixture(seed=99, active_slot=1, noise_scale=50.0)
    tokens_np, token_types = fx["tokens_np"], fx["token_types"]
    padded_4_slots, image_mask_slot1, mm_logits = fx["padded_slots"], fx["image_masks"], fx["mm_logits"]
    fwd_dir = self.tmp_root
    _run_fwd_single_npz = self._run_fwd_single_npz
    # Tie-flip envelope on logit_runner: near-tie spike > max_kl_div=3e-3 passes with tie_flip_logits.
    fwd_text_idx = int(np.flatnonzero(token_types == -1)[0])
    fwd_spiked_logits = mm_logits.copy()
    fwd_spiked_logits[fwd_text_idx] = _perturb_row_to_target_kl(mm_logits[fwd_text_idx], 0.0045)
    with self.assertRaises(AssertionError):
      _run_fwd_single_npz(
          "env_fwd_no_tie_flip",
          max_kl_div_override=0.003,
          sample_id=np.array("L1"),
          tokens=tokens_np,
          logits=fwd_spiked_logits,
          patches=padded_4_slots,
          image_masks=image_mask_slot1,
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )
    fwd_tf_summary = _run_fwd_single_npz(
        "env_fwd_with_tie_flip",
        max_kl_div_override=0.003,
        sample_id=np.array("L1"),
        tokens=tokens_np,
        logits=fwd_spiked_logits,
        tie_flip_logits=mm_logits,
        patches=padded_4_slots,
        image_masks=image_mask_slot1,
        token_types=token_types,
        num_images=np.array(1, dtype=np.int32),
    )
    self.assertTrue(fwd_tf_summary["all_passed"])
    fwd_tf_rec = fwd_tf_summary["samples"][0]
    # On multimodal samples, tie_flip_logits applies ONLY to text_positions max_kl;
    # all_positions and image_positions remain raw primary-golden diagnostics.
    self.assertFalse(fwd_tf_rec["all_positions_metrics"]["tie_flip_envelope_used"])
    self.assertGreater(fwd_tf_rec["all_positions_metrics"]["max_kl"], 0.003)
    self.assertFalse(fwd_tf_rec["image_positions_metrics"]["tie_flip_envelope_used"])
    self.assertTrue(fwd_tf_rec["text_positions_metrics"]["tie_flip_envelope_used"])
    self.assertGreater(fwd_tf_rec["text_positions_metrics"]["raw_primary_max_kl"], 0.003)
    self.assertLessEqual(fwd_tf_rec["text_positions_metrics"]["max_kl"], 1e-6)

    # Negative control on logit_runner (mm_short_prompts max_kl_limit from thresholds.json):
    # (a) Single-token +1.5 * max_kl_limit spike on a text_positions index MUST fail
    #     text_positions max_kl (passed == False) even when tie_flip_logits envelope is present!
    with open(_THRESHOLDS_JSON_PATH, "r", encoding="utf-8") as f:
      mm_short_max_kl_limit = float(
          json.load(f)["forward_logit_checker"]["multimodal_cases"]["mm_short_prompts"]["max_kl"]
      )
    fwd_env_iii_spike = mm_logits.copy()
    fwd_env_iii_spike[fwd_text_idx] = _perturb_row_to_target_kl(mm_logits[fwd_text_idx], 1.5 * mm_short_max_kl_limit)
    fwd_env_iii_env = mm_logits.copy()
    fwd_env_iii_env[fwd_text_idx] = fwd_env_iii_spike[fwd_text_idx]
    with self.assertRaises(AssertionError):
      _run_fwd_single_npz(
          "env_iii_fwd_spike_fails_max_kl",
          max_kl_div_override=None,
          sample_id=np.array("L1"),
          tokens=tokens_np,
          logits=fwd_env_iii_spike,
          tie_flip_logits=fwd_env_iii_env,
          patches=padded_4_slots,
          image_masks=image_mask_slot1,
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )
    with open(fwd_dir / "env_iii_fwd_spike_fails_max_kl" / "summary.json", "r", encoding="utf-8") as f:
      fwd_env_iii_summary = json.load(f)
    self.assertFalse(fwd_env_iii_summary["passed"])
    self.assertFalse(fwd_env_iii_summary["samples"][0]["passed"])
    self.assertFalse(fwd_env_iii_summary["samples"][0]["text_positions_gates"]["max_kl_pass"])
    self.assertGreater(fwd_env_iii_summary["samples"][0]["text_positions_metrics"]["max_kl"], mm_short_max_kl_limit)

    # (b) Aggregate-metric no-envelope invariant: even if tie_flip_logits == mm_logits masks max_kl to 0,
    #     a text-token spike pushing primary mean_kl above mm_short_prompts mean_kl=5e-4 still fails mean_kl_pass!
    fwd_mean_bad = mm_logits.copy()
    fwd_mean_bad[fwd_text_idx] = _perturb_row_to_target_kl(mm_logits[fwd_text_idx], 0.05)
    with self.assertRaises(AssertionError):
      _run_fwd_single_npz(
          "env_fwd_mean_kl_no_envelope",
          max_kl_div_override=None,
          sample_id=np.array("L1"),
          tokens=tokens_np,
          logits=fwd_mean_bad,
          tie_flip_logits=mm_logits,
          patches=padded_4_slots,
          image_masks=image_mask_slot1,
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )
    with open(fwd_dir / "env_fwd_mean_kl_no_envelope" / "summary.json", "r", encoding="utf-8") as f:
      fwd_mean_bad_summary = json.load(f)
    self.assertFalse(fwd_mean_bad_summary["samples"][0]["passed"])
    self.assertFalse(fwd_mean_bad_summary["samples"][0]["text_positions_gates"]["mean_kl_pass"])

    # (c) Multimodal text_positions failure index must report offending text token index (NOT higher-KL image token)!
    img_spike_idx = int(np.flatnonzero(token_types >= 0)[0])
    self.assertEqual(img_spike_idx, 2)
    txt_spike_idx = int(np.flatnonzero(token_types == -1)[-2])
    self.assertNotEqual(txt_spike_idx, img_spike_idx)
    fwd_idx_check = mm_logits.copy()
    fwd_idx_check[img_spike_idx] = _perturb_row_to_target_kl(mm_logits[img_spike_idx], 2.5)
    fwd_idx_check[txt_spike_idx] = _perturb_row_to_target_kl(mm_logits[txt_spike_idx], 0.25)
    with self.assertRaises(AssertionError):
      _run_fwd_single_npz(
          "mm_text_max_kl_index_reports_text_not_image",
          max_kl_div_override=None,
          sample_id=np.array("L1"),
          tokens=tokens_np,
          logits=fwd_idx_check,
          patches=padded_4_slots,
          image_masks=image_mask_slot1,
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )
    with open(fwd_dir / "mm_text_max_kl_index_reports_text_not_image" / "summary.json", "r", encoding="utf-8") as f:
      fwd_idx_summary = json.load(f)
    fwd_idx_rec = fwd_idx_summary["samples"][0]
    self.assertEqual(fwd_idx_rec["max_kl_index"], txt_spike_idx)
    self.assertTrue(
        any("text_positions.max_kl=" in r and f"at index {txt_spike_idx}" in r for r in fwd_idx_rec["failure_reasons"]),
        msg=f"Expected text_positions failure at index {txt_spike_idx}, got {fwd_idx_rec['failure_reasons']}",
    )
    self.assertFalse(
        any(f"at index {img_spike_idx}" in r for r in fwd_idx_rec["failure_reasons"]),
        msg=f"Unexpected image index {img_spike_idx} in text_positions failure_reasons: {fwd_idx_rec['failure_reasons']}",
    )

  def _get_text_gate_ctx(self) -> dict[str, Any]:
    """Lazily builds and caches the 512-token text-gate model, thresholds variants, and helper closures."""
    if type(self)._text_gate_ctx_cache is not None:
      return type(self)._text_gate_ctx_cache
    self.assertEqual(logit_runner.SHORT_TEXT_PROMPT_MAX_TOKENS, 16)

    num_devices = len(jax.devices())
    fsdp_par = 2 if num_devices >= 2 else 1
    ep_par = 2 if num_devices >= 4 else 1
    tok_kw = (
        {}
        if HAS_TORCH
        else {
            "tokenizer_path": mm_testing.OFFLINE_TOKENIZER_PATH,
            "ds41_engram_compressed_vocab_size": 0,
        }
    )
    cfg_512 = mm_testing.mini_vision_maxtext_config(
        scan_layers=False,
        dtype="float32",
        weight_dtype="bfloat16",
        dtype_mm="float32",
        matmul_precision="highest",
        remat_policy="none",
        ds41_activation_quant=False,
        per_device_batch_size=1.0,
        ici_fsdp_parallelism=fsdp_par,
        ici_expert_parallelism=ep_par,
        max_target_length=512,
        **tok_kw,
    )
    mt_512 = model_creation_utils.from_config(
        cfg_512,
        mesh=self.mesh,
        rngs=nnx.Rngs(params=0),
        model_mode=MODEL_MODE_TRAIN,
    )
    if HAS_TORCH:
      mm_testing.copy_full_multimodal_model(mt_512, self.ref_mm, cfg_512, jnp.bfloat16)
    _reshard_model_to_abstract_mesh(mt_512, cfg_512, self.mesh)

    img_tok_id = int(cfg_512.ds41_image_token_id)
    vocab_size = int(cfg_512.vocab_size)
    rng = np.random.default_rng(20261025)

    def _make_text_tokens(seq_len: int) -> np.ndarray:
      raw = rng.integers(3, min(vocab_size, 2000), size=(seq_len,), dtype=np.int32)
      return np.where(raw == img_tok_id, 5, raw).astype(np.int32)

    def _forward_text_logits(tokens_1d: np.ndarray) -> np.ndarray:
      ids, seg, pos, _, s_len, _, _, _ = logit_runner.get_data_with_masks(
          {
              "prompt": "text_case",
              "tokens": tokens_1d.tolist(),
              "logits": np.zeros((int(tokens_1d.shape[0]), vocab_size), dtype=np.float32),
          },
          cfg_512,
      )
      return np.asarray(
          mt_512(
              decoder_input_tokens=jnp.asarray(ids, dtype=jnp.int32),
              decoder_positions=jnp.asarray(pos, dtype=jnp.int32),
              decoder_segment_ids=jnp.asarray(seg, dtype=jnp.int32),
              encoder_images=None,
              encoder_image_masks=None,
              enable_dropout=False,
          )[0, :s_len, :],
          dtype=np.float32,
      )

    def _perturb_row_exact_kl(train_row: np.ndarray, target_kl: float) -> np.ndarray:
      orig = np.asarray(train_row, dtype=np.float32)
      if target_kl <= 0.0:
        return orig.copy()
      argmin_idx = int(np.argmin(orig))
      orig_j = jnp.asarray(orig[None, :], dtype=jnp.float32)
      lo, hi = 0.0, 45.0
      best = orig.copy()
      for _ in range(60):
        mid = 0.5 * (lo + hi)
        cand = orig.copy()
        cand[argmin_idx] = np.float32(float(orig[argmin_idx]) + mid)
        kl_val = float(
            forward_pass_logit_checker._per_token_kl_2d(  # pylint: disable=protected-access
                jnp.asarray(cand[None, :], dtype=jnp.float32),
                orig_j,
            )[0]
        )
        best = cand
        if kl_val < target_kl:
          lo = mid
        else:
          hi = mid
      return best

    def _swap_last_token_rank10_min_kl(train_row: np.ndarray) -> np.ndarray:
      cand = np.asarray(train_row, dtype=np.float32).copy()
      order = np.argsort(-cand, kind="stable")
      i9 = int(order[9])
      i10 = int(order[10])
      mid = np.float32(0.5 * (float(cand[i9]) + float(cand[i10])))
      cand[i10] = np.nextafter(mid, np.float32(np.inf))
      cand[i9] = np.nextafter(mid, np.float32(-np.inf))
      return cand

    gates_root = self.tmp_root / "text_gates"
    gates_root.mkdir(parents=True, exist_ok=True)

    with open(_THRESHOLDS_JSON_PATH, "r", encoding="utf-8") as f:
      in_tree_thresholds = json.load(f)

    # Also stage a 1e-5 short_text_prompts thresholds config to verify the 1.5e-5 > 1e-5 boundary directly alongside
    # in-tree 2e-7.
    short_1e5_thresholds = copy.deepcopy(in_tree_thresholds)
    short_1e5_thresholds["forward_logit_checker"]["short_text_prompts"]["max_kl"] = 1e-5
    short_1e5_path = gates_root / "thresholds_short_1e5.json"
    with open(short_1e5_path, "w", encoding="utf-8") as f:
      json.dump(short_1e5_thresholds, f, indent=2)

    def _run_text_pkl(
        case_name: str,
        entries: list[dict[str, Any]],
        *,
        thresholds_path: Path = _THRESHOLDS_JSON_PATH,
        mm_golden_path: str = "",
        enable_long_text_gate: bool = True,
    ) -> tuple[Path, dict[str, Any]]:
      case_dir = gates_root / case_name
      case_dir.mkdir(parents=True, exist_ok=True)
      pkl_path = case_dir / "text.pkl"
      with open(pkl_path, "wb") as pf:
        pickle.dump(entries, pf)
      summary_path = case_dir / "summary.json"
      args_ns = argparse.Namespace(
          atol=None,
          rtol=1e-5,
          token_size=None,
          max_kl_div=None,
          golden_logits_path=pkl_path.as_posix(),
          mm_golden_logits_path=mm_golden_path,
          thresholds_json=thresholds_path.as_posix(),
          enable_long_text_gate=enable_long_text_gate,
          max_images_per_sample=4,
          summary_json=summary_path.as_posix(),
          hf_model_path="",
          run_hf_model=False,
          output_logits_path="",
          gcs_output_logits_path="",
          clip_logits_epsilon=None,
          skip_first_token=False,
          ckpt_type="nnx",
          trust_remote_code=True,
          reference_model="",
      )
      res = logit_runner.main(cfg_512, args_ns, preloaded_model=mt_512)
      return summary_path, res

    tok_8 = _make_text_tokens(8)
    logits_8 = _forward_text_logits(tok_8)
    tok_16 = _make_text_tokens(16)
    logits_16 = _forward_text_logits(tok_16)
    short_pass_8 = logits_8.copy()
    short_pass_8[3] = _perturb_row_exact_kl(logits_8[3], 6.9e-8)
    short_pass_16 = logits_16.copy()
    short_pass_16[10] = _perturb_row_exact_kl(logits_16[10], 6.9e-8)

    tok_462 = _make_text_tokens(462)
    logits_462 = _forward_text_logits(tok_462)
    replay_sample3 = logits_462.copy()
    replay_sample3[448] = _perturb_row_exact_kl(logits_462[448], 0.02196408063173294)
    replay_sample3[-1] = _swap_last_token_rank10_min_kl(logits_462[-1])

    mm_batch = multimodal.build_mini_vl_batch(
        self.ref_args,
        grid=multimodal.MINI_GRID_PADDED,
        batch_size=1,
        span_starts=((2,),),
        seed=88,
    )
    mm_tokens = mm_batch.input_ids.numpy().astype(np.int32)[0]
    mm_valid_patch = mm_batch.patches_bnpd.numpy().astype(np.float32)[0]
    mm_tt = mm_batch.token_types.numpy().astype(np.int32)[0]
    mm_padded_patches = np.zeros((4, mm_valid_patch.shape[1], mm_valid_patch.shape[2]), dtype=np.float32)
    mm_padded_patches[0] = mm_valid_patch[0]
    mm_mask = np.array([1, 0, 0, 0], dtype=np.int32)
    mm_ids, mm_seg, mm_pos, _, mm_seq_len, mm_imgs, mm_img_masks, _ = logit_runner.get_data_with_masks(
        {
            "sample_id": "L1",
            "tokens": mm_tokens.tolist(),
            "logits": np.zeros((int(mm_tokens.shape[0]), vocab_size), dtype=np.float32),
            "patches": mm_padded_patches,
            "image_masks": mm_mask,
            "token_types": mm_tt,
            "num_images": 1,
        },
        cfg_512,
        max_images_per_sample=4,
    )
    mm_logits_clean = np.asarray(
        mt_512(
            decoder_input_tokens=jnp.asarray(mm_ids, dtype=jnp.int32),
            decoder_positions=jnp.asarray(mm_pos, dtype=jnp.int32),
            decoder_segment_ids=jnp.asarray(mm_seg, dtype=jnp.int32),
            encoder_images=jnp.asarray(mm_imgs, dtype=jnp.float32),
            encoder_image_masks=jnp.asarray(mm_img_masks, dtype=jnp.int32),
            enable_dropout=False,
        )[0, :mm_seq_len, :],
        dtype=np.float32,
    )
    mm_pkl_path = gates_root / "mm_l1_clean.pkl"
    with open(mm_pkl_path, "wb") as pf:
      pickle.dump(
          [
              {
                  "sample_id": "L1",
                  "prompt": "L1 prompt",
                  "tokens": mm_tokens.tolist(),
                  "logits": mm_logits_clean,
                  "token_types": mm_tt,
                  "encoder_images": mm_padded_patches,
                  "encoder_image_masks": mm_mask,
                  "num_images": 1,
              }
          ],
          pf,
      )
    ctx = {
        "gates_root": gates_root,
        "cfg_512": cfg_512,
        "mt_512": mt_512,
        "vocab_size": vocab_size,
        "in_tree_thresholds": in_tree_thresholds,
        "short_1e5_path": short_1e5_path,
        "_make_text_tokens": _make_text_tokens,
        "_forward_text_logits": _forward_text_logits,
        "_perturb_row_exact_kl": _perturb_row_exact_kl,
        "_swap_last_token_rank10_min_kl": _swap_last_token_rank10_min_kl,
        "_run_text_pkl": _run_text_pkl,
        "tok_8": tok_8,
        "logits_8": logits_8,
        "short_pass_8": short_pass_8,
        "tok_16": tok_16,
        "logits_16": logits_16,
        "short_pass_16": short_pass_16,
        "tok_462": tok_462,
        "logits_462": logits_462,
        "replay_sample3": replay_sample3,
        "mm_tokens": mm_tokens,
        "mm_valid_patch": mm_valid_patch,
        "mm_tt": mm_tt,
        "mm_padded_patches": mm_padded_patches,
        "mm_mask": mm_mask,
        "mm_logits_clean": mm_logits_clean,
        "mm_pkl_path": mm_pkl_path,
    }
    type(self)._text_gate_ctx_cache = ctx
    return ctx

  def test_logit_runner_short_text_gates_and_boundary_routing(self) -> None:
    """Tests short_text_prompts fail-closed gates and short/long boundary routing."""
    ctx = self._get_text_gate_ctx()
    gates_root, in_tree_thresholds, short_1e5_path = ctx["gates_root"], ctx["in_tree_thresholds"], ctx["short_1e5_path"]
    _make_text_tokens, _forward_text_logits = ctx["_make_text_tokens"], ctx["_forward_text_logits"]
    _perturb_row_exact_kl, _swap_last_token_rank10_min_kl, _run_text_pkl = (
        ctx["_perturb_row_exact_kl"],
        ctx["_swap_last_token_rank10_min_kl"],
        ctx["_run_text_pkl"],
    )
    # 1. short_text_prompts (`len <= 16` against unmodified in-tree `thresholds.json`: `len = 8` and `len = 16`),
    # boundary `len = 17` -> `long_text_prompts`, and custom `"short_text_max_seq_len": 32` (`len = 32` ->
    # `short_text_prompts`, `33` -> `long_text_prompts`).
    tok_8 = _make_text_tokens(8)
    logits_8 = _forward_text_logits(tok_8)
    tok_16 = _make_text_tokens(16)
    logits_16 = _forward_text_logits(tok_16)
    tok_17 = _make_text_tokens(17)
    logits_17 = _forward_text_logits(tok_17)

    short_pass_8 = logits_8.copy()
    short_pass_8[3] = _perturb_row_exact_kl(logits_8[3], 6.9e-8)
    short_pass_16 = logits_16.copy()
    short_pass_16[10] = _perturb_row_exact_kl(logits_16[10], 6.9e-8)
    long_pass_17 = logits_17.copy()
    long_pass_17[5] = _perturb_row_exact_kl(logits_17[5], 1.5e-5)
    _, short_ok_summary = _run_text_pkl(
        "short_pass_and_17_boundary",
        [
            {"name": "sample_0", "prompt": "short 8", "tokens": tok_8.tolist(), "logits": short_pass_8},
            {"name": "sample_1", "prompt": "short 16", "tokens": tok_16.tolist(), "logits": short_pass_16},
            {"name": "sample_2", "prompt": "boundary 17", "tokens": tok_17.tolist(), "logits": long_pass_17},
        ],
    )
    self.assertTrue(short_ok_summary["passed"])
    self.assertTrue(short_ok_summary["text_gates_passed"])
    self.assertEqual(len(short_ok_summary["text_samples"]), 3)
    for idx_s, exp_len in ((0, 8), (1, 16)):
      t_entry = short_ok_summary["text_samples"][idx_s]
      self.assertEqual(t_entry["gate_id"], "short_text_prompts")
      self.assertEqual(t_entry["true_length"], exp_len)
      self.assertAlmostEqual(t_entry["max_kl"], 6.9e-8, delta=5e-9)
      self.assertEqual(t_entry["last_token_top10_matches"], 10)
      self.assertEqual(t_entry["required_top10_matches"], 10)
      self.assertTrue(t_entry["passed"])
    b17_entry = short_ok_summary["text_samples"][2]
    self.assertEqual(b17_entry["gate_id"], "long_text_prompts")
    self.assertEqual(b17_entry["true_length"], 17)
    self.assertEqual(b17_entry["max_kl_limit"], 0.0212)
    self.assertTrue(b17_entry["passed"])

    # Verify custom `"short_text_max_seq_len": 32` routes `len = 32` to `short_text_prompts` and `len = 33` to
    # `long_text_prompts`,
    # and omitting `"short_text_max_seq_len"` defaults to `SHORT_TEXT_PROMPT_MAX_TOKENS` (`16`).
    custom_32_cfg = copy.deepcopy(in_tree_thresholds)
    custom_32_cfg["forward_logit_checker"]["short_text_max_seq_len"] = 32
    custom_32_path = gates_root / "thresholds_short_max_32.json"
    with open(custom_32_path, "w", encoding="utf-8") as f:
      json.dump(custom_32_cfg, f, indent=2)
    tok_32 = _make_text_tokens(32)
    logits_32 = _forward_text_logits(tok_32)
    tok_33 = _make_text_tokens(33)
    logits_33 = _forward_text_logits(tok_33)
    _, custom_32_summary = _run_text_pkl(
        "custom_short_max_32",
        [
            {"name": "s32", "prompt": "len 32", "tokens": tok_32.tolist(), "logits": logits_32},
            {"name": "s33", "prompt": "len 33", "tokens": tok_33.tolist(), "logits": logits_33},
        ],
        thresholds_path=custom_32_path,
    )
    self.assertTrue(custom_32_summary["passed"])
    self.assertEqual(custom_32_summary["text_samples"][0]["gate_id"], "short_text_prompts")
    self.assertEqual(custom_32_summary["text_samples"][0]["true_length"], 32)
    self.assertEqual(custom_32_summary["text_samples"][1]["gate_id"], "long_text_prompts")
    self.assertEqual(custom_32_summary["text_samples"][1]["true_length"], 33)

    default_max_cfg = copy.deepcopy(in_tree_thresholds)
    del default_max_cfg["forward_logit_checker"]["short_text_max_seq_len"]
    g16, _ = logit_runner.select_forward_threshold_spec(
        default_max_cfg, sample_name="s16", seq_len=16, is_mm_sample=False
    )
    g17, _ = logit_runner.select_forward_threshold_spec(
        default_max_cfg, sample_name="s17", seq_len=17, is_mm_sample=False
    )
    self.assertEqual(g16, "short_text_prompts")
    self.assertEqual(g17, "long_text_prompts")

    # short_text_prompts fail closed on max_kl = 1.5e-5 (with top10 = 10) against both in-tree 2e-7 and 1e-5 configs.
    short_bad_kl = logits_8.copy()
    short_bad_kl[4] = _perturb_row_exact_kl(logits_8[4], 1.5e-5)
    for cfg_label, cfg_path in (("in_tree_2e7", _THRESHOLDS_JSON_PATH), ("short_1e5", short_1e5_path)):
      with self.subTest(short_kl_fail=cfg_label):
        s_path = gates_root / f"short_fail_kl_{cfg_label}" / "summary.json"
        with self.assertRaises(AssertionError):
          _run_text_pkl(
              f"short_fail_kl_{cfg_label}",
              [{"name": "sample_0", "prompt": "short 8", "tokens": tok_8.tolist(), "logits": short_bad_kl}],
              thresholds_path=cfg_path,
          )
        with open(s_path, "r", encoding="utf-8") as f:
          failed_short_kl = json.load(f)
        self.assertFalse(failed_short_kl["passed"])
        self.assertFalse(failed_short_kl["text_gates_passed"])
        self.assertEqual(failed_short_kl["text_samples"][0]["gate_id"], "short_text_prompts")
        self.assertEqual(failed_short_kl["text_samples"][0]["last_token_top10_matches"], 10)
        self.assertFalse(failed_short_kl["text_samples"][0]["passed"])
        self.assertFalse(failed_short_kl["samples"][0]["all_positions_gates"]["max_kl_pass"])
        self.assertTrue(failed_short_kl["samples"][0]["all_positions_gates"]["last_token_top10_matches_pass"])

    # short_text_prompts fail closed on top10 = 9 with exact max_kl == 0.0 (against in-tree 2e-7) and min-KL swap
    # (against 1e-5).
    eval_zero_kl_top9 = logit_runner.evaluate_thresholds(
        {
            "max_kl": 0.0,
            "mean_kl": 0.0,
            "last_token_top10_matches": 9,
            "last_token_top_k": 10,
        },
        in_tree_thresholds["forward_logit_checker"]["short_text_prompts"],
        check_last_token_top10=True,
    )
    self.assertTrue(eval_zero_kl_top9["max_kl_pass"])
    self.assertFalse(eval_zero_kl_top9["last_token_top10_matches_pass"])

    short_bad_top10 = logits_8.copy()
    short_bad_top10[-1] = _swap_last_token_rank10_min_kl(logits_8[-1])
    with self.assertRaisesRegex(AssertionError, "short_text_prompts"):
      _run_text_pkl(
          "short_fail_top10_zero_kl",
          [
              {
                  "name": "sample_0",
                  "prompt": "short 8",
                  "tokens": tok_8.tolist(),
                  "logits": short_bad_top10,
                  "tie_flip_logits": logits_8,
              }
          ],
          thresholds_path=_THRESHOLDS_JSON_PATH,
      )
    with open(gates_root / "short_fail_top10_zero_kl" / "summary.json", "r", encoding="utf-8") as f:
      failed_short_zero_kl = json.load(f)
    self.assertFalse(failed_short_zero_kl["passed"])
    self.assertEqual(failed_short_zero_kl["text_samples"][0]["gate_id"], "short_text_prompts")
    self.assertAlmostEqual(failed_short_zero_kl["text_samples"][0]["max_kl"], 0.0, delta=1e-11)
    self.assertEqual(failed_short_zero_kl["text_samples"][0]["last_token_top10_matches"], 9)
    self.assertTrue(failed_short_zero_kl["samples"][0]["all_positions_gates"]["max_kl_pass"])
    self.assertFalse(failed_short_zero_kl["samples"][0]["all_positions_gates"]["last_token_top10_matches_pass"])

    with self.assertRaisesRegex(AssertionError, "short_text_prompts"):
      _run_text_pkl(
          "short_fail_top10",
          [{"name": "sample_0", "prompt": "short 8", "tokens": tok_8.tolist(), "logits": short_bad_top10}],
          thresholds_path=short_1e5_path,
      )
    with open(gates_root / "short_fail_top10" / "summary.json", "r", encoding="utf-8") as f:
      failed_short_top10 = json.load(f)
    self.assertFalse(failed_short_top10["passed"])
    self.assertFalse(failed_short_top10["text_gates_passed"])
    self.assertEqual(failed_short_top10["text_samples"][0]["gate_id"], "short_text_prompts")
    self.assertEqual(failed_short_top10["text_samples"][0]["last_token_top10_matches"], 9)
    self.assertTrue(failed_short_top10["samples"][0]["all_positions_gates"]["max_kl_pass"])
    self.assertFalse(failed_short_top10["samples"][0]["all_positions_gates"]["last_token_top10_matches_pass"])

  def test_logit_runner_long_text_gates_and_independent_failures(self) -> None:
    """Tests long_text_prompts gates, 4-prompt replay, and independent max_kl/mean_kl/top10 failures."""
    ctx = self._get_text_gate_ctx()
    gates_root, cfg_512, mt_512, vocab_size = ctx["gates_root"], ctx["cfg_512"], ctx["mt_512"], ctx["vocab_size"]
    _make_text_tokens, _forward_text_logits = ctx["_make_text_tokens"], ctx["_forward_text_logits"]
    _perturb_row_exact_kl, _swap_last_token_rank10_min_kl, _run_text_pkl = (
        ctx["_perturb_row_exact_kl"],
        ctx["_swap_last_token_rank10_min_kl"],
        ctx["_run_text_pkl"],
    )
    tok_8, short_pass_8 = ctx["tok_8"], ctx["short_pass_8"]
    # 2. long_text_prompts (`len = 462 > 16`) pass + exact 4-prompt replay + independent failures.
    tok_462 = _make_text_tokens(462)
    logits_462 = _forward_text_logits(tok_462)

    # (2a) long_text_prompts pass at `max_kl = 0.02115` at index 448, `top10 = 10`.
    long_pass_462 = logits_462.copy()
    long_pass_462[448] = _perturb_row_exact_kl(logits_462[448], 0.02115)
    _, long_ok_summary = _run_text_pkl(
        "long_pass_462",
        [{"name": "sample_3", "prompt": "Lyon 462", "tokens": tok_462.tolist(), "logits": long_pass_462}],
    )
    self.assertTrue(long_ok_summary["passed"])
    self.assertTrue(long_ok_summary["text_gates_passed"])
    long_ok_rec = long_ok_summary["text_samples"][0]
    self.assertEqual(long_ok_rec["gate_id"], "long_text_prompts")
    self.assertEqual(long_ok_rec["true_length"], 462)
    self.assertEqual(long_ok_rec["max_kl_index"], 448)
    self.assertAlmostEqual(long_ok_rec["max_kl"], 0.02115, delta=1e-5)
    self.assertEqual(long_ok_rec["max_kl_limit"], 0.0212)
    self.assertEqual(long_ok_rec["last_token_top10_matches"], 10)
    self.assertEqual(long_ok_rec["required_top10_matches"], 10)
    self.assertTrue(long_ok_rec["passed"])

    # (2b) Exact 4-prompt replay (`len = 462`, `max_kl = 0.02196408063173294` at index 448, `top10 = 9`),
    # combined with a passing `short_text_prompts` sample AND a passing multimodal `L1` (`mm_short_prompts`) sample to
    # prove ALL
    #      samples are evaluated and written to `summary.json` before `main()` raises `AssertionError`.
    mm_batch = multimodal.build_mini_vl_batch(
        self.ref_args,
        grid=multimodal.MINI_GRID_PADDED,
        batch_size=1,
        span_starts=((2,),),
        seed=88,
    )
    mm_tokens = mm_batch.input_ids.numpy().astype(np.int32)[0]
    mm_valid_patch = mm_batch.patches_bnpd.numpy().astype(np.float32)[0]
    mm_tt = mm_batch.token_types.numpy().astype(np.int32)[0]
    mm_padded_patches = np.zeros((4, mm_valid_patch.shape[1], mm_valid_patch.shape[2]), dtype=np.float32)
    mm_padded_patches[0] = mm_valid_patch[0]
    mm_mask = np.array([1, 0, 0, 0], dtype=np.int32)
    mm_ids, mm_seg, mm_pos, _, mm_seq_len, mm_imgs, mm_img_masks, _ = logit_runner.get_data_with_masks(
        {
            "sample_id": "L1",
            "tokens": mm_tokens.tolist(),
            "logits": np.zeros((int(mm_tokens.shape[0]), vocab_size), dtype=np.float32),
            "patches": mm_padded_patches,
            "image_masks": mm_mask,
            "token_types": mm_tt,
            "num_images": 1,
        },
        cfg_512,
        max_images_per_sample=4,
    )
    mm_logits_clean = np.asarray(
        mt_512(
            decoder_input_tokens=jnp.asarray(mm_ids, dtype=jnp.int32),
            decoder_positions=jnp.asarray(mm_pos, dtype=jnp.int32),
            decoder_segment_ids=jnp.asarray(mm_seg, dtype=jnp.int32),
            encoder_images=jnp.asarray(mm_imgs, dtype=jnp.float32),
            encoder_image_masks=jnp.asarray(mm_img_masks, dtype=jnp.int32),
            enable_dropout=False,
        )[0, :mm_seq_len, :],
        dtype=np.float32,
    )
    mm_pkl_path = gates_root / "l1_clean.pkl"
    with open(mm_pkl_path, "wb") as pf:
      pickle.dump(
          [
              {
                  "sample_id": "L1",
                  "prompt": "L1 clean",
                  "tokens": mm_tokens.tolist(),
                  "logits": mm_logits_clean,
                  "token_types": mm_tt,
                  "encoder_images": mm_padded_patches,
                  "encoder_image_masks": mm_mask,
                  "num_images": 1,
              }
          ],
          pf,
      )

    replay_sample3 = logits_462.copy()
    replay_sample3[448] = _perturb_row_exact_kl(logits_462[448], 0.02196408063173294)
    replay_sample3[-1] = _swap_last_token_rank10_min_kl(logits_462[-1])
    with self.assertRaisesRegex(AssertionError, "long_text_prompts"):
      _run_text_pkl(
          "replay",
          [
              {"name": "sample_0", "prompt": "I love to", "tokens": tok_8.tolist(), "logits": short_pass_8},
              {"name": "sample_3", "prompt": "Lyon 462", "tokens": tok_462.tolist(), "logits": replay_sample3},
          ],
          mm_golden_path=mm_pkl_path.as_posix(),
      )
    with open(gates_root / "replay" / "summary.json", "r", encoding="utf-8") as f:
      replay_summary = json.load(f)
    self.assertFalse(replay_summary["passed"])
    self.assertFalse(replay_summary["all_passed"])
    self.assertFalse(replay_summary["text_gates_passed"])
    self.assertTrue(replay_summary["mm_gates_passed"])
    self.assertEqual(len(replay_summary["samples"]), 3)
    self.assertTrue(replay_summary["samples"][0]["passed"])
    self.assertFalse(replay_summary["samples"][1]["passed"])
    self.assertTrue(replay_summary["samples"][2]["passed"])
    s3_rec = replay_summary["text_samples"][1]
    self.assertEqual(s3_rec["name"], "sample_3")
    self.assertEqual(s3_rec["gate_id"], "long_text_prompts")
    self.assertEqual(s3_rec["true_length"], 462)
    self.assertEqual(s3_rec["max_kl_index"], 448)
    self.assertAlmostEqual(s3_rec["max_kl"], 0.02196408063173294, delta=1e-5)
    self.assertEqual(s3_rec["last_token_top10_matches"], 9)
    self.assertFalse(s3_rec["passed"])

    # (2c) Independent long_text_prompts failure on `max_kl = 0.02196, top10 = 10`.
    long_bad_kl_only = logits_462.copy()
    long_bad_kl_only[448] = _perturb_row_exact_kl(logits_462[448], 0.02196)
    with self.assertRaisesRegex(AssertionError, "long_text_prompts"):
      _run_text_pkl(
          "long_fail_kl_only",
          [{"name": "sample_3", "prompt": "Lyon 462", "tokens": tok_462.tolist(), "logits": long_bad_kl_only}],
      )
    with open(gates_root / "long_fail_kl_only" / "summary.json", "r", encoding="utf-8") as f:
      s_kl_only = json.load(f)
    self.assertFalse(s_kl_only["passed"])
    self.assertFalse(s_kl_only["text_gates_passed"])
    self.assertEqual(s_kl_only["text_samples"][0]["gate_id"], "long_text_prompts")
    self.assertEqual(s_kl_only["text_samples"][0]["last_token_top10_matches"], 10)
    self.assertFalse(s_kl_only["samples"][0]["all_positions_gates"]["max_kl_pass"])
    self.assertTrue(s_kl_only["samples"][0]["all_positions_gates"]["last_token_top10_matches_pass"])

    # (2d) Independent long_text_prompts failure on `max_kl = 0.010, top10 = 9`.
    long_bad_top10_only = logits_462.copy()
    long_bad_top10_only[448] = _perturb_row_exact_kl(logits_462[448], 0.010)
    long_bad_top10_only[-1] = _swap_last_token_rank10_min_kl(logits_462[-1])
    with self.assertRaisesRegex(AssertionError, "long_text_prompts"):
      _run_text_pkl(
          "long_fail_top10_only",
          [{"name": "sample_3", "prompt": "Lyon 462", "tokens": tok_462.tolist(), "logits": long_bad_top10_only}],
      )
    with open(gates_root / "long_fail_top10_only" / "summary.json", "r", encoding="utf-8") as f:
      s_top10_only = json.load(f)
    self.assertFalse(s_top10_only["passed"])
    self.assertFalse(s_top10_only["text_gates_passed"])
    self.assertEqual(s_top10_only["text_samples"][0]["gate_id"], "long_text_prompts")
    self.assertEqual(s_top10_only["text_samples"][0]["last_token_top10_matches"], 9)
    self.assertTrue(s_top10_only["samples"][0]["all_positions_gates"]["max_kl_pass"])
    self.assertFalse(s_top10_only["samples"][0]["all_positions_gates"]["last_token_top10_matches_pass"])

    # (2e) Independent long_text_prompts failure on `mean_kl > 0.0001` (`max_kl = 0.015 <= 0.0212`, `top10 = 10`).
    long_bad_mean_kl = logits_462.copy()
    perturbed_row_015 = _perturb_row_exact_kl(logits_462[0], 0.015)
    long_bad_mean_kl[0] = perturbed_row_015
    for idx_m in range(1, 8):
      long_bad_mean_kl[idx_m] = _perturb_row_exact_kl(logits_462[idx_m], 0.015)
    with self.assertRaisesRegex(AssertionError, "long_text_prompts"):
      _run_text_pkl(
          "long_fail_mean_kl_only",
          [{"name": "sample_3", "prompt": "Lyon 462", "tokens": tok_462.tolist(), "logits": long_bad_mean_kl}],
      )
    with open(gates_root / "long_fail_mean_kl_only" / "summary.json", "r", encoding="utf-8") as f:
      s_mean_only = json.load(f)
    self.assertFalse(s_mean_only["passed"])
    self.assertTrue(s_mean_only["samples"][0]["all_positions_gates"]["max_kl_pass"])
    self.assertFalse(s_mean_only["samples"][0]["all_positions_gates"]["mean_kl_pass"])
    self.assertTrue(s_mean_only["samples"][0]["all_positions_gates"]["last_token_top10_matches_pass"])

  def test_logit_runner_thresholds_json_schema_validation(self) -> None:
    """Tests fail-closed validation of missing or malformed forward_logit_checker threshold schemas."""
    ctx = self._get_text_gate_ctx()
    gates_root, in_tree_thresholds, _run_text_pkl = ctx["gates_root"], ctx["in_tree_thresholds"], ctx["_run_text_pkl"]
    tok_8, short_pass_8 = ctx["tok_8"], ctx["short_pass_8"]
    # 3. Missing / malformed `forward_logit_checker` in `thresholds_json` when text samples are present -> ValueError.
    malformed_cases: list[tuple[str, dict[str, Any], str]] = []

    no_flc = copy.deepcopy(in_tree_thresholds)
    del no_flc["forward_logit_checker"]
    malformed_cases.append(("missing_flc", no_flc, "forward_logit_checker"))

    no_short = copy.deepcopy(in_tree_thresholds)
    del no_short["forward_logit_checker"]["short_text_prompts"]
    malformed_cases.append(("missing_short", no_short, "short_text_prompts"))

    no_long = copy.deepcopy(in_tree_thresholds)
    del no_long["forward_logit_checker"]["long_text_prompts"]
    malformed_cases.append(("missing_long", no_long, "long_text_prompts"))

    zero_kl = copy.deepcopy(in_tree_thresholds)
    zero_kl["forward_logit_checker"]["short_text_prompts"]["max_kl"] = 0.0
    malformed_cases.append(("zero_max_kl", zero_kl, "max_kl"))

    neg_kl = copy.deepcopy(in_tree_thresholds)
    neg_kl["forward_logit_checker"]["long_text_prompts"]["max_kl"] = -0.01
    malformed_cases.append(("neg_max_kl", neg_kl, "max_kl"))

    bool_kl = copy.deepcopy(in_tree_thresholds)
    bool_kl["forward_logit_checker"]["short_text_prompts"]["max_kl"] = True
    malformed_cases.append(("bool_max_kl", bool_kl, "max_kl"))

    wrong_top10 = copy.deepcopy(in_tree_thresholds)
    wrong_top10["forward_logit_checker"]["long_text_prompts"]["last_token_top10_matches"] = 9
    malformed_cases.append(("top10_eq_9", wrong_top10, "last_token_top10_matches"))

    bool_top10 = copy.deepcopy(in_tree_thresholds)
    bool_top10["forward_logit_checker"]["short_text_prompts"]["last_token_top10_matches"] = True
    malformed_cases.append(("bool_top10", bool_top10, "last_token_top10_matches"))

    for bad_label, bad_short_max in (
        ("short_max_zero", 0),
        ("short_max_neg", -1),
        ("short_max_bool", True),
        ("short_max_float", 16.5),
        ("short_max_str", "16"),
    ):
      bad_sm_cfg = copy.deepcopy(in_tree_thresholds)
      bad_sm_cfg["forward_logit_checker"]["short_text_max_seq_len"] = bad_short_max
      malformed_cases.append((bad_label, bad_sm_cfg, "short_text_max_seq_len"))

    for bad_name, bad_cfg_dict, err_regex in malformed_cases:
      with self.subTest(malformed_thresholds=bad_name):
        bad_cfg_path = gates_root / f"bad_{bad_name}.json"
        with open(bad_cfg_path, "w", encoding="utf-8") as f:
          json.dump(bad_cfg_dict, f)
        with self.assertRaisesRegex(ValueError, err_regex):
          _run_text_pkl(
              f"malformed_{bad_name}",
              [{"name": "sample_0", "prompt": "short 8", "tokens": tok_8.tolist(), "logits": short_pass_8}],
              thresholds_path=bad_cfg_path,
          )

    # NaN `max_kl` tested directly on `_validate_forward_logit_checker_thresholds` (standard JSON has no NaN).
    nan_kl = copy.deepcopy(in_tree_thresholds)
    nan_kl["forward_logit_checker"]["long_text_prompts"]["max_kl"] = float("nan")
    with self.assertRaisesRegex(ValueError, "max_kl"):
      logit_runner.validate_forward_logit_checker_thresholds(nan_kl)

  def test_logit_runner_long_text_deferral_and_re_enable(self) -> None:
    """Tests default long_text_prompts deferral and --enable_long_text_gate=true enforcement."""
    ctx = self._get_text_gate_ctx()
    gates_root, cfg_512, mt_512, short_1e5_path = (
        ctx["gates_root"],
        ctx["cfg_512"],
        ctx["mt_512"],
        ctx["short_1e5_path"],
    )
    _make_text_tokens, _forward_text_logits = ctx["_make_text_tokens"], ctx["_forward_text_logits"]
    _perturb_row_exact_kl, _swap_last_token_rank10_min_kl, _run_text_pkl = (
        ctx["_perturb_row_exact_kl"],
        ctx["_swap_last_token_rank10_min_kl"],
        ctx["_run_text_pkl"],
    )
    tok_16, logits_16, short_pass_16 = ctx["tok_16"], ctx["logits_16"], ctx["short_pass_16"]
    tok_462, replay_sample3 = ctx["tok_462"], ctx["replay_sample3"]
    mm_tokens, mm_valid_patch, mm_tt, mm_padded_patches, mm_mask, mm_logits_clean, mm_pkl_path = (
        ctx["mm_tokens"],
        ctx["mm_valid_patch"],
        ctx["mm_tt"],
        ctx["mm_padded_patches"],
        ctx["mm_mask"],
        ctx["mm_logits_clean"],
        ctx["mm_pkl_path"],
    )
    # 4. Single-flag `long_text_prompts` deferral (`enable_long_text_gate=False` by default,
    # `enable_long_text_gate=True` re-enables).
    expected_deferred_status = logit_runner.DEFERRED_LONG_TEXT_STATUS

    tok_5 = _make_text_tokens(5)
    logits_5 = _forward_text_logits(tok_5)
    tok_12 = _make_text_tokens(12)
    logits_12 = _forward_text_logits(tok_12)
    short_pass_5 = logits_5.copy()
    short_pass_5[2] = _perturb_row_exact_kl(logits_5[2], 6.9e-8)
    short_pass_12 = logits_12.copy()
    short_pass_12[6] = _perturb_row_exact_kl(logits_12[6], 6.9e-8)

    replay_4samples = [
        {"name": "sample_0", "prompt": "I love to", "tokens": tok_5.tolist(), "logits": short_pass_5},
        {"name": "sample_1", "prompt": "Today is a", "tokens": tok_12.tolist(), "logits": short_pass_12},
        {"name": "sample_2", "prompt": "What is the", "tokens": tok_16.tolist(), "logits": short_pass_16},
        {"name": "sample_3", "prompt": "Lyon 462", "tokens": tok_462.tolist(), "logits": replay_sample3},
    ]
    replay_4pkl = gates_root / "replay_4samples.pkl"
    with open(replay_4pkl, "wb") as pf:
      pickle.dump(replay_4samples, pf)

    # (4a) Default `enable_long_text_gate=False` on 4-sample 4-prompt replay succeeds, defers `sample_3` without
    #      PASS/FAIL, and still gates `samples 0..2` (`short_text_prompts`) + multimodal `L1` (`mm_short_prompts`).
    with self.subTest(defer_mode="default_defer_replay"):
      defer_summary_path = gates_root / "defer_default_defer_summary.json"
      cli_default_args, _ = logit_runner.build_arg_parser().parse_known_args(
          [
              f"--golden_logits_path={replay_4pkl.as_posix()}",
              f"--mm_golden_logits_path={mm_pkl_path.as_posix()}",
              f"--thresholds_json={_THRESHOLDS_JSON_PATH.as_posix()}",
              f"--summary_json={defer_summary_path.as_posix()}",
              "--ckpt_type=nnx",
          ]
      )
      self.assertFalse(cli_default_args.enable_long_text_gate)
      stdout_buf = io.StringIO()
      with contextlib.redirect_stdout(stdout_buf):
        defer_summary = logit_runner.main(cfg_512, cli_default_args, preloaded_model=mt_512)
      stdout_txt = stdout_buf.getvalue()

      self.assertIn(expected_deferred_status, stdout_txt)
      self.assertIn("DS41_TEXT_GATE_SUMMARY:", stdout_txt)
      for forbidden in ("Test 3 Passed", "Test 3 Failed", "[long_text_prompts] PASS", "[long_text_prompts] FAIL"):
        self.assertNotIn(forbidden, stdout_txt)

      with open(defer_summary_path, "r", encoding="utf-8") as f:
        defer_disk = json.load(f)
      self.assertEqual(defer_summary, defer_disk)
      self.assertTrue(defer_disk["passed"])
      self.assertTrue(defer_disk["all_passed"])
      self.assertFalse(defer_disk["enable_long_text_gate"])
      self.assertEqual(defer_disk["long_text_gate_status"], expected_deferred_status)
      self.assertEqual(defer_disk["long_text_sample_3_status"], expected_deferred_status)
      self.assertEqual(defer_disk["num_samples"], 5)
      self.assertEqual(defer_disk["num_gated_samples"], 4)
      self.assertEqual(defer_disk["num_deferred_samples"], 1)
      self.assertEqual(defer_disk["num_passed"], 4)
      for idx_short in (0, 1, 2):
        short_rec = defer_disk["text_samples"][idx_short]
        self.assertEqual(short_rec["gate"], "short_text_prompts")
        self.assertEqual(short_rec["gate_id"], "short_text_prompts")
        self.assertTrue(short_rec["passed"])
        for kl_key in ("max_kl", "mean_kl", "p95_kl", "p99_kl"):
          self.assertIn(kl_key, short_rec)
          self.assertIn(f"{kl_key}_legacy_fp32", short_rec)
      for top_kl_key in ("max_kl", "mean_kl", "p95_kl", "p99_kl", "max_kl_div", "mean_kl_div"):
        self.assertIn(top_kl_key, defer_disk)
        self.assertIn(f"{top_kl_key}_legacy_fp32", defer_disk)
      for s_rep in defer_disk["samples"]:
        if "passed" in s_rep:
          for kl_key in ("max_kl", "mean_kl", "p95_kl", "p99_kl"):
            self.assertIn(kl_key, s_rep)
            self.assertIn(f"{kl_key}_legacy_fp32", s_rep)
            self.assertIn(kl_key, s_rep["all_positions_metrics"])
            self.assertIn(f"{kl_key}_legacy_fp32", s_rep["all_positions_metrics"])
          if s_rep["text_positions_metrics"] is not None:
            for kl_key in ("max_kl", "mean_kl", "p95_kl", "p99_kl"):
              self.assertIn(kl_key, s_rep["text_positions_metrics"])
              self.assertIn(f"{kl_key}_legacy_fp32", s_rep["text_positions_metrics"])
      for s3_container in (defer_disk["text_samples"][3], defer_disk["samples"][3]):
        self.assertEqual(s3_container["name"], "sample_3")
        self.assertEqual(s3_container["gate"], "long_text_prompts")
        self.assertEqual(s3_container["gate_id"], "long_text_prompts")
        self.assertEqual(s3_container["status"], expected_deferred_status)
        self.assertNotIn("passed", s3_container)
      self.assertEqual(defer_disk["samples"][4]["name"], "L1")
      self.assertTrue(defer_disk["samples"][4]["passed"])

    # (4b) Under default `enable_long_text_gate=False`, corrupting `short_text_prompts` (`samples 0..2`) still fails
    # closed (`AssertionError`).
    with self.subTest(defer_mode="default_tt1_still_fails_closed"):
      short_bad_25e8 = logits_5.copy()
      short_bad_25e8[1] = _perturb_row_exact_kl(logits_5[1], 2.5e-7)
      short_bad_15e6 = logits_12.copy()
      short_bad_15e6[3] = _perturb_row_exact_kl(logits_12[3], 1.5e-5)
      short_bad_top9_s2 = logits_16.copy()
      short_bad_top9_s2[-1] = _swap_last_token_rank10_min_kl(logits_16[-1])

      for bad_short_name, bad_idx, bad_entry, cfg_p in (
          (
              "s0_kl_25e8",
              0,
              {"name": "sample_0", "prompt": "I love to", "tokens": tok_5.tolist(), "logits": short_bad_25e8},
              _THRESHOLDS_JSON_PATH,
          ),
          (
              "s1_kl_15e6",
              1,
              {"name": "sample_1", "prompt": "Today is a", "tokens": tok_12.tolist(), "logits": short_bad_15e6},
              short_1e5_path,
          ),
          (
              "s2_top10_9",
              2,
              {
                  "name": "sample_2",
                  "prompt": "What is the",
                  "tokens": tok_16.tolist(),
                  "logits": short_bad_top9_s2,
                  "tie_flip_logits": logits_16,
              },
              _THRESHOLDS_JSON_PATH,
          ),
      ):
        corrupted_4 = copy.deepcopy(replay_4samples)
        corrupted_4[bad_idx] = bad_entry
        with self.assertRaisesRegex(AssertionError, "short_text_prompts"):
          _run_text_pkl(
              f"defer_default_short_fail_{bad_short_name}",
              corrupted_4,
              thresholds_path=cfg_p,
              enable_long_text_gate=False,
          )
        with open(gates_root / f"defer_default_short_fail_{bad_short_name}" / "summary.json", "r", encoding="utf-8") as f:
          bad_short_disk = json.load(f)
        self.assertFalse(bad_short_disk["passed"])
        self.assertEqual(bad_short_disk["long_text_gate_status"], expected_deferred_status)
        self.assertNotIn("passed", bad_short_disk["text_samples"][3])

    # (4c) Under default `enable_long_text_gate=False`, corrupting multimodal `L1..L4`
    # (`mm_short_prompts`/`mm_long_prompts` KL, Top-1, image_masks)
    #      still fails closed.
    with self.subTest(defer_mode="default_mm_l1_l4_still_fails_closed"):

      def _corrupt_top1_low_kl(clean_2d: np.ndarray, num_flips: int) -> np.ndarray:
        cand = clean_2d.copy()
        sorted_vals = -np.sort(-cand, axis=-1)
        gaps = sorted_vals[:, 0] - sorted_vals[:, 1]
        flip_positions = np.argsort(gaps)[:num_flips]
        for pos_i in flip_positions:
          row_order = np.argsort(-cand[pos_i], kind="stable")
          c0, c1 = int(row_order[0]), int(row_order[1])
          mid_v = np.float32(0.5 * (float(cand[pos_i, c0]) + float(cand[pos_i, c1])))
          cand[pos_i, c1] = np.nextafter(mid_v, np.float32(np.inf))
          cand[pos_i, c0] = np.nextafter(mid_v, np.float32(-np.inf))
        return cand

      mm_bad_kl_l1 = mm_logits_clean.copy()
      mm_bad_kl_l1[0, 0] += 25.0
      mm_bad_kl_l4 = mm_logits_clean.copy()
      mm_bad_kl_l4[0, 0] += 25.0
      num_flips_needed = max(2, int(mm_logits_clean.shape[0] * 0.05) + 1)
      mm_bad_top1 = _corrupt_top1_low_kl(mm_logits_clean, num_flips_needed)

      for mm_case_label, sample_id_str, exp_tier, bad_mm_logits, tie_flip_mm in (
          ("l1_kl", "L1", "mm_short_prompts", mm_bad_kl_l1, None),
          ("l2_top1", "L2", "mm_short_prompts", mm_bad_top1, mm_logits_clean),
          ("l3_kl", "L3", "mm_short_prompts", mm_bad_kl_l1, None),
          ("l4_kl", "L4", "mm_long_prompts", mm_bad_kl_l4, None),
          ("l4_top1", "L4", "mm_long_prompts", mm_bad_top1, mm_logits_clean),
      ):
        bad_mm_pkl = gates_root / f"defer_mm_bad_{mm_case_label}.pkl"
        mm_rec_payload: dict[str, Any] = {
            "sample_id": sample_id_str,
            "prompt": f"{sample_id_str} corrupt",
            "tokens": mm_tokens.tolist(),
            "logits": bad_mm_logits,
            "token_types": mm_tt,
            "encoder_images": mm_padded_patches,
            "encoder_image_masks": mm_mask,
            "num_images": 1,
        }
        if tie_flip_mm is not None:
          mm_rec_payload["tie_flip_logits"] = tie_flip_mm
        with open(bad_mm_pkl, "wb") as pf:
          pickle.dump([mm_rec_payload], pf)
        with self.assertRaisesRegex(AssertionError, exp_tier):
          _run_text_pkl(
              f"defer_default_mm_fail_{mm_case_label}",
              replay_4samples,
              mm_golden_path=bad_mm_pkl.as_posix(),
              enable_long_text_gate=False,
          )

      bad_mask_pkl = gates_root / "defer_mm_bad_mask.pkl"
      with open(bad_mask_pkl, "wb") as pf:
        pickle.dump(
            [
                {
                    "sample_id": "L1",
                    "prompt": "L1 bad mask",
                    "tokens": mm_tokens.tolist(),
                    "logits": mm_logits_clean,
                    "token_types": mm_tt,
                    "encoder_images": mm_valid_patch,
                    "encoder_image_masks": np.array([0, 1, 0, 0], dtype=np.int32),
                    "num_images": 1,
                }
            ],
            pf,
        )
      with self.assertRaisesRegex(ValueError, "image_masks"):
        _run_text_pkl(
            "defer_default_mm_fail_mask",
            replay_4samples,
            mm_golden_path=bad_mask_pkl.as_posix(),
            enable_long_text_gate=False,
        )

    # (4d) Flipping `--enable_long_text_gate=true` immediately re-enables fail-closed `long_text_prompts` enforcement
    # on 4-prompt replay.
    with self.subTest(defer_mode="flip_enable_long_text_gate_true_fails_closed"):
      enabled_summary_path = gates_root / "defer_enabled_w1_t3_summary.json"
      cli_enabled_args, _ = logit_runner.build_arg_parser().parse_known_args(
          [
              f"--golden_logits_path={replay_4pkl.as_posix()}",
              f"--mm_golden_logits_path={mm_pkl_path.as_posix()}",
              f"--thresholds_json={_THRESHOLDS_JSON_PATH.as_posix()}",
              "--enable_long_text_gate=true",
              f"--summary_json={enabled_summary_path.as_posix()}",
              "--ckpt_type=nnx",
          ]
      )
      self.assertTrue(cli_enabled_args.enable_long_text_gate)
      with self.assertRaisesRegex(AssertionError, "long_text_prompts"):
        logit_runner.main(cfg_512, cli_enabled_args, preloaded_model=mt_512)
      with open(enabled_summary_path, "r", encoding="utf-8") as f:
        enabled_disk = json.load(f)
      self.assertFalse(enabled_disk["passed"])
      self.assertTrue(enabled_disk["enable_long_text_gate"])
      self.assertEqual(enabled_disk["long_text_gate_status"], "failed")
      self.assertEqual(enabled_disk["long_text_sample_3_status"], "failed")
      s3_enabled = enabled_disk["text_samples"][3]
      self.assertEqual(s3_enabled["gate"], "long_text_prompts")
      self.assertAlmostEqual(s3_enabled["max_kl"], 0.02196408063173294, delta=1e-5)
      self.assertEqual(s3_enabled["last_token_top10_matches"], 9)
      self.assertFalse(s3_enabled["passed"])

  def test_masked_prefill_mm_positive_and_thresholds_json_sync(self) -> None:
    """Tests `masked_prefill_runner` multimodal `.npz`/`mm_logit.pkl` verification and negative controls."""
    batch = multimodal.build_mini_vl_batch(
        self.ref_args,
        grid=multimodal.MINI_GRID_PADDED,
        batch_size=1,
        span_starts=((2,),),
        seed=55,
    )
    tokens_np = batch.input_ids.numpy().astype(np.int32)[0]
    valid_patch_0 = batch.patches_bnpd.numpy().astype(np.float32)[0]  # [1, 35, 588]
    img_tok_id = int(self.cfg_unscanned.ds41_image_token_id)
    token_types = batch.token_types.numpy().astype(np.int32)[0]
    self.assertEqual(set(np.unique(token_types).tolist()), {-1, 0, 1, 2, 3})
    self.assertTrue(np.array_equal(token_types >= 0, tokens_np == img_tok_id))

    rng = np.random.default_rng(77)
    padded_patches = np.zeros((4, valid_patch_0.shape[1], valid_patch_0.shape[2]), dtype=np.float32)
    padded_patches[0] = valid_patch_0[0]
    padded_patches[1:] = (
        rng.standard_normal((3, valid_patch_0.shape[1], valid_patch_0.shape[2])).astype(np.float32) * 20.0
    )
    mm_image_masks = np.array([1, 0, 0, 0], dtype=np.int32)

    ids_j = jnp.asarray(tokens_np[None, :], dtype=jnp.int32)
    pos_j = jnp.arange(tokens_np.shape[0], dtype=jnp.int32)[None, :]
    seg_j = jnp.ones_like(ids_j, dtype=jnp.int32)
    imgs_j = jnp.asarray(padded_patches[None, ...], dtype=jnp.float32)
    masks_j = jnp.asarray(mm_image_masks[None, :], dtype=jnp.int32)

    mm_logits = np.asarray(
        self.mt_unscanned(
            decoder_input_tokens=ids_j,
            decoder_positions=pos_j,
            decoder_segment_ids=seg_j,
            encoder_images=imgs_j,
            encoder_image_masks=masks_j,
            enable_dropout=False,
        )[0],
        dtype=np.float32,
    )

    mp_dir = self.tmp_root / "masked_prefill_mm"
    mp_dir.mkdir(parents=True, exist_ok=True)
    # Save padded-slot multimodal `.npz`: `patches` already padded to [4, P, 588], `image_masks=[1, 0, 0, 0]`,
    # `num_images=1`, `sample_id="M1"`, `grid_hw=[[6, 6]]`.
    np.savez(
        mp_dir / "M1.npz",
        sample_id=np.array("M1"),
        tokens=tokens_np,
        logits=mm_logits,
        patches=padded_patches,
        image_masks=mm_image_masks,
        grid_hw=np.array([[6, 6]], dtype=np.int32),
        token_types=token_types,
        num_images=np.array(1, dtype=np.int32),
    )

    loaded_samples = masked_prefill_runner.load_golden_dataset(mp_dir.as_posix())
    self.assertEqual(len(loaded_samples), 1)
    self.assertEqual(loaded_samples[0]["name"], "M1")
    self.assertFalse(bool(loaded_samples[0]["cos_sim_diagnostic_only"]))

    _, _, _, _, _, mp_imgs, mp_masks = masked_prefill_runner.get_data(
        loaded_samples[0], self.cfg_unscanned, max_images_per_sample=4
    )
    self.assertIsNotNone(mp_imgs)
    self.assertIsNotNone(mp_masks)
    self.assertTrue(np.all(np.asarray(mp_masks)[:, 0] == 1))
    self.assertTrue(np.all(np.asarray(mp_masks)[:, 1:] == 0))

    # Also verify padded-slot multimodal `mm_logit.pkl` entry (`encoder_images` [4, P, 588], `encoder_image_masks=[1,
    # 0, 0, 0]`,
    # `num_images=1`, `sample_id="L1"`) through `masked_prefill_runner.load_golden_dataset` & `get_data`.
    mp_pkl_path = self.tmp_root / "mp_mm_logit.pkl"
    with open(mp_pkl_path, "wb") as f:
      pickle.dump(
          [
              {
                  "sample_id": "L1",
                  "prompt": "L1 prompt",
                  "tokens": tokens_np.tolist(),
                  "logits": mm_logits,
                  "token_types": token_types,
                  "encoder_images": padded_patches,
                  "encoder_image_masks": mm_image_masks,
                  "pixel_values": padded_patches,
                  "grid_hw": np.array([[6, 6]], dtype=np.int32),
                  "num_images": 1,
              }
          ],
          f,
      )
    pkl_samples = masked_prefill_runner.load_golden_dataset(mp_pkl_path.as_posix())
    self.assertEqual(len(pkl_samples), 1)
    self.assertEqual(pkl_samples[0]["name"], "L1")
    _, _, _, _, _, pkl_mp_imgs, pkl_mp_masks = masked_prefill_runner.get_data(
        pkl_samples[0], self.cfg_unscanned, max_images_per_sample=4
    )
    self.assertIsNotNone(pkl_mp_imgs)
    self.assertIsNotNone(pkl_mp_masks)
    self.assertTrue(np.all(np.asarray(pkl_mp_masks)[:, 0] == 1))
    self.assertTrue(np.all(np.asarray(pkl_mp_masks)[:, 1:] == 0))

    mp_summary_json = mp_dir / "mp_summary.json"
    mp_args = argparse.Namespace(
        atol=None,
        min_cos_sim=0.999,
        token_size=None,
        max_kl_div=0.08,
        golden_logits_path="",
        mm_golden_dir=mp_dir.as_posix(),
        max_images_per_sample=4,
        output_json=mp_summary_json.as_posix(),
        hf_model_path="",
        run_hf_model=False,
        reference_model="",
        output_logits_path="",
        gcs_output_logits_path="",
        clip_logits_epsilon=None,
        enforce_length_bucket_gates=True,
        skip_first_token=False,
        ckpt_type="nnx",
        trust_remote_code=True,
    )
    mp_reports = masked_prefill_runner.main(
        self.cfg_unscanned,
        mp_args,
        preloaded_model=self.mt_unscanned,
    )
    expected_mp_img_tokens = int(np.sum(token_types >= 0))
    expected_mp_txt_tokens = int(np.sum(token_types == -1))
    self.assertGreater(expected_mp_img_tokens, int(np.sum(token_types == 1)))
    self.assertEqual(len(mp_reports), 1)
    self.assertTrue(mp_reports[0]["passed"])
    self.assertTrue(mp_reports[0]["is_multimodal"])
    self.assertEqual(mp_reports[0]["image_token_count"], expected_mp_img_tokens)
    self.assertEqual(mp_reports[0]["text_token_count"], expected_mp_txt_tokens)
    self.assertTrue(mp_reports[0]["metrics"]["rerun_bitwise_identical"])
    self.assertEqual(mp_reports[0]["metrics"]["rerun_max_abs_diff"], 0.0)
    self.assertTrue(mp_reports[0]["metrics"]["rerun_argmax_identical"])
    self.assertLessEqual(mp_reports[0]["metrics"]["mean_batch_diff"], 1e-4)
    self.assertIsNotNone(mp_reports[0]["text_positions_metrics"])
    self.assertEqual(mp_reports[0]["text_positions_metrics"]["seq_len"], expected_mp_txt_tokens)
    self.assertTrue(all(mp_reports[0]["text_positions_gates"].values()))
    self.assertIsNotNone(mp_reports[0]["image_positions_metrics"])
    self.assertEqual(mp_reports[0]["image_positions_metrics"]["seq_len"], expected_mp_img_tokens)
    self.assertIsNotNone(mp_reports[0]["all_positions_metrics"])
    self.assertEqual(
        mp_reports[0]["frozen_topk_diagnostic"],
        {"ran": False, "reason": "text_positions_passed"},
    )
    with open(mp_summary_json, "r", encoding="utf-8") as f:
      mp_summary_payload = json.load(f)
    self.assertTrue(mp_summary_payload["passed"])
    self.assertTrue(mp_summary_payload["all_passed"])
    self.assertEqual(mp_summary_payload["multimodal_summary"]["total_image_tokens"], expected_mp_img_tokens)
    for top_kl_key in ("max_kl", "mean_kl", "p95_kl", "p99_kl", "max_kl_div", "mean_kl_div"):
      self.assertIn(top_kl_key, mp_summary_payload)
      self.assertIn(f"{top_kl_key}_legacy_fp32", mp_summary_payload)
    for kl_key in ("max_kl", "mean_kl", "p95_kl", "p99_kl"):
      self.assertIn(kl_key, mp_summary_payload["samples"][0])
      self.assertIn(f"{kl_key}_legacy_fp32", mp_summary_payload["samples"][0])
      self.assertIn(kl_key, mp_summary_payload["samples"][0]["metrics"])
      self.assertIn(f"{kl_key}_legacy_fp32", mp_summary_payload["samples"][0]["metrics"])
      self.assertIn(kl_key, mp_summary_payload["samples"][0]["text_positions_metrics"])
      self.assertIn(f"{kl_key}_legacy_fp32", mp_summary_payload["samples"][0]["text_positions_metrics"])

    with open(_THRESHOLDS_JSON_PATH, "r", encoding="utf-8") as f:
      mp_cfg = json.load(f)["masked_prefill"]
    self.assertTrue(mp_cfg["rerun_bitwise_identical"])
    self.assertTrue(mp_cfg["rerun_argmax_identical"])
    self.assertEqual(mp_cfg["mean_batch_diff"], 1e-4)
    self.assertNotIn("intra_shard_max_diff", mp_cfg)
    self.assertIn("intra_shard_max_diff", mp_cfg["diagnostic_only_fields"])
    self.assertIn("cross_shard_max_diff", mp_cfg["diagnostic_only_fields"])
    self.assertIn("max_batch_diff", mp_cfg["diagnostic_only_fields"])
    self.assertEqual(mp_cfg["p99_kl"], 0.002)
    self.assertEqual(
        set(mp_cfg["length_buckets"].keys()),
        set(masked_prefill_runner.LENGTH_BUCKET_THRESHOLDS.keys()),
    )
    for b_name, b_json in mp_cfg["length_buckets"].items():
      b_code = masked_prefill_runner.LENGTH_BUCKET_THRESHOLDS[b_name]
      self.assertEqual(b_json["max_seq_len"], b_code["max_seq_len"])
      self.assertEqual(b_json["max_kl"], b_code["max_kl"])
      self.assertEqual(b_json["mean_kl"], b_code["mean_kl"])
      expected_p99 = 0.005 if b_name == "2049 - 4096" else 0.002
      self.assertEqual(b_json["p99_kl"], expected_p99)
      self.assertEqual(b_json["p99_kl"], b_code["p99_kl"])
      self.assertEqual(b_json["top1_agreement"], b_code["top1_agreement"])
      self.assertEqual(b_code["p95_kl"], b_json["p95_kl"])
      self.assertLessEqual(b_json["p95_kl"], b_json["p99_kl"])
      self.assertEqual(b_code["mean_cos_sim"], mp_cfg["mean_cos_sim"])

  def test_masked_prefill_mm_cossim_and_determinism_negative_controls(self) -> None:
    """Tests masked_prefill negative controls on cos_sim_diagnostic_only, rerun determinism, and mask mismatch."""
    fx = self._build_mm_slot_fixture(seed=101, active_slot=0, noise_scale=20.0)
    tokens_np, token_types = fx["tokens_np"], fx["token_types"]
    padded_patches, mm_image_masks, mm_logits = fx["padded_slots"], fx["image_masks"], fx["mm_logits"]
    mp_dir = self.tmp_root / "masked_prefill_mm_nc"
    mp_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        mp_dir / "M1.npz",
        sample_id=np.array("M1"),
        tokens=tokens_np,
        logits=mm_logits,
        patches=padded_patches,
        image_masks=mm_image_masks,
        grid_hw=np.array([[6, 6]], dtype=np.int32),
        token_types=token_types,
        num_images=np.array(1, dtype=np.int32),
    )
    mp_args = self._make_mp_args(mm_golden_dir=mp_dir.as_posix(), output_json=(mp_dir / "summary.json").as_posix())
    mp_reports = masked_prefill_runner._main_impl(self.cfg_unscanned, mp_args, preloaded_model=self.mt_unscanned)  # pylint: disable=protected-access
    # Negative control 1: cos_sim_diagnostic_only=True on a multimodal sample must raise ValueError.
    with self.assertRaises(ValueError):
      masked_prefill_runner.evaluate_sample_gates(
          parity_metrics=mp_reports[0]["metrics"],
          batch_det={
              "rerun_bitwise_identical": True,
              "rerun_argmax_identical": True,
              "mean_batch_diff": 0.0,
              "mean_diff_threshold": 1e-4,
          },
          bucket_gates=masked_prefill_runner.get_length_bucket_thresholds(int(tokens_np.shape[0])),
          effective_max_kl=0.025,
          effective_min_cos=0.999,
          cos_sim_diagnostic_only=True,
          is_multimodal=True,
      )

    # Also test via .npz with cos_sim_diagnostic_only=True in main().
    bad_diag_dir = self.tmp_root / "masked_prefill_mm_bad_diag"
    bad_diag_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        bad_diag_dir / "M1.npz",
        sample_id=np.array("M1"),
        tokens=tokens_np,
        logits=mm_logits,
        patches=padded_patches,
        image_masks=mm_image_masks,
        grid_hw=np.array([[6, 6]], dtype=np.int32),
        token_types=token_types,
        num_images=np.array(1, dtype=np.int32),
        cos_sim_diagnostic_only=np.array(True),
    )
    bad_diag_args = copy.copy(mp_args)
    bad_diag_args.mm_golden_dir = bad_diag_dir.as_posix()
    with self.assertRaises((ValueError, SystemExit)) as cm:
      masked_prefill_runner.main(
          self.cfg_unscanned,
          bad_diag_args,
          preloaded_model=self.mt_unscanned,
      )
    if isinstance(cm.exception, SystemExit):
      self.assertEqual(cm.exception.code, 42)

    # Negative control 2: rerun determinism & PR #4447 mean batch drift + cross-row spike diagnostic pass.
    clean_batch = np.broadcast_to(mm_logits[None, ...], (4, mm_logits.shape[0], mm_logits.shape[1])).copy()
    # (2a) 1-ULP perturbation on Run 2 fails rerun_bitwise_identical and passed.
    run2_ulp = clean_batch.copy()
    run2_ulp[1, 2, 3] = np.nextafter(run2_ulp[1, 2, 3], np.float32(1e6))
    det_ulp = masked_prefill_runner.check_batch_slot_determinism(
        clean_batch,
        int(tokens_np.shape[0]),
        int(mm_logits.shape[-1]),
        rows_per_batch_shard=2,
        rerun_train_logits=run2_ulp,
    )
    self.assertFalse(det_ulp["rerun_bitwise_identical"])
    self.assertFalse(det_ulp["passed"])

    # (2b) Row mean drift > 1e-4 fails even when reruns match bitwise.
    drifted_batch = clean_batch.copy()
    drifted_batch[1:] += 3e-4
    det_drift = masked_prefill_runner.check_batch_slot_determinism(
        drifted_batch,
        int(tokens_np.shape[0]),
        int(mm_logits.shape[-1]),
        rows_per_batch_shard=2,
        rerun_train_logits=drifted_batch.copy(),
    )
    self.assertTrue(det_drift["rerun_bitwise_identical"])
    self.assertGreater(det_drift["mean_batch_diff"], 1e-4)
    self.assertFalse(det_drift["passed"])

    # (2c) Single-element row spike with mean_batch_diff <= 1e-4 and bitwise-identical rerun passes.
    spiked_batch = clean_batch.copy()
    spiked_batch[1, 0, 0] += np.float32(0.4)
    det_spike_pass = masked_prefill_runner.check_batch_slot_determinism(
        spiked_batch,
        int(tokens_np.shape[0]),
        int(mm_logits.shape[-1]),
        rows_per_batch_shard=2,
        rerun_train_logits=spiked_batch.copy(),
    )
    self.assertTrue(det_spike_pass["rerun_bitwise_identical"])
    self.assertLessEqual(det_spike_pass["mean_batch_diff"], 1e-4)
    self.assertTrue(det_spike_pass["passed"])
    self.assertAlmostEqual(det_spike_pass["intra_shard_max_diff"], 0.4, places=5)

    # Negative control 3: sum(image_masks) != num_images raises ValueError.
    with self.assertRaises(ValueError):
      masked_prefill_runner.prepare_ds41_mm_batch_inputs(
          padded_patches,
          4,
          max_images_per_sample=4,
          image_masks=np.array([1, 1, 0, 0], dtype=np.int32),
          num_images=1,
      )
    with self.assertRaises(ValueError):
      masked_prefill_runner.get_data(
          {
              "sample_id": "M1",
              "tokens": tokens_np.tolist(),
              "logits": mm_logits,
              "patches": padded_patches,
              "image_masks": np.array([1, 1, 0, 0], dtype=np.int32),
              "num_images": 1,
          },
          self.cfg_unscanned,
          max_images_per_sample=4,
      )

    # Negative control 4: mismatched token_types length or missing image-span entries raises ValueError in main().
    bad_mp_tt_dir = self.tmp_root / "masked_prefill_mm_bad_tt"
    bad_mp_tt_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        bad_mp_tt_dir / "M1.npz",
        sample_id=np.array("M1"),
        tokens=tokens_np,
        logits=mm_logits,
        patches=padded_patches,
        image_masks=mm_image_masks,
        grid_hw=np.array([[6, 6]], dtype=np.int32),
        token_types=token_types[:-3],
        num_images=np.array(1, dtype=np.int32),
    )
    bad_mp_tt_args = copy.copy(mp_args)
    bad_mp_tt_args.mm_golden_dir = bad_mp_tt_dir.as_posix()
    with self.assertRaises((ValueError, SystemExit)) as cm:
      masked_prefill_runner.main(
          self.cfg_unscanned,
          bad_mp_tt_args,
          preloaded_model=self.mt_unscanned,
      )
    if isinstance(cm.exception, SystemExit):
      self.assertEqual(cm.exception.code, 42)

    no_img_tt_dir = self.tmp_root / "masked_prefill_mm_no_img_tt"
    no_img_tt_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        no_img_tt_dir / "M1.npz",
        sample_id=np.array("M1"),
        tokens=tokens_np,
        logits=mm_logits,
        patches=padded_patches,
        image_masks=mm_image_masks,
        grid_hw=np.array([[6, 6]], dtype=np.int32),
        token_types=np.full_like(token_types, -1),
        num_images=np.array(1, dtype=np.int32),
    )
    no_img_tt_args = copy.copy(mp_args)
    no_img_tt_args.mm_golden_dir = no_img_tt_dir.as_posix()
    with self.assertRaises((ValueError, SystemExit)) as cm:
      masked_prefill_runner.main(
          self.cfg_unscanned,
          no_img_tt_args,
          preloaded_model=self.mt_unscanned,
      )
    if isinstance(cm.exception, SystemExit):
      self.assertEqual(cm.exception.code, 42)

  def test_masked_prefill_mm_token_types_mask_and_scope_gating(self) -> None:
    """Tests masked_prefill token_types validation, text_positions scoping, and rerun scoping."""
    fx = self._build_mm_slot_fixture(seed=101, active_slot=0, noise_scale=20.0)
    tokens_np, valid_patch_0, token_types, img_tok_id = (
        fx["tokens_np"],
        fx["valid_patch_0"],
        fx["token_types"],
        fx["img_tok_id"],
    )
    padded_patches, mm_image_masks, mm_logits = fx["padded_slots"], fx["image_masks"], fx["mm_logits"]
    _run_mp_single_npz = self._run_mp_single_npz
    # Negative controls on masked_prefill_runner:
    # Multimodal sample missing token_types raises ValueError.
    with self.assertRaises(ValueError):
      _run_mp_single_npz(
          "mp_neg_missing_tt",
          sample_id=np.array("M1"),
          tokens=tokens_np,
          logits=mm_logits,
          patches=padded_patches,
          image_masks=mm_image_masks,
          num_images=np.array(1, dtype=np.int32),
      )

    # Out-of-range (4, -2) and non-integer (float32, bool) token_types raise ValueError naming {-1, 0, 1, 2, 3}.
    for mp_bad_label, mp_bad_tt_arr in (
        ("above_max_4", np.where(np.arange(token_types.shape[0]) == 0, 4, token_types).astype(np.int32)),
        ("below_min_neg2", np.where(np.arange(token_types.shape[0]) == 0, -2, token_types).astype(np.int32)),
        ("float32_dtype", token_types.astype(np.float32)),
        ("bool_dtype", (token_types >= 0)),
    ):
      with self.subTest(mp_bad_tt=mp_bad_label):
        with self.assertRaisesRegex(ValueError, r"\{-1, 0, 1, 2, 3\}"):
          _run_mp_single_npz(
              f"mp_neg_invalid_tt_{mp_bad_label}",
              sample_id=np.array("M1"),
              tokens=tokens_np,
              logits=mm_logits,
              patches=padded_patches,
              image_masks=mm_image_masks,
              token_types=mp_bad_tt_arr,
              num_images=np.array(1, dtype=np.int32),
          )

    # Mismatch between token_types >= 0 and tokens == ds41_image_token_id raises ValueError.
    mp_first_txt_pos = int(np.flatnonzero(token_types == -1)[0])
    mp_first_img_pos = int(np.flatnonzero(token_types >= 0)[0])
    mp_tt_txt_marked_img = token_types.copy()
    mp_tt_txt_marked_img[mp_first_txt_pos] = 0
    mp_tt_img_marked_txt = token_types.copy()
    mp_tt_img_marked_txt[mp_first_img_pos] = -1
    for mp_mismatch_name, mp_bad_align_tt in (
        ("text_marked_img_start", mp_tt_txt_marked_img),
        ("img_marked_text", mp_tt_img_marked_txt),
    ):
      with self.subTest(mp_align_mismatch=mp_mismatch_name):
        with self.assertRaisesRegex(ValueError, "ds41_image_token_id"):
          _run_mp_single_npz(
              f"mp_neg_align_mismatch_{mp_mismatch_name}",
              sample_id=np.array("M1"),
              tokens=tokens_np,
              logits=mm_logits,
              patches=padded_patches,
              image_masks=mm_image_masks,
              token_types=mp_bad_align_tt,
              num_images=np.array(1, dtype=np.int32),
          )

    # Multimodal sample with all-1 token_types (no -1 text positions) raises ValueError.
    with self.assertRaises(ValueError):
      _run_mp_single_npz(
          "mp_neg_all_one_tt",
          sample_id=np.array("M1"),
          tokens=tokens_np,
          logits=mm_logits,
          patches=padded_patches,
          image_masks=mm_image_masks,
          token_types=np.ones_like(token_types, dtype=np.int32),
          num_images=np.array(1, dtype=np.int32),
      )

    # Text-only sample (_has_ds41_mm_images == False) declaring token_types >= 0 (0 or 1) raises ValueError.
    mp_text_tokens = np.where(tokens_np[:12] == img_tok_id, 5, tokens_np[:12]).astype(np.int32)
    for mp_bad_txt_label in (0, 1):
      mp_text_bad_tt = np.full((int(mp_text_tokens.shape[0]),), -1, dtype=np.int32)
      mp_text_bad_tt[0] = mp_bad_txt_label
      with self.assertRaises(ValueError):
        _run_mp_single_npz(
            f"mp_neg_text_with_img_tt_{mp_bad_txt_label}",
            use_text_path=True,
            sample_id=np.array("S0"),
            tokens=mp_text_tokens,
            logits=mm_logits[: int(mp_text_tokens.shape[0])],
            token_types=mp_text_bad_tt,
        )

    # Qwen3-style multimodal gate scope on masked_prefill_runner:
    # Corrupting ONLY image tokens ({0, 2, 3} frame tokens OR all {0, 1, 2, 3} image tokens) PASSES overall because
    # multimodal gating (including rerun/batch determinism gate) is strictly on text_positions (-1), while surfacing
    # spikes in image_positions_metrics and all_positions_metrics and NOT triggering FrozenTopK; corrupting TEXT (-1)
    # FAILS.
    mp_frame_idx = np.flatnonzero(np.isin(token_types, [0, 2, 3]))
    self.assertGreater(len(mp_frame_idx), 0)
    mp_bad_frame_logits = mm_logits.copy()
    mp_bad_frame_logits[mp_frame_idx, 0] += 25.0
    mp_frame_reports = _run_mp_single_npz(
        "mp_scope_corrupt_frame_tokens",
        sample_id=np.array("M1"),
        tokens=tokens_np,
        logits=mp_bad_frame_logits,
        patches=padded_patches,
        image_masks=mm_image_masks,
        token_types=token_types,
        num_images=np.array(1, dtype=np.int32),
    )
    with open(self.tmp_root / "mp_scope_corrupt_frame_tokens" / "summary.json", "r", encoding="utf-8") as f:
      mp_frame_summary = json.load(f)
    self.assertTrue(mp_frame_summary["passed"])
    self.assertTrue(mp_frame_summary["all_passed"])
    self.assertLessEqual(mp_frame_summary["max_kl"], 1e-6)
    self.assertTrue(mp_frame_reports[0]["passed"])
    self.assertEqual(mp_frame_reports[0]["failure_reasons"], [])
    self.assertFalse(mp_frame_reports[0]["gates"]["max_kl_pass"])
    self.assertGreater(mp_frame_reports[0]["all_positions_metrics"]["max_kl"], 1.0)
    self.assertGreater(mp_frame_reports[0]["image_positions_metrics"]["max_kl"], 1.0)
    self.assertTrue(all(mp_frame_reports[0]["text_positions_gates"].values()))
    self.assertLessEqual(mp_frame_reports[0]["text_positions_metrics"]["max_kl"], 1e-6)
    self.assertLessEqual(mp_frame_reports[0]["max_kl"], 1e-6)
    self.assertEqual(
        mp_frame_reports[0]["frozen_topk_diagnostic"],
        {"ran": False, "reason": "text_positions_passed"},
    )

    mp_all_img_idx = np.flatnonzero(token_types != -1)
    mp_bad_all_img_logits = mm_logits.copy()
    mp_bad_all_img_logits[mp_all_img_idx, 0] += 25.0
    mp_all_img_reports = _run_mp_single_npz(
        "mp_scope_corrupt_all_image_tokens",
        sample_id=np.array("M1"),
        tokens=tokens_np,
        logits=mp_bad_all_img_logits,
        patches=padded_patches,
        image_masks=mm_image_masks,
        token_types=token_types,
        num_images=np.array(1, dtype=np.int32),
    )
    self.assertTrue(mp_all_img_reports[0]["passed"])
    self.assertGreater(mp_all_img_reports[0]["image_positions_metrics"]["max_kl"], 1.0)
    self.assertGreater(mp_all_img_reports[0]["all_positions_metrics"]["max_kl"], 1.0)
    self.assertLessEqual(mp_all_img_reports[0]["text_positions_metrics"]["max_kl"], 1e-6)
    self.assertFalse(mp_all_img_reports[0]["frozen_topk_diagnostic"]["ran"])

    # Rerun determinism scoping on multimodal samples: image-only rerun perturbation PASSES text_positions_gates,
    # whereas text-position rerun perturbation FAILS text_positions_gates!
    orig_mp_gather = masked_prefill_runner._gather_and_free_logits  # pylint: disable=protected-access
    img_rerun_counter = {"n": 0}

    def _perturb_img_rerun(raw_logits: Any, s_len: int, v_size: int) -> tuple[np.ndarray, int]:
      host_arr, r_per_shard = orig_mp_gather(raw_logits, s_len, v_size)
      img_rerun_counter["n"] += 1
      if img_rerun_counter["n"] == 2:
        host_arr[0, mp_first_img_pos, 0] = np.nextafter(host_arr[0, mp_first_img_pos, 0], np.float32(1e6))
      return host_arr, r_per_shard

    with mock.patch.object(masked_prefill_runner, "_gather_and_free_logits", side_effect=_perturb_img_rerun):
      mp_img_rerun_reports = _run_mp_single_npz(
          "mp_scope_img_rerun_passes",
          sample_id=np.array("M1"),
          tokens=tokens_np,
          logits=mm_logits,
          patches=padded_patches,
          image_masks=mm_image_masks,
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )
    self.assertTrue(mp_img_rerun_reports[0]["passed"])
    self.assertTrue(mp_img_rerun_reports[0]["text_positions_metrics"]["rerun_bitwise_identical"])
    self.assertFalse(mp_img_rerun_reports[0]["image_positions_metrics"]["rerun_bitwise_identical"])
    self.assertFalse(mp_img_rerun_reports[0]["all_positions_metrics"]["rerun_bitwise_identical"])

    txt_rerun_counter = {"n": 0}

    def _perturb_txt_rerun(raw_logits: Any, s_len: int, v_size: int) -> tuple[np.ndarray, int]:
      host_arr, r_per_shard = orig_mp_gather(raw_logits, s_len, v_size)
      txt_rerun_counter["n"] += 1
      if txt_rerun_counter["n"] == 2:
        host_arr[0, mp_first_txt_pos, 0] = np.nextafter(host_arr[0, mp_first_txt_pos, 0], np.float32(1e6))
      return host_arr, r_per_shard

    with mock.patch.object(masked_prefill_runner, "_gather_and_free_logits", side_effect=_perturb_txt_rerun):
      with self.assertRaises(AssertionError):
        _run_mp_single_npz(
            "mp_scope_txt_rerun_fails",
            sample_id=np.array("M1"),
            tokens=tokens_np,
            logits=mm_logits,
            patches=padded_patches,
            image_masks=mm_image_masks,
            token_types=token_types,
            num_images=np.array(1, dtype=np.int32),
        )
    with open(self.tmp_root / "mp_scope_txt_rerun_fails" / "summary.json", "r", encoding="utf-8") as f:
      mp_txt_rerun_summary = json.load(f)
    self.assertFalse(mp_txt_rerun_summary["passed"])
    self.assertFalse(mp_txt_rerun_summary["samples"][0]["text_positions_gates"]["batch_determinism_pass"])
    self.assertFalse(mp_txt_rerun_summary["samples"][0]["text_positions_metrics"]["rerun_bitwise_identical"])

    mp_bad_text_logits = mm_logits.copy()
    mp_bad_text_logits[mp_first_txt_pos, 0] += 25.0
    with self.assertRaises(AssertionError):
      _run_mp_single_npz(
          "mp_scope_corrupt_text_tokens",
          sample_id=np.array("M1"),
          tokens=tokens_np,
          logits=mp_bad_text_logits,
          patches=padded_patches,
          image_masks=mm_image_masks,
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )
    with open(self.tmp_root / "mp_scope_corrupt_text_tokens" / "summary.json", "r", encoding="utf-8") as f:
      mp_txt_summary = json.load(f)
    self.assertFalse(mp_txt_summary["passed"])
    self.assertFalse(mp_txt_summary["all_passed"])
    self.assertFalse(mp_txt_summary["samples"][0]["text_positions_gates"]["max_kl_pass"])
    self.assertFalse(mp_txt_summary["samples"][0]["gates"]["max_kl_pass"])
    self.assertEqual(
        mp_txt_summary["samples"][0]["frozen_topk_diagnostic"],
        {"ran": False, "reason": "missing_ref_topk_experts"},
    )

    # Non-binary image_masks ([-1, 2, 0, 0] with num_images=1) raises ValueError.
    with self.assertRaises(ValueError):
      masked_prefill_runner.prepare_ds41_mm_batch_inputs(
          padded_patches,
          4,
          max_images_per_sample=4,
          image_masks=np.array([-1, 2, 0, 0], dtype=np.int32),
          num_images=1,
      )
    with self.assertRaises(ValueError):
      _run_mp_single_npz(
          "mp_neg_nonbinary_mask",
          sample_id=np.array("M1"),
          tokens=tokens_np,
          logits=mm_logits,
          patches=padded_patches,
          image_masks=np.array([-1, 2, 0, 0], dtype=np.int32),
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )

    # Padded-slot image_masks ([0, 1, 0, 0] on n_img=1 patches [1, P, 588], num_images=1) raises ValueError.
    with self.assertRaises(ValueError):
      masked_prefill_runner.prepare_ds41_mm_batch_inputs(
          valid_patch_0,
          4,
          max_images_per_sample=4,
          image_masks=np.array([0, 1, 0, 0], dtype=np.int32),
          num_images=1,
      )
    with self.assertRaises(ValueError):
      _run_mp_single_npz(
          "mp_neg_padded_slot_mask",
          sample_id=np.array("M1"),
          tokens=tokens_np,
          logits=mm_logits,
          patches=valid_patch_0,
          image_masks=np.array([0, 1, 0, 0], dtype=np.int32),
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )

    # All-zero image_masks ([0, 0, 0, 0] with num_images=None) and n_img=0 raise ValueError.
    with self.assertRaises(ValueError):
      masked_prefill_runner.prepare_ds41_mm_batch_inputs(
          padded_patches,
          4,
          max_images_per_sample=4,
          image_masks=np.array([0, 0, 0, 0], dtype=np.int32),
          num_images=None,
      )
    with self.assertRaises(ValueError):
      masked_prefill_runner.prepare_ds41_mm_batch_inputs(
          np.zeros((0, valid_patch_0.shape[1], valid_patch_0.shape[2]), dtype=np.float32),
          4,
          max_images_per_sample=4,
      )
    with self.assertRaises(ValueError):
      _run_mp_single_npz(
          "mp_neg_all_zero_mask",
          sample_id=np.array("M1"),
          tokens=tokens_np,
          logits=mm_logits,
          patches=padded_patches,
          image_masks=np.array([0, 0, 0, 0], dtype=np.int32),
          token_types=token_types,
      )

  def test_masked_prefill_mm_tie_flip_envelope_and_negative_controls(self) -> None:
    """Tests masked_prefill multimodal tie-flip envelope pass and negative controls."""
    fx = self._build_mm_slot_fixture(seed=101, active_slot=0, noise_scale=20.0)
    tokens_np, token_types = fx["tokens_np"], fx["token_types"]
    padded_patches, mm_image_masks, mm_logits = fx["padded_slots"], fx["image_masks"], fx["mm_logits"]
    _run_mp_single_npz = self._run_mp_single_npz
    # Tie-flip envelope E2E multimodal .npz controls (exercising both all_positions and text_positions slicing):
    mp_text_idx = int(np.flatnonzero(token_types == -1)[0])

    # (i) Positive near-tie envelope pass: 1 text token with primary KL ~ 1.4e-3 > max_kl_div=1e-3,
    # primary p99_kl <= 2e-3 on both all_positions and text_positions, resolved by tie_flip_logits.
    mp_neartie_logits = mm_logits.copy()
    mp_neartie_logits[mp_text_idx] = _perturb_row_to_target_kl(mm_logits[mp_text_idx], 1.4e-3)
    with self.assertRaises(AssertionError):
      _run_mp_single_npz(
          "mp_env_neartie_without_env",
          enforce_buckets=False,
          max_kl_override=1e-3,
          sample_id=np.array("M1"),
          tokens=tokens_np,
          logits=mp_neartie_logits,
          patches=padded_patches,
          image_masks=mm_image_masks,
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )
    mp_env_reports = _run_mp_single_npz(
        "mp_env_neartie_with_env",
        enforce_buckets=False,
        max_kl_override=1e-3,
        sample_id=np.array("M1"),
        tokens=tokens_np,
        logits=mp_neartie_logits,
        tie_flip_logits=mm_logits,
        patches=padded_patches,
        image_masks=mm_image_masks,
        token_types=token_types,
        num_images=np.array(1, dtype=np.int32),
    )
    self.assertTrue(mp_env_reports[0]["passed"])
    # On multimodal samples, tie_flip_logits applies ONLY to text_positions max_kl.
    self.assertFalse(mp_env_reports[0]["metrics"]["tie_flip_envelope_used"])
    self.assertGreater(mp_env_reports[0]["metrics"]["max_kl"], 1e-3)
    self.assertFalse(mp_env_reports[0]["image_positions_metrics"]["tie_flip_envelope_used"])
    self.assertTrue(mp_env_reports[0]["text_positions_metrics"]["tie_flip_envelope_used"])
    self.assertGreater(mp_env_reports[0]["text_positions_metrics"]["raw_primary_max_kl"], 1e-3)
    self.assertLessEqual(mp_env_reports[0]["text_positions_metrics"]["max_kl"], 1e-6)
    self.assertTrue(mp_env_reports[0]["text_positions_gates"]["p99_kl_pass"])

    # (ii) Single-token +1.5 * max_kl_limit spike on text_positions with envelope present:
    # Bucket max_kl_limit for <= 256 tokens is 0.025, so +1.5 * 0.025 = 0.0375 MUST fail text_positions max_kl_pass!
    mp_corrupt_both = mm_logits.copy()
    mp_corrupt_both[mp_text_idx] = _perturb_row_to_target_kl(mm_logits[mp_text_idx], 1.5 * 0.025)
    with self.assertRaises(AssertionError):
      _run_mp_single_npz(
          "mp_env_corrupt_both",
          enforce_buckets=True,
          sample_id=np.array("M1"),
          tokens=tokens_np,
          logits=mp_corrupt_both,
          tie_flip_logits=mp_corrupt_both,
          patches=padded_patches,
          image_masks=mm_image_masks,
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )
    with open(self.tmp_root / "mp_env_corrupt_both" / "summary.json", "r", encoding="utf-8") as f:
      mp_corrupt_both_summary = json.load(f)
    self.assertFalse(mp_corrupt_both_summary["passed"])
    self.assertFalse(mp_corrupt_both_summary["samples"][0]["passed"])
    self.assertFalse(mp_corrupt_both_summary["samples"][0]["text_positions_gates"]["max_kl_pass"])
    self.assertGreater(mp_corrupt_both_summary["samples"][0]["text_positions_metrics"]["max_kl"], 0.025)

    # (iii) Primary p99_kl > 0.002 fails p99_kl_pass even when tie_flip_logits == mm_logits (max_kl == 0).
    mp_p99_bad = mm_logits.copy()
    mp_p99_bad[mp_text_idx] = _perturb_row_to_target_kl(mm_logits[mp_text_idx], 4.0e-3)
    with self.assertRaises(AssertionError):
      _run_mp_single_npz(
          "mp_env_p99_fail",
          enforce_buckets=True,
          sample_id=np.array("M1"),
          tokens=tokens_np,
          logits=mp_p99_bad,
          tie_flip_logits=mm_logits,
          patches=padded_patches,
          image_masks=mm_image_masks,
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )

    # (iv) Wrong-shape or NaN tie_flip_logits in .npz raises ValueError.
    with self.assertRaises(ValueError):
      _run_mp_single_npz(
          "mp_env_bad_shape",
          sample_id=np.array("M1"),
          tokens=tokens_np,
          logits=mm_logits,
          tie_flip_logits=mm_logits[:, :-1],
          patches=padded_patches,
          image_masks=mm_image_masks,
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )
    mp_nan_tf = mm_logits.copy()
    mp_nan_tf[0, 0] = np.nan
    with self.assertRaises(ValueError):
      _run_mp_single_npz(
          "mp_env_bad_nan",
          sample_id=np.array("M1"),
          tokens=tokens_np,
          logits=mm_logits,
          tie_flip_logits=mp_nan_tf,
          patches=padded_patches,
          image_masks=mm_image_masks,
          token_types=token_types,
          num_images=np.array(1, dtype=np.int32),
      )

  def test_per_token_kl_float64_129280_vocab_precision_and_negative_control(self) -> None:
    """Verifies host float64 per-token KL on 129,280-vocab float32 logits plus 1e-6 and 1.5e-3 negative controls."""
    _assert_129280_vocab_float64_kl_precision_and_negative_controls(self)

  def _capture_clean_mm_routing_fixture(self) -> dict[str, Any]:
    """Captures clean logits and per-layer top-k experts on unscanned mini-twin for FrozenTopK tests."""
    short_seq_len = 36
    self.assertLess(short_seq_len, int(self.cfg_unscanned.max_target_length))
    batch = multimodal.build_mini_vl_batch(
        self.ref_args,
        grid=multimodal.MINI_GRID_PADDED,
        batch_size=1,
        seq_len=short_seq_len,
        span_starts=((2,),),
        seed=2026,
    )
    tokens_np = batch.input_ids.numpy().astype(np.int32)[0]
    token_types = batch.token_types.numpy().astype(np.int32)[0]
    valid_patch_0 = batch.patches_bnpd.numpy().astype(np.float32)[0]
    padded_4_slots = np.zeros((4, valid_patch_0.shape[1], valid_patch_0.shape[2]), dtype=np.float32)
    padded_4_slots[0] = valid_patch_0[0]
    image_mask_slot1 = np.array([1, 0, 0, 0], dtype=np.int32)

    num_layers = int(self.cfg_unscanned.num_decoder_layers)
    top_k = int(self.cfg_unscanned.num_experts_per_tok)
    num_experts = int(self.cfg_unscanned.num_experts)

    # Record clean logits and exact per-layer top-k selected expert indices (uint16 [num_layers, S, top_k])
    # on unperturbed mt_unscanned with S < max_target_length (exercising sequence padding to 64).
    ids_pad = np.zeros((1, int(self.cfg_unscanned.max_target_length)), dtype=np.int32)
    ids_pad[0, :short_seq_len] = tokens_np
    pos_pad = np.broadcast_to(
        np.arange(int(self.cfg_unscanned.max_target_length), dtype=np.int32)[None, :],
        ids_pad.shape,
    ).copy()
    seg_pad = np.zeros_like(ids_pad, dtype=np.int32)
    seg_pad[0, :short_seq_len] = 1

    captured_layer_topk: list[np.ndarray] = []
    orig_routing = moe.RoutedMoE.deepseek_routing

    def _capture_routing(
        self_moe: moe.RoutedMoE,
        gate_logits: jax.Array,
        pre_bias_logits: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
      weights, indices = orig_routing(self_moe, gate_logits, pre_bias_logits)
      captured_layer_topk.append(np.asarray(indices[0, :short_seq_len, :], dtype=np.uint16))
      return weights, indices

    moe.RoutedMoE.deepseek_routing = _capture_routing  # type: ignore[method-assign]
    try:
      clean_full_logits = np.asarray(
          self.mt_unscanned(
              decoder_input_tokens=jnp.asarray(ids_pad, dtype=jnp.int32),
              decoder_positions=jnp.asarray(pos_pad, dtype=jnp.int32),
              decoder_segment_ids=jnp.asarray(seg_pad, dtype=jnp.int32),
              encoder_images=jnp.asarray(padded_4_slots[None, ...], dtype=jnp.float32),
              encoder_image_masks=jnp.asarray(image_mask_slot1[None, :], dtype=jnp.int32),
              enable_dropout=False,
          )[0, :short_seq_len, :],
          dtype=np.float32,
      )
    finally:
      moe.RoutedMoE.deepseek_routing = orig_routing  # type: ignore[method-assign]

    first_dense = int(self.cfg_unscanned.first_num_dense_layers)
    self.assertEqual(len(captured_layer_topk), num_layers - first_dense)
    ref_topk_experts = np.zeros((num_layers, short_seq_len, top_k), dtype=np.uint16)
    for moe_idx, layer_arr in enumerate(captured_layer_topk, start=first_dense):
      ref_topk_experts[moe_idx] = layer_arr

    return {
        "tokens_np": tokens_np,
        "token_types": token_types,
        "padded_4_slots": padded_4_slots,
        "image_mask_slot1": image_mask_slot1,
        "clean_full_logits": clean_full_logits,
        "ref_topk_experts": ref_topk_experts,
        "num_layers": num_layers,
        "num_experts": num_experts,
        "top_k": top_k,
        "first_dense": first_dense,
        "short_seq_len": short_seq_len,
    }

  def test_frozen_topk_validation_and_dense_prefix_padding(self) -> None:
    """Verifies dense prefix zero-padding and negative controls on ref_topk_experts validation."""
    ft = self._capture_clean_mm_routing_fixture()
    ref_topk_experts, num_layers, num_experts, top_k, first_dense, short_seq_len = (
        ft["ref_topk_experts"],
        ft["num_layers"],
        ft["num_experts"],
        ft["top_k"],
        ft["first_dense"],
        ft["short_seq_len"],
    )
    # Verify zero-filled dense prefix layers (e.g., layer 0 on 40L 749B where moe_layer_ids=1..num_layers-1)
    # pass prepare_padded_ref_topk_experts cleanly while duplicate indices in an MoE layer raise ValueError.
    dense_prefix_experts = ref_topk_experts.copy()
    dense_prefix_experts[0] = 0
    padded_dense_prefix = deepseek_v41_frozen_topk.prepare_padded_ref_topk_experts(
        dense_prefix_experts,
        sample_name="L1",
        num_layers=num_layers,
        seq_len=short_seq_len,
        padded_seq_len=int(self.cfg_unscanned.max_target_length),
        batch_size=4,
        top_k=top_k,
        num_experts=num_experts,
        moe_layer_ids=list(range(1, num_layers)),
    )
    self.assertEqual(
        padded_dense_prefix.shape,
        (num_layers, 4, int(self.cfg_unscanned.max_target_length), top_k),
    )

    # Validate negative controls on validate_raw_ref_topk_experts and prepare_padded_ref_topk_experts.
    with self.assertRaises(ValueError):
      deepseek_v41_frozen_topk.validate_raw_ref_topk_experts(
          ref_topk_experts.astype(np.float32), sample_name="L1", expected_seq_len=short_seq_len
      )
    with self.assertRaises(ValueError):
      deepseek_v41_frozen_topk.validate_raw_ref_topk_experts(
          ref_topk_experts[:, :-1, :], sample_name="L1", expected_seq_len=short_seq_len
      )
    bad_oob = ref_topk_experts.copy()
    bad_oob[1, 0, 0] = num_experts
    with self.assertRaises(ValueError):
      deepseek_v41_frozen_topk.prepare_padded_ref_topk_experts(
          bad_oob,
          sample_name="L1",
          num_layers=num_layers,
          seq_len=short_seq_len,
          padded_seq_len=int(self.cfg_unscanned.max_target_length),
          batch_size=4,
          top_k=top_k,
          num_experts=num_experts,
          moe_layer_ids=list(range(first_dense, num_layers)),
      )
    bad_dup = ref_topk_experts.copy()
    bad_dup[1, 0, 1] = bad_dup[1, 0, 0]
    with self.assertRaises(ValueError):
      deepseek_v41_frozen_topk.prepare_padded_ref_topk_experts(
          bad_dup,
          sample_name="L1",
          num_layers=num_layers,
          seq_len=short_seq_len,
          padded_seq_len=int(self.cfg_unscanned.max_target_length),
          batch_size=4,
          top_k=top_k,
          num_experts=num_experts,
          moe_layer_ids=list(range(first_dense, num_layers)),
      )

  def test_frozen_topk_teacher_forced_diagnostic_scanned_and_unscanned(self) -> None:
    """Tests failure-only FrozenTopK diagnostic under jax.jit for scanned and unscanned layouts."""
    ft = self._capture_clean_mm_routing_fixture()
    tokens_np, token_types, padded_4_slots, image_mask_slot1 = (
        ft["tokens_np"],
        ft["token_types"],
        ft["padded_4_slots"],
        ft["image_mask_slot1"],
    )
    clean_full_logits, ref_topk_experts = ft["clean_full_logits"], ft["ref_topk_experts"]
    num_layers, num_experts = ft["num_layers"], ft["num_experts"]
    orig_routing = moe.RoutedMoE.deepseek_routing
    # Test BOTH scan_layers=False (unscanned) and scan_layers=True (scanned) end-to-end under jax.jit
    # across BOTH forward_pass_logit_checker and masked_prefill_runner!
    diag_root = self.tmp_root / "frozen_topk_e2e"
    diag_root.mkdir(parents=True, exist_ok=True)
    clean_npz_dir = diag_root / "clean_mm_npz"
    clean_npz_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        clean_npz_dir / "M1.npz",
        sample_id=np.array("M1"),
        tokens=tokens_np,
        logits=clean_full_logits,
        patches=padded_4_slots,
        image_masks=image_mask_slot1,
        grid_hw=np.array([[6, 6]], dtype=np.int32),
        token_types=token_types,
        num_images=np.array(1, dtype=np.int32),
        ref_topk_experts=ref_topk_experts,
    )

    bias_ramp = jnp.linspace(-30.0, 30.0, num_experts, dtype=jnp.float32)

    for layout_label, model, cfg in (
        ("unscanned", self.mt_unscanned, self.cfg_unscanned),
        ("scanned", self.mt_scanned, self.cfg_scanned),
    ):
      with self.subTest(layout=layout_label):
        fwd_pass_summary = diag_root / f"fwd_pass_{layout_label}.json"
        fwd_args = argparse.Namespace(
            atol=None,
            rtol=1e-5,
            token_size=None,
            max_kl_div=None,
            golden_logits_path="",
            mm_golden_logits_path=clean_npz_dir.as_posix(),
            thresholds_json=_THRESHOLDS_JSON_PATH.as_posix(),
            enable_long_text_gate=False,
            max_images_per_sample=4,
            summary_json=fwd_pass_summary.as_posix(),
            hf_model_path="",
            run_hf_model=False,
            output_logits_path="",
            gcs_output_logits_path="",
            clip_logits_epsilon=None,
            skip_first_token=False,
            ckpt_type="nnx",
            trust_remote_code=True,
            reference_model="",
        )
        mp_pass_summary = diag_root / f"mp_pass_{layout_label}.json"
        mp_args = argparse.Namespace(
            atol=None,
            max_kl_div=0.08,
            min_cos_sim=0.999,
            golden_logits_path="",
            mm_golden_dir=clean_npz_dir.as_posix(),
            max_images_per_sample=4,
            output_json=mp_pass_summary.as_posix(),
            hf_model_path="",
            run_hf_model=False,
            reference_model="",
            output_logits_path=(diag_root / f"mp_pass_{layout_label}.jsonl").as_posix(),
            gcs_output_logits_path="",
            clip_logits_epsilon=None,
            enforce_length_bucket_gates=True,
            skip_first_token=False,
            ckpt_type="nnx",
            trust_remote_code=True,
            token_size=None,
        )

        # 1. Passing gate: FrozenTopK MUST NOT run (zero extra compile / forward pass).
        with mock.patch.object(
            deepseek_v41_frozen_topk,
            "run_frozen_topk_forward_nnx",
            wraps=deepseek_v41_frozen_topk.run_frozen_topk_forward_nnx,
        ) as spy_frozen:
          fwd_ok = logit_runner.main(cfg, fwd_args, preloaded_model=model)
          mp_ok = masked_prefill_runner.main(cfg, mp_args, preloaded_model=model)
          self.assertEqual(spy_frozen.call_count, 0)
        self.assertTrue(fwd_ok["passed"])
        self.assertEqual(
            fwd_ok["samples"][0]["frozen_topk_diagnostic"],
            {"ran": False, "reason": "text_positions_passed"},
        )
        self.assertTrue(mp_ok[0]["passed"])
        self.assertEqual(
            mp_ok[0]["frozen_topk_diagnostic"],
            {"ran": False, "reason": "text_positions_passed"},
        )

        # 2. Perturb ONLY selection biases (gate.bias and gate.bias_vl) so unforced top-k routing flips
        #    and fails text_positions gates, while unbiased pre_bias_logits stays 100% unchanged!
        saved_biases: list[tuple[Any, Any, jax.Array, jax.Array]] = []
        if bool(cfg.scan_layers):
          for seg_idx in range(10):
            seg_attr = f"segments_{seg_idx}"
            if not hasattr(model.decoder, seg_attr):
              break
            stack = getattr(model.decoder, seg_attr)
            for sub_idx in range(10):
              layer_attr = f"layers_{sub_idx}"
              if not hasattr(stack, layer_attr):
                break
              sub_layer = getattr(stack, layer_attr)
              if hasattr(sub_layer, "mlp") and hasattr(sub_layer.mlp, "MoeBlock_0"):
                moe_mod = sub_layer.mlp.MoeBlock_0
                gate_mod = moe_mod.gate
                orig_b = gate_mod.bias[...]
                orig_bvl = gate_mod.bias_vl[...]
                saved_biases.append((moe_mod, gate_mod, orig_b, orig_bvl))
                b_sharding = orig_b.sharding
                bvl_sharding = orig_bvl.sharding
                delta = jnp.broadcast_to(bias_ramp, orig_b.shape)
                gate_mod.bias.set_value(jax.device_put(orig_b + delta, b_sharding))
                gate_mod.bias_vl.set_value(jax.device_put(orig_bvl - delta, bvl_sharding))
        else:
          for layer_idx in range(num_layers):
            layer = getattr(model.decoder, f"layers_{layer_idx}")
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "MoeBlock_0"):
              moe_mod = layer.mlp.MoeBlock_0
              gate_mod = moe_mod.gate
              orig_b = gate_mod.bias[...]
              orig_bvl = gate_mod.bias_vl[...]
              saved_biases.append((moe_mod, gate_mod, orig_b, orig_bvl))
              gate_mod.bias.set_value(jax.device_put(orig_b + bias_ramp, orig_b.sharding))
              gate_mod.bias_vl.set_value(jax.device_put(orig_bvl - bias_ramp, orig_bvl.sharding))

        self.assertGreater(len(saved_biases), 0)
        try:
          fwd_fail_args = copy.copy(fwd_args)
          fwd_fail_summary_path = diag_root / f"fwd_fail_{layout_label}.json"
          fwd_fail_args.summary_json = fwd_fail_summary_path.as_posix()

          mp_fail_args = copy.copy(mp_args)
          mp_fail_summary_path = diag_root / f"mp_fail_{layout_label}.json"
          mp_fail_args.output_json = mp_fail_summary_path.as_posix()
          mp_fail_args.output_logits_path = (diag_root / f"mp_fail_{layout_label}.jsonl").as_posix()

          with mock.patch.object(
              deepseek_v41_frozen_topk,
              "run_frozen_topk_forward_nnx",
              wraps=deepseek_v41_frozen_topk.run_frozen_topk_forward_nnx,
          ) as spy_fail:
            with self.assertRaises(AssertionError):
              logit_runner.main(cfg, fwd_fail_args, preloaded_model=model)
            self.assertEqual(spy_fail.call_count, 1)

            with self.assertRaises(AssertionError):
              masked_prefill_runner.main(cfg, mp_fail_args, preloaded_model=model)
            self.assertEqual(spy_fail.call_count, 2)

          for summary_path in (fwd_fail_summary_path, mp_fail_summary_path):
            with open(summary_path, "r", encoding="utf-8") as f:
              fail_payload = json.load(f)
            # FrozenTopK NEVER flips passed from False to True!
            self.assertFalse(fail_payload["passed"])
            self.assertFalse(fail_payload["all_passed"])
            sample_out = fail_payload["samples"][0]
            self.assertFalse(sample_out["passed"])
            self.assertGreater(sample_out["text_positions_metrics"]["max_kl"], 0.05)
            diag_out = sample_out["frozen_topk_diagnostic"]
            self.assertIsNotNone(diag_out)
            self.assertTrue(diag_out["ran"])
            # Teacher-forced ref_topk_experts collapses KL divergence back to ~0 across all scopes!
            self.assertLessEqual(diag_out["text_positions_metrics"]["max_kl"], 1e-5)
            self.assertLessEqual(diag_out["image_positions_metrics"]["max_kl"], 1e-5)
            self.assertLessEqual(diag_out["all_positions_metrics"]["max_kl"], 1e-5)
        finally:
          for _, gate_mod, orig_b, orig_bvl in saved_biases:
            gate_mod.bias.set_value(orig_b)
            gate_mod.bias_vl.set_value(orig_bvl)

        # Verify model state and class method were restored cleanly.
        self.assertIs(moe.RoutedMoE.deepseek_routing, orig_routing)
        for moe_mod, _, _, _ in saved_biases:
          self.assertFalse(hasattr(moe_mod, "_frozen_topk_indices"))

  def _stage_clean_frozen_topk_sample_dict(self, sample_id: str = "M1", short_seq_len: int = 36) -> dict[str, Any]:
    """Runs `run_natural_routing_forward_with_trace_nnx` on `mt_unscanned` and builds a clean `mm_v3` sample."""
    batch = multimodal.build_mini_vl_batch(
        self.ref_args,
        grid=multimodal.MINI_GRID_PADDED,
        batch_size=1,
        seq_len=short_seq_len,
        span_starts=((2,),),
        seed=2026,
    )
    tokens_np = batch.input_ids.numpy().astype(np.int32)[0]
    token_types = batch.token_types.numpy().astype(np.int32)[0]
    valid_patch_0 = batch.patches_bnpd.numpy().astype(np.float32)[0]
    padded_4_slots = np.zeros((4, valid_patch_0.shape[1], valid_patch_0.shape[2]), dtype=np.float32)
    padded_4_slots[0] = valid_patch_0[0]
    image_mask_slot1 = np.array([1, 0, 0, 0], dtype=np.int32)

    max_len = int(self.cfg_unscanned.max_target_length)
    gbs = int(self.cfg_unscanned.global_batch_size_to_train_on)
    ids_1 = np.zeros((1, max_len), dtype=np.int32)
    ids_1[0, :short_seq_len] = tokens_np
    ids_b = jnp.tile(jnp.asarray(ids_1, dtype=jnp.int32), (gbs, 1))
    pos_b = jnp.broadcast_to(jnp.arange(max_len, dtype=jnp.int32)[None, :], (gbs, max_len))
    seg_1 = np.zeros((1, max_len), dtype=np.int32)
    seg_1[0, :short_seq_len] = 1
    seg_b = jnp.tile(jnp.asarray(seg_1, dtype=jnp.int32), (gbs, 1))
    imgs_b = jnp.tile(jnp.asarray(padded_4_slots[None, ...], dtype=jnp.float32), (gbs, 1, 1, 1))
    masks_b = jnp.tile(jnp.asarray(image_mask_slot1[None, :], dtype=jnp.int32), (gbs, 1))

    nat_res = deepseek_v41_frozen_topk.run_natural_routing_forward_with_trace_nnx(
        self.mt_unscanned,
        self.cfg_unscanned,
        self.mesh,
        sample_name=sample_id,
        ids=ids_b,
        decoder_positions=pos_b,
        decoder_segment_ids=seg_b,
        images=imgs_b,
        image_masks=masks_b,
    )
    clean_logits = np.asarray(nat_res.logits[0, :short_seq_len, :], dtype=np.float32)
    ref_topk_experts = np.asarray(nat_res.tpu_moe_topk[:, 0, :short_seq_len, :], dtype=np.uint16)
    num_layers = int(ref_topk_experts.shape[0])
    ref_gate_boundary_ulp = np.full((num_layers, short_seq_len), 1.0e-7, dtype=np.float32)
    ref_gate_margins = np.full((num_layers, short_seq_len), 20.0 * 1.0e-7, dtype=np.float32)
    ref_gate_margins[0, :] = 0.0
    ref_gate_boundary_ulp[0, :] = 0.0

    sorted_idx_layers = sorted(nat_res.tpu_indexer_topk.keys())
    ref_indexer_layer_ids = np.asarray(sorted_idx_layers, dtype=np.int32)
    tpu_indexer_topk_0based = np.stack(
        [np.asarray(nat_res.tpu_indexer_topk[lid][0, :short_seq_len, :], dtype=np.int32) for lid in sorted_idx_layers],
        axis=0,
    )
    ref_indexer_topk = np.where(
        tpu_indexer_topk_0based >= 0,
        tpu_indexer_topk_0based + int(short_seq_len),
        -1,
    ).astype(np.int32)
    n_idx_layers = int(ref_indexer_layer_ids.shape[0])
    ref_indexer_boundary_ulp = np.full((n_idx_layers, short_seq_len), 1.0e-6, dtype=np.float32)
    ref_indexer_margins = np.full((n_idx_layers, short_seq_len), 20.0 * 1.0e-6, dtype=np.float32)

    return {
        "sample_id": np.array(sample_id),
        "tokens": tokens_np,
        "logits": clean_logits,
        "patches": padded_4_slots,
        "image_masks": image_mask_slot1,
        "grid_hw": np.array([[6, 6]], dtype=np.int32),
        "token_types": token_types,
        "num_images": np.array(1, dtype=np.int32),
        "ref_topk_experts": ref_topk_experts,
        "ref_gate_margins": ref_gate_margins,
        "ref_gate_boundary_ulp": ref_gate_boundary_ulp,
        "ref_indexer_layer_ids": ref_indexer_layer_ids,
        "ref_indexer_topk": ref_indexer_topk,
        "ref_indexer_margins": ref_indexer_margins,
        "ref_indexer_boundary_ulp": ref_indexer_boundary_ulp,
    }

  def test_router_agreement_low_margin_tolerance_and_indexer_corruption(self) -> None:
    """Tests router agreement low-margin tolerance, 7-key requirement, and high-margin indexer corruption."""
    base_sample = self._stage_clean_frozen_topk_sample_dict("M1", short_seq_len=36)
    nc1_root = self.tmp_root / "frozen_topk_nc1"
    clean_dir = nc1_root / "mm_v3_clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    np.savez(clean_dir / "M1.npz", **base_sample)

    low_margin_dir = nc1_root / "mm_v3_low_margin_flip"
    low_margin_dir.mkdir(parents=True, exist_ok=True)
    low_sample = copy.deepcopy(base_sample)
    num_experts = int(self.cfg_unscanned.num_experts)
    cur_set = set(int(x) for x in low_sample["ref_topk_experts"][1, 5, :])
    alt_expert = next(e for e in range(num_experts) if e not in cur_set)
    low_sample["ref_topk_experts"][1, 5, -1] = np.uint16(alt_expert)
    # Margin 2.0 * boundary_ulp < 8.0 * boundary_ulp -> low-margin boundary flip is tolerated by router agreement
    # while FrozenTopK teacher-forces the uncorrupted reference routing in both runs when logits match!
    # To keep teacher-forced KL at 0 for the low-margin unit check on check_router_agreement:
    tpu_idx_topk_0based = np.where(
        base_sample["ref_indexer_topk"] >= 0,
        base_sample["ref_indexer_topk"] - 36,
        -1,
    ).astype(np.int32)
    res_low = deepseek_v41_frozen_topk.check_router_agreement(
        sample_name="M1",
        seq_len=36,
        token_types=base_sample["token_types"],
        tpu_moe_topk=base_sample["ref_topk_experts"],
        ref_topk_experts=low_sample["ref_topk_experts"],
        ref_gate_margins=np.where(
            np.arange(int(base_sample["ref_topk_experts"].shape[0]))[:, None] == 1,
            2.0 * base_sample["ref_gate_boundary_ulp"],
            base_sample["ref_gate_margins"],
        ).astype(np.float32),
        ref_gate_boundary_ulp=base_sample["ref_gate_boundary_ulp"],
        tpu_indexer_topk=tpu_idx_topk_0based,
        ref_indexer_layer_ids=base_sample["ref_indexer_layer_ids"],
        ref_indexer_topk=base_sample["ref_indexer_topk"],
        ref_indexer_margins=base_sample["ref_indexer_margins"],
        ref_indexer_boundary_ulp=base_sample["ref_indexer_boundary_ulp"],
        ulp_multiplier=8.0,
        raise_on_failure=False,
    )
    self.assertTrue(res_low["passed"])
    self.assertEqual(res_low["moe_router"]["mismatches_above_threshold"], 0)
    self.assertEqual(res_low["moe_router"]["mismatches_below_threshold"], 1)

    # Unconditional 7-key requirement negative control:
    # Omitting any of the 4 indexer keys (`ref_indexer_topk`) returns False from `has_frozen_topk_routing_fields`
    # and raises `ValueError` naming the missing key in `extract_and_validate_frozen_topk_fields`.
    self.assertTrue(deepseek_v41_frozen_topk.has_frozen_topk_routing_fields(base_sample))
    missing_idx_sample = copy.deepcopy(base_sample)
    del missing_idx_sample["ref_indexer_topk"]
    self.assertFalse(deepseek_v41_frozen_topk.has_frozen_topk_routing_fields(missing_idx_sample))
    with self.assertRaisesRegex(ValueError, "ref_indexer_topk"):
      deepseek_v41_frozen_topk.extract_and_validate_frozen_topk_fields(
          missing_idx_sample,
          sample_name="M1",
          expected_seq_len=36,
          is_multimodal=True,
          require_frozen_topk=True,
      )

    # High-margin indexer corruption (margin = 20 * boundary_ulp >= 8 * boundary_ulp):
    # Note that at position s=35 (last token), changing an earlier or later indexer key or MoE expert at a
    # position that does not alter logits (or corrupting ref_indexer_topk at position s=35 while keeping
    # logits fixed to the forced run) must still fail check_router_agreement!
    bad_idx_sample = copy.deepcopy(base_sample)
    # Pick a valid reference-offset key index in [36, 72) not currently in ref_indexer_topk[0, 35, :]
    cur_idx_set = set(int(x) for x in bad_idx_sample["ref_indexer_topk"][0, 35, :] if int(x) >= 0)
    replacement_key = next(k for k in range(36, 72) if k not in cur_idx_set)
    bad_idx_sample["ref_indexer_topk"][0, 35, -1] = np.int32(replacement_key)
    res_bad_idx = deepseek_v41_frozen_topk.check_router_agreement(
        sample_name="M1",
        seq_len=36,
        token_types=base_sample["token_types"],
        tpu_moe_topk=base_sample["ref_topk_experts"],
        ref_topk_experts=base_sample["ref_topk_experts"],
        ref_gate_margins=base_sample["ref_gate_margins"],
        ref_gate_boundary_ulp=base_sample["ref_gate_boundary_ulp"],
        tpu_indexer_topk=tpu_idx_topk_0based,
        ref_indexer_layer_ids=base_sample["ref_indexer_layer_ids"],
        ref_indexer_topk=bad_idx_sample["ref_indexer_topk"],
        ref_indexer_margins=base_sample["ref_indexer_margins"],
        ref_indexer_boundary_ulp=base_sample["ref_indexer_boundary_ulp"],
        ulp_multiplier=8.0,
        raise_on_failure=False,
    )
    self.assertFalse(res_bad_idx["passed"])
    self.assertEqual(res_bad_idx["sparse_attention_indexer"]["mismatches_above_threshold"], 1)

  def test_router_agreement_e2e_high_margin_moe_bias_perturbation(self) -> None:
    """Negative control: high-margin MoE bias perturbation fails closed even when FrozenTopK KL is 0."""
    nc1_root = self.tmp_root / "router_agreement_nc1_e2e"
    clean_dir = nc1_root / "clean_v3"
    clean_dir.mkdir(parents=True, exist_ok=True)
    base_sample = self._stage_clean_frozen_topk_sample_dict()
    np.savez(clean_dir / "M1.npz", **base_sample)
    num_experts = int(self.cfg_unscanned.num_experts)
    # End-to-end checker verification on both unscanned and scanned models:
    # Perturb MoE gate.bias on the model so natural routing flips at high-margin positions (>= 8 ULP),
    # while FrozenTopK teacher-forced logits remain 100% identical to golden (max_kl == 0)!
    num_layers = int(self.cfg_unscanned.num_decoder_layers)
    bias_ramp = jnp.linspace(-30.0, 30.0, num_experts, dtype=jnp.float32)

    for layout_label, model, cfg in (
        ("unscanned", self.mt_unscanned, self.cfg_unscanned),
        ("scanned", self.mt_scanned, self.cfg_scanned),
    ):
      with self.subTest(layout=layout_label):
        fwd_ok_summary = nc1_root / f"fwd_ok_{layout_label}.json"
        fwd_args = argparse.Namespace(
            atol=None,
            rtol=1e-5,
            token_size=None,
            max_kl_div=None,
            golden_logits_path="",
            mm_golden_logits_path=clean_dir.as_posix(),
            thresholds_json=_THRESHOLDS_JSON_PATH.as_posix(),
            enable_long_text_gate=False,
            max_images_per_sample=4,
            summary_json=fwd_ok_summary.as_posix(),
            hf_model_path="",
            run_hf_model=False,
            output_logits_path="",
            gcs_output_logits_path="",
            clip_logits_epsilon=None,
            skip_first_token=False,
            ckpt_type="nnx",
            trust_remote_code=True,
            reference_model="",
            require_frozen_topk_gate=True,
            router_agreement_ulp_multiplier=8.0,
        )
        mp_ok_summary = nc1_root / f"mp_ok_{layout_label}.json"
        mp_args = argparse.Namespace(
            atol=None,
            max_kl_div=0.08,
            min_cos_sim=0.999,
            golden_logits_path="",
            mm_golden_dir=clean_dir.as_posix(),
            max_images_per_sample=4,
            output_json=mp_ok_summary.as_posix(),
            hf_model_path="",
            run_hf_model=False,
            reference_model="",
            output_logits_path="",
            gcs_output_logits_path="",
            clip_logits_epsilon=None,
            enforce_length_bucket_gates=True,
            skip_first_token=False,
            ckpt_type="nnx",
            trust_remote_code=True,
            token_size=None,
            require_frozen_topk_gate=True,
            router_agreement_ulp_multiplier=8.0,
        )
        fwd_res = logit_runner.main(cfg, fwd_args, preloaded_model=model)
        self.assertTrue(fwd_res["passed"])
        self.assertEqual(fwd_res["samples"][0]["frozen_topk_diagnostic"]["mode"], "frozen_topk_primary_gate")
        self.assertTrue(fwd_res["samples"][0]["router_agreement"]["passed"])
        self.assertTrue(fwd_res["samples"][0]["router_agreement"]["diagnostic_only"])
        self.assertTrue(fwd_res["samples"][0]["unforced_router_agreement_summary"]["diagnostic_only"])

        mp_res = masked_prefill_runner.main(cfg, mp_args, preloaded_model=model)
        self.assertTrue(mp_res[0]["passed"])
        self.assertEqual(mp_res[0]["frozen_topk_diagnostic"]["mode"], "frozen_topk_primary_gate")
        self.assertTrue(mp_res[0]["router_agreement"]["passed"])
        self.assertTrue(mp_res[0]["router_agreement"]["diagnostic_only"])
        self.assertTrue(mp_res[0]["unforced_router_agreement_summary"]["diagnostic_only"])

        # Now perturb gate.bias so natural routing flips at high-margin positions while FrozenTopK KL stays 0!
        # In 40-layer E2E FrozenTopK runs, forced-routing text logit gates remain strict PASS/FAIL
        # while E2E router_agreement is computed, logged, and persisted in summary JSON as a diagnostic.
        saved_biases: list[tuple[Any, jax.Array, jax.Array]] = []
        if bool(cfg.scan_layers):
          for seg_idx in range(10):
            seg_attr = f"segments_{seg_idx}"
            if not hasattr(model.decoder, seg_attr):
              break
            stack = getattr(model.decoder, seg_attr)
            for sub_idx in range(10):
              layer_attr = f"layers_{sub_idx}"
              if not hasattr(stack, layer_attr):
                break
              sub_layer = getattr(stack, layer_attr)
              if hasattr(sub_layer, "mlp") and hasattr(sub_layer.mlp, "MoeBlock_0"):
                gate_mod = sub_layer.mlp.MoeBlock_0.gate
                orig_b = gate_mod.bias[...]
                orig_bvl = gate_mod.bias_vl[...]
                saved_biases.append((gate_mod, orig_b, orig_bvl))
                delta = jnp.broadcast_to(bias_ramp, orig_b.shape)
                gate_mod.bias.set_value(jax.device_put(orig_b + delta, orig_b.sharding))
                gate_mod.bias_vl.set_value(jax.device_put(orig_bvl - delta, orig_bvl.sharding))
        else:
          for layer_idx in range(num_layers):
            layer = getattr(model.decoder, f"layers_{layer_idx}")
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "MoeBlock_0"):
              gate_mod = layer.mlp.MoeBlock_0.gate
              orig_b = gate_mod.bias[...]
              orig_bvl = gate_mod.bias_vl[...]
              saved_biases.append((gate_mod, orig_b, orig_bvl))
              gate_mod.bias.set_value(jax.device_put(orig_b + bias_ramp, orig_b.sharding))
              gate_mod.bias_vl.set_value(jax.device_put(orig_bvl - bias_ramp, orig_bvl.sharding))
        try:
          fwd_diag_args = copy.copy(fwd_args)
          fwd_diag_summary = nc1_root / f"fwd_diag_{layout_label}.json"
          fwd_diag_args.summary_json = fwd_diag_summary.as_posix()
          fwd_diag_res = logit_runner.main(cfg, fwd_diag_args, preloaded_model=model)
          self.assertTrue(fwd_diag_res["passed"])
          with open(fwd_diag_summary, "r", encoding="utf-8") as f:
            fwd_diag_payload = json.load(f)
          self.assertTrue(fwd_diag_payload["passed"])
          fwd_sample_rec = fwd_diag_payload["samples"][0]
          self.assertLessEqual(fwd_sample_rec["text_positions_metrics"]["max_kl"], 1e-5)
          self.assertEqual(fwd_sample_rec["failure_reasons"], [])
          self.assertFalse(fwd_sample_rec["router_agreement"]["passed"])
          self.assertTrue(fwd_sample_rec["router_agreement"]["diagnostic_only"])
          self.assertGreater(fwd_sample_rec["router_agreement"]["high_margin_moe_failure_count"], 0)
          self.assertGreater(len(fwd_sample_rec["router_agreement"]["high_margin_moe_failures"]), 0)
          self.assertFalse(fwd_sample_rec["router_agreement"]["moe_router"]["passed"])
          self.assertFalse(fwd_sample_rec["unforced_router_agreement_summary"]["passed"])
          self.assertTrue(fwd_sample_rec["unforced_router_agreement_summary"]["diagnostic_only"])

          mp_diag_args = copy.copy(mp_args)
          mp_diag_summary = nc1_root / f"mp_diag_{layout_label}.json"
          mp_diag_args.output_json = mp_diag_summary.as_posix()
          mp_diag_res = masked_prefill_runner.main(cfg, mp_diag_args, preloaded_model=model)
          self.assertTrue(mp_diag_res[0]["passed"])
          with open(mp_diag_summary, "r", encoding="utf-8") as f:
            mp_diag_payload = json.load(f)
          self.assertTrue(mp_diag_payload["passed"])
          mp_sample_rec = mp_diag_payload["samples"][0]
          self.assertLessEqual(mp_sample_rec["text_positions_metrics"]["max_kl"], 1e-5)
          self.assertEqual(mp_sample_rec["failure_reasons"], [])
          self.assertFalse(mp_sample_rec["router_agreement"]["passed"])
          self.assertTrue(mp_sample_rec["router_agreement"]["diagnostic_only"])
          self.assertGreater(mp_sample_rec["router_agreement"]["high_margin_moe_failure_count"], 0)
          self.assertGreater(len(mp_sample_rec["router_agreement"]["high_margin_moe_failures"]), 0)
          self.assertFalse(mp_sample_rec["router_agreement"]["moe_router"]["passed"])
          self.assertFalse(mp_sample_rec["unforced_router_agreement_summary"]["passed"])
          self.assertTrue(mp_sample_rec["unforced_router_agreement_summary"]["diagnostic_only"])
        finally:
          for gate_mod, orig_b, orig_bvl in saved_biases:
            gate_mod.bias.set_value(orig_b)
            gate_mod.bias_vl.set_value(orig_bvl)

  def test_e2e_router_agreement_diagnostic_and_nondrop_guard(self) -> None:
    """Verifies E2E router/indexer diagnostic persistence and non-drop guard."""
    base_sample = self._stage_clean_frozen_topk_sample_dict("M1", short_seq_len=36)
    router_diag_root = self.tmp_root / "e2e_router_diag"
    clean_dir = router_diag_root / "mm_v3_clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    np.savez(clean_dir / "M1.npz", **base_sample)

    fwd_summary = router_diag_root / "fwd_diag_moe_idx.json"
    fwd_args = argparse.Namespace(
        atol=None,
        rtol=1e-5,
        token_size=None,
        max_kl_div=None,
        golden_logits_path="",
        mm_golden_logits_path=clean_dir.as_posix(),
        thresholds_json=_THRESHOLDS_JSON_PATH.as_posix(),
        enable_long_text_gate=False,
        max_images_per_sample=4,
        summary_json=fwd_summary.as_posix(),
        hf_model_path="",
        run_hf_model=False,
        output_logits_path="",
        gcs_output_logits_path="",
        clip_logits_epsilon=None,
        skip_first_token=False,
        ckpt_type="nnx",
        trust_remote_code=True,
        reference_model="",
        require_frozen_topk_gate=True,
        router_agreement_ulp_multiplier=8.0,
    )
    mp_summary = router_diag_root / "mp_diag_moe_idx.json"
    mp_args = argparse.Namespace(
        atol=None,
        max_kl_div=0.08,
        min_cos_sim=0.999,
        golden_logits_path="",
        mm_golden_dir=clean_dir.as_posix(),
        max_images_per_sample=4,
        output_json=mp_summary.as_posix(),
        hf_model_path="",
        run_hf_model=False,
        reference_model="",
        output_logits_path="",
        gcs_output_logits_path="",
        clip_logits_epsilon=None,
        enforce_length_bucket_gates=True,
        skip_first_token=False,
        ckpt_type="nnx",
        trust_remote_code=True,
        token_size=None,
        require_frozen_topk_gate=True,
        router_agreement_ulp_multiplier=8.0,
    )

    num_experts = int(self.cfg_unscanned.num_experts)
    corrupted_moe = base_sample["ref_topk_experts"].copy()
    cur_moe_set = set(int(x) for x in corrupted_moe[1, 5, :])
    alt_expert = next(e for e in range(num_experts) if e not in cur_moe_set)
    corrupted_moe[1, 5, -1] = np.uint16(alt_expert)

    tpu_idx_0based = np.where(
        base_sample["ref_indexer_topk"] >= 0,
        base_sample["ref_indexer_topk"] - 36,
        -1,
    ).astype(np.int32)
    corrupted_idx = tpu_idx_0based.copy()
    cur_idx_set = set(int(x) for x in corrupted_idx[0, 35, :] if int(x) >= 0)
    alt_key = next(k for k in range(36) if k not in cur_idx_set)
    corrupted_idx[0, 35, -1] = np.int32(alt_key)

    orig_run_frozen = deepseek_v41_frozen_topk.run_frozen_topk_forward_nnx

    def _corrupted_capture_wrapper(*args: Any, **kwargs: Any) -> Any:
      res = orig_run_frozen(*args, **kwargs)
      bad_cap = deepseek_v41_frozen_topk.CapturedRoutingTopK(
          tpu_moe_topk=corrupted_moe[:, None, ...],
          tpu_indexer_topk=corrupted_idx[:, None, ...],
      )
      if "return_rerun" in kwargs and bool(kwargs["return_rerun"]):
        logits_1, logits_2, _ = res
        return logits_1, logits_2, bad_cap
      logits_1, _ = res
      return logits_1, bad_cap

    # (a) Diagnostic persistence when both >=8-ULP MoE and >=8-ULP Indexer disagreements occur:
    with mock.patch.object(
        deepseek_v41_frozen_topk,
        "run_frozen_topk_forward_nnx",
        side_effect=_corrupted_capture_wrapper,
    ):
      fwd_out = io.StringIO()
      with contextlib.redirect_stdout(fwd_out):
        fwd_res = logit_runner.main(self.cfg_unscanned, fwd_args, preloaded_model=self.mt_unscanned)
      self.assertTrue(fwd_res["passed"])
      self.assertIn("[DIAGNOSTIC] sample=M1 E2E router_agreement:", fwd_out.getvalue())

      mp_out = io.StringIO()
      with contextlib.redirect_stdout(mp_out):
        mp_res = masked_prefill_runner.main(self.cfg_unscanned, mp_args, preloaded_model=self.mt_unscanned)
      self.assertTrue(mp_res[0]["passed"])
      self.assertIn("[DIAGNOSTIC] sample=M1 E2E router_agreement:", mp_out.getvalue())

    for summary_file in (fwd_summary, mp_summary):
      with open(summary_file, "r", encoding="utf-8") as f:
        payload = json.load(f)
      self.assertTrue(payload["passed"])
      sample_rec = payload["samples"][0]
      self.assertTrue(sample_rec["passed"])
      self.assertEqual(sample_rec["failure_reasons"], [])
      for ra in (
          sample_rec["router_agreement"],
          sample_rec["frozen_topk_diagnostic"]["router_agreement"],
      ):
        self.assertIsNotNone(ra)
        self.assertFalse(ra["passed"])
        self.assertTrue(ra["diagnostic_only"])
        self.assertEqual(ra["high_margin_moe_failure_count"], 1)
        self.assertEqual(len(ra["high_margin_moe_failures"]), 1)
        self.assertFalse(ra["moe_router"]["passed"])
        self.assertEqual(ra["high_margin_indexer_failure_count"], 1)
        self.assertEqual(len(ra["high_margin_indexer_failures"]), 1)
        self.assertFalse(ra["sparse_attention_indexer"]["passed"])
      for unforced_ra in (
          sample_rec["unforced_router_agreement_summary"],
          sample_rec["frozen_topk_diagnostic"]["unforced_router_agreement_summary"],
      ):
        self.assertIsNotNone(unforced_ra)
        self.assertTrue(unforced_ra["diagnostic_only"])

    # (b) Non-drop guard: when router_agreement_ulp_multiplier > 0, missing captured routing raises ValueError.
    def _missing_capture_wrapper(*args: Any, **kwargs: Any) -> Any:
      res = orig_run_frozen(*args, **kwargs)
      if "return_rerun" in kwargs and bool(kwargs["return_rerun"]):
        logits_1, logits_2, _ = res
        return logits_1, logits_2, None
      logits_1, _ = res
      return logits_1, None

    with mock.patch.object(
        deepseek_v41_frozen_topk,
        "run_frozen_topk_forward_nnx",
        side_effect=_missing_capture_wrapper,
    ):
      with self.assertRaises((ValueError, SystemExit)) as cm_fwd:
        logit_runner.main(self.cfg_unscanned, fwd_args, preloaded_model=self.mt_unscanned)
      if isinstance(cm_fwd.exception, SystemExit):
        self.assertEqual(cm_fwd.exception.code, 42)
      with self.assertRaises((ValueError, SystemExit)) as cm_mp:
        masked_prefill_runner.main(self.cfg_unscanned, mp_args, preloaded_model=self.mt_unscanned)
      if isinstance(cm_mp.exception, SystemExit):
        self.assertEqual(cm_mp.exception.code, 42)

  def test_frozen_topk_gate_fails_on_zeroed_or_scaled_vision_embedding(self) -> None:
    """Negative control: zeroing or scaling vision embeddings fails FrozenTopK primary gate even with frozen routing."""
    base_sample = self._stage_clean_frozen_topk_sample_dict("M1", short_seq_len=36)
    nc2_root = self.tmp_root / "frozen_topk_nc2"
    clean_dir = nc2_root / "mm_v3_clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    np.savez(clean_dir / "M1.npz", **base_sample)

    for scale_label, scale_factor in (("zeroed", 0.0), ("scaled_2x", 2.0)):
      for layout_label, model, cfg in (
          ("unscanned", self.mt_unscanned, self.cfg_unscanned),
          ("scanned", self.mt_scanned, self.cfg_scanned),
      ):
        with self.subTest(corruption=scale_label, layout=layout_label):
          proj = model.vision_encoder.DeepSeek41VisionProjector_0
          saved_proj_vars = [
              (proj.w2.kernel, proj.w2.kernel[...]),
              (proj.w2.bias, proj.w2.bias[...]),
              (proj.image_start, proj.image_start[...]),
              (proj.image_end, proj.image_end[...]),
              (proj.image_newline, proj.image_newline[...]),
          ]
          for var_obj, orig_val in saved_proj_vars:
            var_obj.set_value(
                jax.device_put((orig_val * jnp.float32(scale_factor)).astype(orig_val.dtype), orig_val.sharding)
            )
          try:
            fwd_summary = nc2_root / f"fwd_{scale_label}_{layout_label}.json"
            fwd_args = argparse.Namespace(
                atol=None,
                rtol=1e-5,
                token_size=None,
                max_kl_div=None,
                golden_logits_path="",
                mm_golden_logits_path=clean_dir.as_posix(),
                thresholds_json=_THRESHOLDS_JSON_PATH.as_posix(),
                enable_long_text_gate=False,
                max_images_per_sample=4,
                summary_json=fwd_summary.as_posix(),
                hf_model_path="",
                run_hf_model=False,
                output_logits_path="",
                gcs_output_logits_path="",
                clip_logits_epsilon=None,
                skip_first_token=False,
                ckpt_type="nnx",
                trust_remote_code=True,
                reference_model="",
                require_frozen_topk_gate=True,
                router_agreement_ulp_multiplier=8.0,
            )
            with self.assertRaises(AssertionError):
              logit_runner.main(cfg, fwd_args, preloaded_model=model)
            with open(fwd_summary, "r", encoding="utf-8") as f:
              fwd_payload = json.load(f)
            self.assertFalse(fwd_payload["passed"])
            self.assertGreater(fwd_payload["samples"][0]["text_positions_metrics"]["max_kl"], 0.01)

            mp_summary = nc2_root / f"mp_{scale_label}_{layout_label}.json"
            mp_args = argparse.Namespace(
                atol=None,
                max_kl_div=0.08,
                min_cos_sim=0.999,
                golden_logits_path="",
                mm_golden_dir=clean_dir.as_posix(),
                max_images_per_sample=4,
                output_json=mp_summary.as_posix(),
                hf_model_path="",
                run_hf_model=False,
                reference_model="",
                output_logits_path="",
                gcs_output_logits_path="",
                clip_logits_epsilon=None,
                enforce_length_bucket_gates=True,
                skip_first_token=False,
                ckpt_type="nnx",
                trust_remote_code=True,
                token_size=None,
                require_frozen_topk_gate=True,
                router_agreement_ulp_multiplier=8.0,
            )
            with self.assertRaises(AssertionError):
              masked_prefill_runner.main(cfg, mp_args, preloaded_model=model)
            with open(mp_summary, "r", encoding="utf-8") as f:
              mp_payload = json.load(f)
            self.assertFalse(mp_payload["passed"])
            self.assertGreater(mp_payload["samples"][0]["text_positions_metrics"]["max_kl"], 0.01)
          finally:
            for var_obj, orig_val in saved_proj_vars:
              var_obj.set_value(orig_val)

  def test_frozen_topk_gate_fails_on_shifted_image_token_positions(self) -> None:
    """Negative control: shifting `<|image|>` token positions by +1 fails FrozenTopK primary gate."""
    base_sample = self._stage_clean_frozen_topk_sample_dict("M1", short_seq_len=36)
    shifted_sample = copy.deepcopy(base_sample)
    # Shift tokens and token_types by +1 starting at pos 1 so the image span [2..15] moves to [3..16].
    shifted_tokens = base_sample["tokens"].copy()
    shifted_tt = base_sample["token_types"].copy()
    shifted_tokens[2:] = base_sample["tokens"][1:-1]
    shifted_tokens[1] = base_sample["tokens"][-1]
    shifted_tt[2:] = base_sample["token_types"][1:-1]
    shifted_tt[1] = base_sample["token_types"][-1]
    shifted_sample["tokens"] = shifted_tokens
    shifted_sample["token_types"] = shifted_tt

    nc3_root = self.tmp_root / "frozen_topk_nc3"
    shifted_dir = nc3_root / "mm_v3_shifted"
    shifted_dir.mkdir(parents=True, exist_ok=True)
    np.savez(shifted_dir / "M1.npz", **shifted_sample)

    for layout_label, model, cfg in (
        ("unscanned", self.mt_unscanned, self.cfg_unscanned),
        ("scanned", self.mt_scanned, self.cfg_scanned),
    ):
      with self.subTest(layout=layout_label):
        fwd_summary = nc3_root / f"fwd_shifted_{layout_label}.json"
        fwd_args = argparse.Namespace(
            atol=None,
            rtol=1e-5,
            token_size=None,
            max_kl_div=None,
            golden_logits_path="",
            mm_golden_logits_path=shifted_dir.as_posix(),
            thresholds_json=_THRESHOLDS_JSON_PATH.as_posix(),
            enable_long_text_gate=False,
            max_images_per_sample=4,
            summary_json=fwd_summary.as_posix(),
            hf_model_path="",
            run_hf_model=False,
            output_logits_path="",
            gcs_output_logits_path="",
            clip_logits_epsilon=None,
            skip_first_token=False,
            ckpt_type="nnx",
            trust_remote_code=True,
            reference_model="",
            require_frozen_topk_gate=True,
            router_agreement_ulp_multiplier=8.0,
        )
        with self.assertRaises(AssertionError):
          logit_runner.main(cfg, fwd_args, preloaded_model=model)
        with open(fwd_summary, "r", encoding="utf-8") as f:
          fwd_payload = json.load(f)
        self.assertFalse(fwd_payload["passed"])

        mp_summary = nc3_root / f"mp_shifted_{layout_label}.json"
        mp_args = argparse.Namespace(
            atol=None,
            max_kl_div=0.08,
            min_cos_sim=0.999,
            golden_logits_path="",
            mm_golden_dir=shifted_dir.as_posix(),
            max_images_per_sample=4,
            output_json=mp_summary.as_posix(),
            hf_model_path="",
            run_hf_model=False,
            reference_model="",
            output_logits_path="",
            gcs_output_logits_path="",
            clip_logits_epsilon=None,
            enforce_length_bucket_gates=True,
            skip_first_token=False,
            ckpt_type="nnx",
            trust_remote_code=True,
            token_size=None,
            require_frozen_topk_gate=True,
            router_agreement_ulp_multiplier=8.0,
        )
        with self.assertRaises(AssertionError):
          masked_prefill_runner.main(cfg, mp_args, preloaded_model=model)
        with open(mp_summary, "r", encoding="utf-8") as f:
          mp_payload = json.load(f)
        self.assertFalse(mp_payload["passed"])


def _assert_129280_vocab_float64_kl_precision_and_negative_controls(test_case: unittest.TestCase) -> None:
  """Asserts 129,280-vocab float64 KL precision, legacy_fp32 dual-reporting, and 1e-6 / 1.5e-3 negative controls."""
  vocab_size = 129280
  rng = np.random.default_rng(20261026)
  # Construct 129,280-vocab float32 logits in the exact sample_1 / sample_2 regime:
  # peak logit ~13.1, log-partition ~21.5, l_inf <= 8.5e-5, and 10/10 top-10 agreement at the last token.
  row0 = rng.normal(loc=9.55, scale=0.65, size=(vocab_size,)).astype(np.float32)
  row0[0] = np.float32(13.1)
  row1 = np.full((vocab_size,), 1.33, dtype=np.float32)
  row1[0] = np.float32(13.1)
  row2 = rng.normal(loc=9.55, scale=0.65, size=(vocab_size,)).astype(np.float32)
  row2[0] = np.float32(13.1)
  golden = np.stack([row0, row1, row2], axis=0)

  delta0 = 8.0e-5
  train = golden.copy()
  train[0, 1:] = (golden[0, 1:].astype(np.float64) + delta0).astype(np.float32)
  train[1, 1:] = (golden[1, 1:].astype(np.float64) - delta0).astype(np.float32)
  train[2, 1:] = (golden[2, 1:].astype(np.float64) - 0.5 * delta0).astype(np.float32)

  l_inf = float(np.max(np.abs(train - golden)))
  test_case.assertLessEqual(l_inf, 8.5e-5)
  theoretical_kl_bound = 0.5 * (8.5e-5) ** 2 + 1e-13
  test_case.assertLess(theoretical_kl_bound, 2.0e-7)

  # Reference float64 distribution and scipy.special.kl_div ground truth.
  g64 = golden.astype(np.float64)
  t64 = train.astype(np.float64)
  g_shift = g64 - np.max(g64, axis=-1, keepdims=True)
  t_shift = t64 - np.max(t64, axis=-1, keepdims=True)
  log_Z_row0 = float(np.max(g64[0]) + np.log(np.sum(np.exp(g_shift[0]))))
  test_case.assertAlmostEqual(log_Z_row0, 21.538, delta=0.1)
  p_g64 = np.exp(g_shift - np.log(np.sum(np.exp(g_shift), axis=-1, keepdims=True)))
  p_t64 = np.exp(t_shift - np.log(np.sum(np.exp(t_shift), axis=-1, keepdims=True)))
  kl_scipy = np.maximum(np.sum(scipy.special.kl_div(p_g64, p_t64), axis=-1, dtype=np.float64), 0.0)

  # 1. Both checkers' per-token KL functions match scipy float64 to < 1e-14 and stay in [0, 0.5*(8.5e-5)^2 + 1e-13].
  kl_fplc = forward_pass_logit_checker._per_token_kl_2d(golden, train)  # pylint: disable=protected-access
  kl_mplc = masked_prefill_runner._compute_per_token_kl(golden, train)  # pylint: disable=protected-access
  test_case.assertEqual(kl_fplc.dtype, np.float64)
  test_case.assertEqual(kl_mplc.dtype, np.float64)
  np.testing.assert_allclose(kl_fplc, kl_mplc, rtol=0.0, atol=1e-15)
  test_case.assertLess(float(np.max(np.abs(kl_fplc - kl_scipy))), 1e-14)
  test_case.assertLess(float(np.max(np.abs(kl_mplc - kl_scipy))), 1e-14)
  test_case.assertGreaterEqual(float(np.min(kl_fplc)), 0.0)
  test_case.assertGreaterEqual(float(np.mean(kl_fplc)), 0.0)
  test_case.assertLessEqual(float(np.max(kl_fplc)), theoretical_kl_bound)
  test_case.assertLess(float(np.max(kl_fplc)), 2.0e-7)

  # Verify clip_logits_epsilon branch in float64 as well.
  for kl_clipped in (
      forward_pass_logit_checker._per_token_kl_2d(golden, train, clip_logits_epsilon=1e-12),  # pylint: disable=protected-access
      masked_prefill_runner._compute_per_token_kl(golden, train, clip_logits_epsilon=1e-12),  # pylint: disable=protected-access
  ):
    test_case.assertGreaterEqual(float(np.min(kl_clipped)), 0.0)
    test_case.assertLessEqual(float(np.max(kl_clipped)), theoretical_kl_bound)

  # 2. Verify scope/parity metrics pass short_text_prompts (max_kl <= 2.0e-7, last_token_top10_matches == 10) and emit
  # *_legacy_fp32.
  short_spec = {"id": "short_text_prompts", "max_kl": 2.0e-7, "last_token_top10_matches": 10}
  scope_m = logit_runner.compute_scope_metrics(train, golden)
  parity_m = masked_prefill_runner.check_mathematical_parity(train, golden, max_kl=2.0e-7)
  for m_dict in (scope_m, parity_m):
    test_case.assertGreaterEqual(float(m_dict["max_kl"]), 0.0)
    test_case.assertLessEqual(float(m_dict["max_kl"]), theoretical_kl_bound)
    test_case.assertGreaterEqual(float(m_dict["mean_kl"]), 0.0)
    for k_base in ("max_kl", "raw_primary_max_kl", "mean_kl", "p95_kl", "p99_kl"):
      test_case.assertIn(k_base, m_dict)
      test_case.assertIn(f"{k_base}_legacy_fp32", m_dict)
    # Legacy fp32 log_softmax exhibits > 9e-7 false positive spike on row 0, while float64 gate passes cleanly.
    test_case.assertGreater(float(m_dict["max_kl_legacy_fp32"]), 9.0e-7)
  legacy_rows = forward_pass_logit_checker._per_token_kl_2d_legacy_fp32(golden, train)  # pylint: disable=protected-access
  test_case.assertLess(float(np.min(legacy_rows)), 0.0)

  gates_clean = logit_runner.evaluate_thresholds(scope_m, short_spec)
  test_case.assertTrue(
      all(gates_clean.values()), msg=f"Expected clean short_text_prompts pass, got {gates_clean} ({scope_m})"
  )

  # 3. Negative Control A (Condition (c)): 1e-6-scale KL perturbation (delta = 2.828e-3 on peak logit)
  #    produces float64 max_kl ~ 1.0e-6 (0.5e-6 <= max_kl <= 1.5e-6) and FAILS short_text_prompts (2.0e-7).
  p0_row1 = float(p_g64[1, 0])
  delta_1e6 = 2.828e-3
  train_bad_1e6 = golden.copy()
  train_bad_1e6[1, 0] = np.float32(float(golden[1, 0]) + delta_1e6)
  eff_delta_1e6 = float(train_bad_1e6[1, 0]) - float(golden[1, 0])
  expected_kl_1e6 = 0.5 * p0_row1 * (1.0 - p0_row1) * (eff_delta_1e6**2)
  test_case.assertTrue(0.5e-6 <= expected_kl_1e6 <= 1.5e-6)

  scope_bad_1e6 = logit_runner.compute_scope_metrics(train_bad_1e6, golden)
  test_case.assertGreaterEqual(float(scope_bad_1e6["max_kl"]), 0.5e-6)
  test_case.assertLessEqual(float(scope_bad_1e6["max_kl"]), 1.5e-6)
  test_case.assertAlmostEqual(float(scope_bad_1e6["max_kl"]), expected_kl_1e6, delta=5e-9)
  gates_bad_1e6 = logit_runner.evaluate_thresholds(scope_bad_1e6, short_spec)
  test_case.assertFalse(gates_bad_1e6["max_kl_pass"])
  with test_case.assertRaisesRegex(AssertionError, "exceeds threshold"):
    masked_prefill_runner.check_mathematical_parity(train_bad_1e6, golden, max_kl=2.0e-7)

  # 4. Negative Control B: Perturbing a single high-probability logit by 1.5e-3 produces max_kl > 2.0e-7 and FAILS
  # short_text_prompts.
  train_bad_15e4 = golden.copy()
  train_bad_15e4[1, 0] = np.float32(float(golden[1, 0]) + 1.5e-3)
  scope_bad_15e4 = logit_runner.compute_scope_metrics(train_bad_15e4, golden)
  test_case.assertGreater(float(scope_bad_15e4["max_kl"]), 2.0e-7)
  gates_bad_15e4 = logit_runner.evaluate_thresholds(scope_bad_15e4, short_spec)
  test_case.assertFalse(gates_bad_15e4["max_kl_pass"])
  with test_case.assertRaisesRegex(AssertionError, "exceeds threshold"):
    masked_prefill_runner.check_mathematical_parity(train_bad_15e4, golden, max_kl=2.0e-7)


@pytest.mark.cpu_only
class Float64PerTokenKLPrecisionTest(unittest.TestCase):
  """Fast standalone unit test for 129,280-vocab float64 per-token KL precision and negative controls."""

  def test_per_token_kl_float64_129280_vocab_precision_and_negative_control(self) -> None:
    _assert_129280_vocab_float64_kl_precision_and_negative_controls(self)


if __name__ == "__main__":
  unittest.main()
