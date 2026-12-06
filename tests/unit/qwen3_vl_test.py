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

"""Qwen3-VL vision tower, mergers, deepstack and config tests against HF transformers (`qwen3_vl`).

Tiny dimensions on CPU, float32, every HF parameter randomised (LayerNorm weight and bias, pos_embed, patch-merger and
deepstack-merger weights), weights copied through the checkpoint converter (PARAM_MAPPING / HOOK_FNS of
`qwen3-vl-2b`, as to_maxtext.py does). Torch-based: `pytest.ini` keeps torch tests out of the default CI run, so run
this file explicitly:

  PYTHONPATH=src:. JAX_PLATFORMS=cpu python -m pytest tests/unit/qwen3_vl_test.py
"""

import functools
import os
import shutil
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from flax import nnx

from maxtext.configs import pyconfig
from maxtext.utils.globals import MAXTEXT_REPO_ROOT

transformers = pytest.importorskip("transformers")

torch.set_grad_enabled(False)

VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = 151652, 151653, 151655, 151656
VOCAB = 151936
T = {
    "hidden": 96,
    "heads": 4,
    "kv": 2,
    "head_dim": 32,
    "mlp": 160,
    "layers": 3,
    "vhidden": 72,
    "vheads": 3,
    "vinter": 136,
    "vdepth": 4,
    "patch": 4,
    "tps": 2,
    "merge": 2,
    "npos": 2304,
    "deepstack": [1, 2],
}
BASE_YML = os.path.join(MAXTEXT_REPO_ROOT, "src", "maxtext", "configs", "base.yml")


def _mt_config(**kw):
  """MaxText qwen3-vl-2b config shrunk to the tiny shapes in `T`, float32."""
  args = {
      "model_name": "qwen3-vl-2b",
      "run_name": "qwen3_vl_test",
      "skip_jax_distributed_system": True,
      "override_model_config": True,
      "dtype": "float32",
      "weight_dtype": "float32",
      "attention": "dot_product",
      "matmul_precision": "highest",
      "float32_logits": True,
      "float32_qk_product": True,
      "dropout_rate": 0.0,
      "enable_dropout": False,
      "scan_layers": False,
      "per_device_batch_size": 1,
      "max_target_length": 128,
      "enable_checkpointing": False,
      "base_emb_dim": T["hidden"],
      "base_num_query_heads": T["heads"],
      "base_num_kv_heads": T["kv"],
      "head_dim": T["head_dim"],
      "base_num_decoder_layers": T["layers"],
      "base_mlp_dim": T["mlp"],
      "vocab_size": VOCAB,
      "hidden_size_for_vit": T["vhidden"],
      "intermediate_size_for_vit": T["vinter"],
      "num_attention_heads_for_vit": T["vheads"],
      "num_hidden_layers_for_vit": T["vdepth"],
      "patch_size_for_vit": T["patch"],
      "temporal_patch_size_for_vit": T["tps"],
      "spatial_merge_size_for_vit": T["merge"],
      "out_hidden_size_for_vit": T["hidden"],
      "num_position_embeddings_for_vit": T["npos"],
      "deepstack_visual_indexes_for_vit": T["deepstack"],
      "mrope_section": [6, 5, 5],
  }
  args.update(kw)
  return pyconfig.initialize([None, BASE_YML], **args)


def _hf_config():
  """Tiny HF Qwen3-VL config with the same shapes as `_mt_config`."""
  text = {
      "vocab_size": VOCAB,
      "hidden_size": T["hidden"],
      "intermediate_size": T["mlp"],
      "num_hidden_layers": T["layers"],
      "num_attention_heads": T["heads"],
      "num_key_value_heads": T["kv"],
      "head_dim": T["head_dim"],
      "max_position_embeddings": 4096,
      "rms_norm_eps": 1e-6,
      "tie_word_embeddings": True,
      "rope_parameters": {
          "rope_type": "default",
          "rope_theta": 5_000_000.0,
          "mrope_interleaved": True,
          "mrope_section": [6, 5, 5],
      },
  }
  vis = {
      "depth": T["vdepth"],
      "hidden_size": T["vhidden"],
      "hidden_act": "gelu_pytorch_tanh",
      "intermediate_size": T["vinter"],
      "num_heads": T["vheads"],
      "in_channels": 3,
      "patch_size": T["patch"],
      "spatial_merge_size": T["merge"],
      "temporal_patch_size": T["tps"],
      "out_hidden_size": T["hidden"],
      "num_position_embeddings": T["npos"],
      "deepstack_visual_indexes": T["deepstack"],
  }
  c = transformers.Qwen3VLConfig(
      text_config=text,
      vision_config=vis,
      image_token_id=IMAGE_PAD,
      video_token_id=VIDEO_PAD,
      vision_start_token_id=VISION_START,
      vision_end_token_id=VISION_END,
      tie_word_embeddings=True,
  )
  for cc in (c, c.text_config, c.vision_config):
    cc._attn_implementation = "eager"  # pylint: disable=protected-access
  return c


def _randomise(module, seed):
  """Every parameter random and bf16-valued (norm weights around 1, biases random, pos_embed random)."""
  torch.manual_seed(seed)
  seen = set()
  for name, p in module.named_parameters():
    if id(p) in seen:
      continue
    seen.add(id(p))
    if "norm" in name and name.endswith("weight"):
      v = 1.0 + 0.3 * torch.randn_like(p)
    elif name.endswith("bias"):
      v = 0.1 * torch.randn_like(p)
    elif "embed_tokens" in name:
      v = torch.randn_like(p)
    elif "pos_embed" in name:
      v = 0.5 * torch.randn_like(p)
    elif "patch_embed" in name:
      v = torch.randn_like(p) * p[0].numel() ** -0.5
    else:
      v = torch.randn_like(p) * p.shape[-1] ** -0.5
    p.copy_(v.to(torch.bfloat16).float())
  return module


def _convert(cfg, hf_dir, hf_cfg_dict):
  """{maxtext_key: array} built like to_maxtext.main (PARAM_MAPPING, HOOK_FNS, LazyHFLoader, save dtype)."""
  from maxtext.checkpoint_conversion import to_maxtext as tm  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion.utils.utils import validate_and_filter_param_map_keys  # pylint: disable=import-outside-toplevel

  getter = tm.LazyHFLoader(hf_dir, None, save_dtype="bfloat16").get_tensor
  pmap = tm.PARAM_MAPPING[cfg.model_name](hf_cfg_dict, cfg, cfg.scan_layers)
  hooks = tm.HOOK_FNS[cfg.model_name](hf_cfg_dict, cfg, cfg.scan_layers, saving_to_hf=False)
  abstract, _ = tm.get_maxtext_model_info(cfg)
  final = [None] * len(abstract)
  for mk in validate_and_filter_param_map_keys(pmap.keys(), abstract.keys()):
    idx, shp = tm._get_maxtext_indices_and_shapes(mk, abstract)  # pylint: disable=protected-access
    psd = tm._param_save_dtype(mk, "bfloat16", cfg.model_name)  # pylint: disable=protected-access
    g = getter if psd == "bfloat16" else functools.partial(getter, dtype=psd)
    fn = tm._get_hf_loading_function(pmap[mk], g, hooks.get(mk), shp, cfg, mk)  # pylint: disable=protected-access
    tm._get_maxtext_weight(fn, idx, shp, mk, final, psd, False)  # pylint: disable=protected-access
  names = list(abstract.keys())
  assert all(v is not None for v in final), [n for n, v in zip(names, final) if v is None]
  return dict(zip(names, final))


def _build_model(cfg, weights):
  """Builds the NNX model and places every converted weight (asserted)."""
  from flax.core.spmd import logical_axis_rules  # pylint: disable=import-outside-toplevel
  from flax.nnx import variablelib  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion.utils.utils import param_key_parts_from_path  # pylint: disable=import-outside-toplevel
  from maxtext.utils import maxtext_utils, model_creation_utils  # pylint: disable=import-outside-toplevel

  mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
  with logical_axis_rules(cfg.logical_axis_rules):
    model = model_creation_utils.get_nnx_create_model_fn(cfg, mesh, model_mode="train")()
  seen = set()
  for path, var in nnx.to_flat_state(nnx.state(model)):
    if isinstance(var, nnx.RngState):
      continue
    coll = variablelib.variable_name_from_type(type(var), allow_register=True)
    key = "-".join([coll] + list(param_key_parts_from_path(path)))
    if key in weights:
      var.set_value(jnp.asarray(np.asarray(weights[key], np.float32), var.get_value().dtype))
      seen.add(key)
  assert seen == set(weights)
  return model, mesh


def _container(flat, grid):
  gt, gh, gw = grid
  return flat.reshape(1, 3, gt * T["tps"], gh * T["patch"], gw * T["patch"])


def _patches(rng, grid):
  return rng.standard_normal((grid[0] * grid[1] * grid[2], 3 * T["tps"] * T["patch"] ** 2)).astype(np.float32)


def _n_tok(grid):
  return grid[0] * grid[1] * grid[2] // T["merge"] ** 2


def _assert_close(got, ref, rtol=1e-4, atol=1e-4):
  np.testing.assert_allclose(np.asarray(got, np.float64), np.asarray(ref, np.float64), rtol=rtol, atol=atol)


class Qwen3VLVsHFTest(unittest.TestCase):
  """Vision tower and whole tiny model vs HF Qwen3VLForConditionalGeneration (converter weight copy)."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.tmp = tempfile.mkdtemp()
    hfc = _hf_config()
    cls.hf = _randomise(transformers.Qwen3VLForConditionalGeneration(hfc).eval().float(), seed=0)
    cls.hf.save_pretrained(cls.tmp, safe_serialization=True)
    cls.cfg = _mt_config()
    cls.model, cls.mesh = _build_model(cls.cfg, _convert(cls.cfg, cls.tmp, hfc.to_dict()))

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.tmp, ignore_errors=True)
    super().tearDownClass()

  def _mt_vision(self, flat, grid):
    from flax.core.spmd import logical_axis_rules  # pylint: disable=import-outside-toplevel

    with jax.set_mesh(self.mesh), logical_axis_rules(self.cfg.logical_axis_rules):
      emb, deep = self.model.vision_encoder(jnp.asarray(_container(flat, grid)), deterministic=True)
    return np.asarray(emb)[0], [np.asarray(d)[0] for d in deep]

  def _hf_vision(self, flat, grid):
    o = self.hf.model.visual(torch.from_numpy(flat), grid_thw=torch.tensor([list(grid)]))
    return o.pooler_output.numpy(), [d.numpy() for d in o.deepstack_features]

  def _check_vision(self, grid, seed):
    flat = _patches(np.random.default_rng(seed), grid)
    mt_emb, mt_deep = self._mt_vision(flat, grid)
    hf_emb, hf_deep = self._hf_vision(flat, grid)
    _assert_close(mt_emb, hf_emb)
    self.assertEqual(len(mt_deep), len(hf_deep))
    for a, b in zip(mt_deep, hf_deep):
      _assert_close(a, b)

  def test_vision_tower_non_square_image(self):
    # bf16 rounding of the interpolated position embedding + tanh-GELU in the patch mergers: ~1e-3 relative.
    self._check_vision((1, 6, 10), seed=1)

  def test_vision_tower_video_attends_per_frame(self):
    # HF splits every temporal grid step into its own attention segment (cu_seqlens per frame).
    self._check_vision((2, 6, 10), seed=2)

  def _logits(self, rows, images, videos):
    """HF and MaxText logits for token `rows` with the given (pixels, grid) images and videos."""
    from flax.core.spmd import logical_axis_rules  # pylint: disable=import-outside-toplevel

    ids = np.asarray(rows, np.int64)
    mm = np.where(ids == IMAGE_PAD, 1, np.where(ids == VIDEO_PAD, 2, 0))
    kw_hf, kw_mt = {}, {}
    if images:
      kw_hf.update(
          pixel_values=torch.from_numpy(np.concatenate([f for f, _ in images])),
          image_grid_thw=torch.tensor([list(g) for _, g in images]),
      )
      kw_mt["encoder_images"] = jnp.asarray(np.concatenate([_container(f, g) for f, g in images]))
    if videos:
      kw_hf.update(
          pixel_values_videos=torch.from_numpy(np.concatenate([f for f, _ in videos])),
          video_grid_thw=torch.tensor([list(g) for _, g in videos]),
      )
      kw_mt["encoder_videos"] = jnp.asarray(np.concatenate([_container(f, g) for f, g in videos]))
    pos, _ = self.hf.model.get_rope_index(
        input_ids=torch.tensor(ids),
        mm_token_type_ids=torch.tensor(mm),
        image_grid_thw=kw_hf.get("image_grid_thw"),
        video_grid_thw=kw_hf.get("video_grid_thw"),
    )
    hf_logits = self.hf(
        input_ids=torch.tensor(ids), position_ids=pos, mm_token_type_ids=torch.tensor(mm), **kw_hf
    ).logits.numpy()
    with jax.set_mesh(self.mesh), logical_axis_rules(self.cfg.logical_axis_rules):
      mt_logits = self.model(
          jnp.asarray(ids, jnp.int32),
          jnp.asarray(pos.numpy().transpose(1, 2, 0), jnp.float32),
          decoder_segment_ids=jnp.ones(ids.shape, jnp.int32),
          enable_dropout=False,
          **kw_mt,
      )
    mt_logits = mt_logits[0] if isinstance(mt_logits, tuple) else mt_logits
    return np.asarray(mt_logits), hf_logits

  def test_whole_model_two_images_in_one_row(self):
    # Deepstack must read the features of the second image, not clamp to the first image's last token.
    rng = np.random.default_rng(3)
    g = (1, 6, 10)
    row = (
        [2001, 2002]
        + [VISION_START]
        + [IMAGE_PAD] * _n_tok(g)
        + [VISION_END]
        + [2003, 2004]
        + [VISION_START]
        + [IMAGE_PAD] * _n_tok(g)
        + [VISION_END]
        + [2005, 2006, 2007]
    )
    mt, hf = self._logits([row], [(_patches(rng, g), g), (_patches(rng, g), g)], [])
    _assert_close(mt, hf, rtol=1e-4, atol=1e-3)

  def test_whole_model_image_and_video_in_one_row(self):
    # Deepstack features of the image and the video both injected at their own tokens (HF visual_pos_masks).
    rng = np.random.default_rng(4)
    gi, gv = (1, 6, 10), (2, 6, 10)
    row = [2001, 2002] + [VISION_START] + [IMAGE_PAD] * _n_tok(gi) + [VISION_END] + [2003]
    for _ in range(gv[0]):  # HF processor layout: per-frame timestamp text, then one vision block per frame
      row += [2010, 2011, 2012] + [VISION_START] + [VIDEO_PAD] * (gv[1] * gv[2] // 4) + [VISION_END]
    row += [2005, 2006, 2007]
    mt, hf = self._logits([row], [(_patches(rng, gi), gi)], [(_patches(rng, gv), gv)])
    _assert_close(mt, hf, rtol=1e-4, atol=1e-3)


class Qwen3VLModuleTest(unittest.TestCase):
  """Module-level checks of the two vision-tower dtype/activation choices against HF."""

  def setUp(self):
    super().setUp()
    self.cfg = _mt_config()
    self.hfc = _hf_config().vision_config

  def test_patch_merger_gelu_is_exact(self):
    from maxtext.models.qwen3 import Qwen3OmniMoeVisionPatchMerger  # pylint: disable=import-outside-toplevel
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchMerger  # pylint: disable=import-outside-toplevel

    for post in (False, True):
      hf = _randomise(Qwen3VLVisionPatchMerger(self.hfc, use_postshuffle_norm=post).eval().float(), seed=5)
      mt = Qwen3OmniMoeVisionPatchMerger(self.cfg, use_postshuffle_norm=post, rngs=nnx.Rngs(0))
      mt.ln_q.scale.set_value(jnp.asarray(hf.norm.weight.numpy()))
      mt.ln_q.bias.set_value(jnp.asarray(hf.norm.bias.numpy()))
      for m, h in ((mt.mlp_0, hf.linear_fc1), (mt.mlp_2, hf.linear_fc2)):
        m.kernel.set_value(jnp.asarray(h.weight.numpy().T))
        m.bias.set_value(jnp.asarray(h.bias.numpy()))
      x = np.random.default_rng(6).standard_normal((60, T["vhidden"])).astype(np.float32)
      got = np.asarray(mt(jnp.asarray(x)[None]))[0]
      ref = hf(torch.from_numpy(x)).numpy()
      _assert_close(got, ref, rtol=1e-5, atol=1e-5)

  def test_position_embedding_interpolation_kept_in_float32(self):
    from maxtext.models.qwen3 import Qwen3OmniMoeVisionEncoder  # pylint: disable=import-outside-toplevel
    from maxtext.utils import maxtext_utils  # pylint: disable=import-outside-toplevel
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights  # pylint: disable=import-outside-toplevel

    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(self.cfg), self.cfg.mesh_axes)
    enc = Qwen3OmniMoeVisionEncoder(self.cfg, mesh=mesh, rngs=nnx.Rngs(0))
    table = (0.5 * np.random.default_rng(7).standard_normal((T["npos"], T["vhidden"]))).astype(np.float32)
    enc.pos_embed_interpolate.pos_embed.set_value(jnp.asarray(table))
    for grid in ((1, 6, 10), (1, 8, 8)):
      got = np.asarray(enc.pos_embed_interpolate(*grid), np.float32)[0]
      idx, w = get_vision_interpolation_indices_and_weights(
          torch.tensor([grid]), num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2
      )
      ref = (torch.from_numpy(table)[idx] * w[:, :, None]).sum(1).numpy()
      _assert_close(got, ref, rtol=1e-5, atol=1e-5)


class Qwen3VLDeepstackProcessTest(unittest.TestCase):
  """deepstack_process with several images per text row (no HF needed)."""

  def test_two_images_per_row(self):
    from maxtext.layers.nnx_decoders import deepstack_process  # pylint: disable=import-outside-toplevel

    n_tok, d = 3, 4
    mask = np.array([[0, 1, 1, 1, 0, 1, 1, 1, 0]], bool)  # two images of 3 tokens in one row
    feats = np.arange(2 * n_tok * d, dtype=np.float32).reshape(2, n_tok, d)  # (B * N, T, D) from the encoder
    got = np.asarray(deepstack_process(jnp.zeros((1, mask.shape[1], d)), jnp.asarray(mask), jnp.asarray(feats)))
    ref = np.zeros((1, mask.shape[1], d), np.float32)
    ref[0, mask[0]] = feats.reshape(-1, d)  # HF: hidden[visual_pos_masks] += flattened features
    np.testing.assert_array_equal(got, ref)


class Qwen3VLShippedConfigTest(unittest.TestCase):
  """The shipped VL ymls must pass MaxText's own config validation without overrides."""

  def test_vl_ymls_validate_with_default_scan_layers(self):
    for name in ("qwen3-vl-2b", "qwen3-vl-4b", "qwen3-vl-30b-a3b"):
      cfg = pyconfig.initialize(
          [None, BASE_YML],
          model_name=name,
          run_name="qwen3_vl_test",
          skip_jax_distributed_system=True,
          enable_checkpointing=False,
      )
      self.assertFalse(cfg.scan_layers, name)


if __name__ == "__main__":
  unittest.main()
