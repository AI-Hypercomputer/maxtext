# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ming-Image-0.1-TinyV3 vision tower (`qwen3_moe_vit` + `linear_proj`, image editing) tests.

* Reference-free: smart resize, the Qwen-VL patch layout, mapping coverage of a tiny config.
* vs transformers' `Qwen3VLVisionModel` (same ViT; `disable_merger_proj` = its merger LayerNorm + 2 x 2 concat): tiny
  random config, needs torch.
* vs the public BailingMoeV3VL reference (`modeling_bailing_moe_v3_vl.py` of inclusionAI/Ling-3.2-air in
  `MING_V3VL_REF_DIR`) with the real TinyV3 weights (`MING_TINYV3_SNAPSHOT` / the maxdiffusion HF cache) and the
  reference image preprocessing (inclusionAI/LingSante-3.1-air-VL in `MING_V3VL_PROC_DIR`): local check, skipped in CI.
"""

import glob
import json
import os
import sys
import types
import unittest

from flax import nnx
import jax
import numpy as np

from maxtext.m3.models.ming_image import vision_encoder_ming_v3 as vis

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ming_reference_shims  # pylint: disable=wrong-import-position

try:
  import torch
except ImportError:
  torch = None

_SCRATCH = os.path.expanduser("~/workspace/diffusion/ming_scratch/edit/v3vl_ref")
V3VL_REF_DIR = os.environ.get("MING_V3VL_REF_DIR", os.path.join(_SCRATCH, "Ling-3.2-air"))
V3VL_PROC_DIR = os.environ.get("MING_V3VL_PROC_DIR", os.path.join(_SCRATCH, "LingSante-3.1-air-VL"))

TINY_VISION = {
    "depth": 2,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_heads": 4,
    "num_position_embeddings": 16,
}
TINY_TEXT = {"hidden_size": 24}


def snapshot_dir():
  """The Ming-Image-0.1-TinyV3-Preview HF snapshot, or None."""
  path = os.environ.get("MING_TINYV3_SNAPSHOT")
  if path:
    return path if os.path.isdir(path) else None
  hits = glob.glob(
      os.path.join(
          os.environ.get("HF_HOME", "/dev/shm/hf_cache"),
          "maxdiffusion/models--inclusionAI--Ming-Image-0.1-TinyV3-Preview/snapshots/*",
      )
  )
  return hits[0] if hits else None


class VisionPreprocessingTest(unittest.TestCase):

  def test_smart_resize(self):
    self.assertEqual(vis.smart_resize(1024, 1024), (1024, 1024))
    self.assertEqual(vis.smart_resize(240, 320), (256, 320))
    self.assertEqual(vis.smart_resize(10, 20, min_pixels=4096), (64, 96))  # upscaled to min_pixels
    h, w = vis.smart_resize(8000, 6000, max_pixels=1024 * 1024)
    self.assertLessEqual(h * w, 1024 * 1024)
    self.assertEqual((h % 32, w % 32), (0, 0))

  def test_patch_layout(self):
    """Rows: (h / 2, w / 2, m_h, m_w) merge-block order; columns (C, T, P, P) with the frame repeated."""
    h, w, p = 4 * 16, 6 * 16, 16
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    pixels = np.stack([yy, xx, yy * 0 + 7], axis=0).astype(np.float32)  # channel 0 = row, 1 = column
    patches, grid = vis.patchify_image(pixels, p, 2, 2)
    self.assertEqual(grid, (1, 4, 6))
    self.assertEqual(patches.shape, (24, 3 * 2 * p * p))
    cols = patches.reshape(24, 3, 2, p, p)
    np.testing.assert_array_equal(cols[:, :, 0], cols[:, :, 1])  # temporal duplicate
    for k in range(24):
      block, inner = divmod(k, 4)
      bh, bw = divmod(block, 3)
      mh, mw = divmod(inner, 2)
      self.assertEqual(cols[k, 0, 0, 0, 0], (2 * bh + mh) * p)
      self.assertEqual(cols[k, 1, 0, 0, 0], (2 * bw + mw) * p)

  def test_position_inputs(self):
    pos = vis.vision_position_inputs((1, 4, 6), num_grid_per_side=4)
    self.assertEqual(pos["pos_index"].shape, (24, 4))
    np.testing.assert_allclose(pos["pos_weight"].sum(-1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(pos["rope_pos"][:4], [[0, 0], [0, 1], [1, 0], [1, 1]])  # first merge block
    np.testing.assert_array_equal(pos["rope_pos"][4], [0, 2])

  @unittest.skipIf(torch is None, "needs torch (transformers vision_utils)")
  def test_position_inputs_match_transformers(self):
    from transformers import vision_utils  # pylint: disable=import-outside-toplevel

    grid = torch.tensor([[1, 6, 10]])
    idx, wts = vision_utils.get_vision_interpolation_indices_and_weights(
        grid, num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2
    )
    rope = vision_utils.get_vision_position_ids(grid, 2)
    pos = vis.vision_position_inputs((1, 6, 10), num_grid_per_side=48)
    table = np.random.default_rng(0).standard_normal((48 * 48, 3)).astype(np.float32)
    ours = (table[pos["pos_index"]] * pos["pos_weight"][..., None]).sum(1)
    theirs = (table[idx.numpy()] * wts.numpy()[..., None]).sum(1)
    np.testing.assert_allclose(ours, theirs, atol=1e-5)
    np.testing.assert_array_equal(pos["rope_pos"], rope.numpy())


class VisionMappingTest(unittest.TestCase):

  def test_tiny_mapping_covers_params(self):
    model = nnx.eval_shape(lambda: vis.MingVisionEncoderV3(TINY_VISION, TINY_TEXT, rngs=nnx.Rngs(0)))
    params = nnx.state(model, nnx.Param).to_pure_dict()
    keys = {"-".join(map(str, k)) for k in ming_reference_shims.flatten_dict(params)}
    mapping, hooks = vis.vision_param_mapping({"vision_config": TINY_VISION})
    self.assertEqual(keys, set(mapping))
    self.assertTrue(set(hooks) <= set(mapping))
    self.assertEqual(mapping["linear_proj-1-kernel"], "linear_proj.2.weight")

  def test_converter_reads_vision_from_mllm_folder(self):
    """The checkpoint converter builds the `vision` component from `mllm/` (no model_index.json in Ming repos)."""
    import tempfile  # pylint: disable=import-outside-toplevel
    from safetensors.numpy import save_file  # pylint: disable=import-outside-toplevel
    from maxtext.checkpoint_conversion import to_maxtext_diffusers as conv  # pylint: disable=import-outside-toplevel
    from maxtext.checkpoint_conversion.utils.param_mapping import (  # pylint: disable=import-outside-toplevel
        DIFFUSERS_PARAM_MAPPING,
    )

    mapping_cls = DIFFUSERS_PARAM_MAPPING["ming-image-tinyv3"]
    self.assertEqual(conv.component_folder(mapping_cls, "vision"), "mllm")
    self.assertEqual(conv.component_folder(mapping_cls, "mllm"), "mllm")
    model = nnx.eval_shape(lambda: vis.MingVisionEncoderV3(TINY_VISION, TINY_TEXT, rngs=nnx.Rngs(0)))
    params = ming_reference_shims.flatten_dict(nnx.state(model, nnx.Param).to_pure_dict())
    shapes = {"-".join(map(str, k)): v.shape for k, v in params.items()}
    mapping, _ = vis.vision_param_mapping({"vision_config": TINY_VISION})
    rng = np.random.default_rng(0)
    hf = {}
    for key, hf_key in mapping.items():
      shape = shapes[key]
      if key == "visual-patch_embed-kernel":
        shape = (shape[1], 3, 2, 16, 16)
      elif key.endswith("-kernel"):
        shape = shape[::-1]
      hf[hf_key] = rng.standard_normal(shape).astype(np.float32)
    with tempfile.TemporaryDirectory() as repo:
      os.makedirs(os.path.join(repo, "mllm"))
      os.makedirs(os.path.join(repo, "notes"))  # a folder without config.json is not a component
      save_file(hf, os.path.join(repo, "mllm", "model.safetensors"))
      with open(os.path.join(repo, "mllm", "config.json"), "w", encoding="utf-8") as f:
        json.dump({"vision_config": TINY_VISION, "text_config": TINY_TEXT, "norm_query_embeds": False}, f)
      self.assertEqual(conv.model_index_components(repo), {"mllm"})
      state, model_config = conv.convert_diffusers_component(repo, "vision", mapping_cls, False, np.float32)
    self.assertEqual(model_config["vision_config"], TINY_VISION)
    flat = {"-".join(k): v for k, v in ming_reference_shims.flatten_dict(state).items()}
    np.testing.assert_array_equal(flat["linear_proj-1-kernel"], hf["linear_proj.2.weight"].T)
    np.testing.assert_array_equal(
        flat["visual-patch_embed-kernel"], hf["model.visual.patch_embed.proj.weight"].reshape(32, -1).T
    )

  def test_full_mapping_against_checkpoint_index(self):
    snap = snapshot_dir()
    if snap is None:
      self.skipTest("Ming-Image-0.1-TinyV3 snapshot not available")
    with open(os.path.join(snap, "mllm", "config.json"), encoding="utf-8") as f:
      cfg = json.load(f)
    with open(os.path.join(snap, "mllm", "model.safetensors.index.json"), encoding="utf-8") as f:
      index = set(json.load(f)["weight_map"])
    mapping, _ = vis.vision_param_mapping(cfg)
    vision_keys = {k for k in index if k.startswith("model.visual.") or k.startswith("linear_proj.")}
    self.assertEqual(set(mapping.values()), vision_keys)
    model = nnx.eval_shape(lambda: vis.MingVisionEncoderV3(cfg["vision_config"], cfg["text_config"], rngs=nnx.Rngs(0)))
    params = ming_reference_shims.flatten_dict(nnx.state(model, nnx.Param).to_pure_dict())
    self.assertEqual(len(params), len(mapping))


def _random_torch_init(module, seed=0):
  gen = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for name, p in module.named_parameters():
      if "norm" in name and name.endswith("weight"):
        p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=gen))
      elif p.ndim >= 2:
        p.copy_(torch.randn(p.shape, generator=gen) / np.sqrt(np.prod(p.shape[1:])))
      else:
        p.copy_(0.1 * torch.randn(p.shape, generator=gen))


@unittest.skipIf(torch is None, "needs torch (transformers Qwen3VLVisionModel reference)")
class TransformersQwen3VLParityTest(unittest.TestCase):
  """Tiny random ViT vs transformers' Qwen3-VL vision model (no DeepStack), weights through the mapping."""

  def test_parity(self):
    from transformers.models.qwen3_vl import modeling_qwen3_vl  # pylint: disable=import-outside-toplevel
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig  # pylint: disable=import-outside-toplevel

    cfg = dict(vis.VISION_DEFAULTS, **TINY_VISION)
    hf_cfg = Qwen3VLVisionConfig(  # pylint: disable=unexpected-keyword-arg
        depth=cfg["depth"],
        hidden_size=cfg["hidden_size"],
        hidden_act=cfg["hidden_act"],
        intermediate_size=cfg["intermediate_size"],
        num_heads=cfg["num_heads"],
        in_channels=3,
        patch_size=cfg["patch_size"],
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=cfg["hidden_size"] * 4,
        num_position_embeddings=cfg["num_position_embeddings"],
        deepstack_visual_indexes=[],
    )
    ref = modeling_qwen3_vl.Qwen3VLVisionModel._from_config(hf_cfg).float().eval()  # pylint: disable=protected-access
    proj = torch.nn.Sequential(torch.nn.Linear(4 * 32, 24), torch.nn.GELU(), torch.nn.Linear(24, 24))
    _random_torch_init(ref)
    _random_torch_init(proj, seed=1)

    rng = np.random.default_rng(0)
    image = rng.uniform(-1.5, 1.5, (3, 4 * 16, 6 * 16)).astype(np.float32)
    pixel_values, grid = vis.patchify_image(image)
    with torch.no_grad():
      out = ref(torch.from_numpy(pixel_values), grid_thw=torch.tensor([grid]))
      merged = ref.merger.norm(out.last_hidden_state).view(-1, 4 * 32)
      expected = proj(merged).numpy()

    state = {f"model.visual.{k}": v.numpy() for k, v in ref.state_dict().items()}
    state.update({f"linear_proj.{k}": v.numpy() for k, v in proj.state_dict().items()})
    model = vis.MingVisionEncoderV3(TINY_VISION, TINY_TEXT, rngs=nnx.Rngs(0))
    mapping, hooks = vis.vision_param_mapping({"vision_config": TINY_VISION})
    ming_reference_shims.load_with_mapping(model, (mapping, hooks), state)
    pos = vis.vision_position_inputs(grid, num_grid_per_side=4)
    with jax.default_matmul_precision("highest"):
      ours = np.asarray(model(pixel_values, pos["pos_index"], pos["pos_weight"], pos["rope_pos"]))
      ours_merged = np.asarray(model.visual(pixel_values, pos["pos_index"], pos["pos_weight"], pos["rope_pos"]))
    np.testing.assert_allclose(ours_merged, merged.numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(ours, expected, atol=1e-4, rtol=1e-4)


def _stub_video_deps():
  """bailingmm_utils imports video helpers at module level; image paths never call them."""

  class _Stub(types.ModuleType):

    def __getattr__(self, name):
      if name.startswith("__"):
        raise AttributeError(name)
      return 0

  for name in ("cv2", "decord", "av"):
    sys.modules.setdefault(name, _Stub(name))


@unittest.skipIf(torch is None, "needs torch")
class RealWeightsParityTest(unittest.TestCase):
  """Real TinyV3 vision weights: preprocessing + ViT + projector vs the public BailingMoeV3VL reference (CPU, fp32)."""

  def test_real_weights(self):
    snap = snapshot_dir()
    ref_file = os.path.join(V3VL_REF_DIR, "modeling_bailing_moe_v3_vl.py")
    proc_file = os.path.join(V3VL_PROC_DIR, "image_processing_bailingmm2.py")
    if snap is None or not os.path.isfile(ref_file) or not os.path.isfile(proc_file):
      self.skipTest("TinyV3 snapshot / BailingMoeV3VL reference (MING_V3VL_REF_DIR, MING_V3VL_PROC_DIR) not available")
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # the reference torch.compile()s its vision RoPE
    from PIL import Image  # pylint: disable=import-outside-toplevel
    from safetensors import safe_open  # pylint: disable=import-outside-toplevel

    ming_reference_shims._install_shims()  # pylint: disable=protected-access
    from transformers.dynamic_module_utils import get_class_from_dynamic_module  # pylint: disable=import-outside-toplevel

    with open(os.path.join(snap, "mllm", "config.json"), encoding="utf-8") as f:
      mllm_cfg = json.load(f)
    cfg_cls = get_class_from_dynamic_module("configuration_bailing_moe_v3_vl.BailingMoeV3VLConfig", V3VL_REF_DIR)
    vis_cls = get_class_from_dynamic_module("modeling_bailing_moe_v3_vl.BailingMoeV3VLVisionModel", V3VL_REF_DIR)
    ref = vis_cls._from_config(cfg_cls(**mllm_cfg).vision_config).float().eval()  # pylint: disable=protected-access
    with open(os.path.join(snap, "mllm", "model.safetensors.index.json"), encoding="utf-8") as f:
      weight_map = json.load(f)["weight_map"]
    state = {}
    for name in sorted(set(weight_map.values())):
      with safe_open(os.path.join(snap, "mllm", name), "pt") as h:
        for k in h.keys():
          if k.startswith("model.visual.") or k.startswith("linear_proj."):
            state[k] = h.get_tensor(k).float()
    ref.load_state_dict({k[len("model.visual.") :]: v for k, v in state.items() if k.startswith("model.visual.")})
    proj = torch.nn.Sequential(torch.nn.Linear(4608, 1536), torch.nn.GELU(), torch.nn.Linear(1536, 1536)).eval()
    proj.load_state_dict({k[len("linear_proj.") :]: v for k, v in state.items() if k.startswith("linear_proj.")})

    # Reference preprocessing: `fetch_image` + `BailingMM2ImageProcessor` with the checkpoint's preprocessor config.
    _stub_video_deps()
    utils_cls = get_class_from_dynamic_module("bailingmm_utils.smart_resize", V3VL_PROC_DIR)
    fetch_image = sys.modules[utils_cls.__module__].fetch_image
    proc_cls = get_class_from_dynamic_module("image_processing_bailingmm2.BailingMM2ImageProcessor", V3VL_PROC_DIR)
    with open(os.path.join(snap, "mllm", "preprocessor_config.json"), encoding="utf-8") as f:
      processor = proc_cls(**{k: v for k, v in json.load(f).items() if not k.startswith("_")})
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 255, (230, 310, 4), dtype=np.uint8), "RGBA")  # alpha is dropped
    expected = processor(images=[fetch_image({"image": image})], return_tensors="pt")
    pixel_values, grid = vis.preprocess_image(image)
    self.assertEqual(list(grid), expected["image_grid_thw"][0].tolist())
    np.testing.assert_allclose(pixel_values, expected["pixel_values"].float().numpy(), atol=1e-6)

    with torch.no_grad():
      ref_out = proj(ref(expected["pixel_values"].float(), grid_thw=expected["image_grid_thw"])).numpy()
    model = vis.MingVisionEncoderV3(mllm_cfg["vision_config"], mllm_cfg["text_config"], rngs=nnx.Rngs(0))
    ming_reference_shims.load_with_mapping(
        model, vis.vision_param_mapping(mllm_cfg), {k: v.numpy() for k, v in state.items()}
    )
    pos = vis.vision_position_inputs(grid, 48)
    with jax.default_matmul_precision("highest"):
      ours = np.asarray(model(pixel_values, pos["pos_index"], pos["pos_weight"], pos["rope_pos"]))
    print(
        f"TinyV3 vision real weights: max abs diff {np.abs(ours - ref_out).max():.3e} (scale {np.abs(ref_out).max():.2f})"
    )
    np.testing.assert_allclose(ours, ref_out, atol=2e-4, rtol=1e-3)


if __name__ == "__main__":
  unittest.main()
