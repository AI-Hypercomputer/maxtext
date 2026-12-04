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

"""Tests for the diffusion pipeline helpers (`pipeline_utils.py`, `wan_pipeline.py`)."""

import os
import tempfile
import types
import unittest

import pytest

pytest.importorskip("diffusers")  # the pipelines need diffusers (TPU pre-training requirements).

# pylint: disable=wrong-import-position
import jax
import jax.numpy as jnp
import numpy as np
import PIL.Image

from maxtext.inference import sample
from maxtext.m3.configs import config as config_lib
from maxtext.m3.diffuser_pipelines import pipeline_utils
from maxtext.m3.diffuser_pipelines import wan_pipeline
from maxtext.m3.models.wan import WanModel

# pylint: enable=wrong-import-position

_WAN_CONFIG = {"num_layers": 2, "num_attention_heads": 2, "attention_head_dim": 8}
_WAN_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src", "maxtext", "m3", "models", "wan", "configs"
)


class PipelineUtilsTest(unittest.TestCase):

  def test_to_int_path(self):
    self.assertEqual(pipeline_utils._to_int_path(("blocks", "0", "attn", "1")), ("blocks", 0, "attn", 1))  # pylint: disable=protected-access

  def test_restored_component(self):
    restored = {
        "transformer_state": {"w": 1},
        "transformer_config": dict(_WAN_CONFIG, _class_name="WanTransformer3DModel"),
        "vae_state": {"w": 2},
    }
    state, config = pipeline_utils._restored_component(restored, "transformer", WanModel)  # pylint: disable=protected-access
    self.assertEqual(state, {"w": 1})
    self.assertEqual(config, _WAN_CONFIG)  # filtered to WanModel.__init__ arguments

  def test_restored_component_legacy_and_missing(self):
    legacy = {"wan_state": {"w": 1}, "wan_config": _WAN_CONFIG}
    state, config = pipeline_utils._restored_component(legacy, "transformer", WanModel)  # pylint: disable=protected-access
    self.assertEqual((state, config), ({"w": 1}, _WAN_CONFIG))
    with self.assertRaisesRegex(ValueError, "no `vae_state`"):
      pipeline_utils._restored_component(legacy, "vae", WanModel)  # pylint: disable=protected-access

  def test_numpy_to_pil(self):
    images = pipeline_utils.DiffusionPipeline.numpy_to_pil(np.zeros((2, 8, 6, 3), np.float32))
    self.assertEqual(len(images), 2)
    self.assertEqual(images[0].size, (6, 8))


class WanPipelineHelpersTest(unittest.TestCase):

  def test_prompt_clean(self):
    self.assertEqual(wan_pipeline.prompt_clean("  a  cat &amp;\n a dog  "), "a cat & a dog")

  def test_cast_with_exclusion_keeps_norms_in_fp32(self):
    params = {"blocks": {"norm2": {"scale": jnp.ones(2)}, "attn1": {"kernel": jnp.ones(2)}}}
    cast = jax.tree_util.tree_map_with_path(lambda p, x: wan_pipeline.cast_with_exclusion(p, x, jnp.bfloat16), params)
    self.assertEqual(cast["blocks"]["norm2"]["scale"].dtype, jnp.float32)
    self.assertEqual(cast["blocks"]["attn1"]["kernel"].dtype, jnp.bfloat16)

  def test_model_init_config_for_wan(self):
    raw = dict(_WAN_CONFIG, scan_layers=True, _diffusers_version="0.33.0", foo=1)
    self.assertEqual(wan_pipeline.model_init_config_for_wan(raw), _WAN_CONFIG)

  def test_nearest_interp(self):
    src = np.arange(10.0)
    np.testing.assert_array_equal(wan_pipeline.nearest_interp(src, 1), [9.0])
    np.testing.assert_array_equal(wan_pipeline.nearest_interp(src, 3), [0.0, 4.0, 9.0])

  def test_init_magcache_interpolates_ratios(self):
    base = np.linspace(1.0, 0.5, 20)  # (cond, uncond) pairs for 10 steps
    *_, skip_warmup, mag_ratios = wan_pipeline.init_magcache(5, 0.2, base)
    self.assertEqual(skip_warmup, 1)
    self.assertEqual(mag_ratios.shape, (10,))  # resampled to 5 (cond, uncond) pairs
    *_, mag_ratios = wan_pipeline.init_magcache(10, 0.2, base)
    np.testing.assert_array_equal(mag_ratios, base)  # already the right length

  def test_get_pipeline_class(self):
    class _Cfg:

      def __init__(self, model_name, model_type="T2V", supported_types=()):
        self.model_name = model_name
        self.model_type = model_type
        self.supported_types = list(supported_types)

    self.assertIs(sample.get_pipeline_class(_Cfg("wan2.1")), wan_pipeline.WanPipeline2_1)
    self.assertIs(sample.get_pipeline_class(_Cfg("wan2.2", "T2V", ["T2V"])), wan_pipeline.WanPipeline2_1)
    self.assertIs(sample.get_pipeline_class(_Cfg("wan2.1", "I2V", ["T2V", "I2V"])), wan_pipeline.WanPipeline2_1)
    with self.assertRaises(NotImplementedError):  # TI2V image conditioning is not implemented for wan2.2
      sample.get_pipeline_class(_Cfg("wan2.2", "I2V", ["T2V"]))

  def test_align_video_size(self):
    def _pipe(scale_factor_spatial):
      pipe = object.__new__(wan_pipeline.WanPipeline2_1)  # no components needed
      pipe.vae_scale_factor_spatial = scale_factor_spatial
      pipe.transformer = types.SimpleNamespace(patch_size=(1, 2, 2))
      return pipe

    wan22, wan21 = _pipe(16), _pipe(8)
    self.assertEqual(wan22._align_video_size(720, 1280), (704, 1280))  # pylint: disable=protected-access
    self.assertEqual(wan22._align_video_size(704, 1280), (704, 1280))  # pylint: disable=protected-access
    self.assertEqual(wan21._align_video_size(720, 1280), (720, 1280))  # pylint: disable=protected-access
    self.assertEqual(wan21._align_video_size(721, 1290), (720, 1280))  # pylint: disable=protected-access

  def test_wan_yml_supported_types(self):
    """Each Wan model YAML declares the `model_type`s its checkpoint can run; others fail in `get_pipeline_class`.

    Only the I2V YAMLs declare an `image_encoder_class`, which makes the pipeline load the CLIP image encoder. Every
    YAML in the directory must be listed here, with the checkpoint's resolution and scheduler `flow_shift`.
    """
    clip = "maxtext.m3.models.wan.image_encoder_wan.CLIPVisionModel"
    # name: (model_type, supported_types, image_encoder_class, (height, width), flow_shift, HF repo)
    expected = {
        "wan2.1-t2v-14b.yml": ("T2V", ["T2V"], "", (720, 1280), 5.0, "Wan-AI/Wan2.1-T2V-14B-Diffusers"),
        "wan2.1-t2v-1.3b.yml": ("T2V", ["T2V"], "", (480, 832), 3.0, "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
        "wan2.1-i2v-14b-480p.yml": ("I2V", ["I2V"], clip, (480, 832), 3.0, "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"),
        "wan2.1-i2v-14b-720p.yml": ("I2V", ["I2V"], clip, (720, 1280), 5.0, "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers"),
        "wan2.2-t2v-5b.yml": ("T2V", ["T2V"], "", (704, 1280), 5.0, "Wan-AI/Wan2.2-TI2V-5B-Diffusers"),
    }
    self.assertEqual(sorted(os.listdir(_WAN_CONFIG_DIR)), sorted(expected))
    for name, (model_type, supported_types, image_encoder_class, size, flow_shift, repo) in expected.items():
      with self.subTest(name):
        path = os.path.join(_WAN_CONFIG_DIR, name)
        cfg = config_lib.initialize(["prog", path, "run_name=t"], unittest=True)
        self.assertEqual(cfg.model_type, model_type)
        self.assertEqual(list(cfg.supported_types), supported_types)
        self.assertEqual(cfg.image_encoder_class, image_encoder_class)
        self.assertEqual((cfg.height, cfg.width), size)
        self.assertEqual(cfg.flow_shift, flow_shift)
        self.assertEqual(cfg.pretrained_model_name_or_path, repo)
        self.assertEqual(cfg.image_path, "")  # the I2V conditioning image is always passed on the CLI
        self.assertIs(sample.get_pipeline_class(cfg), wan_pipeline.WanPipeline2_1)
        other = "T2V" if model_type == "I2V" else "I2V"
        with self.assertRaises(NotImplementedError):
          sample.get_pipeline_class(
              config_lib.initialize(["prog", path, "run_name=t", f"model_type={other}"], unittest=True)
          )

  def test_load_conditioning_image(self):
    """`image_path` is loaded once into a PIL image (local path here; URLs work the same); empty means no image."""
    with tempfile.TemporaryDirectory() as d:
      path = os.path.join(d, "frame.png")
      PIL.Image.new("RGB", (40, 24), (255, 0, 0)).save(path)
      image = pipeline_utils.load_conditioning_image(types.SimpleNamespace(image_path=path))
    self.assertEqual(image.size, (40, 24))
    self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
    self.assertIsNone(pipeline_utils.load_conditioning_image(types.SimpleNamespace(image_path="")))

  def test_pipeline_loads_image_path_once(self):
    """The pipeline loads `config.image_path` itself (sample.py passes no image), once per path; empty means None."""
    pipe = object.__new__(wan_pipeline.WanPipeline2_1)  # no components needed
    pipe._conditioning_image_cache = {}  # pylint: disable=protected-access
    with tempfile.TemporaryDirectory() as d:
      path = os.path.join(d, "frame.png")
      PIL.Image.new("RGB", (40, 24), (0, 0, 255)).save(path)
      pipe.config = types.SimpleNamespace(image_path=path)
      first = pipe._conditioning_image()  # pylint: disable=protected-access
      os.remove(path)  # a second load would fail now
      self.assertIs(pipe._conditioning_image(), first)  # pylint: disable=protected-access
    self.assertEqual(first.size, (40, 24))
    self.assertEqual(first.getpixel((0, 0)), (0, 0, 255))
    pipe.config = types.SimpleNamespace(image_path="")
    self.assertIsNone(pipe._conditioning_image())  # pylint: disable=protected-access

  def test_prepare_latents_t2v(self):
    """T2V: seeded float32 noise [B, C, F', H', W'] and no condition; given latents are used as is (in float32)."""
    pipe = object.__new__(wan_pipeline.WanPipeline2_1)  # no components needed without an image
    pipe.config = types.SimpleNamespace(seed=7)
    pipe.vae_scale_factor_temporal, pipe.vae_scale_factor_spatial = 4, 8
    latents, condition = pipe.prepare_latents(batch_size=2, height=64, width=96, num_frames=9, num_channels_latents=16)
    self.assertIsNone(condition)
    self.assertEqual(latents.shape, (2, 16, 3, 8, 12))
    self.assertEqual(latents.dtype, jnp.float32)
    np.testing.assert_array_equal(latents, jax.random.normal(jax.random.key(7), (2, 16, 3, 8, 12), jnp.float32))
    given = jnp.ones((2, 16, 3, 8, 12), jnp.bfloat16)
    latents, condition = pipe.prepare_latents(batch_size=2, height=64, width=96, num_frames=9, latents=given)
    self.assertIsNone(condition)
    self.assertEqual(latents.dtype, jnp.float32)
    np.testing.assert_array_equal(latents, 1.0)

  def test_check_inputs_validates_image(self):
    """I2V needs `image` even with precomputed `image_embeds` (the VAE first-frame condition); T2V rejects both."""

    def _pipe(model_type):
      pipe = object.__new__(wan_pipeline.WanPipeline2_1)  # no components needed
      pipe.config = types.SimpleNamespace(model_type=model_type)
      pipe.vae_scale_factor_spatial = 8
      return pipe

    image = PIL.Image.new("RGB", (832, 480))
    i2v, t2v = _pipe("I2V"), _pipe("T2V")
    i2v.check_inputs(prompt="p", image=image)
    i2v.check_inputs(prompt="p", image=image, image_embeds=jnp.zeros((1, 257, 1280)))
    t2v.check_inputs(prompt="p")
    with self.assertRaisesRegex(ValueError, "needs `image`"):
      i2v.check_inputs(prompt="p")
    with self.assertRaisesRegex(ValueError, "needs `image`"):
      i2v.check_inputs(prompt="p", image_embeds=jnp.zeros((1, 257, 1280)))
    with self.assertRaisesRegex(ValueError, "only used for model_type 'I2V'"):
      t2v.check_inputs(prompt="p", image=image)
    with self.assertRaisesRegex(ValueError, "only used for model_type 'I2V'"):
      t2v.check_inputs(prompt="p", image_embeds=jnp.zeros((1, 257, 1280)))


if __name__ == "__main__":
  unittest.main()
