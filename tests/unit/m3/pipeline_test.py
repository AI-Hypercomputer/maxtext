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

"""Tests for the diffusion pipeline helpers (`pipeline_utils.py`, `wan_pipeline.py`, `lingbot_pipeline.py`)."""

import os
import tempfile
import types
import unittest
from unittest import mock

import pytest

pytest.importorskip("diffusers")  # the pipelines need diffusers (TPU pre-training requirements).

# pylint: disable=wrong-import-position
from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
import PIL.Image

from maxtext.inference import sample
from maxtext.m3.configs import config as config_lib
from maxtext.m3.configs.diffusers_config import DiffusionConfig
from maxtext.m3.diffuser_pipelines import lingbot_pipeline
from maxtext.m3.diffuser_pipelines import pipeline_utils
from maxtext.m3.diffuser_pipelines import wan_pipeline
from maxtext.m3.models.wan.transformer_wan import WanModel

# pylint: enable=wrong-import-position

_WAN_CONFIG = {"num_layers": 2, "num_attention_heads": 2, "attention_head_dim": 8}
_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src", "maxtext", "m3", "models")
_WAN_CONFIG_DIR = os.path.join(_MODELS_DIR, "wan", "configs")
_LINGBOT_CONFIG = os.path.join(_MODELS_DIR, "lingbot", "configs", "lingbot-world-fast.yml")


def _load_config(argv) -> DiffusionConfig:
  """Load a model YAML and verify that it selects the diffusion schema."""
  cfg = config_lib.initialize(argv, unittest=True)
  if not isinstance(cfg, DiffusionConfig):
    raise AssertionError(f"Expected a diffusion config for {argv[1]}")
  return cfg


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

  def test_merge_component_config_checkpoint_precedence_and_warning(self):
    logged = []
    yml_cfg = {
        "num_layers": 4,
        "num_attention_heads": 2,
        "patch_size": (1, 2, 2),
        "attention": "dot_product",
        "flash_block_sizes": {"block_q": 128},
    }
    ckpt_cfg = {"num_layers": 2, "num_attention_heads": 2, "patch_size": [1, 2, 2]}
    with mock.patch.object(pipeline_utils.max_logging, "log", side_effect=logged.append):
      merged = pipeline_utils.merge_component_config(WanModel, yml_cfg, ckpt_cfg)
    self.assertEqual(merged["num_layers"], 2)  # checkpoint wins
    self.assertIsNone(merged["flash_block_sizes"])  # not converted when attention != 'flash'
    self.assertTrue(any("num_layers: yml=4 vs checkpoint=2" in msg for msg in logged))
    self.assertFalse(any("patch_size" in msg for msg in logged))

    flash_cfg = {
        "attention": "flash",
        "flash_block_sizes": {
            "block_q": 512,
            "block_kv_compute": 512,
            "block_kv": 512,
            "block_q_dkv": 512,
            "block_kv_dkv": 512,
            "block_kv_dkv_compute": 512,
        },
    }
    block_sizes = pipeline_utils.resolve_flash_block_sizes(flash_cfg)
    self.assertEqual(block_sizes.block_q, 512)
    self.assertTrue(block_sizes.use_fused_bwd_kernel)


class WanPipelineHelpersTest(unittest.TestCase):

  def test_prompt_clean(self):
    self.assertEqual(wan_pipeline.prompt_clean("  a  cat &amp;\n a dog  "), "a cat & a dog")

  def test_cast_with_exclusion_keeps_norms_in_fp32(self):
    params = {"blocks": {"norm2": {"scale": jnp.ones(2)}, "attn1": {"kernel": jnp.ones(2)}}}
    cast = jax.tree_util.tree_map_with_path(lambda p, x: wan_pipeline.cast_with_exclusion(p, x, jnp.bfloat16), params)
    self.assertEqual(cast["blocks"]["norm2"]["scale"].dtype, jnp.float32)
    self.assertEqual(cast["blocks"]["attn1"]["kernel"].dtype, jnp.bfloat16)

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
    wan_cls = "maxtext.m3.diffuser_pipelines.wan_pipeline.WanPipeline2_1"

    class _Cfg:

      def __init__(self, model_name, pipeline_class=wan_cls, model_type="T2V", supported_types=()):
        self.model_name = model_name
        self.pipeline_class = pipeline_class
        self.model_type = model_type
        self.supported_types = list(supported_types)

    self.assertIs(sample.get_pipeline_class(_Cfg("wan2.1")), wan_pipeline.WanPipeline2_1)
    self.assertIs(sample.get_pipeline_class(_Cfg("wan2.2", wan_cls, "T2V", ["T2V"])), wan_pipeline.WanPipeline2_1)
    self.assertIs(sample.get_pipeline_class(_Cfg("wan2.1", wan_cls, "I2V", ["T2V", "I2V"])), wan_pipeline.WanPipeline2_1)
    with self.assertRaises(NotImplementedError):  # TI2V image conditioning is not implemented for wan2.2
      sample.get_pipeline_class(_Cfg("wan2.2", wan_cls, "I2V", ["T2V"]))
    for bad in ("", None, "WanPipeline2_1", ".WanPipeline2_1", "maxtext."):
      with self.subTest(bad=bad), self.assertRaises(ValueError):
        sample.get_pipeline_class(_Cfg("wan2.1", pipeline_class=bad))

  def test_align_video_size(self):
    def _pipe(scale_factor_spatial):
      pipe = object.__new__(wan_pipeline.WanPipeline2_1)  # no components needed
      pipe.vae_scale_factor_spatial = scale_factor_spatial
      pipe.transformer = mock.Mock(spec=WanModel, patch_size=(1, 2, 2))
      return pipe

    wan22, wan21 = _pipe(16), _pipe(8)
    self.assertEqual(wan22._align_video_size(720, 1280), (704, 1280))  # pylint: disable=protected-access
    self.assertEqual(wan22._align_video_size(704, 1280), (704, 1280))  # pylint: disable=protected-access
    self.assertEqual(wan21._align_video_size(720, 1280), (720, 1280))  # pylint: disable=protected-access
    self.assertEqual(wan21._align_video_size(721, 1290), (720, 1280))  # pylint: disable=protected-access

  def test_wan_yml_supported_types(self):
    """Each Wan model YAML declares `pipeline_class` and the `model_type`s its checkpoint can run.

    Only the I2V YAML declares an `image_encoder_class`, which makes the pipeline load the CLIP image encoder.
    """
    wan_cls = "maxtext.m3.diffuser_pipelines.wan_pipeline.WanPipeline2_1"
    clip = "maxtext.m3.models.wan.image_encoder_wan.CLIPVisionModel"
    expected = {
        "wan2.1-t2v-14b.yml": ("T2V", ["T2V"], ""),
        "wan2.1-t2v-1.3b.yml": ("T2V", ["T2V"], ""),
        "wan2.1-i2v-14b-480p.yml": ("I2V", ["I2V"], clip),
        "wan2.2-t2v-5b.yml": ("T2V", ["T2V"], ""),
    }
    for name, (model_type, supported_types, image_encoder_class) in expected.items():
      with self.subTest(name):
        path = os.path.join(_WAN_CONFIG_DIR, name)
        cfg = _load_config(["prog", path, "run_name=t"])
        self.assertEqual(cfg.pipeline.pipeline_class, wan_cls)
        self.assertEqual(cfg.pipeline.model_type, model_type)
        self.assertEqual(list(cfg.pipeline.supported_types), supported_types)
        self.assertEqual(cfg.image_encoder.image_encoder_class, image_encoder_class)
        if model_type == "I2V":
          self.assertTrue(cfg.pipeline.image_path)
        else:
          self.assertEqual(cfg.pipeline.image_path, "")
        self.assertIs(sample.get_pipeline_class(cfg.pipeline), wan_pipeline.WanPipeline2_1)
        other = "T2V" if model_type == "I2V" else "I2V"
        with self.assertRaises(NotImplementedError):
          other_cfg = _load_config(["prog", path, "run_name=t", f"pipeline.model_type={other}"])
          sample.get_pipeline_class(other_cfg.pipeline)

  def test_load_conditioning_image(self):
    """`image_path` is loaded once into a PIL image (local path here; URLs work the same); empty means no image."""
    with tempfile.TemporaryDirectory() as d:
      path = os.path.join(d, "frame.png")
      PIL.Image.new("RGB", (40, 24), (255, 0, 0)).save(path)
      image = pipeline_utils.load_conditioning_image(types.SimpleNamespace(image_path=path))
    assert image is not None
    self.assertEqual(image.size, (40, 24))
    self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
    self.assertIsNone(pipeline_utils.load_conditioning_image(types.SimpleNamespace(image_path="")))

  def test_load_conditioning_audio(self):
    """`audio_path` is decoded via scipy to mono float32 at `sampling_rate` Hz; empty means None."""
    from scipy.io import wavfile  # pylint: disable=import-outside-toplevel

    with tempfile.TemporaryDirectory() as d:
      # Exact 16 kHz mono PCM16 normalization check.
      mono_path = os.path.join(d, "mono_16k.wav")
      pcm = (np.sin(np.linspace(0, 2 * np.pi, 1600, dtype=np.float32)) * 16000).astype(np.int16)
      wavfile.write(mono_path, 16000, pcm)
      mono = pipeline_utils.load_conditioning_audio(types.SimpleNamespace(audio_path=mono_path), sampling_rate=16000)
      assert mono is not None
      self.assertEqual(mono.dtype, np.float32)
      self.assertEqual(mono.shape, (1600,))
      np.testing.assert_allclose(mono, pcm.astype(np.float32) / 32768.0, atol=1e-5)

      # Stereo 24 kHz -> mono 16 kHz downmix + polyphase resampling.
      stereo_path = os.path.join(d, "stereo_24k.wav")
      t = np.arange(2400) / 24000.0
      stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)], axis=-1)
      wavfile.write(stereo_path, 24000, (stereo * 32767).astype(np.int16))
      audio = pipeline_utils.load_conditioning_audio(types.SimpleNamespace(audio_path=stereo_path), sampling_rate=16000)
    assert audio is not None
    self.assertEqual(audio.dtype, np.float32)
    self.assertEqual(audio.shape, (1600,))
    self.assertLessEqual(float(np.max(np.abs(audio))), 1.05)
    self.assertIsNone(pipeline_utils.load_conditioning_audio(types.SimpleNamespace(audio_path="")))

  def test_pipeline_loads_image_path_once(self):
    """The pipeline loads `config.image_path` itself (sample.py passes no image), once per path; empty means None."""
    pipe = object.__new__(wan_pipeline.WanPipeline2_1)  # no components needed
    pipe._conditioning_image_cache = {}  # pylint: disable=protected-access
    with tempfile.TemporaryDirectory() as d:
      path = os.path.join(d, "frame.png")
      PIL.Image.new("RGB", (40, 24), (0, 0, 255)).save(path)
      pipe.config = DiffusionConfig.model_validate({"pipeline": {"image_path": path}})
      first = pipe._conditioning_image()  # pylint: disable=protected-access
      os.remove(path)  # a second load would fail now
      self.assertIs(pipe._conditioning_image(), first)  # pylint: disable=protected-access
    assert first is not None
    self.assertEqual(first.size, (40, 24))
    self.assertEqual(first.getpixel((0, 0)), (0, 0, 255))
    pipe.config = DiffusionConfig.model_validate({"pipeline": {"image_path": ""}})
    self.assertIsNone(pipe._conditioning_image())  # pylint: disable=protected-access

  def test_prepare_latents_t2v(self):
    """T2V: seeded float32 noise [B, C, F', H', W'] and no condition; given latents are used as is (in float32)."""
    pipe = object.__new__(wan_pipeline.WanPipeline2_1)  # no components needed without an image
    pipe.config = DiffusionConfig.model_validate({"trainer": {"seed": 7}})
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
      pipe.config = DiffusionConfig.model_validate({"pipeline": {"model_type": model_type}})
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


class LingBotSamplingTest(unittest.TestCase):
  """Test the config and sampling interface without loading model weights."""

  def test_lingbot_yml_defaults(self):
    argv = ["sample.py", _LINGBOT_CONFIG, "run_name=t"]
    cfg = _load_config(argv)
    self.assertEqual(cfg.pipeline.pipeline_class, "maxtext.m3.diffuser_pipelines.lingbot_pipeline.LingBotPipeline")
    self.assertIs(sample.get_pipeline_class(cfg.pipeline), lingbot_pipeline.LingBotPipeline)
    self.assertEqual(cfg.pipeline.model_type, "I2V")
    self.assertEqual(list(cfg.pipeline.supported_types), ["I2V"])
    # LingBot-specific fields are YAML extras, not part of the shared diffusion schema.
    settings = dict(cfg.pipeline)
    self.assertEqual(settings["control_type"], "cam")
    self.assertEqual(settings["chunk_size"], 3)
    self.assertEqual(settings["boundary_timestep"], 947.0)
    self.assertEqual(dict(cfg.scheduler)["timesteps_index"], [0, 179, 358, 679])
    self.assertEqual(cfg.scheduler.flow_shift, 10.0)
    self.assertEqual(cfg.scheduler.num_inference_steps, 4)
    self.assertEqual(cfg.text_encoder.text_encoder_dtype, jnp.bfloat16)

    fp32 = _load_config([*argv, "transformer.weights_dtype=float32"])
    self.assertEqual(fp32.transformer.weights_dtype, jnp.float32)
    self.assertEqual(fp32.text_encoder.text_encoder_dtype, jnp.bfloat16)
    explicit = _load_config([*argv, "text_encoder.text_encoder_dtype=float32"])
    self.assertEqual(explicit.text_encoder.text_encoder_dtype, jnp.float32)

  def test_lingbot_sample_dispatch_and_video_range(self):
    cfg = _load_config(["sample.py", _LINGBOT_CONFIG, "pipeline.image_path=frame.png"])
    pipeline_cls = sample.get_pipeline_class(cfg.pipeline)
    self.assertFalse(pipeline_cls.supports_aot_warmup)
    self.assertTrue(wan_pipeline.WanPipeline2_1.supports_aot_warmup)
    pipe = object.__new__(pipeline_cls)
    with mock.patch.object(pipeline_cls, "__call__", autospec=True, return_value=np.array([-1.0, 0.0, 1.0])) as run:
      video = sample.call_pipeline(cfg.pipeline, cfg.scheduler, pipe, ["forest"], [""], num_inference_steps=2)
    self.assertEqual(run.call_args.kwargs["image"], "frame.png")
    self.assertEqual(run.call_args.kwargs["prompt"], ["forest"])
    self.assertEqual(list(run.call_args.kwargs["timesteps_index"]), [0, 179])
    np.testing.assert_array_equal(video, [0.0, 0.5, 1.0])

  def test_only_causal_pipeline_rejects_base_cam(self):
    cfg = _load_config(["sample.py", _LINGBOT_CONFIG, "pipeline.model_name=lingbot-world-base-cam"])
    pipe = object.__new__(lingbot_pipeline.LingBotPipeline)
    with self.assertRaisesRegex(ValueError, "lingbot-world-base-cam.*WanI2V"):
      sample.call_pipeline(cfg.pipeline, cfg.scheduler, pipe, ["forest"], [""])

    # A different pipeline can handle a LingBot checkpoint without being routed to the causal implementation.
    other = mock.create_autospec(pipeline_utils.DiffusionPipeline, instance=True)
    result = sample.call_pipeline(cfg.pipeline, cfg.scheduler, other, ["forest"], [""])
    self.assertIs(result, other.run_from_config.return_value)
    other.run_from_config.assert_called_once_with(cfg.pipeline, cfg.scheduler, ["forest"], [""], num_inference_steps=4)


if __name__ == "__main__":
  absltest.main()
