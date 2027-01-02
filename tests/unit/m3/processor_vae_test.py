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

"""Parity of the numpy `processor_vae` port against diffusers' torch `VaeImageProcessor` / `VideoProcessor`.

Manual test (needs torch for the diffusers references): `JAX_PLATFORMS=cpu python tests/unit/m3/processor_vae_test.py`. Set
`PROCESSOR_VAE_ORIG=<path to the torch-based processor_vae.py (a .py file)>` to also check the MaxText-only
`resize_mode="fill"`.
"""

import importlib.util
import os
import unittest

from diffusers import VaeImageProcessor as TorchImageProcessor
from diffusers import VideoProcessor as TorchVideoProcessor
import jax.numpy as jnp
import numpy as np
import PIL.Image

from maxtext.multimodal import processor_vae

try:
  import torch
except ImportError:
  torch = None

_ORIG_PATH = os.environ.get("PROCESSOR_VAE_ORIG")


def _pil(rng, h, w):
  return PIL.Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8))


@unittest.skipIf(torch is None, "needs torch (diffusers reference processors)")
class ProcessorVaeParityTest(unittest.TestCase):
  """numpy port vs diffusers (torch) on the same inputs."""

  def setUp(self):
    super().setUp()
    self.rng = np.random.default_rng(0)
    self.ours = processor_vae.VaeVideoProcessor(vae_scale_factor=8)
    self.ref = TorchVideoProcessor(vae_scale_factor=8)

  def assert_close(self, ours, ref, atol=0.0):
    ref = ref.numpy() if isinstance(ref, torch.Tensor) else np.asarray(ref)
    self.assertIsInstance(ours, np.ndarray)
    self.assertEqual(ours.shape, ref.shape)
    np.testing.assert_allclose(ours, ref, atol=atol, rtol=0)

  def test_preprocess_pil_resize(self):
    """I2V path: a PIL image resized (lanczos) to the target size -> [1, 3, H, W] in [-1, 1]."""
    img = _pil(self.rng, 517, 911)
    for kwargs in ({}, {"height": 480, "width": 832}, {"height": 720, "width": 1280}):
      self.assert_close(self.ours.preprocess(img, **kwargs), self.ref.preprocess(img, **kwargs))
    imgs = [_pil(self.rng, 100, 140), _pil(self.rng, 100, 140)]
    self.assert_close(self.ours.preprocess(imgs, 64, 96), self.ref.preprocess(imgs, 64, 96))

  def test_preprocess_convert_rgb(self):
    """`do_convert_rgb` (now `mm_utils.convert_to_RGB`) on RGBA / L / RGB PIL inputs."""
    ours = processor_vae.VaeImageProcessor(vae_scale_factor=8, do_convert_rgb=True)
    ref = TorchImageProcessor(vae_scale_factor=8, do_convert_rgb=True)
    rgb = _pil(self.rng, 40, 56)
    for img in (rgb, rgb.convert("RGBA"), rgb.convert("L")):
      self.assert_close(ours.preprocess(img), ref.preprocess(img))

  def test_preprocess_resize_fill(self):
    """`resize_mode="fill"` (letterbox; MaxText-only, diffusers' "fill" differs): compare with the torch-based port."""
    if not _ORIG_PATH:
      self.skipTest("set PROCESSOR_VAE_ORIG to the pre-port processor_vae.py")
    spec = importlib.util.spec_from_file_location("processor_vae_orig", _ORIG_PATH)
    orig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orig)
    ours = processor_vae.VaeImageProcessor(vae_scale_factor=8, resize_mode="fill", fill_color=(10, 20, 30))
    ref = orig.VaeImageProcessor(vae_scale_factor=8, resize_mode="fill", fill_color=(10, 20, 30))
    for h, w in ((300, 200), (200, 300)):
      img = _pil(self.rng, h, w)
      self.assert_close(ours.preprocess(img, 240, 320), ref.preprocess(img, 240, 320))

  def test_preprocess_numpy_nearest(self):
    """Arrays: channels-last in, nearest resize (torch `interpolate` index rule)."""
    for in_hw, out_hw in (((37, 53), (24, 40)), ((50, 70), (96, 136)), ((64, 64), (64, 64)), ((33, 47), (48, 16))):
      arr = self.rng.random((2, *in_hw, 3), dtype=np.float32)
      self.assert_close(self.ours.preprocess(arr, *out_hw), self.ref.preprocess(arr, *out_hw))
    arr = self.rng.random((45, 61, 3), dtype=np.float32)  # single HWC image, default size (crop to mult. of 8)
    self.assert_close(self.ours.preprocess(arr), self.ref.preprocess(arr))
    self.assert_close(self.ours.preprocess(jnp.asarray(arr)), self.ref.preprocess(arr))

  def test_preprocess_negative_range_warns(self):
    arr = self.rng.uniform(-1, 1, size=(1, 16, 16, 3)).astype(np.float32)
    with self.assertWarns(FutureWarning):
      ours = self.ours.preprocess(arr)
    with self.assertWarns(FutureWarning):
      ref = self.ref.preprocess(arr)
    self.assert_close(ours, ref)

  def test_preprocess_video(self):
    frames = [_pil(self.rng, 90, 130) for _ in range(5)]
    self.assert_close(self.ours.preprocess_video(frames, 64, 96), self.ref.preprocess_video(frames, 64, 96))
    vid = self.rng.random((2, 3, 40, 56, 3), dtype=np.float32)  # [B, F, H, W, C]
    self.assert_close(self.ours.preprocess_video(vid), self.ref.preprocess_video(vid))

  def test_postprocess_video(self):
    vid = self.rng.uniform(-1.2, 1.2, size=(2, 3, 4, 16, 24)).astype(np.float32)  # [B, C, F, H, W]
    ours = self.ours.postprocess_video(vid, output_type="np")
    ref = self.ref.postprocess_video(torch.from_numpy(vid), output_type="np")
    self.assert_close(ours, ref, atol=1e-7)
    self.assert_close(self.ours.postprocess_video(jnp.asarray(vid)), ref, atol=1e-7)
    ours_pil = self.ours.postprocess_video(vid, output_type="pil")
    ref_pil = self.ref.postprocess_video(torch.from_numpy(vid), output_type="pil")
    for o_vid, r_vid in zip(ours_pil, ref_pil):
      for o, r in zip(o_vid, r_vid):
        np.testing.assert_array_equal(np.asarray(o), np.asarray(r))

  def test_postprocess_image(self):
    img = self.rng.uniform(-1, 1, size=(2, 3, 16, 24)).astype(np.float32)
    ref = self.ref.postprocess(torch.from_numpy(img), output_type="np")
    self.assert_close(self.ours.postprocess(img, output_type="np"), ref, atol=1e-7)
    self.assertIs(self.ours.postprocess(img, output_type="latent"), img)

  def test_bad_format_message(self):
    with self.assertRaisesRegex(ValueError, "Image, ndarray, Array"):
      self.ours.preprocess(["not an image"])


if __name__ == "__main__":
  unittest.main()
