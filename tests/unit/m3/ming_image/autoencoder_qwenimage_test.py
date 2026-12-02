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

"""Ming-Image VAE: diffusers `AutoencoderKLQwenImage` (RGBA) converted to the Wan VAE (`input_channels=4` alias)."""

import json
import os
import tempfile
import unittest

import pytest

diffusers = pytest.importorskip("diffusers")  # maxtext.m3.models.wan needs diffusers (TPU pre-training requirements).

# pylint: disable=wrong-import-position
from flax import nnx
from flax.traverse_util import flatten_dict, unflatten_dict
import jax
import numpy as np

from maxtext.checkpoint_conversion.to_maxtext_diffusers import (
    convert_diffusers_component,
    model_index_components,
    model_init_config,
)
from maxtext.checkpoint_conversion.utils.param_mapping import DIFFUSERS_PARAM_MAPPING, MING_IMAGE_HF_TO_MAXTEXT
from maxtext.m3.models.wan.autoencoder_kl_wan import AutoencoderKLWan, AutoencoderKLWanCache

try:
  import torch
except ImportError:
  torch = None
# pylint: enable=wrong-import-position

# Ming-Image-0.1-Design vae/config.json with a tiny base_dim (real: 96).
_VAE_CONFIG = {
    "_class_name": "AutoencoderKLQwenImage",
    "attn_scales": [],
    "base_dim": 8,
    "dim_mult": [1, 2, 4, 4],
    "dropout": 0.0,
    "input_channels": 4,
    "latents_mean": [0.1, -0.2, 0.3, 0.0],  # z_dim-sized (real: 16 entries)
    "latents_std": [1.5, 2.0, 0.5, 1.0],
    "num_res_blocks": 1,
    "temperal_downsample": [False, True, True],
    "z_dim": 4,
}


def _load_converted(model, state):
  """Loads a converted (string-keyed) tree into an NNX model, as the inference pipeline does."""
  flat = {tuple(int(p) if p.isdigit() else p for p in path): v for path, v in flatten_dict(state).items()}
  params = nnx.state(model, nnx.Param)
  nnx.replace_by_pure_dict(params, unflatten_dict(flat))
  nnx.update(model, params)
  return model


class MingImageVaeMappingTest(unittest.TestCase):

  def test_registered(self):
    self.assertIs(DIFFUSERS_PARAM_MAPPING["ming-image"], MING_IMAGE_HF_TO_MAXTEXT)
    self.assertEqual(set(MING_IMAGE_HF_TO_MAXTEXT.COMPONENTS), {"transformer", "vae", "mllm", "connector", "mlp"})

  def test_components_without_model_index(self):
    """Ming-Image repos ship no model_index.json: the converter takes every sub-folder with a config.json."""
    with tempfile.TemporaryDirectory() as repo:
      for name in ("transformer", "vae", "mllm", "assets"):
        os.makedirs(os.path.join(repo, name))
        if name != "assets":
          with open(os.path.join(repo, name, "config.json"), "w", encoding="utf-8") as f:
            f.write("{}")
      self.assertEqual(model_index_components(repo), {"transformer", "vae", "mllm"})

  def test_tinyv3_registered(self):
    tinyv3 = DIFFUSERS_PARAM_MAPPING["ming-image-tinyv3"]
    self.assertTrue(issubclass(tinyv3, MING_IMAGE_HF_TO_MAXTEXT))
    self.assertEqual(tinyv3.COMPONENTS["mllm"], "maxtext.m3.models.ming_image.text_encoder_ming_v3.MingTextEncoderV3")
    # Everything but the text encoder is shared with Ming-Image-0.1-Design.
    for component in ("transformer", "vae", "connector", "mlp"):
      self.assertEqual(tinyv3.COMPONENTS[component], MING_IMAGE_HF_TO_MAXTEXT.COMPONENTS[component])
    self.assertEqual(MING_IMAGE_HF_TO_MAXTEXT.MLLM_MODULE, "text_encoder_ming")
    self.assertEqual(tinyv3.MLLM_MODULE, "text_encoder_ming_v3")

  def test_conditioner_config_reads_mllm_and_connector_widths(self):
    """`mlp/config.json` lacks the MLLM / connector widths; they come from the sibling component configs."""
    mlp = {"img_gen_scales": [16], "selected_hidden_states_layers": [6, 14, 24]}
    for mllm, expected in (
        ({"llm_config": {"hidden_size": 2048}}, 2048),  # Design: BailingMoeV2
        ({"text_config": {"hidden_size": 1536}, "mrope_section": [8, 12, 12]}, 1536),  # TinyV3: BailingMoeV3VL
    ):
      with tempfile.TemporaryDirectory() as repo_dir:
        for component, config in (("mllm", mllm), ("connector", {"hidden_size": 1536})):
          os.makedirs(os.path.join(repo_dir, component))
          with open(os.path.join(repo_dir, component, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f)
        out = MING_IMAGE_HF_TO_MAXTEXT.update_component_config("mlp", mlp, repo_dir)
        self.assertEqual((out["llm_hidden_size"], out["connector_hidden_size"]), (expected, 1536))
        self.assertNotIn("llm_hidden_size", mlp)  # The input config is not mutated.
        # Other components pass through unchanged.
        self.assertIs(MING_IMAGE_HF_TO_MAXTEXT.update_component_config("vae", mlp, repo_dir), mlp)

  def test_init_config_keeps_input_channels(self):
    config = model_init_config(AutoencoderKLWan, _VAE_CONFIG)
    self.assertEqual(config["input_channels"], 4)
    model = nnx.eval_shape(lambda: AutoencoderKLWan(**config, rngs=nnx.Rngs(0)))
    self.assertEqual((model.in_channels, model.out_channels), (4, 4))  # `input_channels` aliases both
    self.assertEqual(model.encoder.conv_in.conv.kernel.shape[-2], 4)
    self.assertEqual(model.decoder.conv_out.conv.kernel.shape[-1], 4)

  def test_rgb_default_unchanged(self):
    config = model_init_config(AutoencoderKLWan, {k: v for k, v in _VAE_CONFIG.items() if k != "input_channels"})
    model = nnx.eval_shape(lambda: AutoencoderKLWan(**config, rngs=nnx.Rngs(0)))
    self.assertEqual(model.encoder.conv_in.conv.kernel.shape[-2], 3)
    self.assertEqual(model.decoder.conv_out.conv.kernel.shape[-1], 3)


@unittest.skipIf(torch is None, "needs torch (diffusers reference AutoencoderKLQwenImage)")
class QwenImageVaeParityTest(unittest.TestCase):
  """Converts a tiny diffusers `AutoencoderKLQwenImage` with the checkpoint converter and compares outputs."""

  def test_converted_vae_matches_diffusers(self):
    torch.manual_seed(0)
    hf_config = {k: v for k, v in _VAE_CONFIG.items() if not k.startswith("_")}
    hf_model = diffusers.AutoencoderKLQwenImage(**hf_config).eval()
    with torch.no_grad():  # Norm scales init to ones and biases to zeros: randomize so every mapping is checked.
      for name, param in hf_model.named_parameters():
        if "norm" in name:
          param.copy_(1.0 + 0.1 * torch.randn_like(param))
        elif not param.any():
          param.copy_(0.1 * torch.randn_like(param))
    with tempfile.TemporaryDirectory() as repo_dir:  # laid out like the Ming-Image repo's `vae/` folder
      hf_model.save_pretrained(os.path.join(repo_dir, "vae"))
      state, model_config = convert_diffusers_component(
          repo_dir, "vae", MING_IMAGE_HF_TO_MAXTEXT, scan_layers=False, weights_dtype=np.float32
      )
    self.assertEqual(model_config["input_channels"], 4)
    model = _load_converted(AutoencoderKLWan(**model_config, rngs=nnx.Rngs(0)), state)

    # One RGBA image, as Ming-Image encodes / decodes it: (B, C, T=1, H, W).
    image = np.random.default_rng(0).uniform(-1.0, 1.0, (1, 4, 1, 32, 32)).astype(np.float32)
    with torch.no_grad():
      expected_mean = hf_model.encode(torch.from_numpy(image)).latent_dist.mode()
      expected_image = hf_model.decode(expected_mean).sample.numpy()
    expected_mean = expected_mean.numpy()
    with jax.default_matmul_precision("float32"):
      mean = model.encode(image, AutoencoderKLWanCache(model)).latent_dist.mode()  # (B, F, H, W, z)
      decoded = model.decode(np.transpose(expected_mean, (0, 2, 3, 4, 1)), AutoencoderKLWanCache(model)).sample
    self.assertEqual(decoded.shape[-1], 4)
    np.testing.assert_allclose(np.transpose(np.asarray(mean), (0, 4, 1, 2, 3)), expected_mean, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.transpose(np.asarray(decoded), (0, 4, 1, 2, 3)), expected_image, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
  unittest.main()
