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

"""Tests for diffusers -> MaxText checkpoint conversion of Wan 2.1 and LingBot-World."""

import json
import os
import tempfile
from typing import Any
import unittest
from unittest import mock

import pytest

pytest.importorskip("diffusers")  # maxtext.m3.models.wan needs diffusers (TPU pre-training requirements).

# pylint: disable=wrong-import-position
from absl.testing import absltest
from absl.testing import parameterized
import diffusers
from flax import nnx
from flax.traverse_util import flatten_dict, unflatten_dict
import jax
import jax.numpy as jnp
import numpy as np
from safetensors import numpy as safetensors_numpy
import transformers

from maxtext.checkpoint_conversion import to_maxtext_diffusers
from maxtext.checkpoint_conversion.to_maxtext_diffusers import (
    convert_diffusers_component,
    model_index_components,
    model_init_config,
)
from maxtext.checkpoint_conversion.utils.param_mapping import (
    DIFFUSERS_PARAM_MAPPING,
    LINGBOT_HF_TO_MAXTEXT,
    WAN2_1_HF_TO_MAXTEXT,
)
from maxtext.checkpoint_conversion.utils.utils import validate_and_filter_param_map_keys
from maxtext.m3.configs import config as config_lib
from maxtext.m3.configs import diffusers_config
from maxtext.m3.models.lingbot import transformer_lingbot
from maxtext.m3.models.wan import AutoencoderKLWan, CLIPVisionModel, UMT5EncoderModel, WanModel
from maxtext.m3.models.wan.autoencoder_kl_wan import AutoencoderKLWanCache

try:
  import torch
except ImportError:
  torch = None

try:
  from safetensors import torch as safetensors_torch
except ImportError:
  safetensors_torch = None
# pylint: enable=wrong-import-position

# Tiny configs with the Wan 2.1 diffusers config keys (real model: 40 layers, 40 heads x 128, ...).
_TRANSFORMER_CONFIG: dict[str, Any] = {
    "added_kv_proj_dim": None,
    "attention_head_dim": 8,
    "cross_attn_norm": True,
    "eps": 1e-6,
    "ffn_dim": 32,
    "freq_dim": 16,
    "image_dim": None,
    "in_channels": 4,
    "num_attention_heads": 2,
    "num_layers": 3,
    "out_channels": 4,
    "patch_size": [1, 2, 2],
    "qk_norm": "rms_norm_across_heads",
    "rope_max_seq_len": 64,
    "text_dim": 16,
}
_I2V_CONFIG: dict[str, Any] = dict(_TRANSFORMER_CONFIG, image_dim=8, added_kv_proj_dim=16)
_VAE_CONFIG: dict[str, Any] = {
    "attn_scales": [],
    "base_dim": 8,
    "dim_mult": [1, 2, 4, 4],
    "dropout": 0.0,
    "num_res_blocks": 2,
    "temperal_downsample": [False, True, True],
    "z_dim": 4,
    # z_dim entries each (the 16-entry defaults are Wan 2.1's z_dim).
    "latents_mean": [0.0] * 4,
    "latents_std": [1.0] * 4,
}
_VAE_RESIDUAL_CONFIG: dict[str, Any] = {
    "attn_scales": [],
    "base_dim": 8,
    "decoder_base_dim": 16,
    "dim_mult": [1, 2, 4, 4],
    "dropout": 0.0,
    "in_channels": 12,
    "is_residual": True,
    "num_res_blocks": 2,
    "out_channels": 12,
    "patch_size": 2,
    "scale_factor_spatial": 16,
    "scale_factor_temporal": 4,
    "temperal_downsample": [False, True, True],
    "z_dim": 12,
    "latents_mean": [0.0] * 12,
    "latents_std": [1.0] * 12,
}
# UMT5 text encoder (umt5-xxl: d_model 4096, 24 layers, 64 heads x 64, d_ff 10240).
_TEXT_ENCODER_CONFIG: dict[str, Any] = {
    "d_ff": 24,
    "d_kv": 4,
    "d_model": 16,
    "dense_act_fn": "gelu_new",
    "is_gated_act": True,
    "layer_norm_epsilon": 1e-6,
    "num_heads": 2,
    "num_layers": 3,
    "relative_attention_max_distance": 16,
    "relative_attention_num_buckets": 8,
    "vocab_size": 64,
}
# CLIP vision encoder (ViT-H/14 in Wan 2.1 I2V: hidden_size 1280, 32 layers, 16 heads, image_size 224, patch_size 14).
_IMAGE_ENCODER_CONFIG: dict[str, Any] = {
    "hidden_act": "gelu",
    "hidden_size": 16,
    "image_size": 28,
    "intermediate_size": 32,
    "layer_norm_eps": 1e-5,
    "num_attention_heads": 2,
    "num_channels": 3,
    "num_hidden_layers": 3,
    "patch_size": 14,
    "projection_dim": 12,
}


def _abstract_shapes(component, config, scan_layers):
  """`{flat maxtext key: shape}` of the NNX module for `component`, built abstractly (no weights)."""
  if component == "transformer":
    image_seq_len = 4 if config["image_dim"] else None
    model = nnx.eval_shape(
        lambda: WanModel(**config, rngs=nnx.Rngs(0), scan_layers=scan_layers, image_seq_len=image_seq_len)
    )
  elif component == "text_encoder":
    model = nnx.eval_shape(lambda: UMT5EncoderModel(**config, rngs=nnx.Rngs(0)))
  elif component == "image_encoder":
    model = nnx.eval_shape(lambda: CLIPVisionModel(**config, rngs=nnx.Rngs(0)))
  else:
    model = nnx.eval_shape(lambda: AutoencoderKLWan(**config, rngs=nnx.Rngs(0)))
  params = nnx.state(model, nnx.Param).to_pure_dict()
  return {"-".join(map(str, path)): tuple(leaf.shape) for path, leaf in flatten_dict(params).items()}


def _hf_shape(maxtext_key, target_shape, hook_name):
  """Inverts the hook on shapes: the PyTorch-layout shape the HF tensor would have."""
  if hook_name == "transpose":
    return target_shape[::-1]
  if hook_name == "conv":  # Flax (*spatial, in, out) <- PyTorch (out, in, *spatial)
    return (target_shape[-1], target_shape[-2], *target_shape[:-2])
  if hook_name == "reshape":
    return (*target_shape, 1, 1, 1)
  return target_shape


class Wan21ParamMappingTest(parameterized.TestCase):

  def test_registered(self):
    self.assertIs(DIFFUSERS_PARAM_MAPPING["wan2.1"], WAN2_1_HF_TO_MAXTEXT)
    self.assertIs(DIFFUSERS_PARAM_MAPPING["wan2.2"], WAN2_1_HF_TO_MAXTEXT)
    self.assertEqual(set(WAN2_1_HF_TO_MAXTEXT.COMPONENTS), {"transformer", "vae", "text_encoder", "image_encoder"})

  @parameterized.named_parameters(
      ("transformer_t2v", "transformer", _TRANSFORMER_CONFIG, False),
      ("transformer_t2v_scanned", "transformer", _TRANSFORMER_CONFIG, True),
      ("transformer_i2v", "transformer", _I2V_CONFIG, False),
      ("transformer_i2v_scanned", "transformer", _I2V_CONFIG, True),
      ("vae", "vae", _VAE_CONFIG, False),
      ("vae_residual", "vae", _VAE_RESIDUAL_CONFIG, False),
      ("text_encoder", "text_encoder", _TEXT_ENCODER_CONFIG, False),
      ("image_encoder", "image_encoder", _IMAGE_ENCODER_CONFIG, False),
  )
  def test_mapping_covers_model(self, component, config, scan_layers):
    target = _abstract_shapes(component, config, scan_layers)
    mapping = WAN2_1_HF_TO_MAXTEXT.param_mapping(component, config, scan_layers)
    hooks = WAN2_1_HF_TO_MAXTEXT.hook_fns(component, config, scan_layers)
    # Raises if any model param has no mapping entry.
    keys = validate_and_filter_param_map_keys(mapping.keys(), set(target))
    self.assertLen(keys, len(target))

    hf_keys = []
    for key in keys:
      sources = mapping[key] if isinstance(mapping[key], list) else [mapping[key]]
      shape = target[key][1:] if isinstance(mapping[key], list) else target[key]
      if isinstance(mapping[key], list):
        self.assertLen(sources, config["num_layers"], key)
      hf_keys += sources
      hook = hooks.get(key)
      hook_name = getattr(hook, "__name__", None)
      weight = np.zeros(_hf_shape(key, shape, hook_name), np.float32)
      out = hook(weight, shape) if hook else weight
      self.assertEqual(out.shape, shape, key)
    self.assertLen(set(hf_keys), len(hf_keys), "an HF tensor is mapped twice")

  def test_param_dtype(self):
    dtype = WAN2_1_HF_TO_MAXTEXT.param_dtype
    self.assertEqual(dtype("transformer", "blocks-0-attn1-query-kernel", "bfloat16"), np.dtype("bfloat16"))
    for key in (
        "blocks-0-norm2-layer_norm-scale",
        "blocks-0-adaln_scale_shift_table",
        "condition_embedder-time_proj-kernel",
    ):
      self.assertEqual(dtype("transformer", key, "bfloat16"), np.dtype(np.float32), key)
    self.assertIsNone(dtype("vae", "decoder-conv_in-conv-kernel", "bfloat16"))
    self.assertIsNone(dtype("text_encoder", "blocks-0-attn-query-kernel", "bfloat16"))

  def test_model_init_config_drops_non_init_keys(self):
    hf_config = dict(_TRANSFORMER_CONFIG, _class_name="WanTransformer3DModel", _diffusers_version="0.33.0", foo=1)
    self.assertEqual(model_init_config(WanModel, hf_config), _TRANSFORMER_CONFIG)
    self.assertEqual(model_init_config(AutoencoderKLWan, dict(_VAE_CONFIG, _class_name="AutoencoderKLWan")), _VAE_CONFIG)

  def test_missing_wan_transformer_does_not_fall_back_to_lingbot_expert(self):
    with tempfile.TemporaryDirectory() as repo_dir:
      expert_dir = os.path.join(repo_dir, "high_noise_model")
      os.makedirs(expert_dir)
      with open(os.path.join(expert_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(_TRANSFORMER_CONFIG, f)
      safetensors_numpy.save_file(
          {"decoy": np.ones(1, dtype=np.float32)}, os.path.join(expert_dir, "diffusion_pytorch_model.safetensors")
      )

      with self.assertRaises(FileNotFoundError) as error:
        convert_diffusers_component(
            repo_dir, "transformer", WAN2_1_HF_TO_MAXTEXT, scan_layers=False, weights_dtype=np.float32
        )
      self.assertEqual(error.exception.filename, os.path.join(repo_dir, "transformer", "config.json"))

  def test_model_index_components(self):
    """The converter converts what model_index.json lists, so I2V-only `image_encoder` is skipped for T2V repos."""
    model_indexes = {  # Trimmed from the Hugging Face repos.
        "Wan2.1-I2V-14B-480P": {
            "_class_name": "WanImageToVideoPipeline",
            "image_encoder": ["transformers", "CLIPVisionModelWithProjection"],
            "image_processor": ["transformers", "CLIPImageProcessor"],
            "text_encoder": ["transformers", "UMT5EncoderModel"],
            "transformer": ["diffusers", "WanTransformer3DModel"],
            "vae": ["diffusers", "AutoencoderKLWan"],
        },
        "Wan2.1-T2V-14B": {
            "_class_name": "WanPipeline",
            "text_encoder": ["transformers", "UMT5EncoderModel"],
            "transformer": ["diffusers", "WanTransformer3DModel"],
            "vae": ["diffusers", "AutoencoderKLWan"],
        },
        "Wan2.2-TI2V-5B": {
            "_class_name": "WanPipeline",
            "boundary_ratio": None,
            "expand_timesteps": True,
            "text_encoder": ["transformers", "UMT5EncoderModel"],
            "transformer": ["diffusers", "WanTransformer3DModel"],
            "transformer_2": [None, None],
            "vae": ["diffusers", "AutoencoderKLWan"],
        },
    }
    expected = {
        "Wan2.1-I2V-14B-480P": {"transformer", "vae", "text_encoder", "image_encoder"},
        "Wan2.1-T2V-14B": {"transformer", "vae", "text_encoder"},
        "Wan2.2-TI2V-5B": {"transformer", "vae", "text_encoder"},
    }
    for name, index in model_indexes.items():
      with self.subTest(name), tempfile.TemporaryDirectory() as repo_dir:
        with open(os.path.join(repo_dir, "model_index.json"), "w", encoding="utf-8") as f:
          json.dump(index, f)
        self.assertEqual(model_index_components(repo_dir) & set(WAN2_1_HF_TO_MAXTEXT.COMPONENTS), expected[name])


def _hf_encoder(model_cls, config_cls, config: dict[str, Any]):
  """Constructs the reference encoder with its matching Transformers config class."""
  return model_cls(config_cls.from_dict(config)).eval()


@unittest.skipIf(torch is None, "needs torch (Hugging Face reference UMT5EncoderModel)")
class UMT5ConversionParityTest(unittest.TestCase):
  """Converts a tiny HF `UMT5EncoderModel` with the checkpoint converter and compares the NNX model with it."""

  _HF_CONFIG: dict[str, Any] = {
      "vocab_size": 96,
      "d_model": 32,
      "d_kv": 8,
      "d_ff": 48,
      "num_layers": 3,
      "num_heads": 4,
      "relative_attention_num_buckets": 8,
      "relative_attention_max_distance": 16,
      "feed_forward_proj": "gated-gelu",
      "layer_norm_epsilon": 1e-6,
      "dropout_rate": 0.0,
  }

  def test_converted_text_encoder_matches_hf(self):
    self.assertIsNotNone(torch)
    torch.manual_seed(0)
    hf_model = _hf_encoder(transformers.UMT5EncoderModel, transformers.UMT5Config, self._HF_CONFIG)
    with torch.no_grad():  # Norm scales init to ones: randomize them so the mapping of every param is checked.
      for name, param in hf_model.named_parameters():
        if "layer_norm" in name:
          param.copy_(1.0 + 0.1 * torch.randn_like(param))
    with tempfile.TemporaryDirectory() as repo_dir:  # laid out like a diffusers repo's `text_encoder/` folder
      hf_model.save_pretrained(os.path.join(repo_dir, "text_encoder"))
      state, model_config = convert_diffusers_component(
          repo_dir, "text_encoder", WAN2_1_HF_TO_MAXTEXT, scan_layers=False, weights_dtype=np.float32
      )
    self.assertEqual(model_config["num_layers"], self._HF_CONFIG["num_layers"])
    self.assertTrue(model_config["is_gated_act"])
    self.assertEqual(model_config["dense_act_fn"], "gelu_new")

    # Load the converted tree into the NNX model, as the inference pipeline does.
    model = UMT5EncoderModel(**model_config, precision=jax.lax.Precision.HIGHEST, rngs=nnx.Rngs(0))
    flat = {tuple(int(p) if p.isdigit() else p for p in path): v for path, v in flatten_dict(state).items()}
    params = nnx.state(model, nnx.Param)
    nnx.replace_by_pure_dict(params, unflatten_dict(flat))
    nnx.update(model, params)

    # Length 40 > relative_attention_max_distance exercises the logarithmic buckets; rows are padded differently.
    batch, length = 3, 40
    input_ids = np.random.default_rng(0).integers(2, self._HF_CONFIG["vocab_size"], size=(batch, length))
    mask = (np.arange(length)[None, :] < np.array([length, 17, 1])[:, None]).astype(np.int64)
    input_ids = np.where(mask > 0, input_ids, 0)
    with torch.no_grad():
      expected = hf_model(torch.from_numpy(input_ids), torch.from_numpy(mask)).last_hidden_state.numpy()
    actual = jax.jit(model.__call__)(jnp.asarray(input_ids), jnp.asarray(mask))
    np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-5, rtol=1e-5)


@unittest.skipIf(torch is None, "needs torch (Hugging Face reference CLIPVisionModelWithProjection)")
class CLIPConversionParityTest(unittest.TestCase):
  """Converts a tiny HF `CLIPVisionModelWithProjection` and compares the NNX `CLIPVisionModel` with it."""

  def test_converted_image_encoder_matches_hf(self):
    self.assertIsNotNone(torch)
    torch.manual_seed(0)
    hf_model = _hf_encoder(
        transformers.CLIPVisionModelWithProjection, transformers.CLIPVisionConfig, _IMAGE_ENCODER_CONFIG
    )
    _randomize_torch_params(hf_model)
    with tempfile.TemporaryDirectory() as repo_dir:
      hf_model.save_pretrained(os.path.join(repo_dir, "image_encoder"))
      state, model_config = convert_diffusers_component(
          repo_dir, "image_encoder", WAN2_1_HF_TO_MAXTEXT, scan_layers=False, weights_dtype=np.float32
      )
    self.assertEqual(model_config["num_hidden_layers"], _IMAGE_ENCODER_CONFIG["num_hidden_layers"])

    model = CLIPVisionModel(**model_config, precision=jax.lax.Precision.HIGHEST, rngs=nnx.Rngs(0))
    _load_converted(model, state)

    pixel_values = np.random.default_rng(0).standard_normal(
        (2, 3, _IMAGE_ENCODER_CONFIG["image_size"], _IMAGE_ENCODER_CONFIG["image_size"]), dtype=np.float32
    )
    with torch.no_grad():
      hf_out = hf_model(torch.from_numpy(pixel_values), output_hidden_states=True)
    out = model(jnp.asarray(pixel_values), output_hidden_states=True)
    self.assertIsNotNone(out.hidden_states)
    self.assertIsNotNone(hf_out.hidden_states)
    np.testing.assert_allclose(np.asarray(out.last_hidden_state), hf_out.last_hidden_state.numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(out.image_embeds), hf_out.image_embeds.numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(out.hidden_states[-2]), hf_out.hidden_states[-2].numpy(), atol=1e-5, rtol=1e-5)


def _randomize_torch_params(model):
  """Norm scales init to ones and some biases to zeros: randomize them so the mapping of every param is checked."""
  if torch is None:
    raise RuntimeError("Randomizing reference parameters requires torch")
  with torch.no_grad():
    for name, param in model.named_parameters():
      if "norm" in name:
        param.copy_(1.0 + 0.1 * torch.randn_like(param))
      elif not param.any():
        param.copy_(0.1 * torch.randn_like(param))


def _load_converted(model, state):
  """Loads a converted (string-keyed) tree into an NNX model, as the inference pipeline does."""
  flat = {tuple(int(p) if p.isdigit() else p for p in path): v for path, v in flatten_dict(state).items()}
  params = nnx.state(model, nnx.Param)
  nnx.replace_by_pure_dict(params, unflatten_dict(flat))
  nnx.update(model, params)
  return model


def _diffusers_reference(model_cls, config: dict[str, Any]):
  """Builds an eval-mode reference with nontrivial norms and biases."""
  model = model_cls(**config).eval()
  _randomize_torch_params(model)
  return model


def _convert(hf_model, component):
  with tempfile.TemporaryDirectory() as repo_dir:  # laid out like a diffusers repo's `<component>/` folder
    hf_model.save_pretrained(os.path.join(repo_dir, component))
    return convert_diffusers_component(
        repo_dir, component, WAN2_1_HF_TO_MAXTEXT, scan_layers=False, weights_dtype=np.float32
    )


@unittest.skipIf(torch is None, "needs torch (diffusers reference WanTransformer3DModel / AutoencoderKLWan)")
class DiffusersConversionParityTest(unittest.TestCase):
  """Converts tiny diffusers Wan models with the checkpoint converter and compares the NNX models with them.

  Local check only: CI's cpu-unit environment has no torch, so it skips this class.
  """

  def test_converted_transformer_matches_diffusers(self):
    self.assertIsNotNone(torch)
    torch.manual_seed(0)
    hf_config: dict[str, Any] = dict(_TRANSFORMER_CONFIG, patch_size=tuple(_TRANSFORMER_CONFIG["patch_size"]))
    hf_model = _diffusers_reference(diffusers.WanTransformer3DModel, hf_config)
    state, model_config = _convert(hf_model, "transformer")

    axes = ("data", "fsdp", "context", "tensor")  # `mesh_axes` of wan2.1-t2v-14b.yml; constraints are no-ops on 1 device
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape((1,) * len(axes)), axes)
    rng = np.random.default_rng(0)
    latents = rng.standard_normal((2, _TRANSFORMER_CONFIG["in_channels"], 3, 8, 8), dtype=np.float32)
    timestep = np.array([10.0, 700.0], np.float32)
    text = rng.standard_normal((2, 7, _TRANSFORMER_CONFIG["text_dim"]), dtype=np.float32)
    with jax.set_mesh(mesh), jax.default_matmul_precision("float32"):
      model = WanModel(**model_config, attention="dot_product", rngs=nnx.Rngs(0))  # model_config has scan_layers
      _load_converted(model, state)
      actual = np.asarray(model(jnp.asarray(latents), jnp.asarray(timestep), jnp.asarray(text)))
    with torch.no_grad():
      expected = hf_model(
          torch.from_numpy(latents), torch.from_numpy(timestep), torch.from_numpy(text), return_dict=False
      )[0].numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)

  def test_converted_i2v_transformer_matches_diffusers(self):
    self.assertIsNotNone(torch)
    torch.manual_seed(0)
    hf_config: dict[str, Any] = dict(_I2V_CONFIG, in_channels=12, patch_size=tuple(_I2V_CONFIG["patch_size"]))
    hf_model = _diffusers_reference(diffusers.WanTransformer3DModel, hf_config)
    state, model_config = _convert(hf_model, "transformer")

    axes = ("data", "fsdp", "context", "tensor")
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape((1,) * len(axes)), axes)
    rng = np.random.default_rng(0)
    latents = rng.standard_normal((2, hf_config["in_channels"], 3, 8, 8), dtype=np.float32)
    timestep = np.array([10.0, 700.0], np.float32)
    # diffusers' WanAttnProcessor hardcodes 512 as the text context length when splitting image/text tokens.
    text = rng.standard_normal((2, 512, hf_config["text_dim"]), dtype=np.float32)
    image_embeds = rng.standard_normal((2, 5, hf_config["image_dim"]), dtype=np.float32)
    with torch.no_grad():
      expected = hf_model(
          torch.from_numpy(latents),
          torch.from_numpy(timestep),
          torch.from_numpy(text),
          encoder_hidden_states_image=torch.from_numpy(image_embeds),
          return_dict=False,
      )[0].numpy()
    # 4096: the 5 image tokens stay unpadded. 0: they are zero-padded to the flash alignment (128 / 256) and masked,
    # and the cross-attention must split image from text at the padded length (`transformer_wan.image_tokens_len`).
    for flash_min_seq_length in (4096, 0):
      with self.subTest(flash_min_seq_length=flash_min_seq_length):
        with jax.set_mesh(mesh), jax.default_matmul_precision("float32"):
          model = WanModel(
              **model_config,
              image_seq_len=5,
              attention="dot_product",
              flash_min_seq_length=flash_min_seq_length,
              rngs=nnx.Rngs(0),
          )
          _load_converted(model, state)
          actual = np.asarray(
              model(
                  jnp.asarray(latents),
                  jnp.asarray(timestep),
                  jnp.asarray(text),
                  encoder_hidden_states_image=jnp.asarray(image_embeds),
              )
          )
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)

  def test_converted_vae_matches_diffusers(self):
    self.assertIsNotNone(torch)
    torch.manual_seed(0)
    vae_config: dict[str, Any] = dict(_VAE_CONFIG, num_res_blocks=1)
    hf_model = _diffusers_reference(diffusers.AutoencoderKLWan, vae_config)
    state, model_config = _convert(hf_model, "vae")
    model = _load_converted(AutoencoderKLWan(**model_config, rngs=nnx.Rngs(0)), state)

    video = np.random.default_rng(0).uniform(-1.0, 1.0, (1, 3, 5, 16, 16)).astype(np.float32)  # (B, C, F, H, W)
    with torch.no_grad():
      expected_mean = hf_model.encode(torch.from_numpy(video)).latent_dist.mean
      expected_video = hf_model.decode(expected_mean).sample.numpy()
    expected_mean = expected_mean.numpy()
    with jax.default_matmul_precision("float32"):
      mean = model.encode(jnp.asarray(video), AutoencoderKLWanCache(model)).latent_dist.mode()
      # Decode the reference latents so the decoder is compared on identical inputs.
      latents = jnp.transpose(jnp.asarray(expected_mean), (0, 2, 3, 4, 1))
      decoded = model.decode(latents, AutoencoderKLWanCache(model)).sample
    np.testing.assert_allclose(np.transpose(np.asarray(mean), (0, 4, 1, 2, 3)), expected_mean, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.transpose(np.asarray(decoded), (0, 4, 1, 2, 3)), expected_video, atol=1e-4, rtol=1e-4)

  def test_converted_residual_vae_matches_diffusers(self):
    self.assertIsNotNone(torch)
    torch.manual_seed(0)
    vae_config: dict[str, Any] = dict(_VAE_RESIDUAL_CONFIG, num_res_blocks=1)
    hf_model = _diffusers_reference(diffusers.AutoencoderKLWan, vae_config)
    state, model_config = _convert(hf_model, "vae")
    model = _load_converted(AutoencoderKLWan(**model_config, rngs=nnx.Rngs(0)), state)

    video = np.random.default_rng(0).uniform(-1.0, 1.0, (1, 3, 5, 32, 32)).astype(np.float32)  # (B, C, F, H, W)
    with torch.no_grad():
      expected_mean = hf_model.encode(torch.from_numpy(video)).latent_dist.mean
      expected_video = hf_model.decode(expected_mean).sample.numpy()
    expected_mean = expected_mean.numpy()
    with jax.default_matmul_precision("float32"):
      mean = model.encode(jnp.asarray(video), AutoencoderKLWanCache(model)).latent_dist.mode()
      latents = jnp.transpose(jnp.asarray(expected_mean), (0, 2, 3, 4, 1))
      decoded = model.decode(latents, AutoencoderKLWanCache(model)).sample
    np.testing.assert_allclose(np.transpose(np.asarray(mean), (0, 4, 1, 2, 3)), expected_mean, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.transpose(np.asarray(decoded), (0, 4, 1, 2, 3)), expected_video, atol=1e-4, rtol=1e-4)


def _lingbot_abstract_shapes(component, config, scan_layers, model_cls=None):
  """Returns the expected parameter shapes without allocating checkpoint weights."""
  if component in ("transformer", "transformer_2") and model_cls is not None:
    cfg = dict(config, patch_size=tuple(config["patch_size"]))
    model = nnx.eval_shape(lambda: model_cls(**cfg, rngs=nnx.Rngs(0), scan_layers=scan_layers))
    params = nnx.state(model, nnx.Param).to_pure_dict()
    return {"-".join(map(str, path)): tuple(leaf.shape) for path, leaf in flatten_dict(params).items()}
  return _abstract_shapes(component, config, scan_layers)


# -----------------------------------------------------------------------------
# LingBot-World (`LINGBOT_HF_TO_MAXTEXT`) Param Mapping & Streaming Conversion Tests
# -----------------------------------------------------------------------------

_LINGBOT_MINI_CONFIG: dict[str, Any] = {
    "model_type": "i2v",
    "control_type": "cam",
    "patch_size": [1, 2, 2],
    "text_len": 16,
    "in_dim": 36,
    "dim": 64,
    "ffn_dim": 128,
    "freq_dim": 32,
    "text_dim": 32,
    "out_dim": 16,
    "num_heads": 4,
    "num_layers": 3,
    "local_attn_size": -1,
    "sink_size": 0,
    "qk_norm": True,
    "cross_attn_norm": True,
    "eps": 1e-6,
    "rope_max_seq_len": 128,
}
_LINGBOT_ACT_CONFIG: dict[str, Any] = dict(_LINGBOT_MINI_CONFIG, control_type="act")
_LINGBOT_14B_CONFIG: dict[str, Any] = {
    "model_type": "i2v",
    "control_type": "cam",
    "patch_size": [1, 2, 2],
    "text_len": 512,
    "in_dim": 36,
    "dim": 5120,
    "ffn_dim": 13824,
    "freq_dim": 256,
    "text_dim": 4096,
    "out_dim": 16,
    "num_heads": 40,
    "num_layers": 40,
    "local_attn_size": -1,
    "sink_size": 0,
    "qk_norm": True,
    "cross_attn_norm": True,
    "eps": 1e-6,
    "rope_max_seq_len": 1024,
}


def _write_synthetic_lingbot_safetensors(
    out_dir: str,
    *,
    seed: int = 77,
    num_shards: int = 2,
    use_bf16: bool = False,
    drop_cam_weight: bool = False,
    bad_cam_in_features: int | None = None,
) -> None:
  """Writes a tiny LingBot transformer config and optionally sharded HF weights."""
  if torch is None or safetensors_torch is None:
    raise RuntimeError("Writing synthetic checkpoints requires torch and safetensors.torch")
  os.makedirs(out_dir, exist_ok=True)
  target_unscan = _lingbot_abstract_shapes(
      "transformer", _LINGBOT_MINI_CONFIG, scan_layers=False, model_cls=transformer_lingbot.LingBotModel
  )
  mapping_unscan = LINGBOT_HF_TO_MAXTEXT.param_mapping("transformer", _LINGBOT_MINI_CONFIG, scan_layers=False)
  hooks_unscan = LINGBOT_HF_TO_MAXTEXT.hook_fns("transformer", _LINGBOT_MINI_CONFIG, scan_layers=False)
  rng = np.random.default_rng(seed)
  hf_tensors = {}
  for mt_key, mt_shape in target_unscan.items():
    hf_key = mapping_unscan[mt_key]
    if drop_cam_weight and hf_key == "patch_embedding_wancamctrl.weight":
      continue
    hook_name = getattr(hooks_unscan.get(mt_key), "__name__", None)
    shape = _hf_shape(mt_key, mt_shape, hook_name)
    if bad_cam_in_features is not None and hf_key == "patch_embedding_wancamctrl.weight":
      shape = (shape[0], bad_cam_in_features)
    t = torch.from_numpy(rng.standard_normal(shape, dtype=np.float32))
    hf_tensors[hf_key] = t.to(torch.bfloat16) if use_bf16 else t

  hf_cfg = {
      "_class_name": "WanModel",
      "dim": 64,
      "eps": 1e-6,
      "ffn_dim": 128,
      "freq_dim": 32,
      "in_dim": 36,
      "model_type": "i2v",
      "num_heads": 4,
      "num_layers": 3,
      "out_dim": 16,
      "text_len": 16,
      "text_dim": 32,
  }
  with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
    json.dump(hf_cfg, f)

  if num_shards == 1:
    safetensors_torch.save_file(hf_tensors, os.path.join(out_dir, "diffusion_pytorch_model.safetensors"))
    return

  all_k = list(hf_tensors.keys())
  wmap = {}
  for s_idx in range(num_shards):
    sname = f"diffusion_pytorch_model-{s_idx + 1:05d}-of-{num_shards:05d}.safetensors"
    part = {k: hf_tensors[k] for k in all_k[s_idx::num_shards]}
    safetensors_torch.save_file(part, os.path.join(out_dir, sname))
    for k in part:
      wmap[k] = sname
  idx_path = os.path.join(out_dir, "diffusion_pytorch_model.safetensors.index.json")
  with open(idx_path, "w", encoding="utf-8") as f:
    json.dump({"metadata": {}, "weight_map": wmap}, f)


def _write_synthetic_wan_safetensors_aux(repo_dir: str, seed: int = 88) -> None:
  """Writes synthetic diffusers-layout `vae/` and `text_encoder/` `.safetensors` subdirectories."""
  if torch is None or safetensors_torch is None:
    raise RuntimeError("Writing synthetic checkpoints requires torch and safetensors.torch")
  rng = np.random.default_rng(seed)
  for comp, cfg, fname in (
      ("vae", _VAE_CONFIG, "diffusion_pytorch_model.safetensors"),
      ("text_encoder", _TEXT_ENCODER_CONFIG, "model.safetensors"),
  ):
    sub_dir = os.path.join(repo_dir, comp)
    os.makedirs(sub_dir, exist_ok=True)
    with open(os.path.join(sub_dir, "config.json"), "w", encoding="utf-8") as f:
      json.dump(cfg, f)
    shapes = _abstract_shapes(comp, cfg, scan_layers=False)
    mapping = LINGBOT_HF_TO_MAXTEXT.param_mapping(comp, cfg, scan_layers=False)
    hooks = LINGBOT_HF_TO_MAXTEXT.hook_fns(comp, cfg, scan_layers=False)
    hf_tensors = {}
    for mt_key, mt_shape in shapes.items():
      hf_key = mapping[mt_key]
      hook_name = getattr(hooks.get(mt_key), "__name__", None)
      shape = _hf_shape(mt_key, mt_shape, hook_name)
      hf_tensors[hf_key] = torch.from_numpy(rng.standard_normal(shape, dtype=np.float32))
    safetensors_torch.save_file(hf_tensors, os.path.join(sub_dir, fname))


def _lingbot_conversion_config(model_name: str, repo_dir: str) -> diffusers_config.DiffusionConfig:
  """Configures conversion of a local synthetic checkpoint."""
  return diffusers_config.DiffusionConfig(
      pipeline=diffusers_config.DiffusionPipelineConfig(model_name=model_name, pretrained_model_name_or_path=repo_dir),
      transformer=diffusers_config.DiffusionTransformerConfig(weights_dtype="float32", scan_layers=True),
  )


class LingBotParamMappingTest(parameterized.TestCase):
  """Verifies `LINGBOT_HF_TO_MAXTEXT` registration, 1421-key coverage, hooks, and conversion entrypoints."""

  def test_registered_in_diffusers_param_mapping(self):
    self.assertIs(DIFFUSERS_PARAM_MAPPING["lingbot-world-fast"], LINGBOT_HF_TO_MAXTEXT)
    self.assertIs(DIFFUSERS_PARAM_MAPPING["lingbot-world-base-cam"], LINGBOT_HF_TO_MAXTEXT)
    comps = set(LINGBOT_HF_TO_MAXTEXT.COMPONENTS)
    self.assertTrue({"transformer", "vae", "text_encoder"}.issubset(comps))

  def test_lingbot_wancamctrl_transpose_hook_and_conv_rank_validation(self):
    for scan_layers in (False, True):
      hooks = LINGBOT_HF_TO_MAXTEXT.hook_fns("transformer", _LINGBOT_MINI_CONFIG, scan_layers)
      self.assertEqual(hooks["patch_embedding_wancamctrl-kernel"].__name__, "transpose")
      self.assertEqual(hooks["patch_embedding-kernel"].__name__, "conv")

    conv_hook = LINGBOT_HF_TO_MAXTEXT.hook_fns("transformer", _LINGBOT_MINI_CONFIG, False)["patch_embedding-kernel"]
    with self.assertRaises(ValueError):
      conv_hook(np.zeros((4, 4), dtype=np.float32), (4, 4))
    with self.assertRaises(ValueError):
      conv_hook(np.zeros((4,), dtype=np.float32), (4,))

  @parameterized.named_parameters(
      ("lingbot_cam_unscanned", "transformer", _LINGBOT_MINI_CONFIG, transformer_lingbot.LingBotModel, False),
      ("lingbot_cam_scanned", "transformer", _LINGBOT_MINI_CONFIG, transformer_lingbot.LingBotModel, True),
      ("lingbot_act_scanned", "transformer", _LINGBOT_ACT_CONFIG, transformer_lingbot.LingBotModel, True),
      ("lingbot_tf2_unscanned", "transformer_2", _LINGBOT_MINI_CONFIG, transformer_lingbot.LingBotModel, False),
      ("lingbot_tf2_scanned", "transformer_2", _LINGBOT_MINI_CONFIG, transformer_lingbot.LingBotModel, True),
      ("lingbot_vae", "vae", _VAE_CONFIG, AutoencoderKLWan, False),
      ("lingbot_text_encoder", "text_encoder", _TEXT_ENCODER_CONFIG, UMT5EncoderModel, False),
  )
  def test_lingbot_transformer_mapping_covers_model(self, component, config, model_cls, scan_layers):
    target = _lingbot_abstract_shapes(component, config, scan_layers, model_cls=model_cls)
    mapping = LINGBOT_HF_TO_MAXTEXT.param_mapping(component, config, scan_layers)
    hooks = LINGBOT_HF_TO_MAXTEXT.hook_fns(component, config, scan_layers)
    keys = validate_and_filter_param_map_keys(mapping.keys(), set(target))
    self.assertLen(keys, len(target))

    hf_keys = []
    for key in keys:
      sources = mapping[key] if isinstance(mapping[key], list) else [mapping[key]]
      shape = target[key][1:] if isinstance(mapping[key], list) else target[key]
      if isinstance(mapping[key], list):
        self.assertLen(sources, config["num_layers"], key)
      hf_keys.extend(sources)
      hook = hooks.get(key)
      hook_name = getattr(hook, "__name__", None)
      weight = np.zeros(_hf_shape(key, shape, hook_name), np.float32)
      out = hook(weight, shape) if hook else weight
      self.assertEqual(out.shape, shape, key)

    self.assertLen(set(hf_keys), len(hf_keys), "Duplicate HF key in LINGBOT_HF_TO_MAXTEXT")
    if component in ("transformer", "transformer_2"):
      self.assertLen(hf_keys, 21 + 35 * config["num_layers"])

  def test_lingbot_14b_full_1421_keys_and_fp32_param_dtypes(self):
    target_14b = _lingbot_abstract_shapes(
        "transformer", _LINGBOT_14B_CONFIG, scan_layers=True, model_cls=transformer_lingbot.LingBotModel
    )
    mapping_14b = LINGBOT_HF_TO_MAXTEXT.param_mapping("transformer", _LINGBOT_14B_CONFIG, scan_layers=True)
    keys = validate_and_filter_param_map_keys(mapping_14b.keys(), set(target_14b))
    self.assertLen(keys, len(target_14b))
    all_hf_keys = []
    for k in keys:
      val = mapping_14b[k]
      all_hf_keys.extend(val if isinstance(val, list) else [val])
    self.assertLen(all_hf_keys, 1421)
    self.assertLen(set(all_hf_keys), 1421)

    dtype_fn = LINGBOT_HF_TO_MAXTEXT.param_dtype
    for bf16_key in (
        "patch_embedding-kernel",
        "patch_embedding_wancamctrl-kernel",
        "c2ws_hidden_states_layer1-kernel",
        "blocks-self_attn-q-kernel",
        "blocks-cross_attn-k-kernel",
        "blocks-ffn-act_fn-proj-kernel",
        "blocks-ffn-proj_out-kernel",
        "condition_embedder-text_embedder-linear_1-kernel",
        "blocks-cam_scale_layer-kernel",
    ):
      self.assertEqual(dtype_fn("transformer", bf16_key, "bfloat16"), np.dtype(jnp.bfloat16), bf16_key)

    for fp32_key in (
        "condition_embedder-time_embedder-linear_1-kernel",
        "condition_embedder-time_embedder-linear_2-bias",
        "condition_embedder-time_proj-kernel",
        "blocks-self_attn-norm_q-scale",
        "blocks-norm3-layer_norm-scale",
        "blocks-norm3-layer_norm-bias",
        "blocks-modulation",
        "head-modulation",
        "head-head-kernel",
        "head-head-bias",
    ):
      self.assertEqual(dtype_fn("transformer", fp32_key, "bfloat16"), np.dtype(np.float32), fp32_key)

  @unittest.skipIf(torch is None, "needs torch")
  def test_convert_diffusers_component_root_sharded_and_scan_vs_unscan_parity(self):
    """Tests `convert_diffusers_component` on root-level sharded safetensors (`lingbot-world-fast` layout)."""
    with tempfile.TemporaryDirectory() as repo_dir:
      _write_synthetic_lingbot_safetensors(repo_dir, seed=77, num_shards=2)
      state_scan, cfg_scan = convert_diffusers_component(
          repo_dir,
          "transformer",
          LINGBOT_HF_TO_MAXTEXT,
          scan_layers=True,
          weights_dtype=jnp.float32,
      )
      state_unscan, cfg_unscan = convert_diffusers_component(
          repo_dir,
          "transformer",
          LINGBOT_HF_TO_MAXTEXT,
          scan_layers=False,
          weights_dtype=jnp.float32,
      )

    self.assertTrue(cfg_scan["scan_layers"])
    self.assertFalse(cfg_unscan["scan_layers"])
    dit_init: dict[str, Any] = {
        **_LINGBOT_MINI_CONFIG,
        "dtype": jnp.float32,
        "weights_dtype": jnp.float32,
        "precision": jax.lax.Precision.HIGHEST,
    }
    model_scan = _load_converted(
        transformer_lingbot.LingBotModel(**dit_init, scan_layers=True, rngs=nnx.Rngs(0)),
        state_scan,
    )
    model_unscan = _load_converted(
        transformer_lingbot.LingBotModel(**dit_init, scan_layers=False, rngs=nnx.Rngs(1)),
        state_unscan,
    )
    rng = np.random.default_rng(820)
    x_in = jnp.asarray(rng.standard_normal((1, 16, 2, 4, 4), dtype=np.float32))
    cond_in = jnp.asarray(rng.standard_normal((1, 20, 2, 4, 4), dtype=np.float32))
    cam_in = jnp.asarray(rng.standard_normal((1, 384, 2, 4, 4), dtype=np.float32))
    txt_in = jnp.asarray(rng.standard_normal((1, 6, _LINGBOT_MINI_CONFIG["text_dim"]), dtype=np.float32))
    t_in = jnp.array([947.0], dtype=jnp.float32)
    out_scan = np.asarray(model_scan(x_in, t_in, txt_in, condition=cond_in, c2ws_plucker_emb=cam_in))
    out_unscan = np.asarray(model_unscan(x_in, t_in, txt_in, condition=cond_in, c2ws_plucker_emb=cam_in))
    np.testing.assert_allclose(out_scan, out_unscan, atol=1e-5, rtol=1e-5)

  @unittest.skipIf(torch is None, "needs torch")
  def test_missing_or_invalid_wancamctrl_weight_raises_strict_errors(self):
    with tempfile.TemporaryDirectory() as root_dir:
      missing_dir = os.path.join(root_dir, "missing_cam")
      _write_synthetic_lingbot_safetensors(missing_dir, seed=78, num_shards=1, drop_cam_weight=True)
      with self.assertRaises(KeyError):
        convert_diffusers_component(
            missing_dir,
            "transformer",
            LINGBOT_HF_TO_MAXTEXT,
            scan_layers=True,
            weights_dtype="float32",
        )

      bad_ch_dir = os.path.join(root_dir, "bad_cam_ch")
      _write_synthetic_lingbot_safetensors(bad_ch_dir, seed=79, num_shards=1, bad_cam_in_features=512)
      with self.assertRaises(ValueError):
        convert_diffusers_component(
            bad_ch_dir,
            "transformer",
            LINGBOT_HF_TO_MAXTEXT,
            scan_layers=True,
            weights_dtype="float32",
        )

  @unittest.skipIf(torch is None, "needs torch")
  def test_pure_jax_safetensors_conversion_with_torch_none(self):
    with tempfile.TemporaryDirectory() as repo_dir:
      _write_synthetic_lingbot_safetensors(repo_dir, seed=81, num_shards=2, use_bf16=True)
      expected_state, expected_cfg = convert_diffusers_component(
          repo_dir,
          "transformer",
          LINGBOT_HF_TO_MAXTEXT,
          scan_layers=True,
          weights_dtype=jnp.bfloat16,
      )

      with mock.patch.object(to_maxtext_diffusers, "torch", None):
        diff_state, diff_cfg = convert_diffusers_component(
            repo_dir,
            "transformer",
            LINGBOT_HF_TO_MAXTEXT,
            scan_layers=True,
            weights_dtype=jnp.bfloat16,
        )

    self.assertEqual(diff_cfg, expected_cfg)
    self.assertEqual(diff_cfg["control_type"], "cam")
    flat_exp = {"-".join(map(str, p)): v for p, v in flatten_dict(expected_state).items()}
    flat_df = {"-".join(map(str, p)): v for p, v in flatten_dict(diff_state).items()}
    self.assertEqual(set(flat_df.keys()), set(flat_exp.keys()))
    for k in flat_exp:
      np.testing.assert_array_equal(np.asarray(flat_df[k], np.float32), np.asarray(flat_exp[k], np.float32), err_msg=k)

  def test_registered_transformer_path_resolves_to_lingbot_model(self):
    cls_path = LINGBOT_HF_TO_MAXTEXT.COMPONENTS["transformer"]
    self.assertIs(config_lib.import_maxtext_class(cls_path), transformer_lingbot.LingBotModel)

  @unittest.skipIf(torch is None, "needs torch")
  def test_to_maxtext_diffusers_single_and_dual_expert_safetensors(self):
    with tempfile.TemporaryDirectory() as root_dir:
      single_dir = os.path.join(root_dir, "lingbot_single")
      _write_synthetic_lingbot_safetensors(single_dir, seed=85, num_shards=1)
      _write_synthetic_wan_safetensors_aux(single_dir, seed=84)
      cfg_single = _lingbot_conversion_config("lingbot-world-fast", single_dir)
      states_single = to_maxtext_diffusers.convert_diffusers_states(cfg_single)
      self.assertIn("transformer_state", states_single)
      self.assertIn("vae_state", states_single)
      self.assertIn("text_encoder_state", states_single)
      self.assertNotIn("transformer_2_state", states_single)

      orbax_single = os.path.join(root_dir, "orbax_single")
      to_maxtext_diffusers.convert_diffusers_checkpoint(cfg_single, orbax_single)
      restored_single = to_maxtext_diffusers.restore_diffusers_checkpoint(orbax_single)
      self.assertIsNotNone(restored_single)
      self.assertIn("transformer_state", restored_single)
      self.assertIn("vae_state", restored_single)
      self.assertIn("text_encoder_state", restored_single)
      self.assertNotIn("transformer_2_state", restored_single)

      low_only_dir = os.path.join(root_dir, "lingbot_low_sub")
      _write_synthetic_lingbot_safetensors(os.path.join(low_only_dir, "low_noise_model"), seed=88, num_shards=1)
      _write_synthetic_wan_safetensors_aux(low_only_dir, seed=84)
      cfg_low_sub = _lingbot_conversion_config("lingbot-world-fast", low_only_dir)
      states_low_sub = to_maxtext_diffusers.convert_diffusers_states(cfg_low_sub)
      self.assertIn("transformer_state", states_low_sub)
      self.assertNotIn("transformer_2_state", states_low_sub)

      dual_dir = os.path.join(root_dir, "lingbot_dual")
      low_sub_dir = os.path.join(dual_dir, "low_noise_model")
      high_sub_dir = os.path.join(dual_dir, "high_noise_model")
      _write_synthetic_lingbot_safetensors(low_sub_dir, seed=86, num_shards=1)
      _write_synthetic_lingbot_safetensors(high_sub_dir, seed=87, num_shards=1)
      _write_synthetic_wan_safetensors_aux(dual_dir, seed=84)
      low_ref, _ = convert_diffusers_component(
          low_sub_dir, "transformer", LINGBOT_HF_TO_MAXTEXT, scan_layers=True, weights_dtype=np.float32
      )
      high_ref, _ = convert_diffusers_component(
          high_sub_dir, "transformer", LINGBOT_HF_TO_MAXTEXT, scan_layers=True, weights_dtype=np.float32
      )

      cfg_dual = _lingbot_conversion_config("lingbot-world-base-cam", dual_dir)
      states_dual = to_maxtext_diffusers.convert_diffusers_states(cfg_dual)
      self.assertIn("transformer_state", states_dual)
      self.assertIn("transformer_2_state", states_dual)
      self.assertIn("vae_state", states_dual)
      self.assertIn("text_encoder_state", states_dual)

      # Dual-expert convention: `transformer_state` <- `high_noise_model/`, `transformer_2_state` <- `low_noise_model/`.
      tf_head = np.asarray(states_dual["transformer_state"]["head"]["modulation"], dtype=np.float32)
      tf2_head = np.asarray(states_dual["transformer_2_state"]["head"]["modulation"], dtype=np.float32)
      np.testing.assert_array_equal(tf_head, np.asarray(high_ref["head"]["modulation"], dtype=np.float32))
      np.testing.assert_array_equal(tf2_head, np.asarray(low_ref["head"]["modulation"], dtype=np.float32))
      self.assertGreater(float(np.max(np.abs(tf_head - tf2_head))), 1e-3)

      orbax_dual = os.path.join(root_dir, "orbax_dual")
      to_maxtext_diffusers.convert_diffusers_checkpoint(cfg_dual, orbax_dual)
      restored_dual = to_maxtext_diffusers.restore_diffusers_checkpoint(orbax_dual)
      self.assertIsNotNone(restored_dual)
      self.assertIn("transformer_state", restored_dual)
      self.assertIn("transformer_2_state", restored_dual)
      np.testing.assert_array_equal(
          np.asarray(restored_dual["transformer_state"]["head"]["modulation"], dtype=np.float32),
          np.asarray(high_ref["head"]["modulation"], dtype=np.float32),
      )
      np.testing.assert_array_equal(
          np.asarray(restored_dual["transformer_2_state"]["head"]["modulation"], dtype=np.float32),
          np.asarray(low_ref["head"]["modulation"], dtype=np.float32),
      )


if __name__ == "__main__":
  absltest.main()
