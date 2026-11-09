# Copyright 2027 Google LLC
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

"""Tests for converting a native LingBot-World-Fast checkpoint to MaxText."""

import json
import os
import tempfile
from typing import Any

import pytest

pytest.importorskip("diffusers")
pytest.importorskip("torch")  # The shared safetensors reader uses the PyTorch backend.

# pylint: disable=wrong-import-position
from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.traverse_util import flatten_dict, unflatten_dict
import jax
import jax.numpy as jnp
import numpy as np
from safetensors import numpy as safetensors_numpy

from maxtext.checkpoint_conversion import to_maxtext_diffusers
from maxtext.checkpoint_conversion.utils.param_mapping import DIFFUSERS_PARAM_MAPPING, LINGBOT_HF_TO_MAXTEXT
from maxtext.m3.configs import config as config_lib
from maxtext.m3.models.lingbot import transformer_lingbot
from maxtext.m3.models.wan.autoencoder_kl_wan import AutoencoderKLWan
from maxtext.m3.models.wan.text_encoder_wan import UMT5EncoderModel
# pylint: enable=wrong-import-position

_CONFIG_PATH = os.path.join(os.path.dirname(transformer_lingbot.__file__), "configs", "lingbot-world-fast.yml")
_CAMERA_WEIGHT = "patch_embedding_wancamctrl.weight"
_TRANSFORMER_CONFIG: dict[str, Any] = {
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
_VAE_CONFIG: dict[str, Any] = {
    "attn_scales": [],
    "base_dim": 8,
    "dim_mult": [1, 2, 4, 4],
    "dropout": 0.0,
    "num_res_blocks": 1,
    "temperal_downsample": [False, True, True],
    "z_dim": 16,
}
_TEXT_ENCODER_CONFIG: dict[str, Any] = {
    "d_ff": 48,
    "d_kv": 16,
    "d_model": 32,
    "dense_act_fn": "gelu_new",
    "is_gated_act": True,
    "layer_norm_epsilon": 1e-6,
    "num_heads": 2,
    "num_layers": 1,
    "relative_attention_max_distance": 16,
    "relative_attention_num_buckets": 8,
    "vocab_size": 64,
}


def _synthetic_weights(component: str, model_cls, config: dict[str, Any]) -> dict[str, np.ndarray]:
  """Generates small PyTorch-layout weights from abstract, unscanned NNX parameters."""
  kwargs = {**config, "scan_layers": False} if component == "transformer" else config
  model = nnx.eval_shape(lambda: model_cls(**kwargs, rngs=nnx.Rngs(0)))
  params = nnx.state(model, nnx.Param).to_pure_dict()
  mapping = LINGBOT_HF_TO_MAXTEXT.param_mapping(component, config, scan_layers=False)
  rng = np.random.default_rng(77)
  weights = {}
  for path, param in flatten_dict(params).items():
    shape = param.shape
    if path[-1] == "kernel":  # Linear or convolution: (spatial..., in, out) -> (out, in, spatial...).
      shape = (shape[-1], shape[-2], *shape[:-2])
    elif path[-1] == "gamma":  # Wan VAE RMSNorm broadcasts over the spatial dimensions.
      shape = (*shape, 1, 1, 1)
    key = mapping["-".join(map(str, path))]
    if key in weights:
      raise AssertionError(f"Duplicate source parameter: {key}")
    weights[key] = rng.standard_normal(shape, dtype=np.float32)
  return weights


def _write_transformer(repo_dir: str, weights: dict[str, np.ndarray]) -> None:
  """Writes Fast's root config and two model shards with their HF index."""
  # The native config omits both values; conversion must fill them from the YAML transformer section.
  config = {k: v for k, v in _TRANSFORMER_CONFIG.items() if k not in ("control_type", "text_dim")}
  with open(os.path.join(repo_dir, "config.json"), "w", encoding="utf-8") as f:
    json.dump(config, f)
  weight_map = {}
  for i in range(2):
    filename = f"model-{i + 1:05d}-of-00002.safetensors"
    shard = dict(list(weights.items())[i::2])
    safetensors_numpy.save_file(shard, os.path.join(repo_dir, filename))
    weight_map.update(dict.fromkeys(shard, filename))
  with open(os.path.join(repo_dir, "diffusion_pytorch_model.safetensors.index.json"), "w", encoding="utf-8") as f:
    json.dump({"metadata": {}, "weight_map": weight_map}, f)


def _write_auxiliary(repo_dir: str, component: str) -> None:
  """Stages one diffusers-format Wan component alongside the native Fast transformer."""
  if component == "vae":
    config, model_cls, filename = _VAE_CONFIG, AutoencoderKLWan, "diffusion_pytorch_model.safetensors"
  else:
    config, model_cls, filename = _TEXT_ENCODER_CONFIG, UMT5EncoderModel, "model.safetensors"
  subdir = os.path.join(repo_dir, component)
  os.makedirs(subdir)
  with open(os.path.join(subdir, "config.json"), "w", encoding="utf-8") as f:
    json.dump(config, f)
  safetensors_numpy.save_file(_synthetic_weights(component, model_cls, config), os.path.join(subdir, filename))


def _fast_config(repo_dir: str):
  """Uses the real Fast YAML with a small test text encoder."""
  return config_lib.initialize(
      [
          "prog",
          _CONFIG_PATH,
          "run_name=test",
          f"pipeline.pretrained_model_name_or_path={repo_dir}",
          "transformer.text_dim=32",
      ],
      unittest=True,
  )


def _convert_transformer(repo_dir: str, scan_layers: bool):
  """Converts only the root transformer, with defaults normally supplied by the YAML."""
  layout = LINGBOT_HF_TO_MAXTEXT.NATIVE_COMPONENT_LAYOUT["transformer"]
  return to_maxtext_diffusers.convert_diffusers_component(
      repo_dir,
      "transformer",
      LINGBOT_HF_TO_MAXTEXT,
      scan_layers=scan_layers,
      weights_dtype=jnp.float32,
      layout={**layout, "default_config": {"text_dim": 32, "control_type": "cam"}},
  )


def _load_model(state, config):
  """Loads string-keyed checkpoint paths into an NNX model with integer layer indices."""
  init_kwargs: dict[str, Any] = {
      **config,
      "dtype": jnp.float32,
      "weights_dtype": jnp.float32,
      "precision": jax.lax.Precision.HIGHEST,
  }
  model = nnx.jit(lambda: transformer_lingbot.LingBotModel(**init_kwargs, rngs=nnx.Rngs(0)))()
  flat = {tuple(int(p) if p.isdigit() else p for p in path): v for path, v in flatten_dict(state).items()}
  params = nnx.state(model, nnx.Param)
  nnx.replace_by_pure_dict(params, unflatten_dict(flat))
  nnx.update(model, params)
  return model


class LingBotConversionTest(parameterized.TestCase):
  """Exercises native Fast checkpoint conversion and restoration without downloading weights."""

  def test_registered_fast_transformer(self):
    self.assertIs(DIFFUSERS_PARAM_MAPPING["lingbot-world-fast"], LINGBOT_HF_TO_MAXTEXT)
    self.assertNotIn("lingbot-world-base-cam", DIFFUSERS_PARAM_MAPPING)
    cls_path = LINGBOT_HF_TO_MAXTEXT.COMPONENTS["transformer"]
    self.assertIs(config_lib.import_maxtext_class(cls_path), transformer_lingbot.LingBotModel)

  def test_scanned_and_unscanned_conversions_agree(self):
    with tempfile.TemporaryDirectory() as repo_dir:
      weights = _synthetic_weights("transformer", transformer_lingbot.LingBotModel, _TRANSFORMER_CONFIG)
      _write_transformer(repo_dir, weights)
      state_scan, cfg_scan = _convert_transformer(repo_dir, scan_layers=True)
      state_unscan, cfg_unscan = _convert_transformer(repo_dir, scan_layers=False)

    self.assertTrue(cfg_scan["scan_layers"])
    self.assertFalse(cfg_unscan["scan_layers"])
    model_scan = _load_model(state_scan, cfg_scan)
    model_unscan = _load_model(state_unscan, cfg_unscan)
    rng = np.random.default_rng(820)
    x_in = jnp.asarray(rng.standard_normal((1, 16, 2, 4, 4), dtype=np.float32))
    cond_in = jnp.asarray(rng.standard_normal((1, 20, 2, 4, 4), dtype=np.float32))
    cam_in = jnp.asarray(rng.standard_normal((1, 384, 2, 4, 4), dtype=np.float32))
    txt_in = jnp.asarray(rng.standard_normal((1, 6, _TRANSFORMER_CONFIG["text_dim"]), dtype=np.float32))
    t_in = jnp.array([947.0], dtype=jnp.float32)
    out_scan = np.asarray(model_scan(x_in, t_in, txt_in, condition=cond_in, c2ws_plucker_emb=cam_in))
    out_unscan = np.asarray(model_unscan(x_in, t_in, txt_in, condition=cond_in, c2ws_plucker_emb=cam_in))
    self.assertTrue(np.isfinite(out_scan).all())
    self.assertGreater(float(np.std(out_scan)), 0.0)
    np.testing.assert_allclose(out_scan, out_unscan, atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(
      ("missing", None, KeyError, r"patch_embedding_wancamctrl\.weight"),
      ("wrong_width", 512, ValueError, "Shape mismatch for patch_embedding_wancamctrl-kernel"),
  )
  def test_invalid_camera_stem(self, width, error_type, message):
    weights = _synthetic_weights("transformer", transformer_lingbot.LingBotModel, _TRANSFORMER_CONFIG)
    if width is None:
      del weights[_CAMERA_WEIGHT]
    else:
      weights[_CAMERA_WEIGHT] = np.zeros((_TRANSFORMER_CONFIG["dim"], width), dtype=np.float32)
    with tempfile.TemporaryDirectory() as repo_dir:
      _write_transformer(repo_dir, weights)
      with self.assertRaisesRegex(error_type, message):
        _convert_transformer(repo_dir, scan_layers=True)

  @parameterized.parameters(("vae", "text_encoder"), ("text_encoder", "vae"))
  def test_missing_staged_component(self, present, missing):
    with tempfile.TemporaryDirectory() as repo_dir:
      weights = _synthetic_weights("transformer", transformer_lingbot.LingBotModel, _TRANSFORMER_CONFIG)
      _write_transformer(repo_dir, weights)
      _write_auxiliary(repo_dir, present)
      config = _fast_config(repo_dir)
      with self.assertRaisesRegex(FileNotFoundError, missing):
        to_maxtext_diffusers.convert_diffusers_states(config)

  def test_bfloat16_fast_checkpoint_round_trip(self):
    with tempfile.TemporaryDirectory() as repo_dir:
      weights = _synthetic_weights("transformer", transformer_lingbot.LingBotModel, _TRANSFORMER_CONFIG)
      # A non-symmetric, signed matrix checks both the BF16 read and the PyTorch -> NNX transpose.
      camera = np.linspace(-2.5, 1.75, 64 * 1536, dtype=np.float32).reshape((64, 1536)).astype(jnp.bfloat16)
      weights = {k: v.astype(jnp.bfloat16) for k, v in weights.items()}
      weights[_CAMERA_WEIGHT] = camera
      _write_transformer(repo_dir, weights)
      _write_auxiliary(repo_dir, "vae")
      _write_auxiliary(repo_dir, "text_encoder")
      config = _fast_config(repo_dir)
      converted = to_maxtext_diffusers.convert_diffusers_states(config)
      self.assertEqual(converted["transformer_config"]["text_dim"], 32)
      self.assertEqual(converted["transformer_config"]["control_type"], "cam")
      kernel = converted["transformer_state"]["patch_embedding_wancamctrl"]["kernel"]
      self.assertEqual(kernel.dtype, np.dtype(jnp.bfloat16))
      np.testing.assert_array_equal(kernel, camera.T)

      output = os.path.join(repo_dir, "orbax")
      to_maxtext_diffusers.convert_diffusers_checkpoint(config, output)
      restored = to_maxtext_diffusers.restore_diffusers_checkpoint(output)
      assert restored is not None
      self.assertNotIn("transformer_2_state", restored)
      for component in ("transformer", "vae", "text_encoder"):
        with self.subTest(component=component):
          self.assertEqual(restored[f"{component}_config"], converted[f"{component}_config"])
          expected = flatten_dict(converted[f"{component}_state"])
          actual = flatten_dict(restored[f"{component}_state"])
          self.assertEqual(actual.keys(), expected.keys())
          for path, value in expected.items():
            self.assertEqual(actual[path].dtype, value.dtype, path)
            np.testing.assert_array_equal(np.asarray(actual[path]), value, err_msg="/".join(path))


if __name__ == "__main__":
  absltest.main()
