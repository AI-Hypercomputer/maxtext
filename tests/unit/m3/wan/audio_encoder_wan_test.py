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

"""Unit and PyTorch-parity tests for the Wan 2.2 S2V NNX Wav2Vec2 audio encoder."""

import json
import os

import pytest

pytest.importorskip("diffusers")  # maxtext.m3.models.wan needs diffusers (TPU pre-training requirements).

# pylint: disable=wrong-import-position
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.checkpoint_conversion.to_maxtext_diffusers import convert_diffusers_component
from maxtext.checkpoint_conversion.utils.param_mapping import DIFFUSER_TO_MAXTEXT
from maxtext.m3.configs import config as config_lib
from maxtext.m3.diffuser_pipelines.pipeline_utils import _to_int_path
from maxtext.m3.models.wan.audio_encoder_wan import (
    Wav2Vec2Model,
    get_audio_embed_bucket_fps,
    linear_interpolation,
)
import numpy as np

# pylint: enable=wrong-import-position

TINY_WAV2VEC2_CONFIG = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "intermediate_size": 64,
    "hidden_act": "gelu",
    "layer_norm_eps": 1e-5,
    "conv_dim": [16, 16, 16, 16, 16, 16, 16],
    "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
    "conv_stride": [5, 2, 2, 2, 2, 2, 2],
    "conv_bias": True,
    "feat_extract_norm": "layer",
    "feat_extract_activation": "gelu",
    "num_conv_pos_embeddings": 16,
    "num_conv_pos_embedding_groups": 4,
    "do_stable_layer_norm": True,
    "vocab_size": 33,
}


def _load_state_into_nnx(model, state_dict):
  """Loads a nested numpy parameter dict into an NNX module."""
  graphdef, state, rest = nnx.split(model, nnx.Param, ...)
  flat = dict(nnx.to_flat_state(state))

  def _walk(tree, prefix=()):
    for k, v in tree.items():
      path = prefix + (k,)
      if isinstance(v, dict):
        _walk(v, path)
      else:
        flat[_to_int_path(path)].value = jnp.asarray(v)

  _walk(state_dict)
  return nnx.merge(graphdef, nnx.from_flat_state(flat), rest)


def test_wav2vec2_torch_parity(tmp_path):
  torch = pytest.importorskip("torch")
  transformers = pytest.importorskip("transformers")
  safetensors_torch = pytest.importorskip("safetensors.torch")

  torch.manual_seed(0)
  cfg = transformers.Wav2Vec2Config(**TINY_WAV2VEC2_CONFIG)
  pt_model = transformers.Wav2Vec2ForCTC(cfg).eval()
  # Randomize LayerNorm weights/biases so norm bugs aren't hidden by default 1/0.
  with torch.no_grad():
    for name, param in pt_model.named_parameters():
      if "norm" in name:
        param.normal_(mean=1.0 if name.endswith("weight") else 0.0, std=0.1)

  comp_dir = tmp_path / "audio_encoder"
  comp_dir.mkdir()
  with open(comp_dir / "config.json", "w", encoding="utf-8") as f:
    json.dump(TINY_WAV2VEC2_CONFIG, f)
  safetensors_torch.save_file(pt_model.state_dict(), os.path.join(comp_dir, "model.safetensors"))

  s2v_cfg = config_lib.initialize(["x", "src/maxtext/m3/models/wan/configs/wan2.2-s2v-14b.yml"], unittest=True)
  mapper = DIFFUSER_TO_MAXTEXT.from_config(s2v_cfg)
  state_dict, model_cfg = convert_diffusers_component(
      str(tmp_path), "audio_encoder", mapper, scan_layers=False, weights_dtype=np.float32
  )
  nnx_model = Wav2Vec2Model(**model_cfg, dtype=jnp.float32, weights_dtype=jnp.float32, rngs=nnx.Rngs(0))
  nnx_model = _load_state_into_nnx(nnx_model, state_dict)

  rng = np.random.default_rng(42)
  audio_np = rng.standard_normal((1, 3200)).astype(np.float32)

  with torch.no_grad():
    pt_out = pt_model(torch.from_numpy(audio_np), output_hidden_states=True)
    pt_last = pt_model.wav2vec2(torch.from_numpy(audio_np), output_hidden_states=False).last_hidden_state.numpy()
    # Wan-Video/Wan2.2 pins `transformers>=4.49.0,<=4.51.3`, where `hidden_states[-1]` is post-LayerNorm
    # (`last_hidden_state`); `transformers>=5.25.0` changed `hidden_states[-1]` to pre-LayerNorm.
    pt_hs = [h.numpy() for h in pt_out.hidden_states[:-1]] + [pt_last]

  @nnx.jit
  def _forward(m, x):
    out = m(x, output_hidden_states=True)
    return out.last_hidden_state, out.hidden_states

  with jax.default_matmul_precision("float32"):
    jax_last, jax_hs = _forward(nnx_model, jnp.asarray(audio_np))

  assert len(jax_hs) == len(pt_hs)
  for idx, (jh, ph) in enumerate(zip(jax_hs, pt_hs)):
    np.testing.assert_allclose(np.asarray(jh), ph, atol=1e-4, rtol=1e-4, err_msg=f"hidden_states[{idx}] mismatch")
  np.testing.assert_allclose(np.asarray(jax_last), pt_last, atol=1e-4, rtol=1e-4)


def test_wav2vec2_forward_shapes_no_torch():
  """Torch-free CI test covering Wav2Vec2Model forward pass under @nnx.jit and config validation."""
  cfg = {k: v for k, v in TINY_WAV2VEC2_CONFIG.items() if k != "vocab_size"}
  model = Wav2Vec2Model(**cfg, dtype=jnp.float32, weights_dtype=jnp.float32, rngs=nnx.Rngs(0))

  @nnx.jit
  def _forward(m, x):
    out = m(x, output_hidden_states=True)
    return out.last_hidden_state, out.hidden_states

  x = jnp.ones((1, 3200), dtype=jnp.float32)
  last_h, all_h = _forward(model, x)
  assert len(all_h) == cfg["num_hidden_layers"] + 1
  assert last_h.shape == (1, 9, cfg["hidden_size"])
  assert all(h.shape == (1, 9, cfg["hidden_size"]) for h in all_h)
  assert np.all(np.isfinite(np.asarray(last_h)))

  with pytest.raises(ValueError, match="equal length"):
    Wav2Vec2Model(**{**cfg, "conv_dim": [16, 16]}, rngs=nnx.Rngs(0))
  with pytest.raises(ValueError, match="divisible"):
    Wav2Vec2Model(**{**cfg, "num_conv_pos_embedding_groups": 3}, rngs=nnx.Rngs(0))


def test_linear_interpolation_and_bucketing_no_torch():
  """Torch-free CI test checking exact linear interpolation values and audio frame bucketing."""
  feat = np.array([[[0.0, 2.0], [10.0, 6.0]]], dtype=np.float32)
  interp = linear_interpolation(feat, output_len=3)
  np.testing.assert_allclose(interp, [[[0.0, 2.0], [5.0, 4.0], [10.0, 6.0]]], atol=1e-6)

  audio_30fps = np.ones((5, 150, 16), dtype=np.float32)
  bucket, num_repeat = get_audio_embed_bucket_fps(audio_30fps, fps=16.0, batch_frames=80, m=0)
  assert num_repeat == 2
  assert bucket.shape == (160, 5, 16)
  assert np.all(bucket[-1] == 0.0)


def test_linear_interpolation_matches_torch():
  torch = pytest.importorskip("torch")
  feat = np.random.default_rng(0).standard_normal((5, 50, 16)).astype(np.float32)
  jax_interp = linear_interpolation(feat, input_fps=50.0, output_fps=30.0)
  pt_interp = (
      torch.nn.functional.interpolate(torch.from_numpy(feat).transpose(1, 2), size=30, align_corners=True, mode="linear")
      .transpose(1, 2)
      .numpy()
  )
  np.testing.assert_allclose(jax_interp, pt_interp, atol=1e-5, rtol=1e-5)
