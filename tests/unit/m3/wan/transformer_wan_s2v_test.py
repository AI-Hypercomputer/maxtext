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

"""Unit tests for Wan 2.2 S2V transformer, mapping, config, and pipeline."""

import json
import os
from types import SimpleNamespace
from unittest import mock

import pytest

pytest.importorskip("diffusers")  # maxtext.m3.models.wan needs diffusers (TPU pre-training requirements).

# pylint: disable=wrong-import-position
from flax import nnx
import jax.numpy as jnp
from maxtext.checkpoint_conversion.to_maxtext_diffusers import (
    _abstract_param_shapes,
    _native_section_config,
    model_init_config,
)
from maxtext.checkpoint_conversion.utils.param_mapping import DIFFUSER_TO_MAXTEXT
from maxtext.checkpoint_conversion.utils.utils import PthReader, validate_and_filter_param_map_keys
from maxtext.inference import sample
from maxtext.m3.configs import config as config_lib
from maxtext.m3.diffuser_pipelines import wan_s2v_pipeline
from maxtext.m3.diffuser_pipelines.wan_s2v_pipeline import (
    WanS2VPipeline,
    _s2v_clip_frame_counts,
    audio_encoder_forward_pass,
)
from maxtext.m3.models.wan import AutoencoderKLWan, UMT5EncoderModel, WanS2VModel, Wav2Vec2Model
from maxtext.m3.models.wan.transformer_wan_s2v import _rope_precompute
import numpy as np
from tests.unit.m3.diffuser_param_mapping_test import _TEXT_ENCODER_CONFIG, _VAE_CONFIG
from tests.unit.m3.wan.audio_encoder_wan_test import TINY_WAV2VEC2_CONFIG

# pylint: enable=wrong-import-position

_TINY_S2V_CONFIG = {
    "dim": 64,
    "ffn_dim": 128,
    "freq_dim": 32,
    "in_dim": 16,
    "out_dim": 16,
    "text_dim": 32,
    "num_heads": 4,
    "num_layers": 2,
    "patch_size": (1, 2, 2),
    "eps": 1e-6,
    "cond_dim": 16,
    "audio_dim": 16,
    "num_audio_token": 2,
    "num_audio_layers": 5,
    "enable_adain": True,
    "adain_mode": "attn_norm",
    "audio_inject_layers": [0, 1],
    "zero_timestep": True,
    "enable_framepack": True,
    "framepack_drop_mode": "pad" + "d",  # upstream Wan2.2 config literal
    "add_last_motion": True,
    "rope_max_seq_len": 128,
}


def test_wan_s2v_forward_shapes():
  model = WanS2VModel(rngs=nnx.Rngs(0), **_TINY_S2V_CONFIG)
  b, f, h, w = 1, 2, 8, 8  # lat_h, lat_w divisible by 8 for FramePackMotioner 4x conv
  # motion_frames=(5, 2) + 8 audio frames = 13 -> conv2(s=2)->7 -> conv3(s=2)->4; 4 - 2 = 2 == f
  hidden = jnp.ones((b, 16, f, h, w), dtype=jnp.float32)
  timestep = jnp.array([500.0], dtype=jnp.float32)
  text = jnp.ones((b, 8, 32), dtype=jnp.float32)
  ref = jnp.ones((b, 16, 1, h, w), dtype=jnp.float32)
  motion = jnp.ones((b, 16, 19, h, w), dtype=jnp.float32)
  cond = jnp.zeros((b, 16, f, h, w), dtype=jnp.float32)
  audio = jnp.ones((b, 5, 16, 8), dtype=jnp.float32)

  for drop_motion_frames in (True, False):

    @nnx.jit
    def _forward(m, drop=drop_motion_frames):
      return m(
          hidden_states=hidden,
          timestep=timestep,
          encoder_hidden_states=text,
          ref_latents=ref,
          motion_latents=motion,
          cond_states=cond,
          audio_input=audio,
          motion_frames=(5, 2),
          drop_motion_frames=drop,
      )

    out = _forward(model)
    assert out.shape == (b, 16, f, h, w)
    assert np.all(np.isfinite(np.asarray(out)))


def test_wan_s2v_param_mapping_coverage():
  yml_path = os.path.join("src", "maxtext", "m3", "models", "wan", "configs", "wan2.2-s2v-14b.yml")
  mapper = DIFFUSER_TO_MAXTEXT.from_config(config_lib.initialize(["x", yml_path], unittest=True))

  cases = [
      ("transformer", WanS2VModel, _TINY_S2V_CONFIG),
      ("vae", AutoencoderKLWan, _VAE_CONFIG),
      ("text_encoder", UMT5EncoderModel, _TEXT_ENCODER_CONFIG),
      ("audio_encoder", Wav2Vec2Model, TINY_WAV2VEC2_CONFIG),
  ]
  for comp, cls, raw_cfg in cases:
    cfg = model_init_config(cls, raw_cfg)
    target_shapes = _abstract_param_shapes(cls, cfg, scan_layers=False)
    pmap = mapper.param_mapping(comp, cfg, scan_layers=False)
    matched = validate_and_filter_param_map_keys(pmap.keys(), set(target_shapes))
    assert set(matched) == set(target_shapes), f"Coverage mismatch for {comp}"

  with pytest.raises(ValueError, match="scan_layers=True"):
    mapper.param_mapping("transformer", _TINY_S2V_CONFIG, scan_layers=True)
  with pytest.raises(ValueError, match="scan_layers=True"):
    wan_s2v_pipeline._create_sharded_s2v_transformer(  # pylint: disable=protected-access
        mesh=None,
        rngs=None,
        config=SimpleNamespace(transformer=SimpleNamespace(scan_layers=True)),
        restored_checkpoint=None,
    )


def test_wan_s2v_config_and_pipeline_registration():
  yml_path = os.path.join("src", "maxtext", "m3", "models", "wan", "configs", "wan2.2-s2v-14b.yml")
  cfg = config_lib.initialize(["x", yml_path, "pipeline.num_repeat=2"], unittest=True)
  assert cfg.pipeline.model_name == "wan2.2-s2v"
  assert cfg.pipeline.pipeline_class == "maxtext.m3.diffuser_pipelines.wan_s2v_pipeline.WanS2VPipeline"
  assert cfg.pipeline.model_type == "S2V"
  assert cfg.pipeline.supported_types == ["S2V"]
  assert cfg.audio_encoder.audio_encoder_class == "maxtext.m3.models.wan.audio_encoder_wan.Wav2Vec2Model"
  assert cfg.audio_encoder.audio_encoder_dtype == jnp.float32
  assert cfg.pipeline.num_repeat == 2  # S2V-specific YAML/CLI extra field preserved via extra="allow"

  assert sample.get_pipeline_class(cfg.pipeline) is WanS2VPipeline

  cfg_t2v = config_lib.initialize(["x", yml_path, "pipeline.model_type=T2V"], unittest=True)
  with pytest.raises(NotImplementedError):
    sample.get_pipeline_class(cfg_t2v.pipeline)

  pipe = object.__new__(WanS2VPipeline)
  assert pipe._align_video_size(480, 832) == (448, 832)  # pylint: disable=protected-access
  assert pipe._align_video_size(512, 832) == (512, 832)  # pylint: disable=protected-access
  with pytest.raises(ValueError, match="audio"):
    pipe.check_inputs(prompt="hi", height=512, width=832, image="img", audio=None)
  with pytest.raises(ValueError, match="image"):
    pipe.check_inputs(prompt="hi", height=512, width=832, image=None, audio=np.zeros(1600))
  for flag in ("use_cfg_cache", "use_magcache", "use_kv_cache"):
    with pytest.raises(NotImplementedError, match=flag):
      pipe(prompt="hi", **{flag: True})

  # Subfolder config lives in `text_encoder` and `audio_encoder`, and supports dotted CLI overrides.
  assert cfg.text_encoder.tokenizer_subfolder == "google/umt5-xxl"
  assert cfg.audio_encoder.audio_processor_subfolder == "wav2vec2-large-xlsr-53-english"
  cfg_override = config_lib.initialize(
      [
          "x",
          yml_path,
          "text_encoder.tokenizer_subfolder=tokenizer",
          "audio_encoder.audio_processor_subfolder=audio_processor",
      ],
      unittest=True,
  )
  assert cfg_override.text_encoder.tokenizer_subfolder == "tokenizer"
  assert cfg_override.audio_encoder.audio_processor_subfolder == "audio_processor"

  # Native S2V checkpoints have no `scheduler_config`; shared `load_scheduler` builds from flattened `scheduler` YAML.
  scheduler, _ = WanS2VPipeline.load_scheduler(cfg.scheduler, restored_checkpoint=None)
  assert scheduler.config.prediction_type == "flow_prediction"
  assert scheduler.config.use_flow_sigmas is True
  assert scheduler.config.flow_shift == 3.0


def test_rope_precompute_negative_time_and_ref_grid():
  """Torch-free CI test: negative temporal RoPE uses complex conjugate of positive frequencies."""
  pos = np.asarray(_rope_precompute([((1, 0, 0), (2, 2, 2), (1, 2, 2))], head_dim=24, max_seq_len=64))
  neg = np.asarray(_rope_precompute([((-1, 0, 0), (0, 2, 2), (1, 2, 2))], head_dim=24, max_seq_len=64))
  # Temporal RoPE occupies the first `d//2 - 2*(d//6) = 12 - 8 = 4` complex dims; spatial dims stay identical.
  np.testing.assert_allclose(neg[:, :4], np.conj(pos[:, :4]), atol=1e-6)
  np.testing.assert_allclose(neg[:, 4:], pos[:, 4:], atol=1e-6)


def test_rope_precompute_matches_float64_on_real_grids():
  """Guards against float32 linspace truncation (e.g. linspace(19, 4, 4)[1] == 13.999999 -> 13) on real S2V grids."""
  head_dim = 128
  max_seq_len = 1024

  def _ref_rope_1d(dim):
    pos = np.arange(max_seq_len, dtype=np.float64)
    inv = 1.0 / np.power(10000.0, np.arange(0, dim, 2, dtype=np.float64) / dim)
    ang = np.outer(pos, inv)
    return np.cos(ang) + 1j * np.sin(ang)

  ref_f = _ref_rope_1d(head_dim - 4 * (head_dim // 6))
  ref_h = _ref_rope_1d(2 * (head_dim // 6))
  ref_w = _ref_rope_1d(2 * (head_dim // 6))

  # Test both default 1024x704 (lat 128x88) and 768x896 (lat 96x112, which triggers H/W float32 truncation).
  for height, width in ((1024, 704), (768, 896)):
    lat_h, lat_w = height // 8, width // 8
    grids = [
        ((0, 0, 0), (20, lat_h // 2, lat_w // 2), (20, lat_h // 2, lat_w // 2)),  # noisy video tokens
        ((30, 0, 0), (31, lat_h // 2, lat_w // 2), (1, lat_h // 2, lat_w // 2)),  # reference image
        ((-1, 0, 0), (0, lat_h // 2, lat_w // 2), (1, lat_h // 2, lat_w // 2)),  # FramePack 1x
        ((-3, 0, 0), (-2, lat_h // 4, lat_w // 4), (2, lat_h // 2, lat_w // 2)),  # FramePack 2x
        ((-19, 0, 0), (-15, lat_h // 8, lat_w // 8), (16, lat_h // 2, lat_w // 2)),  # FramePack 4x
    ]
    ref_parts = []
    for (f_o, h_o, w_o), (f, h, w), (t_f, t_h, t_w) in grids:
      sf, sh, sw = f - f_o, h - h_o, w - w_o
      if f_o >= 0:
        f_part = ref_f[np.linspace(f_o, t_f + f_o - 1, sf, dtype=np.float64).astype(np.int32)]
      else:
        f_part = np.conj(ref_f[np.linspace(-f_o, -t_f - f_o + 1, sf, dtype=np.float64).astype(np.int32)])
      h_part = ref_h[np.linspace(h_o, t_h + h_o - 1, sh, dtype=np.float64).astype(np.int32)]
      w_part = ref_w[np.linspace(w_o, t_w + w_o - 1, sw, dtype=np.float64).astype(np.int32)]
      fg = np.broadcast_to(f_part[:, None, None, :], (sf, sh, sw, f_part.shape[-1]))
      hg = np.broadcast_to(h_part[None, :, None, :], (sf, sh, sw, h_part.shape[-1]))
      wg = np.broadcast_to(w_part[None, None, :, :], (sf, sh, sw, w_part.shape[-1]))
      ref_parts.append(np.concatenate([fg, hg, wg], axis=-1).reshape(sf * sh * sw, -1))
    expected = np.concatenate(ref_parts, axis=0).astype(np.complex64)
    actual = np.asarray(_rope_precompute(grids, head_dim=head_dim, max_seq_len=max_seq_len))
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_native_section_config_strips_none_and_runtime_keys():
  """Verifies `_native_section_config` drops `None`/runtime keys so native VAE/T5/S2V init & JSON save succeed."""
  yml_path = os.path.join("src", "maxtext", "m3", "models", "wan", "configs", "wan2.2-s2v-14b.yml")
  cfg = config_lib.initialize(["x", yml_path], unittest=True)

  for section, cls in (
      ("autoencoder", AutoencoderKLWan),
      ("text_encoder", UMT5EncoderModel),
      ("transformer", WanS2VModel),
  ):
    raw = _native_section_config(cfg, section)
    assert all(v is not None for v in raw.values()), f"None value remained in {section}"
    init_cfg = model_init_config(cls, raw)
    # Must be JSON-serializable for Orbax JsonSave (no jnp.dtype / Precision / BlockSizes).
    json.dumps(init_cfg)
    if cls is not WanS2VModel:
      shapes = _abstract_param_shapes(cls, init_cfg, scan_layers=False)
      assert shapes, f"Expected non-empty abstract param shapes for {cls.__name__}"


def test_s2v_clip_frame_counts():
  """Verifies S2V clip-loop frame math, auto-repeat capping, and init_first_frame override."""
  infer_f, lat_mot, lat_tgt, repeat, drop_first = _s2v_clip_frame_counts(
      infer_frames=80, motion_frames=73, max_clips=3, num_repeat=0, drop_first_motion=True, init_first_frame=False
  )
  assert (infer_f, lat_mot, lat_tgt, repeat, drop_first) == (80, 19, 20, 3, True)

  # Non-multiple-of-4 infer_frames rounds down; num_repeat caps at max_clips; init_first_frame disables drop_first.
  infer_f, lat_mot, lat_tgt, repeat, drop_first = _s2v_clip_frame_counts(
      infer_frames=83, motion_frames=73, max_clips=2, num_repeat=5, drop_first_motion=True, init_first_frame=True
  )
  assert (infer_f, lat_mot, lat_tgt, repeat, drop_first) == (80, 19, 20, 2, False)


def test_audio_encoder_forward_pass_uses_post_layernorm_last_state():
  """Verifies `audio_encoder_forward_pass` feeds the post-LayerNorm `last_hidden_state` as the final state."""
  model = Wav2Vec2Model(rngs=nnx.Rngs(0), **model_init_config(Wav2Vec2Model, TINY_WAV2VEC2_CONFIG))
  graphdef, state = nnx.split(model)
  wav = jnp.ones((1, 800), dtype=jnp.float32)
  direct = model(wav, output_hidden_states=True)
  states = audio_encoder_forward_pass(graphdef, state, wav)
  assert len(states) == len(direct.hidden_states)
  np.testing.assert_allclose(np.asarray(states[-1]), np.asarray(direct.last_hidden_state), atol=1e-5)


def test_pth_reader_loads_weights_and_aliases(tmp_path):
  """Verifies `_PthReader` loads `.pth` state dicts and resolves PyTorch weight_norm aliases."""
  torch = pytest.importorskip("torch")
  pth_path = tmp_path / "weights.pth"
  torch.save(
      {
          "layer.weight": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3),
          "conv.parametrizations.weight.original0": torch.ones((1, 1, 4), dtype=torch.float32),
      },
      pth_path,
  )
  reader = PthReader(str(pth_path))
  w = reader.get("layer.weight")
  assert w.shape == (2, 3)
  np.testing.assert_allclose(w.astype(np.float32), np.arange(6, dtype=np.float32).reshape(2, 3))
  wg = reader.get("conv.weight_g")
  assert wg.shape == (1, 1, 4)
  np.testing.assert_allclose(wg, np.ones((1, 1, 4), dtype=np.float32))


def test_wan_s2v_validation_and_audio_cache():
  with pytest.raises(ValueError, match="out of range"):
    WanS2VModel(rngs=nnx.Rngs(0), **{**_TINY_S2V_CONFIG, "audio_inject_layers": [0, 5]})

  pipe = object.__new__(WanS2VPipeline)
  pipe.config = SimpleNamespace(pipeline=SimpleNamespace(audio_path="tests/assets/test_audio.wav"))
  pipe._conditioning_audio_cache = {}  # pylint: disable=protected-access
  with mock.patch.object(
      wan_s2v_pipeline, "load_conditioning_audio", wraps=wan_s2v_pipeline.load_conditioning_audio
  ) as spy:
    a1 = pipe._conditioning_audio()  # pylint: disable=protected-access
    a2 = pipe._conditioning_audio()  # pylint: disable=protected-access
    assert spy.call_count == 1
    assert a1 is a2
    assert a1.dtype == np.float32 and a1.ndim == 1 and len(a1) > 0
