# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for self-contained m3 Qwen3-VL multimodal model family.

Verifies:
  1. 100% parameter path and shape parity against the reference model.
  2. Qwen3VLModel forward pass execution with multimodal visual embeddings and
     3D MRoPE.

Factory routing through model_creation_utils is covered by tests/unit/m3/m3_smoke_test.py.
"""

import os
from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.configs import pyconfig
from maxtext.m3.core import checkpoint as m3_checkpoint
from maxtext.m3.core.sharding import create_mesh
from maxtext.m3.models.qwen3_vl.modeling_qwen3_vl import create_qwen3_vl_model
from maxtext.m3.models.qwen3_vl.qwen3_vl_config import Qwen3VLConfig
from maxtext.utils import model_creation_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
import numpy as np

BASE_CONFIG_PATH = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")


def _get_qwen3_vl_config_args(use_m3: bool = True, reduced: bool = True):
  """Returns Qwen3-VL config arguments with optional m3 routing and reduced layers."""
  args = [
      "",
      BASE_CONFIG_PATH,
      "model_name=qwen3-vl-2b",
      f"use_m3_model={'true' if use_m3 else 'false'}",
      "use_multimodal=true",
      "attention=dot_product",
      "scan_layers=false",
      "per_device_batch_size=1",
      "dtype=float32",
      "weight_dtype=float32",
      "skip_jax_distributed_system=true",
  ]
  if reduced:
    args.extend(
        [
            "override_model_config=true",
            "base_num_decoder_layers=2",
            "base_emb_dim=64",
            "base_mlp_dim=128",
            "base_num_query_heads=4",
            "base_num_kv_heads=2",
            "head_dim=32",
            "mrope_section=[6,5,5]",
            "num_hidden_layers_for_vit=2",
            "hidden_size_for_vit=64",
            "intermediate_size_for_vit=128",
            "num_attention_heads_for_vit=4",
            "out_hidden_size_for_vit=64",
            "num_position_embeddings_for_vit=16",
            "deepstack_visual_indexes_for_vit=[1]",
        ]
    )
  return args


class Qwen3VLComparisonTest(absltest.TestCase):
  """Unit tests for self-contained m3 Qwen3-VL implementation."""

  def setUp(self):
    super().setUp()
    devices = jax.devices()[:1]
    # m3 parameters carry sharding over the m3 mesh axes, so m3 models are built on that mesh.
    self.mesh = create_mesh(devices=devices)
    self.legacy_mesh = Mesh(np.array(devices), ("data",))

  def test_parameter_shapes_and_paths_match(self):
    """Verifies that all parameter paths and shapes match 100% between legacy and m3 Qwen3-VL."""
    cfg_old = pyconfig.initialize(_get_qwen3_vl_config_args(use_m3=False, reduced=False))
    cfg_new = pyconfig.initialize(_get_qwen3_vl_config_args(use_m3=True, reduced=False))

    _, abs_old = model_creation_utils.create_nnx_abstract_model(cfg_old, self.legacy_mesh)
    _, abs_new = model_creation_utils.create_nnx_abstract_model(cfg_new, self.mesh)

    p_old = nnx.state(abs_old, nnx.Param)
    p_new = nnx.state(abs_new, nnx.Param)

    flat_old = dict(p_old.flat_state())
    flat_new = dict(nnx.to_flat_state(nnx.State(m3_checkpoint.to_legacy_layer_names(p_new))))

    self.assertEqual(
        len(flat_old), len(flat_new), f"Parameter counts differ: old has {len(flat_old)}, new has {len(flat_new)}"
    )
    self.assertEqual(set(flat_old.keys()), set(flat_new.keys()), "Parameter keys / paths do not match")

    for key in sorted(flat_old.keys()):
      val_old = flat_old[key]
      val_new = flat_new[key]
      self.assertEqual(val_old.shape, val_new.shape, f"Shape mismatch for {key}: {val_old.shape} vs {val_new.shape}")

  def test_forward_pass_multimodal(self):
    """Verifies end-to-end forward pass produces correct logits shape."""
    cfg = pyconfig.initialize(_get_qwen3_vl_config_args(use_m3=True, reduced=True))
    with jax.set_mesh(self.mesh):
      model = create_qwen3_vl_model(cfg, self.mesh)
      batch_size, num_frames, height, width = 1, 2, 32, 32
      channels = 3
      images = jnp.zeros((batch_size, channels, num_frames, height, width), dtype=jnp.float32)
      grid_thw = jnp.array([[1, 2, 2]], dtype=jnp.int32)
      tokens = jnp.array(
          [[151644, 872, 198, 151652, 151655, 151653, 151645]],
          dtype=jnp.int32,
      )

      @nnx.jit
      def _forward(m, dec_tokens, enc_images, enc_grid_thw):
        return m(
            decoder_input_tokens=dec_tokens,
            encoder_images=enc_images,
            encoder_video_grid_thw=enc_grid_thw,
        )

      logits = _forward(model, tokens, images, grid_thw)
      self.assertEqual(logits.shape, (1, tokens.shape[1], cfg.vocab_size))

  def _jit_create_model(self, cfg):
    @nnx.jit
    def _init():
      return create_qwen3_vl_model(cfg, self.mesh)

    return _init()

  def test_video_placeholder_token_injects_visual_embeddings(self):
    """Verifies `encoder_videos` and `encoder_video_masks` inject `<|video_pad|>` (151656) identically to images."""
    cfg = pyconfig.initialize(_get_qwen3_vl_config_args(use_m3=True, reduced=True))
    with jax.set_mesh(self.mesh):
      model = self._jit_create_model(cfg)
      frames_a = jnp.zeros((1, 3, 2, 32, 32), dtype=jnp.float32)
      frames_b = jax.random.normal(jax.random.key(7), (1, 3, 2, 32, 32), dtype=jnp.float32)
      mask_all = jnp.ones((1, 2, 32, 32), dtype=jnp.int32)
      mask_none = jnp.zeros((1, 2, 32, 32), dtype=jnp.int32)
      grid_thw = jnp.array([[1, 2, 2]], dtype=jnp.int32)
      tokens_image = jnp.array([[151644, 872, 198, 151652, 151655, 151653, 151645]], dtype=jnp.int32)
      tokens_video = jnp.array([[151644, 872, 198, 151652, 151656, 151653, 151645]], dtype=jnp.int32)

      @nnx.jit
      def _forward_video(m, dec_tokens, enc_videos, enc_video_masks, enc_grid_thw):
        return m(
            decoder_input_tokens=dec_tokens,
            encoder_videos=enc_videos,
            encoder_video_masks=enc_video_masks,
            encoder_video_grid_thw=enc_grid_thw,
        )

      @nnx.jit
      def _forward_image(m, dec_tokens, enc_images, enc_image_masks, enc_grid_thw):
        return m(
            decoder_input_tokens=dec_tokens,
            encoder_images=enc_images,
            encoder_image_masks=enc_image_masks,
            encoder_video_grid_thw=enc_grid_thw,
        )

      @nnx.jit
      def _forward_text(m, dec_tokens):
        return m(decoder_input_tokens=dec_tokens)

      logits_video_a = _forward_video(model, tokens_video, frames_a, mask_all, grid_thw)
      logits_video_b = _forward_video(model, tokens_video, frames_b, mask_all, grid_thw)
      logits_image_b = _forward_image(model, tokens_image, frames_b, mask_all, grid_thw)
      logits_video_masked = _forward_video(model, tokens_video, frames_b, mask_none, grid_thw)
      logits_text_only = _forward_text(model, tokens_video)

      # Changing video pixels via `encoder_videos` must change decoder logits.
      self.assertGreater(float(jnp.max(jnp.abs(logits_video_b - logits_video_a))), 1e-3)
      # Visual injection via `encoder_videos` at `<|video_pad|>` matches `encoder_images` at `<|image_pad|>`.
      np.testing.assert_allclose(np.asarray(logits_video_b), np.asarray(logits_image_b), rtol=1e-5, atol=1e-5)
      # All-zero `encoder_video_masks` suppresses video and DeepStack injection completely.
      np.testing.assert_allclose(np.asarray(logits_video_masked), np.asarray(logits_text_only), rtol=1e-5, atol=1e-5)

  def test_custom_image_and_video_token_ids_honored(self):
    """Verifies non-default `image_token_id` and `video_token_id` on `Qwen3VLConfig` control visual fusion."""
    cfg = Qwen3VLConfig(
        model_name="qwen3-vl-2b",
        vocab_size=151936,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
        mrope_section=(6, 5, 5),
        vision_hidden_size=64,
        vision_intermediate_size=128,
        vision_num_heads=4,
        vision_depth=2,
        vision_out_hidden_size=64,
        vision_num_position_embeddings=16,
        deepstack_visual_indexes=(1,),
        image_token_id=42,
        video_token_id=43,
    )
    with jax.set_mesh(self.mesh):
      model = self._jit_create_model(cfg)
      frames_zero = jnp.zeros((1, 3, 2, 32, 32), dtype=jnp.float32)
      frames_rand = jax.random.normal(jax.random.key(11), (1, 3, 2, 32, 32), dtype=jnp.float32)
      grid_thw = jnp.array([[1, 2, 2]], dtype=jnp.int32)
      tokens_custom_mixed = jnp.array([[10, 42, 11, 43, 12]], dtype=jnp.int32)
      tokens_default_ids = jnp.array([[10, 151655, 11, 151656, 12]], dtype=jnp.int32)

      @nnx.jit
      def _forward_mixed(m, dec_tokens, enc_images, enc_videos, enc_grid_thw):
        return m(
            decoder_input_tokens=dec_tokens,
            encoder_images=enc_images,
            encoder_videos=enc_videos,
            encoder_video_grid_thw=enc_grid_thw,
        )

      # Non-default token IDs receive separate image and video streams in the same forward pass.
      logits_base = _forward_mixed(model, tokens_custom_mixed, frames_zero, frames_zero, grid_thw)
      logits_img_changed = _forward_mixed(model, tokens_custom_mixed, frames_rand, frames_zero, grid_thw)
      logits_vid_changed = _forward_mixed(model, tokens_custom_mixed, frames_zero, frames_rand, grid_thw)
      self.assertGreater(float(jnp.max(jnp.abs(logits_img_changed - logits_base))), 1e-3)
      self.assertGreater(float(jnp.max(jnp.abs(logits_vid_changed - logits_base))), 1e-3)

      # Overridden default IDs (151655 / 151656) are ignored once custom IDs are configured.
      logits_ignored_a = _forward_mixed(model, tokens_default_ids, frames_zero, frames_zero, grid_thw)
      logits_ignored_b = _forward_mixed(model, tokens_default_ids, frames_rand, frames_rand, grid_thw)
      np.testing.assert_allclose(np.asarray(logits_ignored_a), np.asarray(logits_ignored_b), rtol=0.0, atol=0.0)


if __name__ == "__main__":
  absltest.main()
