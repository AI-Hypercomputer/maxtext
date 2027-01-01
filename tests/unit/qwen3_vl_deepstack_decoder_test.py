# Copyright 2023–2027 Google LLC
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

"""Pure-CPU unit tests verifying Qwen3-VL deepstack features reach the Transformer decoder."""

import os
import unittest

from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp
from maxtext.configs import pyconfig
from maxtext.models import models
from maxtext.multimodal import processor_qwen3_omni
from maxtext.multimodal import utils as mm_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
import numpy as np

_BASE_CONFIG_PATH = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
_TEXT_TOKEN = 100  # Any token ID that is not a Qwen3 special token.


def _build_reduced_qwen3_vl_config(num_devices: int):
  """Builds a minimal legacy NNX Qwen3-VL config with one deepstack layer."""
  return pyconfig.initialize(
      [
          "",
          _BASE_CONFIG_PATH,
          "model_name=qwen3-vl-2b",
          "use_m3_model=false",
          "use_multimodal=true",
          "attention=dot_product",
          "scan_layers=false",
          "per_device_batch_size=1",
          f"ici_tensor_parallelism={num_devices}",
          "dtype=float32",
          "weight_dtype=float32",
          "skip_jax_distributed_system=true",
          "override_model_config=true",
          "base_num_decoder_layers=2",
          "base_emb_dim=64",
          "base_mlp_dim=128",
          "base_num_query_heads=4",
          "base_num_kv_heads=4",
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


@nnx.jit
def _encode_and_merge(model, tokens, images, visual_mask):
  """Computes premerged input embeddings and deepstack features, mirroring the vLLM adapter."""
  image_embeds, deepstack_embeds = model.vision_encoder(input_images=images, deterministic=True)
  text_embeds = model.token_embedder(tokens)
  merged_embeds = mm_utils.merge_mm_embeddings(
      text_embeddings=text_embeds,
      multimodal_embeddings=image_embeds,
      mask=visual_mask,
  )
  return merged_embeds, deepstack_embeds


@nnx.jit
def _forward_encoder_images(model, tokens, positions, images):
  """Reference JetStream/training path passing raw encoder_images."""
  return model(
      decoder_input_tokens=tokens,
      decoder_positions=positions,
      encoder_images=images,
      enable_dropout=False,
  )


@nnx.jit
def _forward_precomputed_with_deepstack(model, tokens, positions, merged_embeds, deepstack_embeds, visual_mask):
  """Patched adapter path passing precomputed embeddings with deepstack features and mask."""
  return model(
      decoder_input_tokens=tokens,
      decoder_positions=positions,
      decoder_input_embeddings=merged_embeds,
      deepstack_visual_embeds=deepstack_embeds,
      deepstack_visual_mask=visual_mask,
      enable_dropout=False,
  )


@nnx.jit
def _forward_precomputed_without_deepstack(model, tokens, positions, merged_embeds, visual_mask):
  """Negative control omitting deepstack_visual_embeds while holding all other inputs fixed."""
  return model(
      decoder_input_tokens=tokens,
      decoder_positions=positions,
      decoder_input_embeddings=merged_embeds,
      deepstack_visual_embeds=None,
      deepstack_visual_mask=visual_mask,
      enable_dropout=False,
  )


class Qwen3VLDeepstackDecoderTest(unittest.TestCase):
  """Verifies Transformer.__call__ forwards caller-provided deepstack features to decoder layers."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    devices = jax.devices()
    cls.cfg = _build_reduced_qwen3_vl_config(len(devices))
    cls.mesh = maxtext_utils.get_mesh_from_config(cls.cfg, devices=devices)

    qwen_tokens = processor_qwen3_omni.QwenTokens(cls.cfg)
    # 4x4 ViT patches (64x64 with patch_size=16) after 2x2 spatial merge yield 4 image_pad tokens.
    tokens_np = np.asarray(
        [
            [_TEXT_TOKEN, _TEXT_TOKEN, qwen_tokens.vision_start]
            + [qwen_tokens.image_pad] * 4
            + [qwen_tokens.vision_end, _TEXT_TOKEN]
        ],
        dtype=np.int32,
    )
    position_ids, _ = processor_qwen3_omni.get_rope_index(
        input_ids=tokens_np.astype(np.int64),
        image_grid_thw=np.array([[1, 4, 4]], dtype=np.int64),
        spatial_merge_size=cls.cfg.spatial_merge_size_for_vit,
        position_id_per_seconds=cls.cfg.position_id_per_seconds,
        config=cls.cfg,
    )
    cls.tokens = jnp.asarray(tokens_np)
    cls.positions = jnp.asarray(position_ids, dtype=jnp.int32)
    cls.visual_mask = cls.tokens == qwen_tokens.image_pad
    cls.images = jax.random.normal(jax.random.PRNGKey(1), (1, 3, 2, 64, 64), dtype=jnp.float32)

    with jax.set_mesh(cls.mesh), logical_axis_rules(cls.cfg.logical_axis_rules):
      cls.model = nnx.jit(lambda: model_creation_utils.from_config(cls.cfg, mesh=cls.mesh, rngs=nnx.Rngs(0)))()
      cls.merged_embeds, cls.deepstack_embeds = _encode_and_merge(cls.model, cls.tokens, cls.images, cls.visual_mask)

  def test_precomputed_embeddings_with_deepstack_match_encoder_images_path(self):
    self.assertIsInstance(self.model, models.Transformer)
    self.assertEqual(len(self.deepstack_embeds), 1)
    self.assertEqual(self.deepstack_embeds[0].shape, (1, 4, self.cfg.emb_dim))

    with jax.set_mesh(self.mesh), logical_axis_rules(self.cfg.logical_axis_rules):
      logits_from_encoder = _forward_encoder_images(self.model, self.tokens, self.positions, self.images)
      logits_with_deepstack = _forward_precomputed_with_deepstack(
          self.model, self.tokens, self.positions, self.merged_embeds, self.deepstack_embeds, self.visual_mask
      )
      logits_without_deepstack = _forward_precomputed_without_deepstack(
          self.model, self.tokens, self.positions, self.merged_embeds, self.visual_mask
      )

    logits_from_encoder_np = np.asarray(logits_from_encoder)
    logits_with_deepstack_np = np.asarray(logits_with_deepstack)
    logits_without_deepstack_np = np.asarray(logits_without_deepstack)

    np.testing.assert_allclose(logits_with_deepstack_np, logits_from_encoder_np, rtol=1e-4, atol=1e-4)
    max_diff_without_deepstack = float(np.max(np.abs(logits_without_deepstack_np - logits_from_encoder_np)))
    self.assertGreater(
        max_diff_without_deepstack,
        1e-3,
        "Omitting deepstack_visual_embeds must change decoder logits.",
    )

  def test_deepstack_embeds_without_mask_is_rejected(self):
    with jax.set_mesh(self.mesh), logical_axis_rules(self.cfg.logical_axis_rules):
      with self.assertRaisesRegex(ValueError, "deepstack_visual_mask"):
        self.model(
            decoder_input_tokens=self.tokens,
            decoder_positions=self.positions,
            decoder_input_embeddings=self.merged_embeds,
            deepstack_visual_embeds=self.deepstack_embeds,
            deepstack_visual_mask=None,
            enable_dropout=False,
        )

  def test_deepstack_embeds_with_encoder_images_is_rejected(self):
    with jax.set_mesh(self.mesh), logical_axis_rules(self.cfg.logical_axis_rules):
      with self.assertRaisesRegex(ValueError, "encoder_images|deepstack_visual_embeds"):
        self.model(
            decoder_input_tokens=self.tokens,
            decoder_positions=self.positions,
            encoder_images=self.images,
            deepstack_visual_embeds=self.deepstack_embeds,
            deepstack_visual_mask=self.visual_mask,
            enable_dropout=False,
        )


if __name__ == "__main__":
  unittest.main()
