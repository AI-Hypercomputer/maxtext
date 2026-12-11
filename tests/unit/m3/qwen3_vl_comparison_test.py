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
  1. Factory routing through model_creation_utils with use_m3_model=True.
  2. 100% parameter path and shape parity against the reference model.
  3. Qwen3VLModel forward pass execution with multimodal visual embeddings and
     3D MRoPE.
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
from maxtext.m3.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel,
    Qwen3VLVisionEncoder,
    Qwen3VLVisionPatchMerger,
    create_qwen3_vl_model,
)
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

  def test_model_creation_utils_routing(self):
    """Verifies that model_creation_utils routes to Qwen3VLModel when use_m3_model=True."""
    cfg = pyconfig.initialize(_get_qwen3_vl_config_args(use_m3=True, reduced=True))
    with jax.set_mesh(self.mesh):
      model = model_creation_utils.create_model(cfg, self.mesh)
      self.assertIsInstance(model, Qwen3VLModel)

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

  def test_video_vision_encoder_frame_isolation(self):
    """Verifies multi-frame video vision attention does not leak across frames (fwd or bwd)."""
    cfg = pyconfig.initialize(
        _get_qwen3_vl_config_args(use_m3=True, reduced=True)
        + ["patch_size_for_vit=2", "temporal_patch_size_for_vit=2", "spatial_merge_size_for_vit=2"]
    )
    with jax.set_mesh(self.mesh):
      enc = Qwen3VLVisionEncoder(cfg, mesh=self.mesh, rngs=nnx.Rngs(0))
      rng = np.random.default_rng(0)
      # batch_size=2, 2 temporal grid steps (4 patches/frame), patch-ordered layout matching
      # Qwen3VLVisionEncoder's reshape(-1, C, tp, p, p) convention.
      f0_p = rng.standard_normal((2, 4, 3, 2, 2, 2)).astype(np.float32)
      f1_pa = rng.standard_normal((2, 4, 3, 2, 2, 2)).astype(np.float32)
      f1_pb = f1_pa * 20.0 + 5.0
      vid_a = jnp.asarray(np.concatenate([f0_p, f1_pa], axis=1).reshape((2, 3, 4, 4, 4)))
      vid_b = jnp.asarray(np.concatenate([f0_p, f1_pb], axis=1).reshape((2, 3, 4, 4, 4)))

      @nnx.jit
      def _enc_fwd(m, h, mask=None):
        return m(hidden_states=h, video_mask=mask, video_grid_thw=(2, 2, 2))

      @nnx.jit
      def _frame0_grad(m, f0_patches, f1_patches):
        def _loss(f1_in):
          v = jnp.concatenate([f0_patches, f1_in], axis=1).reshape((2, 3, 4, 4, 4))
          o, _ = m(hidden_states=v, video_grid_thw=(2, 2, 2))
          return jnp.sum(o[:, :4])

        return jax.grad(_loss)(f1_patches)

      out_a, _ = _enc_fwd(enc, vid_a)
      out_b, _ = _enc_fwd(enc, vid_b)
      np.testing.assert_allclose(np.asarray(out_a[:, :4]), np.asarray(out_b[:, :4]), atol=1e-5, rtol=1e-5)

      grad_f1 = _frame0_grad(enc, jnp.asarray(f0_p), jnp.asarray(f1_pa))
      self.assertEqual(float(jnp.max(jnp.abs(grad_f1))), 0.0)

      # With padded video_mask (frame 1 masked out), frame 0 must stay finite and isolated.
      mask = jnp.concatenate([jnp.ones((2, 4, 8), dtype=jnp.int32), jnp.zeros((2, 4, 8), dtype=jnp.int32)], axis=1)
      out_m_a, _ = _enc_fwd(enc, vid_a, mask)
      out_m_b, _ = _enc_fwd(enc, vid_b, mask)
      self.assertTrue(bool(jnp.all(jnp.isfinite(out_m_a))))
      np.testing.assert_allclose(np.asarray(out_m_a[:, :4]), np.asarray(out_m_b[:, :4]), atol=1e-5, rtol=1e-5)

  def test_vision_patch_merger_uses_exact_gelu(self):
    """Verifies Qwen3VLVisionPatchMerger uses exact erf GELU (approximate=False)."""
    cfg = pyconfig.initialize(_get_qwen3_vl_config_args(use_m3=True, reduced=True) + ["spatial_merge_size_for_vit=2"])
    with jax.set_mesh(self.mesh):
      merger = Qwen3VLVisionPatchMerger(cfg, use_postshuffle_norm=False, rngs=nnx.Rngs(0))
      x = jnp.asarray(np.random.default_rng(1).standard_normal((1, 4, cfg.hidden_size_for_vit)), jnp.float32) * 3.0

      @nnx.jit
      def _run_merger(m, inputs):
        act = m(inputs)
        h_q = m.ln_q(inputs).reshape((1, 1, 4 * cfg.hidden_size_for_vit))
        exp = m.mlp_2(jax.nn.gelu(m.mlp_0(h_q), approximate=False))
        return act, exp

      actual, expected = _run_merger(merger, x)
      np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
  absltest.main()
