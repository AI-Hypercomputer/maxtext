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

"""Unit tests for Gemma 4 small (E2B / E4B) layer-pattern helpers and rematerialization."""

import os
import unittest
from unittest import mock

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np

from maxtext.common import common_types
from maxtext.common.common_types import AttentionType
from maxtext.configs import pyconfig
from maxtext.layers import embeddings
from maxtext.layers import nnx_decoders
from maxtext.models import gemma4
from maxtext.models import gemma4_small
from maxtext.models import gemma4_vision
from maxtext.optimizers import optimizers
from maxtext.utils import model_creation_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR


_BASE_CONFIG_PATH = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
L = AttentionType.LOCAL_SLIDING
G = AttentionType.GLOBAL


class Gemma4SmallAttentionPatternTest(unittest.TestCase):
  """Per-variant attention-type pattern dispatch."""

  def test_e2b_attention_pattern_period_5(self):
    self.assertEqual(gemma4_small.get_attention_pattern("gemma4-e2b"), (L, L, L, L, G))

  def test_e4b_attention_pattern_period_6(self):
    self.assertEqual(gemma4_small.get_attention_pattern("gemma4-e4b"), (L, L, L, L, L, G))

  def test_default_pattern_period_6(self):
    self.assertEqual(len(gemma4_small.get_attention_pattern(None)), 6)


class Gemma4SmallLayerTypesTest(unittest.TestCase):
  """Per-layer attention-type list across the full stack."""

  def test_e2b_full_layer_types(self):
    layer_types = gemma4_small.build_layer_types(35, "gemma4-e2b")
    self.assertEqual(len(layer_types), 35)
    self.assertEqual(layer_types[0], L)
    # 35 = 7 * 5, so layers 4, 9, ..., 34 are GLOBAL.
    for i in range(4, 35, 5):
      self.assertEqual(layer_types[i], G)

  def test_e4b_full_layer_types(self):
    layer_types = gemma4_small.build_layer_types(42, "gemma4-e4b")
    self.assertEqual(len(layer_types), 42)
    for i in range(42):
      expected = G if i % 6 == 5 else L
      self.assertEqual(layer_types[i], expected, f"layer {i}")


class Gemma4SmallKvSharingTest(unittest.TestCase):
  """KV-sharing donor / shared-layer mapping."""

  def test_e2b_first_kv_shared_layer(self):
    self.assertEqual(gemma4_small.first_kv_shared_layer_idx(35, 20), 15)
    self.assertFalse(gemma4_small.is_kv_shared_layer(14, 35, 20))
    self.assertTrue(gemma4_small.is_kv_shared_layer(15, 35, 20))
    self.assertTrue(gemma4_small.is_kv_shared_layer(34, 35, 20))

  def test_e4b_first_kv_shared_layer(self):
    self.assertEqual(gemma4_small.first_kv_shared_layer_idx(42, 18), 24)
    self.assertFalse(gemma4_small.is_kv_shared_layer(23, 42, 18))
    self.assertTrue(gemma4_small.is_kv_shared_layer(24, 42, 18))

  def test_e2b_kv_donor_mapping(self):
    # E2B has 15 non-shared layers with pattern (L,L,L,L,G). Layer 13 is the
    # last LOCAL_SLIDING and layer 14 the last GLOBAL before sharing starts.
    layer_types = gemma4_small.build_layer_types(35, "gemma4-e2b")
    self.assertEqual(gemma4_small.kv_donor_layer_idx(15, layer_types, 20), 13)
    self.assertEqual(gemma4_small.kv_donor_layer_idx(19, layer_types, 20), 14)
    self.assertIsNone(gemma4_small.kv_donor_layer_idx(0, layer_types, 20))
    self.assertIsNone(gemma4_small.kv_donor_layer_idx(14, layer_types, 20))

  def test_e4b_kv_donor_mapping(self):
    # E4B has 24 non-shared layers with pattern (L,L,L,L,L,G). Layer 22 is
    # the last LOCAL_SLIDING and layer 23 the last GLOBAL before sharing.
    layer_types = gemma4_small.build_layer_types(42, "gemma4-e4b")
    self.assertEqual(gemma4_small.kv_donor_layer_idx(24, layer_types, 18), 22)
    self.assertEqual(gemma4_small.kv_donor_layer_idx(29, layer_types, 18), 23)
    self.assertIsNone(gemma4_small.kv_donor_layer_idx(23, layer_types, 18))

  def test_donor_layer_flag(self):
    layer_types = gemma4_small.build_layer_types(35, "gemma4-e2b")
    self.assertTrue(gemma4_small.is_kv_donor_layer(13, layer_types, 20))
    self.assertTrue(gemma4_small.is_kv_donor_layer(14, layer_types, 20))
    self.assertFalse(gemma4_small.is_kv_donor_layer(12, layer_types, 20))

  def test_no_kv_sharing_when_num_kv_shared_zero(self):
    layer_types = gemma4_small.build_layer_types(10, None)
    self.assertEqual(gemma4_small.first_kv_shared_layer_idx(10, 0), 10)
    for i in range(10):
      self.assertFalse(gemma4_small.is_kv_shared_layer(i, 10, 0))
      self.assertIsNone(gemma4_small.kv_donor_layer_idx(i, layer_types, 0))
      self.assertFalse(gemma4_small.is_kv_donor_layer(i, layer_types, 0))


class Gemma4SmallKvCacheSlotMapTest(unittest.TestCase):
  """Layer -> KV-cache slot mapping used by the vLLM RPA path."""

  def _check_slot_map(self, model_name, num_layers, num_kv_shared):
    """Asserts slot-map invariants for the given model layout."""
    layer_types = gemma4_small.build_layer_types(num_layers, model_name)
    slot_map = gemma4_small.kv_cache_slot_map(layer_types, num_kv_shared)

    num_slots = num_layers - num_kv_shared
    self.assertEqual(len(slot_map), num_layers)
    # Non-shared layers get consecutive slots 0..num_slots-1.
    self.assertEqual([slot_map[i] for i in range(num_slots)], list(range(num_slots)))
    # Shared layers reuse the slot of a donor with the same attention type.
    for lyr in range(num_slots, num_layers):
      donor = gemma4_small.kv_donor_layer_idx(lyr, layer_types, num_kv_shared)
      self.assertEqual(slot_map[lyr], slot_map[donor], f"layer {lyr}")
      self.assertEqual(layer_types[lyr], layer_types[donor], f"layer {lyr}")

  def test_e2b_slot_map(self):
    self._check_slot_map("gemma4-e2b", 35, 20)

  def test_e4b_slot_map(self):
    self._check_slot_map("gemma4-e4b", 42, 18)

  def test_slot_map_without_sharing_is_identity(self):
    layer_types = gemma4_small.build_layer_types(10, None)
    slot_map = gemma4_small.kv_cache_slot_map(layer_types, 0)
    self.assertEqual(slot_map, {i: i for i in range(10)})


class Gemma4SmallDecoderRematTest(unittest.TestCase):
  """Verify that NNXDecoder applies rematerialization per layer for gemma4-small."""

  _BASE_CONFIG_PATH = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
  _NUM_LAYERS = 10
  _NUM_KV_SHARED = 5  # Last 5 of 10 layers share K/V (1 full period of pattern).
  _NUM_Q_HEADS = 4
  _NUM_KV_HEADS = 1
  _HEAD_DIM = 32
  _GLOBAL_HEAD_DIM = 64
  _HIDDEN_SIZE = 128
  _PLE_DIM = 32
  _VOCAB = 256

  def _build_jax_config(self, remat_policy="none"):
    """Builds a small E2B-shaped MaxText config with trimmed dimensions for fast tests."""
    return pyconfig.initialize(
        ["", self._BASE_CONFIG_PATH],
        model_name="gemma4-e2b",
        remat_policy=remat_policy,
        scan_layers=False,
        use_multimodal=False,
        override_model_config=True,
        # Override shapes for fast tests:
        base_num_decoder_layers=self._NUM_LAYERS,
        base_num_query_heads=self._NUM_Q_HEADS,
        base_num_kv_heads=self._NUM_KV_HEADS,
        base_emb_dim=self._HIDDEN_SIZE,
        base_mlp_dim=4 * self._HIDDEN_SIZE,
        head_dim=self._HEAD_DIM,
        global_head_dim=self._GLOBAL_HEAD_DIM,
        vocab_size=self._VOCAB,
        vocab_size_per_layer_input=self._VOCAB,
        hidden_size_per_layer_input=self._PLE_DIM,
        num_kv_shared_layers=self._NUM_KV_SHARED,
        max_target_length=64,
        max_prefill_predict_length=8,
        attention="dot_product",  # avoid splash on CPU
        dtype="float32",
        weight_dtype="float32",
        float32_qk_product=True,
        float32_logits=True,
        matmul_precision="highest",
        dropout_rate=0.0,
    )

  def test_gemma4_small_decoder_remat(self):
    cfg_no_remat = self._build_jax_config(remat_policy="none")
    cfg_remat = self._build_jax_config(remat_policy="full")

    mesh = Mesh(np.array(jax.devices()), axis_names=("x",))
    rngs = nnx.Rngs(0)

    decoder_no_remat = nnx_decoders.NNXDecoder(config=cfg_no_remat, mesh=mesh, rngs=rngs)
    decoder_remat = nnx_decoders.NNXDecoder(config=cfg_remat, mesh=mesh, rngs=rngs)
    nnx.update(decoder_remat, nnx.state(decoder_no_remat))

    embed = embeddings.Embed(
        num_embeddings=cfg_no_remat.vocab_size,
        num_features=cfg_no_remat.emb_dim,
        dtype=cfg_no_remat.dtype,
        config=cfg_no_remat,
        mesh=mesh,
        rngs=rngs,
    )

    tokens = jax.random.randint(jax.random.key(1), (2, 8), 0, self._VOCAB)
    positions = jnp.arange(8)[None, :]

    def loss_fn(model):
      out, *_ = model(
          embed,
          tokens,
          decoder_positions=positions,
          deterministic=True,
          model_mode=common_types.MODEL_MODE_TRAIN,
      )
      return jnp.sum(out)

    # Spy on _apply_layer_with_remat (which wraps each layer in jax.checkpoint).
    # When rematerialization is disabled ('none'), layers are called directly
    # without checkpointing (call count is 0).
    with mock.patch.object(
        decoder_no_remat,
        "_apply_layer_with_remat",
        wraps=decoder_no_remat._apply_layer_with_remat,  # pylint: disable=protected-access)
    ) as spy_no_remat:
      loss_no_remat, grad_no_remat = nnx.value_and_grad(loss_fn)(decoder_no_remat)
      self.assertEqual(spy_no_remat.call_count, 0)

    # When rematerialization is enabled ('full'), every unscanned decoder layer
    # must be wrapped in jax.checkpoint via _apply_layer_with_remat once per layer.
    with mock.patch.object(
        decoder_remat,
        "_apply_layer_with_remat",
        wraps=decoder_remat._apply_layer_with_remat,  # pylint: disable=protected-access)
    ) as spy_remat:
      loss_remat, grad_remat = nnx.value_and_grad(loss_fn)(decoder_remat)
      self.assertEqual(spy_remat.call_count, self._NUM_LAYERS)

    # Rematerialization should not alter outputs or gradients.
    np.testing.assert_allclose(loss_no_remat, loss_remat, rtol=1e-4, atol=1e-4)
    jax.tree.map(
        lambda g1, g2: np.testing.assert_allclose(g1, g2, rtol=1e-4, atol=1e-4),
        nnx.state(grad_no_remat),
        nnx.state(grad_remat),
    )

  def _decoder_and_embedding(self):
    cfg = self._build_jax_config()
    mesh = Mesh(np.array(jax.devices()), axis_names=("x",))
    rngs = nnx.Rngs(0)
    decoder = nnx_decoders.NNXDecoder(config=cfg, mesh=mesh, rngs=rngs)
    embed = embeddings.Embed(
        num_embeddings=cfg.vocab_size, num_features=cfg.emb_dim, dtype=cfg.dtype, config=cfg, mesh=mesh, rngs=rngs
    )
    return decoder, embed

  def _decode(self, decoder, embed, tokens, multimodal_input):
    logits, *_ = decoder(
        embed,
        tokens,
        decoder_positions=jnp.arange(tokens.shape[1])[None, :],
        deterministic=True,
        model_mode=common_types.MODEL_MODE_TRAIN,
        multimodal_input=multimodal_input,
    )
    return logits

  def test_image_rows_look_up_the_pad_token_in_the_per_layer_embedding(self):
    decoder, embed = self._decoder_and_embedding()
    tokens = jnp.array([[5, 7, 7, 9]])
    image_rows = jnp.array([[False, True, True, False]])

    with mock.patch.object(decoder, "per_layer_embedder", wraps=decoder.per_layer_embedder) as per_layer_embedder:
      self._decode(decoder, embed, tokens, common_types.MultimodalInput(bidirectional_mask=image_rows))

    pad = gemma4_small.PAD_TOKEN_ID
    np.testing.assert_array_equal(per_layer_embedder.call_args.args[0], [[5, pad, pad, 9]])

  def test_input_without_an_image_mask_keeps_its_tokens_in_the_per_layer_embedding(self):
    decoder, embed = self._decoder_and_embedding()
    tokens = jnp.array([[5, 7, 7, 9]])

    with mock.patch.object(decoder, "per_layer_embedder", wraps=decoder.per_layer_embedder) as per_layer_embedder:
      self._decode(decoder, embed, tokens, common_types.MultimodalInput())

    np.testing.assert_array_equal(per_layer_embedder.call_args.args[0], tokens)

  def test_image_rows_attend_causally(self):
    decoder, embed = self._decoder_and_embedding()
    multimodal_input = common_types.MultimodalInput(bidirectional_mask=jnp.array([[False, True, True, False]]))

    logits = self._decode(decoder, embed, jnp.array([[5, 7, 7, 9]]), multimodal_input)
    other_logits = self._decode(decoder, embed, jnp.array([[5, 7, 8, 9]]), multimodal_input)

    # Only the second image row differs, so the rows before it keep their logits.
    np.testing.assert_allclose(logits[:, :2], other_logits[:, :2], rtol=1e-6, atol=1e-6)
    self.assertFalse(np.allclose(logits[:, 2:], other_logits[:, 2:], rtol=1e-6, atol=1e-6))


class Gemma4LayerScalarTest(unittest.TestCase):
  """`layer_scalar` is a fixed buffer in the HF checkpoints, so the optimizer must not train it."""

  def _untrainable_paths(self, model_name, layer_cls):
    config = pyconfig.initialize(
        ["", os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")], model_name=model_name, scan_layers=False
    )
    mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("data",))
    layer = nnx.eval_shape(lambda: layer_cls(config, mesh, common_types.MODEL_MODE_TRAIN, rngs=nnx.Rngs(0)))
    return optimizers.untrainable_paths(layer)

  def test_layer_scalar_is_untrainable(self):
    self.assertIn("layer_scalar", self._untrainable_paths("gemma4-e2b", gemma4_small.Gemma4SmallDecoderLayer))
    self.assertIn("layer_scalar", self._untrainable_paths("gemma4-26b", gemma4.Gemma4DecoderLayer))


# The tests below call private helpers of gemma4_vision.
# pylint: disable=protected-access


def _finite_cb(in_lo=-2.5, in_hi=2.5, out_lo=-4.0, out_hi=4.0):
  cb = gemma4_vision._ClipBounds()
  cb.input_min.value = jnp.asarray(in_lo, jnp.float32)
  cb.input_max.value = jnp.asarray(in_hi, jnp.float32)
  cb.output_min.value = jnp.asarray(out_lo, jnp.float32)
  cb.output_max.value = jnp.asarray(out_hi, jnp.float32)
  return cb


class ClipMathTest(unittest.TestCase):

  def test_clip_bounds_are_untrainable_params(self):
    cb = gemma4_vision._ClipBounds()
    self.assertEqual(optimizers.untrainable_paths(cb), {"input_min", "input_max", "output_min", "output_max"})

  def test_clip_in_matches_jnp_clip(self):
    cb = _finite_cb()
    x = (jax.random.normal(jax.random.PRNGKey(0), (5, 17)) * 6.0).astype(jnp.float32)
    self.assertTrue(bool(jnp.array_equal(gemma4_vision._clip_in(x, cb), jnp.clip(x, -2.5, 2.5))))

  def test_clip_out_matches_jnp_clip(self):
    cb = _finite_cb()
    x = (jax.random.normal(jax.random.PRNGKey(1), (5, 17)) * 6.0).astype(jnp.float32)
    self.assertTrue(bool(jnp.array_equal(gemma4_vision._clip_out(x, cb), jnp.clip(x, -4.0, 4.0))))

  def test_none_is_exact_noop(self):
    x = jax.random.normal(jax.random.PRNGKey(2), (3, 8)).astype(jnp.float32)
    self.assertTrue(bool(jnp.array_equal(gemma4_vision._clip_in(x, None), x)))
    self.assertTrue(bool(jnp.array_equal(gemma4_vision._clip_out(x, None), x)))

  def test_dtype_preserved(self):
    cb = _finite_cb()
    x = jax.random.normal(jax.random.PRNGKey(3), (4, 4)).astype(jnp.bfloat16)
    self.assertEqual(gemma4_vision._clip_in(x, cb).dtype, jnp.bfloat16)

  def test_bounds_are_stop_gradient(self):
    # The bounds are UntrainableParam, so the gradient wrt a bound is zero even when the clamp is active.
    def loss(bound_val):
      cb = gemma4_vision._ClipBounds()
      cb.input_min, cb.input_max = gemma4_vision._mk_clip_bound(-100.0), gemma4_vision._mk_clip_bound(bound_val)
      x = jnp.ones((4,), jnp.float32) * 10.0  # above the bound, so the clamp is active
      return jnp.sum(gemma4_vision._clip_in(x, cb))

    g = jax.grad(loss)(jnp.asarray(2.5, jnp.float32))
    self.assertEqual(float(g), 0.0)


class VisionStdTest(unittest.TestCase):

  def test_std_bias_and_std_scale_are_untrainable(self):
    config = _init_gate_config([])
    mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("data",))
    encoder = nnx.eval_shape(lambda: gemma4_vision.Gemma4VisionEncoderLayer(config, mesh, rngs=nnx.Rngs(0)))
    self.assertLessEqual({"std_bias", "std_scale"}, optimizers.untrainable_paths(encoder))


def _init_gate_config(overrides):
  """A gemma4-e2b multimodal config with the given overrides."""
  argv = [
      "test",
      _BASE_CONFIG_PATH,
      "model_name=gemma4-e2b",
      "use_multimodal=true",
      "override_model_config=true",
      "tokenizer_path=/tmp/unused",
      "per_device_batch_size=1",
      "scan_layers=false",
      "enable_checkpointing=false",
      "run_name=gate_test",
      "steps=1",
      "skip_jax_distributed_system=true",
  ] + overrides
  return pyconfig.initialize(argv)


class Gemma4MmContractGateTest(unittest.TestCase):

  def test_valid_e2b_mm_config_builds(self):
    cfg = _init_gate_config([])
    self.assertEqual(cfg.model_name, "gemma4-e2b")
    self.assertTrue(cfg.use_multimodal)
    self.assertTrue(cfg.use_clipped_linears_for_vit)

  def test_fused_qkv_hard_fails(self):
    with self.assertRaises(Exception):
      _init_gate_config(["fused_qkv=true"])

  def test_fused_mlp_hard_fails(self):
    with self.assertRaises(Exception):
      _init_gate_config(["fused_mlp=true"])

  def test_clipped_linears_off_under_mm_hard_fails(self):
    with self.assertRaises(Exception):
      _init_gate_config(["use_clipped_linears_for_vit=false"])

  def test_packing_hard_fails(self):
    # Only multimodal SFT loads images; packing there is rejected, as for every multimodal model.
    with self.assertRaisesRegex(Exception, "packing"):
      _init_gate_config(["use_sft=true", "sft_train_on_completion_only=true", "packing=true"])

  def test_text_only_keeps_packing(self):
    for model in ("gemma4-e2b", "gemma4-e4b"):
      for packing in ({}, {"packing": True}):
        config = pyconfig.initialize(["", _BASE_CONFIG_PATH], model_name=model, scan_layers=False, **packing)
        self.assertTrue(config.packing, msg=f"{model} {packing}")


# A clip bound that every projection of the tiny tower reaches.
_TIGHT_CLIP = 0.5


def _tiny_vision_encoder(vision_output_length=4):
  """A one-block E2B vision tower with unset clip bounds, and its config."""
  config = _init_gate_config(
      [
          "hidden_size_for_vit=8",
          "intermediate_size_for_vit=16",
          "num_hidden_layers_for_vit=1",
          "num_attention_heads_for_vit=2",
          "patch_size_for_vit=2",
          f"vision_output_length={vision_output_length}",
          "num_position_embeddings_for_vit=8",
      ]
  )
  mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("data",))
  return config, gemma4_vision.Gemma4VisionEncoderLayer(config, mesh, rngs=nnx.Rngs(0))


def _set_clip_bounds(module, limit):
  for _, node in nnx.iter_graph(module):
    if isinstance(node, gemma4_vision._ClipBounds):
      node.input_min.value, node.input_max.value = jnp.float32(-limit), jnp.float32(limit)
      node.output_min.value, node.output_max.value = jnp.float32(-limit), jnp.float32(limit)


def _grid_positions(width, height):
  """(x, y) of every patch of a `width` x `height` image, row by row."""
  return [[x, y] for y in range(height) for x in range(width)]


@nnx.jit
def _encode(encoder, patches, positions):
  return encoder(patches, deterministic=True, image_position_ids=positions)


class Gemma4VisionPaddedPatchTest(unittest.TestCase):
  """The padded-patch path of the vision tower."""

  def setUp(self):
    self.config, self.encoder = _tiny_vision_encoder()
    _set_clip_bounds(self.encoder, _TIGHT_CLIP)

    # Two images of 16 patches: a full 4x4 image, and a 4x2 image followed by 8 padded patches.
    patch_dim = self.config.patch_size_for_vit**2 * self.config.num_channels_for_vit
    self.patches = jax.random.uniform(jax.random.PRNGKey(0), (1, 2, 16, patch_dim))
    self.positions = jnp.array([[_grid_positions(4, 4), _grid_positions(4, 2) + [[-1, -1]] * 8]])
    self.is_pad = (self.positions == -1).all(axis=-1)

  def test_token_mask_marks_the_tokens_that_hold_real_patches(self):
    # Two images of 16 patches: a full 4x4 image, and a 4x2 image followed by 8 padded patches.
    positions = jnp.array([[_grid_positions(4, 4), _grid_positions(4, 2) + [[-1, -1]] * 8]])

    # Pooled 2x2 to 4 tokens, the 4x2 image fills the top two; not pooled, one token per patch.
    for num_tokens, expected in ((4, [[1, 1, 1, 1], [1, 1, 0, 0]]), (16, [[1] * 16, [1] * 8 + [0] * 8])):
      _, encoder = _tiny_vision_encoder(vision_output_length=num_tokens)
      image_masks = encoder.image_token_mask(positions)

      # One row per image, [B * N, K], in the integer type that merge_mm_embeddings sorts by.
      self.assertEqual(image_masks.dtype, jnp.int32)
      np.testing.assert_array_equal(image_masks, expected)

  def test_padded_patch_values_do_not_change_the_output(self):
    other_patches = jnp.where(self.is_pad[..., None], 7.0, self.patches)

    image_embeddings = _encode(self.encoder, self.patches, self.positions)
    other_embeddings = _encode(self.encoder, other_patches, self.positions)

    np.testing.assert_array_equal(image_embeddings, other_embeddings)

  def test_valid_patches_do_not_attend_to_padded_patches(self):
    # The 4x2 image alone, without padded patches, on a tower with the same weights and half the output length.
    _, unpadded_encoder = _tiny_vision_encoder(vision_output_length=2)
    nnx.update(unpadded_encoder, nnx.state(self.encoder))

    image_embeddings = _encode(self.encoder, self.patches, self.positions)
    unpadded_embeddings = _encode(unpadded_encoder, self.patches[0, 1, :8][None], self.positions[0, 1, :8][None])

    np.testing.assert_allclose(image_embeddings[0, 1, :2], unpadded_embeddings[0, 0], rtol=1e-5, atol=1e-6)

  def test_every_clip_bound_clamps_its_projection(self):
    _set_clip_bounds(self.encoder, 1e4)
    unclamped_embeddings = _encode(self.encoder, self.patches, self.positions)

    clip_bounds = [
        (path, node) for path, node in nnx.iter_graph(self.encoder) if isinstance(node, gemma4_vision._ClipBounds)
    ]
    # Four attention projections and three MLP projections.
    self.assertEqual(len(clip_bounds), 7)
    for path, node in clip_bounds:
      for name in ("input_min", "input_max", "output_min", "output_max"):
        bound = getattr(node, name)
        loose = bound.value
        # Same placement as the old bound, or _encode recompiles.
        bound.value = jax.device_put(jnp.float32(-_TIGHT_CLIP if name.endswith("min") else _TIGHT_CLIP), loose.sharding)
        clamped_embeddings = _encode(self.encoder, self.patches, self.positions)
        bound.value = loose

        self.assertFalse(jnp.array_equal(clamped_embeddings, unclamped_embeddings), f"{path}: {name} does not clamp")

  def test_nan_in_a_padded_patch_keeps_gradients_finite(self):
    patches = jnp.where(self.is_pad[..., None], jnp.nan, self.patches)

    def loss_fn(model):
      return model(patches, deterministic=True, image_position_ids=self.positions).sum()

    loss, grads = nnx.value_and_grad(loss_fn)(self.encoder)
    self.assertTrue(jnp.isfinite(loss))
    for path, grad in nnx.to_flat_state(grads):
      self.assertTrue(jnp.isfinite(grad.get_value()).all(), f"non-finite gradient at {path}")


class ClipBoundsValidationTest(unittest.TestCase):

  def test_loaded_bounds_pass(self):
    _finite_cb().validate_loaded_weights()

  def test_unset_bound_fails(self):
    with self.assertRaisesRegex(ValueError, "not finite"):
      gemma4_vision._ClipBounds().validate_loaded_weights()

  def test_infinite_bound_fails(self):
    cb = _finite_cb()
    cb.input_max.value = jnp.asarray(np.inf, jnp.float32)
    with self.assertRaisesRegex(ValueError, "input_max"):
      cb.validate_loaded_weights()

  def test_empty_range_fails(self):
    with self.assertRaisesRegex(ValueError, "empty"):
      _finite_cb(in_lo=3.0, in_hi=-3.0).validate_loaded_weights()

  def test_hook_checks_every_bound_of_the_tower(self):
    _, encoder = _tiny_vision_encoder()
    with self.assertRaisesRegex(ValueError, "layer_0/.*_clip: clip bounds .* are not finite"):
      model_creation_utils.validate_loaded_weights(encoder)

    _set_clip_bounds(encoder, 1e4)
    model_creation_utils.validate_loaded_weights(encoder)

    encoder.layer_0.mlp.down_clip.output_max.value = jnp.float32(jnp.nan)
    with self.assertRaisesRegex(ValueError, "layer_0/mlp/down_clip: clip bounds .'output_max'. are not finite"):
      model_creation_utils.validate_loaded_weights(encoder)


if __name__ == "__main__":
  unittest.main()
