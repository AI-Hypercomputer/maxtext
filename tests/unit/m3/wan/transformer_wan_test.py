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

"""Tests for the Wan 2.1 DiT transformer (`transformer_wan.py`)."""

import functools
import unittest

import pytest

pytest.importorskip("diffusers")  # maxtext.m3.models.wan needs diffusers (TPU pre-training requirements).

# pylint: disable=wrong-import-position
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np

from maxtext.m3.configs import config as config_lib
from maxtext.m3.models.wan import transformer_wan
from maxtext.m3.models.wan import utils_wan
from maxtext.m3.models.wan.transformer_wan import (
    Timesteps,
    WanAttention,
    WanModel,
    WanRotaryPosEmbed,
    WanTransformerBlock,
    get_sinusoidal_embeddings,
)

# pylint: enable=wrong-import-position

# Tiny Wan 2.1 transformer (14B: 40 layers, 40 heads x 128, ffn 13824, text_dim 4096, 16 latent channels).
_CONFIG = {
    "patch_size": (1, 2, 2),
    "num_attention_heads": 2,
    "attention_head_dim": 8,
    "in_channels": 4,
    "out_channels": 4,
    "text_dim": 16,
    "freq_dim": 16,
    "ffn_dim": 32,
    "num_layers": 2,
    "rope_max_seq_len": 32,
}
_BATCH, _FRAMES, _HEIGHT, _WIDTH, _TEXT_LEN = 2, 3, 8, 8, 7
# Splash blocks for the TPU flash tests (Tokamax `SplashConfig`; fused backward kernel).
_BLOCK_SIZES_128 = utils_wan.BlockSizes(
    block_q=128, block_kv_compute=128, block_kv=128, block_q_dkv=128, block_kv_dkv=128, block_kv_dkv_compute=128
)


def _inputs():
  latents = jax.random.normal(jax.random.key(0), (_BATCH, _CONFIG["in_channels"], _FRAMES, _HEIGHT, _WIDTH))
  timestep = jnp.array([10.0, 500.0])
  text = jax.random.normal(jax.random.key(1), (_BATCH, _TEXT_LEN, _CONFIG["text_dim"]))
  return latents, timestep, text


def _single_device_mesh():
  """The blocks constrain activations to the Wan mesh axes; a 1-device mesh makes those constraints no-ops."""
  axes = ("data", "fsdp", "context", "tensor")  # `mesh_axes` of wan2.1-t2v-14b.yml
  return jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape((1,) * len(axes)), axes)


class WanModelTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(jax.set_mesh(_single_device_mesh()))

  @parameterized.named_parameters(("scanned", True), ("unscanned", False))
  def test_output_has_latent_shape(self, scan_layers):
    model = WanModel(rngs=nnx.Rngs(0), scan_layers=scan_layers, **_CONFIG)
    latents, timestep, text = _inputs()
    out = model(latents, timestep, text)
    self.assertEqual(out.shape, latents.shape)
    self.assertTrue(np.all(np.isfinite(np.asarray(out))))

  def test_out_channels_attribute_and_default(self):
    latents = jax.ShapeDtypeStruct((_BATCH, 6, _FRAMES, _HEIGHT, _WIDTH), jnp.float32)
    timestep = jax.ShapeDtypeStruct((_BATCH,), jnp.float32)
    text = jax.ShapeDtypeStruct((_BATCH, _TEXT_LEN, _CONFIG["text_dim"]), jnp.float32)

    def _explicit_init_and_call(x, t, txt):
      model = WanModel(rngs=nnx.Rngs(0), **{**_CONFIG, "in_channels": 6, "out_channels": 4})
      return model, model(x, t, txt)

    explicit, out = nnx.eval_shape(_explicit_init_and_call, latents, timestep, text)
    self.assertEqual(explicit.out_channels, 4)
    self.assertEqual(out.shape, (_BATCH, 4, _FRAMES, _HEIGHT, _WIDTH))
    default = nnx.eval_shape(lambda: WanModel(rngs=nnx.Rngs(0), **{**_CONFIG, "in_channels": 6, "out_channels": None}))
    self.assertEqual(default.out_channels, 6)

  def test_output_depends_on_timestep_and_text(self):
    model = WanModel(rngs=nnx.Rngs(0), **_CONFIG)
    latents, timestep, text = _inputs()
    out = np.asarray(model(latents, timestep, text))
    np.testing.assert_allclose(np.asarray(model(latents, timestep, text)), out)  # deterministic
    self.assertFalse(np.allclose(np.asarray(model(latents, timestep + 100.0, text)), out))
    self.assertFalse(np.allclose(np.asarray(model(latents, timestep, text + 1.0)), out))

  @parameterized.named_parameters(("scanned", True), ("unscanned", False))
  def test_remat_policy_keeps_output_and_gradients(self, scan_layers):
    """`remat_policy` (per-layer `nnx.remat`) changes memory, not math, and keeps the parameter paths."""
    latents, timestep, text = _inputs()
    plain = WanModel(rngs=nnx.Rngs(0), scan_layers=scan_layers, **_CONFIG)
    rematted = WanModel(
        rngs=nnx.Rngs(0), scan_layers=scan_layers, remat_policy=jax.checkpoint_policies.nothing_saveable, **_CONFIG
    )

    def loss(model):
      return jnp.sum(model(latents, timestep, text) ** 2)

    plain_loss, plain_grads = nnx.value_and_grad(loss)(plain)
    remat_loss, remat_grads = nnx.value_and_grad(loss)(rematted)
    np.testing.assert_allclose(np.asarray(remat_loss), np.asarray(plain_loss), rtol=1e-6)
    plain_flat, remat_flat = nnx.to_flat_state(plain_grads), nnx.to_flat_state(remat_grads)
    self.assertEqual([path for path, _ in plain_flat], [path for path, _ in remat_flat])
    for (path, a), (_, b) in zip(plain_flat, remat_flat):
      # Recomputation reorders float ops: ~1e-5 noise relative to the gradients' scale (up to ~1e2 here).
      np.testing.assert_allclose(np.asarray(b[...]), np.asarray(a[...]), rtol=1e-4, atol=1e-4, err_msg=str(path))

  @parameterized.named_parameters(("scanned", True), ("unscanned", False))
  def test_remat_policy_with_dropout(self, scan_layers):
    """Remat + dropout in training mode: the per-layer `rngs` are lifted into the checkpoint (same masks as no remat)."""
    latents, timestep, text = _inputs()

    def loss(model, seed):
      out = model(latents, timestep, text, deterministic=False, rngs=nnx.Rngs(dropout=seed))
      return jnp.sum(out**2)

    def model(remat_policy):
      return WanModel(rngs=nnx.Rngs(0), scan_layers=scan_layers, dropout=0.5, remat_policy=remat_policy, **_CONFIG)

    rematted = model(jax.checkpoint_policies.nothing_saveable)
    remat_loss, remat_grads = nnx.value_and_grad(loss)(rematted, 3)
    self.assertTrue(all(np.all(np.isfinite(np.asarray(g[...]))) for _, g in nnx.to_flat_state(remat_grads)))
    np.testing.assert_allclose(np.asarray(remat_loss), np.asarray(loss(model(None), 3)), rtol=1e-6)
    self.assertNotEqual(float(remat_loss), float(loss(rematted, 4)))  # dropout is active

  def test_per_token_timestep_preserves_image_embeddings(self):
    """2D per-token timestep must preserve `encoder_hidden_states_image` and match 1D when constant."""
    model = WanModel(rngs=nnx.Rngs(0), image_dim=8, scan_layers=False, **_CONFIG)
    latents, t_1d, text = _inputs()
    t_2d = jnp.broadcast_to(t_1d[:, None], (_BATCH, _FRAMES * (_HEIGHT // 2) * (_WIDTH // 2)))
    img = jax.random.normal(jax.random.key(10), (_BATCH, 4, 8))
    out_2d = np.asarray(model(latents, t_2d, text, encoder_hidden_states_image=img))
    np.testing.assert_allclose(
        out_2d, np.asarray(model(latents, t_1d, text, encoder_hidden_states_image=img)), rtol=1e-5, atol=1e-5
    )
    self.assertFalse(np.allclose(out_2d, np.asarray(model(latents, t_2d, text, encoder_hidden_states_image=img + 1.0))))


class EmbeddingTest(unittest.TestCase):

  def test_rotary_pos_embed_has_one_row_per_patch(self):
    rope = WanRotaryPosEmbed(attention_head_dim=8, patch_size=(1, 2, 2), max_seq_len=32)
    freqs = rope(jnp.zeros((1, _FRAMES, _HEIGHT, _WIDTH, 4)))  # channels-last video
    num_patches = _FRAMES * (_HEIGHT // 2) * (_WIDTH // 2)
    self.assertEqual(freqs.shape[:3], (1, 1, num_patches))

  def test_sinusoidal_embeddings(self):
    emb = get_sinusoidal_embeddings(jnp.array([0.0, 1.0, 999.0]), embedding_dim=16)
    self.assertEqual(emb.shape, (3, 16))
    self.assertTrue(np.all(np.abs(np.asarray(emb)) <= 1.0 + 1e-6))
    self.assertFalse(np.allclose(np.asarray(emb[0]), np.asarray(emb[1])))

  def test_timesteps_forwards_scale(self):
    """Verifies Timesteps forwards `self.scale` to `get_sinusoidal_embeddings`."""
    t = jnp.array([0.5, 2.0], dtype=jnp.float32)
    proj = Timesteps(dim=16, flip_sin_to_cos=True, freq_shift=0.0, scale=1000)
    actual = np.asarray(proj(t))
    expected = get_sinusoidal_embeddings(t, embedding_dim=16, flip_sin_to_cos=True, freq_shift=0.0, scale=1000)
    np.testing.assert_allclose(actual, np.asarray(expected), rtol=1e-6, atol=1e-6)

  def test_image_tokens_len(self):
    """Wan 2.1 I2V's 257 CLIP tokens are padded for flash attention only; the attention split uses the same length."""
    self.assertEqual(transformer_wan.image_tokens_len(257, 128, 0), 384)
    self.assertEqual(transformer_wan.image_tokens_len(257, 256, 0), 512)
    self.assertEqual(transformer_wan.image_tokens_len(256, 256, 0), 256)
    self.assertEqual(transformer_wan.image_tokens_len(257, 128, 4096), 257)  # below flash_min_seq_length: unpadded

  def test_image_embedding_pads_to_image_tokens_len(self):
    """`WanImageEmbedding` emits exactly `image_tokens_len` tokens, masking the padding only when it pads."""
    for flash_min_seq_length, expected_len in ((0, 128), (4096, 5)):
      with self.subTest(flash_min_seq_length=flash_min_seq_length):
        embedder = transformer_wan.WanImageEmbedding(
            rngs=nnx.Rngs(0),
            in_features=8,
            out_features=16,
            dtype=jnp.float32,
            weights_dtype=jnp.float32,
            precision=None,
            alignment=128,
            flash_min_seq_length=flash_min_seq_length,
        )
        tokens, mask = embedder(jax.random.normal(jax.random.key(0), (2, 5, 8)))
        self.assertEqual(tokens.shape, (2, expected_len, 16))
        self.assertEqual(expected_len, transformer_wan.image_tokens_len(5, 128, flash_min_seq_length))
        if expected_len == 5:
          self.assertIsNone(mask)
        else:
          np.testing.assert_array_equal(np.asarray(mask[0]), np.array([1] * 5 + [0] * 123))
          np.testing.assert_array_equal(np.asarray(tokens[:, 5:]), 0.0)


def _reference_wan_rope(head_dim, max_seq_len, frames, height, width, theta=10000.0):
  """NumPy port of diffusers' `WanRotaryPosEmbed`: complex freqs, (t, h, w) channel split, (f, h, w) token order."""
  h_dim = w_dim = 2 * (head_dim // 6)
  t_dim = head_dim - h_dim - w_dim
  per_axis = []
  for dim in (t_dim, h_dim, w_dim):
    inv_freq = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64)[: dim // 2] / dim))
    per_axis.append(np.exp(1j * np.outer(np.arange(max_seq_len), inv_freq)))
  f = np.broadcast_to(per_axis[0][:frames, None, None, :], (frames, height, width, t_dim // 2))
  h = np.broadcast_to(per_axis[1][None, :height, None, :], (frames, height, width, h_dim // 2))
  w = np.broadcast_to(per_axis[2][None, None, :width, :], (frames, height, width, w_dim // 2))
  return np.concatenate([f, h, w], axis=-1).reshape((1, 1, frames * height * width, head_dim // 2))


def _reference_apply_rotary_emb(x, freqs):
  """diffusers' `apply_rotary_emb`: consecutive (even, odd) channel pairs are complex numbers rotated by `freqs`."""
  x_complex = x[..., 0::2] + 1j * x[..., 1::2]
  rotated = x_complex * freqs
  return np.stack([rotated.real, rotated.imag], axis=-1).reshape(x.shape)


class RopeLayoutTest(unittest.TestCase):
  """RoPE must match diffusers' layout; a wrong (t, h, w) split, token order or channel pairing fails here."""

  _HEAD_DIM, _MAX_SEQ_LEN = 24, 16  # t / h / w get 8 / 8 / 8 channels
  _FRAMES, _HEIGHT, _WIDTH = 3, 8, 12  # after a (1, 2, 2) patch: 3 x 4 x 6 tokens

  def test_rotary_pos_embed_matches_diffusers_layout(self):
    rope = WanRotaryPosEmbed(attention_head_dim=self._HEAD_DIM, patch_size=(1, 2, 2), max_seq_len=self._MAX_SEQ_LEN)
    freqs = np.asarray(rope(jnp.zeros((1, self._FRAMES, self._HEIGHT, self._WIDTH, 4))))
    expected = _reference_wan_rope(self._HEAD_DIM, self._MAX_SEQ_LEN, self._FRAMES, self._HEIGHT // 2, self._WIDTH // 2)
    np.testing.assert_allclose(freqs, expected, rtol=1e-5, atol=1e-6)

  def test_attention_rope_rotates_channel_pairs(self):
    attn = WanAttention(rngs=nnx.Rngs(0), query_dim=48, heads=2, dim_head=self._HEAD_DIM, attention_kernel="dot_product")
    num_tokens = self._FRAMES * (self._HEIGHT // 2) * (self._WIDTH // 2)
    freqs = _reference_wan_rope(self._HEAD_DIM, self._MAX_SEQ_LEN, self._FRAMES, self._HEIGHT // 2, self._WIDTH // 2)
    rng = np.random.default_rng(0)
    xq = rng.standard_normal((2, 2, num_tokens, self._HEAD_DIM)).astype(np.float32)  # (batch, heads, length, head_dim)
    xk = rng.standard_normal((2, 2, num_tokens, self._HEAD_DIM)).astype(np.float32)
    q_out, k_out = attn._apply_rope(jnp.asarray(xq), jnp.asarray(xk), jnp.asarray(freqs, jnp.complex64))  # pylint: disable=protected-access
    np.testing.assert_allclose(np.asarray(q_out), _reference_apply_rotary_emb(xq, freqs), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(k_out), _reference_apply_rotary_emb(xk, freqs), rtol=1e-5, atol=1e-5)

  def test_host_float64_tables_and_start_frame_offset(self):
    # Opt-ins used by LingBot-World (causal chunks): defaults keep the float32 tables and frame 0.
    rope_32 = WanRotaryPosEmbed(attention_head_dim=self._HEAD_DIM, patch_size=(1, 2, 2), max_seq_len=self._MAX_SEQ_LEN)
    rope_64 = WanRotaryPosEmbed(
        attention_head_dim=self._HEAD_DIM, patch_size=(1, 2, 2), max_seq_len=self._MAX_SEQ_LEN, host_float64=True
    )
    grid = jnp.zeros((1, self._FRAMES, self._HEIGHT, self._WIDTH, 4))
    expected = _reference_wan_rope(self._HEAD_DIM, self._MAX_SEQ_LEN, self._FRAMES, self._HEIGHT // 2, self._WIDTH // 2)
    np.testing.assert_array_equal(np.asarray(rope_32(grid, start_frame=0)), np.asarray(rope_32(grid)))
    np.testing.assert_allclose(np.asarray(rope_64(grid)), expected.astype(np.complex64), rtol=0, atol=1e-7)
    # A chunk starting at frame 2 gets frames 2..4 of a 5-frame grid (traced offset, as inside `jit`).
    tokens_per_frame = (self._HEIGHT // 2) * (self._WIDTH // 2)
    offset = jax.jit(lambda s: rope_64(grid, start_frame=s))(jnp.int32(2))
    longer = rope_64(jnp.zeros((1, self._FRAMES + 2, self._HEIGHT, self._WIDTH, 4)))
    np.testing.assert_array_equal(np.asarray(offset), np.asarray(longer[:, :, 2 * tokens_per_frame :]))

  def test_fp32_layer_norm_two_pass_variance(self):
    x = jnp.asarray(30.0 + 3.0 * np.random.default_rng(0).standard_normal((2, 5, 64)), jnp.float32)
    x64 = np.asarray(x, np.float64)
    centered = x64 - x64.mean(-1, keepdims=True)
    expected = centered / np.sqrt((centered**2).mean(-1, keepdims=True) + 1e-6)
    two_pass = transformer_wan.FP32LayerNorm(nnx.Rngs(0), 64, 1e-6, False, use_fast_variance=False)
    np.testing.assert_allclose(np.asarray(two_pass(x)), expected, rtol=0, atol=2e-6)

  def test_time_text_embedding_text_embedder_dtype_overrides(self):
    emb = transformer_wan.WanTimeTextImageEmbedding(
        rngs=nnx.Rngs(0),
        dim=32,
        time_freq_dim=16,
        time_proj_dim=192,
        text_embed_dim=24,
        dtype=jnp.float32,
        weights_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        text_embedder_dtype=jnp.bfloat16,
        text_embedder_weights_dtype=jnp.bfloat16,
        text_embedder_precision=jax.lax.Precision.DEFAULT,
    )
    self.assertEqual(emb.time_embedder.linear_1.kernel.value.dtype, jnp.float32)
    self.assertEqual(emb.time_proj.kernel.value.dtype, jnp.float32)
    self.assertEqual(emb.text_embedder.linear_1.kernel.value.dtype, jnp.bfloat16)
    self.assertEqual(emb.text_embedder.linear_2.kernel.value.dtype, jnp.bfloat16)
    temb, tproj, text_out, img_out, attn_mask = emb(
        timestep=jnp.array([500.0], dtype=jnp.float32),
        encoder_hidden_states=jnp.ones((1, 4, 24), dtype=jnp.bfloat16),
    )
    self.assertEqual(temb.dtype, jnp.float32)
    self.assertEqual(tproj.dtype, jnp.float32)
    self.assertEqual(text_out.dtype, jnp.bfloat16)
    self.assertIsNone(img_out)
    self.assertIsNone(attn_mask)

  def test_attention_rope_bfloat16_uses_float32_precision(self):
    attn = WanAttention(rngs=nnx.Rngs(0), query_dim=48, heads=2, dim_head=self._HEAD_DIM, attention_kernel="dot_product")
    num_tokens = self._FRAMES * (self._HEIGHT // 2) * (self._WIDTH // 2)
    freqs = _reference_wan_rope(self._HEAD_DIM, self._MAX_SEQ_LEN, self._FRAMES, self._HEIGHT // 2, self._WIDTH // 2)
    xq = jnp.asarray(np.random.default_rng(7).standard_normal((2, 2, num_tokens, self._HEAD_DIM)), dtype=jnp.bfloat16)
    q_out, _ = attn._apply_rope(xq, xq, jnp.asarray(freqs, jnp.complex64))  # pylint: disable=protected-access
    ref_q = _reference_apply_rotary_emb(np.asarray(xq, np.float32), freqs)
    self.assertEqual(q_out.dtype, jnp.bfloat16)
    # 1 bf16 ULP (~8e-3 at max |x| ~ 3); naive bf16-cast rotation exceeds 2e-2.
    self.assertLess(float(np.max(np.abs(np.asarray(q_out, np.float32) - ref_q))), 1.5e-2)

  def test_attention_norm_k_uses_eps(self):
    attn = WanAttention(rngs=nnx.Rngs(0), query_dim=16, heads=2, dim_head=8, eps=1e-2, attention_kernel="dot_product")
    self.assertEqual(attn.norm_k.epsilon, 1e-2)


class _Identity(nnx.Module):

  def __call__(self, hidden_states, *args, **kwargs):
    return hidden_states


class _Zeros(nnx.Module):

  def __call__(self, hidden_states, *args, **kwargs):
    return jnp.zeros_like(hidden_states)


def _layer_norm(x, eps=1e-6):
  mean = x.mean(axis=-1, keepdims=True)
  var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
  return (x - mean) / np.sqrt(var + eps)


class ModulationOrderTest(unittest.TestCase):
  """The six AdaLN chunks must be (shift, scale, gate) for self-attention, then (shift, scale, gate) for the FFN.

  Self-attention and the FFN are replaced by identities and cross-attention by zeros, so the block output is a
  closed-form function of the six chunks; distinct per-chunk values make any reordering change the result.
  """

  def test_chunk_order_matches_diffusers(self):
    dim, length = 16, 5
    with jax.set_mesh(_single_device_mesh()):
      block = WanTransformerBlock(rngs=nnx.Rngs(0), dim=dim, ffn_dim=32, num_heads=2, cross_attn_norm=True)
      block.attn1, block.attn2, block.ffn = _Identity(), _Zeros(), _Identity()
      rng = np.random.default_rng(0)
      table = rng.standard_normal((1, 6, dim)).astype(np.float32)
      block.adaln_scale_shift_table.value = jnp.asarray(table)
      temb = (0.1 * rng.standard_normal((1, 6, dim))).astype(np.float32)
      x = rng.standard_normal((1, length, dim)).astype(np.float32)
      out = block(jnp.asarray(x), jnp.zeros((1, 3, dim)), jnp.asarray(temb), rotary_emb=None)

    shift_msa, scale_msa, gate_msa, c_shift, c_scale, c_gate = np.split(  # pylint: disable=unbalanced-tuple-unpacking
        table + temb, 6, axis=1
    )
    h = x + gate_msa * (_layer_norm(x) * (1 + scale_msa) + shift_msa)  # self-attention = identity
    h = h + 0.0  # cross-attention = zeros
    h = h + c_gate * (_layer_norm(h) * (1 + c_scale) + c_shift)  # FFN = identity
    np.testing.assert_allclose(np.asarray(out), h, rtol=1e-5, atol=1e-5)


@pytest.mark.tpu_only
class FlashAttentionEquivalenceTest(unittest.TestCase):
  """`attention="flash"` (the yml's setting; Splash kernel, TPU only) matches `dot_product` on the same weights."""

  def test_flash_matches_dot_product(self):
    # Splash needs 128-aligned blocks: 2 x 8 x 8 = 128 video tokens and 128 text tokens.
    latents = jax.random.normal(jax.random.key(0), (1, _CONFIG["in_channels"], 2, 16, 16))
    timestep = jnp.array([500.0])
    text = jax.random.normal(jax.random.key(1), (1, 128, _CONFIG["text_dim"]))
    block_sizes = _BLOCK_SIZES_128
    # Full-precision matmuls: TPU's default float32 matmul precision (bf16 passes) alone differs by ~1e-2.
    with jax.set_mesh(_single_device_mesh()), jax.default_matmul_precision("float32"):
      dot = WanModel(rngs=nnx.Rngs(0), attention="dot_product", scan_layers=False, **_CONFIG)
      rules = config_lib.initialize(["", utils_wan.WAN21_CONFIG_PATH], unittest=True).device.logical_axis_rules
      flash = WanModel(
          rngs=nnx.Rngs(0),
          attention="flash",
          flash_min_seq_length=0,  # use the kernel for the short test sequences too
          flash_block_sizes=block_sizes,
          sharding=utils_wan.WanSharding.from_rules(rules),
          scan_layers=False,
          **_CONFIG,
      )
      nnx.update(flash, nnx.state(dot, nnx.Param))
      expected = np.asarray(dot(latents, timestep, text))
      # Under jit, as in the pipeline: eager `with_sharding_constraint` rejects single-device inputs.
      actual = np.asarray(nnx.jit(lambda model, *args: model(*args))(flash, latents, timestep, text))
    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)


def _rel_l2(actual, expected):
  actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
  return float(np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-30))


# Tiny Wan transformer with the `wan_flash` kernels' head_dim 128; 2 x 10 x 12 latents -> 2 x 5 x 6 = 60 video
# tokens, which `WanModel` pads once to the kernel's length (`pad_tokens_for_wan_flash`) and slices off before the head.
_WAN_FLASH_CONFIG = {
    "attention_head_dim": 128,
    "cross_attn_norm": True,
    "eps": 1e-6,
    "ffn_dim": 512,
    "freq_dim": 32,
    "in_channels": 4,
    "num_attention_heads": 2,
    "num_layers": 2,
    "out_channels": 4,
    "patch_size": [1, 2, 2],
    "qk_norm": "rms_norm_across_heads",
    "rope_max_seq_len": 64,
    "text_dim": 64,
}


@pytest.mark.tpu_only
class WanFlashModelTest(parameterized.TestCase):
  """`attention="wan_flash"` (the `fixed_max_flash_attention` / `short_kv_cross_attention` kernels, TPU only)
  matches `dot_product` on the same weights: output and parameter gradients."""

  @parameterized.named_parameters(
      ("pad_tokens_once", True, 0),
      ("pad_in_kernel", False, 0),
      # Self attention falls back to dot_product (sequences < flash_min_seq_length) after WanModel padded the tokens:
      # the fallback must mask the padding too.
      ("padded_fallback", True, 10**6),
  )
  def test_matches_dot_product(self, pad_tokens, flash_min_seq_length):
    latents = jax.random.normal(jax.random.key(0), (2, _WAN_FLASH_CONFIG["in_channels"], 2, 10, 12))
    timestep = jnp.array([500.0, 20.0])
    text = jax.random.normal(jax.random.key(1), (2, 32, _WAN_FLASH_CONFIG["text_dim"]))
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), utils_wan.WAN_MESH_AXES)
    sharding = utils_wan.WanSharding.from_rules(
        config_lib.initialize(["", utils_wan.WAN21_CONFIG_PATH], unittest=True).device.logical_axis_rules
    )
    with jax.set_mesh(mesh):
      dot = WanModel(rngs=nnx.Rngs(0), attention="dot_product", sharding=sharding, scan_layers=False, **_WAN_FLASH_CONFIG)
      fast = WanModel(
          rngs=nnx.Rngs(0),
          attention="wan_flash",
          flash_min_seq_length=flash_min_seq_length,
          pad_tokens_for_wan_flash=pad_tokens,
          sharding=sharding,
          scan_layers=False,
          **_WAN_FLASH_CONFIG,
      )
      nnx.update(fast, nnx.state(dot, nnx.Param))

      @nnx.jit
      def loss_and_grads(model):
        def loss(model):
          out = model(latents, timestep, text)
          return jnp.mean(jnp.square(out.astype(jnp.float32))), out

        return nnx.value_and_grad(loss, has_aux=True)(model)

      (_, out_ref), grads_ref = loss_and_grads(dot)
      (_, out), grads = loss_and_grads(fast)
    self.assertEqual(out.shape, latents.shape)
    self.assertLess(_rel_l2(out, out_ref), 2e-2)
    for (path, g), (_, g_ref) in zip(nnx.to_flat_state(grads), nnx.to_flat_state(grads_ref)):
      self.assertLess(_rel_l2(g[...], g_ref[...]), 5e-2, str(path))


# --- Attention kernels (`_apply_attention`): Tokamax dot-product and Splash flash attention ---

_MESH_AXES = utils_wan.WAN_MESH_AXES
# Resolved specs as the kernels get them: q sequence-sharded over `context`, KV whole on every shard (flash layout).
_Q_SPEC = P("data", "tensor", "context", None)
_KV_FULL = P("data", "tensor", None, None)
_OUT_SPEC = P("data", "context", "tensor")
_ATTN_BATCH, _ATTN_HEADS = 2, 4


def _attn_qkv(seq_len, head_dim=128, kv_len=None):
  """Random [B, H, S, D] float32 q, k, v (k unscaled: `_apply_attention` applies `scale`)."""
  rng = np.random.default_rng(0)
  q = rng.standard_normal((_ATTN_BATCH, _ATTN_HEADS, seq_len, head_dim), dtype=np.float32)
  k, v = (rng.standard_normal((_ATTN_BATCH, _ATTN_HEADS, kv_len or seq_len, head_dim), dtype=np.float32) for _ in "kv")
  return q, k, v


def _attn_reference(q, k, v, keep=None):
  """NumPy softmax(q k^T / sqrt(D)) v for [B, H, S, D] inputs and a [B, K] keep mask, as [B, S, H * D]."""
  logits = np.einsum("bhqd,bhkd->bhqk", q.astype(np.float64), k.astype(np.float64)) * q.shape[-1] ** -0.5
  if keep is not None:
    logits = np.where(keep[:, None, None, :], logits, -np.inf)
  probs = np.exp(logits - logits.max(-1, keepdims=True))
  probs /= probs.sum(-1, keepdims=True)
  out = np.einsum("bhqk,bhkd->bhqd", probs, v.astype(np.float64))
  b, h, s, d = out.shape
  return out.transpose(0, 2, 1, 3).reshape(b, s, h * d)


def _attend(q, k, v, attention_kernel, block_sizes=None, attention_mask=None, use_memory_efficient_attention=False, **kw):
  return transformer_wan._apply_attention(  # pylint: disable=protected-access
      jnp.asarray(q),
      jnp.asarray(k),
      jnp.asarray(v),
      heads=_ATTN_HEADS,
      attention_kernel=attention_kernel,
      flash_min_seq_length=0,
      use_memory_efficient_attention=use_memory_efficient_attention,
      scale=(q.shape[-1] if q.ndim == 4 else q.shape[-1] // _ATTN_HEADS) ** -0.5,
      dtype=jnp.float32,
      q_spec=_Q_SPEC,
      kv_spec=_KV_FULL,
      flash_block_sizes=block_sizes,
      attention_mask=attention_mask,
      **kw,
  )


class SplashHelpersTest(unittest.TestCase):
  """Splash block-size selection, padding and the segment ids that mask it."""

  def test_self_attention_returns_configured_blocks(self):
    # pylint: disable-next=protected-access
    blocks = transformer_wan._splash_block_sizes(_BLOCK_SIZES_128, 256, 256, jnp.float32)
    self.assertIs(blocks, _BLOCK_SIZES_128)

  def test_cross_attention_kv_blocks_span_the_text(self):
    # pylint: disable-next=protected-access
    blocks = transformer_wan._splash_block_sizes(_BLOCK_SIZES_128, 512, 77, jnp.float32)
    self.assertEqual((blocks.block_q, blocks.block_kv, blocks.block_kv_compute), (128, 128, 128))
    self.assertTrue(blocks.use_fused_bwd_kernel)

  def test_pad_axis(self):
    x = jnp.ones((1, 2, 100, 64))
    # pylint: disable=protected-access
    self.assertEqual(transformer_wan._pad_axis(x, 2, 128).shape, (1, 2, 128, 64))
    self.assertIs(transformer_wan._pad_axis(x, 3, 64), x)
    # pylint: enable=protected-access

  def test_padding_segment_ids(self):
    # pylint: disable=protected-access
    segment_ids = transformer_wan._padding_segment_ids(3, 4, 2, 4, attention_mask=None)
    np.testing.assert_array_equal(segment_ids.q, [1, 1, 1, 0])
    np.testing.assert_array_equal(segment_ids.kv, [1, 1, 0, 0])
    keep = jnp.asarray([[True, False], [True, True]])
    segment_ids = transformer_wan._padding_segment_ids(3, 4, 2, 4, attention_mask=keep)
    # pylint: enable=protected-access
    np.testing.assert_array_equal(segment_ids.q, [[1, 1, 1, 0]] * 2)
    np.testing.assert_array_equal(segment_ids.kv, [[1, 0, 0, 0], [1, 1, 0, 0]])

  def test_unknown_kernel_raises(self):
    q, k, v = _attn_qkv(8, head_dim=8)
    with self.assertRaisesRegex(ValueError, "Unexpected attention kernel"):
      _attend(q, k, v, "ulysses")

  def test_divisible_by_shards(self):
    n = len(jax.devices())
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()).reshape((1, 1, n, 1)), _MESH_AXES)
    divisible = transformer_wan._divisible_by_shards  # pylint: disable=protected-access
    with jax.set_mesh(mesh):
      self.assertTrue(divisible((2, 4 * n, 8), P("data", "context")))
      self.assertTrue(divisible((3, 5), P(None, None)))
      self.assertEqual(divisible((2, 4 * n + 1, 8), P("data", ("fsdp", "context"))), n == 1)


class DotProductAttentionTest(parameterized.TestCase):
  """The `dot_product` kernel (`tokamax.dot_product_attention`, runs on CPU) matches the NumPy reference."""

  @parameterized.named_parameters(
      ("bhsd", False, False),
      ("flat", True, False),
      ("memory_efficient", False, True),
  )
  def test_matches_reference(self, flat, use_memory_efficient_attention):
    q, k, v = _attn_qkv(64, head_dim=16, kv_len=48)
    if flat:  # [B, H, S, D] -> [B, S, H * D], the cross-attention layout
      q, k, v = (x.transpose(0, 2, 1, 3).reshape(_ATTN_BATCH, x.shape[2], -1) for x in (q, k, v))
    out = _attend(q, k, v, "dot_product", use_memory_efficient_attention=use_memory_efficient_attention)
    if flat:
      q, k, v = (x.reshape(_ATTN_BATCH, x.shape[1], _ATTN_HEADS, -1).transpose(0, 2, 1, 3) for x in (q, k, v))
    np.testing.assert_allclose(np.asarray(out), _attn_reference(q, k, v), rtol=1e-4, atol=1e-4)

  def test_keep_mask(self):
    q, k, v = _attn_qkv(16, head_dim=8, kv_len=12)
    keep = np.ones((_ATTN_BATCH, 12), bool)
    keep[0, 5:] = False
    out = np.asarray(_attend(q, k, v, "dot_product", attention_mask=jnp.asarray(keep)))
    np.testing.assert_allclose(out, _attn_reference(q, k, v, keep), rtol=1e-4, atol=1e-4)
    # A batch row with no valid key attends to nothing.
    keep[1] = False
    out = np.asarray(_attend(q, k, v, "dot_product", attention_mask=jnp.asarray(keep)))
    np.testing.assert_array_equal(out[1], 0)

  def test_wan_flash_fallback_with_prescaled_key(self):
    """`key_prescaled` k (softmax scale folded into the k norm) is not scaled again when wan_flash falls back."""
    q, k, v = _attn_qkv(64, head_dim=16, kv_len=48)
    scale = q.shape[-1] ** -0.5
    # use_memory_efficient_attention routes "wan_flash" to the dot-product fallback (runs on CPU).
    out = _attend(q, k * scale, v, "wan_flash", use_memory_efficient_attention=True, key_prescaled=True)
    np.testing.assert_allclose(np.asarray(out), _attn_reference(q, k, v), rtol=1e-4, atol=1e-4)

  def test_wan_flash_fallback_masks_model_padding(self):
    """With `seq_real` (WanModel padded the tokens) a fallback kernel masks the padded keys: real rows are exact."""
    q, k, v = _attn_qkv(64, head_dim=16)
    # use_memory_efficient_attention routes "wan_flash" to the dot-product fallback (runs on CPU).
    out = _attend(q, k, v, "wan_flash", use_memory_efficient_attention=True, seq_real=48)
    expected = _attn_reference(q[:, :, :48], k[:, :, :48], v[:, :, :48])
    np.testing.assert_allclose(np.asarray(out)[:, :48], expected, rtol=1e-4, atol=1e-4)


class TrainingHelpersTest(unittest.TestCase):
  """Model pieces used by the training-perf path that run on CPU."""

  def test_bf16_cotangent_barrier_is_identity(self):
    x = jax.random.normal(jax.random.key(0), (2, 8, 16), jnp.bfloat16)
    barrier = transformer_wan._bf16_cotangent_barrier  # pylint: disable=protected-access
    np.testing.assert_array_equal(np.asarray(barrier(x)), np.asarray(x))
    w = jax.random.normal(jax.random.key(1), x.shape, jnp.float32)
    grad = jax.grad(lambda x: jnp.sum(barrier(x).astype(jnp.float32) * w))(x)
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(w.astype(jnp.bfloat16)))

  def test_ffn_seq_chunks_match_unchunked(self):
    x = jax.random.normal(jax.random.key(0), (2, 12, 16))
    whole = transformer_wan.WanFeedForward(rngs=nnx.Rngs(0), dim=16, inner_dim=32, activation_fn="gelu-approximate")
    chunked = transformer_wan.WanFeedForward(
        rngs=nnx.Rngs(0), dim=16, inner_dim=32, activation_fn="gelu-approximate", seq_chunks=3
    )
    np.testing.assert_allclose(np.asarray(chunked(x)), np.asarray(whole(x)), rtol=1e-6, atol=1e-6)

  def test_wan_flash_padding_skipped_with_magcache(self):
    """`skip_blocks` (MagCache) adds an unpadded cached residual, so wan_flash does not pad the tokens there."""
    config = {**_CONFIG, "attention_head_dim": 128}  # the kernel's head_dim, where WanModel pads
    latents, timestep, text = _inputs()
    residual = jax.random.normal(jax.random.key(5), (_BATCH, _FRAMES * (_HEIGHT // 2) * (_WIDTH // 2), 256))
    with jax.set_mesh(_single_device_mesh()):
      dot = WanModel(rngs=nnx.Rngs(0), attention="dot_product", scan_layers=False, **config)
      fast = WanModel(rngs=nnx.Rngs(0), attention="wan_flash", pad_tokens_for_wan_flash=True, scan_layers=False, **config)
      self.assertTrue(fast.pad_tokens_for_wan_flash)
      expected = dot(latents, timestep, text, skip_blocks=True, cached_residual=residual)
      actual = fast(latents, timestep, text, skip_blocks=True, cached_residual=residual)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-6, atol=1e-6)

  def test_t2v_cross_attention_honors_encoder_attention_mask(self):
    """Verifies T2V WanAttention cross-attention does not discard a caller-provided encoder_attention_mask."""
    heads = _CONFIG["num_attention_heads"]
    dim_head = _CONFIG["attention_head_dim"]
    query_dim = heads * dim_head
    with jax.set_mesh(_single_device_mesh()):
      attn = WanAttention(
          rngs=nnx.Rngs(0),
          query_dim=query_dim,
          heads=heads,
          dim_head=dim_head,
          attention_kernel="dot_product",
          is_self_attention=False,
          added_kv_proj_dim=None,
      )
      q = jax.random.normal(jax.random.key(0), (1, 6, query_dim), dtype=jnp.float32)
      enc = jax.random.normal(jax.random.key(1), (1, 8, query_dim), dtype=jnp.float32)
      enc_corrupted = enc.at[:, 4:, :].add(50.0)
      mask = jnp.array([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=jnp.int32)

      out_clean = np.asarray(attn(q, encoder_hidden_states=enc, encoder_attention_mask=mask))
      out_corrupted = np.asarray(attn(q, encoder_hidden_states=enc_corrupted, encoder_attention_mask=mask))
      np.testing.assert_allclose(out_corrupted, out_clean, rtol=1e-5, atol=1e-5)

      # Negative control: omitting encoder_attention_mask must allow positions 4..7 to affect the output.
      out_unmasked = np.asarray(attn(q, encoder_hidden_states=enc_corrupted))
      self.assertGreater(float(np.max(np.abs(out_unmasked - out_corrupted))), 1e-2)


@pytest.mark.tpu_only
class TpuFlashAttentionTest(parameterized.TestCase):
  """The Splash `flash` kernel (TPU only) matches the reference on a sequence-sharded `context` mesh."""

  def test_flash(self):
    """Under `jax.set_mesh`, as in `WanModel`; 500 tokens exercise the padding."""
    context = min(4, len(jax.devices()))
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:context]).reshape((1, 1, context, 1)), _MESH_AXES)
    q, k, v = _attn_qkv(500)
    run = functools.partial(_attend, attention_kernel="flash", block_sizes=_BLOCK_SIZES_128, out_spec=_OUT_SPEC)
    with jax.set_mesh(mesh), jax.default_matmul_precision("float32"):
      out = jax.jit(run)(q, k, v)
    np.testing.assert_allclose(np.asarray(out), _attn_reference(q, k, v), rtol=2e-3, atol=2e-3)

  def test_cross_attention_with_keep_mask(self):
    context = min(4, len(jax.devices()))
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:context]).reshape((1, 1, context, 1)), _MESH_AXES)
    q, k, v = _attn_qkv(512, kv_len=77)
    keep = np.ones((_ATTN_BATCH, 77), bool)
    keep[0, 40:] = False
    run = functools.partial(_attend, attention_kernel="flash", block_sizes=_BLOCK_SIZES_128)
    with jax.set_mesh(mesh), jax.default_matmul_precision("float32"):
      out = jax.jit(run)(q, k, v, attention_mask=jnp.asarray(keep))
    np.testing.assert_allclose(np.asarray(out), _attn_reference(q, k, v, keep), rtol=2e-3, atol=2e-3)

  def test_wan_flash_cross_attention_indivisible_query_falls_back(self):
    """63 query tokens do not split over the `context` shards: wan_flash cross attention runs Splash (which pads)."""
    context = min(4, len(jax.devices()))
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:context]).reshape((1, 1, context, 1)), _MESH_AXES)
    q, k, v = _attn_qkv(63, kv_len=77)
    flat_q, flat_k, flat_v = (x.transpose(0, 2, 1, 3).reshape(_ATTN_BATCH, x.shape[2], -1) for x in (q, k, v))
    run = functools.partial(_attend, attention_kernel="wan_flash", block_sizes=_BLOCK_SIZES_128)
    with jax.set_mesh(mesh), jax.default_matmul_precision("float32"):
      out = jax.jit(run)(flat_q, flat_k, flat_v)
    np.testing.assert_allclose(np.asarray(out), _attn_reference(q, k, v), rtol=2e-3, atol=2e-3)


if __name__ == "__main__":
  unittest.main()
