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

"""Ming-Image-0.1-TinyV3 vision tower (BailingMoeV3VL `qwen3_moe_vit` + `linear_proj`) for image editing.

Pure Flax NNX port of `BailingMoeV3VLVisionModel` and the `linear_proj` projector of
`BailingMoeV3VLForConditionalGeneration` (`modeling_bailing_moe_v3_vl.py` of the public inclusionAI/Ling-3.2-air, which
uses the same vision config as TinyV3's `mllm/config.json`): a Qwen3-VL ViT without DeepStack.

* Patch embedding: Conv3d(3 -> hidden, kernel = stride = (temporal_patch 2, 16, 16), bias) on each flattened patch,
  i.e. a Linear on the `(C, T, P, P)` row. An image is repeated `temporal_patch_size` times (grid t = 1).
* Learned position table (`num_position_embeddings` = 48 x 48) bilinearly resampled to the patch grid
  (`fast_pos_embed_interpolate`), plus a 2D RoPE over half the head dim (h and w frequencies, rotate-half layout).
* `depth` pre-LayerNorm blocks (eps 1e-6): full bidirectional attention per image (qkv / proj with bias) and a
  `linear_fc1` -> gelu(tanh) -> `linear_fc2` MLP.
* Merger with `disable_merger_proj=True`: LayerNorm, then each 2 x 2 block of patches (consecutive rows, see
  `preprocess_image`) is concatenated -> `[N / 4, 4 * hidden]`.
* `linear_proj`: Linear(4 * hidden, llm hidden) -> GELU (exact) -> Linear(llm hidden, llm hidden). The embeddings are
  not L2-normalized because the checkpoint has `norm_query_embeds=False` (`BailingMMNativeForConditionalGeneration` of
  inclusionAI/LingSante-3.1-air-VL only normalizes when it is set).

Host-side helpers port the reference image preprocessing (`fetch_image` + `BailingMM2ImageProcessor`: smart resize to a
multiple of 32, CLIP mean / std, Qwen-VL patch layout) and the position-table interpolation / RoPE indices, so the
jitted model only sees static-shaped arrays.
"""

import math
from collections.abc import Sequence
from typing import Optional

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.m3.core.sharding import Sharding
from maxtext.m3.models.ming_image.text_encoder_ming import rotate_half
from maxtext.m3.models.wan.utils_wan import param_metadata

# pylint: disable=arguments-differ,too-many-positional-arguments

# `qwen3_moe_vit` vision_config of the TinyV3 mllm/config.json (also the defaults here).
VISION_DEFAULTS = {
    "depth": 27,
    "hidden_size": 1152,
    "hidden_act": "gelu_pytorch_tanh",
    "intermediate_size": 4304,
    "num_heads": 16,
    "in_channels": 3,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "num_position_embeddings": 2304,
    "disable_merger_proj": True,
    "deepstack_visual_indexes": [],
}
VISION_ROPE_THETA = 10000.0
LAYER_NORM_EPS = 1e-6

# Reference image preprocessing (TinyV3 mllm/preprocessor_config.json; `bailingmm_utils.fetch_image` defaults).
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)
MIN_PIXELS = 4 * 32 * 32
MAX_PIXELS = 16384 * 32 * 32


def vision_cfg(config: dict) -> dict:
  """The vision config with defaults: `config["vision_config"]` (mllm/config.json) or `config` itself."""
  return {**VISION_DEFAULTS, **config.get("vision_config", config)}


# ==============================================================================
# Host-side preprocessing (numpy / PIL)
# ==============================================================================


def smart_resize(
    height: int, width: int, factor: int = 32, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS
) -> tuple[int, int]:
  """`bailingmm_utils.smart_resize`: (h, w) divisible by `factor`, area in [min_pixels, max_pixels], aspect kept."""
  if max(height, width) / min(height, width) > 200:
    raise ValueError(f"Absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}.")
  h_bar = max(factor, round(height / factor) * factor)
  w_bar = max(factor, round(width / factor) * factor)
  if h_bar * w_bar > max_pixels:
    beta = math.sqrt((height * width) / max_pixels)
    h_bar = max(factor, math.floor(height / beta / factor) * factor)
    w_bar = max(factor, math.floor(width / beta / factor) * factor)
  elif h_bar * w_bar < min_pixels:
    beta = math.sqrt(min_pixels / (height * width))
    h_bar = math.ceil(height * beta / factor) * factor
    w_bar = math.ceil(width * beta / factor) * factor
  return h_bar, w_bar


def patchify_image(
    pixels: np.ndarray, patch_size: int = 16, temporal_patch_size: int = 2, merge_size: int = 2
) -> tuple[np.ndarray, tuple[int, int, int]]:
  """`BailingMM2ImageProcessor` patch layout of one normalized `[3, H, W]` image.

  The image is tiled `temporal_patch_size` times; rows are ordered (t, h / m, w / m, m_h, m_w) so the m x m patches of
  each merge block are consecutive, columns (C, T, P, P).

  Returns:
    (`[gh * gw, C * T * P * P]` float32, grid_thw `(1, gh, gw)`).
  """
  channels, height, width = pixels.shape
  gh, gw = height // patch_size, width // patch_size
  frames = np.broadcast_to(pixels[None], (temporal_patch_size, channels, height, width))
  patches = frames.reshape(
      1, temporal_patch_size, channels, gh // merge_size, merge_size, patch_size, gw // merge_size, merge_size, patch_size
  )
  patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
  flat = patches.reshape(gh * gw, channels * temporal_patch_size * patch_size * patch_size)
  return flat.astype(np.float32), (1, gh, gw)


def preprocess_image(
    image,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
    image_mean: Sequence[float] = IMAGE_MEAN,
    image_std: Sequence[float] = IMAGE_STD,
) -> tuple[np.ndarray, tuple[int, int, int]]:
  """PIL image -> (`pixel_values [N, 3 * 2 * 16 * 16]`, grid_thw), as the reference `fetch_image` + processor.

  `fetch_image` converts to RGB (alpha dropped) and resizes with PIL (bicubic) to `smart_resize(factor=32)`; the
  processor's own resize is then a no-op, followed by `/ 255` and the CLIP mean / std.
  """
  from PIL import Image  # pylint: disable=import-outside-toplevel

  image = image.convert("RGB")
  factor = patch_size * merge_size
  height, width = smart_resize(image.height, image.width, factor, min_pixels, max_pixels)
  if (height, width) != (image.height, image.width):
    image = image.resize((width, height), Image.Resampling.BICUBIC)
  pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / np.float32(255.0)
  mean = np.asarray(image_mean, np.float32)[:, None, None]
  std = np.asarray(image_std, np.float32)[:, None, None]
  return patchify_image((pixels - mean) / std, patch_size, temporal_patch_size, merge_size)


def vision_position_inputs(grid_thw: Sequence[int], num_grid_per_side: int = 48, merge_size: int = 2) -> dict:
  """Per-patch position-table taps and RoPE coordinates of one image, in the merge-block patch order.

  `pos_index` / `pos_weight` `[N, 4]` reproduce `fast_pos_embed_interpolate` (align-corners bilinear resampling of the
  learned `num_grid_per_side`^2 table); `rope_pos` `[N, 2]` is the (h, w) patch coordinate of `rot_pos_emb`.
  """
  t, h, w = (int(v) for v in grid_thw)
  side = num_grid_per_side
  h_idx = np.linspace(0, side - 1, h, dtype=np.float32)
  w_idx = np.linspace(0, side - 1, w, dtype=np.float32)
  h_floor, w_floor = h_idx.astype(np.int64), w_idx.astype(np.int64)
  h_ceil, w_ceil = np.minimum(h_floor + 1, side - 1), np.minimum(w_floor + 1, side - 1)
  dh, dw = np.meshgrid(h_idx - h_floor, w_idx - w_floor, indexing="ij")
  hf, wf = np.meshgrid(h_floor, w_floor, indexing="ij")
  hc, wc = np.meshgrid(h_ceil, w_ceil, indexing="ij")
  w11 = dh * dw
  w10 = dh - w11
  w01 = dw - w11
  w00 = 1 - dh - w01
  index = np.stack([hf * side + wf, hf * side + wc, hc * side + wf, hc * side + wc], axis=-1)  # [h, w, 4]
  weight = np.stack([w00, w01, w10, w11], axis=-1).astype(np.float32)

  def block_order(x):  # [h, w, ...] -> [(h / m) (w / m) m m, ...]
    x = x.reshape(h // merge_size, merge_size, w // merge_size, merge_size, *x.shape[2:])
    return np.swapaxes(x, 1, 2).reshape(h * w, *x.shape[4:])

  hpos, wpos = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
  rope = np.stack([hpos, wpos], axis=-1)
  return {
      "pos_index": np.tile(block_order(index), (t, 1)).astype(np.int32),
      "pos_weight": np.tile(block_order(weight), (t, 1)),
      "rope_pos": np.tile(block_order(rope), (t, 1)).astype(np.int32),
  }


# ==============================================================================
# Model
# ==============================================================================


def _linear(in_features, out_features, name, axes, *, dtype, weights_dtype, precision, rngs, sharding):
  return nnx.Linear(
      in_features,
      out_features,
      use_bias=True,
      dtype=dtype,
      param_dtype=weights_dtype,
      precision=precision,
      kernel_init=nnx.initializers.lecun_normal(),
      kernel_metadata=param_metadata(sharding, name, axes),
      bias_metadata=param_metadata(sharding, f"{name}_bias", (axes[-1],)),
      rngs=rngs,
  )


def _layer_norm(dim, name, *, weights_dtype, rngs, sharding):
  return nnx.LayerNorm(
      dim,
      epsilon=LAYER_NORM_EPS,
      dtype=jnp.float32,
      param_dtype=weights_dtype,
      use_fast_variance=False,
      scale_metadata=param_metadata(sharding, name, ("norm",)),
      bias_metadata=param_metadata(sharding, f"{name}_bias", ("norm",)),
      rngs=rngs,
  )


def vision_rope_cos_sin(rope_pos: jax.Array, head_dim: int) -> tuple[jax.Array, jax.Array]:
  """`rot_pos_emb` + `apply_rotary_pos_emb_vision`: `[N, head_dim]` float32 cos / sin, layout `[h, w, h, w]`."""
  rotary_dim = head_dim // 2
  inv_freq = 1.0 / (VISION_ROPE_THETA ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / np.float32(rotary_dim)))
  freqs = rope_pos.astype(jnp.float32)[..., None] * jnp.asarray(inv_freq, jnp.float32)  # [N, 2, rotary_dim / 2]
  freqs = freqs.reshape(freqs.shape[0], rotary_dim)  # [h freqs, w freqs]
  emb = jnp.concatenate([freqs, freqs], axis=-1)
  return jnp.cos(emb), jnp.sin(emb)


class MingVisionAttention(nnx.Module):
  """`Qwen3VLMoeVisionAttention`: full attention over one image's patches (fp32 softmax)."""

  def __init__(self, dim: int, num_heads: int, *, dtype, weights_dtype, precision, rngs, sharding=None):
    self.num_heads = num_heads
    self.head_dim = dim // num_heads
    self.precision = precision
    kw = {"dtype": dtype, "weights_dtype": weights_dtype, "precision": precision, "rngs": rngs, "sharding": sharding}
    self.qkv = _linear(dim, 3 * dim, "vision_qkv", ("embed", "heads"), **kw)
    self.proj = _linear(dim, dim, "vision_proj", ("heads", "embed"), **kw)

  def __call__(self, x: jax.Array, cos: jax.Array, sin: jax.Array, mask: Optional[jax.Array]) -> jax.Array:
    n = x.shape[0]
    q, k, v = jnp.split(self.qkv(x).reshape(n, 3, self.num_heads, self.head_dim), 3, axis=1)
    q, k, v = q[:, 0], k[:, 0], v[:, 0]  # [N, H, D]
    c, s = cos[:, None, :], sin[:, None, :]
    q32, k32 = q.astype(jnp.float32), k.astype(jnp.float32)
    q = (q32 * c + rotate_half(q32) * s).astype(q.dtype)
    k = (k32 * c + rotate_half(k32) * s).astype(k.dtype)
    scale = np.float32(self.head_dim**-0.5)
    scores = jnp.einsum("qhd,khd->hqk", q, k, precision=self.precision).astype(jnp.float32) * scale
    if mask is not None:
      scores = jnp.where(mask[None], scores, jnp.finfo(jnp.float32).min)
    weights = jax.nn.softmax(scores, axis=-1).astype(v.dtype)
    out = jnp.einsum("hqk,khd->qhd", weights, v, precision=self.precision).reshape(n, -1)
    return self.proj(out)


class MingVisionMLP(nnx.Module):
  """`Qwen3VLMoeVisionMLP`: `linear_fc2(gelu_tanh(linear_fc1(x)))`."""

  def __init__(self, dim: int, hidden: int, *, dtype, weights_dtype, precision, rngs, sharding=None):
    kw = {"dtype": dtype, "weights_dtype": weights_dtype, "precision": precision, "rngs": rngs, "sharding": sharding}
    self.linear_fc1 = _linear(dim, hidden, "vision_fc1", ("embed", "mlp"), **kw)
    self.linear_fc2 = _linear(hidden, dim, "vision_fc2", ("mlp", "embed"), **kw)

  def __call__(self, x: jax.Array) -> jax.Array:
    return self.linear_fc2(jax.nn.gelu(self.linear_fc1(x), approximate=True))


class MingVisionBlock(nnx.Module):
  """`Qwen3VLMoeVisionBlock`: pre-LayerNorm attention and MLP residuals."""

  def __init__(self, cfg: dict, *, dtype, weights_dtype, precision, rngs, sharding=None):
    dim = cfg["hidden_size"]
    kw = {"dtype": dtype, "weights_dtype": weights_dtype, "precision": precision, "rngs": rngs, "sharding": sharding}
    self.norm1 = _layer_norm(dim, "vision_norm1", weights_dtype=weights_dtype, rngs=rngs, sharding=sharding)
    self.norm2 = _layer_norm(dim, "vision_norm2", weights_dtype=weights_dtype, rngs=rngs, sharding=sharding)
    self.attn = MingVisionAttention(dim, cfg["num_heads"], **kw)
    self.mlp = MingVisionMLP(dim, cfg["intermediate_size"], **kw)
    self.dtype = dtype

  def __call__(self, x, cos, sin, mask):
    x = x + self.attn(self.norm1(x).astype(self.dtype), cos, sin, mask)
    return x + self.mlp(self.norm2(x).astype(self.dtype))


class MingVisionTransformerV3(nnx.Module):
  """`BailingMoeV3VLVisionModel` (HF `model.visual`): `[N, C*T*P*P]` patches -> `[N / m^2, m^2 * hidden]`."""

  def __init__(self, cfg: dict, *, dtype, weights_dtype, precision, rngs, sharding=None):
    if cfg["deepstack_visual_indexes"] and not cfg["disable_merger_proj"]:
      raise NotImplementedError("DeepStack vision features are not supported.")
    if not cfg["disable_merger_proj"]:
      raise NotImplementedError("Only disable_merger_proj=True (no merger MLP) is supported.")
    if cfg["hidden_act"] != "gelu_pytorch_tanh":
      raise NotImplementedError(f"Only gelu_pytorch_tanh is supported, got {cfg['hidden_act']!r}.")
    dim = cfg["hidden_size"]
    self.hidden_size = dim
    self.head_dim = dim // cfg["num_heads"]
    self.merge_unit = cfg["spatial_merge_size"] ** 2
    self.dtype = dtype
    patch_dim = cfg["in_channels"] * cfg["temporal_patch_size"] * cfg["patch_size"] ** 2
    kw = {"dtype": dtype, "weights_dtype": weights_dtype, "precision": precision, "rngs": rngs, "sharding": sharding}
    self.patch_embed = _linear(patch_dim, dim, "vision_patch_embed", (None, "embed"), **kw)
    self.pos_embed = nnx.Param(
        nnx.initializers.normal(0.02)(rngs.params(), (cfg["num_position_embeddings"], dim), weights_dtype),
        **param_metadata(sharding, "vision_pos_embed", (None, "embed")),
    )
    self.blocks = nnx.List([MingVisionBlock(cfg, **kw) for _ in range(cfg["depth"])])
    self.merger_norm = _layer_norm(dim, "vision_merger_norm", weights_dtype=weights_dtype, rngs=rngs, sharding=sharding)

  def __call__(
      self,
      pixel_values: jax.Array,
      pos_index: jax.Array,
      pos_weight: jax.Array,
      rope_pos: jax.Array,
      attention_mask: Optional[jax.Array] = None,
  ) -> jax.Array:
    """Args: patches `[N, patch_dim]`, `vision_position_inputs` arrays, optional `[N, N]` bool may-attend mask."""
    x = self.patch_embed(pixel_values.astype(self.dtype))
    taps = self.pos_embed[...][pos_index].astype(jnp.float32)  # [N, 4, D]
    x = x + jnp.sum(taps * pos_weight[..., None], axis=1).astype(x.dtype)
    cos, sin = vision_rope_cos_sin(rope_pos, self.head_dim)
    for block in self.blocks:
      x = block(x, cos, sin, attention_mask)
    x = self.merger_norm(x).astype(self.dtype)
    return x.reshape(-1, self.merge_unit * self.hidden_size)


class MingVisionEncoderV3(nnx.Module):
  """TinyV3 image encoder for editing: `visual` (Qwen3-VL ViT) + `linear_proj` -> LLM-space image embeddings.

  `MingVisionEncoderV3(vision_config=..., text_config=..., rngs=...)` takes the converter's stored `mllm/config.json`.
  NNX param paths mirror the HF keys: `visual.*` <- `model.visual.*`, `linear_proj.{0,1}` <- `linear_proj.{0,2}`.
  """

  def __init__(
      self,
      vision_config: dict,
      text_config: dict,
      norm_query_embeds: bool = False,
      dtype: jnp.dtype = jnp.float32,
      weights_dtype: jnp.dtype = jnp.float32,
      precision: Optional[jax.lax.Precision] = None,
      *,
      rngs: nnx.Rngs,
      sharding: Sharding | None = None,
  ):
    cfg = vision_cfg(vision_config)
    self.norm_query_embeds = bool(norm_query_embeds)
    self.dtype = jnp.dtype(dtype)
    weights_dtype = jnp.dtype(weights_dtype)
    llm_hidden = int(text_config["hidden_size"])
    vision_out = cfg["hidden_size"] * cfg["spatial_merge_size"] ** 2
    kw = {"dtype": self.dtype, "weights_dtype": weights_dtype, "precision": precision, "rngs": rngs}
    self.visual = MingVisionTransformerV3(cfg, sharding=sharding, **kw)
    self.linear_proj = nnx.List(
        [
            _linear(vision_out, llm_hidden, "vision_proj_in", (None, "embed"), sharding=sharding, **kw),
            _linear(llm_hidden, llm_hidden, "vision_proj_out", ("embed", "embed"), sharding=sharding, **kw),
        ]
    )

  def __call__(
      self,
      pixel_values: jax.Array,
      pos_index: jax.Array,
      pos_weight: jax.Array,
      rope_pos: jax.Array,
      attention_mask: Optional[jax.Array] = None,
  ) -> jax.Array:
    """`[N, patch_dim]` patches of one image (+ `vision_position_inputs`) -> `[N / 4, llm hidden]` embeddings."""
    x = self.visual(pixel_values, pos_index, pos_weight, rope_pos, attention_mask)
    x = self.linear_proj[1](jax.nn.gelu(self.linear_proj[0](x), approximate=False))
    if self.norm_query_embeds:
      x = x / jnp.maximum(jnp.linalg.norm(x.astype(jnp.float32), axis=-1, keepdims=True), 1e-12).astype(x.dtype)
    return x


# ==============================================================================
# HF -> MaxText parameter mapping
# ==============================================================================


def vision_param_mapping(hf_config: dict) -> tuple[dict, dict]:
  """`({maxtext_key: hf_key}, {maxtext_key: hook})` for `MingVisionEncoderV3` from the TinyV3 `mllm/` checkpoint."""
  cfg = vision_cfg(hf_config)
  mapping, hooks = {}, {}

  def transpose(x, target_shape):
    del target_shape
    return x.T

  def patch_kernel(x, target_shape):  # Conv3d [D, C, T, P, P] -> Linear [C*T*P*P, D]
    del target_shape
    return x.reshape(x.shape[0], -1).T

  def linear(mt, hf):
    mapping[f"{mt}-kernel"] = f"{hf}.weight"
    hooks[f"{mt}-kernel"] = transpose
    mapping[f"{mt}-bias"] = f"{hf}.bias"

  def norm(mt, hf):
    mapping[f"{mt}-scale"] = f"{hf}.weight"
    mapping[f"{mt}-bias"] = f"{hf}.bias"

  mapping["visual-patch_embed-kernel"] = "model.visual.patch_embed.proj.weight"
  hooks["visual-patch_embed-kernel"] = patch_kernel
  mapping["visual-patch_embed-bias"] = "model.visual.patch_embed.proj.bias"
  mapping["visual-pos_embed"] = "model.visual.pos_embed.weight"
  for i in range(cfg["depth"]):
    mt, hf = f"visual-blocks-{i}", f"model.visual.blocks.{i}"
    norm(f"{mt}-norm1", f"{hf}.norm1")
    norm(f"{mt}-norm2", f"{hf}.norm2")
    linear(f"{mt}-attn-qkv", f"{hf}.attn.qkv")
    linear(f"{mt}-attn-proj", f"{hf}.attn.proj")
    linear(f"{mt}-mlp-linear_fc1", f"{hf}.mlp.linear_fc1")
    linear(f"{mt}-mlp-linear_fc2", f"{hf}.mlp.linear_fc2")
  norm("visual-merger_norm", "model.visual.merger.norm")
  linear("linear_proj-0", "linear_proj.0")
  linear("linear_proj-1", "linear_proj.2")
  return mapping, hooks
