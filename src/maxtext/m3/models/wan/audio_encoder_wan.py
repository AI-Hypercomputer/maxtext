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

"""Wan 2.2 S2V Wav2Vec2 audio encoder (Flax NNX) and audio feature bucketing utilities.

TODO: `Wav2Vec2Model` is a standard Hugging Face Wav2Vec2 encoder with nothing Wan-specific. It lives under
`models/wan/` because Wan 2.2 S2V is its only user; if another model needs it, move it to a shared location
instead of copying it.
"""

import dataclasses
import math
from typing import Optional, Sequence

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

_ACTIVATIONS = {
    "gelu": lambda x: jax.nn.gelu(x, approximate=False),
    "gelu_new": lambda x: jax.nn.gelu(x, approximate=True),
    "gelu_pytorch_tanh": lambda x: jax.nn.gelu(x, approximate=True),
    "relu": jax.nn.relu,
    "silu": jax.nn.silu,
}


@dataclasses.dataclass
class Wav2Vec2ModelOutput:
  """Output of `Wav2Vec2Model`, matching HuggingFace `Wav2Vec2Model` / `Wav2Vec2ForCTC` hidden states."""

  last_hidden_state: jax.Array
  hidden_states: Optional[tuple[jax.Array, ...]] = None


class Wav2Vec2LayerNormConvLayer(nnx.Module):
  """Single 1D conv + LayerNorm + activation block of Wav2Vec2 feature extractor."""

  def __init__(
      self,
      in_dim: int,
      out_dim: int,
      kernel_size: int,
      stride: int,
      *,
      conv_bias: bool = True,
      feat_extract_activation: str = "gelu",
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: Optional[jax.lax.Precision],
      rngs: nnx.Rngs,
  ):
    self.conv = nnx.Conv(
        in_features=in_dim,
        out_features=out_dim,
        kernel_size=(kernel_size,),
        strides=(stride,),
        padding="VALID",
        use_bias=conv_bias,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        rngs=rngs,
    )
    # PyTorch nn.LayerNorm defaults to eps=1e-5.
    self.layer_norm = nnx.LayerNorm(
        num_features=out_dim,
        epsilon=1e-5,
        dtype=dtype,
        param_dtype=weights_dtype,
        rngs=rngs,
    )
    self.act = _ACTIVATIONS[feat_extract_activation]

  def __call__(self, x: jax.Array) -> jax.Array:
    x = self.conv(x)
    x = self.layer_norm(x)
    return self.act(x)


class Wav2Vec2FeatureEncoder(nnx.Module):
  """7-layer 1D convolutional waveform feature extractor."""

  def __init__(
      self,
      conv_dim: Sequence[int],
      conv_kernel: Sequence[int],
      conv_stride: Sequence[int],
      *,
      conv_bias: bool = True,
      feat_extract_norm: str = "layer",
      feat_extract_activation: str = "gelu",
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: Optional[jax.lax.Precision],
      rngs: nnx.Rngs,
  ):
    if feat_extract_norm != "layer":
      raise ValueError(f"Only feat_extract_norm='layer' is supported, got {feat_extract_norm!r}.")
    if not conv_dim or len(conv_dim) != len(conv_kernel) or len(conv_dim) != len(conv_stride):
      raise ValueError(
          f"conv_dim ({len(conv_dim)}), conv_kernel ({len(conv_kernel)}), and conv_stride ({len(conv_stride)}) "
          "must be non-empty and have equal length."
      )
    if feat_extract_activation not in _ACTIVATIONS:
      raise ValueError(
          f"Unsupported feat_extract_activation {feat_extract_activation!r}; supported: {sorted(_ACTIVATIONS)}"
      )
    layers = []
    in_dim = 1
    for out_dim, k, s in zip(conv_dim, conv_kernel, conv_stride):
      layers.append(
          Wav2Vec2LayerNormConvLayer(
              in_dim=in_dim,
              out_dim=out_dim,
              kernel_size=k,
              stride=s,
              conv_bias=conv_bias,
              feat_extract_activation=feat_extract_activation,
              dtype=dtype,
              weights_dtype=weights_dtype,
              precision=precision,
              rngs=rngs,
          )
      )
      in_dim = out_dim
    self.conv_layers = nnx.List(layers)

  def __call__(self, input_values: jax.Array) -> jax.Array:
    # input_values: (B, L) -> (B, L, 1)
    hidden_states = input_values[:, :, None]
    for conv_layer in self.conv_layers:
      hidden_states = conv_layer(hidden_states)
    return hidden_states


class Wav2Vec2FeatureProjection(nnx.Module):
  """LayerNorm + Linear projecting conv features to transformer hidden_size."""

  def __init__(
      self,
      in_dim: int,
      hidden_size: int,
      layer_norm_eps: float = 1e-5,
      *,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: Optional[jax.lax.Precision],
      rngs: nnx.Rngs,
  ):
    self.layer_norm = nnx.LayerNorm(
        num_features=in_dim,
        epsilon=layer_norm_eps,
        dtype=dtype,
        param_dtype=weights_dtype,
        rngs=rngs,
    )
    self.projection = nnx.Linear(
        in_features=in_dim,
        out_features=hidden_size,
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        rngs=rngs,
    )

  def __call__(self, hidden_states: jax.Array) -> jax.Array:
    return self.projection(self.layer_norm(hidden_states))


class Wav2Vec2PositionalConvEmbedding(nnx.Module):
  """Grouped 1D conv positional embedding (weight-norm folded into `conv.kernel` at conversion time)."""

  def __init__(
      self,
      hidden_size: int,
      num_conv_pos_embeddings: int = 128,
      num_conv_pos_embedding_groups: int = 16,
      *,
      feat_extract_activation: str = "gelu",
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: Optional[jax.lax.Precision],
      rngs: nnx.Rngs,
  ):
    if hidden_size % num_conv_pos_embedding_groups != 0:
      raise ValueError(
          f"hidden_size ({hidden_size}) must be divisible by "
          f"num_conv_pos_embedding_groups ({num_conv_pos_embedding_groups})."
      )
    pad = num_conv_pos_embeddings // 2
    self.remove_last = num_conv_pos_embeddings % 2 == 0
    self.conv = nnx.Conv(
        in_features=hidden_size,
        out_features=hidden_size,
        kernel_size=(num_conv_pos_embeddings,),
        strides=(1,),
        padding=[(pad, pad)],
        feature_group_count=num_conv_pos_embedding_groups,
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.act = _ACTIVATIONS[feat_extract_activation]

  def __call__(self, hidden_states: jax.Array) -> jax.Array:
    hidden_states = self.conv(hidden_states)
    if self.remove_last:
      hidden_states = hidden_states[:, :-1, :]
    return self.act(hidden_states)


class Wav2Vec2Attention(nnx.Module):
  """Bidirectional multi-head self-attention for Wav2Vec2 encoder."""

  def __init__(
      self,
      hidden_size: int,
      num_attention_heads: int,
      *,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: Optional[jax.lax.Precision],
      rngs: nnx.Rngs,
  ):
    if hidden_size % num_attention_heads != 0:
      raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads}).")
    self.num_heads = num_attention_heads
    self.head_dim = hidden_size // num_attention_heads
    self.scale = self.head_dim**-0.5
    self.precision = precision

    linear_kw = {
        "in_features": hidden_size,
        "out_features": hidden_size,
        "use_bias": True,
        "dtype": dtype,
        "param_dtype": weights_dtype,
        "precision": precision,
        "rngs": rngs,
    }
    self.q_proj = nnx.Linear(**linear_kw)
    self.k_proj = nnx.Linear(**linear_kw)
    self.v_proj = nnx.Linear(**linear_kw)
    self.out_proj = nnx.Linear(**linear_kw)

  def __call__(self, hidden_states: jax.Array) -> jax.Array:
    batch, seq_len, hidden_size = hidden_states.shape
    q = self.q_proj(hidden_states).reshape(batch, seq_len, self.num_heads, self.head_dim)
    k = self.k_proj(hidden_states).reshape(batch, seq_len, self.num_heads, self.head_dim)
    v = self.v_proj(hidden_states).reshape(batch, seq_len, self.num_heads, self.head_dim)

    scores = jnp.einsum("bthd,bshd->bhts", q, k, precision=self.precision) * self.scale
    weights = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(v.dtype)
    attn_out = jnp.einsum("bhts,bshd->bthd", weights, v, precision=self.precision)
    return self.out_proj(attn_out.reshape(batch, seq_len, hidden_size))


class Wav2Vec2FeedForward(nnx.Module):
  """Two-layer MLP with GELU activation for Wav2Vec2 encoder."""

  def __init__(
      self,
      hidden_size: int,
      intermediate_size: int,
      hidden_act: str = "gelu",
      *,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: Optional[jax.lax.Precision],
      rngs: nnx.Rngs,
  ):
    self.intermediate_dense = nnx.Linear(
        in_features=hidden_size,
        out_features=intermediate_size,
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.output_dense = nnx.Linear(
        in_features=intermediate_size,
        out_features=hidden_size,
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.act = _ACTIVATIONS[hidden_act]

  def __call__(self, hidden_states: jax.Array) -> jax.Array:
    return self.output_dense(self.act(self.intermediate_dense(hidden_states)))


class Wav2Vec2EncoderLayerStableLayerNorm(nnx.Module):
  """Pre-LN Transformer block matching HF `Wav2Vec2EncoderLayerStableLayerNorm`."""

  def __init__(
      self,
      hidden_size: int,
      num_attention_heads: int,
      intermediate_size: int,
      hidden_act: str = "gelu",
      layer_norm_eps: float = 1e-5,
      *,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: Optional[jax.lax.Precision],
      rngs: nnx.Rngs,
  ):
    self.attention = Wav2Vec2Attention(
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.layer_norm = nnx.LayerNorm(
        num_features=hidden_size,
        epsilon=layer_norm_eps,
        dtype=dtype,
        param_dtype=weights_dtype,
        rngs=rngs,
    )
    self.feed_forward = Wav2Vec2FeedForward(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        hidden_act=hidden_act,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.final_layer_norm = nnx.LayerNorm(
        num_features=hidden_size,
        epsilon=layer_norm_eps,
        dtype=dtype,
        param_dtype=weights_dtype,
        rngs=rngs,
    )

  def __call__(self, hidden_states: jax.Array) -> jax.Array:
    attn_residual = hidden_states
    hidden_states = self.layer_norm(hidden_states)
    hidden_states = attn_residual + self.attention(hidden_states)
    hidden_states = hidden_states + self.feed_forward(self.final_layer_norm(hidden_states))
    return hidden_states


class Wav2Vec2Encoder(nnx.Module):
  """Positional conv embedding + stack of pre-LN transformer layers + final LayerNorm."""

  def __init__(
      self,
      hidden_size: int,
      num_hidden_layers: int,
      num_attention_heads: int,
      intermediate_size: int,
      hidden_act: str = "gelu",
      layer_norm_eps: float = 1e-5,
      num_conv_pos_embeddings: int = 128,
      num_conv_pos_embedding_groups: int = 16,
      feat_extract_activation: str = "gelu",
      *,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: Optional[jax.lax.Precision],
      rngs: nnx.Rngs,
  ):
    self.pos_conv_embed = Wav2Vec2PositionalConvEmbedding(
        hidden_size=hidden_size,
        num_conv_pos_embeddings=num_conv_pos_embeddings,
        num_conv_pos_embedding_groups=num_conv_pos_embedding_groups,
        feat_extract_activation=feat_extract_activation,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.layer_norm = nnx.LayerNorm(
        num_features=hidden_size,
        epsilon=layer_norm_eps,
        dtype=dtype,
        param_dtype=weights_dtype,
        rngs=rngs,
    )
    self.layers = nnx.List(
        [
            Wav2Vec2EncoderLayerStableLayerNorm(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                intermediate_size=intermediate_size,
                hidden_act=hidden_act,
                layer_norm_eps=layer_norm_eps,
                dtype=dtype,
                weights_dtype=weights_dtype,
                precision=precision,
                rngs=rngs,
            )
            for _ in range(num_hidden_layers)
        ]
    )

  def __call__(
      self,
      hidden_states: jax.Array,
      output_hidden_states: bool = True,
  ) -> Wav2Vec2ModelOutput:
    hidden_states = hidden_states + self.pos_conv_embed(hidden_states)
    all_hidden_states = () if output_hidden_states else None
    for layer in self.layers:
      if output_hidden_states:
        all_hidden_states = all_hidden_states + (hidden_states,)
      hidden_states = layer(hidden_states)
    last_hidden_state = self.layer_norm(hidden_states)
    if output_hidden_states:
      # NOTE(transformers version discrepancy): `transformers<=5.8.0` (including Wan-Video/Wan2.2's pinned
      # `transformers>=4.49.0,<=4.51.3`) appends the post-LayerNorm `last_hidden_state` as `hidden_states[-1]`.
      # Starting in `transformers>=5.25.0` (`@capture_outputs(tie_last_hidden_states=False)`), `hidden_states[-1]`
      # changed to the pre-LayerNorm output of the last layer. We match `Wan-Video/Wan2.2` here because the
      # published Wan 2.2 S2V checkpoint puts ~55% weight on `hidden_states[-1]`; future models reusing this
      # encoder against `transformers>=5.25.0` should be aware of this difference.
      all_hidden_states = all_hidden_states + (last_hidden_state,)
    return Wav2Vec2ModelOutput(last_hidden_state=last_hidden_state, hidden_states=all_hidden_states)


class Wav2Vec2Model(nnx.Module):
  """Flax NNX Wav2Vec2 encoder matching HuggingFace `Wav2Vec2ForCTC` hidden-state outputs.

  Params are kept replicated across devices (`wav2vec2-large-xlsr-53-english` is ~315M params and runs once per
  audio clip). TODO: ablate replicated vs. tensor-parallel if audio encoding ever becomes a bottleneck.
  """

  def __init__(
      self,
      hidden_size: int = 1024,
      num_hidden_layers: int = 24,
      num_attention_heads: int = 16,
      intermediate_size: int = 4096,
      hidden_act: str = "gelu",
      layer_norm_eps: float = 1e-5,
      conv_dim: Sequence[int] = (512, 512, 512, 512, 512, 512, 512),
      conv_kernel: Sequence[int] = (10, 3, 3, 3, 3, 2, 2),
      conv_stride: Sequence[int] = (5, 2, 2, 2, 2, 2, 2),
      conv_bias: bool = True,
      feat_extract_norm: str = "layer",
      feat_extract_activation: str = "gelu",
      num_conv_pos_embeddings: int = 128,
      num_conv_pos_embedding_groups: int = 16,
      do_stable_layer_norm: bool = True,
      dtype: jnp.dtype = jnp.float32,
      weights_dtype: jnp.dtype = jnp.float32,
      precision: Optional[jax.lax.Precision] = None,
      *,
      rngs: nnx.Rngs,
  ):
    if not do_stable_layer_norm:
      raise ValueError("Only do_stable_layer_norm=True (pre-LN Wav2Vec2) is supported.")
    self.dtype = dtype
    self.feature_extractor = Wav2Vec2FeatureEncoder(
        conv_dim=conv_dim,
        conv_kernel=conv_kernel,
        conv_stride=conv_stride,
        conv_bias=conv_bias,
        feat_extract_norm=feat_extract_norm,
        feat_extract_activation=feat_extract_activation,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.feature_projection = Wav2Vec2FeatureProjection(
        in_dim=conv_dim[-1],
        hidden_size=hidden_size,
        layer_norm_eps=layer_norm_eps,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.encoder = Wav2Vec2Encoder(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        intermediate_size=intermediate_size,
        hidden_act=hidden_act,
        layer_norm_eps=layer_norm_eps,
        num_conv_pos_embeddings=num_conv_pos_embeddings,
        num_conv_pos_embedding_groups=num_conv_pos_embedding_groups,
        feat_extract_activation=feat_extract_activation,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        rngs=rngs,
    )

  def __call__(
      self,
      input_values: jax.Array,
      output_hidden_states: bool = True,
  ) -> Wav2Vec2ModelOutput:
    extract_features = self.feature_extractor(input_values.astype(self.dtype))
    hidden_states = self.feature_projection(extract_features)
    return self.encoder(hidden_states, output_hidden_states=output_hidden_states)


def linear_interpolation(
    features: np.ndarray,
    input_fps: float = 50.0,
    output_fps: float = 30.0,
    output_len: Optional[int] = None,
) -> np.ndarray:
  """Linearly interpolates `[N, T, C]` audio features along time (matching `F.interpolate(..., align_corners=True)`)."""
  _, t_in, _ = features.shape
  if output_len is None:
    output_len = int((t_in / float(input_fps)) * output_fps)
  if output_len <= 0:
    raise ValueError(f"output_len must be positive, got {output_len}.")
  if t_in == 1 or output_len == 1:
    return np.repeat(features[:, :1, :], output_len, axis=1)
  positions = np.linspace(0.0, t_in - 1, output_len, dtype=np.float64)
  idx0 = np.floor(positions).astype(np.int64)
  idx1 = np.minimum(idx0 + 1, t_in - 1)
  w = (positions - idx0).astype(features.dtype)[None, :, None]
  return (1.0 - w) * features[:, idx0, :] + w * features[:, idx1, :]


def get_sample_indices(
    original_fps: float,
    total_frames: int,
    target_fps: float,
    num_sample: int,
    fixed_start: Optional[int] = 0,
) -> np.ndarray:
  """Samples `num_sample` frame indices at `target_fps` from a sequence at `original_fps`."""
  required_duration = num_sample / target_fps
  if required_duration > total_frames / original_fps + 1e-9:
    raise ValueError("required_duration must be less than or equal to video length")
  start_frame = fixed_start if (fixed_start is not None and fixed_start >= 0) else 0
  start_time = start_frame / original_fps
  end_time = start_time + required_duration
  time_points = np.linspace(start_time, end_time, num_sample, endpoint=False)
  frame_indices = np.round(time_points * original_fps).astype(np.int64)
  return np.clip(frame_indices, 0, total_frames - 1)


def get_audio_embed_bucket_fps(
    audio_embed: np.ndarray,
    fps: float = 16.0,
    batch_frames: int = 80,
    m: int = 0,
    video_rate: float = 30.0,
) -> tuple[np.ndarray, int]:
  """Buckets `[num_layers, T, audio_dim]` audio embeddings into clip-aligned frames.

  Matches `AudioEncoder.get_audio_embed_bucket_fps` in `Wan-Video/Wan2.2`:
  returns `(bucket, num_repeat)` where `bucket` has shape `[num_repeat * batch_frames, num_layers, audio_dim * (2m+1)]`
  (or `[num_repeat * batch_frames, audio_dim * (2m+1)]` when `num_layers == 1`).
  """
  num_layers, audio_frame_num, audio_dim = audio_embed.shape
  return_all_layers = num_layers > 1
  scale = video_rate / fps
  min_batch_num = int(audio_frame_num / (batch_frames * scale)) + 1
  bucket_num = min_batch_num * batch_frames
  padd_audio_num = math.ceil(min_batch_num * batch_frames / fps * video_rate) - audio_frame_num
  batch_idx = get_sample_indices(
      original_fps=video_rate,
      total_frames=audio_frame_num + max(0, padd_audio_num),
      target_fps=fps,
      num_sample=bucket_num,
      fixed_start=0,
  )
  audio_sample_stride = int(video_rate / fps)
  batch_audio_eb = []
  for bi in batch_idx:
    if bi < audio_frame_num:
      chosen_idx = [
          min(max(0, c), audio_frame_num - 1)
          for c in range(bi - m * audio_sample_stride, bi + (m + 1) * audio_sample_stride, audio_sample_stride)
      ]
      if return_all_layers:
        frame_eb = audio_embed[:, chosen_idx, :].reshape(num_layers, -1)
      else:
        frame_eb = audio_embed[0, chosen_idx, :].reshape(-1)
    else:
      shape = (num_layers, audio_dim * (2 * m + 1)) if return_all_layers else (audio_dim * (2 * m + 1),)
      frame_eb = np.zeros(shape, dtype=audio_embed.dtype)
    batch_audio_eb.append(frame_eb)
  return np.stack(batch_audio_eb, axis=0), min_batch_num
