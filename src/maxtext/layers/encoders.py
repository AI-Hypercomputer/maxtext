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

"""Module for encoder layers."""

import jax
from flax import nnx
from jax.sharding import Mesh

from maxtext.common.common_types import AudioDecoderBlockType, Config, VisionEncoderBlockType, freeze_module
from maxtext.layers import linears


class VisionEncoder(nnx.Module):
  """Vision encoder to encode images into soft tokens."""

  def __init__(self, config: Config, mesh: Mesh, *, rngs: nnx.Rngs):
    self.config = config
    self.mesh = mesh
    self.rngs = rngs
    self.encoder_name, self.projector_name = self._setup_vision_encoder_layers()

    if config.freeze_vision_encoder_params:
      setattr(self, self.encoder_name, freeze_module(getattr(self, self.encoder_name)))

  def _setup_vision_encoder_layers(self):
    """Setup vision encoder layers specific to the model, instantiate NNX modules."""
    self.vision_encoder_block = self.config.vision_encoder_block

    if self.vision_encoder_block == VisionEncoderBlockType.GEMMA3:
      from maxtext.models import gemma3  # pylint: disable=import-outside-toplevel

      encoder_name = "Gemma3VisionEncoderLayer_0"
      projector_name = "VisionEmbedder_0"
      setattr(self, encoder_name, gemma3.Gemma3VisionEncoderLayer(config=self.config, mesh=self.mesh, rngs=self.rngs))
      setattr(self, projector_name, gemma3.VisionEmbedder(config=self.config, mesh=self.mesh, rngs=self.rngs))
    elif self.vision_encoder_block == VisionEncoderBlockType.LLAMA4:
      from maxtext.models import llama4  # pylint: disable=import-outside-toplevel

      encoder_name = "Llama4VisionModel_0"
      projector_name = "Llama4MultiModalProjector_0"
      setattr(self, encoder_name, llama4.Llama4VisionModel(config=self.config, mesh=self.mesh, rngs=self.rngs))
      setattr(self, projector_name, llama4.Llama4MultiModalProjector(config=self.config, mesh=self.mesh, rngs=self.rngs))
    elif self.vision_encoder_block == VisionEncoderBlockType.QWEN3_OMNI:
      from maxtext.models import qwen3  # pylint: disable=import-outside-toplevel

      encoder_name = "Qwen3OmniMoeVisionEncoder_0"
      projector_name = "Qwen3OmniMoeVisionProjector_0"
      setattr(self, encoder_name, qwen3.Qwen3OmniMoeVisionEncoder(config=self.config, mesh=self.mesh, rngs=self.rngs))
      setattr(self, projector_name, qwen3.Qwen3OmniMoeVisionProjector(config=self.config, rngs=self.rngs))
    elif self.vision_encoder_block == VisionEncoderBlockType.GEMMA4:
      from maxtext.models import gemma4_vision  # pylint: disable=import-outside-toplevel

      encoder_name = "Gemma4VisionEncoderLayer_0"
      projector_name = "Gemma4VisionProjector_0"
      setattr(
          self, encoder_name, gemma4_vision.Gemma4VisionEncoderLayer(config=self.config, mesh=self.mesh, rngs=self.rngs)
      )
      setattr(
          self, projector_name, gemma4_vision.Gemma4VisionProjector(config=self.config, mesh=self.mesh, rngs=self.rngs)
      )
    elif self.vision_encoder_block == VisionEncoderBlockType.QWEN3_5:
      from maxtext.models import qwen3_5_vision  # pylint: disable=import-outside-toplevel

      encoder_name = "Qwen3_5MoeVisionEncoder_0"
      projector_name = "Qwen3_5MoeVisionProjector_0"
      setattr(
          self, encoder_name, qwen3_5_vision.Qwen3_5MoeVisionEncoder(config=self.config, mesh=self.mesh, rngs=self.rngs)
      )
      setattr(self, projector_name, qwen3_5_vision.Qwen3_5MoeVisionProjector(config=self.config, rngs=self.rngs))
    elif self.vision_encoder_block == VisionEncoderBlockType.QWEN3_VL:
      from maxtext.models import qwen3_vl_vision  # pylint: disable=import-outside-toplevel

      encoder_name = "Qwen3VLVisionEncoder_0"
      projector_name = "Qwen3VLVisionProjector_0"
      setattr(
          self, encoder_name, qwen3_vl_vision.Qwen3VLVisionEncoder(config=self.config, mesh=self.mesh, rngs=self.rngs)
      )
      setattr(self, projector_name, qwen3_vl_vision.Qwen3VLVisionProjector(config=self.config, rngs=self.rngs))
    elif self.vision_encoder_block == VisionEncoderBlockType.DEEPSEEK41:
      from maxtext.models import deepseek41_vision  # pylint: disable=import-outside-toplevel

      encoder_name = "DeepSeek41VisionEncoder_0"
      projector_name = "DeepSeek41VisionProjector_0"
      setattr(self, encoder_name, deepseek41_vision.DeepSeek41VisionEncoder(config=self.config, rngs=self.rngs))
      setattr(self, projector_name, deepseek41_vision.DeepSeek41VisionProjector(config=self.config, rngs=self.rngs))
    else:
      supported_blocks = [block.value for block in VisionEncoderBlockType if block != VisionEncoderBlockType.NONE]
      raise ValueError(
          f"Unsupported vision_encoder_block={self.vision_encoder_block.value!r} "
          f"for model_name={self.config.model_name!r}. Supported values are: {supported_blocks}."
      )

    # If vision_projector_type is explicitly set to 'customized_vision_projector',
    # override the model's default projector with a custom MLP-based projector.
    vision_projector_type_config = getattr(self.config, "vision_projector_type", "default")
    if vision_projector_type_config == "customized_vision_projector":
      setattr(
          self,
          projector_name,
          MultimodalMLPProjector(config=self.config, mesh=self.mesh, rngs=self.rngs),
      )

    return encoder_name, projector_name

  def __call__(
      self,
      input_images,
      input_masks=None,
      video_grid_thw=None,
      deterministic=False,
      image_grids=None,
      image_position_ids=None,
  ):
    # vision encoder output, frozen params in many cases
    encoder = getattr(self, self.encoder_name)
    is_ds41_dynamic = self.vision_encoder_block == VisionEncoderBlockType.DEEPSEEK41 and image_grids is not None
    if self.vision_encoder_block.value.startswith("qwen3") and input_masks is not None:
      encoder_output = encoder(
          input_images, video_mask=input_masks, video_grid_thw=video_grid_thw, deterministic=deterministic
      )
    elif is_ds41_dynamic:
      encoder_output = encoder(
          input_images, deterministic=deterministic, image_grids=image_grids, image_masks=input_masks
      )
    elif self.vision_encoder_block == VisionEncoderBlockType.GEMMA4 and image_position_ids is not None:
      encoder_output = encoder(input_images, deterministic=deterministic, image_position_ids=image_position_ids)
    else:
      encoder_output = encoder(input_images, deterministic=deterministic)
    deep_feats = None
    if isinstance(encoder_output, tuple):
      embeddings = encoder_output[0]
      deep_feats = encoder_output[1]
    else:
      embeddings = encoder_output

    if self.config.freeze_vision_encoder_params:
      embeddings = jax.lax.stop_gradient(embeddings)
      if deep_feats is not None:
        deep_feats = [jax.lax.stop_gradient(feat) for feat in deep_feats]

    # vision embedder / projection layer, not frozen in most cases, trained / finetuned together with main model
    projector = getattr(self, self.projector_name)
    if is_ds41_dynamic:
      embeddings = projector(embeddings, image_grids=image_grids, image_masks=input_masks)
    else:
      embeddings = projector(embeddings)

    return embeddings, deep_feats

  def image_token_mask(self, image_position_ids):
    """Marks the image tokens that hold real patches, for patches given with their positions; [B * N, K]."""
    if self.vision_encoder_block != VisionEncoderBlockType.GEMMA4:
      raise ValueError(f"vision_encoder_block={self.vision_encoder_block.value!r} does not take image position ids.")
    return getattr(self, self.encoder_name).image_token_mask(image_position_ids)


class MultimodalMLPProjector(nnx.Module):
  """A multi-layer perceptron (MLP) projector for multimodal models."""

  def __init__(self, config: Config, mesh: Mesh, *, rngs: nnx.Rngs):
    self.config = config
    self.mesh = mesh
    self.rngs = rngs

    # Input and output dimensions
    in_features = config.hidden_size_for_vit
    out_features = config.emb_dim

    # Custom MLP projector hyperparameters
    self.num_layers = getattr(config, "vision_connector_num_layers", 2)
    self.hidden_size = getattr(config, "vision_connector_hidden_size", out_features)
    if self.hidden_size == 0:
      self.hidden_size = out_features
    self.activation_name = getattr(config, "vision_connector_activation", "gelu")
    self.use_bias = getattr(config, "vision_connector_use_bias", True)

    vision_block_str = str(config.vision_encoder_block).lower()

    # Qwen model family uses 2x2 spatial patch merging (need extra reshape in forward pass)
    if "qwen" in vision_block_str:
      spatial_merge_size = getattr(config, "spatial_merge_size_for_vit", 2)
    # Gemma, LLaMA 4, and other model families use 1:1 token projection in visual embedding
    else:
      spatial_merge_size = 1

    self.tokens_per_block = spatial_merge_size**2

    # Activations
    activations = {
        "gelu": jax.nn.gelu,
        "silu": jax.nn.silu,
        "swish": jax.nn.silu,
        "relu": jax.nn.relu,
        "sigmoid": jax.nn.sigmoid,
        "tanh": jax.nn.tanh,
    }
    self.activation = activations.get(self.activation_name.lower(), jax.nn.gelu)

    current_in = in_features * self.tokens_per_block
    for i in range(self.num_layers):
      current_out = out_features if i == self.num_layers - 1 else self.hidden_size
      layer = linears.DenseGeneral(
          in_features_shape=current_in,
          out_features_shape=current_out,
          dtype=config.dtype_mm,
          weight_dtype=config.weight_dtype,
          matmul_precision=config.matmul_precision,
          use_bias=self.use_bias,
          kernel_init=lambda key, shape, dtype, *args, **kwargs: jax.nn.initializers.normal(stddev=0.02)(
              key, shape, dtype
          ),
          kernel_axes=("embed", "mlp"),
          rngs=rngs,
      )

      setattr(self, f"custom_linear_{i}", layer)
      current_in = current_out

  def __call__(self, x: jax.Array) -> jax.Array:
    # for qwen3 models, concatenate tokens per block (e.g. 2x2 spatial patches) along feature dimension
    if self.tokens_per_block > 1 and x.ndim == 3 and x.shape[1] % self.tokens_per_block == 0:
      batch_size, seq_len, in_dim = x.shape
      num_blocks = seq_len // self.tokens_per_block
      x = x.reshape((batch_size, num_blocks, self.tokens_per_block * in_dim))

    for i in range(self.num_layers):
      linear_layer = getattr(self, f"custom_linear_{i}")
      x = linear_layer(x)
      if i < self.num_layers - 1:
        x = self.activation(x)
    return x


class AudioEncoder(nnx.Module):
  """Audio encoder to encode audio features into soft tokens."""

  def __init__(self, config: Config, mesh: Mesh, *, rngs: nnx.Rngs):
    self.config = config
    self.mesh = mesh
    self.rngs = rngs
    self.encoder_name, self.projector_name = self._setup_audio_encoder_layers()

    if config.freeze_audio_encoder_params:
      setattr(self, self.encoder_name, freeze_module(getattr(self, self.encoder_name)))

  def _setup_audio_encoder_layers(self):
    """Setup audio encoder layers specific to the model, instantiate NNX modules."""
    if self.config.model_name in ["qwen3-omni-30b-a3b"]:
      from maxtext.models import qwen3  # pylint: disable=import-outside-toplevel

      encoder_name = "Qwen3OmniAudioEncoder_0"
      projector_name = "Qwen3OmniAudioProjector_0"
      setattr(self, encoder_name, qwen3.Qwen3OmniAudioEncoder(config=self.config, mesh=self.mesh, rngs=self.rngs))
      setattr(self, projector_name, qwen3.Qwen3OmniAudioProjector(config=self.config, rngs=self.rngs))
      return encoder_name, projector_name
    elif self.config.model_name in ["ming-3.0-audio-tiny"]:
      from maxtext.models import ming  # pylint: disable=import-outside-toplevel

      encoder_name = "MingWhisperEncoder_0"
      projector_name = "MingAudioProjector_0"
      setattr(self, encoder_name, ming.MingWhisperEncoder(config=self.config, mesh=self.mesh, rngs=self.rngs))
      setattr(self, projector_name, ming.MingAudioProjector(config=self.config, rngs=self.rngs))
      return encoder_name, projector_name
    else:
      raise ValueError(f"No AudioEncoder implemented for {self.config.model_name} yet")

  def __call__(self, input_audio, deterministic=False):
    # audio encoder output (includes convs + encoder, outputs before projector)
    encoder = getattr(self, self.encoder_name)
    embeddings = encoder(input_audio, deterministic=deterministic)

    if self.config.freeze_audio_encoder_params:
      embeddings = jax.lax.stop_gradient(embeddings)

    # audio projector layer
    projector = getattr(self, self.projector_name)
    if self.config.model_name in ["ming-3.0-audio-tiny"]:
      # Ming encodes <=30 s chunks independently; the projector keeps only each chunk's valid frames.
      embeddings = projector(embeddings, mel_length=input_audio.shape[1])
    else:
      embeddings = projector(embeddings)

    return embeddings


class AudioDecoder(nnx.Module):
  """Speech generation head driven by the text decoder: hidden states -> audio latents -> waveform.

  Model-specific blocks (selected by `config.audio_decoder_block`) implement:
    * `init_state(batch)`: the per-sequence carry (e.g. previous latents).
    * `step(hidden, state, key)`: one generation step from the decoder's final-normed last hidden state
      `[B, 1, emb]`; returns `(latent [B, P, latent_dim], next decoder input embedding [B, 1, emb],
      done [B] bool, state)`.
    * `decode_audio(latents [B, N, latent_dim], num_latents)`: the vocoder, `[B, N * samples_per_latent]`.
    * `sample_rate`, `samples_per_latent`.
  The generic generation loop lives in `maxtext.inference.audio_decode`.
  """

  def __init__(self, config: Config, mesh: Mesh, *, rngs: nnx.Rngs):
    self.config = config
    self.mesh = mesh
    self.block_name = self._setup_audio_decoder_layers(rngs)

  def _setup_audio_decoder_layers(self, rngs):
    """Setup the audio decoder block specific to the model, instantiate NNX modules."""
    if self.config.audio_decoder_block == AudioDecoderBlockType.MING_TALKER:
      from maxtext.models import ming  # pylint: disable=import-outside-toplevel

      block_name = "MingTalker_0"
      setattr(self, block_name, ming.MingTalker(config=self.config, mesh=self.mesh, rngs=rngs))
      return block_name
    else:
      raise ValueError(f"No AudioDecoder implemented for audio_decoder_block={self.config.audio_decoder_block} yet")

  @property
  def block(self):
    return getattr(self, self.block_name)

  @property
  def sample_rate(self) -> int:
    return self.block.sample_rate

  @property
  def samples_per_latent(self) -> int:
    return self.block.samples_per_latent

  def init_state(self, batch: int):
    return self.block.init_state(batch)

  def step(self, hidden, state, key):
    return self.block.step(hidden, state, key)

  def decode_audio(self, latents, num_latents=None):
    return self.block.decode_audio(latents, num_latents)
