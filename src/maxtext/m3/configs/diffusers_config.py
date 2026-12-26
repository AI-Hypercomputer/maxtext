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

"""Diffusion model configuration schema and hyperparameter definitions."""

from typing import Any, Optional
from maxtext.m3.configs.config import (
    BaseConfig,
    TransformerConfig,
)
from pydantic import BaseModel, ConfigDict, Field


class AutoencoderConfig(BaseModel):
  """Autoencoder (VAE) configurations for spatial and temporal image/video compression."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  vae_type: str = "autoencoder_kl"
  vae_class: str = ""
  z_dim: int = 16
  temperal_downsample: list[bool] = Field(default_factory=lambda: [False, True, True])
  base_dim: Optional[int] = None
  decoder_base_dim: Optional[int] = None
  dim_mult: list[int] = Field(default_factory=list)
  num_res_blocks: Optional[int] = None
  attn_scales: list[float] = Field(default_factory=list)
  dropout: float = 0.0
  is_residual: bool = False
  in_channels: Optional[int] = None
  out_channels: Optional[int] = None
  patch_size: Optional[int] = None
  scale_factor_temporal: Optional[int] = None
  scale_factor_spatial: Optional[int] = None
  latents_mean: list[float] = Field(default_factory=list)
  latents_std: list[float] = Field(default_factory=list)
  vae_weights_dtype: Any = "float32"
  vae_dtype: Any = "float32"
  replicate_vae: bool = False
  vae_decode_chunk: int = 1
  vae_encode_chunk: int = 4
  vae_spatial: int = -1
  vae_logical_axis_rules: tuple = ()


class SchedulerConfig(BaseModel):
  """Diffusion noise scheduling, flow matching, and ODE solver configurations."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  scheduler_type: str = "unipc_multistep"
  scheduler_dtype: Any = "float32"
  prediction_type: str = "flow_prediction"
  flow_shift: float = 5.0
  guidance_scale: float = 5.0
  guidance_rescale: float = 0.0
  num_inference_steps: int = 50
  timestep_bias: dict = Field(default_factory=dict)


class TextEncoderConfig(BaseModel):
  """Text conditioning and tokenizer configurations."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  text_encoder_type: str = "umt5"
  text_encoder_class: str = ""
  text_encoder_dtype: Any = "float32"
  tokenizer_subfolder: str = "tokenizer"
  max_sequence_length: int = 512
  use_batched_text_encoder: bool = False
  text_encoder_logical_axis_rules: tuple = ()


class ImageEncoderConfig(BaseModel):
  """Image conditioning encoder configurations (e.g. CLIP vision tower for I2V)."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  # dtype of the I2V CLIP image encoder (Wan 2.1 I2V). Empty when the model has no image encoder.
  image_encoder_dtype: Any = ""
  # Import path of the image encoder (e.g. Wan 2.1 I2V's CLIP vision tower). Set only for models with one; the
  # pipeline loads the image encoder from the checkpoint exactly when this is set.
  image_encoder_class: str = ""
  # Subfolder inside `pretrained_model_name_or_path` for the image processor.
  image_processor_subfolder: str = "image_processor"


class AudioEncoderConfig(BaseModel):
  """Audio conditioning encoder configurations (e.g. Wav2Vec2 tower for S2V)."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  # dtype of the S2V Wav2Vec2 audio encoder (Wan 2.2 S2V). Empty when the model has no audio encoder.
  audio_encoder_dtype: Any = ""
  # Import path of the audio encoder (e.g. Wan 2.2 S2V's Wav2Vec2 tower).
  audio_encoder_class: str = ""
  # Subfolder inside `pretrained_model_name_or_path` for the audio feature extractor.
  audio_processor_subfolder: str = ""


class DiffusionTransformerConfig(TransformerConfig):
  """Diffusion Transformer (DiT) architecture and execution configurations extending base TransformerConfig."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  transformer_class: str = ""
  wan_transformer_pretrained_model_name_or_path: str = ""
  # Kept as a tuple (hashable for JAX static args / jit cache keys) even though checkpoint JSON stores a list.
  patch_size: tuple[int, int, int] = (1, 2, 2)
  num_attention_heads: int = 40
  attention_head_dim: int = 128
  in_channels: int = 16
  out_channels: int = 16
  text_dim: int = 4096
  freq_dim: int = 256
  ffn_dim: int = 13824
  qk_norm: str = "rms_norm_across_heads"
  cross_attn_norm: bool = True
  eps: float = 1e-6
  image_dim: Optional[int] = None
  added_kv_proj_dim: Optional[int] = None
  image_seq_len: Optional[int] = None
  rope_max_seq_len: int = 1024
  flash_block_sizes: Optional[Any] = None
  flash_min_seq_length: int = 4096
  use_experimental_scheduler: bool = True
  ulysses_shards: int = -1
  ulysses_attention_chunks: int = 1
  attention_sharding_uniform: bool = True
  mask_padding_tokens: bool = True
  jit_initializers: bool = True
  from_pt: bool = True
  scan_diffusion_loop: bool = False
  enable_jax_named_scopes: bool = False


class DiffusionPipelineConfig(BaseModel):
  """End-to-end diffusion pipeline, sampling, and conditioning hyperparameters."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  pretrained_model_name_or_path: str = ""
  model_name: str = ""
  model_type: str = "T2V"
  # Fully-qualified import path of the diffusion pipeline class (e.g.
  # `maxtext.m3.diffuser_pipelines.wan_pipeline.WanPipeline2_1`). Declared in each model YAML so `sample.py`
  # does not need a central model-to-pipeline registry.
  pipeline_class: str = ""
  # `model_type`s this model config implements; empty means no restriction.
  supported_types: list[str] = Field(default_factory=list)
  prompt: str = ""
  prompt_2: str = ""
  negative_prompt: str = ""
  prompt_file: str = ""
  # I2V / S2V conditioning image: a local path or URL (anything `diffusers.utils.load_image` accepts). Empty for T2V.
  image_path: str = ""
  # S2V conditioning audio: a local path or URL to a wav/audio file. Empty for T2V / I2V.
  audio_path: str = ""
  do_classifier_free_guidance: bool = True
  height: int = 720
  width: int = 1280
  num_frames: int = 81
  fps: int = 16

  # Cache optimizations
  use_cfg_cache: bool = False
  use_kv_cache: bool = False
  use_magcache: bool = False
  magcache_thresh: float = 0.12
  magcache_K: int = 2
  retention_ratio: float = 0.2
  mag_ratios_base: list = Field(default_factory=list)

  # Adaptors and control
  enable_lora: bool = False
  lora_config: dict = Field(default_factory=dict)
  controlnet_model_name_or_path: str = ""
  controlnet_from_pt: bool = True
  controlnet_conditioning_scale: float = 0.5
  controlnet_image: str = ""
  quantization: str = ""
  use_qwix_quantization: bool = False
  qwix_module_path: str = ""
  weight_quantization_calibration_method: str = "absmax"
  act_quantization_calibration_method: str = "absmax"
  bwd_quantization_calibration_method: str = "absmax"


class ParamMappingConfig(BaseModel):
  """Checkpoint conversion parameter mapping configuration for Diffusers models."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  # Diffusers subfolder -> MaxText NNX model class import path (empty entries are ignored).
  components: dict[str, str] = Field(default_factory=dict)
  # Transformer param name substrings kept in float32 regardless of weights_dtype.
  fp32_param_keywords: list[str] = Field(default_factory=list)
  # Whether the transformer supports scan_layers=True during checkpoint conversion.
  supports_scan_layers: bool = True
  # Per-component preset and/or declarative mapping rules:
  # {component: {"preset": str, "extra_linears": {...}, "extra_convs": {...},
  #              "extra_params": {...}, "extra_indexed_groups": [...]}}
  component_mappings: dict[str, dict[str, Any]] = Field(default_factory=dict)
  # Optional native (non-diffusers, no model_index.json) checkpoint layout and download globs.
  native_component_layout: Optional[dict[str, dict[str, Any]]] = None
  native_download_patterns: Optional[list[str]] = None


class DiffusionConfig(BaseConfig):
  """Top-level diffusion model configuration orchestrating core and modular diffusers components."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  autoencoder: AutoencoderConfig = Field(default_factory=AutoencoderConfig)
  scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
  text_encoder: TextEncoderConfig = Field(default_factory=TextEncoderConfig)
  image_encoder: ImageEncoderConfig = Field(default_factory=ImageEncoderConfig)
  audio_encoder: AudioEncoderConfig = Field(default_factory=AudioEncoderConfig)
  transformer: DiffusionTransformerConfig = Field(default_factory=DiffusionTransformerConfig)
  pipeline: DiffusionPipelineConfig = Field(default_factory=DiffusionPipelineConfig)
  param_mapping: ParamMappingConfig = Field(default_factory=ParamMappingConfig)
