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

"""Transformer models."""

# pylint: disable=arguments-differ
# pylint: disable=no-name-in-module

from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import Mesh

from flax.core import FrozenDict
from flax.core.spmd import logical_axis_rules as flax_logical_axis_rules
from flax import nnx

from maxtext.common.common_types import AudioDecoderBlockType, Config, DECODING_ACTIVE_SEQUENCE_INDICATOR, DecoderBlockType, MODEL_MODE_AUTOREGRESSIVE, MODEL_MODE_TRAIN, MultimodalInput, VisionEncoderBlockType
from maxtext.layers.nnx_decoders import NNXDecoder
from maxtext.layers import initializers
from maxtext.layers import nnx_wrappers
from maxtext.layers.embeddings import Embed
from maxtext.layers.encoders import AudioDecoder, AudioEncoder, VisionEncoder
from maxtext.layers.multi_token_prediction import MultiTokenPredictionBlock
from maxtext.layers.quantizations import AqtQuantization as Quant
from maxtext.multimodal import processor as mm_processor
from maxtext.utils import max_logging
from maxtext.utils import sharding

# ------------------------------------------------------------------------------
# The network: Transformer Definitions
# ------------------------------------------------------------------------------


def transformer_as_linen(
    config: Config,
    mesh: Mesh,
    quant: Quant,
    model_mode: str = MODEL_MODE_TRAIN,
    *,
    name: str | None = None,
) -> nnx_wrappers.ToLinen:
  """Constructs an NNX Transformer wrapped as a Linen module. Deprecated.

  Returns a `TransformerLinen` that wraps the NNX-style Transformer so it can be
  driven through the Linen init/apply API. Nothing in MaxText needs this anymore;
  it is kept for callers of `model_creation_utils.from_config` without `rngs`.
  Pass `rngs` to `from_config` to get the NNX `Transformer` instead.

  Args:
    config (Config): The configuration object specifying model hyperparameters and options.
    mesh (Mesh): The JAX sharding mesh for device partitioning.
    quant (Quant): The quantization module or configuration to use.
    model_mode (str, optional): The operational mode for the model, e.g.
      training, prefill, or autoregressive. Defaults to `MODEL_MODE_TRAIN`.
    name (str, optional): Optional module name for construction.

  Returns:
    nnx_wrappers.ToLinen: An NNX Transformer wrapped as a Linen module.
  """
  max_logging.log(
      "WARNING: models.transformer_as_linen, and model_creation_utils.from_config without rngs, are deprecated."
      " Please pass rngs=nnx.Rngs(...) to from_config to get the NNX Transformer."
  )
  return TransformerLinen(
      Transformer,
      args=(),
      kwargs=FrozenDict(
          {
              "mesh": mesh,
              "config": config,
              "quant": quant,
              "model_mode": model_mode,
          }
      ),
      metadata_fn=initializers.variable_to_logically_partitioned,
      name=name,
  )


class TransformerLinen(nnx_wrappers.ToLinen):
  """Transformer model as a linen module."""

  def init(self, *args, model_mode: str = MODEL_MODE_TRAIN, **kwargs):
    """Initializes the model."""
    model_kwargs = self.kwargs.copy({"model_mode": model_mode})  # type: ignore[wrong-arg-types]
    module = self.clone(kwargs=model_kwargs)
    kwargs["model_mode"] = model_mode
    return nnx_wrappers.ToLinen.init(module, *args, **kwargs)

  def apply(self, *args, model_mode: str = MODEL_MODE_TRAIN, **kwargs):
    """Applies the model."""
    model_kwargs = self.kwargs.copy({"model_mode": model_mode})  # type: ignore[wrong-arg-types]
    module = self.clone(kwargs=model_kwargs)
    kwargs["model_mode"] = model_mode
    return nnx_wrappers.ToLinen.apply(module, *args, **kwargs)


class Transformer(nnx.Module):
  """An autoregressive transformer model."""

  # Make new attributes required, so that all Transformer dependencies (train, decode,
  # compile, etc) will error instead of silently use defaults.
  # pylint: disable=attribute-defined-outside-init
  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      quant: Quant,
      *,
      model_mode: str = MODEL_MODE_TRAIN,
      rngs: nnx.Rngs,
  ):
    """Initialize shared_embedding & decoder layers."""
    self.config = config
    self.mesh = mesh
    self.quant = quant
    self.model_mode = model_mode

    cfg = self.config
    mesh = self.mesh
    self.token_embedder = Embed(
        mesh=self.mesh,
        num_embeddings=cfg.vocab_size,
        num_features=cfg.emb_dim,
        dtype=cfg.dtype,
        attend_dtype=jnp.float32 if cfg.logits_dot_in_fp32 else cfg.dtype,  # for logit training stability
        embedding_init=jax.nn.initializers.normal(stddev=1.0),
        config=cfg,
        rngs=rngs,
    )
    # Audio-only multimodal models (e.g. Ming) have no vision tower.
    self.vision_encoder = (
        VisionEncoder(config=cfg, mesh=mesh, rngs=rngs)
        if getattr(cfg, "use_multimodal", False) and cfg.vision_encoder_block != VisionEncoderBlockType.NONE
        else None
    )
    self.audio_encoder = AudioEncoder(config=cfg, mesh=mesh, rngs=rngs) if getattr(cfg, "use_audio", False) else None
    self.decoder = NNXDecoder(config=cfg, mesh=mesh, quant=self.quant, model_mode=self.model_mode, rngs=rngs)
    # Speech generation head driven by the decoder's hidden states (text -> speech), see `audio_decode.py`.
    self.audio_decoder = (
        AudioDecoder(config=cfg, mesh=mesh, rngs=rngs) if cfg.audio_decoder_block != AudioDecoderBlockType.NONE else None
    )

    # If MTP is enabled via config, set up the MTP block.
    if getattr(self.config, "mtp_num_layers", 0) > 0:
      if self.config.decoder_block == DecoderBlockType.FLINT:
        raise ValueError("flint does not support multi-token prediction (mtp_num_layers > 0).")
      # Get the list of layer blueprints for the current model.
      layer_types = self.decoder.get_decoder_layers()
      # For MTP, we use the DecoderLayer blueprint to ensure architectural consistency.
      # By convention, this is the last layer in the list.
      mtp_layer = layer_types[-1]
      # With pipeline parallelism the MTP block runs under the PP-as-DP rules (see __call__), so under explicit sharding
      # it is built under them too. Without pipeline parallelism, or under auto, this context is a no-op.
      with sharding.pp_act_as_dp_construction_rules(self.config):
        self.mtp_block = MultiTokenPredictionBlock(
            config=self.config,
            mesh=self.mesh,
            transformer_layer_module=mtp_layer,
            decoder=self.decoder,
            rngs=rngs,
        )

    if cfg.decoder_block == DecoderBlockType.DEEPSEEK41 and cfg.ds41_dspark_num_layers > 0:
      from maxtext.models import deepseek41_dspark  # pylint: disable=import-outside-toplevel

      self.dspark_block = deepseek41_dspark.DeepSeek41DSparkBlock(
          config=cfg,
          mesh=mesh,
          quant=self.quant,
          rngs=rngs,
      )
    else:
      self.dspark_block = None
      if cfg.decoder_block == DecoderBlockType.DEEPSEEK41:
        max_logging.log(
            "DeepSeek-V4.1 DSpark (mtp.*) draft head is disabled by default (ds41_dspark_num_layers=0). "
            "Pass ds41_dspark_num_layers=3 ds41_dspark_block_size=5 "
            "to enable it and load all 2,401 mtp.* weights."
        )

  def no_op(self, *args, **kwargs):
    """A no-op method to allow the model to be used in a lazy context."""
    return

  def logits_from_hidden_states_for_vocab_tiling(self, hidden_states, deterministic, model_mode):
    """Computes logits from hidden states; used by vocabulary tiling."""
    return self.decoder.apply_output_head(
        shared_embedding=self.token_embedder,
        y=hidden_states,
        deterministic=deterministic,
        model_mode=model_mode,
    )

  def init_cache(self, cache_size: int, batch_size: int, dtype=jnp.float32):
    """Initializes the KV cache for the Transformer.

    Args:
      cache_size: The maximum size of the KV cache.
      batch_size: The batch size for which the cache is initialized.
      dtype: Data type for the cache. Defaults to `jnp.float32`.

    Returns:
      True if the cache is successfully initialized.
    """
    return True

  def __call__(
      self,
      decoder_input_tokens: jnp.ndarray,
      decoder_positions: jnp.ndarray,
      decoder_segment_ids=None,
      cache=None,
      encoder_images: jax.Array | None = None,
      encoder_image_masks: jax.Array | None = None,
      encoder_image_grids: jax.Array | None = None,
      encoder_image_position_ids: jax.Array | None = None,
      encoder_videos: jax.Array | None = None,
      encoder_video_masks: jax.Array | None = None,
      encoder_video_grid_thw: jax.Array | None = None,
      encoder_audios: jax.Array | None = None,
      enable_dropout=True,
      model_mode=MODEL_MODE_TRAIN,
      previous_chunk=None,
      true_length: int | None = None,
      slot: int | None = None,
      decoder_target_tokens: jax.Array | None = None,
      decoder_target_mask: jax.Array | None = None,
      kv_caches: list[jax.Array] | None = None,
      attention_metadata: dict[str, Any] | None = None,
      forced_routed_experts: jnp.ndarray | None = None,
      decoder_input_embeddings: jax.Array | None = None,
      skip_lm_head: bool = False,
      deepstack_visual_embeds: list[jax.Array] | None = None,
      deepstack_visual_mask: jax.Array | None = None,
  ):
    """Applies the Zero-1 FSDP wrapped Transformer model.

    This method handles the all-gather operation for model weights before
    applying the underlying Transformer model, and then releases them.

    Args:
      decoder_input_tokens: Input tokens for the decoder.
      decoder_positions: Positional encodings for the decoder inputs.
      decoder_input_embeddings: Precomputed token embeddings (optional).
      decoder_segment_ids: Segment IDs for the decoder inputs (optional).
      encoder_images: Encoder images for multimodal models (optional).
      enable_dropout: Whether to enable dropout. Defaults to True.
      previous_chunk: Previous chunk for incremental decoding (optional).
      true_length: True length of the prompt before padding (optional).
      slot: An integer representing the decode batch index selected for this request (optional).
      partition_spec: Partition specification for FSDP all-gather.
      decoder_target_tokens: Target tokens for the decoder (optional, used in MTP).
      decoder_target_mask: Target mask for the decoder (optional, used in MTP).
      nnx_method: Method to call on the NNX module (optional).
      kv_caches: List of KV caches for each attention layer, used when invoking from vLLM (optional).
      attention_metadata: Mapping to store attention metadata, used when invoking from vLLM (optional).
      deepstack_visual_embeds: Deepstack visual features of each layer, for callers that run the vision encoder
        themselves and pass decoder_input_embeddings (optional). Each is [batch, num_visual_tokens, emb_dim].
      deepstack_visual_mask: [batch, seq_len] mask of the tokens that deepstack_visual_embeds belong to
        (optional).

    Returns:
      Logits from the Transformer model. Logits, hidden_state, kv_caches if called by vLLM.
    """
    if decoder_segment_ids is not None and model_mode == MODEL_MODE_AUTOREGRESSIVE:
      raise ValueError(
          f"During autoregressive decoding we assume the tokens are in the active sequence"
          f" which is always {DECODING_ACTIVE_SEQUENCE_INDICATOR}."
      )

    multimodal_input, deepstack_visual_embeds = self._prepare_multimodal_input(
        decoder_input_tokens=decoder_input_tokens,
        encoder_images=encoder_images,
        encoder_image_masks=encoder_image_masks,
        encoder_image_grids=encoder_image_grids,
        encoder_image_position_ids=encoder_image_position_ids,
        encoder_videos=encoder_videos,
        encoder_video_masks=encoder_video_masks,
        encoder_video_grid_thw=encoder_video_grid_thw,
        encoder_audios=encoder_audios,
        enable_dropout=enable_dropout,
        deepstack_visual_embeds=deepstack_visual_embeds,
        deepstack_visual_mask=deepstack_visual_mask,
    )

    # With mtp_reuse_input_embedding, look up the token embeddings once here; the MTP block shifts them instead of
    # looking up the shifted tokens again, and the embedding table gets a single gradient.
    mtp_token_embeddings = None
    if (
        getattr(self.config, "mtp_reuse_input_embedding", False)
        and getattr(self.config, "mtp_num_layers", 0) > 0
        and decoder_input_embeddings is None
        and multimodal_input is None
    ):
      decoder_input_embeddings = self.decoder.embed_tokens(self.token_embedder, decoder_input_tokens, model_mode)
      mtp_token_embeddings = decoder_input_embeddings

    res = self.decoder(
        shared_embedding=self.token_embedder,
        decoder_input_tokens=decoder_input_tokens,
        decoder_input_embeddings=decoder_input_embeddings,
        decoder_positions=decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
        deterministic=not enable_dropout,
        model_mode=model_mode,
        previous_chunk=previous_chunk,
        slot=slot,
        multimodal_input=multimodal_input,
        kv_caches=kv_caches,
        attention_metadata=attention_metadata,
        deepstack_visual_embeds=deepstack_visual_embeds,
        forced_routed_experts=forced_routed_experts,
        skip_lm_head=skip_lm_head,
    )  # pytype: disable=wrong-keyword-args
    if isinstance(res, tuple) and len(res) == 4:
      logits, hidden_state, kv_caches, expert_indices = res
    else:
      logits, hidden_state, kv_caches = res
      expert_indices = None

    # If we are initializing the model AND MTP is enabled, we must create
    # dummy target tensors. This allows Flax to trace the MTPBlock and create
    # all its necessary parameters, without requiring the main training pipeline
    # to be aware of this initialization detail.
    # if self.is_initializing() and self.config.mtp_num_layers > 0:
    #   if decoder_target_tokens is None:
    #     dummy_shape = decoder_input_tokens.shape
    #     decoder_target_tokens = jnp.ones(dummy_shape, dtype=jnp.int32)
    #     decoder_target_mask = jnp.ones(dummy_shape, dtype=jnp.int32)
    #     decoder_segment_ids = jnp.ones(dummy_shape, dtype=jnp.int32)

    # The Multi-Token Prediction (MTP) block functions as a "side-car" to the main
    # model, active only during training. It computes an auxiliary loss based on
    # predicting multiple future tokens, as described in the DeepSeek-V3 paper.
    # To ensure architectural consistency, it uses two key components from the parent Transformer:
    #   1. The same `DecoderLayer` blueprint for its internal transformer blocks.
    #   2. The `shared_embedding` for both embedding future tokens and for its final
    #      logit projection.
    # Its only effect is to "sow" these losses; it does not alter the primary logits output.
    if getattr(self.config, "mtp_num_layers", 0) > 0:
      mtp_axis_rules = sharding.get_logical_axis_rules() or self.config.logical_axis_rules
      if getattr(self.config, "using_pipeline_parallelism", False):
        # The MTP block runs outside the pipeline. Like the non-pipelined decoder layers, let 'stage' act as
        # data parallelism; otherwise every stage redundantly computes (and holds) the whole MTP layer.
        mtp_axis_rules = sharding.logical_axis_rules_pp_act_as_dp(mtp_axis_rules)
      with flax_logical_axis_rules(mtp_axis_rules):
        self.mtp_block(
            shared_embedding=self.token_embedder,
            main_hidden_state=hidden_state,
            input_ids=decoder_input_tokens,
            target_ids=decoder_target_tokens,
            target_mask=decoder_target_mask,
            position_ids=decoder_positions,
            decoder_segment_ids=decoder_segment_ids,
            deterministic=not enable_dropout,
            model_mode=model_mode,
            main_token_embeddings=mtp_token_embeddings,
        )

    if self.config.attention in ("vllm_rpa", "vllm_batched_rpa"):
      # In vLLM, logits are computed separately after updating the KV cache.
      if expert_indices is not None:
        return hidden_state, kv_caches, expert_indices
      return hidden_state, kv_caches

    if skip_lm_head:
      return hidden_state

    return logits

  def _prepare_multimodal_input(
      self,
      *,
      decoder_input_tokens: jnp.ndarray,
      encoder_images: jax.Array | None = None,
      encoder_image_masks: jax.Array | None = None,
      encoder_image_grids: jax.Array | None = None,
      encoder_image_position_ids: jax.Array | None = None,
      encoder_videos: jax.Array | None = None,
      encoder_video_masks: jax.Array | None = None,
      encoder_video_grid_thw: jax.Array | None = None,
      encoder_audios: jax.Array | None = None,
      enable_dropout: bool = True,
      deepstack_visual_embeds: list[jax.Array] | None = None,
      deepstack_visual_mask: jax.Array | None = None,
  ):
    """Encodes optional image/video/audio inputs into a `MultimodalInput` bundle."""
    if deepstack_visual_embeds is not None:
      if encoder_images is not None or encoder_videos is not None:
        raise ValueError("Cannot pass both precomputed deepstack_visual_embeds and raw encoder_images/encoder_videos.")
      if deepstack_visual_mask is None:
        raise ValueError("deepstack_visual_mask is required when passing precomputed deepstack_visual_embeds.")

    bidirectional_mask_image = None
    bidirectional_mask_video = None
    image_embeddings = None
    video_embeddings = None
    audio_embeddings = None
    if getattr(self.config, "use_multimodal", False) and self.vision_encoder is not None and encoder_images is not None:
      image_embeddings, deepstack_visual_embeds = self.vision_encoder(  # pyrefly: ignore[not-callable]
          input_images=encoder_images,
          input_masks=encoder_image_masks,
          deterministic=not enable_dropout,
          image_grids=encoder_image_grids,
          image_position_ids=encoder_image_position_ids,
      )
      if encoder_image_position_ids is not None:
        encoder_image_masks = self.vision_encoder.image_token_mask(encoder_image_position_ids)
      bidirectional_mask_image = mm_processor.get_bidirectional_mask_vision(
          self.config, decoder_input_tokens, is_video=False
      )

    if getattr(self.config, "use_multimodal", False) and self.vision_encoder is not None and encoder_videos is not None:
      video_embeddings, deepstack_visual_embeds = self.vision_encoder(  # pyrefly: ignore[not-callable]
          input_images=encoder_videos,
          input_masks=encoder_video_masks,
          video_grid_thw=encoder_video_grid_thw,
          deterministic=not enable_dropout,
      )
      encoder_video_masks = mm_processor.downsample_video_mask_to_tokens(encoder_video_masks, self.config)
      bidirectional_mask_video = mm_processor.get_bidirectional_mask_vision(
          self.config, decoder_input_tokens, is_video=True
      )

    if getattr(self.config, "use_multimodal", False) and encoder_audios is not None and self.audio_encoder is not None:
      audio_embeddings = self.audio_encoder(input_audio=encoder_audios, deterministic=not enable_dropout)

    audio_masks = None
    if audio_embeddings is not None:
      audio_masks = mm_processor.get_bidirectional_mask_audio(self.config, decoder_input_tokens)

    multimodal_input = None
    if image_embeddings is not None or video_embeddings is not None or audio_embeddings is not None:
      multimodal_input = MultimodalInput(
          image_embeddings=image_embeddings,
          image_masks=encoder_image_masks,
          image_grids=encoder_image_grids,
          video_embeddings=video_embeddings,
          video_masks=encoder_video_masks,
          audio_embeddings=audio_embeddings,
          audio_masks=audio_masks,
          bidirectional_mask=bidirectional_mask_image,
          bidirectional_mask_video=bidirectional_mask_video,
      )
    elif deepstack_visual_mask is not None:
      # The caller already merged the modality embeddings, so the decoder only needs to know where to add the
      # deepstack features.
      multimodal_input = MultimodalInput(bidirectional_mask=deepstack_visual_mask)
    return multimodal_input, deepstack_visual_embeds

  def init_dspark_cache(self, batch_size: int, dtype=None):
    """Initializes the functional per-stage KV ring-buffer cache for DeepSeek-V4.1 DSpark."""
    if self.dspark_block is None:
      raise ValueError("init_dspark_cache requires DeepSeek-V4.1 DSpark to be enabled (ds41_dspark_num_layers > 0).")
    return self.dspark_block.init_cache(batch_size=batch_size, dtype=dtype)

  def forward_with_dspark_targets(
      self,
      decoder_input_tokens: jnp.ndarray,
      decoder_positions: jnp.ndarray,
      decoder_segment_ids=None,
      encoder_images: jax.Array | None = None,
      encoder_image_masks: jax.Array | None = None,
      encoder_image_grids: jax.Array | None = None,
      enable_dropout: bool = False,
      model_mode: str = MODEL_MODE_TRAIN,
      forced_routed_experts: jnp.ndarray | None = None,
      decoder_input_embeddings: jax.Array | None = None,
      skip_lm_head: bool = False,
  ):
    """Runs the DeepSeek-V4.1 backbone and returns `(logits, main_hidden)` for DSpark."""
    multimodal_input, deepstack_visual_embeds = self._prepare_multimodal_input(
        decoder_input_tokens=decoder_input_tokens,
        encoder_images=encoder_images,
        encoder_image_masks=encoder_image_masks,
        encoder_image_grids=encoder_image_grids,
        enable_dropout=enable_dropout,
    )
    logits, hidden_state, main_hidden = self.decoder(
        shared_embedding=self.token_embedder,
        decoder_input_tokens=decoder_input_tokens,
        decoder_input_embeddings=decoder_input_embeddings,
        decoder_positions=decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
        deterministic=not enable_dropout,
        model_mode=model_mode,
        multimodal_input=multimodal_input,
        deepstack_visual_embeds=deepstack_visual_embeds,
        forced_routed_experts=forced_routed_experts,
        skip_lm_head=skip_lm_head,
        capture_dspark_targets=True,
    )
    return (hidden_state if skip_lm_head else logits), main_hidden

  def forward_dspark(
      self,
      input_ids: jnp.ndarray,
      main_hidden: jnp.ndarray,
      start_pos: int | jax.Array,
      dspark_cache,
      *,
      temperature: float = 0.0,
      rng_key: jax.Array | None = None,
      forced_draft_ids: jnp.ndarray | None = None,
      valid_cache_len: jnp.ndarray | None = None,
      forced_routed_experts: jnp.ndarray | None = None,
      is_prefill: bool | None = None,
  ):
    """Runs DeepSeek-V4.1 DSpark speculative drafting (`(None, cache)` on prefill, `(DSparkOutput, cache)` on decode)."""
    if self.dspark_block is None:
      raise ValueError("forward_dspark requires DeepSeek-V4.1 DSpark to be enabled (ds41_dspark_num_layers > 0).")
    lm_head_weight = (
        self.token_embedder.embedding[...].T
        # getattr keeps compatibility with SimpleNamespace mock Transformer configs in unit tests.
        if getattr(self.config, "logits_via_embedding", False)
        else self.decoder.logits_dense.kernel[...]
    )
    return self.dspark_block(
        input_ids=input_ids,
        main_hidden=main_hidden,
        start_pos=start_pos,
        dspark_cache=dspark_cache,
        token_embedder=self.token_embedder,
        lm_head_weight=lm_head_weight,
        temperature=temperature,
        rng_key=rng_key,
        forced_draft_ids=forced_draft_ids,
        valid_cache_len=valid_cache_len,
        forced_routed_experts=forced_routed_experts,
        is_prefill=is_prefill,
    )
