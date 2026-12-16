# Copyright 2023–2025 Google LLC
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

# pylint: disable=line-too-long, disable=bare-except, consider-using-generator
"""Utils that are only interesting to MaxText."""

import functools
import os
from typing import Any, Sequence

from flax import nnx, traverse_util
from flax.core.spmd import logical_axis_rules as axis_rules
from flax.training.train_state import TrainState
import jax
from jax.experimental import mesh_utils
from jax.experimental.serialize_executable import deserialize_and_load
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding
from maxtext.common import checkpointing
from maxtext.common import train_state_nnx
from maxtext.common.common_types import (
    ATTENTION_LB_IDS,
    AttentionType,
    DecoderBlockType,
    ReorderStrategy,
    ShardMode,
    VisionEncoderBlockType,
)
from maxtext.configs import pyconfig
from maxtext.configs import types
from maxtext.experimental.lineage import lineage_adapter
from maxtext.multimodal import processor as mm_processor
from maxtext.trainers.diloco import diloco
from maxtext.trainers.diloco import utils as diloco_utils
from maxtext.utils import elastic_utils
from maxtext.utils import gcs_utils
from maxtext.utils import index_share_utils
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import sharding
import numpy as np
import optax
import orbax.checkpoint.experimental.emergency.checkpoint_manager as emergency_checkpoint_manager
import orbax.checkpoint.experimental.emergency.replicator_checkpoint_manager as emergency_replicator_checkpoint_manager

OVERWRITE_WITH_GRADIENT = "_overwrite_with_gradient"


def get_input_data_sharding(config, mesh):
  max_logging.log(
      "WARNING: Function maxtext_utils.get_input_data_sharding is deprecated. Please use sharding.get_input_data_sharding."
  )
  return sharding.get_input_data_sharding(config, mesh)


def assert_params_sufficiently_sharded(params, mesh, tolerance):
  max_logging.log(
      "WARNING: Function maxtext_utils.assert_params_sufficiently_sharded is deprecated."
      "Please use sharding.assert_params_sufficiently_sharded."
  )
  return sharding.assert_params_sufficiently_sharded(params, mesh, tolerance)


def add_data_to_sharding(mesh, path, aval, shardings):
  max_logging.log(
      "WARNING: Function maxtext_utils.add_data_to_sharding is deprecated. Please use sharding.add_data_to_sharding."
  )
  return sharding.add_data_to_sharding(mesh, path, aval, shardings)


def maybe_update_params_sharding_with_opt(config, state_mesh_shardings):
  max_logging.log(
      "WARNING: Function maxtext_utils.maybe_update_params_sharding_with_opt is deprecated."
      "Please use sharding.maybe_update_params_sharding_with_opt."
  )
  return sharding.maybe_update_params_sharding_with_opt(config, state_mesh_shardings)


def all_gather_over_fsdp(variables, sharding_info, mesh, logical_axis_rules, shard_mode):
  max_logging.log(
      "WARNING: Function maxtext_utils.all_gather_over_fsdp is deprecated. Please use sharding.all_gather_over_fsdp."
  )
  return sharding.all_gather_over_fsdp(variables, sharding_info, mesh, logical_axis_rules, shard_mode)


def get_functional_train_with_signature(
    train_step, data_sharding, state_mesh_shardings, model, config, params_shardings=None
):
  """Get the shardings (both state and data) for `train_step`."""
  functional_train = functools.partial(train_step, model, config, state_mesh_shardings, params_shardings)
  functional_train.__name__ = "train_step"  # pyrefly: ignore[missing-attribute]
  batch_sharding = sharding.get_input_batch_sharding(config, data_sharding)
  in_shardings = (state_mesh_shardings, batch_sharding)  # State, batch
  out_shardings = (state_mesh_shardings, None)  # State, metrics
  static_argnums = ()  # We partial out the static argnums of model and config
  donate_argnums = 0  # This is the index of the state - we allow the compiler to make use of this memory.
  return functional_train, in_shardings, out_shardings, static_argnums, donate_argnums


def get_functional_eval_with_signature(eval_step, data_sharding, state_mesh_shardings, model, config):
  """Get the shardings (both state and data) for `eval_step`."""
  functional_eval = functools.partial(eval_step, model, config)
  functional_eval.__name__ = "eval_step"  # pyrefly: ignore[missing-attribute]
  batch_sharding = sharding.get_input_batch_sharding(config, data_sharding)
  in_shardings = (state_mesh_shardings, batch_sharding)  # State, batch
  out_shardings = None  # metrics
  static_argnums = ()  # We partial out the static argnums of model, config
  donate_argnums = ()  # state will be kept instead of being donated in eval_step
  return functional_eval, in_shardings, out_shardings, static_argnums, donate_argnums


def shard_reorder_causal_load_balanced(
    batch, cp_size, shard_mode, reorder_strategy=ReorderStrategy.DUAL_CHUNK_SWAP, hardware="tpu"
):
  """Shard the output of the reordered sequence."""
  reordered = max_utils.reorder_causal_load_balanced(batch, cp_size, reorder_strategy, hardware)
  for _, v in batch.items():
    if isinstance(v, jax.Array):
      reordered = sharding.maybe_shard_with_name(reordered, v.sharding, shard_mode)
      break
  return reordered


def get_reorder_callable(cp_size, shard_mode, reorder_strategy=ReorderStrategy.DUAL_CHUNK_SWAP, hardware="tpu"):
  """Creates a callable that can be used with map() to reorder batches."""
  return functools.partial(
      shard_reorder_causal_load_balanced,
      cp_size=cp_size,
      shard_mode=shard_mode,
      reorder_strategy=reorder_strategy,
      hardware=hardware,
  )


def get_shaped_batch(config, batch_sharding=None, is_eval=False):
  """Return the shape of the batch - this is what eval_shape would return for the
  output of create_data_iterator, but eval_shape doesn't work, see b/306901078."""
  global_batch_size = config.global_batch_size_to_load_eval if is_eval else config.global_batch_size_to_load
  base_sharding = batch_sharding.get("inputs") if isinstance(batch_sharding, dict) else batch_sharding
  if config.enable_diloco:
    batch_shape = (
        config.num_diloco_replicas,
        global_batch_size // config.num_diloco_replicas,
        config.max_target_length,
    )
  else:
    batch_shape = (global_batch_size, config.max_target_length)
  def _sh(key):
    return batch_sharding[key] if isinstance(batch_sharding, dict) else batch_sharding

  shaped_batch = {}
  shaped_batch["inputs"] = jax.ShapeDtypeStruct(batch_shape, jnp.int32, sharding=base_sharding)
  # MRoPE uses (batch, seq, 3); same batch/seq axes as 1D positions so base_sharding applies as-is.
  position_shape = batch_shape + (3,) if config.use_mrope and config.use_multimodal else batch_shape
  shaped_batch["inputs_position"] = jax.ShapeDtypeStruct(position_shape, jnp.int32, sharding=base_sharding)
  shaped_batch["inputs_segmentation"] = jax.ShapeDtypeStruct(batch_shape, jnp.int32, sharding=base_sharding)
  shaped_batch["targets"] = jax.ShapeDtypeStruct(batch_shape, jnp.int32, sharding=base_sharding)
  shaped_batch["targets_position"] = jax.ShapeDtypeStruct(batch_shape, jnp.int32, sharding=base_sharding)
  shaped_batch["targets_segmentation"] = jax.ShapeDtypeStruct(batch_shape, jnp.int32, sharding=base_sharding)
  if getattr(config, "training_objective", "causal_lm") == "block_diffusion":
    shaped_batch["corruption_mask"] = jax.ShapeDtypeStruct(batch_shape, jnp.int32, sharding=base_sharding)
    shaped_batch["targets_loss_mask"] = jax.ShapeDtypeStruct(batch_shape, jnp.int32, sharding=base_sharding)
  if config.use_multimodal:
    is_olmo_mm = (
        getattr(getattr(config, "vision_encoder_block", None), "value", str(getattr(config, "vision_encoder_block", "")))
        == "olmo35"
    )
    batch_size = config.micro_batch_size_to_eval_on if is_eval else config.micro_batch_size_to_train_on
    is_video = getattr(config, "video_max_grid_t", None) is not None
    if is_olmo_mm:
      image_shape = mm_processor.get_dummy_image_shape_for_init(config, batch_size=global_batch_size)
      img_sz = config.image_size_for_vit
      img_h, img_w = tuple(img_sz) if isinstance(img_sz, (list, tuple)) else (int(img_sz), int(img_sz))
      patch = config.patch_size_for_vit
      pool_h, pool_w = (img_h // patch + 1) // 2, (img_w // patch + 1) // 2
      n_crops = int(config.olmo_max_crops_per_seq)
      n_pooled = (
          int(config.olmo_max_pooled_patches_per_seq)
          if getattr(config, "olmo_max_pooled_patches_per_seq", 0) > 0
          else n_crops * pool_h * pool_w
      )
      pool_size = int(getattr(config, "olmo_connector_pool_size", 4))
      shaped_batch["images"] = jax.ShapeDtypeStruct(
          batch_shape[:-1] + image_shape[1:], config.dtype_mm, sharding=_sh("images")
      )
      shaped_batch["pooled_patches_idx"] = jax.ShapeDtypeStruct(
          batch_shape[:-1] + (n_pooled, pool_size), jnp.int32, sharding=_sh("pooled_patches_idx")
      )
    elif is_video:
      max_t = config.video_max_grid_t
      max_h = config.video_max_grid_h
      max_w = config.video_max_grid_w
      tps = config.temporal_patch_size_for_vit
      patch = config.patch_size_for_vit
      channels = config.num_channels_for_vit
      video_shape = (batch_size, channels, max_t * tps, max_h * patch, max_w * patch)
      video_mask_shape = (batch_size, 1, max_t * tps, max_h * patch, max_w * patch)
      shaped_batch["images"] = jax.ShapeDtypeStruct(video_shape, jnp.float32, sharding=base_sharding)
      shaped_batch["image_masks"] = jax.ShapeDtypeStruct(video_mask_shape, jnp.int32, sharding=base_sharding)
      shaped_batch["video_grid_thw"] = jax.ShapeDtypeStruct((batch_size, 3), jnp.int32, sharding=base_sharding)
    else:
      if sharding.is_ds41_multimodal(config):
        img_dtype = jnp.float32
        base_shape = mm_processor.get_dummy_image_shape_for_init(
            getattr(config, "model_name", ""),
            batch_size=global_batch_size,
            config=config,
        )
        if getattr(config, "enable_diloco", False):
          image_shape = (
              config.num_diloco_replicas,
              global_batch_size // config.num_diloco_replicas,
          ) + base_shape[1:]
        else:
          image_shape = base_shape
        img_shd = (
            batch_sharding["images"]
            if isinstance(batch_sharding, dict) and "images" in batch_sharding
            else sharding.get_ds41_image_sharding(
                base_sharding, enable_diloco=bool(getattr(config, "enable_diloco", False))
            )
        )
      else:
        img_batch_size = batch_size
        img_dtype = jnp.int32
        image_shape = mm_processor.get_dummy_image_shape_for_init(
            getattr(config, "model_name", ""), batch_size=img_batch_size, config=config
        )
        img_shd = base_sharding
      # Audio-only multimodal models (e.g. Ming) have no vision tower and no "images" feature.
      if image_shape:
        shaped_batch["images"] = jax.ShapeDtypeStruct(image_shape, img_dtype, sharding=img_shd)
      else:
        max_logging.warning(
            f"get_dummy_image_shape_for_init returned empty shape for {config.model_name!r}; "
            "omitting 'images' from shaped_batch (expected for audio-only models)."
        )
      if (
          image_shape
          and sharding.is_ds41_multimodal(config)
          and (
              getattr(config, "dataset_type", "synthetic") in ("grain", "hf")
              or bool(getattr(config, "ds41_dynamic_vision_grid", False))
          )
      ):
        enable_diloco = bool(getattr(config, "enable_diloco", False))
        img_mask_shd = (
            batch_sharding["image_masks"]
            if isinstance(batch_sharding, dict) and "image_masks" in batch_sharding
            else sharding.get_ds41_image_mask_sharding(base_sharding, enable_diloco=enable_diloco)
        )
        img_grid_shd = (
            batch_sharding["image_grids"]
            if isinstance(batch_sharding, dict) and "image_grids" in batch_sharding
            else sharding.get_ds41_image_grid_sharding(base_sharding, enable_diloco=enable_diloco)
        )
        shaped_batch["image_masks"] = jax.ShapeDtypeStruct(image_shape[:-2], jnp.int32, sharding=img_mask_shd)
        shaped_batch["image_grids"] = jax.ShapeDtypeStruct(image_shape[:-2] + (2,), jnp.int32, sharding=img_grid_shd)
      elif image_shape and "llama4" in config.model_name:
        # Image masks are only used by Llama4 (shape (B*N, num_tiles)) for empty tiles.
        # Other multimodal models (Gemma, Qwen, ...) leave masks unset.
        shaped_batch["image_masks"] = jax.ShapeDtypeStruct(image_shape[:2], jnp.int32, sharding=base_sharding)
  if config.use_audio:
    audio_shape = mm_processor.get_dummy_audio_shape_for_init(config, batch_size=global_batch_size)
    shaped_batch["audios"] = jax.ShapeDtypeStruct(audio_shape, jnp.float32, sharding=base_sharding)
  return shaped_batch


def should_prevent_cse_in_remat(config):
  """Determines whether to prevent common subexpression elimination (CSE) in remat.

  CSE should not be prevented when:
  1. Layers are being scanned (scan_layers=True), OR
  2. Gradient accumulation is enabled (gradient_accumulation_steps > 1) on GPU hardware

  Args:
    config: Configuration object with scan_layers, gradient_accumulation_steps, and hardware

  Returns:
    bool: True if CSE should be prevented, False otherwise
  """
  if config.scan_layers:
    return False

  if config.gradient_accumulation_steps > 1 and config.hardware in ("gpu", "gpu_multiprocess"):
    return False

  return True


def should_prevent_cse_in_scanned_layer_remat(config):
  """`prevent_cse` for the remat of the scanned decoder layer stack (the lax.scan body over layers).

  `scan_remat_prevent_cse=True` turns it on for this remat only. XLA peels iterations out of the layer while loop
  (double buffering); without prevent_cse their backward recompute can be CSE'd with the forward values, which then
  stay live from the forward to the backward instead of being recomputed. Other remat call sites keep
  `should_prevent_cse_in_remat`.
  """
  return config.scan_remat_prevent_cse or should_prevent_cse_in_remat(config)


_GDN_REMAT_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "gdn": (
        "gdn_qkv",
        "gdn_b",
        "gdn_a",
        "gdn_core_attn_out",
        "gdn_t_inv",
        "gdn_chunk_states",
    ),
    "gdn_states": (
        "gdn_core_attn_out",
        "gdn_t_inv",
        "gdn_chunk_states",
    ),
    "gdn_cp_state": (
        "gdn_cp_conv_halo",
        "gdn_cp_m_local",
        "gdn_cp_s_in",
    ),
}


def _expand_gdn_remat_names(names: list[str]) -> list[str]:
  """Expands composite GatedDeltaNet custom remat keys while preserving order and deduplicating."""
  expanded: list[str] = []
  for name in names:
    expanded.extend(_GDN_REMAT_EXPANSIONS.get(name, (name,)))
  return list(dict.fromkeys(expanded))


def get_save_and_offload_names(config) -> tuple[list[str], list[str]]:
  """Returns the ``(save_names, offload_names)`` split for remat policies built via
  ``jax.checkpoint_policies.save_and_offload_only_these_names``.

  ``save_names`` are checkpointed tensors kept in device HBM; ``offload_names`` are moved to
  pinned host. This is the single source of truth shared by ``Decoder.get_remat_policy`` (which
  builds the save-and-offload policy) and by models that use custom ways to handle offload (
  e.g. Gemma4's global-layer with scan). It also makes ``remat_policy=custom`` with tensors marked
  ``offload`` resolve to the same name sets as the named presets.

  Returns a ``(save_names, offload_names)`` tuple:
    * ``custom``: ``(config.tensors_on_device, config.tensors_to_offload)`` -- the per-tensor
      assignments. Either list may be empty: all tensors set to ``device`` gives an empty offload
      list, all set to ``remat`` gives ``([], [])``. With
      ``context_parallel_attention_load_balance_hoist_ids``, ``ATTENTION_LB_IDS`` is saved too.
    * ``qkv_proj_offloaded`` / ``minimal_offloaded``: ``([], <hardcoded offload names>)`` -- presets
      that only offload and save nothing on device (except ``'moe_combine_order'`` when
      ``moe_ring_pipeline_mode == 'combine_per_chunk'``).
    * any other policy (``full``, ``minimal``, ``save_*``, ``none``, ...): ``([], [])`` -- these do
      not use ``save_and_offload_only_these_names``, so they contribute no names to this split.
      Note ``([], [])`` here means "no names for this split", not that the policy saves nothing
      overall (e.g. ``save_out_proj`` still saves ``out_proj`` via ``save_only_these_names``).
  """
  combine_save = ["moe_combine_order"] if config.moe_ring_pipeline_mode == "combine_per_chunk" else []
  if config.remat_policy == "qkv_proj_offloaded":
    return list(combine_save), ["query_proj", "value_proj", "key_proj", "kv_proj"]
  if config.remat_policy == "minimal_offloaded":
    return list(combine_save), [
        "query_proj",
        "value_proj",
        "key_proj",
        "kv_proj",
        "qkv_proj",
        "out_proj",
        "mlpwi_0",
        "mlpwi_1",
        "mlpwi",
        "mlpwo",
    ]
  if config.remat_policy == "custom":
    offload_raw = list(config.tensors_to_offload or [])
    extra_save = [n for n in combine_save if n not in offload_raw]
    save_names = _expand_gdn_remat_names(list(config.tensors_on_device or []) + extra_save)
    offload_names = _expand_gdn_remat_names(offload_raw)
    overlap = sorted(set(save_names) & set(offload_names))
    if overlap:
      raise ValueError(
          "GDN custom remat settings place the same checkpointed tensors in both device HBM and host offload: "
          f"{overlap}. Choose compatible locations for 'gdn' and 'gdn_states'."
      )
    if getattr(config, "context_parallel_attention_load_balance_hoist_ids", False) and ATTENTION_LB_IDS not in save_names:
      # On device: the saved value depends only on the batch, so jax.lax.scan keeps one copy, outside the layer loop.
      save_names.append(ATTENTION_LB_IDS)
    return save_names, offload_names
  return [], []


def load_compiled(config, partial_train, state, execution_devices, data_sharding=None):
  """# Loading a serialized compiled train step function."""

  # Currently partial_train and state  are needed to reconstruct
  # input/output shapes to construct the in_trees and out_trees for load API
  # Parker is working on a serializing these
  def load_serialized_compiled(save_name):
    with open(save_name, "rb") as f:
      return f.read()

  def get_train_input_output_trees(func, input_args, input_kwargs):
    _, in_tree_recreated = jax.tree_util.tree_flatten((input_args, input_kwargs))
    out_shaped = jax.eval_shape(func, *input_args, **input_kwargs)
    _, out_tree_recreated = jax.tree_util.tree_flatten(out_shaped)
    return in_tree_recreated, out_tree_recreated

  serialized_compiled = load_serialized_compiled(config.compiled_trainstep_file)
  shaped_batch = get_shaped_batch(config, batch_sharding=data_sharding)
  shaped_input_args = (state, shaped_batch)
  shaped_input_kwargs = {}
  in_tree, out_tree = get_train_input_output_trees(partial_train, shaped_input_args, shaped_input_kwargs)
  p_train_step = deserialize_and_load(serialized_compiled, in_tree, out_tree, execution_devices=execution_devices)
  return p_train_step


def calculate_tokens_training_per_device(config):
  """Calculate training Tokens per device"""
  logical_batch = getattr(config, "logical_global_batch_size_to_train_on", None)
  num_devices = getattr(config, "num_target_devices", None)
  if isinstance(logical_batch, int) and isinstance(num_devices, int) and num_devices > 0:
    return config.max_target_length * logical_batch / num_devices
  return config.max_target_length * config.per_device_batch_size * config.gradient_accumulation_steps


def _is_full_attention(config) -> bool:
  """Returns True when config requests bidirectional (non-causal) full attention."""
  return getattr(config, "attention_type", "global") == AttentionType.FULL.value


def calculate_gemma2_tflops_training_per_device(config, total_ffn_flops, qkv_flops, projection_flops, embedding_flops):
  """
  Calculate training TFLOP for Gemma2 as in Gemma2 we combine [local_attention, global_attention] into one decoder
  layer and we use sliding window attention in local_attention
  """
  window = min(config.sliding_window_size, config.max_target_length)
  global_multiplier = 4 if _is_full_attention(config) else 2
  global_attention_flops = (
      global_multiplier
      * config.per_device_batch_size
      * config.max_target_length**2
      * config.num_query_heads
      * config.head_dim
  )
  local_causal_flops = (
      4
      * config.per_device_batch_size
      * (config.max_target_length * window - 0.5 * window**2)
      * config.num_query_heads
      * config.head_dim
  )
  attention_flops = global_attention_flops + local_causal_flops
  attention_tflops = attention_flops * config.num_decoder_layers * 3 / 10**12

  # multiply num_decoder_layers by 2 because we combine [local_attention, global_attention] into one decoder layer
  learnable_weight_tflops = (
      ((total_ffn_flops + qkv_flops + projection_flops) * config.num_decoder_layers * 2 + embedding_flops) * 3 / 10**12
  )

  return attention_tflops, learnable_weight_tflops


def calculate_mixed_attention_model_tflops_training_per_device(
    config, total_ffn_flops_all_layers, qkv_flops, projection_flops, embedding_flops, attention_pattern_length
):
  """
  Calculate training TFLOPs for models with a mixed attention pattern of local
  and global attention layers, like Gemma3 and GPT-OSS.
  """
  num_layers = config.num_decoder_layers

  num_global_layers = num_layers // attention_pattern_length
  num_local_layers = num_layers - num_global_layers

  # Global causal attention uses a multiplier of 2 (lower-triangular half);
  # non-causal bidirectional full attention computes the entire S x S matrix (multiplier of 4).
  global_multiplier = 4 if _is_full_attention(config) else 2
  global_attention_flops_per_layer = (
      global_multiplier
      * config.per_device_batch_size
      * config.max_target_length**2
      * config.num_query_heads
      * config.head_dim
  )

  # Local sliding window attention directly computes the exact causal interactions
  # via the formula `(T * W - 0.5 * W^2)`. Therefore, we use the base multiplier of 4.
  window = min(config.sliding_window_size, config.max_target_length)
  local_causal_flops_per_layer = (
      4
      * config.per_device_batch_size
      * (config.max_target_length * window - 0.5 * window**2)
      * config.num_query_heads
      * config.head_dim
  )

  attention_flops = num_global_layers * global_attention_flops_per_layer + num_local_layers * local_causal_flops_per_layer

  # Convert to TFLOPs and multiply by 3 for fwd/bwd pass
  attention_tflops = attention_flops * 3 / 10**12

  total_learnable_flops = total_ffn_flops_all_layers

  total_learnable_flops += (qkv_flops + projection_flops) * num_layers + embedding_flops

  learnable_weight_tflops = total_learnable_flops * 3 / 10**12

  return attention_tflops, learnable_weight_tflops


def calculate_gemma4_tflops_training_per_device(
    config, total_ffn_flops_all_layers, embedding_flops, attention_pattern_length
):
  """
  Calculate training TFLOPs for Gemma 4.
  Gemma 4 has specific quirks:
  - Different QKV projection sizes for local vs. global layers.
  - Global-only KV sharing and varying global head dimensions.
  """
  num_layers = config.num_decoder_layers

  num_global_layers = num_layers // attention_pattern_length
  num_local_layers = num_layers - num_global_layers

  kv_multiplier = 1 if config.share_kv_projections else 2
  global_head_dim = config.global_head_dim or config.head_dim
  global_num_kv_heads = config.global_num_kv_heads or config.num_kv_heads

  # Global causal attention uses a multiplier of 2 (lower-triangular half);
  # non-causal bidirectional full attention computes the entire S x S matrix (multiplier of 4).
  global_multiplier = 4 if _is_full_attention(config) else 2
  global_attention_flops_per_layer = (
      global_multiplier
      * config.per_device_batch_size
      * config.max_target_length**2
      * config.num_query_heads
      * global_head_dim
  )

  # Local sliding window attention directly computes the exact causal interactions
  # via the formula `(T * W - 0.5 * W^2)`. Therefore, we use the base multiplier of 4.
  window = min(config.sliding_window_size, config.max_target_length)
  local_causal_flops_per_layer = (
      4
      * config.per_device_batch_size
      * (config.max_target_length * window - 0.5 * window**2)
      * config.num_query_heads
      * config.head_dim
  )

  attention_flops = num_global_layers * global_attention_flops_per_layer + num_local_layers * local_causal_flops_per_layer

  # Convert to TFLOPs and multiply by 3 for fwd/bwd pass
  attention_tflops = attention_flops * 3 / 10**12

  global_qkv_flops_per_layer = (
      2
      * config.per_device_batch_size
      * config.max_target_length
      * config.emb_dim
      * (config.num_query_heads + kv_multiplier * global_num_kv_heads)
      * global_head_dim
  )
  global_projection_flops_per_layer = (
      2
      * config.per_device_batch_size
      * config.max_target_length
      * config.emb_dim
      * config.num_query_heads
      * global_head_dim
  )

  # Local layers never share KV projections (kv_multiplier is always 2).
  local_qkv_flops_per_layer = (
      2
      * config.per_device_batch_size
      * config.max_target_length
      * config.emb_dim
      * (config.num_query_heads + 2 * config.num_kv_heads)
      * config.head_dim
  )
  local_projection_flops_per_layer = (
      2
      * config.per_device_batch_size
      * config.max_target_length
      * config.emb_dim
      * config.num_query_heads
      * config.head_dim
  )

  total_learnable_flops = total_ffn_flops_all_layers

  total_learnable_flops += (
      (local_qkv_flops_per_layer + local_projection_flops_per_layer) * num_local_layers
      + (global_qkv_flops_per_layer + global_projection_flops_per_layer) * num_global_layers
      + embedding_flops
  )

  learnable_weight_tflops = total_learnable_flops * 3 / 10**12

  return attention_tflops, learnable_weight_tflops


def calculate_gemma4_small_tflops_training_per_device(config, embedding_flops):
  """Training TFLOPs for Gemma 4 small (E2B / E4B).

  Differs from the dense Gemma 4 path in three ways:
    1. The last ``num_kv_shared_layers`` decoder layers reuse K/V from an
       earlier layer and own no k_proj / v_proj.
    2. With ``use_double_wide_mlp`` (E2B), those shared layers also widen the
       MLP intermediate dim by 2x.
    3. A Per-Layer-Embedding block adds a global projection plus a per-layer
       gate / projection pair on top of every decoder layer.
  """
  # Local import keeps Bazel's dep graph cycle-free (layers -> maxtext_utils -> layers).
  # pytype: disable=import-error
  from maxtext.models import gemma4_small  # pylint: disable=import-outside-toplevel
  # pytype: enable=import-error

  b = config.per_device_batch_size
  s = config.max_target_length
  num_layers = config.num_decoder_layers
  num_kv_shared = config.num_kv_shared_layers

  layer_types = gemma4_small.build_layer_types(num_layers, config.model_name)
  first_shared = gemma4_small.first_kv_shared_layer_idx(num_layers, num_kv_shared)

  global_head_dim = config.global_head_dim or config.head_dim
  global_num_kv_heads = config.global_num_kv_heads or config.num_kv_heads
  num_activations = len(config.mlp_activations)
  window = min(config.sliding_window_size, s)

  global_multiplier = 4 if _is_full_attention(config) else 2

  # Per-layer FLOP closures parameterized by attention type.
  def attention_flops_for(attn_type):
    if attn_type == AttentionType.GLOBAL:
      # Causal global attention: factor of 2 (lower-triangular half); full attention: factor of 4.
      return global_multiplier * b * s * s * config.num_query_heads * global_head_dim
    # Sliding-window: exact closed-form for the causal-and-windowed mask.
    return 4 * b * (s * window - 0.5 * window**2) * config.num_query_heads * config.head_dim

  def qo_flops_for(attn_type):
    head_dim = global_head_dim if attn_type == AttentionType.GLOBAL else config.head_dim
    q = 2 * b * s * config.emb_dim * config.num_query_heads * head_dim
    o = 2 * b * s * config.emb_dim * config.num_query_heads * head_dim
    return q + o

  def kv_flops_for(attn_type):
    if attn_type == AttentionType.GLOBAL:
      kv_heads, head_dim = global_num_kv_heads, global_head_dim
    else:
      kv_heads, head_dim = config.num_kv_heads, config.head_dim
    return 2 * b * s * config.emb_dim * (2 * kv_heads) * head_dim

  attention_flops = 0
  projection_flops = 0
  ffn_per_layer = (
      2 * b * s * config.mlp_dim * config.emb_dim * num_activations  # gate / up
      + 2 * b * s * config.mlp_dim * config.emb_dim  # down
  )
  ffn_flops = 0

  for lyr_idx, attn_type in enumerate(layer_types):
    attention_flops += attention_flops_for(attn_type)
    projection_flops += qo_flops_for(attn_type)
    is_shared = num_kv_shared > 0 and lyr_idx >= first_shared
    if not is_shared:
      projection_flops += kv_flops_for(attn_type)
    if is_shared and config.use_double_wide_mlp:
      ffn_flops += 2 * ffn_per_layer
    else:
      ffn_flops += ffn_per_layer

  # Per-Layer-Embedding block (skipped when ple_dim == 0).
  ple_flops = 0
  ple_dim = config.hidden_size_per_layer_input
  if ple_dim > 0:
    # One global projection emb_dim -> num_layers * ple_dim.
    ple_flops += 2 * b * s * config.emb_dim * (num_layers * ple_dim)
    # Per-layer gate (emb_dim -> ple_dim) and projection (ple_dim -> emb_dim).
    ple_flops += num_layers * (2 * b * s * config.emb_dim * ple_dim + 2 * b * s * ple_dim * config.emb_dim)

  attention_tflops = attention_flops * 3 / 10**12
  learnable_weight_tflops = (projection_flops + ffn_flops + ple_flops + embedding_flops) * 3 / 10**12

  return attention_tflops, learnable_weight_tflops


def _calculate_chunked_attention_flops_per_layer(config, seq_len, chunk_size):
  """Calculates the non-causal FLOPs for a single layer of chunked attention."""
  num_chunks = seq_len // chunk_size
  rem_chunk_size = seq_len % chunk_size
  # The complexity of chunked attention is the sum of squares of chunk lengths.
  chunked_complexity = (num_chunks * chunk_size**2) + (rem_chunk_size**2)
  # The formula for non-causal attention FLOPs is 4 * B * complexity * H * D,
  # where B=batch_size, H=num_heads, D=head_dim.
  return 4 * config.per_device_batch_size * chunked_complexity * config.num_query_heads * config.head_dim


def calculate_llama4_attention_tflops(config):
  """
  Calculates attention-only training TFLOPs for Llama4's specific architecture,
  which has an alternating pattern of global and chunked attention layers.
  """
  num_layers = config.num_decoder_layers
  seq_len = config.max_target_length
  chunk_size = config.chunk_attn_window_size

  # Determine number of global vs. chunked layers based on the NoPE interval.
  # A "NoPE" layer uses global attention.
  num_global_layers = num_layers // config.nope_layer_interval
  num_chunked_layers = num_layers - num_global_layers

  # FLOPs for a single global attention layer (full attention, non-causal)
  global_attention_flops_per_layer = (
      4 * config.per_device_batch_size * seq_len**2 * config.num_query_heads * config.head_dim
  )

  # FLOPs for a single chunked attention layer (non-causal).
  chunked_attention_flops_per_layer = _calculate_chunked_attention_flops_per_layer(config, seq_len, chunk_size)

  # Global layers run full bidirectional attention when config.attention_type == "full",
  # while chunked layers remain causal (_resolve_attention_type preserves CHUNK).
  global_divisor = 1 if _is_full_attention(config) else 2
  attention_flops = (num_global_layers * global_attention_flops_per_layer / global_divisor) + (
      num_chunked_layers * chunked_attention_flops_per_layer / 2
  )
  attention_tflops = attention_flops * 3 / 10**12

  return attention_tflops


def calculate_indexer_mask_ratio(indexer_topk, max_target_length):
  """
  Calculates the sparse-to-dense ratio for Indexer TFLOPs.

  The indexer evaluates all previous tokens in a causal manner until it hits
  the Top-K limit.

  Visual Representation (T=8, K=4):
  Key (S) ->
  Q1 [X . . . . . . .]  <- 1 token scored
  Q2 [X X . . . . . .]  <- 2 tokens scored
  Q3 [X X X . . . . .]  <- 3 tokens scored
  Q4 [X X X X . . . .]  <- 4 tokens scored (K limit reached)
  Q5 [X X X . X . . .]  <- 4 tokens scored
  Q6 [X X . X . X . .]  <- 4 tokens scored
  Q7 [X . X X . . X .]  <- 4 tokens scored
  Q8 [X X . X . . . X]  <- 4 tokens scored

  For MFU calculation:

  Visual Representation (T=8, K=4):
  Key (S) ->
  Q1 [X . . . . . . .]  <- 1 token scored
  Q2 [X X . . . . . .]  <- 2 tokens scored
  Q3 [X X X . . . . .]  <- 3 tokens scored
  Q4 [X X X X . . . .]  <- 4 tokens scored (K limit reached)
  Q5 [X X X X . . . .]  <- 4 tokens scored
  Q6 [X X X X . . . .]  <- 4 tokens scored
  Q7 [X X X X . . . .]  <- 4 tokens scored
  Q8 [X X X X . . . .]  <- 4 tokens scored

  Mathematical Calculation:
  - Triangle (Phase 1: 1 to K): K^2 / 2
  - Rectangle (Phase 2: K+1 to T): (T - K) * K
  - Total Active Area = TK - K^2 / 2
  - Dense Area = T^2

  Ratio = (TK - 0.5*K^2) / T^2  =>  (K/T) - 0.5*(K/T)^2
  """

  T = float(max_target_length)
  K = float(indexer_topk)

  ratio = K / T
  mask_multiplier = ratio - (0.5 * ratio**2)
  return mask_multiplier


def calculate_indexer_tflops_per_device(config):
  """Calculates TFLOPs for the DeepSeek Lightning Indexer (handles causal reduction)."""
  batch_len = config.per_device_batch_size * config.max_target_length

  # 1. Calculate projections flops
  # Query: [batch, seq, q_lora_rank] @ [q_lora_rank, indexer_n_heads, indexer_head_dim]
  q_flops = 2 * batch_len * config.q_lora_rank * config.indexer_n_heads * config.indexer_head_dim
  # Key: [batch, seq, emb_dim] @ [emb_dim, indexer_head_dim]
  k_flops = 2 * batch_len * config.emb_dim * config.indexer_head_dim
  # Head weight: [batch, seq, emb_dim] @ [emb_dim, indexer_n_heads]
  head_weight_flops = 2 * batch_len * config.emb_dim * config.indexer_n_heads
  proj_flops = q_flops + k_flops + head_weight_flops

  # 2. Calculate index score flops
  # QK product [batch, seq, indexer_n_heads, indexer_head_dim] @ [batch, seq, indexer_head_dim]
  # --> [batch, seq, seq, indexer_n_heads]
  qk_product_flops = 2 * batch_len * config.max_target_length * config.indexer_n_heads * config.indexer_head_dim
  # Aggregate heads [batch, seq, seq, indexer_n_heads] @ [batch, seq, indexer_n_heads]
  head_reduction_flops = 2 * batch_len * config.max_target_length * config.indexer_n_heads
  # Apply causal mask: Divide by 2 to account for triangular interactions
  # The mask restricts the indexer's search space prior to Top-K filtering
  scoring_flops = (qk_product_flops + head_reduction_flops) / 2

  return proj_flops, scoring_flops


def calculate_mla_tflops_per_device(config):
  """Calculate Multi-Head Latent Attention TFLOP (handles causal reduction)"""
  batch_len = config.per_device_batch_size * config.max_target_length
  qk_head_dim_sum = config.qk_nope_head_dim + config.qk_rope_head_dim

  # 1. calculate mla query projection
  if config.q_lora_rank == 0:
    q_flops = 2 * batch_len * config.emb_dim * config.num_query_heads * qk_head_dim_sum
  else:
    # calculate query down and up flops
    q_flops = (
        2
        * batch_len
        * (config.emb_dim * config.q_lora_rank + config.q_lora_rank * config.num_query_heads * qk_head_dim_sum)
    )

  # 2. calculate mla kv projection
  kv_flops = (
      2
      * batch_len
      * (
          config.emb_dim * (config.kv_lora_rank + config.qk_rope_head_dim)
          + config.kv_lora_rank * config.num_query_heads * (config.qk_nope_head_dim + config.v_head_dim)
      )
  )
  qkv_flops = q_flops + kv_flops

  # 3. calculate attention
  if config.use_indexer and config.max_target_length > config.indexer_topk:
    # get indexer flops
    indexer_proj_flops, indexer_scoring_flops = calculate_indexer_tflops_per_device(config)
    if config.use_index_share:
      pattern_tuple = index_share_utils.parse_index_share_pattern(config.index_share_pattern, config.num_decoder_layers)
      full_layer_ratio = pattern_tuple.count("F") / config.num_decoder_layers
      indexer_proj_flops *= full_layer_ratio
      indexer_scoring_flops *= full_layer_ratio
    qkv_flops += indexer_proj_flops

    # calculate the proportion of the T x T causal matrix that the Indexer actually explores
    # this follows the area: (TK - 0.5*K^2) / T^2 (T: max_target_length, K: indexer_topk)
    multiplier = calculate_indexer_mask_ratio(config.indexer_topk, config.max_target_length)
    attention_flops = (
        2
        * batch_len
        * config.max_target_length
        * config.num_query_heads
        * (qk_head_dim_sum + config.v_head_dim)
        * multiplier
    )
    attention_flops += indexer_scoring_flops
  else:
    # standard MLA & max_target_length <= indexer_topk in sparse indexer
    # in both cases, the indexer is bypassed as the causal mask remains the efficient representation
    attention_flops = (
        2 * batch_len * config.max_target_length * config.num_query_heads * (qk_head_dim_sum + config.v_head_dim)
    )
    attention_flops = attention_flops / 2
  projection_flops = 2 * batch_len * config.emb_dim * config.num_query_heads * config.v_head_dim
  return qkv_flops, attention_flops, projection_flops


def calculate_ffn_mamtul_tflops_per_device(config, mlp_dim, in_dim=None):
  """Helper function to calculate matmul TFLOP in ffn based on MLP dimension.

  Applies to:
    - Dense FFN layers (mlp_dim = config.mlp_dim).
    - MoE FFN layers (mlp_dim = config.moe_mlp_dim),
      need to scale by shared_experts or num_experts_per_tok.
    - Architectures that compress to a latent before the FFN (e.g. qwen3_custom_moe)
      pass ``in_dim=config.moe_expert_input_dim``; defaults to ``config.emb_dim``.
  """
  if in_dim is None:
    in_dim = config.emb_dim
  ffn1_flops = (
      2 * config.per_device_batch_size * config.max_target_length * mlp_dim * in_dim * len(config.mlp_activations)
  )
  ffn2_flops = 2 * config.per_device_batch_size * config.max_target_length * mlp_dim * in_dim
  return ffn1_flops + ffn2_flops


def get_shared_expert_mlp_dim(config):
  """Returns the MLP dimension used by the shared expert.

  GEMMA4 shared experts use mlp_dim, while other MoE blocks use moe_mlp_dim. See moe.py.
  """
  return config.mlp_dim if config.decoder_block == DecoderBlockType.GEMMA4 else config.moe_mlp_dim


def calculate_routed_and_shared_ffn_tflops_per_device(config):
  """Helper function to calculate DeepSeek-style ffn TFLOP"""
  gate_flops = 2 * config.per_device_batch_size * config.max_target_length * config.emb_dim * config.num_experts
  # Due to the mixed decoder layers, the flops is multiplied by num of layers for both dense and moe
  num_dense_layers, num_moe_layers = get_dense_moe_layers(config)
  dense_ffn_flops = calculate_ffn_mamtul_tflops_per_device(config, config.mlp_dim) * num_dense_layers
  shared_experts_flops = (
      calculate_ffn_mamtul_tflops_per_device(config, get_shared_expert_mlp_dim(config)) * config.shared_experts
  )
  routed_experts_flops = calculate_ffn_mamtul_tflops_per_device(config, config.moe_mlp_dim) * config.num_experts_per_tok
  moe_ffn_flops = (gate_flops + shared_experts_flops + routed_experts_flops) * num_moe_layers
  total_ffn_flops = dense_ffn_flops + moe_ffn_flops
  return total_ffn_flops


def get_dense_moe_layers(config):
  """Helper function to calculate number of dense and moe layers"""
  if config.decoder_block in (
      DecoderBlockType.DEEPSEEK,
      DecoderBlockType.MING,
      DecoderBlockType.HY4,
      DecoderBlockType.GLM5,
      DecoderBlockType.MUSE_SPARK,
  ):
    num_dense_layers = config.first_num_dense_layers
    num_moe_layers = config.num_decoder_layers - config.first_num_dense_layers
    return num_dense_layers, num_moe_layers
  elif config.decoder_block == DecoderBlockType.LLAMA4:
    num_moe_layers = config.num_decoder_layers // config.interleave_moe_layer_step
    num_dense_layers = config.num_decoder_layers - num_moe_layers
    return num_dense_layers, num_moe_layers
  elif config.decoder_block in (DecoderBlockType.QWEN3_NEXT, DecoderBlockType.DEEPSEEK4, DecoderBlockType.DEEPSEEK41):
    return 0, config.num_decoder_layers
  elif config.decoder_block == DecoderBlockType.DEFAULT:
    raise ValueError("Unsupported decoder block for dense/MoE layer calculation")

  num_experts = getattr(config, "num_experts", 0)
  if num_experts > 1:
    num_moe_layers = config.num_decoder_layers
    num_dense_layers = 0
  else:
    num_moe_layers = 0
    num_dense_layers = config.num_decoder_layers

  return num_dense_layers, num_moe_layers


def calculate_gated_delta_net_flops_per_device(config):
  """
  - Calculates the FLOPs for a single Gated Delta Net (Linear Attention) layer.
  - Ref: Megatron calculation for the gated delta net:
    - https://github.com/NVIDIA/Megatron-LM/blob/8f1c2f8ae53b4e3f32c0ae7f397d8b38a675eaa2/megatron/training/training.py#L513
  - Core complexity is based on the recurrent state update view (4 ops * 2 FLOPs = 8).
  """
  B = config.per_device_batch_size
  S = config.max_target_length
  E = config.emb_dim

  H_k = config.gdn_num_key_heads
  H_v = config.gdn_num_value_heads
  D_k = config.gdn_key_head_dim
  D_v = config.gdn_value_head_dim
  K_conv = config.gdn_conv_kernel_dim

  K_dim = H_k * D_k
  V_dim = H_v * D_v

  # 1. Projections (Learnable Weights)
  # Represents: in_proj_qkvz (2*K + 2*V) + in_proj_ba (2*H_v)
  # We multiply by 2 for FMA (Multiply + Add)
  flops_qkvz_ba = 2 * B * S * E * (2 * K_dim + 2 * V_dim + 2 * H_v)

  # Represents: out_proj
  flops_out = 2 * B * S * E * V_dim

  flops_projections = flops_qkvz_ba + flops_out

  # 2. Convolution (Learnable Weights)
  # We multiply by 2 for FMA
  flops_conv = 2 * B * S * K_conv * (2 * K_dim + V_dim)

  # 3. Core Gated Delta Net
  # This counts 4 distinct O(D^2) operations in the recurrent update:
  #   KK^T, VK^T, S(a(I-bKK^T)), and SQ.
  # We multiply by 2 for FMA.
  # Total Core FLOPs = 2 (FMA) * 4 (Ops) * H * D^2 = 8 * H * D^2 per token.
  # We use D_k * D_v to generalize D^2 for potentially differing head dimensions.
  flops_core_per_token = H_v * (D_k * D_v) * 8
  flops_core = B * S * flops_core_per_token

  # Weights part: Projections + Conv
  gdn_weight_flops = flops_projections + flops_conv
  # Attention part: Core
  gdn_attn_flops = flops_core

  return gdn_weight_flops, gdn_attn_flops


def calculate_gemma3_vision_layers_tflops_per_device(config):
  """
  Estimate TFLOPs for Gemma3 vision encoder (ViT-style).
  Returns:
      total_tflops: Total TFLOPs (counts for fwd + bwd + optimizer)
      learnable_weight_tflops: TFLOPs from learnable weights (patch embedding, qkv, MLP, projections)
      attention_tflops: TFLOPs from attention multiplications
  """
  # Config values
  B = config.per_device_batch_size
  C = config.num_channels_for_vit
  H = W = config.image_size_for_vit  # Gemma3 default 896
  embed_dim = config.emb_dim  # text embedding dim after projection
  # Values below are hardcoded in Gemma3VisionEncoderLayer
  patch_size = 14
  hidden_dim = 1152
  intermediate_dim = 4304
  num_layers = 27
  vision_exit_pooling_window = 4

  # 1. Patch embedding (Conv2D)
  num_patches_h = H // patch_size
  num_patches_w = W // patch_size
  seq_len = num_patches_h * num_patches_w  # 64*64=4096
  patch_embed_flops = 2 * B * seq_len * (C * patch_size * patch_size) * hidden_dim

  # 2. gemma3.Encoder: num_layers * gemma3.Encoder1DBlock
  qkv_flops_per_layer = 3 * (2 * B * seq_len * hidden_dim * hidden_dim)
  attn_flops_per_layer = 4 * B * seq_len * seq_len * hidden_dim
  projection_flops_per_layer = 2 * B * seq_len * hidden_dim * hidden_dim  # projection after attention multiplication
  mlp_flops_per_layer = 2 * (2 * B * seq_len * hidden_dim * intermediate_dim)  # two fc layers
  total_attn_flops = attn_flops_per_layer * num_layers
  encoder_flops = (+qkv_flops_per_layer + projection_flops_per_layer + mlp_flops_per_layer) * num_layers

  # 4. VisionEmbedder
  seq_len_after_pooling = (num_patches_h // vision_exit_pooling_window) * (num_patches_w // vision_exit_pooling_window)
  vision_embedder_flops = 2 * B * seq_len_after_pooling * hidden_dim * embed_dim  # One linear projection

  # Learnable weights summation
  learnable_weight_flops = patch_embed_flops + encoder_flops + vision_embedder_flops

  if config.freeze_vision_encoder_params:
    learnable_weight_flops += 2 * vision_embedder_flops  # only projector is learnable, add fwd+optimizer
  else:
    learnable_weight_flops *= 3  # multiply by 3 for fwd + bwd + optimizer
    total_attn_flops *= 3  # multiply by 3 for fwd + bwd pass

  # Convert to TFLOPs
  learnable_weight_tflops = learnable_weight_flops / 1e12
  total_attn_tflops = total_attn_flops / 1e12
  total_tflops = learnable_weight_tflops + total_attn_tflops

  return total_tflops, learnable_weight_tflops, total_attn_tflops


def calculate_gemma4_vision_layers_tflops_per_device(config):
  """
  Estimate TFLOPs for the Gemma4 vision encoder (`Gemma4VisionEncoderLayer` + `Gemma4VisionProjector`).

  Every image is resized to `image_size_for_vit` (H, W), patchified into `(H // patch) * (W // patch)` patches, run
  through `num_hidden_layers_for_vit` full-attention blocks (separate q/k/v + output projection, gated MLP),
  average-pooled down to `vision_output_length` soft tokens and projected to the text embedding dim. The factorized
  position embedding lookup, RMSNorms and the pooling carry no learnable matmul and are not counted.

  Assumes `max_num_images_per_example` images per example (1 when it is unset, i.e. <= 0).

  Returns:
      total_tflops: Total TFLOPs (counts for fwd + bwd + optimizer)
      learnable_weight_tflops: TFLOPs from learnable weights (patch embedding, qkv, MLP, projections)
      attention_tflops: TFLOPs from attention multiplications
  """
  B = config.per_device_batch_size
  num_images = config.max_num_images_per_example if config.max_num_images_per_example > 0 else 1
  B = B * num_images
  C = config.num_channels_for_vit
  if isinstance(config.image_size_for_vit, (list, tuple)):
    H, W = config.image_size_for_vit
  else:
    H = W = config.image_size_for_vit
  patch_size = config.patch_size_for_vit
  hidden_dim = config.hidden_size_for_vit
  intermediate_dim = config.intermediate_size_for_vit
  num_layers = config.num_hidden_layers_for_vit
  embed_dim = config.emb_dim  # text embedding dim after projection

  # 1. VisionEntry: one linear projection of the flattened patches
  seq_len = (H // patch_size) * (W // patch_size)  # 42 * 60 = 2520 for 672x960
  patch_embed_flops = 2 * B * seq_len * (C * patch_size * patch_size) * hidden_dim

  # 2. Gemma4EncoderBlock * num_layers
  qkv_flops_per_layer = 3 * (2 * B * seq_len * hidden_dim * hidden_dim)
  attn_flops_per_layer = 4 * B * seq_len * seq_len * hidden_dim  # full (bidirectional) attention
  projection_flops_per_layer = 2 * B * seq_len * hidden_dim * hidden_dim
  # Gated MLP (`MlpBlock` with two activations): two input projections (wi_0, wi_1) and one output projection (wo)
  mlp_flops_per_layer = 3 * (2 * B * seq_len * hidden_dim * intermediate_dim)
  total_attn_flops = attn_flops_per_layer * num_layers
  encoder_flops = (qkv_flops_per_layer + projection_flops_per_layer + mlp_flops_per_layer) * num_layers

  # 3. Gemma4VisionProjector: one linear projection of the pooled soft tokens
  seq_len_after_pooling = config.vision_output_length if config.vision_output_length > 0 else seq_len
  projector_flops = 2 * B * seq_len_after_pooling * hidden_dim * embed_dim

  learnable_weight_flops = patch_embed_flops + encoder_flops + projector_flops

  if config.freeze_vision_encoder_params:
    learnable_weight_flops += 2 * projector_flops  # only projector is learnable, add bwd + optimizer
  else:
    learnable_weight_flops *= 3  # multiply by 3 for fwd + bwd + optimizer
    total_attn_flops *= 3  # multiply by 3 for fwd + bwd pass

  learnable_weight_tflops = learnable_weight_flops / 1e12
  total_attn_tflops = total_attn_flops / 1e12
  total_tflops = learnable_weight_tflops + total_attn_tflops

  return total_tflops, learnable_weight_tflops, total_attn_tflops


def calculate_llama4_vision_layers_tflops_per_device(config):
  """
  Estimate TFLOPs for Llama4 vision encoder (ViT-style).
  Returns:
      total_tflops: Total TFLOPs (counts for fwd + bwd + optimizer)
      learnable_weight_tflops: TFLOPs from learnable weights (patch embedding, qkv, MLP, projections)
      attention_tflops: TFLOPs from attention multiplications
  """
  # Config values
  B = config.per_device_batch_size
  C = config.num_channels_for_vit
  H = W = config.tile_size_for_vit
  patch_size = config.patch_size_for_vit
  hidden_dim = config.hidden_size_for_vit
  intermediate_dim = config.intermediate_size_for_vit
  num_layers = config.num_hidden_layers_for_vit
  pixel_shuffle_fc1_out_dim = config.projector_input_dim_for_vit  # 4096
  pixel_shuffle_fc2_out_dim = config.projector_output_dim_for_vit  # 4096
  base_emb_dim = config.base_emb_dim
  pixel_shuffle_ratio = config.pixel_shuffle_ratio_for_vit  # 0.5
  num_patches = (H // patch_size) * (W // patch_size)  # 24*24 = 576
  pixel_shuffle_tokens = num_patches * pixel_shuffle_ratio**2  # 144

  # 1. Llama4UnfoldConvolution (flops by linear projection)
  # lax.conv_general_dilated_patches extracts patches through reshaping/indexing without flops
  # Each patch: C * patch_size * patch_size -> hidden_dim
  patch_embed_flops = 2 * B * num_patches * (C * patch_size * patch_size) * hidden_dim

  # 2. Llama4VisionEncoder: num_layers * (qkv + att_projection + mlp)
  seq_len = num_patches + 1  # +1 for class token, so 577
  qkv_flops_per_layer = 3 * (2 * B * seq_len * hidden_dim * hidden_dim)  # Q, K, V projections
  attn_flops_per_layer = 4 * B * seq_len * seq_len * hidden_dim  # Attention scores and weighted sum
  projection_flops_per_layer = 2 * B * seq_len * hidden_dim * hidden_dim  # projection after attention multiplication
  mlp_flops_per_layer = 2 * (2 * B * seq_len * hidden_dim * intermediate_dim)  # two fc layers
  total_attn_flops = attn_flops_per_layer * num_layers
  vision_encoder_flops = (+qkv_flops_per_layer + projection_flops_per_layer + mlp_flops_per_layer) * num_layers

  # 3. Llama4VisionPixelShuffleMLP
  # (B, 144, 5632) -> (B, 144, 4096) -> (B, 144, 4096)
  pixel_shuffle_fc1_flops = 2 * B * pixel_shuffle_tokens * intermediate_dim * pixel_shuffle_fc1_out_dim
  pixel_shuffle_fc2_flops = 2 * B * pixel_shuffle_tokens * pixel_shuffle_fc1_out_dim * pixel_shuffle_fc2_out_dim
  pixel_shuffle_total_flops = pixel_shuffle_fc1_flops + pixel_shuffle_fc2_flops

  # 4. Llama4MultiModalProjector: (B, 144, 5120) x (5120, base_emb_dim)
  projector_flops = 2 * B * pixel_shuffle_tokens * pixel_shuffle_fc1_out_dim * base_emb_dim

  # Learnable weights: all matmuls above
  learnable_weight_flops = patch_embed_flops + vision_encoder_flops + pixel_shuffle_total_flops + projector_flops

  if config.freeze_vision_encoder_params:
    learnable_weight_flops += 2 * projector_flops  # only projector is learnable, add fwd+optimizer
  else:
    learnable_weight_flops *= 3  # multiply by 3 for fwd + bwd + optimizer
    total_attn_flops *= 3  # multiply by 3 for fwd + bwd pass

  # Convert to TFLOPs
  learnable_weight_tflops = learnable_weight_flops / 1e12
  total_attn_tflops = total_attn_flops / 1e12
  total_tflops = learnable_weight_tflops + total_attn_tflops

  return total_tflops, learnable_weight_tflops, total_attn_tflops


def calculate_engram_tflops(config):
  """Calculate engram TFLOPs per device."""
  B = config.per_device_batch_size
  S = config.max_target_length
  G = config.mhc_expansion_rate  # Multi-manifold branches
  D = config.emb_dim  # Hidden dimension
  k = config.engram_kernel_size  # Conv window

  num_ngram_orders = config.engram_max_ngram_size - 1
  engram_dim = config.engram_num_heads * config.engram_head_dim * num_ngram_orders

  # 1. Key Projection
  key_flops = 2 * (B * S) * engram_dim * (G * D)
  # 2. Value Projection
  value_flops = 2 * (B * S) * engram_dim * D
  # 3. QK Attention
  attention_flops = 2 * (B * S) * G * D
  # 4. Short Convolution
  # Standard flops as 2 * kernel_size * input_channels * output_channels / feature_group_count
  # In Engram, the feature_group_count = input_channels = output_channels
  # Unlike global attention, convolution work is constant per token (not O(S^2)),
  # so we do not apply the 0.5 causal scaling factor.
  total_channels = G * D
  conv_flops = 2 * (B * S) * k * total_channels

  num_layers = len(config.engram_layers)
  # account for both the forward (1x) and backward (2x) passes
  learnable_tflops = num_layers * (key_flops + value_flops + conv_flops) * 3 / 1e12
  attention_tflops = num_layers * attention_flops * 3 / 1e12
  return learnable_tflops, attention_tflops


def calculate_deepseek41_vision_tflops(
    config: types.MaxTextConfig,
) -> tuple[float, float, float]:
  """Calculates DeepSeek-V4.1 ViT and 3x3 spatial Aligner training TFLOPs per device.

  Counts dense matmul FLOPs (2 FLOPs per MAC) and full P x P bidirectional
  self-attention FLOPs across `max(1, config.max_num_images_per_example)` images
  per sequence. When `config.freeze_vision_encoder_params` is True, the ViT runs
  behind `jax.lax.stop_gradient` (1x forward-only) while the Aligner runs forward
  and backward (3x); when False, both ViT and Aligner use the 3x training
  multiplier.

  Args:
    config: Initialized MaxText configuration.

  Returns:
    Tuple of `(total_tflops, learnable_weight_tflops, attention_tflops)` per
    device per step (before `gradient_accumulation_steps` scaling).

  Raises:
    ValueError: If `ds41_vision_grid` or `ds41_vision_downsample_ratio` is
      non-positive or malformed.
  """
  grid = config.ds41_vision_grid
  if len(grid) != 2 or grid[0] <= 0 or grid[1] <= 0:
    raise ValueError(f"ds41_vision_grid must be [n_vit_h, n_vit_w] of positive ints, got {grid!r}.")
  downsample_ratio = int(config.ds41_vision_downsample_ratio)
  if downsample_ratio <= 0:
    raise ValueError(f"ds41_vision_downsample_ratio must be positive, got {downsample_ratio!r}.")

  n_vit_h, n_vit_w = int(grid[0]), int(grid[1])
  num_patches = n_vit_h * n_vit_w
  patch_in_dim = int(config.num_channels_for_vit) * (int(config.patch_size_for_vit) ** 2)
  vit_dim = int(config.hidden_size_for_vit)
  vit_inter_dim = int(config.intermediate_size_for_vit)
  vit_layers = int(config.num_hidden_layers_for_vit)

  # 1. ViT per-image forward FLOPs: PatchEmbed + L_vit * (wqkv + full P x P attn + wo + SwiGLU w1/w2).
  patch_embed_flops = 2 * num_patches * patch_in_dim * vit_dim
  qkv_flops_per_layer = 2 * num_patches * vit_dim * (3 * vit_dim)
  attn_flops_per_layer = 4 * (num_patches**2) * vit_dim
  proj_flops_per_layer = 2 * num_patches * vit_dim * vit_dim
  mlp_flops_per_layer = 2 * num_patches * vit_dim * (2 * vit_inter_dim) + 2 * num_patches * vit_inter_dim * vit_dim
  vit_weight_flops = patch_embed_flops + vit_layers * (qkv_flops_per_layer + proj_flops_per_layer + mlp_flops_per_layer)
  vit_attn_flops = vit_layers * attn_flops_per_layer

  # 2. Aligner per-image forward FLOPs on padded unfolded grid tokens K = ceil(H/r) * ceil(W/r).
  n_llm_h = (n_vit_h + (-n_vit_h) % downsample_ratio) // downsample_ratio
  n_llm_w = (n_vit_w + (-n_vit_w) % downsample_ratio) // downsample_ratio
  num_aligned_tokens = n_llm_h * n_llm_w
  aligner_in_dim = (downsample_ratio**2) * vit_dim
  emb_dim = int(config.emb_dim)
  aligner_flops = 2 * num_aligned_tokens * aligner_in_dim * emb_dim + 2 * num_aligned_tokens * emb_dim * emb_dim

  # 3. Training multipliers: frozen ViT runs forward only (1x); trainable layers run 1x fwd + 2x bwd (3x).
  vit_multiplier = 1 if config.freeze_vision_encoder_params else 3
  aligner_multiplier = 3
  per_image_weight_flops = vit_multiplier * vit_weight_flops + aligner_multiplier * aligner_flops
  per_image_attn_flops = vit_multiplier * vit_attn_flops

  num_images = max(1, int(config.max_num_images_per_example))
  images_per_device = config.per_device_batch_size * num_images
  learnable_weight_tflops = (images_per_device * per_image_weight_flops) / 1e12
  attention_tflops = (images_per_device * per_image_attn_flops) / 1e12
  total_tflops = learnable_weight_tflops + attention_tflops
  return total_tflops, learnable_weight_tflops, attention_tflops
def calculate_olmo35_vision_layers_tflops_per_device(config):
  """Calculate non-redundant algorithmic TFLOPs per device for OLMo 3.5 Vision (SigLIP2-SO400M/14-378 + Connector)."""
  b_seq = config.per_device_batch_size
  img_sz = config.image_size_for_vit
  img_h, img_w = tuple(img_sz) if isinstance(img_sz, (list, tuple)) else (int(img_sz), int(img_sz))
  patch = config.patch_size_for_vit
  channels = config.num_channels_for_vit
  d_vit = config.hidden_size_for_vit
  mlp_vit = config.intermediate_size_for_vit
  num_layers = config.num_hidden_layers_for_vit
  n_crops = int(getattr(config, "olmo_max_crops_per_seq", 64))
  n_patches = (img_h // patch) * (img_w // patch)
  pool_h, pool_w = (img_h // patch + 1) // 2, (img_w // patch + 1) // 2
  n_pooled = (
      int(config.olmo_max_pooled_patches_per_seq)
      if getattr(config, "olmo_max_pooled_patches_per_seq", 0) > 0
      else n_crops * pool_h * pool_w
  )
  n_active_pooled = min(n_pooled, config.max_target_length)
  pool_size = int(getattr(config, "olmo_connector_pool_size", 4))
  d_conn_in = d_vit * max(1, len(getattr(config, "olmo_vit_feature_layers", [24, 18])))
  mlp_conn = int(getattr(config, "olmo_connector_mlp_hidden_size", 9728))
  d_lm = config.emb_dim

  b_crops = b_seq * n_crops
  patch_embed_flops = 2 * b_crops * n_patches * (channels * patch * patch) * d_vit
  vit_qkv_proj_flops = 4 * (2 * b_crops * n_patches * d_vit * d_vit) * num_layers
  vit_mlp_flops = 2 * (2 * b_crops * n_patches * d_vit * mlp_vit) * num_layers
  vit_attn_flops = 4 * b_crops * (n_patches**2) * d_vit * num_layers
  vit_weight_flops = patch_embed_flops + vit_qkv_proj_flops + vit_mlp_flops

  # OLMo35PoolingCrossAttention projects wq (d_conn_in -> d_vit), wk/wv over pool_size (d_conn_in -> d_vit),
  # runs 1-query x pool_size cross-attention over d_vit, then wo (d_vit -> d_vit), and OLMo35ConnectorMLP
  # runs SwiGLU w1/w3 (d_vit -> mlp_conn) + w2 (mlp_conn -> d_lm).
  b_pool = b_seq * n_active_pooled
  conn_pool_weight_flops = 2 * b_pool * ((1 + 2 * pool_size) * d_conn_in * d_vit + d_vit * d_vit)
  conn_pool_attn_flops = 4 * b_pool * pool_size * d_vit
  conn_mlp_flops = 2 * b_pool * (2 * d_vit * mlp_conn + mlp_conn * d_lm)
  conn_weight_flops = conn_pool_weight_flops + conn_mlp_flops

  if config.freeze_vision_encoder_params:
    learnable_weight_flops = vit_weight_flops + 3 * conn_weight_flops
    total_attn_flops = vit_attn_flops + 3 * conn_pool_attn_flops
  else:
    learnable_weight_flops = 3 * (vit_weight_flops + conn_weight_flops)
    total_attn_flops = 3 * (vit_attn_flops + conn_pool_attn_flops)

  learnable_weight_tflops = learnable_weight_flops / 1e12
  total_attn_tflops = total_attn_flops / 1e12
  return learnable_weight_tflops + total_attn_tflops, learnable_weight_tflops, total_attn_tflops


def calculate_vision_encoder_tflops(config):
  """Calculate vision encoder TFLOPs per prefill step per device."""
  if (
      getattr(getattr(config, "vision_encoder_block", None), "value", str(getattr(config, "vision_encoder_block", "")))
      == "olmo35"
  ):
    mm_total_tflops, mm_learnable_weight_tflops, mm_attention_tflops = (
        calculate_olmo35_vision_layers_tflops_per_device(config)
    )
  elif config.model_name.startswith("gemma3"):
    mm_total_tflops, mm_learnable_weight_tflops, mm_attention_tflops = calculate_gemma3_vision_layers_tflops_per_device(
        config
    )
  elif config.model_name.startswith("llama4"):
    mm_total_tflops, mm_learnable_weight_tflops, mm_attention_tflops = calculate_llama4_vision_layers_tflops_per_device(
        config
    )
  elif config.model_name.startswith("gemma4"):
    mm_total_tflops, mm_learnable_weight_tflops, mm_attention_tflops = calculate_gemma4_vision_layers_tflops_per_device(
        config
    )
  elif config.vision_encoder_block == VisionEncoderBlockType.DEEPSEEK41:
    mm_total_tflops, mm_learnable_weight_tflops, mm_attention_tflops = calculate_deepseek41_vision_tflops(config)
  else:
    max_logging.log(
        f"Vision encoder TFLOPs calculation not implemented for model {config.model_name}, counting as 0 for now."
    )
    mm_total_tflops = mm_learnable_weight_tflops = mm_attention_tflops = 0

  return mm_total_tflops, mm_learnable_weight_tflops, mm_attention_tflops


def calculate_mhc_flops_per_layer(config):
  """Calculates the training FLOPs per layer for Manifold-Constrained Hyper-Connections (mHC)."""
  batch_size = config.per_device_batch_size
  seq_len = config.max_target_length
  k_mhc = getattr(config, "mhc_expansion_rate", 1)
  emb_dim = config.emb_dim

  # Inside mhc.py, inputs are projected to an expanded manifold space bounded by k_mhc.
  # pre_alpha / post_alpha maps input [B, S, k * D] to [B, S, k]
  pre_alpha_flops = 2 * batch_size * seq_len * (k_mhc * emb_dim) * k_mhc
  pre_contract_flops = 2 * batch_size * seq_len * k_mhc * emb_dim
  post_alpha_flops = 2 * batch_size * seq_len * (k_mhc * emb_dim) * k_mhc
  post_outer_flops = batch_size * seq_len * k_mhc * emb_dim
  # res_alpha maps input [B, S, k * D] to [B, S, k^2]
  res_alpha_flops = 2 * batch_size * seq_len * (k_mhc * emb_dim) * (k_mhc**2)
  res_contract_flops = 2 * batch_size * seq_len * (k_mhc**2) * emb_dim

  return pre_alpha_flops + pre_contract_flops + post_alpha_flops + post_outer_flops + res_alpha_flops + res_contract_flops


def calculate_deepseek4_tflops_training_per_device(config, total_ffn_flops_all_layers, embedding_flops):
  """Calculates the training TFLOPs per device for DeepSeek-V4.

  DeepSeek-V4 adopts a multi-track attention topology and Manifold-Constrained
  Hyper-Connections (mHC). This function models:
  1. Base Attention block projections (Q/KV/Grouped Out mapping).
  2. mHC projections (pre, post, residual alpha/contraction projections) applied twice per layer.
  3. Prefix-only Sliding Window track (C=0).
  4. HCA (Hybrid Compressed Attention, C=128) incorporating global context.
  5. CSA (Causal Sparse Attention, C=4) containing poolers, indexer top-k query scoring,
     and sparse sequence attention.

  Args:
    config: MaxTextConfig instance containing architectural hyperparameters.
    total_ffn_flops_all_layers: Pre-computed Feed-Forward (MoE/Shared MLP) FLOPs.
    embedding_flops: Pre-computed input token embedding layer FLOPs.

  Returns:
    A tuple of (total_attn_flops_in_tflops, total_weight_flops_in_tflops).
  """
  batch_size = config.per_device_batch_size
  seq_len = config.max_target_length
  sliding_window_size = config.sliding_window_size
  num_layers = config.num_decoder_layers

  # DeepSeek-V4 Attention topology compression rates (HCA = 128, CSA = 4)
  HCA_RATIO = 128
  CSA_RATIO = 4

  # 1. Dynamic YAML-compliant Layer Counting
  # DeepSeek-V4 alternates layers with different compression rates (C = 0, 128, 4).
  # If the YAML config doesn't declare it explicitly, we default to the standard
  # DeepSeek-V4 profile (2 prefix sliding window, 20 HCA, and 21 CSA layers).
  c_ratios = getattr(config, "compress_ratios", [])
  if not c_ratios:
    num_sliding_layers, num_hca_layers, num_csa_layers = 2, 20, 21
  else:
    num_sliding_layers = c_ratios.count(0)
    num_hca_layers = c_ratios.count(HCA_RATIO)
    num_csa_layers = c_ratios.count(CSA_RATIO)

  # 2. Base Attention Block Projections (Executed on all layers)
  # - Q projection: projects inputs to q_lora_rank, then up-projects to query_heads * head_dim.
  #   FLOPs = 2 * B * S * (D * Q_rank + Q_rank * H * D_h)
  wq_flops = (
      2
      * batch_size
      * seq_len
      * ((config.emb_dim * config.q_lora_rank) + (config.q_lora_rank * config.num_query_heads * config.head_dim))
  )
  # - KV projection: embeds to kv_heads * head_dim.
  #   FLOPs = 2 * B * S * D * (KV_heads * D_h)
  wkv_flops = 2 * batch_size * seq_len * config.emb_dim * (config.num_kv_heads * config.head_dim)
  # - Grouped Out projection: projects out groups of heads down to o_lora_rank, then up to emb_dim.
  #   FLOPs = 2 * B * S * (H * D_h) * o_lora_rank + 2 * B * S * (o_groups * o_lora_rank) * D
  grp_feat = (config.num_query_heads * config.head_dim) // config.o_groups
  o_flops = (2 * batch_size * seq_len * config.o_groups * grp_feat * config.o_lora_rank) + (
      2 * batch_size * seq_len * (config.o_groups * config.o_lora_rank) * config.emb_dim
  )
  base_attention_weights = wq_flops + wkv_flops + o_flops

  # 3. Manifold-Constrained Hyper-Connections (mHC) Overheads
  # Inside mhc.py, inputs are projected to an expanded manifold space.
  # These operations are executed twice per layer (wrapping the attention block and FFN block).
  if getattr(config, "mhc_expansion_rate", 1) > 1:
    mhc_flops_per_layer = calculate_mhc_flops_per_layer(config)
  else:
    mhc_flops_per_layer = 0

  # 4. Multi-Track Sequence Length Operations
  # - Track 1: Sliding Window Prefix (C=0)
  #   Uses exact causal sliding window surface area formula to count attention dot products:
  #   FLOPs = 4 * B * (S * W - 0.5 * W^2) * H * D_h
  prefix_attn = (
      4
      * batch_size
      * (seq_len * sliding_window_size - 0.5 * sliding_window_size**2)
      * config.num_query_heads
      * config.head_dim
  )

  # - Track 2: HCA Compressed Branch (C=128)
  #   Includes HCA compressor dense projection: D -> D_h
  hca_pooler = 4 * batch_size * seq_len * config.emb_dim * config.head_dim
  #   Calculates prefix sliding window attention + global cross-attention to the S/128 elements
  hca_attn = prefix_attn + 2 * batch_size * seq_len * (seq_len / HCA_RATIO) * config.num_query_heads * config.head_dim

  # - Track 3: CSA Sparse Branch (C=4)
  #   - Indexer Projections: Q_rank -> H_idx * D_idx, and D -> H_idx
  idx_proj = (
      2
      * batch_size
      * seq_len
      * (
          (config.q_lora_rank * config.indexer_n_heads * config.indexer_head_dim)
          + (config.emb_dim * config.indexer_n_heads)
      )
  )
  #   - Indexer query-block scoring (divided by 2 for causal mask)
  idx_score = batch_size * seq_len * (seq_len / CSA_RATIO) * config.indexer_n_heads * config.indexer_head_dim
  #   - Indexer head reduction (divided by 2 for causal mask)
  idx_reduce = batch_size * seq_len * (seq_len / CSA_RATIO) * config.indexer_n_heads
  #   - Indexer key/gate pooler projections: Down-projects D -> 2 * D_idx
  idx_kv_gate_pool = 4 * batch_size * seq_len * config.emb_dim * (2 * config.indexer_head_dim)
  csa_indexer = idx_proj + idx_score + idx_reduce + idx_kv_gate_pool

  #   Includes CSA compressor pooler projection: D -> 2 * D_h
  csa_pooler = 4 * batch_size * seq_len * config.emb_dim * (2 * config.head_dim)
  #   - Sparse causal attention: attends to top-k blocks of size 4 in preceding sequence of size S/4
  csa_k = min(config.indexer_topk, seq_len // CSA_RATIO)
  #   We reuse the mask multiplier helper for the csa causal ratio:
  #   Ratio = (K/T) - 0.5 * (K/T)^2
  csa_mask_ratio = calculate_indexer_mask_ratio(csa_k, seq_len // CSA_RATIO)
  csa_sparse_attn = (
      4 * batch_size * (seq_len * (seq_len / CSA_RATIO)) * config.num_query_heads * config.head_dim * csa_mask_ratio
  )
  csa_attn = prefix_attn + csa_sparse_attn + csa_indexer

  # 5. Pipeline TFLOP Aggregation
  total_attn_flops = (num_sliding_layers * prefix_attn) + (num_hca_layers * hca_attn) + (num_csa_layers * csa_attn)

  total_weight_flops = (
      (num_layers * base_attention_weights)
      + (2 * num_layers * mhc_flops_per_layer)  # mHC runs twice per layer
      + (num_hca_layers * hca_pooler)
      + (num_csa_layers * csa_pooler)
      + total_ffn_flops_all_layers
      + embedding_flops
  )

  # Scale final values by 3x to account for Forward + Backward (2x Forward) training passes
  return (
      total_attn_flops * 3 / 10**12,
      total_weight_flops * 3 / 10**12,
  )


def calculate_hy4_tflops_training_per_device(config, total_ffn_flops_all_layers, embedding_flops):
  """Calculates the training TFLOPs per device for Hy4.

  Hy4 combines Gated MLA, a periodic DeepSeek Sparse Attention (DSA) indexer,
  and Identity Hyper-Connections (iHC). This function models:
  1. Gated MLA projections (Q LoRA, KV LoRA, output, and elementwise sigmoid gate)
     applied on all layers.
  2. Sparse causal attention restricted to the top-k keys selected by the indexer,
     or dense causal attention when max_target_length <= indexer_topk.
  3. DSA indexer projections and scoring on "full" indexer layers only (the first
     dense layer(s) plus the first layer of every inhomogeneous_layer_cycle_interval
     MoE cycle); "shared" layers reuse the preceding full layer's top-k mask.
  4. iHC pre/post projections and stream contraction/expansion, applied twice per
     layer (around attention and FFN), plus the final HC head. Unlike mHC, iHC has
     no k^2 residual-mixing matrix.

  The indexer's inputs are stop-gradient, its top-k mask is nondifferentiable, and
  Hy4 has no indexer loss, so the indexer receives no gradient and its projection
  and scoring FLOPs are counted forward-only (1x) instead of 3x.

  Args:
    config: MaxTextConfig instance containing architectural hyperparameters.
    total_ffn_flops_all_layers: Pre-computed Feed-Forward (dense MLP + MoE) FLOPs.
    embedding_flops: Pre-computed unembedding projection FLOPs.

  Returns:
    A tuple of (total_attn_flops_in_tflops, total_weight_flops_in_tflops).
  """
  batch_size = config.per_device_batch_size
  seq_len = config.max_target_length
  emb_dim = config.emb_dim
  num_layers = config.num_decoder_layers
  qk_head_dim_sum = config.qk_nope_head_dim + config.qk_rope_head_dim
  bs_tokens = batch_size * seq_len

  # 1. Gated MLA Projections (Executed on all layers)
  # - Q projection: down-projects inputs to q_lora_rank, then up-projects to query_heads * (qk_nope + qk_rope).
  #   FLOPs = 2 * B * S * (D * Q_rank + Q_rank * H * (D_nope + D_rope))
  q_flops = (
      2
      * batch_size
      * seq_len
      * (emb_dim * config.q_lora_rank + config.q_lora_rank * config.num_query_heads * qk_head_dim_sum)
  )
  # - KV projection: down-projects inputs to kv_lora_rank + shared rope key, then up-projects the latent
  #   to per-head nope keys and values.
  #   FLOPs = 2 * B * S * (D * (KV_rank + D_rope) + KV_rank * H * (D_nope + D_v))
  kv_flops = (
      2
      * batch_size
      * seq_len
      * (
          emb_dim * (config.kv_lora_rank + config.qk_rope_head_dim)
          + config.kv_lora_rank * config.num_query_heads * (config.qk_nope_head_dim + config.v_head_dim)
      )
  )
  # - Out projection: projects attention output H * D_v -> D.
  #   FLOPs = 2 * B * S * (H * D_v) * D
  projection_flops = 2 * batch_size * seq_len * emb_dim * config.num_query_heads * config.v_head_dim
  # - Elementwise sigmoid gate (`gate_proj`): projects inputs D -> H * D_v, same size as the out projection.
  gate_projection_flops = projection_flops

  # 2. DSA Indexer Layer Counting
  # "full" indexer layers: the first dense layer(s), plus the first layer of every
  # inhomogeneous_layer_cycle_interval MoE cycle (e.g. 1 + ceil(77 / 4) = 21 of 78 layers).
  # "shared" layers reuse the preceding full layer's top-k mask and run no indexer.
  num_full_indexer_layers = min(config.first_num_dense_layers, num_layers)
  num_remaining_layers = max(0, num_layers - config.first_num_dense_layers)
  num_full_indexer_layers += (
      num_remaining_layers + config.inhomogeneous_layer_cycle_interval - 1
  ) // config.inhomogeneous_layer_cycle_interval

  # 3. Attention Core (Executed on all layers)
  indexer_projection_flops_per_layer = 0
  indexer_scoring_flops_per_layer = 0
  if config.use_indexer and seq_len > config.indexer_topk:
    # - Indexer projections (Q_rank -> H_idx * D_idx, D -> D_idx, D -> H_idx) and causal
    #   query-key scoring + head reduction, on full indexer layers only.
    indexer_projection_flops_per_layer, indexer_scoring_flops_per_layer = calculate_indexer_tflops_per_device(config)
    # - Sparse causal attention: each query attends to at most indexer_topk keys.
    #   Ratio = (K/T) - 0.5 * (K/T)^2 already accounts for the causal mask.
    #   FLOPs = 2 * B * S^2 * H * (D_qk + D_v) * Ratio
    indexer_mask_ratio = calculate_indexer_mask_ratio(config.indexer_topk, seq_len)
    attention_flops_per_layer = (
        2
        * batch_size
        * seq_len
        * seq_len
        * config.num_query_heads
        * (qk_head_dim_sum + config.v_head_dim)
        * indexer_mask_ratio
    )
  else:
    # - Dense causal attention: the indexer is bypassed when S <= indexer_topk (or disabled).
    #   FLOPs = 2 * B * S^2 * H * (D_qk + D_v) / 2 (divided by 2 for causal mask)
    attention_flops_per_layer = (
        batch_size * seq_len * seq_len * config.num_query_heads * (qk_head_dim_sum + config.v_head_dim)
    )
    num_full_indexer_layers = 0

  # 4. Identity Hyper-Connections (iHC) Overheads
  # Mirrors calculate_mhc_flops_per_layer minus the k^2 residual-mixing terms iHC lacks.
  hc_expansion_rate = config.mhc_expansion_rate
  # - Pre/post mixing projection: flattened streams [B, S, k * D] -> [B, S, 2k].
  #   FLOPs = 2 * B * S * (k * D) * 2k
  hc_mix_flops = 2 * bs_tokens * (hc_expansion_rate * emb_dim) * (2 * hc_expansion_rate)
  # - Pre-contraction: weighted sum of k streams into the branch input [B, S, D].
  hc_pre_contract_flops = 2 * bs_tokens * hc_expansion_rate * emb_dim
  # - Post-expansion: outer product of post weights [B, S, k] with branch output [B, S, D].
  hc_post_outer_flops = bs_tokens * hc_expansion_rate * emb_dim
  hc_flops_per_block = hc_mix_flops + hc_pre_contract_flops + hc_post_outer_flops
  # - HC head (once, before the final norm): [B, S, k * D] -> [B, S, k] projection + stream contraction.
  hc_head_flops = 2 * bs_tokens * (hc_expansion_rate * emb_dim) * hc_expansion_rate + hc_pre_contract_flops
  # iHC wraps both attention and FFN, so it runs twice per layer.
  hc_flops = 2 * num_layers * hc_flops_per_block + hc_head_flops

  # 5. Pipeline TFLOP Aggregation
  indexer_projection_flops = indexer_projection_flops_per_layer * num_full_indexer_layers
  indexer_attention_flops = indexer_scoring_flops_per_layer * num_full_indexer_layers
  total_weight_flops = (
      total_ffn_flops_all_layers
      + (q_flops + kv_flops + projection_flops + gate_projection_flops) * num_layers
      + hc_flops
      + embedding_flops
  )
  total_attention_flops = attention_flops_per_layer * num_layers

  # Scale by 3x for Forward + Backward training passes, except the gradient-free
  # indexer, which runs forward-only (1x).
  return (
      (total_attention_flops * 3 + indexer_attention_flops) / 10**12,
      (total_weight_flops * 3 + indexer_projection_flops) / 10**12,
  )


def calculate_muse_spark_tflops_training_per_device(config, qkv_flops, projection_flops, embedding_flops):
  """Calculates the training TFLOPs per device for Muse Spark (`DecoderBlockType.MUSE_SPARK`).

  Muse Spark combines:
  1. Gated GQA attention on every layer: `q_proj`, `k_proj`, `v_proj`, `gate_proj`
     (`emb_dim -> num_query_heads * head_dim`, same size as `out_proj`), and `out_proj`.
  2. Hybrid 3:1 sliding-window (`W = sliding_window_size = 2048`) and global causal
     attention core: layer `i` is global when `(num_decoder_layers - 1 - i) % cycle == 0`
     (with `cycle = inhomogeneous_layer_cycle_interval`, default 4) and sliding-window
     otherwise.
  3. Width-bottlenecked Sparse MoE (`MuseSparkMoE`) on MoE layers (`i >= first_num_dense_layers`):
     - Router `gate` operating on full `emb_dim`: `2 * B * S * emb_dim * num_experts`
     - Shared bottleneck down/up projections `pre_expert_proj` (`emb_dim -> moe_expert_input_dim`)
       and `post_expert_proj` (`moe_expert_input_dim -> emb_dim`): `4 * B * S * emb_dim * moe_expert_input_dim`
     - `num_experts_per_tok` routed SwiGLU experts operating at `in_dim = moe_expert_input_dim`:
       `num_experts_per_tok * calculate_ffn_mamtul_tflops_per_device(config, config.moe_mlp_dim, in_dim=expert_in_dim)`

  Args:
    config: MaxTextConfig instance.
    qkv_flops: Per-layer QKV projection FLOPs (1x forward).
    projection_flops: Per-layer attention output projection FLOPs (1x forward).
    embedding_flops: Unembedding (LM head) projection FLOPs (1x forward).

  Returns:
    A tuple of `(attention_tflops, learnable_weight_tflops)`.
  """
  batch_size = config.per_device_batch_size
  seq_len = int(config.max_target_length)
  emb_dim = int(config.emb_dim)
  num_layers = int(config.num_decoder_layers)
  raw_cycle = int(getattr(config, "inhomogeneous_layer_cycle_interval", 4))
  cycle = raw_cycle if raw_cycle > 0 else 4

  # 1. Attention projections: QKV + out_proj + gate_proj (same shape as out_proj)
  gate_proj_flops = projection_flops
  attn_proj_flops_per_layer = qkv_flops + projection_flops + gate_proj_flops

  # 2. FFN / MoB-E FLOPs
  if config.num_experts > 1:
    num_dense_layers, num_moe_layers = get_dense_moe_layers(config)
    dense_ffn_flops = calculate_ffn_mamtul_tflops_per_device(config, config.mlp_dim) * num_dense_layers
    raw_expert_in_dim = int(getattr(config, "moe_expert_input_dim", 0))
    expert_in_dim = raw_expert_in_dim if raw_expert_in_dim > 0 else emb_dim
    gate_flops = 2 * batch_size * seq_len * emb_dim * config.num_experts
    bottleneck_proj_flops = 2 * (2 * batch_size * seq_len * emb_dim * expert_in_dim)
    routed_experts_flops = (
        calculate_ffn_mamtul_tflops_per_device(config, config.moe_mlp_dim, in_dim=expert_in_dim)
        * config.num_experts_per_tok
    )
    moe_ffn_flops = (gate_flops + bottleneck_proj_flops + routed_experts_flops) * num_moe_layers
    total_ffn_flops_all_layers = dense_ffn_flops + moe_ffn_flops
  else:
    total_ffn_flops_all_layers = calculate_ffn_mamtul_tflops_per_device(config, config.mlp_dim) * num_layers

  # 3. Hybrid SWA(W=2048) / Global causal attention core FLOPs
  num_global_layers = sum(1 for i in range(num_layers) if (num_layers - 1 - i) % cycle == 0)
  num_sliding_layers = num_layers - num_global_layers
  raw_window_size = int(getattr(config, "sliding_window_size", 0))
  window_size = raw_window_size if raw_window_size > 0 else seq_len
  w = min(window_size, seq_len)
  swa_pairs = (w * (w + 1)) // 2 + (seq_len - w) * w
  global_pairs = (seq_len * (seq_len + 1)) // 2
  total_attention_flops = (
      4
      * batch_size
      * config.num_query_heads
      * config.head_dim
      * (num_sliding_layers * swa_pairs + num_global_layers * global_pairs)
  )

  total_weight_flops = total_ffn_flops_all_layers + attn_proj_flops_per_layer * num_layers + embedding_flops
  return (
      total_attention_flops * 3 / 10**12,
      total_weight_flops * 3 / 10**12,
  )
def calculate_olmoe3_tflops_training_per_device(config, embedding_flops):
  """Calculate training TFLOPs for OLMoE3 (hybrid KDA + latent MoE).

  The generic path is wrong for this architecture in three ways, all of which
  inflate the number and therefore flatter MFU:

  * it charges standard-attention FLOPs to every layer, but only
    ``num_decoder_layers / inhomogeneous_layer_cycle_interval`` are attention —
    the rest are Kimi Delta Attention, whose cost is different and is otherwise
    never counted at all;
  * it sizes the routed experts at ``emb_dim``, but OLMoE3's experts run in the
    compressed ``moe_expert_input_dim`` latent (the router still scores at
    ``emb_dim``), and the per-layer down/up projections are unaccounted;
  * it applies the MoE cost to every layer, ignoring ``first_num_dense_layers``.

  Returns:
    (attention_tflops, learnable_weight_tflops), matching the other
    ``calculate_*_tflops_training_per_device`` helpers.
  """
  batch_seq = config.per_device_batch_size * config.max_target_length
  emb = config.emb_dim
  interval = max(1, config.inhomogeneous_layer_cycle_interval)
  num_full_attn = config.num_decoder_layers // interval
  num_kda = config.num_decoder_layers - num_full_attn
  num_dense = min(config.first_num_dense_layers, config.num_decoder_layers)
  num_moe = config.num_decoder_layers - num_dense

  # --- full attention: q projection is doubled (fused sigmoid gate) ---
  qkv_flops = 2 * batch_seq * emb * (2 * config.num_query_heads + 2 * config.num_kv_heads) * config.head_dim
  projection_flops = 2 * batch_seq * emb * config.num_query_heads * config.head_dim
  noncausal_attention_flops = (
      4 * config.per_device_batch_size * config.max_target_length**2 * config.num_query_heads * config.head_dim
  )
  causal_attention_flops = noncausal_attention_flops / 2

  # --- KDA: projections + low-rank decay/gate pairs + conv + recurrent state ---
  heads, dk, dv = config.gdn_num_value_heads, config.gdn_key_head_dim, config.gdn_value_head_dim
  kda_flops_per_layer = (
      2
      * batch_seq
      * (
          emb * heads * dk * 2  # w_q, w_k
          + emb * heads * dv  # w_v
          + emb * dv
          + dv * heads * dk  # decay: f_proj_1, f_proj_2
          + emb * dv
          + dv * heads * dv  # gate: g_proj_1, g_proj_2
          + emb * heads  # w_b
          + heads * dv * emb  # w_out
          + 3 * heads * dk * dv  # delta-rule state einsums
      )
  )

  # --- MoE: router at emb_dim, experts at the latent, plus down/up ---
  latent = config.moe_expert_input_dim if config.moe_expert_input_dim > 0 else emb
  moe_flops_per_layer = (
      2
      * batch_seq
      * (
          emb * config.num_experts  # router
          + emb * latent
          + latent * emb  # latent down / up
          + config.num_experts_per_tok * 3 * latent * config.moe_mlp_dim  # routed experts
          # The shared SwiGLU runs on the full-width residual, and its width is
          # decoupled from the routed experts by `shared_expert_mlp_dim`.
          + 3 * emb * config.shared_expert_mlp_dim  # shared SwiGLU
      )
  )
  dense_flops_per_layer = 2 * batch_seq * 3 * emb * config.mlp_dim

  learnable = (
      num_full_attn * (qkv_flops + projection_flops)
      + num_kda * kda_flops_per_layer
      + num_moe * moe_flops_per_layer
      + num_dense * dense_flops_per_layer
      + embedding_flops
  )
  attention_tflops = causal_attention_flops * num_full_attn * 3 / 10**12
  learnable_weight_tflops = learnable * 3 / 10**12
  return attention_tflops, learnable_weight_tflops


def calculate_tflops_training_per_device(config, log=True):
  """Calculate training TFLOP"""
  if config.use_m3_model:
    # pylint: disable=g-import-not-at-top,import-outside-toplevel
    from maxtext.m3 import models as m3_models

    if config.model_name in m3_models.MODEL_FLOPS_REGISTRY:
      return m3_models.calculate_tflops_per_device(config, log=log)
  # MLP flops
  is_ffn_flops_already_total = False
  if config.num_experts > 1:
    # calculation based on dropless implementation
    if config.decoder_block in (
        DecoderBlockType.DEEPSEEK,
        DecoderBlockType.GLM5,
        DecoderBlockType.LLAMA4,
        DecoderBlockType.QWEN3_NEXT,
        DecoderBlockType.QWEN3_5,
        DecoderBlockType.GEMMA4,
        DecoderBlockType.DEEPSEEK4,
        DecoderBlockType.HY4,
        DecoderBlockType.DEEPSEEK41,
    ):
      total_ffn_flops = calculate_routed_and_shared_ffn_tflops_per_device(config)
      is_ffn_flops_already_total = True
    elif config.decoder_block == DecoderBlockType.QWEN3_CUSTOM_MOE:
      # MoE operates at moe_expert_input_dim (compressed latent), not emb_dim.
      in_dim = config.moe_expert_input_dim
      gate_flops = 2 * config.per_device_batch_size * config.max_target_length * in_dim * config.num_experts
      total_ffn_flops = (
          gate_flops
          + calculate_ffn_mamtul_tflops_per_device(config, config.moe_mlp_dim, in_dim=in_dim) * config.num_experts_per_tok
      )
    else:
      gate_flops = 2 * config.per_device_batch_size * config.max_target_length * config.emb_dim * config.num_experts
      total_ffn_flops = (
          gate_flops + calculate_ffn_mamtul_tflops_per_device(config, config.moe_mlp_dim) * config.num_experts_per_tok
      )
  else:
    total_ffn_flops = calculate_ffn_mamtul_tflops_per_device(config, config.mlp_dim)

  total_ffn_flops_all_layers = (
      total_ffn_flops if is_ffn_flops_already_total else total_ffn_flops * config.num_decoder_layers
  )

  # Attention flops
  if config.attention_type == "mla":
    qkv_flops, attention_flops_per_layer, projection_flops = calculate_mla_tflops_per_device(config)
  else:
    kv_multiplier = 1 if config.share_kv_projections else 2
    qkv_flops = (
        2
        * config.per_device_batch_size
        * config.max_target_length
        * config.emb_dim
        * (config.num_query_heads + kv_multiplier * config.num_kv_heads)
        * config.head_dim
    )
    noncausal_attention_flops = (
        4 * config.per_device_batch_size * config.max_target_length**2 * config.num_query_heads * config.head_dim
    )
    projection_flops = (
        2
        * config.per_device_batch_size
        * config.max_target_length
        * config.emb_dim
        * config.num_query_heads
        * config.head_dim
    )

    # Divide attention flops by 2 for causal attention; full attention is bidirectional (no halving).
    # References:
    # NVIDIA/Megatron-LM (2025 March): https://github.com/NVIDIA/Megatron-LM/blob/250b79415dcc4b660521273c87f15334c804eeae/megatron/training/training.py#L361-L362
    # NVIDIA/NeMo (2025 April): https://github.com/NVIDIA/NeMo/blob/ba4d6d116463de512ff0cfc14641aa6cf4577a42/nemo/utils/flops_formulas.py#L259-L272
    attention_flops_per_layer = noncausal_attention_flops if _is_full_attention(config) else noncausal_attention_flops / 2

  # Embedding flops (counts only the unembedding projection; the embedding lookup is a gather operation
  # that performs no dense math, matching standard MFU hardware calculations)
  embedding_flops = 2 * config.per_device_batch_size * config.max_target_length * config.emb_dim * config.vocab_size

  # Combine flops with number of decoder layers
  if config.decoder_block == DecoderBlockType.GEMMA2:
    attention_tflops, learnable_weight_tflops = calculate_gemma2_tflops_training_per_device(
        config, total_ffn_flops, qkv_flops, projection_flops, embedding_flops
    )
  elif config.decoder_block == DecoderBlockType.GEMMA3:
    attention_tflops, learnable_weight_tflops = calculate_mixed_attention_model_tflops_training_per_device(
        config, total_ffn_flops_all_layers, qkv_flops, projection_flops, embedding_flops, attention_pattern_length=6
    )
  elif config.decoder_block == DecoderBlockType.GPT_OSS:
    attention_tflops, learnable_weight_tflops = calculate_mixed_attention_model_tflops_training_per_device(
        config, total_ffn_flops_all_layers, qkv_flops, projection_flops, embedding_flops, attention_pattern_length=2
    )
  elif config.decoder_block == DecoderBlockType.LLAMA4:
    # Use the new helper to calculate attention TFLOPs correctly.
    attention_tflops = calculate_llama4_attention_tflops(config)
    # The learnable weight calculation remains the same as it correctly handles Llama4's MoE structure.
    learnable_weight_tflops = (
        (total_ffn_flops_all_layers + (qkv_flops + projection_flops) * config.num_decoder_layers + embedding_flops)
        * 3
        / 10**12
    )
  elif config.decoder_block == DecoderBlockType.GEMMA4:
    attention_tflops, learnable_weight_tflops = calculate_gemma4_tflops_training_per_device(
        config, total_ffn_flops_all_layers, embedding_flops, attention_pattern_length=6
    )
  elif config.decoder_block == DecoderBlockType.OLMOE3:
    attention_tflops, learnable_weight_tflops = calculate_olmoe3_tflops_training_per_device(config, embedding_flops)
  elif config.decoder_block == DecoderBlockType.GEMMA4_SMALL:
    # The small path derives its own attention pattern from
    # gemma4_small.get_attention_pattern(config.model_name) and accounts for
    # KV sharing, double-wide MLP on shared layers, and the per-layer-embedding
    # block.
    attention_tflops, learnable_weight_tflops = calculate_gemma4_small_tflops_training_per_device(config, embedding_flops)
  elif config.decoder_block == DecoderBlockType.DEEPSEEK4:
    attention_tflops, learnable_weight_tflops = calculate_deepseek4_tflops_training_per_device(
        config, total_ffn_flops_all_layers, embedding_flops
    )
  elif config.decoder_block == DecoderBlockType.HY4:
    attention_tflops, learnable_weight_tflops = calculate_hy4_tflops_training_per_device(
        config, total_ffn_flops_all_layers, embedding_flops
    )
  elif config.decoder_block in (DecoderBlockType.DEEPSEEK, DecoderBlockType.GLM5):
    learnable_weight_tflops = (
        (total_ffn_flops_all_layers + (qkv_flops + projection_flops) * config.num_decoder_layers + embedding_flops)
        * 3
        / 10**12
    )
    attention_tflops = attention_flops_per_layer * config.num_decoder_layers * 3 / 10**12
  elif config.decoder_block == DecoderBlockType.QWEN3_CUSTOM_MOE:
    # Attention output projects (num_query_heads * head_dim) -> attention_output_dim, not -> emb_dim.
    qwen3_custom_proj_flops = (
        2
        * config.per_device_batch_size
        * config.max_target_length
        * config.attention_output_dim
        * config.num_query_heads
        * config.head_dim
    )
    # Each layer has a final up-projection: attention_output_dim -> emb_dim.
    layer_up_proj_flops = (
        2 * config.per_device_batch_size * config.max_target_length * config.attention_output_dim * config.emb_dim
    )
    per_layer_flops = qkv_flops + qwen3_custom_proj_flops + layer_up_proj_flops
    total_weight_flops = total_ffn_flops_all_layers + per_layer_flops * config.num_decoder_layers + embedding_flops
    learnable_weight_tflops = total_weight_flops * 3 / 10**12
    attention_tflops = attention_flops_per_layer * config.num_decoder_layers * 3 / 10**12
  elif config.decoder_block in (
      DecoderBlockType.QWEN3_NEXT,
      DecoderBlockType.QWEN3_5,
  ):
    gdn_weight_flops_per_layer, gdn_attn_flops_per_layer = calculate_gated_delta_net_flops_per_device(config)
    cycle_interval = config.inhomogeneous_layer_cycle_interval
    num_full_attn_layers = config.num_decoder_layers // cycle_interval
    num_linear_attn_layers = config.num_decoder_layers - num_full_attn_layers

    # Weights TFLOPs:
    total_weights = (
        total_ffn_flops_all_layers
        + embedding_flops
        + (qkv_flops + projection_flops) * num_full_attn_layers
        + gdn_weight_flops_per_layer * num_linear_attn_layers
    )
    learnable_weight_tflops = total_weights * 3 / 10**12

    # Attention TFLOPs:
    total_attn = (attention_flops_per_layer * num_full_attn_layers) + (gdn_attn_flops_per_layer * num_linear_attn_layers)
    attention_tflops = total_attn * 3 / 10**12
  elif config.decoder_block == DecoderBlockType.MUSE_SPARK:
    attention_tflops, learnable_weight_tflops = calculate_muse_spark_tflops_training_per_device(
        config, qkv_flops, projection_flops, embedding_flops
    )
  else:
    # multiply by 3 for both feed forward and back propagation flops
    learnable_weight_tflops = (
        (total_ffn_flops_all_layers + (qkv_flops + projection_flops) * config.num_decoder_layers + embedding_flops)
        * 3
        / 10**12
    )
    attention_tflops = attention_flops_per_layer * config.num_decoder_layers * 3 / 10**12

  # MTP (Multi-Token Prediction) FLOPs Calculation
  mtp_num_layers = getattr(config, "mtp_num_layers", 0)
  if mtp_num_layers > 0:
    # MTP modules act as structural replicas of the model's final decoder layer.
    # To calculate accurately for mixed architectures (e.g., DeepSeek, Llama 4),
    # we must explicitly reconstruct the FLOPs for the final layer rather than averaging.
    if config.num_experts > 1:
      # For MoE architectures, the final layer is always an MoE layer.
      # Reconstruct the gate, shared expert (if applicable), and routed expert FLOPs.
      gate_flops = 2 * config.per_device_batch_size * config.max_target_length * config.emb_dim * config.num_experts
      if config.decoder_block in (
          DecoderBlockType.DEEPSEEK,
          DecoderBlockType.DEEPSEEK4,
          DecoderBlockType.GLM5,
          DecoderBlockType.LLAMA4,
          DecoderBlockType.QWEN3_NEXT,
          DecoderBlockType.GEMMA4,
      ):
        shared_flops = (
            calculate_ffn_mamtul_tflops_per_device(config, get_shared_expert_mlp_dim(config)) * config.shared_experts
        )
        routed_flops = calculate_ffn_mamtul_tflops_per_device(config, config.moe_mlp_dim) * config.num_experts_per_tok
        last_layer_ffn_flops = gate_flops + shared_flops + routed_flops
      elif config.decoder_block == DecoderBlockType.MUSE_SPARK:
        expert_in_dim = int(config.moe_expert_input_dim) if config.moe_expert_input_dim > 0 else config.emb_dim
        bottleneck_proj_flops = (
            4 * config.per_device_batch_size * config.max_target_length * config.emb_dim * expert_in_dim
        )
        routed_flops = (
            calculate_ffn_mamtul_tflops_per_device(config, config.moe_mlp_dim, in_dim=expert_in_dim)
            * config.num_experts_per_tok
        )
        last_layer_ffn_flops = gate_flops + bottleneck_proj_flops + routed_flops
      else:
        routed_flops = calculate_ffn_mamtul_tflops_per_device(config, config.moe_mlp_dim) * config.num_experts_per_tok
        last_layer_ffn_flops = gate_flops + routed_flops
    else:
      # For dense architectures, the final layer is a standard dense FFN.
      last_layer_ffn_flops = calculate_ffn_mamtul_tflops_per_device(config, config.mlp_dim)

    # Calculate total weight FLOPs per MTP module.
    # Crucially, MTP shares the base model's vocabulary embeddings and final output
    # projections, so we strictly add only the FFN, QKV, and standard projection FLOPs.
    mtp_attn_proj_flops = (
        qkv_flops + 2 * projection_flops
        if config.decoder_block == DecoderBlockType.MUSE_SPARK
        else qkv_flops + projection_flops
    )
    mtp_weight_flops = (last_layer_ffn_flops + mtp_attn_proj_flops) * mtp_num_layers

    # Attention FLOPs scale linearly with the number of MTP modules.
    mtp_attn_flops = attention_flops_per_layer * mtp_num_layers

    # Convert to TFLOPs (multiply by 3 to account for 1 forward pass + 2 backward passes).
    # Add directly to the running totals before Engram and Vision calculations.
    learnable_weight_tflops += mtp_weight_flops * 3 / 10**12
    attention_tflops += mtp_attn_flops * 3 / 10**12

  # Engram flops
  if config.engram_layers:
    engram_learnable_tflops, engram_attention_tflops = calculate_engram_tflops(config)
    learnable_weight_tflops += engram_learnable_tflops
    attention_tflops += engram_attention_tflops

  if config.use_multimodal:
    # Add vision layers TFLOPs for multimodal models
    mm_total_tflops, mm_learnable_weight_tflops, mm_attention_tflops = calculate_vision_encoder_tflops(config)
    if log and mm_total_tflops > 0:
      print(
          f"{config.model_name} vision layers per train step:\n",
          f"Total TFLOPs: {mm_total_tflops:.2f} \n",
          f"split as {100 * mm_learnable_weight_tflops/mm_total_tflops:.2f}% learnable weight flops",
          f"and {100 * mm_attention_tflops/mm_total_tflops:.2f}% attention flops;\n",
          f"learnable weight {mm_learnable_weight_tflops:.2f} TFLOPs, attention {mm_attention_tflops:.2f} TFLOPs",
      )
    learnable_weight_tflops += mm_learnable_weight_tflops
    attention_tflops += mm_attention_tflops

  learnable_weight_tflops = learnable_weight_tflops * config.gradient_accumulation_steps
  attention_tflops = attention_tflops * config.gradient_accumulation_steps

  # DPO includes one additional forward pass per gradient accumulation step
  if config.use_dpo:
    reference_model_tflops = learnable_weight_tflops / 3  # additional forward pass
    reference_model_attention_tflops = attention_tflops / 3
    attention_tflops = attention_tflops + reference_model_attention_tflops
  else:
    reference_model_tflops = 0

  total_tflops = learnable_weight_tflops + attention_tflops + reference_model_tflops

  if log:
    print(
        "Per train step:\n",
        f"Total TFLOPs: {total_tflops:.2f} \n",
        f"split as {100 * learnable_weight_tflops/total_tflops:.2f}% learnable weight flops",
        f"and {100 * attention_tflops/total_tflops:.2f}% attention flops",
    )
  return total_tflops, learnable_weight_tflops, attention_tflops


# https://arxiv.org/pdf/2204.02311.pdf Appendix B
def calculate_prefill_tflops_per_device(num_model_parameters, prefill_length, config, log=True):
  """Calculate training TFLOP"""
  learnable_weight_tflops = 2 * num_model_parameters * prefill_length / jax.device_count() / 1e12
  noncausal_attention_flops = (
      4
      * config.num_query_heads
      * config.num_decoder_layers
      * config.head_dim
      * prefill_length**2
      / jax.device_count()
      / 1e12
  )
  is_full_attention = _is_full_attention(config)
  attention_tflops = noncausal_attention_flops if is_full_attention else noncausal_attention_flops / 2
  total_tflops = learnable_weight_tflops + attention_tflops

  if log:
    attn_label = "Full attention TFLOPs" if is_full_attention else "Causal attention TFLOPs"
    print(
        "Per prefill step per device: \n",
        f"\tTotal TFLOPs: {total_tflops:.2f} \n",
        f"\t\tLearnable weight TFLOPs: {learnable_weight_tflops:.2f} ",
        f"({100 * learnable_weight_tflops/total_tflops:.2f})% of Total\n",
        f"\t\t{attn_label}: {attention_tflops:.2f} ",
        f"({100 * attention_tflops/total_tflops:.2f})% of Total",
    )
  return total_tflops, learnable_weight_tflops, attention_tflops


def apply_gradient_clipping(raw_grads, state, clipping_threshold):
  """Applies gradient clipping to raw gradients, with special handing for FLAX fp8 stats.

  Args:
    raw_grads: A pytree of raw gradients.
    state: The current optimizer state.
    clipping_threshold: The gradient clipping threshold.

  Returns:
    A pytree of clipped gradients.
  """
  gradient_clip_transformation = optax.clip_by_global_norm(clipping_threshold)
  if OVERWRITE_WITH_GRADIENT in raw_grads:
    # Scales + Amax History for Delayed Tensor Scaling SHOULD NOT be clipped or affect clipping
    fp8_stats = raw_grads.pop(OVERWRITE_WITH_GRADIENT)
    grads, _ = gradient_clip_transformation.update(raw_grads, state, None)
    grads[OVERWRITE_WITH_GRADIENT] = fp8_stats  # pytype: disable=unsupported-operands
    raw_grads[OVERWRITE_WITH_GRADIENT] = fp8_stats  # pytype: disable=unsupported-operands
  else:
    grads, _ = gradient_clip_transformation.update(raw_grads, state, None)

  return grads


def get_nested_value(dictionary, nested_key, default=None):
  """
  Retrieves a value from a nested key in a dictionary.

  Args:
      dictionary: The dictionary to search in.
      nested_key: A tuple representing the nested key, e.g., ('level1', 'level2', 'key').
      default: The value to return if the nested key is not found.

  Returns:
      The value associated with the nested key, or the default value if not found.
  """
  current_level = dictionary

  for key in nested_key:
    if not isinstance(current_level, dict) or key not in current_level:
      return default
    current_level = current_level[key]
  return current_level


def collect_intermediates_by_suffix(intermediate_outputs, *suffix_keys: str, ravel: bool = True) -> list:
  """Collects intermediate leaf values whose dict-key path ends with suffix_keys.

  Works regardless of model architecture (scanned, scannable blocks, or standard),
  since it matches only the tail of the path rather than the full path.

  Args:
    intermediate_outputs: The intermediates dict returned by model.apply().
    *suffix_keys: One or more key names forming the expected path suffix,
      e.g. ``("moe_lb_loss",)`` or ``("self_attention", "indexer_loss")``.
    ravel: Flatten each leaf to 1-D. Pass False for leaves that are sharded
      across the mesh, where flattening would force a reshard collective.

  Returns:
    A list of JAX arrays, one per matching leaf (1-D unless ``ravel=False``).
  """
  suffix = tuple(suffix_keys)
  n = len(suffix)
  values = []
  for path, val in jax.tree_util.tree_leaves_with_path(intermediate_outputs):
    path_keys = tuple(k.key for k in path if hasattr(k, "key"))
    if len(path_keys) >= n and path_keys[-n:] == suffix:
      values.append(jnp.ravel(val) if ravel else val)
  return values


def get_intermediate_value(model, nested_key, default=None, clear=False):
  """
  Retrieves an intermediate value from an NNX model. This functions has context about
  where the intermediate value is located.

  Args:
    model: The NNX model.
    nested_key: A string representing the nested key, e.g., hidden_states_norm_out
    default: The value to return if the nested key is not found.
    clear: Clears the intermediate value from the model.

  Returns:
    The value associated with the nested key, or the default value if not found.
  """
  intermediate_value = default
  match nested_key:
    case "block_boundary_activations":
      if hasattr(model.decoder, "block_boundary_activations"):
        intermediate_value = getattr(model.decoder, "block_boundary_activations").get_value()[-1]
        if clear:
          delattr(model.decoder, "block_boundary_activations")
    case "out_projection_activations":
      layers = model.decoder.get_layers()
      last_layer = layers[-1]
      if hasattr(last_layer, "self_attention"):
        attn = last_layer.self_attention
        if hasattr(attn, nested_key):
          var = getattr(attn, nested_key)
          intermediate_value = var.get_value()[-1]
          if clear:
            delattr(attn, nested_key)
    case _:
      # Default case to handle any unknown nested keys
      raise ValueError(f"Incorrect nested_key: {nested_key}")

  return intermediate_value


def update_state_param(state, target_path, value):
  """
  Updates a specific parameter in state.params at the given path.

  Args:
      state: The current TrainState.
      target_path: A tuple of keys matching the structure inside state.params.
      value: The value to apply.
  """

  def create_jax_path(target_path):
    path = []
    for k in target_path:
      path.append(jax.tree_util.DictKey(key=k))
    return tuple(path)

  def _apply_update(path, param):
    if path == updated_target_path:
      return param + value
    return param

  updated_target_path = create_jax_path(target_path)
  new_params = jax.tree_util.tree_map_with_path(_apply_update, state.params)
  return state.replace(params=new_params)


def init_decode_state(apply_fn, params) -> TrainState:
  """Init train state with null opt state for decode."""
  state = TrainState(step=0, apply_fn=apply_fn, params=params, tx=None, opt_state={})  # type: ignore
  return state


def init_training_state(apply_fn, params, tx):
  """Init train state with null opt state for decode."""
  state = TrainState.create(apply_fn=apply_fn, params=params, tx=tx)
  return state


def init_initial_state(model, tx, config, is_training, key):
  """
  We pass in "static" objects like model, tx, config as JAX compares them by
  object hash, and instantiating them inside causes pjit top-level annotations
  to fail to match as pytree prefixes if we re-instantiate.

  Args: model, tx, config, is_training, key
  """
  input_shape = (config.micro_batch_size_to_train_on, config.max_target_length)
  image_shape = mm_processor.get_dummy_image_shape_for_init(
      config.model_name, batch_size=config.micro_batch_size_to_train_on, config=config
  )
  audio_shape = mm_processor.get_dummy_audio_shape_for_init(config)
  # Split the master key into independent keys for each RNG collection
  # Reference: https://flax-linen.readthedocs.io/en/latest/guides/flax_fundamentals/rng_guide.html
  params_key, dropout_key, aqt_key = jax.random.split(key, 3)

  model_vars = model.init(
      {"params": params_key, "dropout": dropout_key, "aqt": aqt_key},
      np.ones(input_shape, dtype=jnp.int32),
      np.ones(input_shape, dtype=jnp.int32),
      encoder_images=np.ones(image_shape, dtype=jnp.int32) if config.use_multimodal else None,
      encoder_audios=np.ones(audio_shape, dtype=jnp.float32) if config.use_audio else None,
      # nnx_method="no_op",
  )
  if is_training:
    return init_training_state(model.apply, model_vars, tx)
  return init_decode_state(model.apply, model_vars)


def get_abstract_param(model, config):
  """Get abstract model structure (name, shape) without materializing the weights to save memory"""
  with model.mesh, axis_rules(config.logical_axis_rules):
    key = jax.random.PRNGKey(0)
    input_shape = (config.micro_batch_size_to_train_on, config.max_target_length)

  # Cleanly fetch the shapes from the processor using the correct micro_batch_size
  if config.use_multimodal:
    image_shape = mm_processor.get_dummy_image_shape_for_init(
        config.model_name, batch_size=config.micro_batch_size_to_train_on, config=config
    )
  else:
    image_shape = None

  audio_shape = mm_processor.get_dummy_audio_shape_for_init(config)
  abstract_vars = jax.eval_shape(
      model.init,
      {"params": key, "dropout": key, "aqt": key},
      np.ones(input_shape, dtype=jnp.int32),
      np.ones(input_shape, dtype=jnp.int32),
      encoder_images=np.ones(image_shape, dtype=jnp.int32)  # pyrefly: ignore[no-matching-overload]
      if config.use_multimodal
      else None,  # pyrefly: ignore[no-matching-overload]
      encoder_audios=np.ones(audio_shape, dtype=jnp.float32) if config.use_audio else None,
  )
  return abstract_vars


def setup_decode_state(config, mesh, checkpoint_manager, init_state_fn):
  """Setup decode state by loading params from a checkpoint.
  Args:
    config: config object
    mesh: jax.devices() mesh
    checkpoint_manager: Checkpoint manager
    init_state_fn: function to initialize the model state

  Returns:
    state: state with decode params loaded from the checkpoint
    state_mesh_annotations: the mesh annotations for the state
  """
  if not config.load_parameters_path:
    # generate random params
    max_logging.log("No decode checkpoint specified - generating random weights.")
    state, state_mesh_annotations, _, _, _ = setup_initial_state(
        None, config, mesh, checkpoint_manager, init_state_fn, False
    )
  else:
    # Load params from checkpoint
    max_logging.log(f"Loading decode params from {config.load_parameters_path}")
    unboxed_abstract_state, state_mesh_annotations, _ = get_abstract_state(config, mesh, init_state_fn, False)
    with axis_rules(config.logical_axis_rules):
      params = checkpointing.load_params_from_path(
          config.load_parameters_path,
          unboxed_abstract_state.params,
          config.checkpoint_storage_concurrent_gb,
          config.checkpoint_storage_use_ocdbt,
          config.checkpoint_storage_use_zarr3,
      )
    state = init_decode_state(None, params)

  state = max_utils.unbox_logicallypartioned(state)
  return state, state_mesh_annotations


def setup_training_state(data_iterator, config, mesh, checkpoint_manager, init_state_fn, snapshotter=None):
  is_training = True
  return setup_initial_state(
      data_iterator,
      config,
      mesh,
      checkpoint_manager,
      init_state_fn,
      is_training,
      snapshotter=snapshotter,
  )


def setup_initial_state(
    data_iterator,
    config,
    mesh,
    checkpoint_manager,
    init_state_fn,
    is_training=True,
    snapshotter=None,
):
  """We initialize the model and optimizer state, and optionally load from a
  checkpoint as necessary.

  Args:
    data_iterator: data iterator
    config: config object
    mesh: jax.devices() mesh
    checkpoint_manager: an Orbax checkpointing.CheckpointManager object
    init_state_fn: function to initialize the training state
    is_training: True to initialize training state, False for decode state
    snapshotter: Optional `snapshotting.Snapshotter` of an elastic run in snapshot mode. When it holds a snapshot
      that is at least as recent as the latest checkpoint, the state and the data iterator position are restored
      from it instead of from the checkpoint.

  Returns:
    train_state: the initialized train state. For NNX, this is a TrainStateNNX instance
    state_mesh_annotations: the mesh annotations for the train state
    state_mesh_shardings: the mesh shardings for the train state
    data_iterator: the updated data iterator
    was_restored: True if state or params were restored from checkpoint, False if freshly initialized
  """

  unboxed_abstract_state, state_mesh_annotations, state_mesh_shardings = get_abstract_state(
      config, mesh, init_state_fn, is_training
  )

  # Initialization
  with axis_rules(config.logical_axis_rules):
    native = lineage_adapter.is_native(config)
    restored, raw_params = checkpointing.load_state_if_possible(
        checkpoint_manager,
        data_iterator,
        "" if native else config.load_parameters_path,
        config.load_full_state_path,
        config.checkpoint_storage_concurrent_gb,
        unboxed_abstract_state,
        config.enable_single_replica_ckpt_restoring,
        config.dataset_type,
        use_ocdbt=config.checkpoint_storage_use_ocdbt,
        use_zarr3=config.checkpoint_storage_use_zarr3,
        enable_orbax_v1=config.enable_orbax_v1,
        checkpoint_conversion_fn=config.checkpoint_conversion_fn,
        source_checkpoint_layout=config.source_checkpoint_layout,
        expansion_factor_real_data=config.expansion_factor_real_data,
        maxtext_config=config,
        snapshotter=snapshotter,
    )
    if native and restored is None and raw_params is None and config.load_parameters_path:
      # The Lineage-native model restores MaxText-layout params against its own abstract target.
      raw_params = checkpointing.load_params_from_path(
          config.load_parameters_path,
          lineage_adapter.maxtext_restore_target(config, mesh),
          config.checkpoint_storage_concurrent_gb,
          use_ocdbt=config.checkpoint_storage_use_ocdbt,
          use_zarr3=config.checkpoint_storage_use_zarr3,
          enable_single_replica_ckpt_restoring=bool(config.enable_single_replica_ckpt_restoring),
          colocated_python_checkpointing=bool(config.enable_single_controller and config.colocated_python_checkpointing),
      )
    # Partial or fully restored
    was_restored = bool(restored is not None or raw_params is not None)

    init_state_partial = init_state_fn
    init_state_partial.__name__ = "initialize_state"

    # Always build the concrete init state, then overlay whatever we loaded. Anything the
    # checkpoint didn't carry (or a params-only load didn't touch) keeps its real init
    # value, so restore doesn't depend on knowing exactly what was saved.
    if is_training and config.optimizer_memory_host_offload and not config.parameter_memory_host_offload:
      # Initialize on device first, then move host-offloaded optimizer leaves to pinned_host in a
      # separate jit; a single jit with mixed memory kinds lets XLA CSE differently sharded zero
      # broadcasts in pinned_host.
      device_state_mesh_shardings = jax.tree_util.tree_map(
          lambda x: x.with_memory_kind("device") if isinstance(x, NamedSharding) else x,
          state_mesh_shardings,
          is_leaf=lambda x: isinstance(x, NamedSharding),
      )
      state = jax.jit(
          lambda: nnx.state(init_state_partial()),  # Get state only, mapping to out_sharding structure
          in_shardings=None,
          out_shardings=device_state_mesh_shardings,
      )()
      state = jax.jit(
          lambda x: x,
          in_shardings=(device_state_mesh_shardings,),
          out_shardings=state_mesh_shardings,
          donate_argnums=(0,),
      )(state)
    else:
      state = jax.jit(
          lambda: nnx.state(init_state_partial()),  # Get state only, mapping to out_sharding structure
          in_shardings=None,
          out_shardings=state_mesh_shardings,
      )()
    if raw_params and native:
      # Lineage-native model: convert the MaxText-layout params into the Lineage layout.
      lineage_adapter.restore_params(state["model"], raw_params, config, mesh)
    elif raw_params:
      # Params-only load (base model weights): overlay restored weights, keep init for everything else.
      target_model = (
          state["model"]
          if (isinstance(state, (nnx.State, dict)) and "model" in state)
          else getattr(state, "model", state)
      )
      raw_model_params = (
          raw_params["model"] if (isinstance(raw_params, (nnx.State, dict)) and "model" in raw_params) else raw_params
      )
      if hasattr(raw_model_params, "to_pure_dict"):
        raw_model_params = raw_model_params.to_pure_dict()
      if isinstance(raw_model_params, dict) and "params" in raw_model_params:
        raw_model_params = raw_model_params["params"]
      target_pure = target_model.to_pure_dict() if hasattr(target_model, "to_pure_dict") else target_model

      def _reshard_aligned(target, raw):
        """Aligns raw arrays with target device shardings using Flax's native flatten_dict utilities."""
        target_flat = traverse_util.flatten_dict(target)
        raw_flat = traverse_util.flatten_dict(raw)

        res_flat = {}
        for k, target_val in target_flat.items():
          if k in raw_flat and not isinstance(raw_flat[k], jax.ShapeDtypeStruct):
            raw_val = raw_flat[k]
            if hasattr(target_val, "sharding") and target_val.sharding is not None:
              res_flat[k] = jax.device_put(raw_val, target_val.sharding)
            else:
              res_flat[k] = raw_val
          else:
            res_flat[k] = target_val

        return traverse_util.unflatten_dict(res_flat)

      sharded_aligned = _reshard_aligned(target_pure, raw_model_params)
      nnx.update(target_model, sharded_aligned)

    if restored:
      is_emergency = isinstance(
          checkpoint_manager,
          (
              emergency_checkpoint_manager.CheckpointManager,
              emergency_replicator_checkpoint_manager.ReplicatorCheckpointManager,
          ),
      )
      overlay = restored if is_emergency else restored["items"]
      if not (config.enable_diloco and isinstance(overlay, diloco.DiLoCoTrainState)):
        # Standard Flax NNX branch: overlay weights into the initialized TrainStateNNX.
        overlay_pure_dict = overlay.to_pure_dict() if hasattr(overlay, "to_pure_dict") else overlay

        def _has_shape_dtype_struct(tree):
          return any(isinstance(x, jax.ShapeDtypeStruct) for x in jax.tree_util.tree_leaves(tree))

        def _merge_restored_overlay(ckpt_node, init_node):
          """Merges checkpoint overlay with initialized state, replacing ShapeDtypeStruct placeholders."""
          if _has_shape_dtype_struct(ckpt_node):
            if isinstance(ckpt_node, dict) and isinstance(init_node, dict):
              res = {}
              for k in init_node:
                if k in ckpt_node:
                  res[k] = _merge_restored_overlay(ckpt_node[k], init_node[k])
                else:
                  res[k] = init_node[k]
              return res
            else:
              return init_node
          return ckpt_node

        merged = _merge_restored_overlay(overlay_pure_dict, state.to_pure_dict())
        nnx.replace_by_pure_dict(state, merged)
      else:
        # DiLoCo branch: The restored checkpoint for DiLoCo is already a complete DiLoCoTrainState
        # (containing inner_state, outer_opt_state, params, step) rather than a bare parameter mapping.
        state = overlay

  if config.enable_diloco:
    state = diloco_utils.setup_diloco_initial_state(
        state=state,
        config=config,
        mesh=mesh,
        state_mesh_shardings=state_mesh_shardings,
        restored=restored,
    )
  return (
      state,
      state_mesh_annotations,
      state_mesh_shardings,
      data_iterator,
      was_restored,
  )


def get_abstract_state(config, mesh, init_state_fn, is_training=True):
  """Get a shaped abstraction of the state (including optimizer)."""
  return get_abstract_state_nnx(config, mesh, init_state_fn, is_training)


def get_abstract_state_nnx_with_graphdef(config, mesh, nnx_init_trainstate_fn, is_training=True):
  """Calculates the abstract sharded state, annotations, shardings, and NNX graphdef in one trace.

  Args:
    config: Configuration object containing sharding and offloading hyperparameters.
    mesh: JAX physical mesh used to resolve logical axis names to physical devices.
    nnx_init_trainstate_fn: A zero-argument factory function that produces a
      TrainStateNNX instance during the abstract trace.
    is_training: Boolean indicating if the state is for training.

  Returns:
    A 4-tuple `(abstract_sharded_state, state_mesh_annotations, state_mesh_shardings, graphdef)`.
  """
  assert nnx_init_trainstate_fn is not None, "get_abstract_state_nnx_with_graphdef: init function must be given."

  with axis_rules(config.logical_axis_rules):
    # Use nnx.eval_shape + nnx.split instead of nnx.get_abstract_model, so we can apply
    # nnx_construct_named_sharding which correctly inserts the stacked-layers
    # axis into the partition spec. nnx.get_abstract_model uses get_var_pspec internally
    # which ignores nnx.PARTITION_NAME / param_scan_axis metadata set by _create_scanned_layers,
    # causing the 2D partition spec to be misapplied to the 3D stacked parameter tensor.
    # Do NOT wrap nnx.eval_shape in jax.set_mesh: Flax 0.12.6's _to_variable calls
    # var.shape for every variable when a global mesh is active, but masked optimizer
    # state variables (e.g. from trainable_parameters_mask) have value=MaskedNode()
    # which has no .shape and would raise AttributeError. We handle sharding
    # ourselves via nnx_construct_named_sharding, so auto-assignment is not needed here.
    abs_model = nnx.eval_shape(nnx_init_trainstate_fn)
    graphdef, abs_var_state = nnx.split(abs_model)
    named_sharding_state = sharding.nnx_construct_named_sharding(abs_var_state, mesh)
    if getattr(config, "use_m3_model", False) and mesh is not None and getattr(mesh, "size", 1) > 1:
      named_sharding_state = sharding.apply_m3_default_named_sharding(abs_var_state, named_sharding_state, mesh)

    def _to_abstract_var(a_var, s_var):
      a_val = a_var.get_value()
      s_val = getattr(s_var, "sharding", None) if isinstance(s_var, nnx.Variable) else s_var
      if s_val is None and isinstance(s_var, nnx.Variable):
        s_val = s_var.get_value()

      def _extract_primary_sharding(s):
        if isinstance(s, (jax.sharding.Sharding, jax.sharding.PartitionSpec)):
          return s
        if hasattr(s, "qvalue"):
          return _extract_primary_sharding(s.qvalue)
        leaves = jax.tree.leaves(s)
        return leaves[0] if leaves else s

      def _make_abstract_leaf(leaf_a, leaf_s):
        leaf_s = _extract_primary_sharding(leaf_s)
        if hasattr(leaf_s, "spec") and len(leaf_s.spec) > len(leaf_a.shape):
          if "local_layers" in leaf_s.spec and len(leaf_s.spec) - 1 == len(leaf_a.shape):
            spec_tuple = tuple(axis for axis in leaf_s.spec if axis != "local_layers")
          else:
            spec_tuple = leaf_s.spec[: len(leaf_a.shape)]
          leaf_s = jax.sharding.NamedSharding(leaf_s.mesh, jax.sharding.PartitionSpec(*spec_tuple))
        return jax.ShapeDtypeStruct(leaf_a.shape, leaf_a.dtype, sharding=leaf_s)

      if type(a_val) in (jax.Array, jax.ShapeDtypeStruct) or (hasattr(a_val, "shape") and not hasattr(a_val, "qvalue")):
        new_val = _make_abstract_leaf(a_val, s_val)
      else:
        s_tree = (
            jax.tree.map(lambda _: s_val, a_val)
            if isinstance(s_val, (jax.sharding.Sharding, jax.sharding.PartitionSpec))
            else s_val
        )
        new_val = jax.tree.map(
            _make_abstract_leaf,
            a_val,
            s_tree,
            is_leaf=lambda x: hasattr(x, "shape") and hasattr(x, "dtype"),
        )
      return a_var.replace(value=new_val)

    abstract_state = jax.tree.map(
        _to_abstract_var,
        abs_var_state,
        named_sharding_state,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )

  state_mesh_shardings = maxtext_utils_nnx.nnx_extract_named_sharding(abstract_state)

  if is_training and config.shard_optimizer_over_data:
    # Add data to sharding for optimizer state
    optimizer_sharding = jax.tree_util.tree_map_with_path(
        functools.partial(sharding.add_data_to_sharding, mesh),
        abstract_state.optimizer,
        state_mesh_shardings.optimizer,
    )
    state_mesh_shardings.optimizer = optimizer_sharding
  if is_training and config.optimizer_memory_host_offload and config.optimizer_device_resident_gib > 0.0:
    state_mesh_shardings = train_state_nnx.partition_optimizer_memory_shardings(
        abstract_state,
        state_mesh_shardings,
        device_resident_gib=float(config.optimizer_device_resident_gib),
    )
  elif is_training and config.optimizer_memory_host_offload:
    optimizer_sharding = jax.tree_util.tree_map_with_path(
        _maybe_move_opt_leaf_to_host,
        abstract_state.optimizer,
        state_mesh_shardings.optimizer,
        is_leaf=lambda x: isinstance(x, (jax.ShapeDtypeStruct, NamedSharding)),
    )
    state_mesh_shardings.optimizer = optimizer_sharding
  if is_training and config.parameter_memory_host_offload:
    if config.scan_layers and not config.use_m3_model:
      assert config.param_scan_axis == 0, "You must set the scan axis 0 to enable parameter offloading."
    _, state_params, _ = nnx.split(state_mesh_shardings, nnx.Param, ...)
    state_params = jax.tree_util.tree_map_with_path(
        maxtext_utils_nnx.move_memory_to_host,
        state_params,
        is_leaf=lambda x: isinstance(x, NamedSharding),
    )
    nnx.update(state_mesh_shardings, state_params)

  abstract_sharded_state = maxtext_utils_nnx.set_named_sharding_nnx(abstract_state, state_mesh_shardings)
  state_mesh_annotations = maxtext_utils_nnx.get_partition_spec_nnx(state_mesh_shardings)
  return (
      abstract_sharded_state,
      state_mesh_annotations,
      state_mesh_shardings,
      graphdef,
  )


def get_abstract_state_nnx(config, mesh, nnx_init_trainstate_fn, is_training=True):
  """Calculates the abstract sharded state and memory placement for an NNX TrainState.

  This function performs an abstract trace of the NNX model and optimizer using
  `nnx.get_abstract_model`. It resolves logical sharding annotations into physical
  JAX shardings and applies memory placement optimizations such as optimizer
  sharding and host memory offloading (pinning to CPU RAM).

  Args:
    config: Configuration object containing sharding and offloading hyperparameters
      (e.g., shard_optimizer_over_data, optimizer_memory_host_offload).
    mesh: JAX physical mesh used to resolve logical axis names to physical devices.
    nnx_init_trainstate_fn: A zero-argument factory function that produces a
      TrainStateNNX instance during the abstract trace.
    is_training: Boolean indicating if the state is for training. If True,
      optimizer state is processed and memory offloading strategies are applied.

  Returns:
    A tuple containing (abstract_sharded_state, state_mesh_annotations, state_mesh_shardings):
      abstract_sharded_state: An nnx.State containing ShapeDtypeStructs with
        fully resolved physical sharding and memory_kind metadata.
      state_mesh_annotations: An nnx.State tree consisting of the raw PartitionSpec
        objects corresponding to each parameter/variable.
      state_mesh_shardings: An nnx.State tree consisting of the raw JAX
        Sharding objects corresponding to each parameter/variable.
  """
  abstract_sharded_state, state_mesh_annotations, state_mesh_shardings, _ = get_abstract_state_nnx_with_graphdef(
      config, mesh, nnx_init_trainstate_fn, is_training
  )
  return (
      abstract_sharded_state,
      state_mesh_annotations,
      state_mesh_shardings,
  )


def _nnx_cache_partition_specs(abstract_model, config, mesh):
  """Per-leaf PartitionSpec tree for the abstract model's nnx.Cache vars.

  Returned as a pure dict so the engine can wrap it in NamedSharding the same
  way it does for the Linen helpers below.
  """
  _, cache_state, _ = nnx.split(abstract_model, nnx.Cache, ...)
  # nnx_construct_named_sharding reads logical axis rules from the
  # active flax partitioning context, so wrap.
  with axis_rules(config.logical_axis_rules):
    named_state = sharding.nnx_construct_named_sharding(cache_state, mesh)
  return jax.tree.map(lambda s: s.spec, named_state.to_pure_dict())


def get_prefill_kv_cache_annotations_nnx(abstract_model, config, mesh):
  """NNX equivalent of get_prefill_kv_cache_annotations."""
  return _nnx_cache_partition_specs(abstract_model, config, mesh)


def get_kv_cache_annotations_nnx(abstract_model, config, mesh):
  """NNX equivalent of get_kv_cache_annotations."""
  return _nnx_cache_partition_specs(abstract_model, config, mesh)


def save_quantized_checkpoint_if_configured(config, params):
  """Save quantized checkpoint if configured"""
  assert config.quantization, "quantization must be configured"
  if config.save_quantized_params_path:
    checkpointing.save_params_to_path(
        checkpoint_dir=config.save_quantized_params_path,
        params=params,
        use_ocdbt=config.checkpoint_storage_use_ocdbt,
        use_zarr3=config.checkpoint_storage_use_zarr3,
    )
  else:
    max_logging.log("Skipping saving quantized checkpoint as save_quantized_params_path is null.")


def add_config_to_summary_writer(config, summary_writer):
  """Writes config params to tensorboard"""
  if jax.process_index() == 0:
    if hasattr(config, "get_keys"):
      config_dict = config.get_keys()
    elif hasattr(config, "model_dump"):
      config_dict = config.model_dump()
    else:
      config_dict = dict(config)
    for key, value in config_dict.items():
      if key in pyconfig.KEYS_NO_LOGGING:
        continue
      max_utils.add_text_to_summary_writer(key, str(value), summary_writer)


_TORUS_PHYS_DIMS = ("x", "y", "z", "core")

# Torus-aligned single-slice custom mesh presets mapping each MaxText mesh axis to the physical dims it spans,
# major to minor: `x`, `y`, `z` (chip coordinates) and `core` (TensorCore on the chip). Unlisted axes have size 1.
TORUS_MESH_PRESETS: dict[str, dict[str, tuple[str, ...]]] = {
    # EP over the z ring; FSDP over the (x, y) plane and the cores of each chip (e.g. EP=8, FSDP=64 on 4x8x8x2).
    "ep8_z_fsdp64_xycore": {"expert": ("z",), "fsdp": ("x", "y", "core")},
}
TPU7X_512_MESH_PRESETS = TORUS_MESH_PRESETS


def _torus_device_phys(dev: Any) -> dict[str, int]:
  raw_coords = getattr(dev, "coords", None)
  if raw_coords is None or len(raw_coords) < 3:
    raise ValueError(
        f"Device {dev!r} is missing 3D torus `coords` (got {raw_coords!r}) required for custom_mesh placement."
    )
  coords = tuple(int(c) for c in raw_coords[:3])
  core = getattr(dev, "core_on_chip", 0)
  return {"x": coords[0], "y": coords[1], "z": coords[2], "core": 0 if core is None else int(core)}


def _torus_normalized_phys_and_bounds(devices: Sequence[Any]) -> tuple[list[dict[str, int]], dict[str, int]]:
  if not devices:
    raise ValueError("Cannot build custom_mesh from an empty device list.")
  raw = [_torus_device_phys(d) for d in devices]
  mins = {k: min(p[k] for p in raw) for k in _TORUS_PHYS_DIMS}
  bounds = {k: max(p[k] for p in raw) - mins[k] + 1 for k in _TORUS_PHYS_DIMS}
  norm = [{k: p[k] - mins[k] for k in _TORUS_PHYS_DIMS} for p in raw]
  return norm, bounds


def _torus_factor(dim: str, p: dict[str, int], bounds: dict[str, int]) -> tuple[int, int]:
  if dim not in _TORUS_PHYS_DIMS:
    raise ValueError(f"Bad mesh factor {dim!r} (want one of {_TORUS_PHYS_DIMS}).")
  return p[dim], bounds[dim]


def _torus_spec_axis_sizes(spec: dict[str, Sequence[str]], bounds: dict[str, int]) -> dict[str, int]:
  zero = {d: 0 for d in _TORUS_PHYS_DIMS}
  sizes = {}
  for axis, facs in spec.items():
    size = 1
    for f in facs:
      size *= _torus_factor(f, zero, bounds)[1]
    sizes[axis] = size
  return sizes


def build_device_array(
    devices: Sequence[Any],
    mesh_axes: Sequence[str],
    mesh_shape: Sequence[int],
    spec: dict[str, Sequence[str]] | str,
):
  """Device ndarray of `mesh_shape` placing each device by the mixed-radix value of its normalized physical factors."""
  if isinstance(spec, str):
    if spec not in TORUS_MESH_PRESETS:
      raise ValueError(f"Unknown custom_mesh preset {spec!r}; known: {sorted(TORUS_MESH_PRESETS)}")
    spec = TORUS_MESH_PRESETS[spec]
  mesh_axes = list(mesh_axes)
  norm_phys, bounds = _torus_normalized_phys_and_bounds(devices)
  sizes = _torus_spec_axis_sizes(spec, bounds)
  unknown = sorted(set(sizes) - set(mesh_axes))
  if unknown:
    raise ValueError(f"Mesh spec axes {unknown} are not MaxText mesh axes {mesh_axes}.")
  for i, a in enumerate(mesh_axes):
    if int(mesh_shape[i]) != sizes.get(a, 1):
      raise ValueError(
          f"Mesh spec gives {a}={sizes.get(a, 1)} but the config's ICI mesh has {a}={mesh_shape[i]} "
          f"(shape {dict(zip(mesh_axes, mesh_shape))}); set ici_*_parallelism to match the spec."
      )
  arr = np.empty(tuple(int(s) for s in mesh_shape), dtype=object)
  for d, p in zip(devices, norm_phys):
    idx = [0] * len(mesh_axes)
    for a, facs in spec.items():
      v = 0
      for f in facs:
        fv, fn = _torus_factor(f, p, bounds)
        v = v * fn + fv
      idx[mesh_axes.index(a)] = v
    if arr[tuple(idx)] is not None:
      raise ValueError(f"Mesh spec {spec} maps two devices to {tuple(idx)}: it must cover every physical dim once.")
    arr[tuple(idx)] = d
  if any(x is None for x in arr.flat):
    raise ValueError(f"Mesh spec {spec} leaves mesh slots empty for {len(devices)} devices.")
  return arr
def tpu_8x8xz_expert_mesh(physical_mesh, ep_size, ici_parallelism, cp_size=1):
  """Maps a single-slice `(8, 8, Z)` TPU v4 torus onto contiguous `(context, expert)` groups, or returns None.

  Every expert group is a closed `8 x 8` X-Y torus stacked `group_z` deep along Z, and data parallelism
  runs along the remaining Z extent:
    - CP=1, EP in (64, 128, 256) or CP=4, EP=64: EP=64 -> `(8, 8, 1)` planes (or `4x4x4` cubes), EP=128 -> `(8, 8, 2)`,
      EP=256 -> `(8, 8, 4)`.
    - CP*EP == 256 with CP in (8, 16, 32) and EP in (8, 16, 32) (when `Z % 4 == 0`, e.g. `8x8x8`, `8x8x16`, `8x8x48`):
      each 256-chip `(context, expert)` group occupies one contiguous `(8W, 8W, 4)` single-optical-cube Z-layer,
      placing `CP=8` on closed `X=8W` (`EP=32` on `Y=8W x Z=4`), `CP=32` on `X=8W x Z=4` (`EP=8` on closed `Y=8W`),
      and `CP=16` on `X=8W x Z_a=2` (`EP=16` on `Y=8W x Z_b=2`).

  Args:
    physical_mesh: Device array shaped like the physical torus (from `mesh_utils._get_physical_tpu_mesh`).
    ep_size: ICI expert parallelism.
    ici_parallelism: ICI mesh shape; `(context, expert)` must be the minor-most non-trivial axes when `cp_size > 1`.
    cp_size: ICI context parallelism (defaults to 1).

  Returns:
    The device array reshaped to `ici_parallelism`, or None if the torus is not `(8, 8, Z)` or Z does not split.
  """
  shape = tuple(physical_mesh.shape)
  if len(shape) != 3 or shape[:2] != (8, 8):
    return None
  z_dim = shape[2]
  if cp_size in (8, 16, 32) and ep_size in (8, 16, 32) and cp_size * ep_size == 256 and z_dim % 4 == 0:
    if cp_size == 8 and ep_size == 32:
      return np.reshape(
          np.transpose(physical_mesh.reshape(8, 8, z_dim // 4, 4), (2, 0, 1, 3)),
          ici_parallelism,
      )
    if cp_size == 32 and ep_size == 8:
      return np.reshape(
          np.transpose(physical_mesh.reshape(8, 8, z_dim // 4, 4), (2, 0, 3, 1)),
          ici_parallelism,
      )
    if cp_size == 16 and ep_size == 16:
      return np.reshape(
          np.transpose(physical_mesh.reshape(8, 8, z_dim // 4, 2, 2), (2, 0, 3, 1, 4)),
          ici_parallelism,
      )
  if ep_size not in (64, 128, 256):
    return None
  ep_z = ep_size // 64
  if z_dim % ep_z != 0:
    return None
  if ep_size == 64:
    default_submesh = "4x4x4" if z_dim in (8, 16) else "8x8x1"
    if os.environ.get("OLMOE3_EP64_SUBMESH", default_submesh) == "4x4x4" and z_dim % 4 == 0:
      return np.reshape(
          np.transpose(
              physical_mesh.reshape(2, 4, 2, 4, z_dim // 4, 4),
              (0, 2, 4, 1, 3, 5),
          ),
          ici_parallelism,
      )
  return np.reshape(
      np.transpose(
          physical_mesh.reshape(8, 8, z_dim // ep_z, ep_z),
          (2, 0, 1, 3),
      ),
      ici_parallelism,
  )


def create_device_mesh(config, devices=None):
  """Creates a device mesh with each slice in its own data parallel group. If there is only one slice, uses two replicas"""
  if devices is None:
    devices = jax.devices()

  if getattr(config, "elastic_enabled", False):
    devices = elastic_utils.live_devices(config)
    num_slices = len(elastic_utils.live_slice_indices(config))
  else:
    num_slices = config.num_slices

  if config.subslice_shape and config.enable_single_controller and num_slices == 1:
    max_logging.log(f"Trying to create a subslice with shape: {config.subslice_shape}")
    subslice_shape = tuple(int(x) for x in config.subslice_shape.split(","))
    device_coords = [device.coords for device in devices]
    device_coords_np = np.array(device_coords)

    # Find the minimum coordinates to start the subslice
    min_coords = device_coords_np.min(axis=0)

    subslice_devices = []
    for device in devices:
      coords = device.coords
      if all(min_coords[i] <= coords[i] < min_coords[i] + subslice_shape[i] for i in range(len(subslice_shape))):
        subslice_devices.append(device)
    devices = subslice_devices

  num_devices = len(devices)
  num_slices = 1 if getattr(config, "inference_benchmark_test", False) else num_slices
  num_devices_per_slice = num_devices // num_slices

  custom_mesh_name = getattr(config, "custom_mesh", "") or ""
  if custom_mesh_name in TORUS_MESH_PRESETS:
    if num_slices != 1:
      raise ValueError(f"custom_mesh={custom_mesh_name!r} requires a single-slice topology; got num_slices={num_slices}.")
    if (
        config.allow_split_physical_axes
        or getattr(config, "use_lineage", False)
        or config.optimize_mesh_for_tpu_v6e
        or config.mesh_ring_axis
    ):
      raise ValueError(
          f"custom_mesh={custom_mesh_name!r} is incompatible with allow_split_physical_axes, "
          "use_lineage, optimize_mesh_for_tpu_v6e, or mesh_ring_axis."
      )

  # Find possible unspecified parallelisms. The config derives these per-axis lists from
  # its `mesh_axes`, so they are the single source of truth for the mesh shape.
  ici_parallelism = config.ici_parallelism.copy()
  ici_parallelism = max_utils.fill_unspecified_mesh_axes(ici_parallelism, num_devices_per_slice, "ICI")

  if custom_mesh_name in TORUS_MESH_PRESETS:
    spec = TORUS_MESH_PRESETS[custom_mesh_name]
    mesh_axes = list(config.mesh_axes)
    mesh = build_device_array(devices, mesh_axes, ici_parallelism, spec)
    max_logging.log(f"Num_devices: {num_devices}, custom_mesh={custom_mesh_name}, shape {mesh.shape}")
    return mesh

  allow_split_physical_axes = config.allow_split_physical_axes if config.allow_split_physical_axes else False

  ring_axis = config.mesh_ring_axis
  if ring_axis and num_slices > 1:
    raise ValueError("mesh_ring_axis lays out the ICI mesh of one slice; it is not implemented for multi-slice.")

  if getattr(config, "use_lineage", False):
    dcn_parallelism = (
        max_utils.fill_unspecified_mesh_axes(config.dcn_parallelism.copy(), num_slices, "DCN") if num_slices > 1 else None
    )
    mesh = lineage_adapter.create_device_mesh(
        ici_parallelism,
        devices,
        dcn_parallelism=dcn_parallelism,
        allow_split_physical_axes=allow_split_physical_axes,
    )
  elif ring_axis:
    mesh = max_utils.create_ring_axis_device_mesh(ici_parallelism, config.mesh_axes, devices, ring_axis)
  elif getattr(config, "custom_mesh", "") == max_utils.TPU7X_TORUS_YX_ZCORE:
    from maxtext.m3.core import sharding as m3_sharding  # pylint: disable=import-outside-toplevel

    dcn_parallelism = (
        max_utils.fill_unspecified_mesh_axes(config.dcn_parallelism.copy(), num_slices, "DCN") if num_slices > 1 else None
    )
    mesh, torus_stats = m3_sharding.build_tpu7x_torus_device_mesh(ici_parallelism, dcn_parallelism, devices)
    max_logging.log(
        f"Built {max_utils.TPU7X_TORUS_YX_ZCORE} mesh: grid={torus_stats['grid']}, "
        f"rings={torus_stats['ring_shape']}, outer_max_hops={torus_stats['outer_max_hops']} "
        f"(diag_jumps={torus_stats['outer_diag_jumps']}), inner_max_hops={torus_stats['inner_max_hops']} "
        f"(diag_jumps={torus_stats['inner_diag_jumps']})"
    )
  elif num_slices > 1:
    dcn_parallelism = config.dcn_parallelism.copy()
    dcn_parallelism = max_utils.fill_unspecified_mesh_axes(dcn_parallelism, num_slices, "DCN")
    ep_size = getattr(config, "ici_expert_parallelism", 1)
    cp_size = getattr(config, "ici_context_parallelism", 1)
    used_multislice_cuboid = False
    # Per-slice EP cuboids for OLMoE3 only, so other models' multi-slice meshes are unchanged.
    if (
        config.decoder_block == DecoderBlockType.OLMOE3
        and devices[0].platform == "tpu"
        and num_devices_per_slice in (64, 128, 256, 512, 1024, 2048, 3072)
        and ep_size in (8, 16, 32, 64, 128, 256)
        and "expert" in config.mesh_axes
        and ici_parallelism[config.mesh_axes.index("expert")] == ep_size
        and all(x == 1 for x in ici_parallelism[config.mesh_axes.index("expert") + 1 :])
        and "data" in config.mesh_axes
        and dcn_parallelism[config.mesh_axes.index("data")] == num_slices
        and sum(1 for x in dcn_parallelism if x != 1) == 1
    ):
      # pylint: disable-next=g-import-not-at-top,import-outside-toplevel,protected-access
      from jax._src import mesh_utils as _src_mesh_utils

      by_slice = {}
      for d in devices:
        by_slice.setdefault(getattr(d, "slice_index", 0), []).append(d)
      if len(by_slice) == num_slices:
        slice_meshes = []
        for s_idx in sorted(by_slice):
          pm = _src_mesh_utils._get_physical_tpu_mesh(by_slice[s_idx])  # pylint: disable=protected-access
          sm_88z = tpu_8x8xz_expert_mesh(pm, ep_size, ici_parallelism, cp_size=cp_size)
          if sm_88z is not None:
            slice_meshes.append(sm_88z)
          elif pm.shape == (4, 4, 8) and ep_size == 128:
            sm = np.reshape(pm, ici_parallelism)
            slice_meshes.append(sm)
          elif pm.shape == (4, 4, 8) and ep_size == 64:
            sm = np.reshape(np.transpose(np.reshape(pm, (4, 4, 2, 4)), (2, 0, 1, 3)), ici_parallelism)
            slice_meshes.append(sm)
          elif pm.shape == (4, 4, 4, 2) and ep_size == 128:
            sm = np.reshape(pm, ici_parallelism)
            slice_meshes.append(sm)
          elif pm.shape == (4, 4, 4, 2) and ep_size == 64:
            sm = np.reshape(np.transpose(pm, (3, 0, 1, 2)), ici_parallelism)
            slice_meshes.append(sm)
          elif pm.shape == (4, 4, 4) and ep_size == 64:
            sm = np.reshape(pm, ici_parallelism)
            slice_meshes.append(sm)
        if len(slice_meshes) == num_slices:
          data_idx = config.mesh_axes.index("data")
          stacked = np.stack(slice_meshes, axis=data_idx)
          final_shape = [i * d for i, d in zip(ici_parallelism, dcn_parallelism)]
          mesh = np.reshape(stacked, final_shape)
          used_multislice_cuboid = True

    if not used_multislice_cuboid:
      if max_utils.is_valid_custom_mesh(ici_parallelism, config.custom_mesh):
        mesh = max_utils.create_custom_device_mesh(ici_parallelism, dcn_parallelism, devices, config.custom_mesh)
      else:
        mesh = mesh_utils.create_hybrid_device_mesh(
            ici_parallelism,
            dcn_parallelism,
            devices,
            allow_split_physical_axes=allow_split_physical_axes,
        )
  else:
    ep_size = getattr(config, "ici_expert_parallelism", 1)
    cp_size = getattr(config, "ici_context_parallelism", 1)
    used_cuboid_ep = False
    cp_right_before_ep = (
        cp_size == 1
        or (
            "context" in config.mesh_axes
            and "expert" in config.mesh_axes
            and ici_parallelism[config.mesh_axes.index("context")] == cp_size
            and all(
                x == 1
                for x in ici_parallelism[config.mesh_axes.index("context") + 1 : config.mesh_axes.index("expert")]
            )
        )
    )
    if (
        devices[0].platform == "tpu"
        and num_devices in (64, 128, 256, 512, 1024, 2048, 3072)
        and ep_size in (8, 16, 32, 64, 128, 256)
        and "expert" in config.mesh_axes
        and ici_parallelism[config.mesh_axes.index("expert")] == ep_size
        and all(x == 1 for x in ici_parallelism[config.mesh_axes.index("expert") + 1 :])
        and cp_right_before_ep
    ):
      # pylint: disable-next=g-import-not-at-top,import-outside-toplevel,protected-access
      from jax._src import mesh_utils as _src_mesh_utils

      physical_mesh = _src_mesh_utils._get_physical_tpu_mesh(devices)  # pylint: disable=protected-access
      mesh_8x8xz = tpu_8x8xz_expert_mesh(physical_mesh, ep_size, ici_parallelism, cp_size=cp_size)
      if mesh_8x8xz is not None:
        mesh = mesh_8x8xz
        used_cuboid_ep = True
      elif physical_mesh.shape == (4, 4, 8) and ep_size == 64:
        mesh = np.reshape(
            np.transpose(np.reshape(physical_mesh, (4, 4, 2, 4)), (2, 0, 1, 3)),
            ici_parallelism,
        )
        used_cuboid_ep = True
      elif physical_mesh.shape == (4, 4, 4, 2) and ep_size == 64:
        mesh = np.reshape(
            np.transpose(physical_mesh, (3, 0, 1, 2)),
            ici_parallelism,
        )
        used_cuboid_ep = True
      elif physical_mesh.shape == (4, 4, 4, 2) and ep_size == 128:
        mesh = np.reshape(physical_mesh, ici_parallelism)
        used_cuboid_ep = True
      elif physical_mesh.shape == (12, 16, 16) and ep_size in (64, 128, 256):
        # Partition v4-6144 (12x16x16 = 3072 chips) into contiguous 3D cuboids:
        #   EP=64  -> 48 x (4, 4, 4) cubes (3 x 4 x 4 grid of cubes)
        #   EP=128 -> 24 x (4, 8, 4) cuboids (3 x 2 x 4 grid of cuboids)
        #   EP=256 -> 12 x (4, 8, 8) cuboids (3 x 2 x 2 grid of cuboids)
        bx = 4
        by = 4 if ep_size == 64 else 8
        bz = 8 if ep_size == 256 else 4
        mesh = np.reshape(
            np.transpose(
                np.reshape(physical_mesh, (12 // bx, bx, 16 // by, by, 16 // bz, bz)),
                (0, 2, 4, 1, 3, 5),
            ),
            ici_parallelism,
        )
        used_cuboid_ep = True
    if not used_cuboid_ep:
      if allow_split_physical_axes:
        if max_utils.is_valid_custom_mesh(ici_parallelism, config.custom_mesh):
          mesh = mesh_utils.create_device_mesh(
              [16, 16],
              devices,
              contiguous_submeshes=False,
              allow_split_physical_axes=False,
          )
          mesh = max_utils.reshape_mesh_to_rings(mesh, config.custom_mesh)
          mesh = np.reshape(mesh, ici_parallelism)
        else:
          mesh = mesh_utils.create_device_mesh(
              ici_parallelism,
              devices,
              contiguous_submeshes=False,
              allow_split_physical_axes=allow_split_physical_axes,
          )
      else:
        mesh = mesh_utils.create_device_mesh(
            ici_parallelism,
            devices,
        )
    else:
      if custom_mesh_name:
        raise ValueError(
            f"Unknown or unsupported custom_mesh={custom_mesh_name!r} for single-slice topology with "
            "allow_split_physical_axes=False."
        )
      mesh = mesh_utils.create_device_mesh(
          ici_parallelism,
          devices,
      )
      if config.optimize_mesh_for_tpu_v6e:
        mesh = max_utils.optimize_mesh_for_tpu_v6e(mesh, devices)

  max_logging.log(f"Num_devices: {num_devices}, shape {mesh.shape}")

  return mesh


# Learning Rate Schedule
# -----------------------------------------------------------------------------


def reduce_moe_aux_losses(losses, reduction: str):
  """Combines the per-layer MoE auxiliary losses (a list of arrays) into one scalar.

  'mean' is MaxText's convention; 'sum' is OLMo-core's, where every router's weighted loss is attached to the
  graph on its own, so a model with L MoE layers trains with L times the balancing gradient at the same weight.
  """
  if reduction == "sum":
    return jnp.sum(jnp.concatenate(losses))
  if reduction == "mean":
    return jnp.mean(jnp.concatenate(losses))
  raise ValueError(f"moe_aux_loss_reduction must be 'mean' or 'sum', got {reduction!r}")


def wsds_stages(config):
  """``[(end step, peak LR multiplier)]`` of the stepped WSD-S schedule (``lr_schedule_type=wsds``).

  Stage k ends at Chinchilla multiple c_k = wsds_first_multiple * 2^k (1xC = wsds_chinchilla_tokens tokens) and peaks at
  learning_rate * c_k ** -wsds_lr_exponent (wsds_stepped; else at learning_rate; exponent 0.5 is OLMo-core's
  1/sqrt(c)): the LR-vs-duration rule of OLMo-core's
  WSDSChinchillaRunConfigurator (stepped_schedule), so only learning_rate (optimal at 1xC) is tuned. The last stage ends
  at learning_rate_schedule_steps and takes its own end multiple (the doubling's, when it ends on one).
  """
  tokens_per_step = config.global_batch_size_to_train_on * config.max_target_length
  c_steps = config.wsds_chinchilla_tokens / tokens_per_step
  total = config.learning_rate_schedule_steps
  stages, multiple = [], config.wsds_first_multiple
  while True:
    end = int(round(multiple * c_steps))
    if end >= total:
      # A run that ends on a doubling (e.g. a 1xC tuning run) keeps its exact multiple, as the longer run's stage does.
      stages.append((total, multiple if end == total else total / c_steps))
      break
    stages.append((end, multiple))
    multiple *= 2
  exponent = getattr(config, "wsds_lr_exponent", 0.5)
  return [(end, c**-exponent if config.wsds_stepped else 1.0) for end, c in stages]


def wsds_decay_windows(config):
  """``[(fork step, end step)]`` of each WSDS stage's decay: it covers steps fork..end-1, wsds_decay_steps_fraction of
  the stage. A decay branch (wsds_decay_stage) resumes from the trunk's checkpoint at label fork - 1."""
  windows, start = [], 0
  for end, _ in wsds_stages(config):
    windows.append((end - int(round(config.wsds_decay_steps_fraction * (end - start))), end))
    start = end
  return windows


def create_learning_rate_schedule(config):
  """Creates a learning rate schedule with warmup and decay.

  Supports two schedule types:
  - Cosine: Inspired by Llama2's learning rate schedule, see https://arxiv.org/pdf/2307.09288.pdf section 2.2
  - WSD (Warmup-Stable-Decay): Maintains constant learning rate for most of training before final decay
  - WSDS (WSD-Simplified, stepped): stages ending at Chinchilla doublings (`wsds_stages`), each at its own peak and ending
    in a linear decay over wsds_decay_steps_fraction of the stage to [peak * learning_rate_final_fraction]; the warmup
    is inside the first stage

  Schedule structure:
  1) Linear warmup from 0 to [learning_rate] over steps 0 to [learning_rate_schedule_steps * warmup_steps_fraction]
  2) Decay from [learning_rate] to a final value until learning_rate_schedule_steps
     - Cosine: decays to [learning_rate * learning_rate_final_fraction]
     - WSD: maintains [learning_rate] for a stable phase, then decays to [learning_rate * learning_rate_final_fraction]
       using either linear or cosine decay based on wsd_decay_style
  3) Constant learning rate of 0 from learning_rate_schedule_steps to steps.
  The zero learning rate section can be used to more accurately measure the fully trained model's performance.
  """

  def make_cos_schedule(init_lr, final_lr, len_steps):
    def schedule(step):
      pct = step / (len_steps - 1) if len_steps > 1 else 1.0
      a = 0.5 * (jnp.cos(jnp.pi * pct) + 1)
      lr = init_lr * a + final_lr * (1 - a)
      return lr

    return schedule

  lr = config.learning_rate
  final_lr = lr * config.learning_rate_final_fraction
  warmup_steps = int(config.learning_rate_schedule_steps * config.warmup_steps_fraction)
  constant_zero_steps = config.steps - config.learning_rate_schedule_steps

  pieces = []
  boundaries = []
  stages = wsds_stages(config) if config.lr_schedule_type == types.LearningRateScheduleType.WSDS else None
  warmup_peak = lr * stages[0][1] if stages else lr

  # With an offset, step i trains at lr * (i + offset) / warmup_steps, so the first step is not wasted at zero and the
  # schedule reaches lr at step warmup_steps - offset, as a trainer that counts steps from one does (OLMo-core).
  offset = min(getattr(config, "warmup_step_offset", 0), warmup_steps)
  warmup_steps -= offset
  if warmup_steps > 0:
    warmup_schedule = optax.linear_schedule(
        init_value=warmup_peak * offset / (warmup_steps + offset), end_value=warmup_peak, transition_steps=warmup_steps
    )
    pieces.append(warmup_schedule)
    boundaries.append(warmup_steps)

  if config.lr_schedule_type == types.LearningRateScheduleType.COSINE:
    cos_steps = config.learning_rate_schedule_steps - warmup_steps
    if cos_steps > 0:
      cos_schedule = make_cos_schedule(lr, final_lr, cos_steps)
      pieces.append(cos_schedule)
      boundaries.append(warmup_steps + cos_steps)

  elif stages:  # WSDS
    # WSD-S decays every stage in the run; the WSD trunk (wsds_in_run_decays=False) none; its decay branch
    # (wsds_decay_stage=k) only stage k, and ends there.
    branch = getattr(config, "wsds_decay_stage", -1)
    if branch >= 0:
      if branch >= len(stages):
        raise ValueError(f"wsds_decay_stage={branch}, but the schedule has {len(stages)} stages.")
      if config.steps != stages[branch][0]:
        raise ValueError(f"wsds_decay_stage={branch}: steps ({config.steps}) must be its end ({stages[branch][0]}).")
    in_run = getattr(config, "wsds_in_run_decays", True) and branch < 0
    windows = wsds_decay_windows(config)
    start = 0
    for i, (end, multiplier) in enumerate(stages):
      peak = lr * multiplier
      decay_steps = end - windows[i][0] if (in_run or i == branch) else 0
      stable_start = max(warmup_steps, 0) if i == 0 else start
      stable_steps = end - decay_steps - stable_start
      if stable_steps < 0:
        raise ValueError(
            f"WSDS stage {i} (steps {start}..{end}): warmup and its decay ({decay_steps} steps) don't fit in it."
        )
      if stable_steps > 0:
        pieces.append(optax.constant_schedule(peak))
        boundaries.append(stable_start + stable_steps)
      if decay_steps > 0:
        # As OLMo-core's WSDS: the stage's t-th decay step trains at peak + (floor - peak) * t / decay_steps.
        pieces.append(optax.linear_schedule(peak, peak * config.learning_rate_final_fraction, decay_steps))
        boundaries.append(end)
      start = end
      if i == branch:
        break
    mode = f"decay branch of stage {branch}" if branch >= 0 else ("WSD-S" if in_run else "WSD trunk, no decays")
    max_logging.log(
        f"WSDS stages ({mode}; end step, peak LR, fork): "
        + ", ".join(f"({end}, {lr * m:.4g}, {fork})" for (end, m), (fork, _) in zip(stages, windows))
    )

  else:  # WSD
    decay_steps = int(config.learning_rate_schedule_steps * config.wsd_decay_steps_fraction)
    stable_steps = config.learning_rate_schedule_steps - (warmup_steps + offset) - decay_steps
    if decay_steps > 0:
      decay_steps += offset

    if stable_steps > 0:
      stable_schedule = optax.constant_schedule(lr)
      pieces.append(stable_schedule)
      boundaries.append(warmup_steps + stable_steps)
    if decay_steps > 0:
      # Create decay schedule based on wsd_decay_style
      if config.wsd_decay_style == types.WsdDecayStyle.LINEAR:
        decay_schedule = optax.linear_schedule(init_value=lr, end_value=final_lr, transition_steps=decay_steps - 1)
      else:  # COSINE
        decay_schedule = make_cos_schedule(lr, final_lr, decay_steps)
      pieces.append(decay_schedule)
      boundaries.append(warmup_steps + stable_steps + decay_steps)

  if constant_zero_steps > 0:
    tail_lr = final_lr if getattr(config, "olmo_hold_final_lr", False) else 0.0
    constant_schedule = optax.constant_schedule(tail_lr)
    pieces.append(constant_schedule)
    boundaries.append(config.learning_rate_schedule_steps)

  return optax.join_schedules(pieces, boundaries)


def print_shardings_params(params, params_sharding, mesh, logical_annotations=None):
  """
  Print state shardings comparing Logical Definition vs Physical Result.
  """
  if not isinstance(params, nnx.State):
    if not hasattr(params, "params"):
      params = {"params": params}
    if not hasattr(params_sharding, "params"):
      params_sharding = {"params": params_sharding}
    if logical_annotations and not hasattr(logical_annotations, "params"):
      logical_annotations = {"params": logical_annotations}

  leaves_params, _ = jax.tree_util.tree_flatten_with_path(params)
  leaves_sharding, _ = jax.tree_util.tree_flatten_with_path(params_sharding)

  if logical_annotations is not None:
    leaves_logical, _ = jax.tree_util.tree_flatten_with_path(logical_annotations)
    for (path, leaf_val), (_, leaf_sharding), (_, leaf_logical_val) in zip(
        leaves_params, leaves_sharding, leaves_logical
    ):
      path_str = "/".join(str(p.key if hasattr(p, "key") else p.name) for p in path)
      shape = jax.typeof(leaf_val)
      pspec = sharding.remove_size_one_mesh_axis(leaf_sharding.spec, mesh)
      pspec_str = str(tuple(pspec))
      logical_str = str(leaf_logical_val)

      message = (
          f" {path_str}\n" f"    Shape:     {shape}\n" f"    Logical:   {logical_str}\n" f"    Physical:  {pspec_str}"
      )
      max_logging.info(message)
  else:
    for (path, leaf_val), (_, leaf_sharding) in zip(leaves_params, leaves_sharding):
      path_str = "/".join(str(p.key if hasattr(p, "key") else p.name) for p in path)
      shape = jax.typeof(leaf_val)
      pspec = sharding.remove_size_one_mesh_axis(leaf_sharding.spec, mesh)
      pspec_str = str(tuple(pspec))

      message = f" {path_str}\n" f"    Shape:     {shape}\n" f"    Physical:  {pspec_str}"
      max_logging.info(message)

  print(flush=True)


def maybe_dump_jaxpr(config, p_train_step, train_step_inputs):
  """Dump jaxpr to local then upload to GCS."""
  if not config.dump_jaxpr:
    return
  max_logging.log("Tracing train_step to jaxpr...")

  # Trace the underlying un-jitted function via __wrapped__ to avoid heavy remote
  # compilation/gRPC round-trips to the Pathways controller.
  unwrapped_step = getattr(p_train_step, "__wrapped__", p_train_step)

  def to_abstract(x):
    if hasattr(x, "shape") and hasattr(x, "dtype"):
      return jax.ShapeDtypeStruct(shape=x.shape, dtype=x.dtype)
    return x

  # Convert all input arguments recursively to purely local abstract ShapeDtypeStruct objects
  # to completely bypass remote Array objects and proxy tracing overhead.
  abstract_inputs = jax.tree.map(to_abstract, train_step_inputs)
  p_train_jaxpr = jax.make_jaxpr(unwrapped_step)(*abstract_inputs)  # pyrefly: ignore[no-matching-overload]

  local_filename = "train_step.jaxpr"
  local_path = os.path.join(config.dump_jaxpr_local_dir, local_filename)

  os.makedirs(config.dump_jaxpr_local_dir, exist_ok=True)

  # pylint: disable=unspecified-encoding
  with open(local_path, "w") as f:
    f.write(str(p_train_jaxpr))

  max_logging.log(f"Jaxpr dumped locally to {local_path}")

  if config.dump_jaxpr_gcs_dir:
    gcs_utils.upload_dump(
        config.dump_jaxpr_local_dir,
        config.dump_jaxpr_gcs_dir,
        module_name=local_filename,
        delete_local_after=config.dump_jaxpr_delete_local_after,  # Keeping local for debugging
        all_host_upload=False,  # Only upload from lead host (Host 0)
    )


def get_mesh_from_config(
    config: pyconfig.HyperParameters,
    devices: Sequence[jax.Device] | None = None,
) -> Mesh:
  """
  Geh mesh from the configuration.

  Args:
    config: the configuration
    devices: the devices

  Returns:
    the device mesh
  """
  devices_array = create_device_mesh(config, devices)

  if config.shard_mode == ShardMode.EXPLICIT:
    axis_types = tuple([AxisType.Explicit] * len(config.mesh_axes))
  else:
    axis_types = tuple([AxisType.Auto] * len(config.mesh_axes))

  return Mesh(devices_array, config.mesh_axes, axis_types=axis_types)


def prepare_kv_caches_for_scan(kv_caches, scan_length, block_len, stack=False):
  """Groups the flat list of KV caches into block-sized tuples and optionally stacks them."""
  if kv_caches is None:
    return None

  if not isinstance(kv_caches, list):
    raise TypeError(f"kv_caches must be a list, got {type(kv_caches)}")

  grouped = [tuple(kv_caches[i * block_len : (i + 1) * block_len]) for i in range(scan_length)]

  if stack:
    # Stack the list of tuples into a tuple of stacked PyTrees along a new leading axis
    return jax.tree_util.tree_map(lambda *args: jnp.stack(args, axis=0), *grouped)
  else:
    return grouped


def update_kv_caches_after_scan(kv_caches, returned_kv_cache, scan_length, block_len, stacked=False):
  """Updates the original flat list of KV caches from the scanned outputs."""
  if kv_caches is None or returned_kv_cache is None:
    return

  if not isinstance(kv_caches, list):
    raise TypeError(f"kv_caches must be a list, got {type(kv_caches)}")

  if stacked:
    # Unstack the returned tuple of stacked PyTrees back into a list of tuples
    unstacked = [jax.tree_util.tree_map(lambda x, i=i: x[i], returned_kv_cache) for i in range(scan_length)]
    for i in range(scan_length):
      start_idx = i * block_len
      for offset, updated_item in enumerate(unstacked[i]):
        kv_caches[start_idx + offset] = updated_item
  else:
    # returned_kv_cache is already a list of tuples
    for i in range(scan_length):
      start_idx = i * block_len
      for offset, updated_item in enumerate(returned_kv_cache[i]):
        kv_caches[start_idx + offset] = updated_item
