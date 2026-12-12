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

# pylint: disable=g-bad-todo, abstract-method, consider-using-with
"""Training loop and Decoding of the model."""

# Calling jax.device_count here prevents a "TPU platform already registered" error.
# See github.com/google/maxtext/issues/20 for more

from typing import Any, Sequence, TypedDict
import datetime
import functools
import gc
import os
import time

from absl import app

import numpy as np

import pathwaysutils  # pylint: disable=unused-import

# Triton (used by te_mhc) segfaults when its native library is loaded after TensorFlow's, so load
# it first when it is installed.
try:
  import triton  # pylint: disable=unused-import
except ImportError:
  pass

try:
  import tensorflow as tf

  _TF_AVAILABLE = True
except ImportError:
  _TF_AVAILABLE = False

import jax
import jax.numpy as jnp
from jax.experimental import multihost_utils
from jax.sharding import NamedSharding

from flax import nnx, traverse_util
from flax.core.spmd import logical_axis_rules
from flax.nnx import variablelib

from maxtext.configs import pyconfig
from maxtext.configs.types import TeCommGemmOverlapPolicy
from maxtext.diffusion.block_diffusion import target_alignment as block_diffusion_target_alignment
from maxtext.utils.globals import EPS
from maxtext.utils import elastic_utils

# Placeholder: internal

# pylint: disable=too-many-positional-arguments
from maxtext.layers.multi_token_prediction import calculate_mtp_acceptance_rate, calculate_mtp_loss, mtp_acceptance, mtp_losses
from maxtext.layers.attention_mla import indexer_losses
from maxtext.layers import moe
from maxtext.common import checkpointing, profiler
from maxtext.common import snapshotting
from maxtext.common.goodput import (
    GoodputEvent,
    RECORD_JOB_END_TIME,
    RECORD_JOB_START_TIME,
    create_goodput_recorder,
    maybe_monitor_goodput,
    maybe_record_goodput,
    record_goodput,
)
from maxtext.common.gcloud_stub import vertex_tensorboard_modules
from maxtext.common import metric_logger
from maxtext.common.metric_logger import record_activation_metrics
from maxtext.experimental.lineage import lineage_adapter
from maxtext.input_pipeline import multihost_dataloading
from maxtext.trainers.diloco import threaded_diloco
from maxtext.utils import exceptions
from maxtext.utils import gcs_utils
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import qk_clip_utils
from maxtext.utils import sharding
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import train_utils
from maxtext.utils import mllog_utils
from maxtext.utils import gpu_collective_overlap_pass
from maxtext.m3.core.interfaces import CausalLM
from maxtext.m3.infra import offload as m3_offload
from maxtext.utils.gradient_accumulation import gradient_accumulation_loss_and_grad
from maxtext.utils.vocabulary_tiling import vocab_tiling_nnx_loss


class EncoderKwargs(TypedDict, total=False):
  """Multimodal encoder arguments forwarded to the model."""

  encoder_images: Any
  encoder_image_masks: Any
  encoder_image_grids: Any
  encoder_image_position_ids: Any
  encoder_videos: Any
  encoder_video_masks: Any
  encoder_video_grid_thw: Any
  encoder_audios: Any


VertexTensorboardManager, _vertex_tb_is_stub = vertex_tensorboard_modules()


def get_first_step(model, state):
  del model  # NNX-only; kept for call-site signature parity
  return train_utils.get_first_step_from_state(state)


def _one_hot_targets(targets, config, mesh):
  """Expand integer targets into the one-hot matrix cross entropy multiplies with the logits."""
  if (
      bool(getattr(config, "use_m3_model", False))
      and getattr(config, "shard_mode", None) in (sharding.ShardMode.EXPLICIT, sharding.ShardMode.EXPLICIT.value)
      and mesh is not None
  ):
    return sharding.vocab_parallel_one_hot(
        targets,
        config.vocab_size,
        mesh,
        ("activation_embed_and_logits_batch", "activation_length", "activation_vocab"),
        sharding.ShardMode.EXPLICIT,
    )
  if not getattr(config, "lm_head_fsdp_as_vocab_tp", False):
    return jax.nn.one_hot(targets, config.vocab_size)
  # A vocab-parallel head leaves the logits sharded on vocab rather than on batch, so the
  # one-hot matrix has to be built in that layout too -- see sharding.vocab_parallel_one_hot.
  return sharding.vocab_parallel_one_hot(
      targets,
      config.vocab_size,
      mesh,
      sharding.lm_head_logical_axes(vocab_parallel=True)[2],
      config.shard_mode,
  )


# -----------------------------------------------------------------------------
# Top-level Functions
# -----------------------------------------------------------------------------


def loss_fn(model, config, data, dropout_rng, params, sparsity_state=None, is_train=True):
  """loss_fn for both train and eval.

  Args:
    model: An NNX model.
    config: Config of parameters
    data: Batch of data to apply to the model
    dropout_rng: Unused for NNX (kept for signature parity).
    params: Unused for NNX; params are part of the model.
    is_train: True for train_step and False for eval_step

  Returns:
    loss: average loss
    aux: a dictionary including intermediate_outputs, xent_sum, and total_weights
  """
  del dropout_rng, params, sparsity_state  # unused for NNX (kept for signature parity)
  is_block_diffusion = getattr(config, "training_objective", "causal_lm") == "block_diffusion"
  attention_type = getattr(config, "attention_type", "global")
  if attention_type == "block_diffusion" and not is_block_diffusion:
    raise ValueError(
        "Block-diffusion attention requires target-aligned block-diffusion losses; "
        "causal next-token labels would leak within a bidirectional block."
    )
  if attention_type == "full":
    raise ValueError(
        "attention_type='full' is bidirectional (non-causal) full attention; "
        "causal next-token labels would leak in pre-training loss_fn. "
        "Use attention_type='global' for global causal attention."
    )
  if is_block_diffusion:
    required_masks = {"corruption_mask", "targets_loss_mask"}
    missing_masks = required_masks - data.keys()
    if missing_masks:
      raise ValueError(f"Block-diffusion loss requires explicit batch masks; missing {sorted(missing_masks)}")
    target_shape = data["targets"].shape
    for mask_name in required_masks:
      if data[mask_name].shape != target_shape:
        raise ValueError(f"{mask_name} must match targets shape; got {data[mask_name].shape} and {target_shape}")

  # decimate proportion of data when per_device_batch_size<1
  if is_train:
    for k, v in data.items():
      data[k] = v[: config.micro_batch_size_to_train_on, :]
  else:
    for k, v in data.items():
      data[k] = v[: config.micro_batch_size_to_eval_on, :]
  if lineage_adapter.is_native(config):
    return lineage_adapter.loss_and_aux(model, config, data, is_train=is_train)
  # Only forward the kwarg when router replay is actually in use, so models
  # and adapters whose __call__ predates the feature keep working.
  forced_routing_kwargs = (
      {"forced_routed_experts": data["forced_routed_experts"]} if "forced_routed_experts" in data else {}
  )

  if is_block_diffusion:
    targets_loss_mask = (data["targets_loss_mask"] != 0) & (data["targets_segmentation"] != 0)
    target_positions = data.get("targets_position", data["inputs_position"])
  else:
    targets_loss_mask = None
    target_positions = None
  # A multimodal model may receive a text-only batch while retaining its vision
  # parameters in the model and checkpoints. Only pass image inputs when present.
  encoder_images = data.get("images") if config.use_multimodal else None
  encoder_image_masks = data.get("image_masks") if config.use_multimodal else None
  is_video = "video_grid_thw" in data
  encoder_kwargs: EncoderKwargs
  if is_video:
    encoder_kwargs = {
        "encoder_videos": encoder_images,
        "encoder_video_masks": encoder_image_masks,
        "encoder_video_grid_thw": data.get("video_grid_thw"),
    }
  else:
    encoder_kwargs = {
        "encoder_images": encoder_images,
        "encoder_image_masks": encoder_image_masks,
    }
    if config.use_multimodal and data.get("image_grids") is not None:
      encoder_kwargs["encoder_image_grids"] = data["image_grids"]
    # Only Gemma 4 takes image positions, so they are passed only when the batch has them.
    if config.use_multimodal and "image_position_ids" in data:
      encoder_kwargs["encoder_image_position_ids"] = data["image_position_ids"]
  # Audio SFT batches carry static-shape mel features under "audios" (see `grain_data_processing`).
  if "audios" in data and config.use_audio:
    encoder_kwargs["encoder_audios"] = data["audios"]
  is_dense_warmup = config.use_indexer and config.indexer_loss_scaling_factor > 0.0 and not config.indexer_sparse_training
  m3_kernels_mod = None
  use_m3_tokamax_ce = False
  if (
      bool(getattr(config, "use_m3_model", False))
      and not is_block_diffusion
      and not (is_dense_warmup and is_train)
      and not (not is_train and config.mtp_eval_target_module > 0)
      and config.num_vocab_tiling <= 1
  ):
    from maxtext.m3.core import kernels as m3_kernels_mod  # pylint: disable=import-outside-toplevel

    use_m3_tokamax_ce = m3_kernels_mod.model_supports_tokamax_linear_ce(
        model, config, require_defer_lm_head=True, mesh=getattr(model, "mesh", None)
    )
  # Flax NNX model: forward pass, then pop Intermediates sown during it.
  # TODO(m3): Remove this CausalLM bridge once use_m3_model=true migrates off legacy `train.py`
  # onto the m3 training engine (`M3Trainer` / `PreTrainingEngine`).
  if isinstance(model, CausalLM):
    if forced_routing_kwargs:
      raise NotImplementedError(f"forced_routed_experts is not supported by CausalLM model {type(model).__name__}.")
    if "audios" in data and config.use_audio:
      raise NotImplementedError(f"encoder_audios is not supported by CausalLM model {type(model).__name__}.")
    if config.use_multimodal and not is_video and data.get("image_grids") is not None:
      raise NotImplementedError(f"encoder_image_grids is not supported by CausalLM model {type(model).__name__}.")
    if config.use_multimodal and not is_video and "image_position_ids" in data:
      raise NotImplementedError(f"encoder_image_position_ids is not supported by CausalLM model {type(model).__name__}.")
    extras: dict[str, jax.Array] = {}
    if config.use_multimodal:
      if encoder_images is not None:
        extras["images"] = encoder_images
      if encoder_image_masks is not None:
        extras["image_masks"] = encoder_image_masks
      if is_video and data.get("video_grid_thw") is not None:
        extras["video_grid_thw"] = data["video_grid_thw"]
    m3_out = model(
        data["inputs"],
        data["inputs_position"],
        data["inputs_segmentation"],
        targets=data["targets"] if is_train else None,
        weights=(data["targets_segmentation"] != 0).astype(jnp.float32) if is_train else None,
        extras=extras or None,
        return_logits=config.num_vocab_tiling <= 1 and not use_m3_tokamax_ce and not (is_dense_warmup and is_train),
        deterministic=not (config.enable_dropout and is_train),
    )
    logits = m3_out.logits
  else:
    defer_lm_head_kwargs = {"defer_lm_head_to_loss": True} if use_m3_tokamax_ce else {}
    m3_out = None
    logits = model(
        decoder_input_tokens=data["inputs"],
        decoder_positions=data["inputs_position"],
        decoder_segment_ids=data["inputs_segmentation"],
        **encoder_kwargs,
        enable_dropout=config.enable_dropout if is_train else False,
        decoder_target_tokens=data["targets"],
        decoder_target_mask=data["targets_segmentation"],
        **forced_routing_kwargs,
        **defer_lm_head_kwargs,
    )
  # mtp_losses, mtp_acceptance, and indexer_losses subclass nnx.Intermediate,
  # and nnx type filters match subclasses. Pop them before the generic
  # Intermediate pop below so they are harvested under their own collections.
  mtp_losses_state, mtp_acceptance_state = None, None
  if config.mtp_num_layers > 0:
    mtp_losses_state = nnx.pop(model, mtp_losses)
    mtp_acceptance_state = nnx.pop(model, mtp_acceptance)

  indexer_losses_state = None
  if config.use_indexer:
    indexer_losses_state = nnx.pop(model, indexer_losses)

  intermediates = nnx.pop(model, nnx.Intermediate)
  intermediate_outputs = intermediates.to_pure_dict()
  # defer_small_all_reduces: the MoE layers emitted local partial expert counts; reduce the stacked arrays here, once,
  # after the layer loop (a no-op when the flag is off).
  intermediate_outputs = moe.finalize_deferred_intermediates(intermediate_outputs, config)

  # Store them under the collection name so calculate_mtp_loss and
  # calculate_mtp_acceptance_rate find them at the path they expect.
  if mtp_losses_state is not None and mtp_acceptance_state is not None:
    intermediate_outputs["mtp_losses"] = mtp_losses_state.to_pure_dict()
    intermediate_outputs["mtp_acceptance"] = mtp_acceptance_state.to_pure_dict()

  if indexer_losses_state is not None:
    intermediate_outputs["indexer_losses"] = indexer_losses_state.to_pure_dict()

  if is_dense_warmup and is_train:
    # In Dense Warm-up stage, we skip main model loss calculation for efficiency.
    # The main model parameters are frozen and only the indexer is trained via KL divergence.
    # Gated on indexer_loss_scaling_factor > 0 like the logits skip in nnx_decoders.py; otherwise
    # there is no indexer loss either and the total objective would be zero.
    xent_sum = 0.0
    total_z_loss = 0.0
  elif config.num_vocab_tiling > 1:
    if m3_out is not None:
      hidden_states = m3_out.hidden_states
    else:
      hidden_state_key = ("decoder", "hidden_states")
      hidden_states = maxtext_utils.get_nested_value(intermediate_outputs, hidden_state_key)[0]
    xent_sum, total_z_loss = vocab_tiling_nnx_loss(model, hidden_states, data, config, is_train)
  elif use_m3_tokamax_ce and m3_kernels_mod is not None:
    ce_hidden_states = m3_out.hidden_states if m3_out is not None else logits
    assert ce_hidden_states is not None
    xent_sum = m3_kernels_mod.linear_cross_entropy(
        ce_hidden_states,
        data["targets"],
        model.lm_head.kernel[...],
        mask=(data["targets_segmentation"] != 0),
        sharding=getattr(model, "sharding", None),
        mesh=getattr(model, "mesh", None),
        reduction="sum",
    )
    total_z_loss = jnp.array(0.0, dtype=jnp.float32)
  else:
    assert logits is not None
    if is_block_diffusion:
      logits = block_diffusion_target_alignment.align_logits_to_targets(
          logits,
          config.block_diffusion_logit_alignment,
          target_positions,
          data["targets_segmentation"] != 0,
      )
    one_hot_targets = _one_hot_targets(data["targets"], config, model.mesh)
    xent, z_loss = max_utils.cross_entropy_with_logits(
        logits,
        one_hot_targets,
        z_loss=config.z_loss_multiplier,
        residual_dtype=jnp.dtype(config.dtype) if config.ce_bf16_logits_residual else None,
    )

    xent = sharding.maybe_shard_with_logical(
        xent,
        ("activation_embed_and_logits_batch", "activation_length"),
        model.mesh,
        config.shard_mode,
        debug_sharding=config.debug_sharding,
    )
    z_loss = sharding.maybe_shard_with_logical(
        z_loss,
        ("activation_embed_and_logits_batch", "activation_length"),
        model.mesh,
        config.shard_mode,
        debug_sharding=config.debug_sharding,
    )

    is_explicit = config.shard_mode in (sharding.ShardMode.EXPLICIT, sharding.ShardMode.EXPLICIT.value)
    if is_explicit and model.mesh is not None:
      loss_mask = sharding.maybe_shard_with_logical(
          targets_loss_mask if is_block_diffusion else (data["targets_segmentation"] != 0),
          ("activation_embed_and_logits_batch", "activation_length"),
          model.mesh,
          sharding.ShardMode.EXPLICIT,
          debug_sharding=config.debug_sharding,
      )
      xent = xent * loss_mask
      z_loss = z_loss * loss_mask
    elif is_block_diffusion:
      xent = xent * targets_loss_mask
      z_loss = z_loss * targets_loss_mask
    else:
      xent = xent * (data["targets_segmentation"] != 0)
      z_loss = z_loss * (data["targets_segmentation"] != 0)

    xent_sum = jnp.sum(xent)
    total_z_loss = jnp.sum(z_loss)

  if is_block_diffusion:
    assert targets_loss_mask is not None
    total_weights = jnp.sum(targets_loss_mask)
  else:
    total_weights = jnp.sum(data["targets_segmentation"] != 0)
  # If gradient accumulation is enabled, we don't need to divide xent_sum
  # by total_weights and then multiply the computed gradient by total_weights,
  # since it's equivalent to computing the gradient from xent_sum.
  # This simplification reduces the number of operations and makes it easier
  # for XLA to move all-reduce out of the gradient accumulation loop when use
  # Zero1+GA to reduce communication overhead.
  # EPS was used to avoid division by zero, but it's not needed when gradient
  # accumulation is enabled since there's no division.
  manual_gradient_accumulation = config.gradient_accumulation_steps > 1 and not config.use_tunix_gradient_accumulation
  if manual_gradient_accumulation:
    loss = xent_sum
  else:
    # When using Tunix gradient accumulation, we revert to standard normalization.
    # Unlike the manual accumulation path above, Tunix (via optax.MultiSteps) expects
    # a normalized loss for each step. It handles the accumulation state
    # updates and scaling internally.
    loss = xent_sum / (total_weights + EPS)

  # We keep z-loss normalized by total_weights.
  total_z_loss = total_z_loss / (total_weights + EPS)

  # The auxiliary losses below (MTP, indexer, MoE load balance) are already
  # normalized means. Under manual gradient accumulation the objective is the
  # unnormalized xent_sum and the accumulated gradient is divided by the token
  # count of the whole global batch, so each auxiliary term is scaled by this
  # microbatch's token count to keep its gradient weight at 1/GA per microbatch
  # (exactly so when microbatches carry equal token counts). The aux values
  # themselves are returned unscaled for logging, and eval_step's loss is left
  # as before.
  def _add_aux_loss(total, aux_loss):
    if manual_gradient_accumulation and is_train:
      return total + aux_loss * jnp.asarray(total_weights, jnp.float32)
    return total + aux_loss

  mtp_loss = 0.0
  indexer_loss = 0.0
  moe_lb_loss = 0.0
  if m3_out is not None:
    if m3_out.aux_loss is not None:
      loss = _add_aux_loss(loss, m3_out.aux_loss)
    if "mtp_loss" in m3_out.aux_metrics:
      mtp_loss = m3_out.aux_metrics["mtp_loss"]
    if "moe_lb_loss" in m3_out.aux_metrics:
      moe_lb_loss = m3_out.aux_metrics["moe_lb_loss"]
    if "indexer_loss" in m3_out.aux_metrics:
      indexer_loss = m3_out.aux_metrics["indexer_loss"]
  else:
    # Calculate and Add MTP Loss
    if config.mtp_num_layers > 0 and is_train:
      mtp_loss = calculate_mtp_loss(intermediate_outputs, config)
      loss = _add_aux_loss(loss, mtp_loss)

    # Calculate and add auxiliary Indexer loss
    if config.use_indexer and config.indexer_loss_scaling_factor > 0.0:
      # Recursively collect per-layer indexer losses across all scanned transformer layers.
      indexer_losses_list = maxtext_utils.collect_intermediates_by_suffix(intermediate_outputs, "indexer_loss")
      if indexer_losses_list:
        indexer_loss = jnp.mean(jnp.concatenate([jnp.atleast_1d(x) for x in indexer_losses_list]))
        # Injects loss into scalar objective to drive backward gradients for indexer weights.
        loss = _add_aux_loss(loss, indexer_loss)
      else:
        max_logging.debug("No Indexer loss found. Defaulting to 0.0.")

    # get MoE load balance loss
    if config.num_experts > 1:
      moe_lb_losses = maxtext_utils.collect_intermediates_by_suffix(intermediate_outputs, "moe_lb_loss")
      if moe_lb_losses:
        lb_losses = jnp.concatenate(moe_lb_losses)
        # Megatron-LM (MoEAuxLossAutoScaler) adds every MoE layer's aux loss to the objective, so routers
        # that use its seq_aux_loss sum over layers (decoder + MTP); other routers keep the average.
        moe_lb_loss = jnp.sum(lb_losses) if moe.uses_megatron_seq_aux_loss(config) else jnp.mean(lb_losses)
        loss = _add_aux_loss(loss, moe_lb_loss)
      else:
        max_logging.debug("\nNo MoE load balance loss found. Defaulting to 0.0.")

  # get MoE routed bias term updates
  moe_bias_updates = None
  mtp_moe_bias_updates = None
  if config.routed_bias and config.routed_bias_update_rate > 0.0:
    # NNX intermediates are model-rooted (no "intermediates" prefix),
    # so match by suffix instead. Unlike collect_intermediates_by_suffix
    # we must not ravel: the decoder update is a 2-D matrix that's
    # transposed and MTP update is 1-D matrix.
    for path, val in jax.tree_util.tree_leaves_with_path(intermediate_outputs):
      keys = tuple(k.key for k in path if hasattr(k, "key"))
      if not keys or keys[-1] != "moe_bias_updates":
        continue
      if "decoder" in keys:
        moe_bias_updates = (val,)
      elif "mtp_block" in keys:
        if mtp_moe_bias_updates is None:
          mtp_moe_bias_updates = []
        mtp_moe_bias_updates.append(val)

  # Add the model's primary output to the intermediates dict so it can be used
  # by the acceptance rate calculation in eval_step.
  if not is_train and config.mtp_eval_target_module > 0:
    intermediate_outputs["logits"] = logits

  aux = {
      "intermediate_outputs": intermediate_outputs,
      "xent_sum": xent_sum,
      "z_loss": total_z_loss,
      "total_weights": total_weights,
      "moe_lb_loss": moe_lb_loss,
      "indexer_loss": indexer_loss,
      "moe_bias_updates": moe_bias_updates,
      "mtp_moe_bias_updates": mtp_moe_bias_updates,
      "mtp_loss": mtp_loss,
      "batch_stats": (intermediate_outputs.get("batch_stats", None) if hasattr(intermediate_outputs, "get") else None),
  }
  if m3_out is not None:
    # Carry the weighted `aux_loss` explicitly so `gradient_accumulation_loss_and_grad` and
    # `MaxTextTrainingEngine._normalize_loss_output` do not sum unweighted `aux_metrics` with weight 1.0.
    aux["aux_loss"] = m3_out.aux_loss if m3_out.aux_loss is not None else jnp.array(0.0, dtype=jnp.float32)
  te_moe_block = getattr(config, "te_moe_block", False)
  if te_moe_block:
    overflow_values = maxtext_utils.collect_intermediates_by_suffix(intermediate_outputs, "te_moe_capacity_overflow")
    total_recv_values = maxtext_utils.collect_intermediates_by_suffix(intermediate_outputs, "te_moe_total_recv_tokens")
    capacity_values = maxtext_utils.collect_intermediates_by_suffix(intermediate_outputs, "te_moe_recv_capacity_per_rank")
    if not overflow_values or not total_recv_values or not capacity_values:
      raise ValueError("te_moe_block=True did not produce TE MoE receive-capacity intermediates.")

    aux.update(
        {
            "te_moe_capacity_overflow": jnp.any(jnp.concatenate(overflow_values)),
            "te_moe_max_total_recv_tokens": jnp.max(jnp.concatenate(total_recv_values)),
            "te_moe_recv_capacity_per_rank": jnp.min(jnp.concatenate(capacity_values)),
        }
    )
  has_moe_overflow = jnp.bool_(False)
  if config.moe_dropless_fallback == "step":
    moe_overflow_flags = maxtext_utils.collect_intermediates_by_suffix(
        intermediate_outputs, "moe_has_overflow", ravel=False
    )
    if moe_overflow_flags:
      has_moe_overflow = jnp.any(jnp.stack([jnp.any(x) for x in moe_overflow_flags]))
  aux["has_moe_overflow"] = has_moe_overflow
  if config.moe_dropless_fallback == "layer":
    fallback_flags = maxtext_utils.collect_intermediates_by_suffix(intermediate_outputs, "moe_dropless_fallback")
    aux["moe_dropless_fallback_layers"] = sum(
        (jnp.sum(jnp.asarray(x).astype(jnp.int32)) for x in fallback_flags), jnp.int32(0)
    )
  if getattr(config, "log_required_ragged_buffer_factor", False):
    # Probe: per-MoE-layer minimum ragged_buffer_factor that would have avoided drops (RoutedMoE sows it next to
    # moe_has_overflow). Leaf order of collect_intermediates_by_suffix; scanned layers contribute one entry each.
    required_rbf_values = maxtext_utils.collect_intermediates_by_suffix(intermediate_outputs, "moe_required_rbf")
    if required_rbf_values:
      aux["moe_required_rbf"] = jnp.concatenate([x.astype(jnp.float32) for x in required_rbf_values])
  if getattr(config, "moe_log_max_load_ratio", False):
    # One value per MoE layer (decoder + MTP), each already max-reduced over token chunks,
    # expert shards and EP groups. A step overflows iff the max exceeds ragged_buffer_factor.
    load_ratios = maxtext_utils.collect_intermediates_by_suffix(intermediate_outputs, "moe_max_load_ratio")
    if load_ratios:
      load_ratios = jnp.concatenate(load_ratios)
      aux["moe_max_load_ratio"] = jnp.max(load_ratios)
      aux["moe_max_load_ratio_mean"] = jnp.mean(load_ratios)
  if bool(getattr(config, "log_moe_dropped_frac", False)):
    dropped_frac_values = maxtext_utils.collect_intermediates_by_suffix(intermediate_outputs, "moe_dropped_frac")
    if dropped_frac_values:
      aux["moe_dropped_frac"] = jnp.concatenate([x.astype(jnp.float32) for x in dropped_frac_values])
  return loss, aux


def _rollback_on_overflow(new_state, old_leaves, has_moe_overflow):
  """Returns the pre-step state leaves instead of `new_state` if the MoE ragged buffer overflowed."""
  if not isinstance(has_moe_overflow, jax.core.Tracer) and not bool(has_moe_overflow):
    return new_state

  def _select(new, old):
    if new is old:
      return new
    dtype = getattr(new, "dtype", None)
    if dtype is not None and jnp.issubdtype(dtype, jax.dtypes.extended):
      # NNX never updates typed PRNG keys in place; their stream counts are rolled back.
      return new
    return jnp.where(has_moe_overflow, old, new)

  new_leaves, treedef = jax.tree_util.tree_flatten(new_state)
  if len(new_leaves) != len(old_leaves):
    raise ValueError(
        "moe_dropless_fallback='step': cannot roll back the step -- the updated state has "
        f"{len(new_leaves)} leaves but the input state had {len(old_leaves)}."
    )
  return jax.tree_util.tree_unflatten(treedef, [_select(n, o) for n, o in zip(new_leaves, old_leaves)])


def step_diagnostics(raw_grads, has_moe_overflow, bias_values, bias_updates, *, shardings=None):
  """log_step_diagnostics scalars that are not already in the step metrics.

  Returns max |raw gradient| over all parameters (pre-clip), the routed-bias checksum (sum over MoE layers of the sum
  of the updated router bias, float32), the number of nonzero routed-bias update entries of this step and the MoE
  overflow flag, each as a float32 scalar. The gradient and parameter L2 norms are logged from the existing
  learning/raw_grad_norm, learning/grad_norm and learning/param_norm.
  """
  if m3_offload.has_host_or_sparse_grad_leaves(raw_grads):
    max_abs = m3_offload.max_abs_grad_pytree(raw_grads, shardings=shardings)
  else:
    leaves = [
        g for g in jax.tree_util.tree_leaves(raw_grads) if hasattr(g, "dtype") and jnp.issubdtype(g.dtype, jnp.inexact)
    ]
    max_abs = jnp.max(jnp.stack([jnp.max(jnp.abs(g)).astype(jnp.float32) for g in leaves])) if leaves else jnp.float32(0)
  checksum = jnp.float32(0)
  for b in bias_values:
    checksum = checksum + jnp.sum(jnp.asarray(b, jnp.float32))
  nonzero = jnp.float32(0)
  for u in bias_updates:
    nonzero = nonzero + jnp.sum(jnp.asarray(u) != 0).astype(jnp.float32)
  overflow = jnp.asarray(False if has_moe_overflow is None else has_moe_overflow).astype(jnp.float32)
  return {
      "diag/max_abs_grad": max_abs,
      "diag/moe_bias_checksum": checksum,
      "diag/moe_bias_update_nonzero": nonzero,
      "diag/moe_overflow": overflow,
  }


def _find_gate_bias(module: nnx.Module | None) -> nnx.Variable | None:
  """Finds the router gate bias parameter in a module graph."""
  if module is None:
    return None
  for _, node in nnx.iter_graph(module):
    if type(node).__name__ == "GateLogit" and hasattr(node, "bias") and node.bias is not None:
      return node.bias
  return None


def _decode_moe_bias_update(update, config, rate: float | None = None):
  """Returns the value to add to a routed gate bias from a sown `moe_bias_updates`.

  Under pipeline parallelism or gradient accumulation, MoE layers sow per-expert token counts instead of the
  +-rate step (see `calculate_load_balance_updates(return_counts=True)`): counts are summed over microbatches,
  so the step below is taken on the load of the whole global batch, exactly like the single-microbatch model.
  """
  update = jnp.asarray(update[0] if isinstance(update, (tuple, list)) else update)
  if not getattr(config, "using_pipeline_parallelism", False) and not jnp.issubdtype(update.dtype, jnp.integer):
    return update
  counts = update.astype(jnp.float32)
  effective_rate = config.routed_bias_update_rate if rate is None else rate
  return jnp.sign(jnp.mean(counts, axis=-1, keepdims=True) - counts) * effective_rate


def _apply_moe_bias_updates_by_path(
    root: nnx.Module,
    intermediates: dict,
    config,
    *,
    diag_bias_values: list | None = None,
    diag_bias_updates: list | None = None,
    bias_metrics: dict | None = None,
) -> None:
  """Adds every sown `moe_bias_updates` / `moe_bias_vl_updates` to the gate bias of the module that sowed it.

  Needed under pipeline parallelism, where the decoder's MoE layers live in two stacks with different
  gate-bias layouts (`moe_layers_outside_pipeline` and `pipeline_module.layers`), and when `scan_layers=False`,
  where the decoder holds unscanned per-layer modules (`moe_layers_0`, `moe_layers_1`, ...).
  """
  vl_rate = moe.resolve_vl_bias_update_rate(config)
  for path, update in traverse_util.flatten_dict(intermediates).items():
    if path[-1] not in ("moe_bias_updates", "moe_bias_vl_updates"):
      continue
    is_vl = path[-1] == "moe_bias_vl_updates"
    step_rate = vl_rate if is_vl else config.routed_bias_update_rate
    if step_rate <= 0.0:
      continue
    target = root
    for key in path[:-1]:
      if hasattr(target, key):
        target = getattr(target, key)
      elif isinstance(target, dict) and key in target:
        target = target[key]
      else:
        target = None
        break
    if target is None:
      continue
    bias = None
    if is_vl:
      for _, node in nnx.iter_graph(target):
        if type(node).__name__ == "GateLogit":
          bias = getattr(node, "bias_vl", None)
          if bias is not None:
            break
    else:
      bias = _find_gate_bias(target)
    if bias is None:
      continue
    update = _decode_moe_bias_update(update, config, rate=step_rate)
    bias_val = bias.get_value()
    if update.shape != bias_val.shape:
      raise ValueError(
          f"{path[-1]} at {'/'.join(map(str, path))} has shape {update.shape}, "
          f"but the gate bias it updates has shape {bias_val.shape}."
      )
    name_prefix = "-".join(("decoder", *map(str, path[:-1])))
    if bias_metrics is not None and getattr(config, "log_moe_bias_norms", False):
      bias_metrics[f"learning/moe_bias_before_norm_{name_prefix}"] = jnp.linalg.norm(bias_val)
    updated_bias = bias_val + update.astype(bias_val.dtype)
    bias.set_value(updated_bias)
    if diag_bias_values is not None:
      diag_bias_values.append(updated_bias)
    if diag_bias_updates is not None:
      diag_bias_updates.append(update)
    if bias_metrics is not None and getattr(config, "log_moe_bias_norms", False):
      bias_metrics[f"learning/moe_bias_update_norm_{name_prefix}"] = jnp.linalg.norm(update)


def _filter_shardings_for_tree(shardings_tree, target_tree):
  """Filters `shardings_tree` to match the keys and Variable types of `target_tree`."""

  def _is_sharding_leaf(x):
    return isinstance(x, (nnx.Variable, NamedSharding, jax.sharding.Sharding))

  lookup = {
      path: (s.get_raw_value() if isinstance(s, nnx.Variable) else s)
      for path, s in jax.tree_util.tree_leaves_with_path(shardings_tree, is_leaf=_is_sharding_leaf)
  }

  def _match(path, leaf):
    ns = lookup.get(path, jax.memory.Space.Device)
    if isinstance(leaf, nnx.Variable):
      return leaf.replace(ns)
    return ns

  return jax.tree_util.tree_map_with_path(
      _match,
      target_tree,
      is_leaf=lambda x: isinstance(x, nnx.Variable),
  )


def _move_host_offload_to_device(tree, device_shardings, config):
  """Moves host-offloaded tensors to device memory safely under both standard and DiLoCo tracing."""
  if getattr(config, "enable_diloco", False):
    # `drjax.map_fn` traces `train_step` inside `jax.vmap(..., spmd_axis_name="diloco")`,
    # where `jax.device_put` with a single-replica `NamedSharding` drops `axis_data` and
    # applies the PartitionSpec starting at axis 0 (`diloco`). Move via `jax.memory.Space.Device`
    # per leaf because JAX's `_device_put_batcher` rejects mixed `vmap` batch dimensions (for
    # example scanned decoder gradients at axis 1 and non-scanned gradients at axis 0 when
    # `gradient_accumulation_steps=1`). Inside tracing this inserts compile-time memory-space
    # markers rather than separate runtime host-device transfers.
    moved = jax.tree.map(lambda x: jax.device_put(x, jax.memory.Space.Device), tree)
    return jax.tree.map(
        lambda x, s: (
            x
            if s is None or s is jax.memory.Space.Device
            else sharding.maybe_shard_with_name(x, s, shard_mode=config.shard_mode, debug_sharding=config.debug_sharding)
        ),
        moved,
        device_shardings,
    )
  return jax.device_put(tree, device_shardings)


def train_step(model, config, state_mesh_shardings, params_shardings, state, data, dropout_rng=None):
  """Training step for the NNX model.

  Args:
    model: An nnx.GraphDef of the TrainStateNNX.
    config: Hyperparameters.
    state_mesh_shardings: PyTree of PartitionSpecs for the train state.
    params_shardings: PyTree of PartitionSpecs for model parameters, used for gradient accumulation.
    state: NNX pure State.
    data: Training data batch.
    dropout_rng: Unused for NNX (kept for jit signature parity).

  Returns:
    new_state: Updated NNX pure State.
    metrics: Dictionary of model metrics such as loss, training rate, etc.
  """
  del dropout_rng  # unused for NNX (kept for jit signature parity)
  # pylint: disable=too-many-nested-blocks
  # --- Per-path initialization ---
  pre_step_leaves_by_key = (
      {k: jax.tree_util.tree_leaves(v) for k, v in state.items()} if config.moe_dropless_fallback == "step" else None
  )
  state = nnx.merge(model, state)  # reconstruct TrainStateNNX
  loss_model, loss_params, loss_rng = state.model, None, None
  selective_offload = m3_offload.has_selective_host_offload(state.model)
  if selective_offload and getattr(getattr(config, "lora", None), "enable_lora", False):
    raise ValueError("selective_host_offload=True is not supported with lora.enable_lora=True.")
  if params_shardings is None and (
      config.parameter_memory_host_offload
      or selective_offload
      or config.gradient_accumulation_steps > 1
      or config.shard_optimizer_over_data
  ):
    if state_mesh_shardings is None:
      raise ValueError(
          "train_step requires `params_shardings` or `state_mesh_shardings` when"
          " `parameter_memory_host_offload`, `gradient_accumulation_steps > 1`, or"
          " `shard_optimizer_over_data` is enabled."
      )
    params_shardings, _ = sharding.maybe_update_params_sharding_with_opt(config, state_mesh_shardings)

  # --- Gradient computation ---
  if config.gradient_accumulation_steps > 1:
    if selective_offload:
      raise ValueError(
          "selective_host_offload=True with gradient_accumulation_steps > 1 is not supported in "
          "train.py fused train_step; use MaxTextTrainingEngine for multi-microbatch accumulation."
      )
    ga_params_shardings = params_shardings
    if config.parameter_memory_host_offload:
      enable_lora = getattr(getattr(config, "lora", None), "enable_lora", False)
      train_param_type = getattr(nnx, "LoRAParam", nnx.Param) if enable_lora else nnx.Param
      nnx.pop(state.model, nnx.Intermediate)
      _, curr_params, frozen_and_rest = nnx.split(state.model, train_param_type, ...)
      ga_params_shardings = jax.tree_util.tree_map_with_path(
          maxtext_utils_nnx.move_memory_to_device,
          params_shardings,
          is_leaf=lambda x: isinstance(x, NamedSharding),
      )
      curr_param_shardings = (
          _filter_shardings_for_tree(ga_params_shardings, curr_params) if enable_lora else ga_params_shardings
      )
      curr_params = _move_host_offload_to_device(curr_params, curr_param_shardings, config)
      nnx.update(state.model, curr_params)
      if enable_lora:
        _, frozen_params, _ = nnx.split(frozen_and_rest, nnx.Param, ...)
        if jax.tree.leaves(frozen_params, is_leaf=lambda x: isinstance(x, nnx.Variable)):
          frozen_shardings = _filter_shardings_for_tree(ga_params_shardings, frozen_params)
          nnx.update(state.model, _move_host_offload_to_device(frozen_params, frozen_shardings, config))
        ga_params_shardings = curr_param_shardings
      if pre_step_leaves_by_key is not None and "model" in pre_step_leaves_by_key:
        pre_step_leaves_by_key["model"] = jax.tree_util.tree_leaves(nnx.state(state.model, nnx.Not(nnx.Intermediate)))
    loss, aux, raw_grads = gradient_accumulation_loss_and_grad(
        loss_fn,
        config,
        loss_model,
        loss_params,
        ga_params_shardings,
        data,
        loss_rng,
    )
    if lineage_adapter is not None and lineage_adapter.is_native(config):
      # The Lineage model leaves its router state untouched per microbatch; apply
      # one full-batch routed-bias / expert-permutation update for the step.
      aux = lineage_adapter.finalize_accumulated_step(loss_model, aux)
  else:
    owg_type = variablelib.variable_type_from_name("_overwrite_with_gradient", allow_register=True)
    custom_param_filter = nnx.Any(owg_type)
    train_param_type = (
        getattr(nnx, "LoRAParam", nnx.Param)
        if getattr(getattr(config, "lora", None), "enable_lora", False)
        else nnx.Param
    )
    nnx.pop(state.model, nnx.Intermediate)
    model_graphdef, curr_params, custom_params, rest = nnx.split(state.model, train_param_type, custom_param_filter, ...)
    if config.parameter_memory_host_offload:
      # Params are kept on host (pinned_host) in in_shardings. Move only Param
      # variables to device before the forward/backward pass so that all dot_general
      # operands share the same memory space (XLA on GPU requires this).
      # Using params_shardings (Param-only) avoids Shardy rank mismatches that
      # occur when applying PartitionSpec() (rank-0 in SDY) to rank-1 RNG key tensors.
      enable_lora = getattr(getattr(config, "lora", None), "enable_lora", False)
      device_param_shardings = jax.tree_util.tree_map_with_path(
          maxtext_utils_nnx.move_memory_to_device,
          params_shardings,
          is_leaf=lambda x: isinstance(x, NamedSharding),
      )
      curr_param_shardings = (
          _filter_shardings_for_tree(device_param_shardings, curr_params) if enable_lora else device_param_shardings
      )
      curr_params = _move_host_offload_to_device(curr_params, curr_param_shardings, config)
      nnx.update(state.model, curr_params)  # ensure state.model has device params for optimizer update
      if enable_lora:
        _, frozen_params, non_param_rest_init = nnx.split(rest, nnx.Param, ...)
        if jax.tree.leaves(frozen_params, is_leaf=lambda x: isinstance(x, nnx.Variable)):
          frozen_shardings = _filter_shardings_for_tree(device_param_shardings, frozen_params)
          rest = nnx.State.merge(
              _move_host_offload_to_device(frozen_params, frozen_shardings, config), non_param_rest_init
          )
    if config.shard_optimizer_over_data:
      param_sharding_lookup = {}
      for p, s in jax.tree_util.tree_leaves_with_path(
          params_shardings, is_leaf=lambda x: isinstance(x, (nnx.Variable, NamedSharding, jax.sharding.Sharding))
      ):
        param_sharding_lookup[p] = s.get_value() if isinstance(s, nnx.Variable) else s

      def _maybe_shard_param(path, var):
        if path in param_sharding_lookup:
          return sharding.maybe_shard_with_name(var, param_sharding_lookup[path], shard_mode=config.shard_mode)
        return var

      curr_params = jax.tree_util.tree_map_with_path(
          _maybe_shard_param,
          curr_params,
          is_leaf=lambda x: isinstance(x, nnx.Variable),
      )
      nnx.update(state.model, curr_params)
    if pre_step_leaves_by_key is not None and config.parameter_memory_host_offload and "model" in pre_step_leaves_by_key:
      pre_step_leaves_by_key["model"] = jax.tree_util.tree_leaves(nnx.state(state.model, nnx.Not(nnx.Intermediate)))

    def diff_wrapper(curr_params, custom_params, rest, config, data):
      local_model = nnx.merge(model_graphdef, curr_params, custom_params, rest, copy=True)
      loss, aux = loss_fn(local_model, config, data, None, None, is_train=True)
      # Exclude parameters, custom-gradient state, and intermediates. Custom-
      # gradient state is updated separately, so stale values must not overwrite
      # `custom_grads`.
      non_param_rest = nnx.state(
          local_model,
          nnx.Not(nnx.Any(nnx.Param, custom_param_filter, nnx.Intermediate)),
      )
      return loss, (aux, non_param_rest)

    if selective_offload:
      with m3_offload.active_param_shardings(params_shardings), max_utils.model_loop_unroll_context(config):
        (loss, (aux, non_param_rest)), (raw_grads, custom_grads) = m3_offload.pure_value_and_grad(
            diff_wrapper,
            model_graphdef,
            curr_params,
            custom_params=custom_params,
            rest=rest,
            config=config,
            data=data,
            input_tokens=data.get("inputs"),
            segment_ids=data.get("inputs_segmentation"),
        )
    else:
      grad_func = jax.value_and_grad(diff_wrapper, argnums=(0, 1), has_aux=True)
      # Potentially mark model's loops for double buffering on GPUs.
      with max_utils.model_loop_unroll_context(config):
        (loss, (aux, non_param_rest)), (raw_grads, custom_grads) = grad_func(
            curr_params, custom_params, rest, config, data
        )
    nnx.update(state.model, nnx.State.merge(custom_grads, non_param_rest))

  if selective_offload:
    raw_grads = m3_offload.cast_grad_tree(raw_grads, config.grad_dtype)
  else:
    raw_grads = jax.tree_util.tree_map(
        lambda x: x.astype(config.grad_dtype) if x.dtype == jnp.float32 else x,
        raw_grads,
    )
  if config.parameter_memory_host_offload:
    grad_device_shardings = jax.tree_util.tree_map(
        lambda x: x if x is jax.memory.Space.Device else x.with_memory_kind(kind="device"),
        params_shardings,
    )
    if getattr(getattr(config, "lora", None), "enable_lora", False):
      grad_device_shardings = _filter_shardings_for_tree(grad_device_shardings, raw_grads)
    raw_grads = _move_host_offload_to_device(raw_grads, grad_device_shardings, config)

  # Extract aux fields into locals
  intermediate_outputs = aux["intermediate_outputs"]
  xent_sum = aux["xent_sum"]
  total_weights = aux["total_weights"]
  moe_lb_loss = aux["moe_lb_loss"]
  has_moe_overflow = aux.get("has_moe_overflow")
  indexer_loss = aux.get("indexer_loss", 0.0)
  z_loss = aux.get("z_loss", 0.0)
  moe_bias_updates = aux.get("moe_bias_updates")
  mtp_moe_bias_updates = aux.get("mtp_moe_bias_updates")
  mtp_loss = aux.get("mtp_loss", 0.0)
  new_opt_state = None
  bias_metrics = {}
  # log_step_diagnostics: the updated router biases and this step's bias updates (see step_diagnostics).
  diag_bias_values, diag_bias_updates = [], []

  pre_raw_grad_norm = None
  pre_grad_norm = None
  if selective_offload:
    grads, pre_raw_grad_norm, pre_grad_norm = m3_offload.clip_grads_and_norms(
        raw_grads, config.gradient_clipping_threshold, shardings=params_shardings
    )
  elif config.gradient_clipping_threshold > 0:
    grads = maxtext_utils.apply_gradient_clipping(raw_grads, None, config.gradient_clipping_threshold)
  else:
    grads = raw_grads
  if bool(getattr(config, "optimizer_memory_host_offload", False)) and not selective_offload:
    # state.optimizer is an NNX Optimizer module; state_mesh_shardings.optimizer
    # is an NNX State. Use nnx.state() to get a compatible State for device_put.
    device_opt_shardings = jax.tree_util.tree_map_with_path(
        maxtext_utils_nnx.move_memory_to_device,
        state_mesh_shardings.optimizer,
        is_leaf=lambda x: isinstance(x, NamedSharding),
    )
    opt_state = nnx.state(state.optimizer)
    new_opt_state = _move_host_offload_to_device(opt_state, device_opt_shardings, config)
    nnx.update(state.optimizer, new_opt_state)
    if pre_step_leaves_by_key is not None and "optimizer" in pre_step_leaves_by_key:
      pre_step_leaves_by_key["optimizer"] = jax.tree_util.tree_leaves(
          nnx.state(state.optimizer, nnx.Not(nnx.Intermediate))
      )
  sr_seed = config.init_weights_seed if config.param_update_stochastic_rounding else None
  is_lazy_sparse = selective_offload and config.selective_host_offload_optimizer_mode == "lazy_sparse"
  compute_param_norm = (not config.optimizer_memory_host_offload and not is_lazy_sparse) or bool(
      getattr(config, "log_step_diagnostics", False)  # jmp-waiver: SILENT_CONFIG_FALLBACK
  )
  host_param_sqnorms: dict[tuple, jax.Array] = {}
  if selective_offload:
    if sr_seed is not None:
      raise ValueError("selective_host_offload=True is not supported with param_update_stochastic_rounding=True.")
    with m3_offload.active_param_shardings(params_shardings):
      if compute_param_norm:
        with m3_offload.capture_host_param_sqnorms() as host_param_sqnorms:
          if bool(getattr(config, "skip_step_on_spikes", False)):  # jmp-waiver: SILENT_CONFIG_FALLBACK
            state.apply_gradients(grads, loss=loss, grad_norm=pre_grad_norm)
          else:
            state.apply_gradients(grads)
      elif bool(getattr(config, "skip_step_on_spikes", False)):  # jmp-waiver: SILENT_CONFIG_FALLBACK
        state.apply_gradients(grads, loss=loss, grad_norm=pre_grad_norm)
      else:
        state.apply_gradients(grads)
  elif config.skip_step_on_spikes:
    # The skip-step optimizer is a GradientTransformationExtraArgs that reads
    # loss/grad_norm to decide whether to zero the update on a spike. nnx
    # Optimizer.update forwards these kwargs to tx.update.
    grad_norm = max_utils.l2norm_pytree(grads)
    state.apply_gradients(grads, loss=loss, grad_norm=grad_norm, stochastic_rounding_seed=sr_seed)
  else:
    state.apply_gradients(grads, stochastic_rounding_seed=sr_seed)
  new_state = state

  # Apply updates for Auxiliary-Loss-Free load balancing for DeepSeek family
  # pylint: disable=too-many-nested-blocks
  if lineage_adapter.is_native(config):
    diag_bias_values = list(aux.get("diag_bias_values", ()))
    diag_bias_updates = list(aux.get("diag_bias_updates", ()))
  elif config.routed_bias and (config.routed_bias_update_rate > 0.0 or moe.resolve_vl_bias_update_rate(config) > 0.0):
    has_ds41_decoder = any(
        type(n).__name__ == "DeepSeek41DecoderLayer" for _, n in nnx.iter_graph(new_state.model.decoder)
    )
    if has_ds41_decoder or getattr(config, "model_name", "").startswith("deepseek4"):
      max_logging.log("DeepSeek V4: Applying auxiliary-loss-free routing bias via pure NNX MoEBiasVar.")
      vl_rate = moe.resolve_vl_bias_update_rate(config)
      flat_intermediates = traverse_util.flatten_dict(aux.get("intermediate_outputs", {}))
      for path, update in flat_intermediates.items():
        if path[-1] not in ("moe_bias_updates", "moe_bias_vl_updates"):
          continue
        is_vl_update = path[-1] == "moe_bias_vl_updates"
        step_rate = vl_rate if is_vl_update else config.routed_bias_update_rate
        if step_rate <= 0.0:
          continue
        target = new_state.model
        prefix = path[1:-1] if path[0] == "intermediates" else path[:-1]
        for key in prefix:
          if hasattr(target, key):
            target = getattr(target, key)
          elif isinstance(target, dict) and key in target:
            target = target[key]
          else:
            target = None
            break
        if target is None:
          continue
        for _, node in nnx.iter_graph(target):
          if type(node).__name__ == "GateLogit":
            bias_var = getattr(node, "bias_vl" if is_vl_update else "bias", None)
            if bias_var is None:
              continue
            update_val = _decode_moe_bias_update(update, config, rate=step_rate)
            name_prefix = "-".join(map(str, prefix))
            metric_tag = "moe_bias_vl" if is_vl_update else "moe_bias"
            if getattr(config, "log_moe_bias_norms", False):
              bias_metrics[f"learning/{metric_tag}_before_norm_{name_prefix}"] = jnp.linalg.norm(bias_var.value)
            # Match the generic bias update path: dtype promotion would change the
            # train state's input types and trigger recompilation on the next step.
            bias_var.value = bias_var.value + update_val.astype(bias_var.value.dtype)
            diag_bias_values.append(bias_var.value)
            diag_bias_updates.append(update_val)
            if getattr(config, "log_moe_bias_norms", False):
              bias_metrics[f"learning/{metric_tag}_update_norm_{name_prefix}"] = jnp.linalg.norm(jnp.array(update_val))
    else:
      if getattr(config, "using_pipeline_parallelism", False) or not getattr(config, "scan_layers", True):
        # 1. Update the decoder MoE layers by path (pipeline-parallel stacks or unscanned moe_layers_0..N).
        _apply_moe_bias_updates_by_path(
            new_state.model.decoder,
            intermediate_outputs.get("decoder", {}),
            config,
            diag_bias_values=diag_bias_values,
            diag_bias_updates=diag_bias_updates,
            bias_metrics=bias_metrics,
        )
      else:
        # 1. Update main decoder scanned MoE layers.
        # The update from the scan is (num_moe_layers, num_experts) and must be transposed.
        decoder_layer = getattr(new_state.model.decoder, "moe_layers", new_state.model.decoder)
        decoder_bias = _find_gate_bias(decoder_layer)
        if decoder_bias is not None and moe_bias_updates is not None:
          decoder_update = jnp.array(moe_bias_updates[0])
          decoder_bias.value = decoder_bias.value + decoder_update
          diag_bias_values.append(decoder_bias.value)
          diag_bias_updates.append(decoder_update)

      # 2. Update auxiliary MTP MoE layers (if enabled).
      # Unlike the main decoder, each MTP layer is an individual un-scanned layer
      # with a 1D bias of shape (num_experts,).
      if mtp_moe_bias_updates is not None and hasattr(new_state.model, "mtp_block"):
        for i, update in enumerate(mtp_moe_bias_updates):
          mtp_layer = getattr(new_state.model.mtp_block, f"mtp_layer_{i + 1}", None)
          mtp_bias = _find_gate_bias(mtp_layer)
          if mtp_bias is not None:
            mtp_update = _decode_moe_bias_update(update, config)
            mtp_bias.value = mtp_bias.value + mtp_update
            diag_bias_values.append(mtp_bias.value)
            diag_bias_updates.append(mtp_update)

  lm_loss = xent_sum / (total_weights + EPS)
  scalar_metrics = {
      "learning/loss": loss,
      "learning/lm_loss": lm_loss,
      "learning/perplexity": jnp.exp(lm_loss),
      "learning/z_loss": z_loss,
      "learning/moe_lb_loss": moe_lb_loss,
      "learning/indexer_loss": indexer_loss,
      "learning/mtp_loss": mtp_loss,
      "learning/total_weights": total_weights,
  }
  if getattr(config, "te_moe_block", False):
    scalar_metrics.update(
        {
            "learning/te_moe_capacity_overflow": aux["te_moe_capacity_overflow"].astype(jnp.int32),
            "learning/te_moe_max_total_recv_tokens": aux["te_moe_max_total_recv_tokens"],
            "learning/te_moe_recv_capacity_per_rank": aux["te_moe_recv_capacity_per_rank"],
        }
    )
  if config.moe_dropless_fallback == "layer":
    scalar_metrics["learning/moe_dropless_fallback_layers"] = aux["moe_dropless_fallback_layers"]
  if "moe_max_load_ratio" in aux:
    scalar_metrics["learning/moe_max_load_ratio"] = aux["moe_max_load_ratio"]
    scalar_metrics["learning/moe_max_load_ratio_mean"] = aux["moe_max_load_ratio_mean"]
  scalar_metrics.update(bias_metrics)
  if config.use_qk_clip:
    new_state = qk_clip_utils.apply_qk_clip_nnx(new_state, intermediate_outputs, config)

    global_max_logit = qk_clip_utils.calculate_max_logit_metric(intermediate_outputs)
    if global_max_logit is not None:
      scalar_metrics["learning/max_logits"] = global_max_logit

  def _param_norm(params_tree):
    if selective_offload:
      return m3_offload.l2norm_pytree_with_overrides(params_tree, host_param_sqnorms, shardings=params_shardings)
    return max_utils.l2norm_pytree(params_tree)

  if not config.optimizer_memory_host_offload:
    scalar_metrics["learning/grad_norm"] = pre_grad_norm if selective_offload else max_utils.l2norm_pytree(grads)
    scalar_metrics["learning/raw_grad_norm"] = (
        pre_raw_grad_norm if selective_offload else max_utils.l2norm_pytree(raw_grads)
    )
    if compute_param_norm:
      model_params = nnx.state(new_state.model, nnx.Param)
      scalar_metrics["learning/param_norm"] = _param_norm(model_params)

  if getattr(config, "log_step_diagnostics", False):  # jmp-waiver: SILENT_CONFIG_FALLBACK
    scalar_metrics.update(
        step_diagnostics(
            raw_grads,
            has_moe_overflow,
            diag_bias_values,
            diag_bias_updates,
            shardings=params_shardings if selective_offload else None,
        )
    )
    if "learning/raw_grad_norm" not in scalar_metrics:  # optimizer_memory_host_offload skips the norms above
      scalar_metrics["learning/raw_grad_norm"] = (
          pre_raw_grad_norm if selective_offload else max_utils.l2norm_pytree(raw_grads)
      )
      scalar_metrics["learning/grad_norm"] = pre_grad_norm if selective_offload else max_utils.l2norm_pytree(grads)
    if "learning/param_norm" not in scalar_metrics:
      scalar_metrics["learning/param_norm"] = _param_norm(nnx.state(new_state.model, nnx.Param))

  # Surface skip-step rejections as a TB metric. The skip-step optimizer stores
  # is_skipped in its opt_state; read it back off the optimizer just updated in place.
  if config.skip_step_on_spikes:
    opt_state = nnx.to_pure_dict(nnx.state(new_state.optimizer)).get("opt_state", {})
    is_skipped = opt_state.get("is_skipped") if isinstance(opt_state, dict) else None
    if is_skipped is not None:
      scalar_metrics["optim/step_skipped"] = is_skipped.astype(jnp.float32)
  metrics = {
      "scalar": scalar_metrics,
      "scalars": {},
  }
  if config.moe_dropless_fallback == "step":
    metrics["has_moe_overflow"] = (
        has_moe_overflow if has_moe_overflow is not None else jnp.bool_(False)  # pyrefly: ignore[bad-assignment]
    )
  if getattr(config, "log_required_ragged_buffer_factor", False) and "moe_required_rbf" in aux:
    # Top-level (not "scalar"): a per-layer vector, read by training_loop_iteration for the REQUIRED_RBF line.
    metrics["moe_required_rbf"] = aux["moe_required_rbf"]
  if "moe_dropped_frac" in aux:
    metrics["moe_dropped_frac"] = aux["moe_dropped_frac"]
  if getattr(config, "record_internal_nn_metrics", False):
    record_activation_metrics(metrics, intermediate_outputs, config)

  # Drop Intermediates (e.g. sowed max_logits for QK-Clip) and subclassed loss
  # vars (mtp_losses/mtp_acceptance/indexer_losses) before returning. They are
  # absent from state_mesh_shardings and would cause a structure mismatch.
  out_state = nnx.state(new_state, nnx.Not(nnx.Intermediate))
  if pre_step_leaves_by_key is not None and has_moe_overflow is not None:
    if set(out_state.keys()) != set(pre_step_leaves_by_key.keys()):
      raise ValueError(
          "moe_dropless_fallback='step': cannot roll back the step -- state top-level keys "
          f"changed from {sorted(pre_step_leaves_by_key.keys())} to {sorted(out_state.keys())}."
      )
    if isinstance(out_state, nnx.State):
      rolled = type(out_state)({})
      for k, v in out_state.items():
        rolled[k] = _rollback_on_overflow(v, pre_step_leaves_by_key[k], has_moe_overflow)
      out_state = rolled
    else:
      out_state = {k: _rollback_on_overflow(v, pre_step_leaves_by_key[k], has_moe_overflow) for k, v in out_state.items()}
  return out_state, metrics


def eval_step(model, config, state, data, dropout_rng=None):
  """eval_step no backprop and new state compared with train_step."""
  del dropout_rng  # unused for NNX (kept for jit signature parity)
  state = nnx.merge(model, state)  # reconstruct TrainStateNNX
  loss, aux = loss_fn(state.model, config, data, None, None, is_train=False)

  mtp_acceptance_rate = 0.0
  if config.mtp_eval_target_module > 0:
    mtp_acceptance_rate = calculate_mtp_acceptance_rate(aux["intermediate_outputs"], config)

  xent_sum = aux["xent_sum"]
  z_loss = aux.get("z_loss", 0.0)
  total_weights = aux["total_weights"]
  moe_lb_loss = aux["moe_lb_loss"]
  indexer_loss = aux.get("indexer_loss", 0.0)
  mtp_loss = aux.get("mtp_loss", 0.0)
  eval_total_loss = xent_sum
  metrics = {
      "scalar": {
          "evaluation/loss": loss,
          "evaluation/z_loss": z_loss,
          "evaluation/total_loss": eval_total_loss,
          "evaluation/total_weights": total_weights,
          "evaluation/moe_lb_loss": moe_lb_loss,
          "evaluation/indexer_loss": indexer_loss,
          "evaluation/mtp_loss": mtp_loss,
          "evaluation/mtp_acceptance_rate_percent": mtp_acceptance_rate,
      },
  }
  if config.moe_dropless_fallback == "step":
    metrics["has_moe_overflow"] = aux.get("has_moe_overflow", False)
  if config.moe_dropless_fallback == "layer":
    metrics["scalar"]["evaluation/moe_dropless_fallback_layers"] = aux["moe_dropless_fallback_layers"]

  return metrics


def _maybe_log_required_rbf(config, step, metrics, program):
  """log_required_ragged_buffer_factor probe: one REQUIRED_RBF line per train program run (fetches the vector)."""
  if not getattr(config, "log_required_ragged_buffer_factor", False) or "moe_required_rbf" not in metrics:
    return
  per_layer = np.asarray(jax.device_get(metrics["moe_required_rbf"]), dtype=np.float32).ravel()
  if per_layer.size == 0:
    return
  per_layer_str = ",".join(f"{v:.4f}" for v in per_layer)
  max_logging.log(f"REQUIRED_RBF step={step} max={per_layer.max():.4f} per_layer=[{per_layer_str}] program={program}")


def _maybe_log_step0_moe_dropped_frac(
    config: Any,
    step: int,
    start_step: int,
    metrics: dict[str, Any],
    ragged_buffer_factor: float | None = None,
    program: str = "normal",
) -> str | None:
  """Logs per-layer routed MoE dropped-token fraction on step 0 (`step == start_step`) only."""
  if int(step) != int(start_step):
    return None
  if "moe_dropped_frac" not in metrics or metrics["moe_dropped_frac"] is None:
    return None
  per_layer = np.asarray(jax.device_get(metrics["moe_dropped_frac"]), dtype=np.float32).reshape(-1)
  if per_layer.size == 0:
    return None
  raw_rbf = getattr(config, "ragged_buffer_factor", -1.0) if ragged_buffer_factor is None else ragged_buffer_factor
  rbf = float(raw_rbf)
  mean_val = float(np.mean(per_layer))
  max_val = float(np.max(per_layer))
  per_layer_str = ",".join(f"{float(v):.6f}" for v in per_layer)
  line = (
      f"MOE_DROPPED_FRAC step={int(step)} ragged_buffer_factor={rbf} "
      f"mean={mean_val:.6f} max={max_val:.6f} per_layer=[{per_layer_str}] program={program}"
  )
  max_logging.log(line)
  return line


def training_loop_iteration(
    jax_device_state: dict[str, Any],
    python_vars: dict[str, Any],
    immutable_data: dict[str, Any],
    elastic_retry_cache: elastic_utils.RetryCache | None = None,
):
  """Executes a single iteration of the training loop.

  Args:
    jax_device_state: Device arrays and jitted functions the loop updates.
    python_vars: Python-side loop state the loop updates.
    immutable_data: Values fixed for the attempt that the loop only reads.
    elastic_retry_cache: The retry cache of an elastic run, or None. It outlives the attempt; in snapshot mode its
      `snapshotter` slot holds the in-memory snapshots the loop saves into.
  """
  # Unpack jax_device_state
  state = jax_device_state["state"]
  init_rng = jax_device_state["init_rng"]
  mesh = jax_device_state["mesh"]
  p_train_step = jax_device_state["p_train_step"]
  p_train_step_dropless = jax_device_state.get("p_train_step_dropless", None)
  p_train_step_first_phase = jax_device_state.get("p_train_step_first_phase", None)
  p_eval_step = jax_device_state["p_eval_step"]
  p_eval_step_dropless = jax_device_state.get("p_eval_step_dropless", None)

  # Unpack python_vars
  step = python_vars["step"]
  last_step_completion = python_vars["last_step_completion"]
  data_loader = python_vars["data_loader"]
  rampup_manager = python_vars["rampup_manager"]
  recorder = python_vars["recorder"]
  checkpoint_manager = python_vars["checkpoint_manager"]
  data_iterator = python_vars["data_iterator"]
  eval_data_iterator = python_vars["eval_data_iterator"]
  metric_logger_instance = python_vars["metric_logger_instance"]
  prof = python_vars["prof"]

  # Unpack immutable_data
  config = immutable_data["config"]  # for helpers
  if elastic_retry_cache is None:
    snapshotter = None
  else:
    snapshotter = elastic_retry_cache.snapshotter
  logical_axis_rules_for_train = immutable_data["logical_axis_rules_for_train"]
  logical_axis_rules_for_eval = immutable_data["logical_axis_rules_for_eval"]
  eval_interval = immutable_data["eval_interval"]
  eval_steps = immutable_data["eval_steps"]
  start_step = immutable_data["start_step"]
  eval_start_step = immutable_data["eval_start_step"]

  # HLO dump config
  dump_hlo = immutable_data["dump_hlo"]
  dump_step = immutable_data["dump_step"]
  dump_hlo_local_dir = immutable_data["dump_hlo_local_dir"]
  dump_hlo_gcs_dir = immutable_data["dump_hlo_gcs_dir"]
  dump_hlo_module_name = immutable_data["dump_hlo_module_name"]
  dump_hlo_delete_local_after = immutable_data["dump_hlo_delete_local_after"]
  dump_hlo_upload_all = immutable_data["dump_hlo_upload_all"]

  prof.maybe_activate_profiler(step, state)

  with jax.profiler.StepTraceAnnotation("train", step_num=step):
    example_batch = data_loader.load_next_batch(rampup_manager=rampup_manager)
    # DiLoCo's inner step takes the rng like the inner NNX step.
    if config.enable_diloco:
      # pylint: disable=not-callable
      step_rng_args = (jax.jit(jax.random.fold_in)(init_rng, step),)
    else:
      step_rng_args = ()
    with maybe_record_goodput(recorder, GoodputEvent.STEP, step):
      with jax.set_mesh(mesh), logical_axis_rules(logical_axis_rules_for_train):
        in_first_phase = config.retry_dropless_first_steps > 0 and step - start_step < config.retry_dropless_first_steps
        if in_first_phase and p_train_step_dropless is not None and p_train_step_first_phase is None:
          # First-phase schedule: the steps right after (re)start overflow the ragged buffer most often,
          # so run them directly with the dropless program instead of attempt + discard + replay.
          max_logging.log(f"Step {step}: dropless first-phase program")
          state, metrics = p_train_step_dropless(state, example_batch, *step_rng_args)
          _maybe_log_required_rbf(config, step, metrics, "dropless")
          _maybe_log_step0_moe_dropped_frac(
              config, step, start_step, metrics, ragged_buffer_factor=-1.0, program="dropless"
          )
        else:
          # With first_phase_ragged_buffer_factor > 0, first-phase steps attempt the first-phase program (larger
          # finite ragged buffer) instead of the normal one; an overflow still replays with the dropless program.
          if in_first_phase and p_train_step_first_phase is not None:
            max_logging.log(
                f"Step {step}: first-phase program (ragged_buffer_factor={config.first_phase_ragged_buffer_factor})"
            )
            p_attempt, attempt_name = p_train_step_first_phase, "first_phase"
            attempt_rbf = float(config.first_phase_ragged_buffer_factor)
          else:
            p_attempt, attempt_name = p_train_step, "normal"
            attempt_rbf = float(getattr(config, "ragged_buffer_factor", -1.0))
          state, metrics = p_attempt(state, example_batch, *step_rng_args)
          _maybe_log_required_rbf(config, step, metrics, attempt_name)
          _maybe_log_step0_moe_dropped_frac(
              config, step, start_step, metrics, ragged_buffer_factor=attempt_rbf, program=attempt_name
          )
          if (
              config.moe_dropless_fallback == "step"
              and p_train_step_dropless is not None
              and bool(metrics.get("has_moe_overflow"))
          ):
            max_logging.log(f"Step {step}: MoE ragged buffer overflow detected! Replaying step with dropless buffer...")
            # The attempt rolled its update back, so `state` is still the pre-step state.
            state, metrics = p_train_step_dropless(state, example_batch, *step_rng_args)
            _maybe_log_required_rbf(config, step, metrics, "dropless")
            _maybe_log_step0_moe_dropped_frac(
                config, step, start_step, metrics, ragged_buffer_factor=-1.0, program="dropless"
            )

  step_time_delta = datetime.datetime.now() - last_step_completion
  last_step_completion = datetime.datetime.now()

  completed_step = step + 1

  checkpointing.maybe_save_checkpoint(checkpoint_manager, state, config, data_iterator, step)
  # Snapshot mode: copy the state and the data iterator position to host memory when due.
  snapshotting.maybe_save_snapshot(snapshotter, config, state, step, checkpoint_manager, data_iterator)

  if dump_hlo and step == (dump_step if dump_step >= 0 else start_step):
    jax.block_until_ready(state)  # Ensure compilation has finished.
    gcs_utils.upload_dump(
        dump_hlo_local_dir,
        dump_hlo_gcs_dir,
        module_name=dump_hlo_module_name,
        delete_local_after=dump_hlo_delete_local_after,
        all_host_upload=dump_hlo_upload_all,
    )

  ran_eval = (
      eval_interval > 0
      and step >= start_step
      and step >= eval_start_step
      and (step - eval_start_step) % eval_interval == 0
  )
  if ran_eval:
    assert eval_data_iterator
    prefill_thread = python_vars.get("eval_prefill_thread")
    if prefill_thread is not None and prefill_thread.is_alive():
      # Let the background cache pass commit before building the eval iterator (never a race in practice:
      # the first eval is tens of steps after run_start).
      wait_t = time.perf_counter()
      prefill_thread.join(timeout=600)
      max_logging.log(f"eval cache prefill: waited {time.perf_counter() - wait_t:.3f} s before eval")
    # Explicitly reset the eval iterator and counters before starting the eval loop
    if hasattr(eval_data_iterator, "reset"):
      eval_data_iterator.reset()
    metric_logger_instance.reset_eval_metrics()
    mllog_utils.eval_start(config, completed_step, start_step=start_step)
    max_logging.log(f"Starting eval after train step {step}")

    eval_step_count = 0
    last_eval_step_completion = datetime.datetime.now()
    metric_logger_instance.mark_eval_loop_start()
    # pylint: disable=not-callable
    for eval_batch in eval_data_iterator:
      # Shard input eval data
      eval_batch_sharding = sharding.get_batch_sharding_for_batch(
          config,
          sharding.get_input_data_sharding(config, mesh, rules=config.logical_axis_rules_for_eval),
          eval_batch,
      )
      eval_batch = sharding.device_put_batch(eval_batch, eval_batch_sharding)
      with jax.set_mesh(mesh), logical_axis_rules(logical_axis_rules_for_eval):
        eval_metrics = p_eval_step(state, eval_batch, *step_rng_args)
        if (
            config.moe_dropless_fallback == "step"
            and p_eval_step_dropless is not None
            and bool(eval_metrics.get("has_moe_overflow"))
        ):
          max_logging.log(
              f"Eval step {eval_step_count}: MoE ragged buffer overflow detected! "
              f"Replaying eval step with dropless buffer..."
          )
          eval_metrics = p_eval_step_dropless(state, eval_batch, *step_rng_args)
      eval_step_time_delta = datetime.datetime.now() - last_eval_step_completion
      last_eval_step_completion = datetime.datetime.now()
      metric_logger_instance.buffer_and_write_metrics(
          eval_metrics, eval_step_count, step_time_delta=eval_step_time_delta, is_training=False
      )
      eval_step_count += 1
      # Stop before fetching another batch: the extra fetch would reshard a batch that
      # is never used, and the data loading hosts may already be out of data while the
      # placeholder iterators of the other hosts keep going.
      if 0 < eval_steps <= eval_step_count:
        break

  prof.maybe_deactivate_profiler(step, state)

  if step == start_step:
    max_utils.print_mem_stats("After params initialized")

  metric_logger_instance.buffer_and_write_metrics(metrics, step, step_time_delta)
  if not ran_eval:
    mllog_utils.step_end(config, completed_step)

  if config.elastic_enabled and completed_step < immutable_data["steps"]:
    # Scale up only right after backing up this step. After the last step there is nothing left to scale up for.
    snapshotting.maybe_back_up_and_scale_up(snapshotter, config, state, step, checkpoint_manager, data_iterator)

  # Pack mutated state back to dicts
  jax_device_state["state"] = state
  python_vars["last_step_completion"] = last_step_completion
  return metrics


def build_dropless_graphdef(config, jit_model, state):
  """Graphdef of the dropless retry program: RoutedMoE force_dropless + token chunks + barrier, decoder full remat."""
  reconstructed = nnx.merge(jit_model, state)
  for _, module in nnx.iter_graph(reconstructed):
    if type(module).__name__ == "RoutedMoE":
      module.force_dropless = True
      module.num_moe_token_chunks = config.retry_num_moe_token_chunks
      module.moe_chunk_barrier = True
    elif hasattr(module, "get_remat_policy"):  # NNXDecoder; the old "Decoder" name matched nothing
      module.remat_policy_override = "full"
  jit_model_dropless, _ = nnx.split(reconstructed)
  del reconstructed, _
  gc.collect()
  return jit_model_dropless


def build_eval_graphdef(config, jit_model, state):
  """Graphdef for the eval program with RoutedMoE ragged_buffer_factor_override = config.eval_ragged_buffer_factor.

  None when eval_ragged_buffer_factor <= 0. In that case the eval program uses the normal graphdef, where
  RoutedMoE.get_ragged_buffer_factor() reads eval_ragged_buffer_factor under eval logical axis rules (<= 0 is the
  dropless worst-case buffer) and ragged_buffer_factor otherwise. With a value > 0 the override applies to the eval
  program whether or not eval runs under custom logical axis rules.
  """
  if config.eval_ragged_buffer_factor <= 0:
    return None
  reconstructed = nnx.merge(jit_model, state)
  n_moe = 0
  for _, module in nnx.iter_graph(reconstructed):
    if type(module).__name__ == "RoutedMoE":
      module.ragged_buffer_factor_override = float(config.eval_ragged_buffer_factor)
      n_moe += 1
  max_logging.log(f"eval graphdef: ragged_buffer_factor_override={config.eval_ragged_buffer_factor} on {n_moe} RoutedMoE")
  jit_model_eval, _ = nnx.split(reconstructed)
  del reconstructed, _
  gc.collect()
  return jit_model_eval


def build_first_phase_graphdef(config, jit_model, state):
  """Graphdef of the first-phase train program: the normal graphdef with RoutedMoE ragged_buffer_factor_override =
  config.first_phase_ragged_buffer_factor. None when first_phase_ragged_buffer_factor is 0 (off)."""
  if getattr(config, "first_phase_ragged_buffer_factor", 0.0) <= 0:
    return None
  reconstructed = nnx.merge(jit_model, state)
  n_moe = 0
  for _, module in nnx.iter_graph(reconstructed):
    if type(module).__name__ == "RoutedMoE":
      module.ragged_buffer_factor_override = float(config.first_phase_ragged_buffer_factor)
      n_moe += 1
  max_logging.log(
      f"first-phase graphdef: ragged_buffer_factor_override={config.first_phase_ragged_buffer_factor} "
      f"on {n_moe} RoutedMoE"
  )
  jit_model_first_phase, _ = nnx.split(reconstructed)
  del reconstructed, _
  gc.collect()
  return jit_model_first_phase


def aot_compile_step(p_step, lower_args, compiler_options=None, prefix=""):
  """Lowers and compiles p_step ahead of time (warms the executable cache) and prints its memory stats."""
  return train_utils.aot_compile_step(p_step, lower_args, compiler_options=compiler_options, prefix=prefix)


def make_synthetic_batch(config, shaped_batch, seed=0):
  """Materializes a batch with the keys, shapes, dtypes and shardings of `shaped_batch` (ShapeDtypeStructs) without
  touching the dataset: token ids are drawn from jax.random.PRNGKey(seed), positions are an arange over the sequence
  axis, segmentations and other integer fields are ones, float fields are zeros. Built inside one jit whose
  out_shardings are the structs' shardings, so the result is a global array like the loader's device_put batch."""
  names = sorted(shaped_batch)
  seq_len = int(getattr(config, "max_target_length", 0))

  def _seq_axis(shape):
    axes = [i for i, n in enumerate(shape) if n == seq_len and i > 0]
    return axes[0] if axes else len(shape) - 1

  def _gen(key):
    out = {}
    keys = jax.random.split(key, len(names))
    for sub_key, name in zip(keys, names):
      shape, dtype = shaped_batch[name].shape, shaped_batch[name].dtype
      if name in ("inputs", "targets"):
        out[name] = jax.random.randint(sub_key, shape, 0, max(int(config.vocab_size), 1), dtype=dtype)
      elif name.endswith("_position"):
        out[name] = jax.lax.broadcasted_iota(dtype, shape, _seq_axis(shape))
      elif jnp.issubdtype(dtype, jnp.floating):
        out[name] = jnp.zeros(shape, dtype)
      else:
        out[name] = jnp.ones(shape, dtype)
    return out

  out_shardings = {name: getattr(shaped_batch[name], "sharding", None) for name in names}
  return jax.jit(_gen, out_shardings=out_shardings)(jax.random.PRNGKey(seed))


def _array_leaf_ids(tree):
  return {id(leaf) for leaf in jax.tree_util.tree_leaves(tree) if isinstance(leaf, jax.Array)}


def _delete_outputs(outputs, keep_ids):
  """Frees the device buffers of a warmup program's outputs, except leaves that are the kept (real) state's arrays
  (jit may forward an unchanged input to its output)."""
  for leaf in jax.tree_util.tree_leaves(outputs):
    if isinstance(leaf, jax.Array) and id(leaf) not in keep_ids and not leaf.is_deleted():
      leaf.delete()


def warmup_programs(
    programs, state, mesh, train_rules, eval_rules, train_batch, eval_batch, rng_args=(), copy_train_state=False
):
  """warmup_programs_in_init: executes each program once through its jit (the same dispatch path as the loop, so
  step 0 hits the jit cache and the executable is loaded) under the loop's mesh / logical-axis-rule contexts.

  programs: list of (name, kind, p_step) with kind "train" or "eval"; entries whose p_step is None are skipped.
  The real `state` is never modified: eval programs and non-donating train programs cannot change their inputs;
  when copy_train_state is True (train programs donate the state) each train program gets a fresh copy of it.
  Every output (new state, metrics, routed-bias updates) is discarded. Returns {name: wall seconds}.
  """
  keep_ids = _array_leaf_ids(state)
  timings = {}
  for name, kind, p_step in programs:
    if p_step is None:
      continue
    rules, batch = (train_rules, train_batch) if kind == "train" else (eval_rules, eval_batch)
    if batch is None:
      max_logging.log(f"warmup_programs_in_init: skipping {name} (no synthetic {kind} batch)")
      continue
    start = time.perf_counter()
    with jax.set_mesh(mesh), logical_axis_rules(rules):
      arg_state = state
      if kind == "train" and copy_train_state:
        arg_state = jax.tree_util.tree_map(lambda x: x.copy() if isinstance(x, jax.Array) else x, state)
      outputs = p_step(arg_state, batch, *rng_args)
      jax.block_until_ready(outputs)
    timings[name] = time.perf_counter() - start
    _delete_outputs(outputs, keep_ids)
    if arg_state is not state:
      _delete_outputs(arg_state, keep_ids)
    del outputs, arg_state
    max_logging.log(f"warmup_programs_in_init: {name} ({kind}) {timings[name]:.3f} s")
  gc.collect()
  return timings


def start_run_clock(config, start_step, warmup_fn=None, barrier_fn=None, python_vars=None):
  """Logs init_print, then (warmup_programs_in_init) runs warmup_fn and a cross-host barrier, then init_stop,
  run_start and block_start. With warmup_fn None the sequence is the original init_print, init_stop, run_start,
  block_start. mllog writes only on jax.process_index() == 0; the barrier makes every host leave init together, so
  run_start (process 0) sits right before every host's first step."""
  mllog_utils.init_print(config)
  if warmup_fn is not None:
    start = time.perf_counter()
    warmup_fn()
    warmed = time.perf_counter()
    if barrier_fn is None:
      barrier_fn = lambda: multihost_utils.sync_global_devices("warmup_programs_in_init")  # pylint: disable=unnecessary-lambda-assignment
    barrier_fn()
    done = time.perf_counter()
    max_logging.log(
        f"warmup_programs_in_init: warmup {warmed - start:.3f} s, barrier wait {done - warmed:.3f} s "
        f"(process {jax.process_index()})"
    )
    if python_vars is not None:
      python_vars["last_step_completion"] = datetime.datetime.now()
  mllog_utils.init_stop()
  mllog_utils.run_start()
  mllog_utils.block_start(config, start_step)


def train_loop(config, recorder, state=None, elastic_retry_cache=None):
  """Main Training loop.

  Args:
    config: Config object.
    recorder: Goodput recorder.
    state: Optional initial train state.
    elastic_retry_cache: Optional `elastic_utils.RetryCache`. An elastic retry on the same slices reuses the setup and the
      compiled steps cached in it instead of building them again.

  Returns:
    The final train state.
  """
  (
      init_rng,
      checkpoint_manager,
      state_mesh_shardings,
      model,
      mesh,
      learning_rate_schedule,
      data_iterator,
      data_loader,
      rampup_manager,
      eval_data_iterator,
      state,
  ) = train_utils.setup_train_loop(config, recorder, elastic_retry_cache=elastic_retry_cache)

  # Throttling is applied only if configured (dcn_bandwidth_limit is set).
  # The default flag value is empty, meaning no throttling is applied by default.
  train_utils.maybe_apply_dcn_throttling(config)

  start_step = get_first_step(model, state)  # this is the start_step for training
  train_utils.validate_completed_steps(start_step, config.steps)

  jit_model_dropless = None
  jit_model_eval = None
  jit_model_first_phase = None

  if config.enable_diloco:
    # state is the DiLoCoTrainState; `model` is already the TrainStateNNX graphdef the inner step needs.
    jit_model = model
  else:
    jit_model, state = nnx.split(state)
    if config.moe_dropless_fallback == "step":
      jit_model_dropless = build_dropless_graphdef(config, jit_model, state)
      jit_model_first_phase = build_first_phase_graphdef(config, jit_model, state)
    jit_model_eval = build_eval_graphdef(config, jit_model, state)

  if config.enable_diloco:
    # jit_train_and_eval_step strips the leading 'diloco' axis from
    # state_mesh_shardings.inner_state and derives single-replica nnx.State
    # param shardings for the inner train_step.
    params_shardings = None
  else:
    params_shardings, state_mesh_shardings = sharding.maybe_update_params_sharding_with_opt(config, state_mesh_shardings)

  # Jit the train and eval steps, or reuse the ones compiled by the previous elastic attempt. A pause/resume retry
  # comes back on the same slices, so the compiled programs still fit and the retrace, lowering and compile are
  # skipped. After a replica resize the cache has been emptied, so the steps are compiled again for the new mesh.
  p_train_step, p_eval_step = elastic_utils.get_or_build(
      elastic_retry_cache,
      "train_and_eval_step",
      functools.partial(
          train_utils.jit_train_and_eval_step,
          config,
          jit_model,
          mesh,
          state,
          state_mesh_shardings,
          train_step,
          eval_step,
          eval_data_iterator,
          params_shardings,
      ),
  )

  if jit_model_eval is not None and p_eval_step is not None:
    # eval_ragged_buffer_factor > 0: the eval program uses its own graphdef (RoutedMoE ragged_buffer_factor_override).
    p_eval_step = train_utils.jit_eval_step(
        config,
        jit_model_eval,
        state_mesh_shardings,
        sharding.get_input_data_sharding(config, mesh, rules=config.logical_axis_rules_for_eval),
        eval_step,
    )

  p_train_step_dropless = None
  p_eval_step_dropless = None
  if jit_model_dropless is not None:
    p_train_step_dropless, p_eval_step_dropless = train_utils.jit_train_and_eval_step(
        config,
        jit_model_dropless,
        mesh,
        state,
        state_mesh_shardings,
        train_step,
        eval_step=eval_step,
        eval_data_iterator=eval_data_iterator,
        params_shardings=params_shardings,
    )

  p_train_step_first_phase = None
  if jit_model_first_phase is not None:
    p_train_step_first_phase, _ = train_utils.jit_train_and_eval_step(
        config,
        jit_model_first_phase,
        mesh,
        state,
        state_mesh_shardings,
        train_step,
        params_shardings=params_shardings,
    )

  # Do not enter the legacy `mesh` context manager here: the training loop calls
  # p_train_step without it, and the mismatch in jit's tracing-cache key would
  # cause train_step to be traced and compiled a second time on the first step.
  precompiled_train = False
  precompiled_eval = False
  shaped_eval_batch = None
  with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
    data_sharding = sharding.get_input_data_sharding(config, mesh)
    shaped_batch = maxtext_utils.get_shaped_batch(config, batch_sharding=data_sharding)
    if config.shard_optimizer_over_data:
      # NNX: reshard state so params match the data-sharded in_shardings (Zero-1 layout)
      state = sharding.reshard_train_state(state, state_mesh_shardings, config.enable_single_controller)
    if config.enable_diloco:
      # The DiLoCo train step takes (state, batch, rng), like the inner NNX step.
      lower_args = (state, shaped_batch, init_rng)
    else:
      lower_args = (state, shaped_batch)
    maxtext_utils.maybe_dump_jaxpr(config, p_train_step, lower_args)
    if config.compiled_trainstep_file == "" and not jax.config.jax_enable_pgle:
      # Compile only when there is no pre-compiled file loaded. With AutoPGLE, an
      # ahead-of-time compiled executable can never be reused by the dispatch path
      # (the active PGLE profiler is part of JAX's executable cache key), so this
      # compile would only add a third full compilation on top of the profiling
      # compile and the FDO recompile; skip it and its memory stats.
      compiler_options = max_utils.parse_libtpu_flags_to_dict(config.compile_xla_flags)
      # A `constant_padded` resize that raised the per-device batch must fit in HBM; otherwise the attempt is
      # restarted with the per-device batch bounded (see `get_train_func`). XLA may already run out of HBM inside
      # the compile, so the compile itself is part of the check. The dropless and first-phase programs run with the
      # same raised per-device batch (and the dropless one has larger MoE buffers), so they are checked too.
      elastic_utils.compile_and_check_hbm_budget(
          config, lambda: aot_compile_step(p_train_step, lower_args, compiler_options, prefix="train")
      )
      precompiled_train = True
      if p_train_step_dropless is not None:
        # Precompile the dropless retry program here so no compile happens inside the timed loop.
        elastic_utils.compile_and_check_hbm_budget(
            config,
            lambda: aot_compile_step(p_train_step_dropless, lower_args, compiler_options, prefix="train_dropless"),
        )
      if p_train_step_first_phase is not None:
        elastic_utils.compile_and_check_hbm_budget(
            config,
            lambda: aot_compile_step(p_train_step_first_phase, lower_args, compiler_options, prefix="train_first_phase"),
        )
    elif jax.config.jax_enable_pgle and elastic_utils.hbm_preflight_nominal_batch(config) is not None:
      max_logging.log(
          "Elastic utils: skipping the HBM pre-flight check of the raised per_device_batch_size"
          f" {config.per_device_batch_size} (nominal {config.elastic_nominal_per_device_batch_size}) because AutoPGLE"
          " skips the ahead-of-time compile; an out-of-memory step will fail at the first train step. Set"
          " elastic_max_per_device_batch_size to a per-device batch known to fit in HBM to avoid this."
      )

  if p_eval_step is not None:
    # Also used by warm_eval_input_reshard_before_run_start, which applies with a pre-compiled train step too.
    with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules_for_eval):
      data_sharding_eval = sharding.get_input_data_sharding(config, mesh, rules=config.logical_axis_rules_for_eval)
      shaped_eval_batch = maxtext_utils.get_shaped_batch(config, batch_sharding=data_sharding_eval, is_eval=True)
  # Ahead-of-time compile the evaluation step alongside the training step to
  # warm up the XLA executable cache and avoid JIT compilation pause on the
  # first eval step.
  if p_eval_step is not None and config.compiled_trainstep_file == "" and not jax.config.jax_enable_pgle:
    with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules_for_eval):
      compiler_options = max_utils.parse_libtpu_flags_to_dict(config.compile_xla_flags)
      if config.enable_diloco:
        eval_lower_args = (state, shaped_eval_batch, init_rng)
      else:
        eval_lower_args = (state, shaped_eval_batch)
      aot_compile_step(p_eval_step, eval_lower_args, compiler_options, prefix="eval")
      precompiled_eval = True
      if p_eval_step_dropless is not None:
        aot_compile_step(p_eval_step_dropless, eval_lower_args, compiler_options, prefix="eval_dropless")
  prof = profiler.Profiler(config, offset_step=start_step, mesh=mesh)
  metric_logger_instance = metric_logger.MetricLogger(
      config=config, learning_rate_schedule=learning_rate_schedule, start_step=start_step
  )

  # Write train config params, num model params, and XLA flags to tensorboard
  if config.enable_diloco:
    setup_params = state.params  # DiLoCoTrainState.params: the outer (global) params
  else:
    _, setup_params, _ = nnx.split(state.model, nnx.Param, ...)
  metric_logger_instance.write_setup_info_to_tensorboard(setup_params)

  elastic_utils.record_elastic_reinit_end()

  # Initialize dictionaries for refactored iteration
  jax_device_state = {
      "state": state,
      "init_rng": init_rng,
      "mesh": mesh,
      "state_mesh_shardings": state_mesh_shardings,
      "p_train_step": p_train_step,
      "p_train_step_dropless": p_train_step_dropless,
      "p_train_step_first_phase": p_train_step_first_phase,
      "p_eval_step": p_eval_step,
      "p_eval_step_dropless": p_eval_step_dropless,
      "model": model,
  }

  python_vars = {
      "step": start_step,
      "last_step_completion": datetime.datetime.now(),
      "data_loader": data_loader,
      "rampup_manager": rampup_manager,
      "recorder": recorder,
      "checkpoint_manager": checkpoint_manager,
      "data_iterator": data_iterator,
      "eval_data_iterator": eval_data_iterator,
      "metric_logger_instance": metric_logger_instance,
      "prof": prof,
  }

  immutable_data = {
      "config": config,
      "logical_axis_rules_for_train": config.logical_axis_rules,
      "logical_axis_rules_for_eval": config.logical_axis_rules_for_eval,
      "shard_optimizer_over_data": config.shard_optimizer_over_data,
      "shard_mode": config.shard_mode,
      "steps": config.steps,
      "eval_interval": config.eval_interval,
      "eval_steps": config.eval_steps,
      "eval_start_step": config.eval_start_step,
      "save_checkpoint_on_completion": config.save_checkpoint_on_completion,
      "start_step": start_step,
      "dump_hlo": config.dump_hlo,
      "dump_step": config.dump_step,
      "dump_hlo_local_dir": config.dump_hlo_local_dir,
      "dump_hlo_gcs_dir": config.dump_hlo_gcs_dir,
      "dump_hlo_module_name": config.dump_hlo_module_name,
      "dump_hlo_delete_local_after": config.dump_hlo_delete_local_after,
      "dump_hlo_upload_all": config.dump_hlo_upload_all,
  }

  warmup_fn = None
  if getattr(config, "warmup_programs_in_init", False):
    if not (precompiled_train or precompiled_eval):
      max_logging.log("warmup_programs_in_init: no precompiled program (compiled_trainstep_file or AutoPGLE); skipped")
    else:
      warmup_list = []
      if precompiled_train:
        warmup_list += [
            ("train", "train", p_train_step),
            ("train_first_phase", "train", p_train_step_first_phase),
        ]
        if config.warmup_skip_train_dropless:
          if p_train_step_dropless is not None:
            max_logging.log("warmup_programs_in_init: skipping train_dropless (warmup_skip_train_dropless=True)")
        else:
          warmup_list.append(("train_dropless", "train", p_train_step_dropless))
      if precompiled_eval:
        warmup_list += [("eval", "eval", p_eval_step), ("eval_dropless", "eval", p_eval_step_dropless)]
      # Same shardings as the loop's batches: the loader's device_put sharding for train, the eval rules for eval.
      base_train_sharding = getattr(data_loader, "input_data_shardings", None) or data_sharding
      train_batch_sharding = sharding.get_input_batch_sharding(config, base_train_sharding, shaped_batch.keys())
      train_shaped = {
          k: jax.ShapeDtypeStruct(
              v.shape,
              v.dtype,
              sharding=train_batch_sharding[k] if isinstance(train_batch_sharding, dict) else train_batch_sharding,
          )
          for k, v in shaped_batch.items()
      }
      warmup_train_batch = make_synthetic_batch(config, train_shaped, seed=0) if precompiled_train else None
      warmup_eval_batch = make_synthetic_batch(config, shaped_eval_batch, seed=1) if precompiled_eval else None
      # train_step always donates the state (maxtext_utils.get_functional_train_with_signature, including under
      # moe_dropless_fallback="step", which rolls back in-graph), so each warmed train program gets a copy.
      copy_train_state = True
      # pylint: disable=not-callable
      warmup_rng_args = (jax.jit(jax.random.fold_in)(init_rng, start_step),) if config.enable_diloco else ()

      def _run_warmup():
        warmup_programs(
            warmup_list,
            state,
            mesh,
            config.logical_axis_rules,
            config.logical_axis_rules_for_eval,
            warmup_train_batch,
            warmup_eval_batch,
            rng_args=warmup_rng_args,
            copy_train_state=copy_train_state,
        )

      warmup_fn = _run_warmup

  _job_completed_gracefully = False
  te_moe_overflow_window = []
  try:
    train_utils.prepare_before_run_start(
        config,
        state,
        learning_rate_schedule,
        start_step,
        mesh,
        data_loader,
        shaped_batch,
        shaped_eval_batch=shaped_eval_batch,
    )
    python_vars["last_step_completion"] = datetime.datetime.now()

    start_run_clock(config, start_step, warmup_fn=warmup_fn, python_vars=python_vars)

    # Inside the timed region: overlap the eval pipeline's file reads with the first training steps.
    python_vars["eval_prefill_thread"] = None
    if config.eval_cache_prefill_in_background and eval_data_iterator is not None:
      python_vars["eval_prefill_thread"] = train_utils.start_eval_cache_prefill(eval_data_iterator)

    # Using while loop to allow for potential dynamic 'steps' adjustment in future
    while python_vars["step"] < immutable_data["steps"]:
      step = python_vars["step"]
      metrics = training_loop_iteration(
          jax_device_state, python_vars, immutable_data, elastic_retry_cache=elastic_retry_cache
      )
      python_vars["step"] += 1

      if getattr(config, "te_moe_block", False):
        te_moe_overflow_window.append(
            (
                int(step),
                metrics["scalar"]["learning/te_moe_capacity_overflow"],
                metrics["scalar"]["learning/te_moe_max_total_recv_tokens"],
                metrics["scalar"]["learning/te_moe_recv_capacity_per_rank"],
            )
        )
        check_overflow = (
            len(te_moe_overflow_window) == config.te_ep_overflow_check_every_n_steps or step == config.steps - 1
        )
        if check_overflow:
          checked_window = jax.device_get(tuple(te_moe_overflow_window))
          overflowing_steps = [entry for entry in checked_window if bool(np.asarray(entry[1]))]
          te_moe_overflow_window.clear()
        else:
          overflowing_steps = []

        if overflowing_steps:
          overflow_step = overflowing_steps[0][0]
          observed = max(int(np.asarray(entry[2])) for entry in overflowing_steps)
          capacity = min(int(np.asarray(entry[3])) for entry in overflowing_steps)
          prof.deactivate()
          message = (
              "TE MoE receive capacity overflow at training step "
              f"{overflow_step} (detected at the {config.te_ep_overflow_check_every_n_steps}-step "
              f"check ending at step {step}): "
              f"observed padded receive demand {observed} exceeds "
              f"recv_capacity_per_rank {capacity} "
              f"(ragged_buffer_factor={config.ragged_buffer_factor}). "
              "The optimizer update was skipped; increase ragged_buffer_factor, "
              "or set it to -1 to reserve worst-case dropless capacity."
          )
          max_logging.error(message)
          raise RuntimeError(message)

    # Unpack state for post-loop actions
    state = jax_device_state["state"]

    if immutable_data["save_checkpoint_on_completion"]:
      checkpointing.maybe_save_checkpoint(checkpoint_manager, state, config, data_iterator)

    if checkpoint_manager is not None:
      # in case the last checkpoint_period checkpoint is still in progress
      checkpointing.wait_until_finished(checkpoint_manager)
    _job_completed_gracefully = True
  except exceptions.StopTraining as e:
    prof.deactivate()
    max_logging.log(f"Training stopped: {str(e)}")
    if checkpoint_manager is not None:
      checkpointing.wait_until_finished(checkpoint_manager)
    _job_completed_gracefully = True
  finally:
    try:
      # Flush before run_stop: the last buffered step still owes a tracked_stats event, and the
      # reference log ends at run_stop. Not enforced by the 6.0 compliance checker.
      metric_logger_instance.flush_metrics_and_cleanup()
      if _job_completed_gracefully:
        record_goodput(recorder, RECORD_JOB_END_TIME)
        train_batch_size = config.logical_global_batch_size_to_train_on or config.global_batch_size_to_train_on
        samples_count = (python_vars["step"] - immutable_data["start_step"]) * train_batch_size
        # Only reached when eval never hit target_eval_loss; a converged run already
        # logged RUN_STOP with status "success" from eval_stop.
        mllog_utils.run_stop(status="aborted", current_epoch_num=samples_count, step=python_vars["step"])
      train_utils.maybe_cleanup_dcn_throttling(config)
    finally:
      _cleanup_train_loop_resources(python_vars, wait_for_checkpoints=_job_completed_gracefully)

  return state


def _close_checkpoint_manager_gracefully(active_checkpoint_manager: checkpointing.CheckpointManager) -> None:
  """Waits for pending saves and closes the checkpoint manager, logging any cleanup errors."""
  try:
    checkpointing.wait_until_finished(active_checkpoint_manager)
  except Exception as e:  # pylint: disable=broad-exception-caught
    max_logging.log(f"CLEANUP: error waiting for checkpoint manager: {e}")
  finally:
    try:
      active_checkpoint_manager.close()
    except Exception as e:  # pylint: disable=broad-exception-caught
      max_logging.log(f"CLEANUP: error closing checkpoint manager: {e}")


def _cleanup_train_loop_resources(python_vars: dict[str, Any], wait_for_checkpoints: bool) -> None:
  """Waits for/closes the checkpoint manager on graceful exit and closes train_loop iterators."""
  try:
    active_checkpoint_manager = python_vars["checkpoint_manager"] if wait_for_checkpoints else None
    if active_checkpoint_manager is not None:
      _close_checkpoint_manager_gracefully(active_checkpoint_manager)
  finally:
    multihost_dataloading.close_iterators((python_vars["data_iterator"], python_vars["eval_data_iterator"]))


def initialize(argv: Sequence[str]) -> tuple[pyconfig.HyperParameters, Any]:
  """Initialization of hyperparameters and utilities"""
  pathwaysutils.initialize()
  jax.config.update("jax_default_prng_impl", "unsafe_rbg")
  if _TF_AVAILABLE:
    # TF allocates extraneous GPU memory when using TFDS data
    # this leads to CUDA OOMs. WAR for now is to hide GPUs from TF
    tf.config.set_visible_devices([], "GPU")
  if "xla_tpu_spmd_rng_bit_generator_unsafe" not in os.environ.get("LIBTPU_INIT_ARGS", ""):
    os.environ["LIBTPU_INIT_ARGS"] = (
        os.environ.get("LIBTPU_INIT_ARGS", "") + " --xla_tpu_spmd_rng_bit_generator_unsafe=true"
    )
  # TODO: ensure missing mandatory fields in base.yml are filled in in argv,
  # or fill in here
  config = pyconfig.initialize(argv)
  max_utils.print_system_information()
  train_utils.validate_train_config(config)
  gpu_collective_overlap_pass.register()
  jax.config.update("jax_default_prng_impl", config.prng_impl)
  jax.config.update("jax_use_shardy_partitioner", config.shardy)
  jax.config.update("jax_remove_size_one_mesh_axis_from_type", config.remove_size_one_mesh_axis_from_type)
  os.environ["TFDS_DATA_DIR"] = config.dataset_path or ""
  vertex_tensorboard_manager = VertexTensorboardManager()
  if config.use_vertex_tensorboard or os.environ.get("UPLOAD_DATA_TO_TENSORBOARD"):
    vertex_tensorboard_manager.configure_vertex_tensorboard(config)

  if config.te_comm_gemm_overlap != TeCommGemmOverlapPolicy.DISABLED:
    max_utils.bootstrap_transformer_engine_cgemm(config)

  # Create the Goodput recorder
  mllog_utils.init_start(config)
  recorder = create_goodput_recorder(config)

  return config, recorder


def run(config, recorder, elastic_retry_cache=None):
  """Run the job given hyperparameters and utilities."""
  with (
      max_utils.maybe_get_transformer_engine_context(config),
      profiler.nnx_named_scope_context(),
  ):
    if config.enable_threaded_diloco:
      threaded_diloco.run_threaded_diloco(config, recorder, train_step, eval_step)
    else:
      train_loop(config, recorder, elastic_retry_cache=elastic_retry_cache)


def get_train_func(config, recorder, argv):
  """Returns the train function, wrapping in elastic_retry if elastic training is enabled."""
  if config.elastic_enabled:
    max_logging.log("Elastic utils: Elastic training enabled.")

    # Setup that an elastic retry on the same slices can reuse: the `initialize` result, the mesh, the abstract
    # model and the jitted steps. `elastic_retry` turns it on for the run and empties it when the slices change,
    # so a pause/resume retry reuses everything and a replica resize rebuilds everything. It is shared by
    # `elastic_retry` and the attempts it runs, and is passed down to `train_loop` and `setup_train_loop`. It
    # can't live in the config: the config built for an attempt is itself one of the cached objects.
    elastic_retry_cache = elastic_utils.RetryCache()
    # Snapshot mode (`elastic_backup_kind: snapshot`): the snapshotter keeps the latest copy of the train state in
    # host memory across attempts. It is not a cache entry, so a slice change never clears it. None otherwise.
    elastic_retry_cache.snapshotter = snapshotting.create_snapshotter(config)

    def on_elastic_event(scale_up):
      elastic_utils.record_elastic_event_start(recorder, scale_up=scale_up)
      if elastic_retry_cache.snapshotter is not None and not scale_up:
        # A save that was running when the slice went down may be stuck on it; start over with a new snapshotter
        # that keeps the last completed snapshot. Before a scale-up nothing is in flight: `maybe_back_up_and_scale_up`
        # waited for the last save.
        elastic_retry_cache.snapshotter = snapshotting.reset_snapshotter(elastic_retry_cache.snapshotter)

    def on_slices_ready():
      elastic_utils.record_elastic_wait_end_and_reinit_start(recorder)

    def elastic_train_wrapper(argv: Sequence[str]) -> None:
      """Wrapper for elastic training initializes variables and runs the train loop."""
      while True:
        # Reuse the config and goodput recorder from the previous attempt if it ran on the same slices. After a
        # replica resize `initialize` runs again so the config picks up the new slice count, plus any overrides
        # recorded by earlier attempts (e.g. the per-device batch bound below).
        attempt_argv = [*argv, *elastic_retry_cache.config_overrides]
        elastic_config, elastic_recorder = elastic_utils.get_or_build(
            elastic_retry_cache, "initialize", functools.partial(initialize, attempt_argv)
        )
        try:
          run(
              elastic_config,
              elastic_recorder,
              elastic_retry_cache=elastic_retry_cache,
          )
          return
        except elastic_utils.HbmBudgetExceededError as e:
          # The resize raised the per-device batch beyond what fits in HBM. Rebuild the attempt on the same slices
          # with the per-device batch bounded to its nominal value, so only the accumulation steps grow. This is not
          # an elastic event: no retry is consumed and the slices don't change.
          override = elastic_utils.hbm_budget_override(e.nominal_per_device_batch_size)
          if not elastic_retry_cache.add_config_override(override):
            raise
          max_logging.log(f"Elastic utils: {e}")
          elastic_utils.cleanup_iterators()

    # Every attempt goes through `elastic_train_wrapper`; the cache decides how much of it is skipped.
    train_func = elastic_utils.elastic_retry(
        config,
        callback_fn=on_elastic_event,
        pre_callback_fn=on_slices_ready,
        retry_cache=elastic_retry_cache,
    )(functools.partial(elastic_train_wrapper, argv=argv))
  else:
    # Use the already initialized variables
    def train_func():
      run(config, recorder)

  return train_func


def main(argv: Sequence[str]) -> None:
  config, recorder = initialize(argv)
  record_goodput(recorder, RECORD_JOB_START_TIME)
  train_func = get_train_func(config, recorder, argv)
  with maybe_monitor_goodput(config):
    train_func()


if __name__ == "__main__":
  app.run(main)
