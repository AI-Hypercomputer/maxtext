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

"""Token-sharded output head and cross-entropy tail for V-shape pipeline schedules."""

from collections.abc import Mapping
import dataclasses
import functools
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh

from maxtext.common.common_types import (
    Config,
    DecoderBlockType,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_PREFILL,
    MODEL_MODE_TRAIN,
    ShardMode,
)
from maxtext.layers import fsdp_prefetch, mhc, zbv_ops
from maxtext.layers.embeddings import attend_on_embedding
from maxtext.utils import max_utils, sharding
from maxtext.utils.sharding import create_sharding


@dataclasses.dataclass(frozen=True)
class PipelineTail:
  """Per-microbatch output head and loss contract for V-shape pipeline schedules.

  Attributes:
    module: Token-wise NNX head+loss module called as
      `module(y_rows, batch_rows) -> (loss_mb, metrics_mb)`, where `y_rows` has
      shape `[num_stages * microbatch_size, seq_len // num_stages, *feat]`.
    batch: Full-pipeline-batch target tensors (`targets`, `targets_segmentation`),
      each shaped `[micro_batch_size_to_train_on, max_target_length]`.
    loss_scale: Scalar factor multiplying each microbatch loss (`1.0` under manual
      gradient accumulation, otherwise `1.0 / (total_weights + EPS)`).
    lb_loss_scale: Cotangent weight injected into each pipelined layer/microbatch
      `moe_lb_loss` during backward (`0.0` when load-balance loss is disabled).
  """

  module: nnx.Module
  batch: Mapping[str, jax.Array]
  loss_scale: jax.Array | float = 1.0
  lb_loss_scale: jax.Array | float = 0.0


def one_hot_targets(targets: jax.Array, config: Config, mesh: Mesh) -> jax.Array:
  """Expands integer targets into the one-hot matrix matching the LM head layout."""
  if not getattr(config, "lm_head_fsdp_as_vocab_tp", False):
    return jax.nn.one_hot(targets, config.vocab_size)
  return sharding.vocab_parallel_one_hot(
      targets,
      config.vocab_size,
      mesh,
      sharding.lm_head_logical_axes(vocab_parallel=True)[2],
      config.shard_mode,
  )


def masked_token_xent_sums(
    logits: jax.Array,
    targets: jax.Array,
    targets_segmentation: jax.Array,
    config: Config,
    mesh: Mesh,
    *,
    targets_loss_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Computes masked cross-entropy (including z-loss) and z-loss token sums.

  Args:
    logits: Unnormalized vocabulary logits `[batch_rows, seq_cols, vocab_size]`.
    targets: Integer target token IDs `[batch_rows, seq_cols]`.
    targets_segmentation: Non-zero mask for valid target tokens `[batch_rows, seq_cols]`.
    config: Model configuration.
    mesh: JAX device mesh.
    targets_loss_mask: Optional explicit boolean/0-1 mask overriding
      `targets_segmentation != 0` (used by block-diffusion objectives).

  Returns:
    `(xent_sum, z_loss_sum)` where `xent_sum` already includes the auxiliary z-loss
    term weighted by `config.z_loss_multiplier`.
  """
  oh_targets = one_hot_targets(targets, config, mesh)
  xent, z_loss = max_utils.cross_entropy_with_logits(logits, oh_targets, z_loss=config.z_loss_multiplier)

  if not zbv_ops.is_shard_local():
    xent = sharding.maybe_shard_with_logical(
        xent,
        ("activation_embed_and_logits_batch", "activation_length"),
        mesh,
        config.shard_mode,
        debug_sharding=config.debug_sharding,
    )
    z_loss = sharding.maybe_shard_with_logical(
        z_loss,
        ("activation_embed_and_logits_batch", "activation_length"),
        mesh,
        config.shard_mode,
        debug_sharding=config.debug_sharding,
    )

  mask = (targets_segmentation != 0) if targets_loss_mask is None else targets_loss_mask
  xent = xent * mask
  z_loss = z_loss * mask
  return jnp.sum(xent), jnp.sum(z_loss)


def _reduce_mhc_streams_fn(config: Config, y: jax.Array, hc_head: nnx.Module | None = None) -> jax.Array:
  """Collapses a 4D mHC hidden state down to 3D when mHC expansion is active."""
  if getattr(config, "mhc_expansion_rate", 1) <= 1 or y.ndim < 4:
    return y
  if hc_head is not None:
    return hc_head(y)
  _, mhc_reduce_fn = mhc.get_functions(config.mhc_expansion_rate)
  return mhc_reduce_fn(y)


def apply_decoder_norm_fn(
    config: Config,
    mesh: Mesh,
    decoder_norm: nnx.Module,
    y: jax.Array,
    *,
    hc_head: nnx.Module | None = None,
    reduce_mhc: bool = True,
) -> jax.Array:
  """Applies the decoder final normalization to a hidden state tensor."""
  if reduce_mhc:
    y = _reduce_mhc_streams_fn(config, y, hc_head=hc_head)
  if config.shard_mode == ShardMode.EXPLICIT and not zbv_ops.is_shard_local():
    batch_axis = (
        "activation_embed_and_logits_batch"
        if getattr(config, "using_pipeline_parallelism", False)
        else "activation_batch"
    )
    norm_out_sharding = create_sharding(
        mesh,
        (batch_axis, "activation_length", "activation_embed"),
    )
  else:
    norm_out_sharding = None
  return decoder_norm(y, out_sharding=norm_out_sharding)


def apply_output_head_fn(
    config: Config,
    mesh: Mesh,
    decoder_norm: nnx.Module,
    dropout: nnx.Module,
    logits_dense: nnx.Module | None,
    shared_embedding: nnx.Module | None,
    y: jax.Array,
    deterministic: bool,
    model_mode: str,
    *,
    lm_head_axes: tuple[Any, Any, Any] | None = None,
    hc_head: nnx.Module | None = None,
    normalize_y: bool = True,
    reduce_mhc: bool = True,
) -> jax.Array:
  """Applies final normalization, dropout, and tied or untied LM head projection."""
  if reduce_mhc:
    y = _reduce_mhc_streams_fn(config, y, hc_head=hc_head)

  if normalize_y:
    y = apply_decoder_norm_fn(config, mesh, decoder_norm, y, hc_head=hc_head, reduce_mhc=False)
  y = dropout(y, deterministic=deterministic)

  if lm_head_axes is None:
    lm_head_axes = sharding.lm_head_logical_axes(
        getattr(config, "lm_head_fsdp_as_vocab_tp", False) and model_mode == MODEL_MODE_TRAIN
    )
  head_in_axes, _, head_out_axes = lm_head_axes
  is_local = zbv_ops.is_shard_local()
  if is_local:
    out_sharding = None
  elif model_mode in {MODEL_MODE_PREFILL, MODEL_MODE_AUTOREGRESSIVE}:
    out_sharding = create_sharding(mesh, (None, None, "activation_vocab"))
  else:
    out_sharding = create_sharding(mesh, head_out_axes)

  if config.logits_via_embedding:
    if shared_embedding is None:
      raise ValueError("shared_embedding is required when logits_via_embedding=True.")
    embedding_table = shared_embedding.embedding[...]
    attend_dtype = jnp.float32 if config.logits_dot_in_fp32 else config.dtype
    y_head, head_table = y, embedding_table
    if config.tie_lm_head_cotangents:
      y_head, head_table = max_utils.tie_cotangents(y, embedding_table)
    logits = attend_on_embedding(y_head, head_table, attend_dtype, config, out_sharding)

    if config.normalize_embedding_logits:
      logits = logits / jnp.sqrt(y.shape[-1])
    if config.final_logits_soft_cap:
      logits = logits / config.final_logits_soft_cap
      logits = jnp.tanh(logits) * config.final_logits_soft_cap
  else:
    if logits_dense is None:
      raise ValueError("logits_dense is required when logits_via_embedding=False.")
    if head_in_axes is not None and not is_local:
      y = sharding.maybe_shard_with_logical(
          y, head_in_axes, mesh, config.shard_mode, debug_sharding=config.debug_sharding
      )
    kernel_all_gather_fn = None
    if head_in_axes is None and not is_local and config.prefetch_fsdp_weights and config.shard_mode == ShardMode.EXPLICIT:
      kernel_all_gather_fn = functools.partial(fsdp_prefetch.explicit_fsdp_weight, mesh=mesh)
    if config.tie_lm_head_cotangents:
      head_graphdef, head_state = nnx.split(logits_dense)
      y_head, head_state = max_utils.tie_cotangents(y, head_state)
      logits = nnx.merge(head_graphdef, head_state)(
          y_head, out_sharding=out_sharding, kernel_all_gather_fn=kernel_all_gather_fn
      )
    else:
      logits = logits_dense(y, out_sharding=out_sharding, kernel_all_gather_fn=kernel_all_gather_fn)

  if config.cast_logits_to_fp32:
    logits = logits.astype(jnp.float32)

  return logits


class PipelineTailHead(nnx.Module):
  """Token-wise output head and cross-entropy loss module for V-schedule tails."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      decoder_norm: nnx.Module,
      dropout: nnx.Module,
      logits_dense: nnx.Module | None = None,
      shared_embedding: nnx.Module | None = None,
      *,
      deterministic: bool = True,
      model_mode: str = MODEL_MODE_TRAIN,
      lm_head_axes: tuple[Any, Any, Any] | None = None,
      hc_head: nnx.Module | None = None,
      normalize_y: bool = True,
      reduce_mhc: bool = True,
  ):
    self.config = config
    self.mesh = mesh
    self.deterministic = deterministic
    self.model_mode = model_mode
    self.lm_head_axes = lm_head_axes
    self.normalize_y = normalize_y
    self.reduce_mhc = reduce_mhc

    self.decoder_norm = decoder_norm
    self.dropout = dropout
    if config.logits_via_embedding:
      if shared_embedding is None:
        raise ValueError("shared_embedding must be provided when logits_via_embedding=True.")
      self.logits_dense = None
      self.shared_embedding = shared_embedding
    else:
      if logits_dense is None:
        raise ValueError("logits_dense must be provided when logits_via_embedding=False.")
      self.logits_dense = logits_dense
      self.shared_embedding = None
    self.hc_head = hc_head

  def __call__(
      self,
      y_rows: jax.Array,
      batch_rows: Mapping[str, jax.Array],
  ) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Computes unscaled microbatch cross-entropy sum and detached summary sums."""
    logits = apply_output_head_fn(
        self.config,
        self.mesh,
        self.decoder_norm,
        self.dropout,
        self.logits_dense,
        self.shared_embedding,
        y_rows,
        self.deterministic,
        self.model_mode,
        lm_head_axes=self.lm_head_axes,
        hc_head=self.hc_head,
        normalize_y=self.normalize_y,
        reduce_mhc=self.reduce_mhc,
    )
    xent_sum, z_loss_sum = masked_token_xent_sums(
        logits,
        batch_rows["targets"],
        batch_rows["targets_segmentation"],
        self.config,
        self.mesh,
        targets_loss_mask=batch_rows.get("targets_loss_mask"),
    )
    metrics = {
        "xent_sum": jax.lax.stop_gradient(xent_sum),
        "z_loss_sum": jax.lax.stop_gradient(z_loss_sum),
    }
    return xent_sum, metrics


def num_moe_lb_loss_sites(config: Any) -> int:
  """Returns the number of decoder MoE layers that emit `moe_lb_loss`."""
  if getattr(config, "num_experts", 1) <= 1:
    return 0

  raw_block = getattr(config, "decoder_block", DecoderBlockType.DEFAULT)
  block = DecoderBlockType(raw_block) if isinstance(raw_block, str) else raw_block
  num_layers = int(config.num_decoder_layers)
  using_pp = bool(getattr(config, "using_pipeline_parallelism", False))
  real_pp = int(getattr(config, "real_pipeline_parallel_layers", -1))
  pp_layers = int(getattr(config, "pipeline_parallel_layers", num_layers))

  if block in {
      DecoderBlockType.MIXTRAL,
      DecoderBlockType.QWEN3_MOE,
      DecoderBlockType.QWEN3_CUSTOM_MOE,
      DecoderBlockType.QWEN3_NEXT,
      DecoderBlockType.QWEN3_5,
      DecoderBlockType.GEMMA4,
      DecoderBlockType.GPT_OSS,
  }:
    if using_pp and real_pp > 0:
      outside = max(0, num_layers - pp_layers)
      eff = outside + real_pp
      if block == DecoderBlockType.GPT_OSS and getattr(config, "scan_layers", False):
        eff *= max(1, int(getattr(config, "inhomogeneous_layer_cycle_interval", 1)))
      return eff
    return num_layers

  if block in {
      DecoderBlockType.DEEPSEEK,
      DecoderBlockType.MING,
      DecoderBlockType.HY4,
  }:
    first_dense = int(getattr(config, "first_num_dense_layers", 0))
    if using_pp and real_pp > 0:
      outside_moe = max(0, (num_layers - first_dense) - pp_layers)
      return outside_moe + real_pp
    return max(0, num_layers - first_dense)

  if block == DecoderBlockType.DEEPSEEK4:
    first_hash = int(getattr(config, "first_num_hash_layers", 0))
    return max(0, num_layers - first_hash)

  if block in {DecoderBlockType.LLAMA4, DecoderBlockType.ENVY}:
    step = getattr(config, "interleave_moe_layer_step", 0)
    if step is not None and int(step) > 0:
      return num_layers // int(step)
    return 0

  return 0
