# Copyright 2026 Google LLC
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

"""Module for decoder layers"""

# pylint: disable=arguments-differ
# pylint: disable=no-name-in-module

import functools
import inspect
import re
import types
from typing import Any
import warnings

from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
from jax.ad_checkpoint import checkpoint_name
from jax.experimental import xla_metadata
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common.common_types import (
    Config,
    DecoderBlockType,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_PREFILL,
    MODEL_MODE_TRAIN,
    MultimodalInput,
    ShardMode,
    VisionEncoderBlockType,
    get_weight_dtype,
    is_fp8_dtype,
    moe_qwag_flag,
)
from maxtext.configs.types import check_forced_routing_support
from maxtext.layers import attention_mla, linears, mhc, moe, normalizations, quantizations
from maxtext.layers import (
    batch_split,
    batch_split_auto,
    batch_split_inhomogeneous,
    fsdp_prefetch,
    fsdp_prefetch_inhomogeneous,
    nnx_scan,
)
from maxtext.layers.attn_res import _apply_attn_res, attn_res_num_buffer_slots, init_attn_res_buffer
from maxtext.layers.attentions import Attention
from maxtext.layers.embeddings import Embed, PositionalEmbedding, attend_on_embedding
from maxtext.layers.normalizations import RMSNorm
from maxtext.layers.pipeline import create_nnx_pipeline
from maxtext.layers.quantizations import AqtQuantization as Quant
from maxtext.models import (
    deepseek,
    deepseek4,
    deepseek41,
    deepseek_batchsplit,
    deepseek_batchsplit_fp8,
    envy,
    flint,
    gemma,
    gemma2,
    gemma3,
    gemma4,
    gemma4_small,
    glm5,
    gpt3,
    gpt_oss,
    hy4,
    kimi_k3,
    llama2,
    llama4,
    ming,
    mistral,
    mixtral,
    muir,
    muse_spark,
    olmo3,
    qwen2,
    qwen3,
    qwen3_5,
    qwen3_custom,
    simple_layer,
    weaver,
)

from maxtext.multimodal import utils as mm_utils
from maxtext.utils import index_share_utils, max_logging, max_utils, maxtext_utils, maxtext_utils_nnx, pipeline_utils, sharding
from maxtext.utils.sharding import create_sharding

# ------------------------------------------------------------------------------
# The network: Decoder Definitions
# ------------------------------------------------------------------------------

_FSDP_MESH_AXES = ("fsdp", "fsdp_transpose")
_GATHERED_FSDP_WEIGHT = "gathered_fsdp_weight"

# Decoder blocks scanned by NNXDecoder's generic branch whose scanned module is a block of
# `inhomogeneous_layer_cycle_interval` layers that takes vLLM's external KV caches as a tuple, one cache per layer.
_SCANNED_BLOCKS_WITH_PER_LAYER_KV_CACHES = (DecoderBlockType.GPT_OSS,)


def _drop_fsdp_mesh_axes(entry):
  """Return one PartitionSpec entry with the FSDP mesh axes removed."""
  if entry is None:
    return None
  if isinstance(entry, str):
    return None if entry in _FSDP_MESH_AXES else entry
  rest = tuple(a for a in entry if a not in _FSDP_MESH_AXES)
  if not rest:
    return None
  return rest[0] if len(rest) == 1 else rest


def _extend_remat_policy_with_name(policy, name):
  """Extends a remat `policy` so residuals tagged with `name` are saved on device."""
  keep = jax.checkpoint_policies.save_only_these_names(name)
  return keep if policy is None else jax.checkpoint_policies.save_from_both_policies(policy, keep)


def save_gathered_fsdp_weights_policy(policy):
  """Extend a remat policy so the hoisted FSDP weight gathers survive as residuals."""
  return _extend_remat_policy_with_name(policy, _GATHERED_FSDP_WEIGHT)


def _save_moe_combine_order_policy(policy):
  """Extends boolean/full remat `policy` so `moe_combine_order` is saved on device."""
  return _extend_remat_policy_with_name(policy, "moe_combine_order")


def hoist_fsdp_weight_gather(params, mesh, config):
  """Gather each FSDP-sharded layer kernel once, in compute dtype, at the top of a scan body.

  Left alone, the FSDP all-gather of a weight is emitted wherever the weight is first
  read, which under remat means once in the forward pass and again in the recomputed
  backward pass. Doing it explicitly here gives the gather a name, so the remat policy
  can keep the gathered value as a residual and the backward pass reads it instead of
  re-gathering. See `save_fsdp_gathered_weights` in base.yml.

  Numerics are unchanged: the only arithmetic difference is that the cast to
  `config.dtype` happens before the gather rather than inside the consuming dot, and
  only kernels (rank >= 2 float arrays) are touched, never the rank-1 norm scales.
  """
  if not config.save_fsdp_gathered_weights:
    return params

  def gathered(value, spec):
    """(pspec, cast value) for a kernel worth gathering here, or None to leave it be."""
    new_spec = tuple(_drop_fsdp_mesh_axes(e) for e in spec)
    if tuple(spec) == new_spec:
      return None
    if getattr(value, "ndim", 0) < 2 or not jnp.issubdtype(value.dtype, jnp.floating):
      return None
    # Every consumer casts its kernel to config.dtype before the dot, so doing it here
    # instead is arithmetically identical -- but it halves both the bytes on the wire
    # and the bytes the residual costs in HBM. That halving is what makes the residual
    # pay for itself: kept at f32 it is a wash (see the guide, section 4.11).
    return jax.sharding.PartitionSpec(*new_spec), jnp.asarray(value, config.dtype)

  if config.shard_mode == ShardMode.EXPLICIT:

    def hoist(x):
      if not hasattr(x, "shape") or getattr(x, "ndim", 0) < 2:
        return x
      spec = getattr(jax.typeof(x).sharding, "spec", None)
      if spec is None:
        return x
      out = gathered(x, tuple(spec))
      if out is None:
        return x
      pspec, value = out
      return checkpoint_name(jax.sharding.reshard(value, pspec), _GATHERED_FSDP_WEIGHT)

    return jax.tree.map(hoist, params)

  # Under shard_mode: auto jax.typeof(x).sharding.spec is all-None inside the traced
  # body, so the logical axis names have to be read off the nnx.Variable metadata and
  # lowered through the logical axis rules by hand.
  rules = sharding.get_logical_axis_rules() or config.logical_axis_rules

  def hoist_auto(x):
    if not isinstance(x, nnx.Variable) or x.type.__name__ == "_overwrite_with_gradient":
      return x
    metadata = x.get_metadata()
    # Same precedence `variable_to_logically_partitioned` uses, so both read the same names.
    names = next((metadata[k] for k in ("out_sharding", "sharding_names", "sharding") if metadata.get(k)), None)
    value = x.get_value()
    if not names or not hasattr(value, "shape") or len(names) != getattr(value, "ndim", 0):
      return x
    out = gathered(value, tuple(sharding.logical_to_mesh_axes(tuple(names), mesh, rules=rules)))
    if out is None:
      return x
    pspec, value = out
    pinned = jax.lax.with_sharding_constraint(value, jax.sharding.NamedSharding(mesh, pspec))
    return x.replace(checkpoint_name(pinned, _GATHERED_FSDP_WEIGHT))

  return jax.tree.map(hoist_auto, params, is_leaf=lambda x: isinstance(x, nnx.Variable))


class NNXDecoderLayer(nnx.Module):
  """
  Transformer decoder layer converted to NNX
  """

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      model_mode: str,
      quant: None | Quant = None,
      name: str = "decoder_layer",
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.model_mode = model_mode
    self.quant = quant

    cfg = self.config

    self.pre_self_attention_norm = RMSNorm(
        num_features=cfg.emb_dim,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        epsilon=cfg.normalization_layer_epsilon,
        kernel_axes=("norm",),
        rngs=rngs,
    )

    self.self_attention = Attention(
        config=self.config,
        num_query_heads=cfg.num_query_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        max_target_length=cfg.max_target_length,
        max_prefill_predict_length=cfg.max_prefill_predict_length,
        attention_kernel=cfg.attention,
        inputs_q_shape=(1, 1, cfg.emb_dim),
        inputs_kv_shape=(1, 1, cfg.emb_dim),
        mesh=mesh,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        dropout_rate=cfg.dropout_rate,
        float32_qk_product=cfg.float32_qk_product,
        float32_logits=cfg.float32_logits,
        quant=self.quant,
        kv_quant=quantizations.configure_kv_quant(cfg),
        prefill_cache_axis_order=tuple(map(int, cfg.prefill_cache_axis_order.split(","))),
        ar_cache_axis_order=tuple(map(int, cfg.ar_cache_axis_order.split(","))),
        compute_axis_order=tuple(map(int, cfg.compute_axis_order.split(","))),
        reshape_q=cfg.reshape_q,
        use_mrope=cfg.use_mrope,
        mrope_section=cfg.mrope_section,
        share_kv_projections=cfg.share_kv_projections,
        model_mode=model_mode,
        rngs=rngs,
    )

    self.mlp = linears.MlpBlock(
        in_features=cfg.emb_dim,
        intermediate_dim=cfg.mlp_dim,
        activations=cfg.mlp_activations,
        intermediate_dropout_rate=cfg.dropout_rate,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        model_mode=model_mode,
        config=cfg,
        quant=self.quant,
        mesh=self.mesh,
        rngs=rngs,
    )

    self.dropout = linears.Dropout(rate=cfg.dropout_rate, rngs=rngs, broadcast_dims=(-2,))

  def __call__(
      self,
      inputs,
      decoder_segment_ids,
      decoder_positions,
      deterministic,
      model_mode,
      previous_chunk=None,
      slot: None | int = None,
      kv_cache: jax.Array | None = None,
      attention_metadata: dict[str, Any] | None = None,
  ):
    cfg = self.config
    mesh = self.mesh
    _maybe_shard_with_logical = functools.partial(
        sharding.maybe_shard_with_logical,
        mesh=mesh,
        shard_mode=cfg.shard_mode,
        debug_sharding=cfg.debug_sharding,
    )

    if self.model_mode == MODEL_MODE_PREFILL:
      logical_axis_names = (
          "activation_batch",
          "prefill_activation_length",
          "activation_embed",
      )
    else:
      logical_axis_names = (
          "activation_batch",
          "activation_length",
          "activation_embed",
      )

    inputs = _maybe_shard_with_logical(inputs, logical_axis_names)
    inputs = checkpoint_name(inputs, "decoder_layer_input")

    lnx = self.pre_self_attention_norm(inputs)
    lnx = _maybe_shard_with_logical(lnx, logical_axis_names)

    attention_lnx, kv_cache = self.self_attention(
        lnx,
        lnx,
        decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
        deterministic=deterministic,
        model_mode=model_mode,
        kv_cache=kv_cache,
        attention_metadata=attention_metadata,
    )
    attention_lnx = _maybe_shard_with_logical(attention_lnx, logical_axis_names)

    mlp_lnx = self.mlp(lnx, deterministic=deterministic)
    mlp_lnx = _maybe_shard_with_logical(mlp_lnx, logical_axis_names)

    next_layer_addition = mlp_lnx + attention_lnx
    next_layer_addition_dropped_out = self.dropout(next_layer_addition, deterministic=deterministic)

    layer_output = next_layer_addition_dropped_out + inputs
    layer_output = _maybe_shard_with_logical(layer_output, logical_axis_names)

    if getattr(cfg, "record_internal_nn_metrics", False):
      self.sow(nnx.Intermediate, "activation_mean", jnp.mean(layer_output))
      self.sow(nnx.Intermediate, "activation_stdev", jnp.std(layer_output))
      self.sow(
          nnx.Intermediate,
          "activation_fraction_zero",
          jnp.sum(layer_output == 0) / jnp.size(layer_output),
      )

    if cfg.scan_layers:
      return layer_output, None
    else:
      return layer_output, kv_cache


def forced_routed_experts_per_layer(forced_routed_experts: jax.Array, num_layers: int) -> jax.Array:
  """Normalizes a batch's forced_routed_experts to a per-decoder-layer stack.

  Most supported architectures are homogeneous-MoE, and decoders with a dense
  prefix (e.g. `FLINT`) still index the layer axis by decoder layer index (with
  `-1` / ignored slices on dense prefix layers).

  Args:
    forced_routed_experts: `[batch, seq, num_layers, top_k]` (per-layer) or
      `[batch, seq, top_k]` (broadcast to every layer).
    num_layers: Total decoder layers.

  Returns:
    Array shaped `[num_layers, batch, seq, top_k]`.

  Raises:
    ValueError: If forced_routed_experts is not 3D or 4D, or its layer axis
      does not match `num_layers`.
  """
  fre = forced_routed_experts
  if fre.ndim not in (3, 4):
    raise ValueError(
        "forced_routed_experts must be [batch, seq, top_k] (3D, broadcast to"
        " every layer) or [batch, seq, num_layers, top_k] (4D, per-layer); got"
        f" ndim={fre.ndim} with shape {fre.shape}."
    )
  if fre.ndim == 4:
    if fre.shape[2] != num_layers:
      raise ValueError(
          "forced_routed_experts layer axis must equal the number of decoder"
          f" layers ({num_layers}); got {fre.shape[2]} (shape {fre.shape})."
      )
    # [batch, seq, num_layers, top_k] -> [num_layers, batch, seq, top_k]
    return jnp.moveaxis(fre, 2, 0)
  # [batch, seq, top_k]: same forced routing for every layer.
  return jnp.broadcast_to(fre[None], (num_layers,) + fre.shape)


def reshape_forced_routed_experts_for_scan(
    forced_routed_experts: jax.Array,
    num_layers: int,
    scan_length: int,
    layers_per_cycle: int,
) -> jax.Array:
  """Reshapes a batch's forced_routed_experts into jax.lax.scan's xs layout.

  The outer scan runs `scan_length` iterations, each covering a cycle of
  `layers_per_cycle` decoder layers.

  Args:
    forced_routed_experts: `[batch, seq, num_layers, top_k]` (per-layer) or
      `[batch, seq, top_k]` (broadcast to every layer).
    num_layers: Total decoder layers (`scan_length * layers_per_cycle`).
    scan_length: Number of outer scan iterations.
    layers_per_cycle: Decoder layers per cycle.

  Returns:
    Array shaped `[scan_length, layers_per_cycle, batch, seq, top_k]`.

  Raises:
    ValueError: If forced_routed_experts is not 3D or 4D.
  """
  fre = forced_routed_experts_per_layer(forced_routed_experts, num_layers)
  return jnp.reshape(fre, (scan_length, layers_per_cycle) + fre.shape[1:])


def _qwen3_hybrid_block_class(config):
  """Returns the nested-scan block class for a Qwen3-Next-style hybrid decoder."""
  if config.decoder_block == DecoderBlockType.QWEN3_5:
    return qwen3_5.Qwen3_5ScannableBlock
  return qwen3.Qwen3NextScannableBlock


def layer_attention_metadata(attention_metadata: dict[Any, Any], layer_idx: int) -> Any:
  """Returns decoder layer `layer_idx`'s entry of per-layer attention metadata.

  vLLM hands hybrid models (e.g. Qwen3-Next / Qwen3.5) a mapping from layer
  name (`layer.{i}`) to the metadata of that layer's KV-cache group; integer
  keys are accepted too. A layer with no entry gets None.

  Args:
    attention_metadata: The per-layer metadata mapping.
    layer_idx: Global index of the decoder layer.

  Returns:
    The layer's metadata, or None when the mapping has no entry for it.
  """
  return attention_metadata.get(f"layer.{layer_idx}", attention_metadata.get(layer_idx))


def deepstack_process(hidden_states, bidirectional_mask, visual_embeds):
  """Process deepstack visual embeddings by adding them to hidden states at visual token positions.

  Args:
    hidden_states: [batch, seq_len, hidden_dim] decoder hidden states
    bidirectional_mask: [batch, seq_len] boolean mask marking visual token positions
    visual_embeds: [batch, num_visual_tokens, hidden_dim] visual features from encoder layer

  Returns:
    Updated hidden_states with visual features added at visual positions
  """
  # Expand mask to [batch, seq_len, 1] for broadcasting
  mask_expanded = bidirectional_mask[:, :, jnp.newaxis]
  # Use cumsum to map each True position in mask to its index in visual_embeds
  visual_token_idx = jnp.cumsum(bidirectional_mask, axis=1) - 1  # [batch, seq_len], 0-indexed

  # Gather visual tokens: for each position, get the corresponding visual token
  batch_idx = jnp.arange(hidden_states.shape[0])[:, jnp.newaxis]  # [batch, 1]
  visual_embeds_scattered = visual_embeds[batch_idx, visual_token_idx, :]  # [batch, seq_len, hidden]

  # Only add where mask is True: hidden_states += visual_embeds * mask
  hidden_states = hidden_states + visual_embeds_scattered * mask_expanded
  return hidden_states


class NNXSequentialPipelineStage(nnx.Module):
  """Sequential unscanned series of decoder layers formatted for a single pipeline stage."""

  def __init__(
      self,
      layer_cls,
      num_layers: int,
      config: Config,
      mesh: Mesh,
      quant: Quant,
      model_mode: str,
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.scan_layers = config.scan_layers
    self.num_layers = num_layers
    # Dynamically assign layers with explicit string names to ensure correct PyTree paths (layers_0)
    for i in range(num_layers):
      layer = layer_cls(config=config, mesh=mesh, quant=quant, model_mode=model_mode, rngs=rngs)
      setattr(self, f"layers_{i}", layer)

  def __call__(
      self,
      inputs,
      decoder_segment_ids,
      decoder_positions,
      deterministic,
      model_mode,
      **kwargs,
  ):
    for i in range(self.num_layers):
      layer = getattr(self, f"layers_{i}")
      out = layer(
          inputs,
          decoder_segment_ids,
          decoder_positions,
          deterministic,
          model_mode,
          **kwargs,
      )
      inputs = out[0] if isinstance(out, tuple) else out
    if self.scan_layers:
      return inputs, None
    return inputs


class NNXScannedPipelineStage(nnx.Module):
  """Scanned block of decoder layers formatted for a single pipeline stage."""

  def __init__(
      self,
      layer_cls,
      num_layers: int,
      config: Config,
      mesh: Mesh,
      quant: Quant,
      model_mode: str,
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config

    def create_layer_fn(rng):
      return layer_cls(config=config, mesh=mesh, quant=quant, model_mode=model_mode, rngs=rng)

    forked_rngs = rngs.fork(split=num_layers)

    out_axes = nnx.StateAxes({nnx.Param: config.param_scan_axis, ...: 0})
    self.scanned_layers = nnx.vmap(
        create_layer_fn,
        in_axes=0,
        out_axes=out_axes,
        axis_name="layers_per_stage",
        transform_metadata={nnx.PARTITION_NAME: "layers_per_stage"},
    )(forked_rngs)

  def __call__(
      self,
      inputs,
      decoder_segment_ids,
      decoder_positions,
      deterministic,
      model_mode,
      **kwargs,
  ):
    graphdef, params, state = nnx.split(self.scanned_layers, nnx.Param, ...)

    scan_axis = self.config.param_scan_axis
    if scan_axis != 0:
      params = jax.tree.map(lambda x: jnp.moveaxis(x, scan_axis, 0) if x.ndim > scan_axis else x, params)

    def layer_fn(carry, scanned_vars):
      current_params, current_state = scanned_vars
      layer = nnx.merge(graphdef, current_params, current_state)
      layer_out = layer(
          carry,
          decoder_segment_ids,
          decoder_positions,
          deterministic,
          model_mode,
          **kwargs,
      )
      new_carry = layer_out[0] if isinstance(layer_out, tuple) else layer_out
      # Avoid returning and stacking read-only parameters inside the scan body.
      # This prevents huge unnecessary memory allocation.
      _, _, updated_state = nnx.split(layer, nnx.Param, ...)
      return new_carry, updated_state

    final_carry, scanned_state = jax.lax.scan(layer_fn, inputs, (params, state))

    if scan_axis != 0:
      scanned_params, scanned_other = scanned_state.split(nnx.Param, ...)
      if scanned_params:
        scanned_params = jax.tree.map(
            lambda x: jnp.moveaxis(x, 0, scan_axis) if x.ndim > scan_axis else x, scanned_params
        )
      scanned_state = nnx.State.merge(scanned_params, scanned_other)

    nnx.update(self.scanned_layers, scanned_state)

    if self.config.scan_layers:
      return final_carry, None
    return final_carry


def _deferred_norm_input_shape(x_in: Any) -> tuple[int, ...] | None:
  """Extracts the activation `(batch, seq, ...)` shape from an array or composite scan carry."""
  if hasattr(x_in, "shape"):
    return tuple(x_in.shape)
  leaves = jax.tree_util.tree_leaves(x_in)
  for leaf in leaves:
    shape = getattr(leaf, "shape", None)
    if shape is not None and len(shape) >= 2:
      return tuple(shape)
  return () if leaves else None


def _has_deferred_qk_norm(self_attn: Any) -> bool:
  """Returns True when self-attention supports deferred QK RMSNorm and both norms exist."""
  return (
      self_attn is not None
      and hasattr(self_attn, "defer_qk_norm_grad_allreduce")
      and getattr(self_attn, "query_norm", None) is not None
      and getattr(self_attn, "key_norm", None) is not None
  )


def _wrap_deferred_norm_scales(params, defer_targets, mesh, psum_axes):
  """Wraps the scanned norm scales named by `defer_targets` with `normalizations.post_scan_psum_grad`.

  `defer_targets` holds the key paths (tuples of names) of the stacked `[layers, D]` scales whose layers return a
  gradient summed over the local batch/seq shard only (`defer_scale_grad_allreduce`,
  `defer_qk_norm_grad_allreduce`). The wrapper adds the single post-scan all-reduce over `psum_axes`. Raises if a
  target is not in `params`: its gradient would otherwise stay per-shard without any error.
  """
  wrapped = set()

  def _wrap(path, leaf):
    if not isinstance(leaf, nnx.Variable):
      return leaf
    key_names = tuple(getattr(k, "key", getattr(k, "name", str(k))) for k in path)
    if key_names in defer_targets:
      wrapped.add(key_names)
      return leaf.replace(normalizations.post_scan_psum_grad(leaf.get_value(), mesh, psum_axes))
    return leaf

  params = jax.tree_util.tree_map_with_path(_wrap, params, is_leaf=lambda x: isinstance(x, nnx.Variable))
  if missing := set(defer_targets) - wrapped:
    raise ValueError(
        "defer_norm_grad_allreduce: no parameter found for the deferred norm scale(s)"
        f" {sorted(missing)}; their gradients would stay unreduced."
    )
  return params


class NNXDecoder(nnx.Module):
  """A stack of decoder layers as a part of an encoder-decoder architecture, using NNX."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      quant: None | Quant = None,
      model_mode: str = MODEL_MODE_TRAIN,
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.quant = quant
    self.model_mode = model_mode
    self.rngs = rngs

    decoder_block_classes = self.get_decoder_layers()

    if config.trainable_position_size > 0:
      self.position_embedder = Embed(
          num_embeddings=config.trainable_position_size,
          num_features=config.emb_dim,
          dtype=config.dtype,
          embedding_init=jax.nn.initializers.normal(stddev=1.0),
          config=config,
          mesh=self.mesh,
          rngs=rngs,
      )

    self.dropout = linears.Dropout(rate=config.dropout_rate, rngs=rngs, broadcast_dims=(-2,))
    self.positional_embedding = PositionalEmbedding(embedding_dims=config.base_emb_dim)

    self.decoder_norm = self.get_norm_layer(num_features=config.emb_dim, rngs=rngs)(
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        epsilon=config.normalization_layer_epsilon,
        kernel_axes=("norm",),
        parameter_memory_host_offload=config.parameter_memory_host_offload,
    )
    # The head's kernel is created here rather than on the first call, so its orientation is
    # fixed by the module's own model_mode.
    self.lm_head_axes = sharding.lm_head_logical_axes(config.lm_head_fsdp_as_vocab_tp and model_mode == MODEL_MODE_TRAIN)
    if not config.logits_via_embedding:
      self.logits_dense = linears.DenseGeneral(
          in_features_shape=config.emb_dim,
          out_features_shape=config.vocab_size,
          weight_dtype=get_weight_dtype(config, "logits_dense"),
          dtype=jnp.float32 if config.logits_dot_in_fp32 else config.dtype,
          kernel_axes=self.lm_head_axes[1],
          shard_mode=config.shard_mode,
          matmul_precision=self.config.matmul_precision,
          parameter_memory_host_offload=config.parameter_memory_host_offload,
          weight_quant=quantizations.get_weight_quant_config(config, "logits_dense"),
          weight_grad_in_kernel_order=config.lm_head_weight_grad_in_kernel_order,
          rngs=rngs,
      )

    self.scanned_layers = None
    self.is_deepseek = self.config.decoder_block in (DecoderBlockType.DEEPSEEK, DecoderBlockType.GLM5)
    self.is_deepseek4 = self.config.decoder_block == DecoderBlockType.DEEPSEEK4
    self.is_deepseek41 = self.config.decoder_block == DecoderBlockType.DEEPSEEK41
    self.is_gemma3 = self.config.decoder_block == DecoderBlockType.GEMMA3
    self.is_gemma4 = self.config.decoder_block == DecoderBlockType.GEMMA4
    self.is_gemma4_small = self.config.decoder_block == DecoderBlockType.GEMMA4_SMALL
    self.is_qwen3_hybrid = self.config.decoder_block in (DecoderBlockType.QWEN3_NEXT, DecoderBlockType.QWEN3_5)
    self.is_ming = self.config.decoder_block == DecoderBlockType.MING
    self.is_hy4 = self.config.decoder_block == DecoderBlockType.HY4
    self.is_kimi_linear = self.config.decoder_block == DecoderBlockType.KIMI_LINEAR
    self.is_muse_spark = self.config.decoder_block == DecoderBlockType.MUSE_SPARK
    self.is_flint = self.config.decoder_block == DecoderBlockType.FLINT

    if self.is_muse_spark:
      self.embed_norm = muse_spark.MuseSparkRMSNorm(
          num_features=config.emb_dim,
          epsilon=config.normalization_layer_epsilon,
          dtype=config.dtype,
          weight_dtype=config.weight_dtype,
          shard_mode=config.shard_mode,
          with_scale=False,
          rngs=rngs,
      )

    if config.mhc_expansion_rate > 1 and config.decoder_block == DecoderBlockType.DEEPSEEK4:
      self.hc_head = mhc.DeepSeek4HyperHead(
          config=config,
          mesh=self.mesh,
          rngs=self.rngs,
      )
    elif config.mhc_expansion_rate > 1 and config.decoder_block == DecoderBlockType.HY4:
      self.hc_head = hy4.Hy4HyperHead(
          config=config,
          mesh=self.mesh,
          rngs=self.rngs,
      )

    self._init_decoder_layers(decoder_block_classes, rngs, mesh)

  def _init_decoder_layers(self, decoder_block_classes, rngs, mesh):
    """Routes layer construction through three main paths: pipeline, scanned non-pipeline, sequential."""
    config = self.config

    if self.is_kimi_linear and getattr(config, "using_pipeline_parallelism", False):
      # Kimi-K3 layers are heterogeneous (KDA/MLA, dense/MoE, AttnRes block boundaries per
      # layer index), which the pipeline stage builder cannot express. scan_layers=True is
      # supported via an unrolled prefix/suffix around scanned cycles (_init_scanned_kimi).
      raise ValueError("kimi_linear (Kimi-K3) does not support pipeline parallelism; do not enable pipeline parallelism.")

    using_pipeline = (
        getattr(config, "using_pipeline_parallelism", False)
        or getattr(config, "ici_pipeline_parallelism", 1) > 1
        or getattr(config, "dcn_pipeline_parallelism", 1) > 1
    )
    if self.is_muse_spark and using_pipeline:
      raise ValueError("muse_spark does not support pipeline parallelism; do not enable pipeline parallelism.")
    if self.is_flint and using_pipeline:
      raise ValueError("flint does not support pipeline parallelism; do not enable pipeline parallelism.")
    if self.is_flint and config.parameter_memory_host_offload:
      raise ValueError("flint does not support parameter_memory_host_offload yet.")

    if self.is_deepseek41:
      if getattr(config, "using_pipeline_parallelism", False):
        raise ValueError("deepseek41 does not support pipeline parallelism.")
      self._init_deepseek41_layers(rngs)
    elif self.is_gemma4_small:
      # Gemma4 E2B/E4B: per-layer-index KV-share donor threading and a distinct attention_type
      # per layer are not expressible inside jax.lax.scan; pipeline parallelism is also unsupported.
      if getattr(config, "using_pipeline_parallelism", False) or getattr(config, "scan_layers", False):
        raise ValueError("gemma4_small (Gemma4 E2B/E4B) does not support pipeline parallelism or scan_layers.")
      self._init_gemma4_small_layers(rngs)
    elif getattr(config, "using_pipeline_parallelism", False):
      self._init_pipeline_layers(decoder_block_classes, rngs, mesh)
    elif getattr(config, "scan_layers", False):
      self._init_scanned_layers(decoder_block_classes, rngs, mesh)
    else:
      self._init_sequential_layers(decoder_block_classes, rngs)

  def _init_pipeline_layers(self, decoder_block_classes, rngs, mesh):
    """Initializes decoder layers with pipeline parallelism."""
    config = self.config
    assert not (config.engram_layers and self.is_deepseek), (
        "engram_layers + DeepSeek + pipeline_parallelism is not supported. "
        "engram interleaving is currently only implemented in the non-pipeline path."
    )

    def build_pipeline_stage_layers(rngs):
      return self._get_pipeline_stage_module(decoder_block_classes, rngs)

    self.pipeline_module = create_nnx_pipeline(
        config=config,
        stage_factory=build_pipeline_stage_layers,
        mesh=mesh,
        remat_policy=self.get_remat_policy(),
        rngs=rngs,
    )

    # The layers outside the pipeline run under the PP-as-DP rules (see __call__), so build them under those rules too.
    with sharding.pp_act_as_dp_construction_rules(config):
      if self.is_deepseek:
        self._init_pipeline_deepseek(decoder_block_classes, rngs)
      else:
        self._init_pipeline_generic(decoder_block_classes, rngs)

  def _init_pipeline_deepseek(self, decoder_block_classes, rngs):
    """Initializes DeepSeek dense and MoE layers outside pipeline."""
    config = self.config
    assert len(decoder_block_classes) == 2
    dense_cls, moe_cls = decoder_block_classes
    if config.scan_layers:
      self.dense_layers = self._create_scanned_layers(
          dense_cls,
          length=config.first_num_dense_layers,
          metadata_axis_name="dense_layers",
          rngs=rngs,
      )
      num_moe_outside = (config.num_decoder_layers - config.first_num_dense_layers) - config.pipeline_parallel_layers
      if num_moe_outside > 0:
        self.moe_layers_outside_pipeline = self._create_scanned_layers(
            moe_cls,
            length=num_moe_outside,
            metadata_axis_name="moe_layers",
            rngs=rngs,
        )
    else:
      self.num_dense_layers = config.first_num_dense_layers
      for i in range(self.num_dense_layers):
        self._create_and_register_layer(dense_cls, rngs, "dense_layers", i)
      self.num_moe_outside_pipeline = (
          config.num_decoder_layers - config.first_num_dense_layers
      ) - config.pipeline_parallel_layers
      if self.num_moe_outside_pipeline > 0:
        for i in range(self.num_moe_outside_pipeline):
          self._create_and_register_layer(moe_cls, rngs, "moe_layers_outside_pipeline", i)

  def _init_pipeline_generic(self, decoder_block_classes, rngs):
    """Initializes generic decoder layers outside pipeline."""
    config = self.config
    remaining_layers = config.num_decoder_layers - config.pipeline_parallel_layers
    if remaining_layers > 0:
      base_cls = decoder_block_classes[0]
      if config.scan_layers:
        self.layers_outside_pipeline = self._create_scanned_layers(
            base_cls,
            length=remaining_layers,
            metadata_axis_name="layers_outside_pipeline",
            rngs=rngs,
        )
      else:
        self.num_layers_outside_pipeline = remaining_layers
        for i in range(self.num_layers_outside_pipeline):
          self._create_and_register_layer(base_cls, rngs, "layers_outside_pipeline", i)

  def _init_scanned_layers(self, decoder_block_classes, rngs, mesh):
    """Initializes decoder layers with scanning (non-pipeline)."""
    if self.is_deepseek:
      self._init_scanned_deepseek(decoder_block_classes, rngs)
    elif self.is_deepseek4:
      self._init_scanned_deepseek4(rngs)
    elif self.is_gemma3:
      self._init_scanned_gemma3(decoder_block_classes, rngs, mesh)
    elif self.is_gemma4:
      self._init_scanned_gemma4(decoder_block_classes, rngs, mesh)
    elif self.is_qwen3_hybrid:
      self._init_scanned_qwen3_hybrid(rngs, mesh)
    elif self.is_ming:
      self._init_scanned_ming(rngs)
    elif self.is_hy4:
      self._init_scanned_hy4(rngs)
    elif self.is_kimi_linear:
      self._init_scanned_kimi(rngs, mesh)
    elif self.is_muse_spark:
      self._init_scanned_muse_spark(rngs)
    elif self.is_flint:
      self._init_scanned_flint(rngs)
    else:
      self._init_scanned_generic(decoder_block_classes, rngs)

  def _init_scanned_kimi(self, rngs, mesh):
    """Initializes scanned Kimi-K3 layers: unrolled prefix/suffix layers around scanned cycles.

    See `kimi_k3.kimi_scan_layout`. Unrolled layers keep the unscanned names (`layers_{i}`);
    the cycles go in `scanned_blocks`, each rematerializing its own sub-layers.
    """
    cfg = self.config
    num_prefix, num_blocks, suffix_start, pattern = kimi_k3.kimi_scan_layout(cfg)
    layer_spec = kimi_k3.build_kimi_layer_spec(cfg.num_decoder_layers, cfg.full_attn_layers, cfg.first_num_dense_layers)
    for lyr in list(range(num_prefix)) + list(range(suffix_start, cfg.num_decoder_layers)):
      is_linear_attn, is_moe = layer_spec[lyr]
      layer = kimi_k3.KimiK3DecoderLayer(
          config=cfg,
          model_mode=self.model_mode,
          mesh=mesh,
          rngs=rngs,
          quant=self.quant,
          layer_idx=lyr,
          is_linear_attn=is_linear_attn,
          is_moe=is_moe,
      )
      setattr(self, f"layers_{lyr}", layer)
    if num_blocks > 0:
      self.scanned_blocks = self._create_scanned_layers(
          kimi_k3.KimiK3ScannableBlock,
          length=num_blocks,
          metadata_axis_name="scanned_blocks",
          rngs=rngs,
          layer_pattern=pattern,
          layer_idx_offset=num_prefix,
          remat_policy_fn=self.get_remat_policy(),
          apply_internal_remat=True,
      )
    self._init_kimi_output_attn_res(rngs)

  def _init_scanned_deepseek4(self, rngs):
    """Initializes DeepSeek V4 scanned layers: unrolls prefix hash layers and scans remaining full blocks."""
    config = self.config
    num_hash_layers = config.first_num_hash_layers
    for layer_idx in range(num_hash_layers):
      self._create_and_register_layer(
          deepseek4.DeepSeek4DecoderLayer,
          rngs,
          "layers",
          layer_idx,
          layer_idx=layer_idx,
      )

    num_remaining_layers = config.num_decoder_layers - num_hash_layers
    num_full_blocks = num_remaining_layers // 2
    if num_full_blocks > 0:
      remat_policy_fn, prevent_cse_in_remat = self._get_deepseek4_remat_policy_and_cse()
      self.scanned_blocks = self._create_scanned_layers(
          deepseek4.DeepSeek4ScannableBlock,
          length=num_full_blocks,
          metadata_axis_name="scanned_blocks",
          rngs=rngs,
          remat_policy_fn=remat_policy_fn,
          prevent_cse_in_remat=prevent_cse_in_remat,
      )

  def _get_deepseek4_remat_policy_and_cse(self):
    """Returns the scan-safe per-layer remat policy and prevent_cse flag for DeepSeek-V4."""
    return (
        self._get_scan_safe_remat_policy(),
        maxtext_utils.should_prevent_cse_in_remat(self.config),
    )

  def _init_deepseek41_layers(self, rngs):
    """DeepSeek-V4.1: `layers_{i}` when unscanned; otherwise one stack `segments_{k}` per segment of structurally
    identical layer groups (see `deepseek41.build_segments`), each scan step being one group."""
    config = self.config
    specs = deepseek41.build_layer_specs(config)
    if config.scan_layers:
      remat_policy_fn, prevent_cse_in_remat = self._get_deepseek4_remat_policy_and_cse()
      for k, segment in enumerate(deepseek41.build_segments(config)):
        stack = self._create_scanned_layers(
            deepseek41.DeepSeek41Block,
            length=segment.repeats,
            metadata_axis_name="layers",
            rngs=rngs,
            specs=tuple(specs[i] for i in segment.groups[0]),
            remat_policy_fn=remat_policy_fn,
            prevent_cse_in_remat=prevent_cse_in_remat,
        )
        setattr(self, f"segments_{k}", stack)
    else:
      for i, spec in enumerate(specs):
        self._create_and_register_layer(deepseek41.DeepSeek41DecoderLayer, rngs, "layers", i, spec=spec)

  def _apply_deepseek41_layers(
      self,
      y,
      decoder_positions,
      decoder_input_tokens,
      decoder_segment_ids=None,
      image_mask=None,
      forced_routed_experts=None,
      capture_dspark_targets: bool = False,
  ):
    """Runs the DeepSeek-V4.1 layers on the embeddings and collapses the hyper-connection copies."""
    cfg = self.config
    carry = deepseek41.initial_carry(y, cfg.mhc_expansion_rate)
    y_parts = jax.typeof(y).sharding.spec.partitions if cfg.shard_mode == ShardMode.EXPLICIT else None
    if y_parts is not None:
      carry["pre_mix"] = jax.sharding.reshard(
          carry["pre_mix"], jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(y_parts[0], None, None))
      )
    per_layer = (
        None
        if forced_routed_experts is None
        else forced_routed_experts_per_layer(forced_routed_experts, cfg.num_decoder_layers)
    )
    dspark_targets = None
    target_to_slot = {}
    num_targets = 0
    if capture_dspark_targets:
      target_ids = list(cfg.ds41_dspark_target_layer_ids)
      if not target_ids:
        raise ValueError("capture_dspark_targets=True requires non-empty ds41_dspark_target_layer_ids.")
      num_targets = len(target_ids)
      target_to_slot = {lid: idx for idx, lid in enumerate(target_ids)}
      dspark_targets = jnp.zeros((y.shape[0], y.shape[1], num_targets, y.shape[2]), dtype=y.dtype)
      if y_parts is not None:
        target_sharding = jax.sharding.NamedSharding(
            self.mesh, jax.sharding.PartitionSpec(y_parts[0], y_parts[1], None, y_parts[2])
        )
        dspark_targets = jax.sharding.reshard(dspark_targets, target_sharding)

    scan_kwargs = {"image_mask": image_mask} if image_mask is not None else {}
    if cfg.scan_layers:
      segments = deepseek41.build_segments(cfg)
      plans = deepseek41.build_segment_carry_plans(cfg, segments)
      self._sync_remat_policy_override(*(getattr(self, f"segments_{k}") for k in range(len(segments))))
      layer_offset = 0
      for k, (segment, plan) in enumerate(zip(segments, plans)):
        carry = deepseek41.add_placeholders(carry, plan.add_before, plan.compress_ratio, cfg)
        stack = getattr(self, f"segments_{k}")
        seg_len = segment.repeats * segment.block_size
        seg_fre = None
        if per_layer is not None:
          seg_fre = jnp.reshape(
              per_layer[layer_offset : layer_offset + seg_len],
              (segment.repeats, segment.block_size) + per_layer.shape[1:],
          )
        layer_offset += seg_len
        seg_dspark_slots = None
        if capture_dspark_targets and any(lid in target_to_slot for g in segment.groups for lid in g):
          # Positive out-of-bounds sentinel `num_targets` (never -1) so non-target writes are dropped cleanly.
          seg_dspark_slots = jnp.asarray(
              [[target_to_slot.get(lid, num_targets) for lid in g] for g in segment.groups],
              dtype=jnp.int32,
          )
          carry["dspark_targets"] = dspark_targets
        carry, stack, _ = self._apply_layers_sequentially(
            stack,
            carry,
            decoder_positions,
            decoder_input_tokens,
            decoder_segment_ids,
            length=segment.repeats,
            metadata_axis_name="layers",
            skip_block_remat=True,
            forced_routed_experts_scanned=seg_fre,
            dspark_target_slots_scanned=seg_dspark_slots,
            **scan_kwargs,
        )
        setattr(self, f"segments_{k}", stack)
        if seg_dspark_slots is not None:
          dspark_targets = carry.pop("dspark_targets")
        carry = {key: carry[key] for key in ("h", "pre_mix") + plan.keep_after}
    else:
      use_remat = self.model_mode == MODEL_MODE_TRAIN and self._remat_enabled()
      remat_policy_fn, prevent_cse = self._get_deepseek4_remat_policy_and_cse() if use_remat else (None, None)
      for i in range(cfg.num_decoder_layers):
        layer = getattr(self, f"layers_{i}")
        call_kwargs = {"decoder_segment_ids": decoder_segment_ids}
        if image_mask is not None:
          call_kwargs["image_mask"] = image_mask
        if per_layer is not None:
          call_kwargs["forced_routed_experts"] = per_layer[i]
        is_target = capture_dspark_targets and i in target_to_slot
        if is_target:
          carry["dspark_targets"] = dspark_targets
          call_kwargs["dspark_target_slot"] = target_to_slot[i]
        if use_remat:
          carry = deepseek4._run_deepseek4_layer_remat(  # pylint: disable=protected-access
              layer,
              carry,
              carry_in_xs=True,
              decoder_positions=decoder_positions,
              decoder_input_tokens=decoder_input_tokens,
              **call_kwargs,
              config=cfg,
              policy=remat_policy_fn,
              prevent_cse=prevent_cse,
          )
        else:
          carry = layer(carry, decoder_positions, decoder_input_tokens, **call_kwargs)
        if is_target:
          dspark_targets = carry.pop("dspark_targets")
    out = deepseek41.DeepSeek41DecoderLayer.hc_pre(carry["h"], carry["pre_mix"])
    if capture_dspark_targets:
      if cfg.shard_mode == ShardMode.EXPLICIT:
        dt_parts = jax.typeof(dspark_targets).sharding.spec.partitions
        if dt_parts[3] is not None:
          dspark_targets = jax.sharding.reshard(
              dspark_targets,
              jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(dt_parts[0], dt_parts[1], None, None)),
          )
        main_hidden = jax.lax.reshape(
            dspark_targets,
            (y.shape[0], y.shape[1], num_targets * y.shape[2]),
            out_sharding=jax.sharding.NamedSharding(
                self.mesh, jax.sharding.PartitionSpec(dt_parts[0], dt_parts[1], None)
            ),
        )
      else:
        main_hidden = dspark_targets.reshape(y.shape[0], y.shape[1], num_targets * y.shape[2])
      return out, main_hidden
    return out

  def _init_scanned_deepseek(self, decoder_block_classes, rngs):
    """Initializes scanned DeepSeek layers with optional Engram support."""
    config = self.config
    assert len(decoder_block_classes) == 2
    dense_cls, moe_cls = decoder_block_classes

    if config.engram_layers:
      self._init_scanned_deepseek_engram(dense_cls, moe_cls, rngs)
    else:
      self._init_scanned_deepseek_standard(dense_cls, moe_cls, rngs)

  def _init_scanned_deepseek_engram(self, dense_cls, moe_cls, rngs):
    """Initializes scanned DeepSeek layers with Engram interleaving."""
    config = self.config
    # 1. Create Dense Chunks (Direct setattr, NO nnx.Dict)
    current_idx = 0
    while current_idx < config.first_num_dense_layers:
      if current_idx in config.engram_layers:
        layer_name = f"dense_layers_engram_{current_idx}"
        setattr(
            self,
            layer_name,
            self._create_single_layer(dense_cls, rngs, layer_idx=current_idx),
        )
        current_idx += 1
      else:
        next_boundary = self._find_next_boundary(current_idx, config.first_num_dense_layers, config.engram_layers)
        chunk_name = f"dense_layers_{current_idx}_{next_boundary - 1}"
        setattr(
            self,
            chunk_name,
            self._create_scanned_layers(
                dense_cls,
                length=(next_boundary - current_idx),
                metadata_axis_name=chunk_name,
                rngs=rngs,
            ),
        )
        current_idx = next_boundary

    # 2. Create MoE Chunks (Direct setattr, NO nnx.Dict)
    current_idx = config.first_num_dense_layers
    while current_idx < config.num_decoder_layers:
      if current_idx in config.engram_layers:
        layer_name = f"moe_layers_engram_{current_idx}"
        setattr(
            self,
            layer_name,
            self._create_single_layer(moe_cls, rngs, layer_idx=current_idx),
        )
        current_idx += 1
      else:
        next_boundary = self._find_next_boundary(current_idx, config.num_decoder_layers, config.engram_layers)
        chunk_name = f"moe_layers_{current_idx}_{next_boundary - 1}"
        setattr(
            self,
            chunk_name,
            self._create_scanned_layers(
                moe_cls,
                length=(next_boundary - current_idx),
                metadata_axis_name=chunk_name,
                rngs=rngs,
            ),
        )
        current_idx = next_boundary

  def _init_scanned_deepseek_standard(self, dense_cls, moe_cls, rngs):
    """Initializes scanned DeepSeek layers without Engram interleaving."""
    config = self.config
    num_dense = config.first_num_dense_layers
    self.dense_layers = self._create_scanned_layers(
        dense_cls, length=num_dense, metadata_axis_name="dense_layers", rngs=rngs
    )
    num_moe = config.num_decoder_layers - config.first_num_dense_layers
    self.moe_layers = self._create_scanned_layers(moe_cls, length=num_moe, metadata_axis_name="moe_layers", rngs=rngs)

  def _init_scanned_gemma3(self, decoder_block_classes, rngs, mesh):
    """Initializes scanned Gemma3 layers."""
    config = self.config
    attention_pattern_length = len(gemma3.GEMMA3_ATTENTION_PATTERN)
    scan_length = config.num_decoder_layers // attention_pattern_length
    num_remaining_layers = config.num_decoder_layers % attention_pattern_length
    layer_kwargs = {"num_of_layers": attention_pattern_length}

    rem_layer_kwargs = {"num_of_layers": num_remaining_layers}

    RemattedGemma3Block = gemma3.Gemma3ScannableBlock

    if scan_length > 0:
      self.layers = self._create_scanned_layers(
          RemattedGemma3Block,
          length=scan_length,
          metadata_axis_name="layers",
          rngs=rngs,
          **layer_kwargs,
      )
    self.layers_remainder = RemattedGemma3Block(
        config=self.config,
        mesh=mesh,
        quant=self.quant,
        model_mode=self.model_mode,
        **rem_layer_kwargs,
        rngs=rngs,
    )  # pytype: disable=wrong-keyword-args

  def _init_scanned_gemma4(self, decoder_block_classes, rngs, mesh):
    """Initializes scanned Gemma4 layers."""
    config = self.config
    attention_pattern_length = len(gemma4.GEMMA4_ATTENTION_PATTERN)
    scan_length = config.num_decoder_layers // attention_pattern_length
    num_remaining_layers = config.num_decoder_layers % attention_pattern_length
    policy = self.get_remat_policy()
    # The pure-NNX decoder skips block-level remat (skip_block_remat=True below),
    # so the block rematerializes its own local/global layers instead.
    layer_kwargs = {
        "num_of_layers": attention_pattern_length,
        "remat_policy_fn": policy,
        "apply_internal_remat": True,
    }
    rem_layer_kwargs = {
        "num_of_layers": num_remaining_layers,
        "remat_policy_fn": policy,
        "apply_internal_remat": True,
    }

    RemattedGemma4Block = gemma4.Gemma4ScannableBlock

    if scan_length > 0:
      self.scanned_blocks = self._create_scanned_layers(
          RemattedGemma4Block,
          length=scan_length,
          metadata_axis_name="layers",
          rngs=rngs,
          **layer_kwargs,
      )
    self.layers_remainder = RemattedGemma4Block(
        config=self.config,
        mesh=mesh,
        quant=self.quant,
        model_mode=self.model_mode,
        **rem_layer_kwargs,
        rngs=rngs,
    )

  def _init_scanned_qwen3_hybrid(self, rngs, mesh):
    """Initializes scanned Qwen3-Next/Qwen3.5 blocks with per-layer (rather than per-block) remat.

    Mirrors _init_scanned_gemma4: each block covers one period of the hybrid
    attention pattern and rematerializes its own sub-layers, so the outer apply
    skips block-level remat. Layers past the last whole period go into a short
    remainder block, named the same as the Linen `Decoder`'s so both decoders
    keep producing the same parameter tree.
    """
    config = self.config
    block_cls = _qwen3_hybrid_block_class(config)
    block_length = config.inhomogeneous_layer_cycle_interval
    scan_length = config.num_decoder_layers // block_length
    num_remaining_layers = config.num_decoder_layers % block_length
    policy = self.get_remat_policy()
    if scan_length > 0:
      self.layers = self._create_scanned_layers(
          block_cls,
          length=scan_length,
          metadata_axis_name="layers",
          rngs=rngs,
          num_of_layers=block_length,
          remat_policy_fn=policy,
          apply_internal_remat=True,
      )
    if num_remaining_layers > 0:
      # The remainder starts on a period boundary, so it holds only the leading
      # linear-attention layers of a period -- the full-attention layer is last.
      self.layers_remainder = block_cls(
          config=config,
          mesh=mesh,
          quant=self.quant,
          model_mode=self.model_mode,
          num_of_layers=num_remaining_layers,
          layer_idx_offset=scan_length * block_length,
          remat_policy_fn=policy,
          # _apply_remainder_block already wraps the call in jax.checkpoint, and
          # the remainder is shorter than one period and runs once, so there is
          # nothing to gain from a second, finer remat boundary inside it.
          apply_internal_remat=False,
          rngs=rngs,
      )

  def _init_scanned_ming(self, rngs):
    """Initializes Ming scanned layers: unrolls the dense-MLP prefix cycle and scans the homogeneous cycles."""
    config = self.config
    num_prefix_layers, num_blocks, remainder_start = ming.scan_layout(config)
    for layer_idx in list(range(num_prefix_layers)) + list(range(remainder_start, config.num_decoder_layers)):
      self._create_and_register_layer(ming.MingDecoderLayer, rngs, "layers", layer_idx, layer_idx=layer_idx)
    if num_blocks > 0:
      self.scanned_blocks = self._create_scanned_layers(
          ming.MingScannableBlock,
          length=num_blocks,
          metadata_axis_name="scanned_blocks",
          rngs=rngs,
      )

  def _init_scanned_hy4(self, rngs):
    """Initializes Hy4 scanned layers: unrolls prefix dense layer(s) and scans homogeneous 4-layer MoE cycles."""
    config = self.config
    num_prefix_layers, num_blocks, remainder_start = hy4.scan_layout(config)
    for layer_idx in list(range(num_prefix_layers)) + list(range(remainder_start, config.num_decoder_layers)):
      self._create_and_register_layer(hy4.Hy4DecoderLayer, rngs, "layers", layer_idx, layer_idx=layer_idx)
    if num_blocks > 0:
      self.scanned_blocks = self._create_scanned_layers(
          hy4.Hy4ScannableBlock,
          length=num_blocks,
          metadata_axis_name="scanned_blocks",
          rngs=rngs,
      )

  def _init_scanned_prefix_cycles(self, layer_cls, block_cls, num_prefix_layers, num_blocks, remainder_start, rngs):
    """Unrolls prefix/remainder layers and scans homogeneous block cycles between them."""
    for layer_idx in list(range(num_prefix_layers)) + list(range(remainder_start, self.config.num_decoder_layers)):
      self._create_and_register_layer(layer_cls, rngs, "layers", layer_idx, layer_idx=layer_idx)
    if num_blocks > 0:
      self.scanned_blocks = self._create_scanned_layers(
          block_cls,
          length=num_blocks,
          metadata_axis_name="scanned_blocks",
          rngs=rngs,
      )

  def _init_scanned_muse_spark(self, rngs):
    """Initializes Muse-Spark scanned layers: unrolls prefix layers and scans homogeneous 4-layer MoE cycles."""
    num_prefix_layers, num_blocks = muse_spark.scan_layout(self.config)
    self._init_scanned_prefix_cycles(
        muse_spark.MuseSparkDecoderLayer,
        muse_spark.MuseSparkScannableBlock,
        num_prefix_layers,
        num_blocks,
        self.config.num_decoder_layers,
        rngs,
    )

  def _init_scanned_flint(self, rngs):
    """Initializes Flint scanned layers: unrolls prefix/remainder layers and scans 4-layer MoE cycles."""
    num_prefix_layers, num_blocks, remainder_start = flint.scan_layout(self.config)
    self._init_scanned_prefix_cycles(
        flint.FlintDecoderLayer,
        flint.FlintScannableBlock,
        num_prefix_layers,
        num_blocks,
        remainder_start,
        rngs,
    )

  def _init_scanned_generic(self, decoder_block_classes, rngs):
    """Initializes scanned generic decoder layers."""
    config = self.config
    layer_cls = decoder_block_classes[0]
    cycle_interval = config.inhomogeneous_layer_cycle_interval
    if config.num_decoder_layers % cycle_interval:
      raise ValueError(
          f"num_decoder_layers ({config.num_decoder_layers}) must be a multiple of"
          f" inhomogeneous_layer_cycle_interval ({cycle_interval}) to scan {config.decoder_block.value} layers:"
          " each scan step builds one whole cycle, so the remaining layers would be dropped."
      )
    num_layers = config.num_decoder_layers // cycle_interval
    layer_kwargs = {}
    if config.decoder_block == DecoderBlockType.LLAMA4:
      layer_kwargs = {
          "nope_layer_interval": self.config.nope_layer_interval,
          "interleave_moe_layer_step": self.config.interleave_moe_layer_step,
      }
    if config.decoder_block == DecoderBlockType.ENVY:
      layer_kwargs = {
          "interleave_moe_layer_step": self.config.interleave_moe_layer_step,
      }

    if num_layers > 0:
      self.layers = self._create_scanned_layers(
          layer_cls,
          length=num_layers,
          metadata_axis_name="layers",
          rngs=rngs,
          **layer_kwargs,
      )

  def _init_sequential_layers(self, decoder_block_classes, rngs):
    """Initializes decoder layers sequentially (no scanning)."""

    if self.is_deepseek:
      self._init_sequential_deepseek(decoder_block_classes, rngs)
    elif self.is_kimi_linear:
      self._init_sequential_kimi(decoder_block_classes, rngs, self.mesh)
    else:
      self._init_sequential_generic(decoder_block_classes, rngs)

  def _init_sequential_kimi(self, decoder_block_classes, rngs, mesh):
    """Initializes sequential Kimi-K3 decoder layers and output AttnRes modules."""
    del decoder_block_classes  # Heterogeneous layers are built per index below.
    cfg = self.config
    layer_spec = kimi_k3.build_kimi_layer_spec(cfg.num_decoder_layers, cfg.full_attn_layers, cfg.first_num_dense_layers)
    for lyr in range(cfg.num_decoder_layers):
      is_linear_attn, is_moe = layer_spec[lyr]
      layer = kimi_k3.KimiK3DecoderLayer(
          config=cfg,
          model_mode=self.model_mode,
          mesh=mesh,
          rngs=rngs,
          quant=self.quant,
          layer_idx=lyr,
          is_linear_attn=is_linear_attn,
          is_moe=is_moe,
      )
      setattr(self, f"layers_{lyr}", layer)
    self._init_kimi_output_attn_res(rngs)

  def _init_kimi_output_attn_res(self, rngs):
    """Creates the final (pre-decoder_norm) AttnRes pooling weights of Kimi-K3."""
    cfg = self.config
    self.output_attn_res_norm = RMSNorm(
        num_features=cfg.emb_dim,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        kernel_axes=("norm",),
        epsilon=cfg.normalization_layer_epsilon,
        rngs=rngs,
    )
    self.output_attn_res_proj = linears.DenseGeneral(
        in_features_shape=cfg.emb_dim,
        out_features_shape=(1,),
        use_bias=False,
        kernel_axes=("embed", None),
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        rngs=rngs,
    )

  def _init_sequential_deepseek(self, decoder_block_classes, rngs):
    """Initializes sequential DeepSeek dense and MoE layers."""
    config = self.config
    dense_cls, moe_cls = decoder_block_classes
    for i in range(config.first_num_dense_layers):
      self._create_and_register_layer(dense_cls, rngs, "dense_layers", i, layer_idx=i)
    for i in range(config.num_decoder_layers - config.first_num_dense_layers):
      global_idx = config.first_num_dense_layers + i
      self._create_and_register_layer(moe_cls, rngs, "moe_layers", i, layer_idx=global_idx)

  def _init_sequential_generic(self, decoder_block_classes, rngs):
    """Initializes sequential generic decoder layers with per-architecture layer_kwargs."""
    config = self.config
    layer_cls = decoder_block_classes[0]

    for lyr in range(config.num_decoder_layers):
      layer_kwargs = {}
      if config.decoder_block == DecoderBlockType.GEMMA3:
        layer_kwargs = {"attention_type": gemma3.get_attention_type(layer_id=lyr)}
      elif config.decoder_block == DecoderBlockType.GEMMA4:
        layer_kwargs = {"attention_type": gemma4.get_attention_type(layer_id=lyr)}
      elif config.decoder_block == DecoderBlockType.LLAMA4:
        layer_kwargs = {
            "is_nope_layer": llama4.determine_is_nope_layer(lyr, self.config.nope_layer_interval),
            "is_moe_layer": llama4.determine_is_moe_layer(lyr, self.config.interleave_moe_layer_step),
        }
      elif config.decoder_block == DecoderBlockType.ENVY:
        layer_kwargs = {
            "is_moe_layer": (lyr + 1) % self.config.interleave_moe_layer_step == 0,
        }

      elif config.decoder_block in {
          DecoderBlockType.QWEN3_NEXT,
          DecoderBlockType.QWEN3_5,
          DecoderBlockType.DEEPSEEK4,
          DecoderBlockType.MING,
          DecoderBlockType.HY4,
          DecoderBlockType.MUSE_SPARK,
          DecoderBlockType.FLINT,
      }:
        layer_kwargs = {"layer_idx": lyr}
      elif config.decoder_block == DecoderBlockType.GPT_OSS:
        layer_kwargs = {"attention_type": gpt_oss.get_attention_type(layer_id=lyr)}
      elif config.decoder_block == DecoderBlockType.OLMO3:
        layer_kwargs = {"attention_type": olmo3.get_attention_type(layer_id=lyr)}

      self._create_and_register_layer(layer_cls, rngs, "layers", lyr, **layer_kwargs)

  def _init_gemma4_small_layers(self, rngs):
    """Eagerly builds the Gemma4-small (E2B/E4B) per-layer-input embedder and one DISTINCT
    decoder layer per index.

    Each layer bakes its own attention_type + layer_idx at construction (these select head_dim,
    RoPE base, and KV-share role), so the layers are heterogeneous and cannot be folded into a
    scanned stack. Layers are registered both as named attrs (``layers_{i}``, matching the Linen
    checkpoint keys) and appended to ``self.layers`` for iteration, mirroring
    ``_create_and_register_layer``.
    """
    cfg = self.config
    # Only register the PLE submodule when it exists (mirrors the optional position_embedder
    # pattern); assigning None first would make nnx treat the attribute as static.
    if cfg.hidden_size_per_layer_input > 0 and cfg.vocab_size_per_layer_input > 0:
      self.per_layer_embedder = gemma4_small.Gemma4SmallPLE(config=cfg, mesh=self.mesh, rngs=rngs)

    layer_types = gemma4_small.build_layer_types(cfg.num_decoder_layers, cfg.model_name)
    for lyr in range(cfg.num_decoder_layers):
      layer = gemma4_small.Gemma4SmallDecoderLayer(
          config=cfg,
          mesh=self.mesh,
          quant=self.quant,
          model_mode=self.model_mode,
          attention_type=layer_types[lyr],
          layer_idx=lyr,
          rngs=rngs,
      )
      setattr(self, f"layers_{lyr}", layer)

  def _get_pipeline_stage_module(self, decoder_blocks, rngs):
    """Retrieves the wrapper module formatted for single pipeline stage execution."""
    cfg = self.config
    base_stage_cls = decoder_blocks[1] if self.is_deepseek else decoder_blocks[0]
    stage_mesh = pipeline_utils.pipeline_stage_mesh(self.mesh, cfg.shard_mode)

    if cfg.num_layers_per_pipeline_stage == 1:
      return self._create_single_layer(base_stage_cls, rngs, mesh=stage_mesh)
    elif cfg.scan_layers_per_stage:
      return NNXScannedPipelineStage(
          base_stage_cls,
          cfg.num_layers_per_pipeline_stage,
          cfg,
          stage_mesh,
          self.quant,
          self.model_mode,
          rngs=rngs,
      )
    return NNXSequentialPipelineStage(
        base_stage_cls,
        cfg.num_layers_per_pipeline_stage,
        cfg,
        stage_mesh,
        self.quant,
        self.model_mode,
        rngs=rngs,
    )

  def _create_and_register_layer(self, layer_cls, rngs, base_name, i, **layer_kwargs):
    """Creates a layer registered ONLY via named attribute."""
    attr_name = f"{base_name}_{i}"
    layer = self._create_single_layer(layer_cls, rngs, **layer_kwargs)
    setattr(self, attr_name, layer)

  def _create_single_layer(self, decoder_layer_class, rngs, mesh=None, **kwargs):
    """Helper to create a single layer."""
    return decoder_layer_class(
        config=self.config,
        mesh=self.mesh if mesh is None else mesh,
        quant=self.quant,
        model_mode=self.model_mode,
        rngs=rngs,
        **kwargs,
    )

  def _create_scanned_layers(
      self,
      decoder_layer_class,
      length: int,
      metadata_axis_name: str,
      rngs: nnx.Rngs,
      **layer_kwargs,
  ):
    """Creates a scanned stack of layers using jax.lax.scan for memory-efficient initialization."""
    return nnx_scan.create_scanned_layers(
        lambda layer_rngs: decoder_layer_class(
            config=self.config,
            mesh=self.mesh,
            model_mode=self.model_mode,
            quant=self.quant,
            rngs=layer_rngs,
            **layer_kwargs,
        ),
        length=length,
        param_scan_axis=self.config.param_scan_axis,
        metadata_axis_name=metadata_axis_name,
        rngs=rngs,
    )

  def _apply_layer_with_remat(self, layer: nnx.Module, y: jax.Array, policy: Any, prevent_cse: bool, **kwargs):
    """Helper to cleanly apply jax.checkpoint to a single unscanned layer or block."""

    # Params are inputs only; just the non-Param state (e.g. RNG counters, quantization statistics) is written back.
    graphdef, params, rest_state = nnx.split(layer, nnx.Param, ...)

    def pure_layer_fn(params_in, rest_in, y_in):
      merged_layer = nnx.merge(graphdef, params_in, rest_in)
      out = merged_layer(y_in, **kwargs)
      _, _, new_rest = nnx.split(merged_layer, nnx.Param, ...)
      return out, new_rest

    checkpointed_fn = jax.checkpoint(pure_layer_fn, policy=policy, prevent_cse=prevent_cse)
    out, new_rest_state = checkpointed_fn(params, rest_state, y)
    nnx.update(layer, new_rest_state)

    return out

  def _apply_layers_sequentially(
      self,
      layers,
      x_in,
      *args,
      length: int,
      kv_caches_stacked=None,
      skip_block_remat: bool = False,
      unroll: int = 1,
      metadata_axis_name: str = "layers",
      forced_routed_experts_scanned=None,
      dspark_target_slots_scanned=None,
      per_iteration_kwargs=None,
      qwag_amax_fn=None,
      **kwargs,
  ):
    """Runs the layer stack using nnx.scan and returns a uniform 3-tuple.

    This is the fuller of the two NNX scan appliers: it also threads external
    (vLLM) KV caches via a static unroll and re-applies scan-axis metadata.
    ``nnx_scan.apply_scanned_layers`` is a leaner, model-agnostic alternative
    (used for the inner scans of scannable blocks); unifying the two is a
    follow-up cleanup.

    Args:
      layers: The stacked NNX module whose params are scanned over.
      x_in: The carry (hidden state) fed into the first layer.
      *args: Positional args broadcast to every layer call.
      length: Number of scan iterations (= number of layers).
      kv_caches_stacked: Optional pytree whose leaves have shape [num_layers,
        ...]. When provided, the i-th slice is passed as `kv_cache=` to layer i
        and the updated caches are returned as a third element of the tuple.
      skip_block_remat: When True, do not wrap the scanned body in
        jax.checkpoint. Used when the scanned module already applies its own
        (finer-grained, e.g. per-layer) remat internally, to avoid double
        rematerialization.
      unroll: Number of scan iterations to unroll into straight-line code
        (forwarded to jax.lax.scan). unroll >= length fully unrolls the loop.
      metadata_axis_name: The name of the scan axis used during layer
        initialization. This must perfectly match the string passed to
        `_create_scanned_layers` (e.g., "layers", "scanned_blocks") to prevent
        strict JAX `pjit` PyTree metadata mismatch errors when using custom
        `nnx.Variable` types (like `MoEBiasVar`).
      forced_routed_experts_scanned: Optional `[length, ...]` array, one slice
        per scan iteration, threaded through jax.lax.scan's xs alongside
        params/state and passed to each layer as `forced_routed_experts=`.
      per_iteration_kwargs: Optional sequence of `length` dicts, the i-th
        holding extra keyword arguments for iteration i only (e.g. the attention
        metadata of one block's sub-layers). Requires `kv_caches_stacked`: only
        its static unroll calls each iteration separately. The values are passed
        as call arguments rather than closed over, so they stay correct when the
        body is wrapped in jax.checkpoint.
      qwag_amax_fn: Optional fn from the stacked params to the per-layer
        (wi_0, wi_1, wo) QWAG amax, passed to each layer as moe_qwag_weight_amax.
      **kwargs: Keyword args forwarded to the layer (filtered by the layer
        signature).

    Returns:
      (final_carry, updated_layers, returned_kv_stacked).

    Raises:
      ValueError: If `per_iteration_kwargs` is given without
        `kv_caches_stacked`, or does not hold one entry per iteration.
    """
    final_carry, out_layers, returned_kv, _ = self._run_layers_sequentially(
        layers,
        x_in,
        *args,
        length=length,
        kv_caches_stacked=kv_caches_stacked,
        skip_block_remat=skip_block_remat,
        unroll=unroll,
        metadata_axis_name=metadata_axis_name,
        forced_routed_experts_scanned=forced_routed_experts_scanned,
        dspark_target_slots_scanned=dspark_target_slots_scanned,
        per_iteration_kwargs=per_iteration_kwargs,
        qwag_amax_fn=qwag_amax_fn,
        track_indexer_state=False,
        **kwargs,
    )
    return final_carry, out_layers, returned_kv

  def _maybe_apply_layers_with_batch_split(
      self,
      layers,
      x_in,
      *args,
      length: int,
      kv_caches_stacked,
      skip_block_remat: bool,
      metadata_axis_name: str,
      forced_routed_experts_scanned,
      dspark_target_slots_scanned=None,
      track_indexer_state: bool = False,
      **kwargs,
  ):
    """Runs `layers` with `enable_batch_split` if supported, else logs why (once) and returns None."""
    if length == 0:
      return None
    stack_name = f"{type(layers).__name__} ({length} layers)"
    try:
      bound = inspect.signature(type(layers).__call__).bind_partial(None, x_in, *args, **kwargs).arguments
    except TypeError:
      bound = {}
    model_mode = bound.get("model_mode", getattr(self, "model_mode", MODEL_MODE_TRAIN))
    blockers = {
        f"model_mode={model_mode!r} is not training": model_mode != MODEL_MODE_TRAIN,
        "the indexer state is tracked across layers (IndexShare)": track_indexer_state,
        "KV caches are passed (inference/decoding)": kv_caches_stacked is not None,
        "forced_routed_experts (router replay) is set": forced_routed_experts_scanned is not None,
        "dspark_target_slots_scanned (DSpark target capture) is set": dspark_target_slots_scanned is not None,
        "parameter_memory_host_offload=True": self.config.parameter_memory_host_offload,
        "quantization stats updates are disabled": getattr(self, "disable_quant_stats_update", False),
    }
    blocking = [reason for reason, blocked in blockers.items() if blocked]
    if blocking:
      batch_split.warn_fallback(stack_name, "; ".join(blocking))
      return None
    reasons: list[str] = []
    inhom_stages = batch_split_inhomogeneous.sublayer_stages(layers, reasons, config=self.config)
    if inhom_stages is None and not reasons:
      reasons = batch_split.unsupported_reasons(layers, self.config)
    if reasons:
      batch_split.warn_fallback(stack_name, "; ".join(reasons))
      return None
    split_reason = batch_split_auto.carry_split_reason(
        x_in, lambda t: batch_split.local_batch_split_reason(t, self.mesh, self.config), self.config
    )
    if split_reason is None:
      split_reason = batch_split.layer_args_unsupported_reason(type(layers), x_in, args, kwargs)
    if split_reason is not None:
      batch_split.warn_fallback(stack_name, split_reason)
      return None
    if inhom_stages is not None:
      bs_res = batch_split_inhomogeneous.apply_layers_with_batch_split(
          layers,
          inhom_stages,
          x_in,
          *args,
          length=length,
          mesh=self.mesh,
          config=self.config,
          metadata_axis_name=metadata_axis_name,
          remat_policy=self._get_scan_safe_remat_policy(),
          prevent_cse=maxtext_utils.should_prevent_cse_in_scanned_layer_remat(self.config),
          **kwargs,
      )
    else:
      bs_res = batch_split.apply_layers_with_batch_split(
          layers,
          x_in,
          *args,
          length=length,
          mesh=self.mesh,
          config=self.config,
          remat_policy=None if skip_block_remat else self.get_remat_policy(),
          prevent_cse=maxtext_utils.should_prevent_cse_in_scanned_layer_remat(self.config),
          **kwargs,
      )
    if bs_res is None:  # batch-split fell back (reason already logged)
      return None
    bs_carry, bs_layers, bs_kv = bs_res
    max_logging.info(f"enable_batch_split=True: batch-splitting {stack_name}.")
    return bs_carry, bs_layers, bs_kv, None

  def _run_layers_sequentially(
      self,
      layers,
      x_in,
      *args,
      length: int,
      kv_caches_stacked=None,
      skip_block_remat: bool = False,
      unroll: int = 1,
      metadata_axis_name: str = "layers",
      forced_routed_experts_scanned=None,
      dspark_target_slots_scanned=None,
      per_iteration_kwargs=None,
      qwag_amax_fn=None,
      track_indexer_state: bool = False,
      start_layer_idx: int = 0,
      cached_indexer_state=None,
      scan_model_mode: str | None = None,
      **kwargs,
  ):
    """Internal implementation shared by `_apply_layers_sequentially` and IndexShare scan."""
    if per_iteration_kwargs is not None:
      if kv_caches_stacked is None:
        raise ValueError(
            "per_iteration_kwargs requires kv_caches_stacked: only the statically unrolled external-cache path calls "
            "each iteration separately."
        )
      if len(per_iteration_kwargs) != length:
        raise ValueError(
            f"per_iteration_kwargs must hold one entry per scan iteration ({length}); got {len(per_iteration_kwargs)}."
        )
    if getattr(self.config, "enable_batch_split", False):
      bs_out = self._maybe_apply_layers_with_batch_split(
          layers,
          x_in,
          *args,
          length=length,
          kv_caches_stacked=kv_caches_stacked,
          skip_block_remat=skip_block_remat,
          metadata_axis_name=metadata_axis_name,
          forced_routed_experts_scanned=forced_routed_experts_scanned,
          dspark_target_slots_scanned=dspark_target_slots_scanned,
          track_indexer_state=track_indexer_state,
          **kwargs,
      )
      if bs_out is not None:
        return bs_out
    if self.config.prefetch_fsdp_weights and not fsdp_prefetch.mesh_uses_fsdp(self.mesh):
      max_logging.info("prefetch_fsdp_weights: no FSDP mesh axis spans more than one device; using the regular scan.")
    elif (
        not track_indexer_state
        and self.config.prefetch_fsdp_weights
        and kv_caches_stacked is None
        and forced_routed_experts_scanned is None
        and dspark_target_slots_scanned is None
        and not self.config.parameter_memory_host_offload
        and not getattr(self, "disable_quant_stats_update", False)
    ):
      prefetch_carry, prefetch_layers, prefetch_kv = self._apply_layers_sequentially_prefetch(
          layers,
          x_in,
          *args,
          length=length,
          skip_block_remat=skip_block_remat,
          metadata_axis_name=metadata_axis_name,
          **kwargs,
      )
      return prefetch_carry, prefetch_layers, prefetch_kv, None
    if length == 0:
      return (
          x_in,
          layers,
          kv_caches_stacked if kv_caches_stacked is not None else None,
          cached_indexer_state,
      )
    policy = self.get_remat_policy()
    if self.config.save_fsdp_gathered_weights:
      policy = save_gathered_fsdp_weights_policy(policy)
    prevent_cse = maxtext_utils.should_prevent_cse_in_scanned_layer_remat(self.config)
    fp8_absmax_paths, fp8_absmax_stacked = [], []
    if kv_caches_stacked is None and not getattr(self, "disable_quant_stats_update", False):
      fp8_hoist_mode = moe.fp8_fake_quant_hoist_mode(self.config)
      if fp8_hoist_mode:
        fp8_absmax_paths, fp8_absmax_stacked = moe.stacked_fp8_fake_quant_absmax(layers, self.config, fp8_hoist_mode)
    use_fp8_absmax = bool(fp8_absmax_paths)
    graphdef, params, state = nnx.split(layers, nnx.Param, ...)

    scan_axis = self.config.param_scan_axis
    if scan_axis != 0:
      params = jax.tree.map(lambda x: jnp.moveaxis(x, scan_axis, 0) if x.ndim > scan_axis else x, params)

    dynamic_graph_init = bool(getattr(self, "disable_quant_stats_update", False))
    updated_graphdef = [graphdef]

    use_kv = kv_caches_stacked is not None
    use_forced_routing = forced_routed_experts_scanned is not None
    use_dspark_slots = dspark_target_slots_scanned is not None
    if use_kv and use_dspark_slots:
      raise ValueError("dspark_target_slots_scanned cannot be combined with external kv_caches_stacked.")
    # The call-time model_mode (layer_args[3]), like Attention._try_fused_qkv_kernel, not the construction-time one.
    call_model_mode = args[3] if len(args) > 3 else kwargs.get("model_mode", self.model_mode)

    gathered_grad_shardings = {}
    if (
        self.config.gather_scanned_kernels_once
        and call_model_mode == MODEL_MODE_TRAIN
        and not use_kv
        and not dynamic_graph_init
        and not self.config.parameter_memory_host_offload
        and not self.config.prefetch_fsdp_weights
    ):
      params = moe.gather_scanned_kernels_once(
          layers, params, self.mesh, self.config.logical_axis_rules, metadata_axis_name=metadata_axis_name
      )
      gathered_grad_shardings = moe.gathered_kernel_grad_shardings(
          layers, self.mesh, self.config.logical_axis_rules, metadata_axis_name=metadata_axis_name
      )

    layer_cls = layers.__class__
    sig = inspect.signature(layer_cls.__call__)
    valid_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters or "kwargs" in sig.parameters}

    def _extract_matching_state(template, full):
      if isinstance(template, nnx.State):
        return nnx.State({k: _extract_matching_state(v, full[k]) for k, v in template.items()})
      elif isinstance(template, dict):
        return {k: _extract_matching_state(v, full[k]) for k, v in template.items()}
      return full

    defer_psum_axes = (
        normalizations.get_deferred_norm_psum_axes(self.config, self.mesh, input_shape=_deferred_norm_input_shape(x_in))
        if not use_kv and not dynamic_graph_init and call_model_mode == MODEL_MODE_TRAIN
        else ()
    )
    use_deferred_norm_grad = bool(defer_psum_axes)
    use_qwag_amax = qwag_amax_fn is not None and not use_kv

    if track_indexer_state:
      if cached_indexer_state is None:
        pattern = index_share_utils.parse_index_share_pattern(
            self.config.index_share_pattern, self.config.num_decoder_layers
        )
        if index_share_utils.is_shared_layer(start_layer_idx, pattern):
          raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
        indexer_model_mode = scan_model_mode if scan_model_mode is not None else kwargs.get("model_mode", self.model_mode)
        if indexer_model_mode == MODEL_MODE_TRAIN or self.config.attention == "paged":
          kv_len = x_in.shape[1]
        elif indexer_model_mode == MODEL_MODE_PREFILL:
          kv_len = self.config.max_prefill_predict_length
        else:
          kv_len = self.config.max_target_length
        effective_k = min(self.config.indexer_topk, kv_len)
        need_score = self.config.indexer_loss_scaling_factor > 0.0 and indexer_model_mode == MODEL_MODE_TRAIN
        # The carry is `(x, IndexerShareState(topk_indices int32 [B, S, min(topk, kv_len)], indexer_score), layer_idx)`.
        # `indexer_score` is `None` at inference and when `indexer_loss_scaling_factor == 0`; with the loss on in
        # training it is the donor's f32 `[B, S, kv_len]` score, which S layers need for their KL term, and the scan
        # retains one copy per layer for the backward pass (`num_layers * B * S * kv_len * 4` bytes).
        init_indices = jnp.zeros((x_in.shape[0], x_in.shape[1], effective_k), dtype=jnp.int32)
        init_score = jnp.zeros((x_in.shape[0], x_in.shape[1], kv_len), dtype=jnp.float32) if need_score else None
        cached_indexer_state = attention_mla.IndexerShareState(
            topk_indices=init_indices,
            indexer_score=init_score,
        )
      init_scan_carry = (x_in, cached_indexer_state, jnp.asarray(start_layer_idx, dtype=jnp.int32))
    else:
      init_scan_carry = x_in

    def layer_fn(carry, scanned_vars):
      fp8_absmax_layer = None
      if use_fp8_absmax:
        # The hoisted absmax rides last in scan_xs; pop it before nnx_remove_scan_axis since it is plain arrays.
        *scanned_vars, fp8_absmax_layer = scanned_vars
        scanned_vars = tuple(scanned_vars)
      # Ensure metadata rank matches the sliced values
      scanned_vars = maxtext_utils_nnx.nnx_remove_scan_axis(scanned_vars, "layers")

      # The QWAG amax and DSpark target slots, when present, sit at the tail of scanned_vars.
      moe_qwag_weight_amax = None
      if use_qwag_amax:
        *scanned_vars, moe_qwag_weight_amax = scanned_vars
        scanned_vars = tuple(scanned_vars)
      dspark_target_slots_layer = None
      if use_dspark_slots:
        *scanned_vars, dspark_target_slots_layer = scanned_vars
        scanned_vars = tuple(scanned_vars)

      # Unpack the sliced variables for THIS layer
      if use_kv:
        current_params, current_state, kv_cache_layer, iteration_kwargs = scanned_vars
        forced_routed_experts_layer = None
      elif use_forced_routing:
        current_params, current_state, forced_routed_experts_layer = scanned_vars
        kv_cache_layer = None
        iteration_kwargs = None
      else:
        current_params, current_state = scanned_vars
        kv_cache_layer = None
        forced_routed_experts_layer = None
        iteration_kwargs = None

      if gathered_grad_shardings:
        current_params = moe.reduce_scatter_gathered_grads(current_params, gathered_grad_shardings)

      if self.config.parameter_memory_host_offload:
        # Order each block's host-to-device copy after the incoming carry so unrolled scans
        # (e.g., Gemma 4 scanned blocks) cannot hoist every block's weights into HBM up front.
        carry, current_params = jax.lax.optimization_barrier((carry, current_params))
        current_params = jax.tree.map(
            lambda x: jax.device_put(x, max_utils.device_space()),
            current_params,
        )
      else:
        current_params = hoist_fsdp_weight_gather(current_params, self.mesh, self.config)

      layer = nnx.merge(graphdef, current_params, current_state)
      sub_layers = (
          (layer.layers_0, layer.layers_1) if hasattr(layer, "layers_0") and hasattr(layer, "layers_1") else (layer,)
      )
      defer_qk_norm = use_deferred_norm_grad and bool(getattr(self.config, "use_fused_qkv_kernel", False))
      for sub in sub_layers:
        for norm_attr in ("pre_self_attention_layer_norm", "post_self_attention_layer_norm"):
          norm_mod = getattr(sub, norm_attr, None)
          if norm_mod is not None and hasattr(norm_mod, "defer_scale_grad_allreduce"):
            norm_mod.defer_scale_grad_allreduce = use_deferred_norm_grad
        self_attn = getattr(sub, "self_attention", None)
        if self_attn is not None and hasattr(self_attn, "defer_qk_norm_grad_allreduce"):
          self_attn.defer_qk_norm_grad_allreduce = defer_qk_norm and _has_deferred_qk_norm(self_attn)

      # Build call kwargs, injecting per-layer kv_cache / forced routing / per-iteration kwargs when available
      call_kwargs = dict(valid_kwargs)
      if kv_cache_layer is not None:
        call_kwargs["kv_cache"] = kv_cache_layer
      if use_forced_routing:
        call_kwargs["forced_routed_experts"] = forced_routed_experts_layer
      if use_dspark_slots:
        call_kwargs["dspark_target_slots"] = dspark_target_slots_layer
      if iteration_kwargs:
        call_kwargs.update(iteration_kwargs)
      if use_qwag_amax:
        call_kwargs["moe_qwag_weight_amax"] = moe_qwag_weight_amax

      if track_indexer_state:
        y_in, current_cached_indexer, lyr_idx = carry
        call_kwargs["cached_indexer_state"] = current_cached_indexer
        call_kwargs["layer_idx"] = lyr_idx
      else:
        y_in = carry

      with moe.fp8_hoisted_absmax_attached(layer, fp8_absmax_paths, fp8_absmax_layer):
        layer_out = layer(y_in, *args, **call_kwargs)

      if isinstance(layer_out, tuple):
        new_carry_y = layer_out[0]
        updated_kv = layer_out[1] if len(layer_out) > 1 else None
        new_indexer_state = layer_out[2] if len(layer_out) > 2 else None
      else:
        new_carry_y = layer_out
        updated_kv = None
        new_indexer_state = None

      if track_indexer_state:
        new_carry = (new_carry_y, new_indexer_state, lyr_idx + 1)
      else:
        new_carry = new_carry_y

      # Extract the updated state to return it
      if dynamic_graph_init:
        new_graphdef, updated_params, updated_state = nnx.split(layer, nnx.Param, ...)
        updated_graphdef[0] = new_graphdef
        returned_params = updated_params
        new_current_state = nnx.State.merge(returned_params, updated_state)
      else:
        # Avoid returning and stacking read-only parameters inside the scan body.
        # This prevents huge unnecessary memory allocation.
        _, _, updated_state = nnx.split(layer, nnx.Param, ...)
        new_current_state = updated_state

      if use_kv:
        return new_carry, (new_current_state, updated_kv)
      return new_carry, new_current_state

    if skip_block_remat or not self._remat_enabled():
      # skip_block_remat: the scanned module applies its own remat internally; wrapping the whole
      # body again would double-remat and recompute the entire block. Remat off (`remat_policy=none`):
      # `policy` is None here, which `jax.checkpoint` would treat as full remat.
      layer_fn_wrapped = layer_fn
    else:
      layer_fn_wrapped = jax.checkpoint(layer_fn, policy=policy, prevent_cse=prevent_cse)

    if use_kv:
      # If kv_caches is provided (e.g., from vLLM), we CANNOT use jax.lax.scan
      # because scanning requires stacking the kv_caches list, which creates a copy
      # and breaks the in-place memory updates required by vLLM's PagedAttention.
      # Therefore, we must unroll the loop statically when kv_caches is provided.

      # kv_caches_stacked is actually the original kv_caches list in this new flow
      kv_caches_list = kv_caches_stacked
      current_carry = init_scan_carry

      for i in range(length):
        # Statically slice the parameters and state for this layer
        current_params = jax.tree.map(lambda x, i=i: x[i], params)
        current_state = jax.tree.map(lambda x, i=i: x[i], state)
        iteration_kwargs = per_iteration_kwargs[i] if per_iteration_kwargs is not None else {}

        # Call the layer
        current_carry, (_, updated_kv) = layer_fn_wrapped(
            current_carry, (current_params, current_state, kv_caches_list[i], iteration_kwargs)
        )

        # Update the list in-place (mutates the list passed by reference)
        kv_caches_list[i] = updated_kv

      if track_indexer_state:
        final_carry, out_indexer_state, _ = current_carry
      else:
        final_carry = current_carry
        out_indexer_state = None

      # We don't need to rebuild scanned_state or return it because during
      # inference with vLLM, parameters do not change and we don't need intermediates.
      return final_carry, layers, None, out_indexer_state
    else:
      params = maxtext_utils_nnx.nnx_ensure_scan_leading_axis(params, length)
      state = maxtext_utils_nnx.nnx_ensure_scan_leading_axis(state, length)

      if use_deferred_norm_grad:
        if hasattr(layers, "layers_0") and hasattr(layers, "layers_1"):
          defer_targets = set()
          for sub_name in ("layers_0", "layers_1"):
            sub_layer = getattr(layers, sub_name)
            defer_targets.add((sub_name, "pre_self_attention_layer_norm", "scale"))
            defer_targets.add((sub_name, "post_self_attention_layer_norm", "scale"))
            if getattr(self.config, "use_fused_qkv_kernel", False) and _has_deferred_qk_norm(
                getattr(sub_layer, "self_attention", None)
            ):
              defer_targets.add((sub_name, "self_attention", "query_norm", "scale"))
              defer_targets.add((sub_name, "self_attention", "key_norm", "scale"))
        else:
          defer_targets = {
              ("pre_self_attention_layer_norm", "scale"),
              ("post_self_attention_layer_norm", "scale"),
          }
          if getattr(self.config, "use_fused_qkv_kernel", False) and _has_deferred_qk_norm(
              getattr(layers, "self_attention", None)
          ):
            defer_targets.add(("self_attention", "query_norm", "scale"))
            defer_targets.add(("self_attention", "key_norm", "scale"))
        params = _wrap_deferred_norm_scales(params, defer_targets, self.mesh, defer_psum_axes)

      if use_forced_routing:
        scan_xs = (params, state, forced_routed_experts_scanned)
      else:
        scan_xs = (params, state)
      if use_dspark_slots:
        scan_xs = scan_xs + (dspark_target_slots_scanned,)
      if use_qwag_amax:
        scan_xs = scan_xs + (qwag_amax_fn(params),)
      if use_fp8_absmax:
        scan_xs = scan_xs + (fp8_absmax_stacked,)
      scan_res_carry, scanned_state = jax.lax.scan(layer_fn_wrapped, init_scan_carry, scan_xs, unroll=unroll)
      returned_kv_stacked = None

      if track_indexer_state:
        final_carry, out_indexer_state, _ = scan_res_carry
      else:
        final_carry = scan_res_carry
        out_indexer_state = None

      # Move the scan axis to each variable's param_scan_axis and restore its name
      # in the sharding metadata. jax.lax.scan emits it at position 0.
      scanned_state = maxtext_utils_nnx.nnx_add_and_sync_scan_axis(scanned_state, metadata_axis_name)

    if dynamic_graph_init:
      # If graph changed, we need to merge with the new graphdef.
      # Note: scanned_state here is the full state (Params + rest).
      new_params, new_rest = scanned_state.split(nnx.Param, ...)
      out_layers = nnx.merge(updated_graphdef[0], new_params, new_rest)
    else:
      clean_state = nnx.filter_state(scanned_state, nnx.Not(nnx.RngState))
      nnx.update(layers, clean_state)
      out_layers = layers

    return final_carry, out_layers, returned_kv_stacked if use_kv else None, out_indexer_state

  def _apply_layers_sequentially_prefetch(
      self,
      layers,
      x_in,
      *args,
      length: int,
      skip_block_remat: bool = False,
      metadata_axis_name: str = "layers",
      **kwargs,
  ):
    """Runs the scanned layer stack with FSDP weight prefetching (see `fsdp_prefetch`).

    Inhomogeneous blocks (e.g. Qwen3.5) are prefetched one sub-layer at a time (see
    `fsdp_prefetch_inhomogeneous`), each sub-layer under its own remat, so `skip_block_remat`
    only applies to whole-module prefetching.
    """
    prefetch_kwargs = {
        "length": length,
        "mesh": self.mesh,
        "config": self.config,
        "remat_policy": self.get_remat_policy(),
        "prevent_cse": maxtext_utils.should_prevent_cse_in_scanned_layer_remat(self.config),
    }
    stages = fsdp_prefetch_inhomogeneous.sublayer_stages(layers)
    if stages is not None:
      return fsdp_prefetch_inhomogeneous.apply_layers_with_fsdp_prefetch(
          layers, stages, x_in, *args, **prefetch_kwargs, **kwargs
      )
    return fsdp_prefetch.apply_layers_with_fsdp_prefetch(
        layers,
        x_in,
        *args,
        skip_block_remat=skip_block_remat,
        metadata_axis_name=metadata_axis_name,
        **prefetch_kwargs,
        **kwargs,
    )

  def _can_precompute_moe_qwag_amax(self) -> bool:
    """Whether dynamic QWAG weight amax can be hoisted and precomputed before a layer scan."""
    cfg = self.config
    if moe_qwag_flag(cfg) is None or not quantizations.is_dynamic_qwag_calibration(
        cfg.weight_quantization_calibration_method
    ):
      return False
    # The precompute reads the stored params. Fall back to RoutedMoE's per-layer amax when it transforms the weights
    # first (fp8 storage, fake quant, sparsity), when the MoE call does not take the amax (mHC), or when the params
    # are on the host (the scan moves them to the device one layer at a time).
    return not (
        cfg.fp8_moe
        or getattr(cfg, "moe_quant_dtype", "bf16") != "bf16"
        or is_fp8_dtype(get_weight_dtype(cfg, "routed_experts"))
        or cfg.fp8_moe_fake_quant
        or getattr(cfg, "moe_fake_quant_dtype", "bf16") != "bf16"
        or (cfg.weight_sparsity_n and cfg.weight_sparsity_m)
        or cfg.mhc_expansion_rate > 1
        or cfg.parameter_memory_host_offload
    )

  def _deepseek_moe_qwag_amax_fn(self):
    """With dynamic QWAG, returns the per-layer (wi_0, wi_1, wo) amax fn for the DeepSeek MoE stack, else None."""
    if not self._can_precompute_moe_qwag_amax():
      return None
    return lambda params: moe.scanned_qwag_weight_amax(
        params["DeepSeekMoeBlock_0"]["MoeBlock_0"],
        self.config.dtype,
        self.config.moe_weight_quantization_granularity,
    )

  def _qwen3_hybrid_moe_qwag_amax_fn(self):
    """With dynamic QWAG, returns the per-block (local_amax, global_amax) fn for Qwen3 hybrid scans, else None."""
    cfg = self.config
    if not self._can_precompute_moe_qwag_amax() or getattr(cfg, "num_experts", 1) <= 1:
      return None

    def _compute(params):
      local_amax = None
      if "local_layers" in params and params["local_layers"]:
        routed = params["local_layers"]["mlp"]["routed_experts"]
        wo = routed["wo"]
        wo_val = wo.get_value() if isinstance(wo, nnx.Variable) else wo
        scan_axis = cfg.param_scan_axis
        # `_run_layers_sequentially` already moved the outer block scan axis from `scan_axis` to axis 0.
        # `inner_ndim` (`wo_val.ndim - 1`, e.g., 4 for stacked `[num_local, E, K, N]`) is the rank of the stacked
        # `local_layers` parameter checked by `nnx_scan.create_scanned_layers`, not the per-layer weight rank (3).
        # `create_scanned_layers` placed `num_local` at `scan_axis` whenever `inner_ndim > scan_axis`, so after
        # the outer shift it sits at `scan_axis + 1` (else axis 1 when `scan_axis == 0` or `>= inner_ndim`).
        inner_axis = scan_axis + 1 if 0 < scan_axis < wo_val.ndim - 1 else 1
        local_amax = moe.scanned_qwag_weight_amax(
            routed, cfg.dtype, cfg.moe_weight_quantization_granularity, layer_axis=(0, inner_axis)
        )
        if inner_axis != 1:
          local_amax = jax.tree.map(lambda a: jnp.moveaxis(a, inner_axis, 1), local_amax)
      global_amax = None
      if "global_layer" in params and params["global_layer"]:
        global_amax = moe.scanned_qwag_weight_amax(
            params["global_layer"]["mlp"]["routed_experts"],
            cfg.dtype,
            cfg.moe_weight_quantization_granularity,
            layer_axis=0,
        )
      return (local_amax, global_amax)

    return _compute

  def get_decoder_layers(self):
    """Retrieves decoder layer classes based on config using a dictionary lookup."""
    cfg = self.config

    def get_scannable(normal_cls, scannable_cls):
      return [scannable_cls] if cfg.scan_layers else [normal_cls]

    def get_deepseek():
      return [deepseek.DeepSeekDenseLayer, deepseek.DeepSeekMoELayer]

    layer_map = {
        DecoderBlockType.DEFAULT: [NNXDecoderLayer],
        DecoderBlockType.LLAMA2: [llama2.LlamaDecoderLayer],
        DecoderBlockType.MISTRAL: [mistral.MistralDecoderLayer],
        DecoderBlockType.MIXTRAL: [mixtral.MixtralDecoderLayer],
        DecoderBlockType.GEMMA: [gemma.GemmaDecoderLayer],
        DecoderBlockType.GEMMA2: [gemma2.Gemma2DecoderLayer],
        DecoderBlockType.GEMMA3: [gemma3.Gemma3DecoderLayer],
        DecoderBlockType.GEMMA4: get_scannable(gemma4.Gemma4DecoderLayer, gemma4.Gemma4ScannableBlock),
        DecoderBlockType.GEMMA4_SMALL: [gemma4_small.Gemma4SmallDecoderLayer],
        DecoderBlockType.GPT3: [gpt3.Gpt3DecoderLayer],
        DecoderBlockType.QWEN2: [qwen2.Qwen2DecoderLayer],
        DecoderBlockType.QWEN3: [qwen3.Qwen3DecoderLayer],
        DecoderBlockType.QWEN3_MOE: [qwen3.Qwen3MoeDecoderLayer],
        DecoderBlockType.QWEN3_CUSTOM_MOE: [qwen3_custom.Qwen3CustomMoeDecoderLayer],
        DecoderBlockType.SIMPLE: [simple_layer.SimpleDecoderLayer],
        DecoderBlockType.SIMPLE_MLP: [simple_layer.SimpleMlpDecoderLayer],
        DecoderBlockType.DEEPSEEK: get_deepseek(),
        DecoderBlockType.GLM5: [glm5.GLMDenseLayer, glm5.GLMMoELayer],
        DecoderBlockType.DEEPSEEK4: get_scannable(deepseek4.DeepSeek4DecoderLayer, deepseek4.DeepSeek4ScannableBlock),
        # DeepSeek-V4.1 builds its own (heterogeneous) layer stacks in `_init_deepseek41_layers`.
        DecoderBlockType.DEEPSEEK41: [deepseek41.DeepSeek41DecoderLayer],
        DecoderBlockType.GPT_OSS: get_scannable(gpt_oss.GptOssDecoderLayer, gpt_oss.GptOssScannableBlock),
        DecoderBlockType.QWEN3_NEXT: get_scannable(qwen3.Qwen3NextDecoderLayer, qwen3.Qwen3NextScannableBlock),
        DecoderBlockType.QWEN3_5: get_scannable(qwen3_5.Qwen3_5DecoderLayer, qwen3_5.Qwen3_5ScannableBlock),
        DecoderBlockType.LLAMA4: get_scannable(llama4.Llama4DecoderLayer, llama4.Llama4ScannableBlock),
        DecoderBlockType.OLMO3: get_scannable(olmo3.Olmo3DecoderLayer, olmo3.Olmo3ScannableBlock),
        DecoderBlockType.ENVY: get_scannable(envy.EnvyDecoderLayer, envy.EnvyScannableBlock),
        DecoderBlockType.WEAVER: [weaver.WeaverMoTDecoderLayer],
        DecoderBlockType.MING: get_scannable(ming.MingDecoderLayer, ming.MingScannableBlock),
        DecoderBlockType.HY4: get_scannable(hy4.Hy4DecoderLayer, hy4.Hy4ScannableBlock),
        DecoderBlockType.KIMI_LINEAR: [kimi_k3.KimiK3DecoderLayer],
        DecoderBlockType.MUSE_SPARK: get_scannable(muse_spark.MuseSparkDecoderLayer, muse_spark.MuseSparkScannableBlock),
        DecoderBlockType.MUIR: [muir.MuirDecoderLayer],
        DecoderBlockType.FLINT: get_scannable(flint.FlintDecoderLayer, flint.FlintScannableBlock),
    }

    if cfg.decoder_block not in layer_map:
      raise ValueError(f"Incorrect decoder_block name {cfg.decoder_block.value=}")

    return layer_map[cfg.decoder_block]

  # Keep MLP remat names in minimal_policy and get_remat_policy in sync with
  # `_REMAT_PRESET_MLP_NAMES` in configs/types.py.
  def minimal_policy(self, with_context=False, with_quantization=False):
    """Helper for creating minimal checkpoint policies."""
    names = [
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
    if with_context:
      names.append("context")
    if with_quantization:
      names.append("te_quantized_operands")
    return jax.checkpoint_policies.save_only_these_names(*names)

  def _effective_remat_policy(self):
    """Returns `remat_policy_override` when set, otherwise `config.remat_policy`."""
    override = getattr(self, "remat_policy_override", None)
    if override is None:
      return self.config.remat_policy
    return override

  def _remat_enabled(self) -> bool:
    """Returns whether decoder layers are wrapped in `jax.checkpoint`.

    `get_remat_policy()` returns `None` both when remat is off (`remat_policy=none`, which pyconfig
    turns into `None`) and for `remat_policy=full`, where `None` is `jax.checkpoint`'s full-remat
    policy. So callers cannot tell the two apart from the policy alone.
    """
    remat_policy = self._effective_remat_policy()
    return bool(remat_policy) and remat_policy != "none"

  def _get_scan_safe_remat_policy(self):
    """Returns a remat policy keeping offloaded residuals on device across trip-count-one scans."""
    remat_policy = self._effective_remat_policy()
    if not remat_policy or remat_policy == "none":
      return None
    # Offloaded residuals cannot cross the trip-count-one boundary, so keep them on device.
    policy_cfg = types.SimpleNamespace(
        moe_ring_pipeline_mode=self.config.moe_ring_pipeline_mode,
        remat_policy=remat_policy,
        tensors_on_device=self.config.tensors_on_device,
        tensors_to_offload=self.config.tensors_to_offload,
        context_parallel_attention_load_balance_hoist_ids=self.config.context_parallel_attention_load_balance_hoist_ids,
    )
    save_names, offload_names = maxtext_utils.get_save_and_offload_names(policy_cfg)
    if offload_names:
      log_key = (remat_policy, tuple(offload_names))
      if getattr(self, "_logged_scan_safe_offload_key", None) != log_key:
        self._logged_scan_safe_offload_key = log_key
        max_logging.log(f"Per-layer scan remat ({remat_policy}): keeping offloaded residuals on device: {offload_names}")
    if save_names or offload_names:
      return jax.checkpoint_policies.save_only_these_names(*(save_names + offload_names))
    return self.get_remat_policy()

  def _sync_remat_policy_override(self, *blocks: nnx.Module) -> None:
    """Propagates `remat_policy_override` (or clears stale overrides) onto child blocks."""
    override = getattr(self, "remat_policy_override", None)
    if override is None:
      policy_fn = None
      scan_safe_fn = None
    else:
      policy_fn = self.get_remat_policy()
      scan_safe_fn = self._get_scan_safe_remat_policy()
    for block in blocks:
      block.remat_policy_override = override
      block.remat_policy_fn_override = policy_fn
      block.scan_safe_remat_policy_fn_override = scan_safe_fn

  def get_remat_policy(self):
    """Get remat policy for jax.checkpoint."""
    policy = None
    cfg = self.config
    remat_policy = self._effective_remat_policy()
    if remat_policy and remat_policy != "none":
      if remat_policy in {"minimal_with_context", "minimal_flash"}:
        if remat_policy == "minimal_flash":
          max_logging.log("WARNING: 'minimal_flash' will be deprecated soon, please use 'minimal_with_context' instead.")
        policy = self.minimal_policy(with_context=True)
      elif remat_policy == "minimal":
        policy = self.minimal_policy()
      elif remat_policy == "minimal_with_quantization":
        if cfg.scan_layers:
          warnings.warn(
              "Scan layers can introduce overhead to checkpointed values that in some configurations is slower"
              "than not checkpointing at all. If you are using scan layers, benchmark with and without quantization "
              "checkpointing in your workflow to see which is faster. Without scan layers, checkpointing quantizations is "
              "beneficial for performance."
          )
        policy = self.minimal_policy(with_context=False, with_quantization=True)
      elif remat_policy == "minimal_with_context_and_quantization":
        if cfg.scan_layers:
          warnings.warn(
              "Scan layers can introduce overhead to checkpointed values that in some configurations is slower"
              "than not checkpointing at all. If you are using scan layers, benchmark with and without quantization "
              "checkpointing in your workflow to see which is faster. Without scan layers, checkpointing quantizations is "
              "beneficial for performance."
          )
        policy = self.minimal_policy(with_context=True, with_quantization=True)
      elif remat_policy == "save_dot_with_context_except_mlp":
        policy = jax.checkpoint_policies.save_only_these_names(
            "query_proj",
            "value_proj",
            "key_proj",
            "kv_proj",
            "qkv_proj",
            "context",
            "out_proj",
        )
      elif remat_policy == "save_dot_except_mlpwi":
        policy = jax.checkpoint_policies.save_only_these_names(
            "query_proj",
            "value_proj",
            "key_proj",
            "kv_proj",
            "qkv_proj",
            "out_proj",
            "mlpwo",
        )
      elif remat_policy == "save_dot_except_mlp":
        policy = jax.checkpoint_policies.save_only_these_names(
            "query_proj",
            "value_proj",
            "key_proj",
            "kv_proj",
            "qkv_proj",
            "out_proj",
        )
      elif remat_policy == "save_qkv_proj":
        policy = jax.checkpoint_policies.save_only_these_names(
            "query_proj",
            "value_proj",
            "key_proj",
            "kv_proj",
            "qkv_proj",
        )
      elif remat_policy in {"qkv_proj_offloaded", "minimal_offloaded", "custom"}:
        save_names, offload_names = maxtext_utils.get_save_and_offload_names(cfg)
        policy = jax.checkpoint_policies.save_and_offload_only_these_names(
            names_which_can_be_saved=save_names,
            names_which_can_be_offloaded=offload_names,
            offload_src="device",
            offload_dst="pinned_host",
        )
      elif remat_policy == "save_out_proj":
        policy = jax.checkpoint_policies.save_only_these_names("out_proj")
      else:
        assert remat_policy == "full", "Remat policy needs to be on list of remat policies"
        policy = None
      if cfg.moe_ring_pipeline_mode == "combine_per_chunk" and remat_policy not in {
          "qkv_proj_offloaded",
          "minimal_offloaded",
          "custom",
      }:
        policy = _save_moe_combine_order_policy(policy)
    return policy

  def get_norm_layer(self, num_features: int, rngs: nnx.Rngs):
    """get normalization layer (return type inherits from nn.Module)"""
    if self.config.decoder_block in {
        DecoderBlockType.DEFAULT,
        DecoderBlockType.LLAMA2,
        DecoderBlockType.MISTRAL,
        DecoderBlockType.MIXTRAL,
        DecoderBlockType.DEEPSEEK,
        DecoderBlockType.DEEPSEEK4,
        DecoderBlockType.GLM5,
        DecoderBlockType.DEEPSEEK41,
        DecoderBlockType.GEMMA,
        DecoderBlockType.GEMMA2,
        DecoderBlockType.GEMMA3,
        DecoderBlockType.GEMMA4,
        DecoderBlockType.GEMMA4_SMALL,
        DecoderBlockType.QWEN2,
        DecoderBlockType.QWEN3,
        DecoderBlockType.QWEN3_MOE,
        DecoderBlockType.QWEN3_CUSTOM_MOE,
        DecoderBlockType.GPT_OSS,
        DecoderBlockType.SIMPLE,
        DecoderBlockType.SIMPLE_MLP,
        DecoderBlockType.LLAMA4,
        DecoderBlockType.OLMO3,
        DecoderBlockType.ENVY,
        DecoderBlockType.MING,
        DecoderBlockType.HY4,
        DecoderBlockType.KIMI_LINEAR,
        DecoderBlockType.MUIR,
    }:
      return functools.partial(
          RMSNorm,
          num_features=num_features,
          shard_mode=self.config.shard_mode,
          rngs=rngs,
      )
    elif self.config.decoder_block == DecoderBlockType.GPT3:
      return functools.partial(
          gpt3.Gpt3LayerNorm,
          num_features=num_features,
          shard_mode=self.config.shard_mode,
          reductions_in_fp32=False,
          use_bias=True,
          rngs=rngs,
      )
    elif self.config.decoder_block in {
        DecoderBlockType.QWEN3_NEXT,
        DecoderBlockType.QWEN3_5,
    }:
      return functools.partial(
          normalizations.Qwen3NextRMSNorm,
          num_features=num_features,
          shard_mode=self.config.shard_mode,
          rngs=rngs,
      )
    elif self.config.decoder_block == DecoderBlockType.MUSE_SPARK:
      return functools.partial(
          muse_spark.MuseSparkRMSNorm,
          num_features=num_features,
          shard_mode=self.config.shard_mode,
          with_scale=True,
          rngs=rngs,
      )
    elif self.config.decoder_block == DecoderBlockType.FLINT:
      return functools.partial(
          RMSNorm,
          num_features=num_features,
          shard_mode=self.config.shard_mode,
          scale_in_fp32=True,
          rngs=rngs,
      )
    else:
      raise ValueError(f"Incorrect decoder_block name {self.config.decoder_block.value=}")

  def _apply_embedding(
      self,
      shared_embedding: nnx.Module,
      decoder_input_tokens,
      decoder_positions,
      deterministic,
      model_mode,
      multimodal_input=None,
      decoder_input_embeddings=None,
  ):
    """Applies token and positional embeddings to the input tokens."""

    cfg = self.config

    # vLLM passes token IDs for text-only requests, but passes complete, premerged
    # text and multimodal embeddings for multimodal requests. The latter enter
    # through `decoder_input_embeddings` to avoid embedding and merging them again.
    y = (
        decoder_input_embeddings
        if decoder_input_embeddings is not None
        else self.embed_tokens(shared_embedding, decoder_input_tokens, model_mode)
    )

    # Precomputed embeddings are complete (including any multimodal replacements),
    # so only merge modality embeddings when token embeddings were created here.
    if decoder_input_embeddings is None and multimodal_input is not None:
      image_embeddings = multimodal_input.image_embeddings
      bidirectional_mask = multimodal_input.bidirectional_mask
      image_masks = multimodal_input.image_masks
      video_embeddings = getattr(multimodal_input, "video_embeddings", None)
      video_masks = getattr(multimodal_input, "video_masks", None)
      bidirectional_mask_video = getattr(multimodal_input, "bidirectional_mask_video", None)
      audio_embeddings = multimodal_input.audio_embeddings
      audio_masks = multimodal_input.audio_masks

      if image_embeddings is not None and cfg.use_multimodal:
        if cfg.vision_encoder_block == VisionEncoderBlockType.DEEPSEEK41 or cfg.model_name in {
            "gemma3-4b",
            "gemma3-12b",
            "gemma3-27b",
            "gemma4-12b",
            "gemma4-26b",
            "gemma4-31b",
            "gemma4-e2b",
            "gemma4-e4b",
            "llama4-17b-16e",
            "llama4-17b-128e",
            "qwen3-omni-30b-a3b",
            "qwen3-vl-2b",
            "qwen3-vl-4b",
            "qwen3-vl-30b-a3b",
            "qwen3.5-9b",
            "qwen3.5-35b-a3b",
            "qwen3.5-35b-a3b-fp8",
            "qwen3.5-35b-fp8",
            "qwen3.5-397b-a17b",
            "qwen3.5-397b-a17b-fp8",
            "maxtext-omni-gemma3-qwen3",
            "weaver-mini",
            "weaver-max",
        }:
          image_grids = getattr(multimodal_input, "image_grids", None)
          if cfg.vision_encoder_block == VisionEncoderBlockType.DEEPSEEK41 and image_grids is not None:
            from maxtext.models import deepseek41_vision  # pylint: disable=import-outside-toplevel

            token_masks = deepseek41_vision.compute_image_span_mask(
                image_grids,
                span_len_max=image_embeddings.shape[-2],
                downsample_ratio=cfg.ds41_vision_downsample_ratio,
                image_masks=image_masks,
            )
          else:
            token_masks = image_masks
          y = mm_utils.merge_mm_embeddings(
              text_embeddings=y,
              multimodal_embeddings=image_embeddings,
              mask=bidirectional_mask,
              token_masks=token_masks,
          )
        else:
          raise ValueError(f"Unsupported model_name for multimodal: {cfg.model_name}")

      if video_embeddings is not None and cfg.use_multimodal:
        if cfg.model_name in {
            "qwen3-omni-30b-a3b",
            "qwen3-vl-2b",
            "qwen3-vl-4b",
            "qwen3-vl-30b-a3b",
            "qwen3.5-9b",
            "qwen3.5-35b-a3b",
            "qwen3.5-35b-a3b-fp8",
            "qwen3.5-35b-fp8",
            "qwen3.5-397b-a17b",
            "qwen3.5-397b-a17b-fp8",
            "weaver-mini",
            "weaver-max",
        }:
          y = mm_utils.merge_mm_embeddings(
              text_embeddings=y,
              multimodal_embeddings=video_embeddings,
              mask=bidirectional_mask_video,
              token_masks=video_masks,
          )
        else:
          raise ValueError(f"Unsupported model_name for video: {cfg.model_name}")

      if audio_embeddings is not None and cfg.use_audio:
        if cfg.model_name in {"qwen3-omni-30b-a3b", "ming-3.0-audio-tiny"}:
          y = mm_utils.merge_mm_embeddings(
              text_embeddings=y,
              multimodal_embeddings=audio_embeddings,
              mask=audio_masks,
              token_masks=None,
          )
        else:
          raise ValueError(f"Unsupported model_name for audio: {cfg.model_name}")

    y = self.dropout(y, deterministic=deterministic)
    y = y.astype(cfg.dtype)

    if cfg.use_untrainable_positional_embedding:
      y += self.positional_embedding(y, decoder_positions)

    if cfg.trainable_position_size > 0 and self.position_embedder:
      y += self.position_embedder(decoder_positions.astype("int32"), model_mode=model_mode)

    return y

  def embed_tokens(self, shared_embedding, decoder_input_tokens, model_mode):
    """Looks up the token embeddings, before dropout and positional embeddings."""
    lookup_fn = None
    if self.config.prefetch_fsdp_weights and self.config.shard_mode == ShardMode.EXPLICIT:
      # `token_embedder` is outside the scanned decoder loop; wrap `.at[inputs].get(...)` so its
      # backward FSDP gradient reduction uses an explicit SparseCore `reduce-scatter`.
      lookup_fn = functools.partial(fsdp_prefetch.explicit_fsdp_embed_lookup, mesh=self.mesh)
    y = shared_embedding(decoder_input_tokens.astype("int32"), model_mode=model_mode, lookup_fn=lookup_fn)
    if self.is_muse_spark:
      y = self.embed_norm(y)
    return y

  def _reduce_mhc_streams(self, y):
    """Collapses a 4D mHC hidden state down to 3D.

    `[batch, length, mhc_expansion_rate, emb_dim]` --> `[batch, length, emb_dim]`.

    This is a no-op for non-mHC models and for states that are already collapsed, so it
    is safe to call on any path that requires a 3D state.

    Args:
      y: Hidden state tensor, either already 3D or an expanded 4D mHC state.

    Returns:
      The hidden state with the parallel-stream axis removed.
    """
    cfg = self.config
    if cfg.mhc_expansion_rate <= 1 or y.ndim < 4:
      return y
    if self.is_deepseek4 or self.is_hy4:
      return self.hc_head(y)
    # (batch, length, mhc_expansion_rate, emb_dim) --> (batch, length, emb_dim)
    _, mhc_reduce_fn = mhc.get_functions(cfg.mhc_expansion_rate)
    return mhc_reduce_fn(y)

  def _reshard_activations_to_rules(self, y):
    """Under EXPLICIT sharding, reshards the [batch, length, embed] activations to the logical axis rules in context.

    The PP-as-DP rules add 'stage' to the batch sharding of the decoder layers outside the pipeline, and the carry of a
    scanned layer stack must keep its type, sharding included, so the activations enter those layers in that layout.
    """
    if self.config.shard_mode != ShardMode.EXPLICIT:
      return y
    return sharding.maybe_shard_with_logical(
        y,
        ("activation_batch", "activation_length", "activation_embed"),
        self.mesh,
        self.config.shard_mode,
        debug_sharding=self.config.debug_sharding,
    )

  def apply_decoder_norm(self, y, reduce_mhc=True):
    """Applies the decoder's final normalization (`decoder_norm`) to a hidden state.

    Args:
      y: Hidden state tensor, either 3D or an expanded 4D mHC state.
      reduce_mhc: If True (default), collapses the parallel hyper-connection streams to 3D
        before normalizing.

    Returns:
      The normalized hidden state.
    """
    if reduce_mhc:
      y = self._reduce_mhc_streams(y)
    if self.config.shard_mode == ShardMode.EXPLICIT:
      # Under pipeline parallelism the hidden state stays split over 'stage' like the logits (stage acts as data).
      batch_axis = (
          "activation_embed_and_logits_batch"
          if getattr(self.config, "using_pipeline_parallelism", False)
          else "activation_batch"
      )
      norm_out_sharding = create_sharding(
          self.mesh,
          (batch_axis, "activation_length", "activation_embed"),
      )
    else:
      norm_out_sharding = None
    return self.decoder_norm(y, out_sharding=norm_out_sharding)

  def apply_output_head(self, shared_embedding, y, deterministic, model_mode, normalize_y=True, reduce_mhc=True):
    """Applies final normalization and projects hidden states to logits.

    Args:
      shared_embedding: Shared token embedding layer for tied logit projection.
      y: Input hidden state tensor to project to logits.
      deterministic: Whether dropout is disabled.
      model_mode: Operational mode (e.g. MODEL_MODE_TRAIN, MODEL_MODE_PREFILL).
      normalize_y: If True (default), applies the main decoder final normalization
        (decoder_norm) before projecting to logits. Set to False when `y` is already
        normalized: when called from Multi-Token Prediction (MTP), which applies its
        own dedicated final norm (mtp_k_final_norm), or when the decoder has already
        applied `decoder_norm` because `mtp_norm_main_hidden_state` is enabled.
      reduce_mhc: If True (default), collapses the parallel hyper-connection (mHC)
        streams of a 4D `[batch, seq, mhc_expansion_rate, emb]` hidden state down to
        3D before normalizing. Set to False when the caller has already reduced the
        state itself (MTP applies its own per-depth `hc_head`).
    """

    cfg = self.config
    if reduce_mhc:
      y = self._reduce_mhc_streams(y)

    if normalize_y:
      y = self.apply_decoder_norm(y, reduce_mhc=False)
    y = self.dropout(y, deterministic=deterministic)  # NNX call

    head_in_axes, _, head_out_axes = self.lm_head_axes
    if model_mode in {MODEL_MODE_PREFILL, MODEL_MODE_AUTOREGRESSIVE}:
      out_sharding = create_sharding(self.mesh, (None, None, "activation_vocab"))
    else:
      out_sharding = create_sharding(self.mesh, head_out_axes)

    # [batch, length, emb_dim] -> [batch, length, vocab_size]
    if cfg.logits_via_embedding:
      # Use the transpose of embedding matrix for logit transform.
      embedding_table = shared_embedding.embedding[...]
      if cfg.distill_fused_lm_head and model_mode == MODEL_MODE_TRAIN:
        # Distillation computes the logits from (hidden states, embedding table) in sequence chunks.
        return (y, embedding_table)
      attend_dtype = jnp.float32 if cfg.logits_dot_in_fp32 else cfg.dtype
      # Release the head's input and embedding cotangents together, so the backward pass does not keep
      # the [batch, length, vocab] dlogits alive until the embedding-gradient matmul (see max_utils.tie_cotangents).
      y_head, head_table = y, embedding_table
      if cfg.tie_lm_head_cotangents:
        y_head, head_table = max_utils.tie_cotangents(y, embedding_table)
      logits = attend_on_embedding(y_head, head_table, attend_dtype, self.config, out_sharding)

      if self.config.normalize_embedding_logits:
        # Correctly normalize pre-softmax logits for this shared case.
        logits = logits / jnp.sqrt(y.shape[-1])
      if cfg.final_logits_soft_cap:
        logits = logits / cfg.final_logits_soft_cap
        logits = jnp.tanh(logits) * cfg.final_logits_soft_cap
    else:
      if head_in_axes is not None:
        # Gather the hidden state off the FSDP axes; the kernel stays put.
        y = sharding.maybe_shard_with_logical(
            y, head_in_axes, self.mesh, cfg.shard_mode, debug_sharding=cfg.debug_sharding
        )
      kernel_all_gather_fn = None
      if head_in_axes is None and cfg.prefetch_fsdp_weights and cfg.shard_mode == ShardMode.EXPLICIT:
        # `logits_dense` is outside the scanned decoder loop; wrap its FSDP all-gather so the
        # backward weight gradient uses an explicit SparseCore `reduce-scatter`.
        kernel_all_gather_fn = functools.partial(fsdp_prefetch.explicit_fsdp_weight, mesh=self.mesh)
      # Release the head's input and weight cotangents together, so the backward pass does not keep
      # the [batch, length, vocab] dlogits alive until the weight-gradient matmul (see max_utils.tie_cotangents).
      if cfg.tie_lm_head_cotangents:
        head_graphdef, head_state = nnx.split(self.logits_dense)
        y_head, head_state = max_utils.tie_cotangents(y, head_state)
        logits = nnx.merge(head_graphdef, head_state)(
            y_head, out_sharding=out_sharding, kernel_all_gather_fn=kernel_all_gather_fn
        )
      else:
        logits = self.logits_dense(y, out_sharding=out_sharding, kernel_all_gather_fn=kernel_all_gather_fn)
      if self.is_muse_spark:
        logits = logits * cfg.muse_spark_output_multiplier
      if cfg.final_logits_soft_cap:
        logits = logits / cfg.final_logits_soft_cap
        logits = jnp.tanh(logits) * cfg.final_logits_soft_cap

    if self.config.cast_logits_to_fp32:
      logits = logits.astype(jnp.float32)

    return logits

  def _build_linen_params(self, moe_stack: nnx.Module) -> dict:
    """
    Bridges NNX to Linen by creating a dictionary that mimics the exact variable
    structure expected by `deepseek_batchsplit.fetch_weights`.
    """
    state_dict = nnx.state(moe_stack, (nnx.Param, moe.MoEBiasVar))
    moe_block = state_dict.get("moe_block", state_dict.get("DeepSeekMoeBlock_0"))

    # When param_scan_axis != 0, nnx.Param variables are stacked at param_scan_axis,
    # but MoEBiasVar (being non-Param) was stacked at axis 0.
    # Align MoEBiasVar's layer dimension with param_scan_axis for batchsplit.
    if self.config.routed_bias and self.config.param_scan_axis != 0 and moe_block is not None:
      bias_var = moe_block["MoeBlock_0"]["gate"]["bias"]
      bias_val = getattr(bias_var, "value", bias_var)
      if hasattr(bias_val, "ndim") and bias_val.ndim >= 2:
        moe_block["MoeBlock_0"]["gate"]["bias"] = jnp.swapaxes(bias_val, 0, self.config.param_scan_axis)

    return {
        "pre_self_attention_layer_norm": state_dict["pre_self_attention_layer_norm"],
        "post_self_attention_layer_norm": state_dict["post_self_attention_layer_norm"],
        "self_attention": state_dict["self_attention"],
        "DeepSeekMoeBlock_0": moe_block,
        "mlp": state_dict.get("mlp"),
    }

  def _find_next_boundary(self, current_idx, end_idx, engram_indices):
    """Finds the next index boundary, either the next Engram layer index or the overall end index."""
    next_engrams = [l for l in engram_indices if l > current_idx]
    if next_engrams:
      return min(end_idx, *next_engrams)
    return end_idx

  def _apply_single_engram_layer(self, y, layer_name, *args, **kwargs):
    """Applies a single, unscanned Engram layer."""
    layer = getattr(self, layer_name)

    decoder_input_tokens = kwargs.get("decoder_input_tokens")
    layer_kwargs = kwargs.get("layer_kwargs", {})

    # Create a copy of layer_kwargs and pop decoder_input_tokens if it exists
    # to avoid passing it twice (once explicitly and once via **layer_kwargs).
    layer_kwargs = dict(layer_kwargs)
    layer_kwargs.pop("decoder_input_tokens", None)

    out = layer(y, *args, decoder_input_tokens=decoder_input_tokens, **layer_kwargs)
    if isinstance(out, tuple):
      y = out[0]
    else:
      y = out

    return y

  def _apply_scanned_chunk(self, y, current_idx, next_boundary, layer_stack, *args, **kwargs):
    """Applies a contiguous chunk of layers using scan over a state slice."""
    scan_length = next_boundary - current_idx
    if scan_length > 0:
      graphdef, state = nnx.split(layer_stack)
      params, rest = state.split(nnx.Param, ...)
      scan_axis = self.config.param_scan_axis

      # Slice the chunk state along the correct axes
      chunk_params = jax.tree.map(
          lambda x: jax.lax.dynamic_slice_in_dim(x, current_idx, scan_length, axis=scan_axis),
          params,
      )
      chunk_rest = jax.tree.map(
          lambda x: jax.lax.dynamic_slice_in_dim(x, current_idx, scan_length, axis=0),
          rest,
      )
      chunk_stack = nnx.merge(graphdef, chunk_params, chunk_rest)

      # Apply sequentially
      y, chunk_stack, _ = self._apply_layers_sequentially(
          chunk_stack,
          y,
          *args,
          length=scan_length,
          **kwargs.get("layer_kwargs", {}),
      )

      # Update the original stack state
      new_state = nnx.state(chunk_stack)
      new_params, new_rest = new_state.split(nnx.Param, ...)

      updated_params = jax.tree.map(
          lambda s, new_s: jax.lax.dynamic_update_slice_in_dim(s, new_s, current_idx, axis=scan_axis),
          params,
          new_params,
      )
      updated_rest = jax.tree.map(
          lambda s, new_s: jax.lax.dynamic_update_slice_in_dim(s, new_s, current_idx, axis=0),
          rest,
          new_rest,
      )

      nnx.update(layer_stack, updated_params, updated_rest)

    return y

  def _apply_interleaved_scanned_layers(self, y, layer_prefix, start_idx, end_idx, engram_indices, *args, **kwargs):
    """Applies a mix of scanned standard layers and unscanned Engram layers."""
    current_idx = start_idx
    while current_idx < end_idx:
      if current_idx in engram_indices:
        layer_name = f"{layer_prefix}_engram_{current_idx}"
        y = self._apply_single_engram_layer(y, layer_name, *args, **kwargs)
        current_idx += 1
      else:
        next_boundary = self._find_next_boundary(current_idx, end_idx, engram_indices)
        chunk_name = f"{layer_prefix}_{current_idx}_{next_boundary - 1}"
        chunk_stack = getattr(self, chunk_name)
        scan_length = next_boundary - current_idx

        y, chunk_stack, _ = self._apply_layers_sequentially(
            chunk_stack,
            y,
            *args,
            length=scan_length,
            **kwargs.get("layer_kwargs", {}),
        )
        current_idx = next_boundary
    return y

  def __call__(
      self,
      shared_embedding: Any,
      decoder_input_tokens,
      decoder_positions,
      decoder_segment_ids=None,
      deterministic=False,
      model_mode=MODEL_MODE_TRAIN,
      previous_chunk=None,
      slot: None | int = None,
      kv_caches: list[jax.Array] | None = None,
      attention_metadata=None,
      deepstack_visual_embeds: None | list[jnp.ndarray] = None,
      multimodal_input: None | MultimodalInput = None,
      forced_routed_experts: jnp.ndarray | None = None,
      decoder_input_embeddings=None,
      skip_lm_head: bool = False,
      capture_dspark_targets: bool = False,
  ):
    cfg = self.config
    assert decoder_input_tokens.ndim == 2  # [batch, len]

    if forced_routed_experts is not None:
      check_forced_routing_support(cfg.decoder_block)
      if getattr(cfg, "mtp_num_layers", 0) > 0:
        # The MTP side-car reuses the decoder layer blueprint but is invoked
        # separately, so it would re-route freely while the main stack replays.
        raise NotImplementedError(
            "Forced routing (router replay) is not supported with multi-token"
            f" prediction; got mtp_num_layers={cfg.mtp_num_layers}."
        )
      if getattr(cfg, "using_pipeline_parallelism", False):
        # The pipeline path forwards layer_kwargs to every layer unchanged, so
        # forced_routed_experts would be broadcast instead of sliced per layer.
        raise NotImplementedError(
            "Forced routing (router replay) is not supported with pipeline"
            " parallelism; the pipeline path cannot slice forced_routed_experts"
            " per layer."
        )
      if cfg.scan_layers and cfg.decoder_block == DecoderBlockType.GEMMA4:
        # _apply_gemma4_scanned_blocks is a triple-nested scan that doesn't
        # thread forced_routed_experts; the kwarg filter would silently strip it.
        raise NotImplementedError(
            "Forced routing with scan_layers=True is not yet implemented for"
            " GEMMA4 (its scanned path is structurally different from the other"
            " supported architectures); set scan_layers=False to use forced"
            " routing with Gemma4."
        )

    policy = self.get_remat_policy()

    # [batch, length] -> [batch, length, emb_dim]
    y = self._apply_embedding(
        shared_embedding,
        decoder_input_tokens,
        decoder_positions,
        deterministic,
        model_mode,
        multimodal_input=multimodal_input,
        decoder_input_embeddings=decoder_input_embeddings,
    )

    if hasattr(cfg, "mhc_expansion_rate"):
      mhc_expand, _ = mhc.get_functions(cfg.mhc_expansion_rate)
      # DeepSeek-V4.1 expands to hyper-connection copies inside `_apply_deepseek41_layers`.
      if cfg.mhc_expansion_rate > 1 and not self.is_deepseek41:
        # (batch, length, emb_dim) --> (batch, length, mhc_expansion_rate, emb_dim)
        y = mhc_expand(y)

    layer_args = (decoder_segment_ids, decoder_positions, deterministic, model_mode)

    layer_kwargs = {
        "slot": slot,
        "previous_chunk": previous_chunk,
    }
    # Extract the bidirectional mask locally for layer configurations
    bidirectional_mask = None
    if multimodal_input is not None:
      bidirectional_mask = (
          multimodal_input.bidirectional_mask
          if multimodal_input.bidirectional_mask is not None
          else multimodal_input.bidirectional_mask_video
      )

    if cfg.decoder_block in {DecoderBlockType.GEMMA3, DecoderBlockType.GEMMA4}:
      layer_kwargs["bidirectional_mask"] = bidirectional_mask

    if attention_metadata is not None:
      layer_kwargs["attention_metadata"] = attention_metadata

    if cfg.engram_layers and decoder_input_tokens is not None:
      layer_kwargs["decoder_input_tokens"] = decoder_input_tokens

    if forced_routed_experts is not None:
      layer_kwargs["forced_routed_experts"] = forced_routed_experts

    dspark_main_hidden = None
    if getattr(cfg, "using_pipeline_parallelism", False):
      if capture_dspark_targets:
        raise ValueError("capture_dspark_targets=True is not supported with pipeline parallelism.")
      if cfg.enable_batch_split:
        batch_split.warn_fallback("the pipeline-parallel stages", "pipeline parallelism is not supported")
      logical_partition_spec = (
          self.pipeline_module.get_weight_sharding()
          if (cfg.pipeline_fsdp_ag_once or cfg.pipeline_fsdp_ag_per_repeat)
          else None
      )

      if self.is_deepseek:
        # Pre-pipeline: dense layers + outside-pipeline MoE layers under PP-as-DP axis rules.
        logical_axis_rules_pp_as_dp = sharding.logical_axis_rules_pp_act_as_dp(cfg.logical_axis_rules)
        with self.mesh, logical_axis_rules(logical_axis_rules_pp_as_dp):
          y = self._reshard_activations_to_rules(y)
          if cfg.scan_layers:
            if getattr(self, "dense_layers", None) is not None and cfg.first_num_dense_layers > 0:
              y, self.dense_layers, _ = self._apply_layers_sequentially(
                  self.dense_layers,
                  y,
                  *layer_args,
                  length=cfg.first_num_dense_layers,
                  **layer_kwargs,
              )
            if hasattr(self, "moe_layers_outside_pipeline") and self.moe_layers_outside_pipeline is not None:
              num_moe_outside = (cfg.num_decoder_layers - cfg.first_num_dense_layers) - cfg.pipeline_parallel_layers
              y, self.moe_layers_outside_pipeline, _ = self._apply_layers_sequentially(
                  self.moe_layers_outside_pipeline,
                  y,
                  *layer_args,
                  length=num_moe_outside,
                  **layer_kwargs,
              )
          else:
            # Unscanned: iterate registered layers by name.
            for i in range(getattr(self, "num_dense_layers", 0)):
              layer = getattr(self, f"dense_layers_{i}")
              call_kwargs = dict(layer_kwargs)
              if kv_caches is not None:
                call_kwargs["kv_cache"] = kv_caches[i]
              out = layer(y, *layer_args, **call_kwargs)
              y = out[0] if isinstance(out, tuple) else out
              if kv_caches is not None and isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
                kv_caches[i] = out[1]
            for i in range(getattr(self, "num_moe_outside_pipeline", 0)):
              layer = getattr(self, f"moe_layers_outside_pipeline_{i}")
              call_kwargs = dict(layer_kwargs)
              kv_idx = getattr(self, "num_dense_layers", 0) + i
              if kv_caches is not None:
                call_kwargs["kv_cache"] = kv_caches[kv_idx]
              out = layer(y, *layer_args, **call_kwargs)
              y = out[0] if isinstance(out, tuple) else out
              if kv_caches is not None and isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
                kv_caches[kv_idx] = out[1]

        y = self.pipeline_module(
            y,
            decoder_segment_ids,
            decoder_positions,
            deterministic,
            model_mode,
            logical_partition_spec=logical_partition_spec,
        )
      elif self.is_gemma4:
        y = self._apply_gemma4_scanned_blocks(
            y,
            layer_args,
            layer_kwargs,
            kv_caches=kv_caches,
        )
      else:
        # Standard pipeline run (non-DeepSeek, incl. Gemma4 — matches Linen decoders.py).
        # Gemma4 routes through the pipeline here; _apply_gemma4_scanned_blocks is
        # non-pipeline-only (its layers/layers_remainder are not built when
        # pipeline parallelism is enabled).
        y = self.pipeline_module(
            y,
            decoder_segment_ids,
            decoder_positions,
            deterministic,
            model_mode,
            logical_partition_spec=logical_partition_spec,
        )

        # Remaining standard layers (outside the pipeline)
        if hasattr(self, "layers_outside_pipeline") or hasattr(self, "num_layers_outside_pipeline"):
          logical_axis_rules_pp_as_dp = sharding.logical_axis_rules_pp_act_as_dp(cfg.logical_axis_rules)
          with (
              self.mesh,
              logical_axis_rules(logical_axis_rules_pp_as_dp),
          ):
            y = self._reshard_activations_to_rules(y)
            if cfg.scan_layers and hasattr(self, "layers_outside_pipeline"):
              remaining = cfg.num_decoder_layers - cfg.pipeline_parallel_layers
              y, self.layers_outside_pipeline, _ = self._apply_layers_sequentially(
                  self.layers_outside_pipeline,
                  y,
                  *layer_args,
                  length=remaining,
                  **layer_kwargs,
              )
            elif (not cfg.scan_layers) and hasattr(self, "num_layers_outside_pipeline"):
              for i in range(self.num_layers_outside_pipeline):
                layer = getattr(self, f"layers_outside_pipeline_{i}")
                call_kwargs = dict(layer_kwargs)
                kv_idx = cfg.pipeline_parallel_layers + i
                if kv_caches is not None:
                  call_kwargs["kv_cache"] = kv_caches[kv_idx]
                out = layer(y, *layer_args, **call_kwargs)
                y = out[0] if isinstance(out, tuple) else out
                if kv_caches is not None and isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
                  kv_caches[kv_idx] = out[1]

    else:
      if self.is_deepseek41:
        if model_mode == MODEL_MODE_AUTOREGRESSIVE or previous_chunk is not None or kv_caches is not None:
          # The DeepSeek-V4.1 layers keep no KV cache yet: a decode step or a later prefill chunk would silently
          # attend only to its own tokens.
          raise NotImplementedError("deepseek41 supports training and single-shot prefill only (no KV cache yet).")
        if cfg.enable_batch_split and not cfg.scan_layers:
          batch_split.warn_fallback("the DeepSeek-V4.1 layers", "requires scan_layers=True")
        ds41_image_mask = bidirectional_mask if cfg.use_multimodal else None
        ds41_out = self._apply_deepseek41_layers(
            y,
            decoder_positions,
            decoder_input_tokens,
            decoder_segment_ids,
            image_mask=ds41_image_mask,
            forced_routed_experts=forced_routed_experts,
            capture_dspark_targets=capture_dspark_targets,
        )
        if capture_dspark_targets:
          y, dspark_main_hidden = ds41_out
        else:
          y = ds41_out
      elif capture_dspark_targets:
        raise ValueError("capture_dspark_targets=True is only supported for decoder_block='deepseek41'.")
      elif self.is_gemma4_small:
        if cfg.enable_batch_split:
          batch_split.warn_fallback("the small Gemma4 layers", "they are dense (no MoE)")
        y, kv_caches = self._apply_gemma4_small_layers(
            y,
            decoder_input_tokens,
            decoder_segment_ids,
            decoder_positions,
            deterministic,
            model_mode,
            multimodal_input=multimodal_input,
            kv_caches=kv_caches,
            attention_metadata=attention_metadata,
            previous_chunk=previous_chunk,
            slot=slot,
        )
      elif cfg.scan_layers and not self.is_kimi_linear:  # Kimi-K3 scans inside _apply_kimi_layers.
        if self.is_deepseek:
          if cfg.engram_layers:
            common_kwargs = {
                "layer_kwargs": layer_kwargs,
                "decoder_input_tokens": decoder_input_tokens,
            }

            y = self._apply_interleaved_scanned_layers(
                y,
                "dense_layers",
                0,
                cfg.first_num_dense_layers,
                cfg.engram_layers,
                *layer_args,
                **common_kwargs,
            )

            y = self._apply_interleaved_scanned_layers(
                y,
                "moe_layers",
                cfg.first_num_dense_layers,
                cfg.num_decoder_layers,
                cfg.engram_layers,
                *layer_args,
                **common_kwargs,
            )
          elif cfg.use_index_share:
            y, self.dense_layers, _, cached_indexer_state = self._run_layers_sequentially(
                self.dense_layers,
                y,
                *layer_args,
                length=cfg.first_num_dense_layers,
                track_indexer_state=True,
                start_layer_idx=0,
                cached_indexer_state=None,
                scan_model_mode=model_mode,
                **layer_kwargs,
            )

            num_moe = cfg.num_decoder_layers - cfg.first_num_dense_layers

            y, self.moe_layers, _, _ = self._run_layers_sequentially(
                self.moe_layers,
                y,
                *layer_args,
                length=num_moe,
                qwag_amax_fn=self._deepseek_moe_qwag_amax_fn(),
                track_indexer_state=True,
                start_layer_idx=cfg.first_num_dense_layers,
                cached_indexer_state=cached_indexer_state,
                scan_model_mode=model_mode,
                **layer_kwargs,
            )
          else:
            if getattr(cfg, "enable_batch_split", False) and cfg.shard_mode == ShardMode.EXPLICIT and y.ndim == 3:
              y = sharding.maybe_shard_with_logical(
                  y,
                  ("activation_batch", "activation_norm_length", "activation_embed"),
                  self.mesh,
                  cfg.shard_mode,
                  debug_sharding=cfg.debug_sharding,
              )
            y, self.dense_layers, _ = self._apply_layers_sequentially(
                self.dense_layers,
                y,
                *layer_args,
                length=cfg.first_num_dense_layers,
                **layer_kwargs,
            )

            num_moe = cfg.num_decoder_layers - cfg.first_num_dense_layers

            if cfg.use_batch_split_schedule:
              policy = self.get_remat_policy()
              mock_params = self._build_linen_params(self.moe_layers)

              if cfg.quantization and cfg.use_qwix_quantization and not cfg.use_manual_quantization:
                y = deepseek_batchsplit_fp8.scan_batch_split_layers(
                    y,
                    mock_params,
                    decoder_positions,
                    decoder_segment_ids,
                    model_mode=model_mode,
                    mesh=self.mesh,
                    quant=self.quant,
                    cfg=cfg,
                    policy=policy,
                )
              else:
                # bf16 code path
                y = deepseek_batchsplit.scan_batch_split_layers(
                    y,
                    mock_params,
                    decoder_positions,
                    mesh=self.mesh,
                    cfg=cfg,
                    num_layers=num_moe,
                )
            else:
              y, self.moe_layers, _ = self._apply_layers_sequentially(
                  self.moe_layers,
                  y,
                  *layer_args,
                  length=num_moe,
                  qwag_amax_fn=self._deepseek_moe_qwag_amax_fn(),
                  **layer_kwargs,
              )

        elif self.is_deepseek4:
          y = self._apply_deepseek4_scanned_blocks(
              y,
              decoder_segment_ids,
              decoder_positions,
              deterministic,
              model_mode,
              slot,
              previous_chunk,
              decoder_input_tokens,
          )
        elif self.is_gemma3:
          y = self._apply_gemma3_scanned_blocks(
              y,
              layer_args,
              layer_kwargs,
              kv_caches=kv_caches,
          )
        elif self.is_gemma4:
          y = self._apply_gemma4_scanned_blocks(
              y,
              layer_args,
              layer_kwargs,
              kv_caches=kv_caches,
          )
        elif self.is_qwen3_hybrid:
          y = self._apply_qwen3_hybrid_scanned_blocks(
              y,
              layer_args,
              layer_kwargs,
              kv_caches=kv_caches,
          )
        elif self.is_ming:
          y = self._apply_ming_scanned_blocks(y, layer_args, layer_kwargs)
        elif self.is_hy4:
          y = self._apply_hy4_scanned_blocks(y, layer_args, layer_kwargs)
        elif self.is_muse_spark:
          y = self._apply_muse_spark_scanned_blocks(y, layer_args, layer_kwargs, kv_caches=kv_caches)
        elif self.is_flint:
          y = self._apply_flint_scanned_blocks(y, layer_args, layer_kwargs, kv_caches=kv_caches)
        else:
          cycle_interval = cfg.inhomogeneous_layer_cycle_interval
          scan_length = int(cfg.num_decoder_layers / cycle_interval)
          forced_routed_experts_scanned = None
          if forced_routed_experts is not None:
            if kv_caches is not None:
              # The kv-cache branch below cannot take scan xs, so the routing
              # would be broadcast whole to every layer instead of sliced.
              raise NotImplementedError(
                  "Forced routing is not supported together with"
                  " externally-managed (vLLM) kv_caches in scanned layers."
              )
            # Only the per-layer slices may reach the layers from here on.
            layer_kwargs.pop("forced_routed_experts", None)
            forced_routed_experts_scanned = reshape_forced_routed_experts_for_scan(
                forced_routed_experts,
                num_layers=cfg.num_decoder_layers,
                scan_length=scan_length,
                layers_per_cycle=cycle_interval,
            )
            if cfg.decoder_block == DecoderBlockType.MIXTRAL:
              # Mixtral has no ScannableBlock: one scan iteration is one layer,
              # so drop the (size-1) per-cycle axis the layer would slice.
              if cycle_interval != 1:
                raise NotImplementedError(
                    "Forced routing with scanned MIXTRAL requires"
                    " inhomogeneous_layer_cycle_interval == 1; got"
                    f" {cycle_interval}."
                )
              forced_routed_experts_scanned = jnp.squeeze(forced_routed_experts_scanned, axis=1)
          if kv_caches is not None:
            # Pass the kv_caches list directly to avoid copying in jnp.stack,
            # which breaks vLLM PagedAttention in-place memory updates.
            # The _apply_layers_sequentially function will handle it by statically unrolling.
            group_kv_caches_per_block = cfg.decoder_block in _SCANNED_BLOCKS_WITH_PER_LAYER_KV_CACHES
            if group_kv_caches_per_block:
              # vLLM hands over one cache per decoder layer, but a scan iteration runs a whole block of
              # `cycle_interval` layers: the flat list would give block i only `kv_caches[i]`. Hand each block a
              # tuple of its own layers' caches instead, and write the updated caches back to the flat list below.
              scanned_kv_caches = maxtext_utils.prepare_kv_caches_for_scan(
                  kv_caches, scan_length, cycle_interval, stack=False
              )
            else:
              scanned_kv_caches = kv_caches
            y, self.layers, _ = self._apply_layers_sequentially(
                self.layers,
                y,
                *layer_args,
                length=scan_length,
                kv_caches_stacked=scanned_kv_caches,
                **layer_kwargs,
            )
            # kv_caches list is updated in-place inside _apply_layers_sequentially
            if group_kv_caches_per_block:
              maxtext_utils.update_kv_caches_after_scan(
                  kv_caches, scanned_kv_caches, scan_length, cycle_interval, stacked=False
              )
          else:
            y, self.layers, _ = self._apply_layers_sequentially(
                self.layers,
                y,
                *layer_args,
                length=scan_length,
                forced_routed_experts_scanned=forced_routed_experts_scanned,
                **layer_kwargs,
            )
      elif self.is_kimi_linear:
        if cfg.enable_batch_split and not cfg.scan_layers:
          batch_split.warn_fallback("the Kimi-Linear layers", "requires scan_layers=True")
        y, kv_caches = self._apply_kimi_layers(
            y,
            decoder_segment_ids,
            decoder_positions,
            deterministic,
            model_mode,
            kv_caches=kv_caches,
            attention_metadata=attention_metadata,
            previous_chunk=previous_chunk,
            slot=slot,
        )
      else:
        prevent_cse = maxtext_utils.should_prevent_cse_in_remat(cfg)
        dynamic_graph_init = bool(getattr(self, "disable_quant_stats_update", False))

        def pure_layer_fn(graphdef_in, state_in, y_in, kv_in, valid_kwargs):
          if cfg.parameter_memory_host_offload:
            # Order this layer's host->device weight copy after the previous layer's output.
            y_in, state_in = jax.lax.optimization_barrier((y_in, state_in))
            state_in = jax.tree.map(
                lambda x: jax.device_put(x, max_utils.device_space()),
                state_in,
            )
          merged_layer = nnx.merge(graphdef_in, state_in)
          layer_out = merged_layer(y_in, *layer_args, kv_cache=kv_in, **valid_kwargs)
          out_y, out_kv = layer_out[:2]
          out_layer_aux = layer_out[2] if len(layer_out) > 2 else None
          if dynamic_graph_init:
            new_graphdef, _, _ = nnx.split(merged_layer, nnx.Param, ...)
            return out_y, out_kv, out_layer_aux, nnx.state(merged_layer), new_graphdef
          # Params are not modified by the forward pass; only return the non-Param state.
          return out_y, out_kv, out_layer_aux, nnx.state(merged_layer, nnx.Not(nnx.Param)), graphdef_in

        checkpointed_fn = jax.checkpoint(pure_layer_fn, policy=policy, prevent_cse=prevent_cse)
        prev_layer_aux = None

        def remat_layer_as_scan(layer, y, current_kwargs):
          """Applies one rematerialized layer as a length-1 `jax.lax.scan` (`remat_unscanned_layers_with_scan`).

          Each unrolled layer becomes its own while loop, which XLA does not merge or CSE across layers, so
          rematerialization stays per layer as with `scan_layers=True`. The XLA metadata keeps XLA from
          simplifying the trip-count-1 loop away.

          Args:
            layer: Unscanned decoder layer module to execute.
            y: Hidden-state input tensor for this layer.
            current_kwargs: Keyword arguments forwarded to `layer`.

          Returns:
            Output hidden-state tensor produced by `layer`.
          """
          graphdef_p, params, non_params = nnx.split(layer, nnx.Param, ...)
          # Params are scan xs, not carry: a carried param would be a loop output, so a host-offloaded layer
          # would be materialized on device (or copied back to host) around the loop on every step.
          params_xs = jax.tree.map(lambda x: x[None], params)
          non_params_xs = jax.tree.map(lambda x: x[None], non_params)

          def body(y_c, slice_xs):
            params_c, non_params_slice = slice_xs
            if cfg.parameter_memory_host_offload:
              # Stream this layer's weights host->device only once the previous layer's output exists, so that
              # XLA cannot hoist all layers' copies ahead of compute (which keeps every layer resident in HBM).
              y_c, params_c = jax.lax.optimization_barrier((y_c, params_c))
              params_c = jax.tree.map(lambda x: jax.device_put(x, max_utils.device_space()), params_c)
            merged = nnx.merge(graphdef_p, params_c, non_params_slice)
            out_y = merged(y_c, *layer_args, kv_cache=None, **current_kwargs)[0]
            _, _, new_non_params = nnx.split(merged, nnx.Param, ...)
            return out_y, new_non_params

          ckpt_body = jax.checkpoint(body, policy=policy, prevent_cse=prevent_cse)
          with xla_metadata.set_xla_metadata(**{"skip-simplify-while-loops_trip-count-one": "true"}):
            y, stacked_non_params = jax.lax.scan(ckpt_body, y, (params_xs, non_params_xs), length=1)
          return y, jax.tree.map(lambda x: x[0], stacked_non_params), graphdef_p

        # Block-boundary features for distillation: with unscanned layers, the decoder output of the layers in
        # distill_layer_indices (all layers if unset) is sown as "block_boundary_activations".
        boundary_feature_layers = self._resolve_boundary_feature_layers()
        boundary_features: dict[int, jax.Array] = {}

        for lyr in range(cfg.num_decoder_layers):
          if self.is_deepseek:
            if lyr < cfg.first_num_dense_layers:
              layer = getattr(self, f"dense_layers_{lyr}", None)
            else:
              moe_idx = lyr - cfg.first_num_dense_layers
              layer = getattr(self, f"moe_layers_{moe_idx}", None)
          else:
            layer = getattr(self, f"layers_{lyr}", None)
            if layer is None and hasattr(self, "layers") and self.layers:
              layer = self.layers[lyr]

          if layer is None:
            raise AttributeError(f"Could not locate decoder layer at index {lyr} in {self.__class__.__name__}")

          graphdef, state = nnx.split(layer)
          if kv_caches is not None:
            if (
                isinstance(kv_caches, dict)
                and cfg.decoder_block in (DecoderBlockType.QWEN3_NEXT, DecoderBlockType.QWEN3_5)
                and cfg.attention
                not in (
                    "vllm_rpa",
                    "vllm_batched_rpa",
                )
            ):
              if (lyr + 1) % cfg.inhomogeneous_layer_cycle_interval == 0:
                kv_cache = (
                    kv_caches["key_cache"][lyr],
                    kv_caches["value_cache"][lyr],
                )
              else:
                kv_cache = None
            elif isinstance(kv_caches, dict):
              kv_cache = kv_caches.get(lyr, None)
            else:
              kv_cache = kv_caches[lyr]
          else:
            kv_cache = None

          input_tokens = (
              decoder_input_tokens if (cfg.engram_layers or cfg.decoder_block == DecoderBlockType.DEEPSEEK4) else None
          )
          if input_tokens is not None:
            layer_kwargs["decoder_input_tokens"] = input_tokens

          current_kwargs = dict(layer_kwargs)
          if isinstance(attention_metadata, dict):
            current_kwargs["attention_metadata"] = layer_attention_metadata(attention_metadata, lyr)

          routed_experts = current_kwargs.pop("forced_routed_experts", None)
          if routed_experts is not None:
            # The layer axis is the decoder layer index `lyr` (for decoders
            # with a dense prefix such as Flint, dense-layer slices are `-1` /
            # ignored).
            if routed_experts.ndim not in (3, 4):
              raise ValueError(
                  "forced_routed_experts must be [batch, seq, top_k] (3D,"
                  " broadcast to every layer) or [batch, seq, num_layers,"
                  f" top_k] (4D, per-layer); got ndim={routed_experts.ndim}"
                  f" with shape {routed_experts.shape}."
              )
            if routed_experts.ndim == 4 and routed_experts.shape[2] != cfg.num_decoder_layers:
              # jnp clamps an out-of-range static index, so a short layer axis
              # would silently replay the last slice on every later layer.
              raise ValueError(
                  "forced_routed_experts layer axis must equal"
                  f" num_decoder_layers ({cfg.num_decoder_layers}); got"
                  f" {routed_experts.shape[2]} from shape"
                  f" {routed_experts.shape}."
              )
            current_kwargs["forced_routed_experts"] = (
                routed_experts[:, :, lyr, :] if routed_experts.ndim == 4 else routed_experts
            )

          if self.is_hy4:
            current_kwargs["prev_indexer_mask"] = prev_layer_aux
          elif cfg.use_index_share:
            current_kwargs["cached_indexer_state"] = prev_layer_aux

          if (
              cfg.remat_unscanned_layers_with_scan
              and self._remat_enabled()
              and not dynamic_graph_init
              and kv_cache is None
              and not self.is_hy4
              and not cfg.use_index_share
          ):
            y, new_state, new_graphdef = remat_layer_as_scan(layer, y, current_kwargs)
          elif self._remat_enabled():
            y, kv_cache, prev_layer_aux, new_state, new_graphdef = checkpointed_fn(
                graphdef, state, y, kv_cache, current_kwargs
            )
          else:
            y, kv_cache, prev_layer_aux, new_state, new_graphdef = pure_layer_fn(
                graphdef, state, y, kv_cache, current_kwargs
            )

          if dynamic_graph_init:
            new_layer = nnx.merge(new_graphdef, new_state)
            if self.is_deepseek:
              if lyr < cfg.first_num_dense_layers:
                setattr(self, f"dense_layers_{lyr}", new_layer)
              else:
                moe_idx = lyr - cfg.first_num_dense_layers
                setattr(self, f"moe_layers_{moe_idx}", new_layer)
            else:
              setattr(self, f"layers_{lyr}", new_layer)
          else:
            nnx.update(layer, new_state)

          if kv_caches is not None and kv_cache is not None:
            if (
                isinstance(kv_caches, dict)
                and cfg.decoder_block in (DecoderBlockType.QWEN3_NEXT, DecoderBlockType.QWEN3_5)
                and cfg.attention
                not in (
                    "vllm_rpa",
                    "vllm_batched_rpa",
                )
            ):
              if (lyr + 1) % cfg.inhomogeneous_layer_cycle_interval == 0:
                kv_caches["key_cache"][lyr] = kv_cache[0]
                kv_caches["value_cache"][lyr] = kv_cache[1]
            else:
              kv_caches[lyr] = kv_cache

          if deepstack_visual_embeds is not None and lyr < len(deepstack_visual_embeds):
            visual_embeds = deepstack_visual_embeds[lyr]
            if bidirectional_mask is not None and visual_embeds is not None:
              y = deepstack_process(y, bidirectional_mask, visual_embeds)

          if lyr in boundary_feature_layers:
            boundary_features[lyr] = y

        self._sow_boundary_features(boundary_feature_layers, boundary_features)

    assert isinstance(y, jax.Array)

    # After the final transformer layer, `y` holds the raw, un-normalized hidden state.
    # For DeepSeek-V4 it is deliberately left in its expanded 4D
    # `[batch, length, mhc_expansion_rate, emb_dim]` form: the DeepSeek-V4 MTP block consumes this
    # return value directly and needs the full parallel-stream state to stay faithful to the
    # reference architecture. Every consumer that instead requires a collapsed 3D state reduces it
    # explicitly: `apply_output_head` does so for the logit paths, and the two branches below
    # do so for the consumers that bypass `apply_output_head`. Other mHC models have a generic MTP
    # block that expects a 3D state, so their streams are collapsed here (a no-op for non-mHC models).
    hidden_state = y if self.is_deepseek4 else self._reduce_mhc_streams(y)

    # When invoking from vLLM with RPA attention, logit computation is deferred to a later stage.
    if cfg.attention in ("vllm_rpa", "vllm_batched_rpa"):
      # The vLLM adapter immediately flattens this to `[tokens, emb]` and only later feeds it
      # back through `apply_output_head`, by which point the stream axis is indistinguishable
      # from the token axis. So the collapse has to happen here, before we hand the state out.
      hidden_state = self._reduce_mhc_streams(hidden_state)
      logits = None

    # When in the Indexer Dense Warm-up stage, skip the expensive output head projection
    # for efficiency, as the main model is frozen and the LM loss is not needed.
    elif (
        getattr(cfg, "use_indexer", False)
        and getattr(cfg, "indexer_loss_scaling_factor", 0.0) > 0.0
        and not getattr(cfg, "indexer_sparse_training", False)
    ) and model_mode == MODEL_MODE_TRAIN:
      logits = None

    elif skip_lm_head:
      hidden_state = self._reduce_mhc_streams(hidden_state)
      logits = None

    # When vocab tiling is enabled in training mode, full logits won't generate to reduce memory
    # Instead, we keep track on the hidden states, which has smaller size compared to full logits
    elif cfg.num_vocab_tiling > 1 and model_mode == MODEL_MODE_TRAIN:
      logits = None
      # The tiled loss reshapes on exactly three axes and differentiates only the output-head
      # params, so the collapse belongs out here rather than inside the tiled region. Note we
      # sow a collapsed copy and leave `hidden_state` itself 4D, so MTP still receives the
      # full stream state when both features are enabled.
      self.sow(nnx.Intermediate, "hidden_states", self._reduce_mhc_streams(hidden_state))

    elif cfg.mtp_norm_main_hidden_state:
      # Megatron-LM applies the decoder's final norm once and feeds that tensor to both the LM
      # head and the MTP block, so normalize here and hand the normalized state out to MTP.
      # (`num_vocab_tiling > 1` and `mhc_expansion_rate > 1` are rejected by the config validator.)
      hidden_state = self.apply_decoder_norm(hidden_state)
      logits = self.apply_output_head(
          shared_embedding, hidden_state, deterministic, model_mode, normalize_y=False, reduce_mhc=False
      )

    else:
      logits = self.apply_output_head(shared_embedding, hidden_state, deterministic, model_mode)

    expert_indices = None
    try:
      if self.is_muse_spark and cfg.scan_layers:
        num_prefix_layers, num_blocks = muse_spark.scan_layout(cfg)
        expert_indices = self._collect_prefix_scanned_selected_experts(
            num_prefix_layers,
            num_blocks,
            cfg.num_decoder_layers,
            lambda layer_mod: (
                moe_blk.selected_experts[...]
                if (moe_blk := getattr(layer_mod, "moe_block", None)) is not None and hasattr(moe_blk, "selected_experts")
                else None
            ),
        )
      elif self.is_flint and cfg.scan_layers:
        num_prefix_layers, num_blocks, remainder_start = flint.scan_layout(cfg)

        def _extract_flint_selected(layer_mod):
          moe_blk = getattr(layer_mod, "moe_block", None)
          routed = getattr(moe_blk, "MoeBlock_0", None) if moe_blk is not None else None
          if routed is not None and hasattr(routed, "selected_experts"):
            return routed.selected_experts[...]
          return None

        expert_indices = self._collect_prefix_scanned_selected_experts(
            num_prefix_layers, num_blocks, remainder_start, _extract_flint_selected
        )
      else:

        def _path_sort_key(path):
          key = []
          for part in path:
            nums = re.findall(r"\d+", str(part))
            key.append(int(nums[0]) if nums else str(part))
          return tuple(key)

        intermediates = nnx.state(self, nnx.Intermediate)
        flat_items = [
            (path, val.value if hasattr(val, "value") else val)
            for path, val in intermediates.flat_state()
            if path and str(path[-1]) == "selected_experts"
        ]
        flat_items.sort(key=lambda item: _path_sort_key(item[0]))
        expert_indices_list = [v for _, v in flat_items]
        if expert_indices_list:
          # Scanned blocks already carry a leading layer axis (3D); sequential
          # layers are 2D and need that axis added before concatenating.
          expert_indices_list = [v if v.ndim == 3 else jnp.expand_dims(v, axis=0) for v in expert_indices_list]
          expert_indices = jnp.concatenate(expert_indices_list, axis=0)
    except Exception:  # pylint: disable=broad-exception-caught
      expert_indices = None

    if self.is_flint and expert_indices is not None:
      # Align `expert_indices` leading layer axis with `forced_routed_experts` (`num_decoder_layers`) using `-1`
      # sentinels for the dense prefix layers (use `first_num_dense_layers`, not `scan_layout(cfg)[0]`, since
      # `cycle <= 0` returns `num_prefix_layers == num_decoder_layers`).
      num_dense = min(cfg.num_decoder_layers, cfg.first_num_dense_layers)
      if num_dense > 0:
        dense_pad = jnp.full((num_dense,) + expert_indices.shape[1:], -1, dtype=expert_indices.dtype)
        expert_indices = jnp.concatenate([dense_pad, expert_indices], axis=0)

    if capture_dspark_targets:
      return logits, hidden_state, dspark_main_hidden
    if expert_indices is not None:
      return logits, hidden_state, kv_caches, expert_indices
    return logits, hidden_state, kv_caches

  def _apply_deepseek4_scanned_blocks(
      self,
      y,
      decoder_segment_ids,
      decoder_positions,
      deterministic,
      model_mode,
      slot=None,
      previous_chunk=None,
      decoder_input_tokens=None,
  ):
    """Applies DeepSeek V4 scanned decoder blocks: unrolled prefix hash layers followed by scanned full blocks."""
    cfg = self.config
    num_hash_layers = cfg.first_num_hash_layers

    layer_call_kwargs = {
        "previous_chunk": previous_chunk,
        "slot": slot,
        "decoder_input_tokens": decoder_input_tokens,
    }

    # 1. Unrolled prefix layers (0, 1, 2)
    is_training = model_mode == MODEL_MODE_TRAIN
    has_remat_policy = self._remat_enabled()
    use_remat = is_training and has_remat_policy
    remat_policy_fn, prevent_cse = self._get_deepseek4_remat_policy_and_cse() if use_remat else (None, None)
    for layer_idx in range(num_hash_layers):
      layer = getattr(self, f"layers_{layer_idx}")
      if use_remat:
        y = deepseek4._run_deepseek4_layer_remat(  # pylint: disable=protected-access
            layer,
            y,
            config=cfg,
            policy=remat_policy_fn,
            prevent_cse=prevent_cse,
            decoder_segment_ids=decoder_segment_ids,
            decoder_positions=decoder_positions,
            deterministic=deterministic,
            model_mode=model_mode,
            **layer_call_kwargs,
        )
      else:
        y, _ = layer(
            y,
            decoder_segment_ids,
            decoder_positions,
            deterministic,
            model_mode,
            **layer_call_kwargs,
        )

    # 2. Scanned blocks
    num_remaining_layers = cfg.num_decoder_layers - num_hash_layers
    num_full_blocks = num_remaining_layers // 2
    if num_full_blocks > 0 and hasattr(self, "scanned_blocks"):
      self._sync_remat_policy_override(self.scanned_blocks)
      y, self.scanned_blocks, _ = self._apply_layers_sequentially(
          self.scanned_blocks,
          y,
          decoder_segment_ids,
          decoder_positions,
          deterministic,
          model_mode,
          length=num_full_blocks,
          metadata_axis_name="scanned_blocks",
          skip_block_remat=True,
          **layer_call_kwargs,
      )

    return y

  def _apply_ming_scanned_blocks(self, y, layer_args, layer_kwargs):
    """Applies Ming scanned decoder blocks: unrolled prefix layers, scanned full cycles, unrolled remainder."""
    cfg = self.config
    num_prefix_layers, num_blocks, remainder_start = ming.scan_layout(cfg)
    use_remat = self._remat_enabled()
    policy = self.get_remat_policy() if use_remat else None
    prevent_cse = maxtext_utils.should_prevent_cse_in_remat(cfg) if use_remat else False

    def apply_unrolled_layer(layer, inputs):
      if use_remat:
        decoder_segment_ids, decoder_positions, deterministic, model_mode = layer_args
        return self._apply_layer_with_remat(
            layer,
            inputs,
            policy,
            prevent_cse,
            decoder_segment_ids=decoder_segment_ids,
            decoder_positions=decoder_positions,
            deterministic=deterministic,
            model_mode=model_mode,
            **layer_kwargs,
        )
      return layer(inputs, *layer_args, **layer_kwargs)

    # 1. Unrolled prefix layers (the cycle(s) containing the dense-MLP layers)
    for layer_idx in range(num_prefix_layers):
      y, _ = apply_unrolled_layer(getattr(self, f"layers_{layer_idx}"), y)

    # 2. Scanned blocks
    if num_blocks > 0 and hasattr(self, "scanned_blocks"):
      y, self.scanned_blocks, _ = self._apply_layers_sequentially(
          self.scanned_blocks,
          y,
          *layer_args,
          length=num_blocks,
          metadata_axis_name="scanned_blocks",
          **layer_kwargs,
      )

    # 3. Unrolled remainder layers
    for layer_idx in range(remainder_start, cfg.num_decoder_layers):
      y, _ = apply_unrolled_layer(getattr(self, f"layers_{layer_idx}"), y)

    return y

  def _apply_hy4_scanned_blocks(self, y, layer_args, layer_kwargs):
    """Applies Hy4 scanned decoder blocks: unrolled prefix layers, scanned 4-layer cycles, unrolled remainder."""
    cfg = self.config
    num_prefix_layers, num_blocks, remainder_start = hy4.scan_layout(cfg)
    use_remat = self._remat_enabled()
    policy = self.get_remat_policy() if use_remat else None
    prevent_cse = maxtext_utils.should_prevent_cse_in_remat(cfg) if use_remat else False

    def apply_unrolled_layer(layer, inputs, prev_indexer_mask=None):
      kw = dict(layer_kwargs)
      kw["prev_indexer_mask"] = prev_indexer_mask
      if use_remat:
        decoder_segment_ids, decoder_positions, deterministic, model_mode = layer_args
        out = self._apply_layer_with_remat(
            layer,
            inputs,
            policy,
            prevent_cse,
            decoder_segment_ids=decoder_segment_ids,
            decoder_positions=decoder_positions,
            deterministic=deterministic,
            model_mode=model_mode,
            **kw,
        )
      else:
        out = layer(inputs, *layer_args, **kw)
      return out[0], out[2]

    prev_indexer_mask = None
    for layer_idx in range(num_prefix_layers):
      y, prev_indexer_mask = apply_unrolled_layer(getattr(self, f"layers_{layer_idx}"), y, prev_indexer_mask)

    if num_blocks > 0 and hasattr(self, "scanned_blocks"):
      y, self.scanned_blocks, _ = self._apply_layers_sequentially(
          self.scanned_blocks,
          y,
          *layer_args,
          length=num_blocks,
          metadata_axis_name="scanned_blocks",
          **layer_kwargs,
      )
      prev_indexer_mask = None

    for layer_idx in range(remainder_start, cfg.num_decoder_layers):
      y, prev_indexer_mask = apply_unrolled_layer(getattr(self, f"layers_{layer_idx}"), y, prev_indexer_mask)

    return y

  def _collect_prefix_scanned_selected_experts(
      self, num_prefix_layers: int, num_blocks: int, remainder_start: int, extract_selected
  ) -> jax.Array | None:
    """Collects `selected_experts` across unrolled prefix, scanned cycles, and unrolled remainder layers.

    Keeps the prefix loop even when `num_blocks == 0` (e.g. Flint with `cycle <= 0`, where `scan_layout` places all
    layers in `[0, num_prefix_layers)`).
    """
    cfg = self.config
    expert_indices_list = []
    for i in range(num_prefix_layers):
      sel = extract_selected(getattr(self, f"layers_{i}", None))
      if sel is not None:
        expert_indices_list.append(jnp.expand_dims(sel, axis=0))
    if num_blocks > 0 and hasattr(self, "scanned_blocks"):
      cycle_experts = [
          sel
          for sub_id in range(cfg.inhomogeneous_layer_cycle_interval)
          if (sel := extract_selected(getattr(self.scanned_blocks, f"layers_{sub_id}"))) is not None
      ]
      if cycle_experts:
        stacked = jnp.stack(cycle_experts, axis=1)
        expert_indices_list.append(jnp.reshape(stacked, (-1,) + stacked.shape[2:]))
    for i in range(remainder_start, cfg.num_decoder_layers):
      sel = extract_selected(getattr(self, f"layers_{i}", None))
      if sel is not None:
        expert_indices_list.append(jnp.expand_dims(sel, axis=0))
    if not expert_indices_list:
      return None
    return jnp.concatenate(expert_indices_list, axis=0)

  def _apply_prefix_scanned_blocks(
      self,
      y,
      layer_args,
      layer_kwargs,
      *,
      num_prefix_layers: int,
      num_blocks: int,
      remainder_start: int,
      remat_train_only: bool = False,
      reject_routed_experts_with_kv: bool = False,
      kv_caches=None,
  ):
    """Applies unrolled prefix layers, scanned homogeneous cycles, and optional unrolled remainder layers."""
    cfg = self.config
    cycle = cfg.inhomogeneous_layer_cycle_interval
    _, _, _, model_mode = layer_args
    use_remat = self._remat_enabled() and (not remat_train_only or model_mode == MODEL_MODE_TRAIN)
    policy = self.get_remat_policy() if use_remat else None
    # Unrolled prefix/remainder layers are checkpointed outside any scan, where CSE would undo remat, so do
    # not use `should_prevent_cse_in_remat` (which returns False whenever `scan_layers` is set).
    prevent_cse = (
        not (cfg.gradient_accumulation_steps > 1 and cfg.hardware in ("gpu", "gpu_multiprocess")) if use_remat else False
    )
    base_kwargs = dict(layer_kwargs)
    routed_experts = base_kwargs.pop("forced_routed_experts", None)
    if routed_experts is not None and kv_caches is not None and num_blocks > 0:
      raise NotImplementedError(
          "Forced routing is not supported together with externally-managed (vLLM) kv_caches in scanned layers."
      )
    if reject_routed_experts_with_kv and cfg.return_routed_experts and kv_caches is not None and num_blocks > 0:
      raise NotImplementedError(
          "return_routed_experts is not supported together with externally-managed (vLLM) kv_caches in scanned layers;"
          " set scan_layers=False or update _run_layers_sequentially's use_kv path to retain intermediates."
      )
    fre_per_layer = (
        forced_routed_experts_per_layer(routed_experts, cfg.num_decoder_layers) if routed_experts is not None else None
    )

    per_layer_metadata = None
    per_block_kwargs = None
    attention_metadata = base_kwargs.get("attention_metadata")
    if kv_caches is not None and isinstance(attention_metadata, dict):
      del base_kwargs["attention_metadata"]
      per_layer_metadata = [layer_attention_metadata(attention_metadata, lyr) for lyr in range(cfg.num_decoder_layers)]
      if num_blocks > 0:
        scanned_metadata = per_layer_metadata[num_prefix_layers:remainder_start]
        per_block_kwargs = [
            {"attention_metadata": block_metadata}
            for block_metadata in maxtext_utils.prepare_kv_caches_for_scan(
                scanned_metadata, num_blocks, cycle, stack=False
            )
        ]

    def apply_unrolled_layer(layer, inputs, layer_idx: int):
      kw = dict(base_kwargs)
      if fre_per_layer is not None:
        kw["forced_routed_experts"] = fre_per_layer[layer_idx]
      if kv_caches is not None:
        kw["kv_cache"] = kv_caches[layer_idx]
      if per_layer_metadata is not None:
        kw["attention_metadata"] = per_layer_metadata[layer_idx]
      if use_remat and kv_caches is None:
        decoder_segment_ids, decoder_positions, deterministic, mode = layer_args
        out_y, out_kv = self._apply_layer_with_remat(
            layer,
            inputs,
            policy,
            prevent_cse,
            decoder_segment_ids=decoder_segment_ids,
            decoder_positions=decoder_positions,
            deterministic=deterministic,
            model_mode=mode,
            **kw,
        )
      else:
        out_y, out_kv = layer(inputs, *layer_args, **kw)
      if kv_caches is not None and out_kv is not None:
        kv_caches[layer_idx] = out_kv
      return out_y

    for layer_idx in range(num_prefix_layers):
      y = apply_unrolled_layer(getattr(self, f"layers_{layer_idx}"), y, layer_idx)

    if num_blocks > 0 and hasattr(self, "scanned_blocks"):
      fre_scanned = None
      if fre_per_layer is not None:
        fre_scanned = jnp.reshape(
            fre_per_layer[num_prefix_layers:remainder_start],
            (num_blocks, cycle) + fre_per_layer.shape[1:],
        )
      scanned_kv_slice = kv_caches[num_prefix_layers:remainder_start] if kv_caches is not None else None
      grouped_kv_caches = maxtext_utils.prepare_kv_caches_for_scan(scanned_kv_slice, num_blocks, cycle, stack=False)
      y, self.scanned_blocks, _ = self._apply_layers_sequentially(
          self.scanned_blocks,
          y,
          *layer_args,
          length=num_blocks,
          kv_caches_stacked=grouped_kv_caches,
          skip_block_remat=not use_remat,
          metadata_axis_name="scanned_blocks",
          forced_routed_experts_scanned=fre_scanned,
          per_iteration_kwargs=per_block_kwargs,
          **base_kwargs,
      )
      if scanned_kv_slice is not None:
        maxtext_utils.update_kv_caches_after_scan(scanned_kv_slice, grouped_kv_caches, num_blocks, cycle, stacked=False)
        kv_caches[num_prefix_layers:remainder_start] = scanned_kv_slice

    for layer_idx in range(remainder_start, cfg.num_decoder_layers):
      y = apply_unrolled_layer(getattr(self, f"layers_{layer_idx}"), y, layer_idx)

    return y

  def _apply_muse_spark_scanned_blocks(self, y, layer_args, layer_kwargs, kv_caches=None):
    """Applies Muse-Spark scanned decoder blocks: unrolled prefix layers followed by scanned cycles."""
    num_prefix_layers, num_blocks = muse_spark.scan_layout(self.config)
    return self._apply_prefix_scanned_blocks(
        y,
        layer_args,
        layer_kwargs,
        num_prefix_layers=num_prefix_layers,
        num_blocks=num_blocks,
        remainder_start=self.config.num_decoder_layers,
        remat_train_only=False,
        kv_caches=kv_caches,
    )

  def _apply_flint_scanned_blocks(self, y, layer_args, layer_kwargs, kv_caches=None):
    """Applies Flint scanned decoder blocks: unrolled prefix, scanned 4-layer MoE cycles, unrolled remainder."""
    num_prefix_layers, num_blocks, remainder_start = flint.scan_layout(self.config)
    return self._apply_prefix_scanned_blocks(
        y,
        layer_args,
        layer_kwargs,
        num_prefix_layers=num_prefix_layers,
        num_blocks=num_blocks,
        remainder_start=remainder_start,
        remat_train_only=True,
        reject_routed_experts_with_kv=True,
        kv_caches=kv_caches,
    )

  def _apply_gemma3_scanned_blocks(
      self,
      y,
      layer_args,
      layer_kwargs,
      kv_caches=None,
  ):
    """Applies Gemma3 scanned decoder blocks, handling main scan and remainders."""

    cfg = self.config

    # Define the repeating pattern length and calculate how many full blocks to scan
    attention_pattern_length = len(gemma3.GEMMA3_ATTENTION_PATTERN)
    scan_length = cfg.num_decoder_layers // attention_pattern_length

    # Apply the main scan over the full blocks
    if scan_length > 0:
      grouped_kv_caches = maxtext_utils.prepare_kv_caches_for_scan(
          kv_caches, scan_length, attention_pattern_length, stack=False
      )
      y, self.layers, _ = self._apply_layers_sequentially(
          self.layers, y, *layer_args, length=scan_length, kv_caches_stacked=grouped_kv_caches, **layer_kwargs
      )
      maxtext_utils.update_kv_caches_after_scan(
          kv_caches, grouped_kv_caches, scan_length, attention_pattern_length, stacked=False
      )

    # Apply any remaining layers that did not fit into a full scanned block
    num_remaining_layers = cfg.num_decoder_layers % attention_pattern_length
    if num_remaining_layers > 0:
      policy = self.get_remat_policy()
      prevent_cse = maxtext_utils.should_prevent_cse_in_remat(cfg)

      remainder_kv = None
      if kv_caches is not None:
        start_idx = scan_length * attention_pattern_length
        remainder_kv = tuple(kv_caches[start_idx : start_idx + num_remaining_layers])

      def pure_gemma_fn(graphdef, state_in, y_in, kv_in):
        merged_layer = nnx.merge(graphdef, state_in)
        call_kwargs = dict(layer_kwargs)
        if kv_in is not None:
          call_kwargs["kv_cache"] = kv_in
        out_res = merged_layer(y_in, *layer_args, **call_kwargs)
        if isinstance(out_res, tuple):
          out_y = out_res[0]
          out_kv = out_res[1] if len(out_res) > 1 else None
        else:
          out_y = out_res
          out_kv = None
        return out_y, out_kv, nnx.state(merged_layer)

      remainder_gemma_fn = (
          jax.checkpoint(pure_gemma_fn, policy=policy, prevent_cse=prevent_cse)
          if self._remat_enabled()
          else pure_gemma_fn
      )

      graphdef, state = nnx.split(self.layers_remainder)
      y, updated_remainder_kv, new_state = remainder_gemma_fn(graphdef, state, y, remainder_kv)
      nnx.update(self.layers_remainder, new_state)

      if kv_caches is not None and updated_remainder_kv is not None:
        start_idx = scan_length * attention_pattern_length
        for offset, updated_item in enumerate(updated_remainder_kv):
          kv_caches[start_idx + offset] = updated_item

    return y

  def _apply_qwen3_hybrid_scanned_blocks(self, y, layer_args, layer_kwargs, kv_caches=None):
    """Applies the Qwen3-Next / Qwen3.5 scanned blocks.

    Qwen3NextScannableBlock rematerializes its own sub-layers (a scan over the
    linear-attention layers plus a trip-count-one scan over the full-attention
    layer), so block-level remat is skipped here to avoid rematerializing twice.
    This holds for the external-KV-cache path too, hence the regrouping below
    rather than falling back to the generic (block-rematerialized) branch.

    External (vLLM) caches arrive as a flat list with one entry per decoder
    layer, but the scan runs over blocks, so they are grouped into per-block
    tuples before the scan and written back to the flat list afterwards, as in
    _apply_gemma4_scanned_blocks. vLLM's per-layer attention metadata (a dict
    keyed by global layer) is regrouped the same way: a block's sub-layers do
    not know their global layer index, so each block is handed a tuple with
    its own sub-layers' entries, in the order of its caches.

    Layers past the last whole block are applied afterwards, in a short
    remainder block, so a layer count that is not a multiple of the cycle keeps
    all its layers.
    """
    cfg = self.config
    block_length = cfg.inhomogeneous_layer_cycle_interval
    scan_length = cfg.num_decoder_layers // block_length
    num_scanned_layers = scan_length * block_length

    layer_kwargs = dict(layer_kwargs)
    forced_routed_experts = layer_kwargs.pop("forced_routed_experts", None)
    forced_routed_experts_scanned = None
    remainder_forced_routed_experts = None
    if forced_routed_experts is not None:
      if kv_caches is not None:
        # _apply_layers_sequentially threads either kv caches or scan xs, not both.
        raise NotImplementedError(
            "Forced routing is not supported together with externally-managed (vLLM) kv_caches in scanned layers."
        )
      per_layer = forced_routed_experts_per_layer(forced_routed_experts, cfg.num_decoder_layers)
      if scan_length > 0:
        forced_routed_experts_scanned = jnp.reshape(
            per_layer[:num_scanned_layers], (scan_length, block_length) + per_layer.shape[1:]
        )
      remainder_forced_routed_experts = per_layer[num_scanned_layers:]

    per_block_kwargs = None
    remainder_attention_metadata = None
    attention_metadata = layer_kwargs.get("attention_metadata")
    if kv_caches is not None and isinstance(attention_metadata, dict):
      # Only the external-cache path can take per-block values: it unrolls the blocks statically. Without kv caches
      # the dict is left in place and the block rejects it.
      del layer_kwargs["attention_metadata"]
      per_layer_metadata = [layer_attention_metadata(attention_metadata, lyr) for lyr in range(cfg.num_decoder_layers)]
      # Grouped with the same helper as the caches below, so each block's tuple lines up with its caches.
      per_block_kwargs = [
          {"attention_metadata": block_metadata}
          for block_metadata in maxtext_utils.prepare_kv_caches_for_scan(
              per_layer_metadata, scan_length, block_length, stack=False
          )
      ]
      remainder_attention_metadata = tuple(per_layer_metadata[num_scanned_layers:])

    if scan_length > 0:
      self._sync_remat_policy_override(self.layers)
      grouped_kv_caches = maxtext_utils.prepare_kv_caches_for_scan(kv_caches, scan_length, block_length, stack=False)
      y, self.layers, _ = self._apply_layers_sequentially(
          self.layers,
          y,
          *layer_args,
          length=scan_length,
          kv_caches_stacked=grouped_kv_caches,
          skip_block_remat=True,
          forced_routed_experts_scanned=forced_routed_experts_scanned,
          per_iteration_kwargs=per_block_kwargs,
          qwag_amax_fn=self._qwen3_hybrid_moe_qwag_amax_fn(),
          **layer_kwargs,
      )
      maxtext_utils.update_kv_caches_after_scan(kv_caches, grouped_kv_caches, scan_length, block_length, stacked=False)

    num_remaining_layers = cfg.num_decoder_layers % block_length
    if num_remaining_layers > 0:
      if remainder_forced_routed_experts is not None:
        layer_kwargs["forced_routed_experts"] = remainder_forced_routed_experts
      if remainder_attention_metadata is not None:
        layer_kwargs["attention_metadata"] = remainder_attention_metadata
      y = self._apply_remainder_block(
          self.layers_remainder,
          y,
          layer_args,
          layer_kwargs,
          kv_caches=kv_caches,
          start_idx=num_scanned_layers,
          num_remaining_layers=num_remaining_layers,
      )
    return y

  def _apply_gemma4_scanned_blocks(
      self,
      y,
      layer_args,
      layer_kwargs,
      kv_caches=None,
  ):
    """Applies Gemma4 scanned decoder blocks, handling main scan and remainders."""

    cfg = self.config

    # Define the repeating pattern length and calculate how many full blocks to scan
    attention_pattern_length = len(gemma4.GEMMA4_ATTENTION_PATTERN)
    scan_length = cfg.num_decoder_layers // attention_pattern_length

    # Apply the main scan over the full blocks. Gemma4ScannableBlock applies
    # per-layer remat internally (local scan + global layer), so skip the
    # block-level remat here to avoid double rematerialization. Unrolling the
    # block loop (one iteration per repeated block) lets XLA pipeline/free block
    # activations across iterations (memory + overlap knob).
    block_unroll = max(1, scan_length)
    if scan_length > 0:
      self._sync_remat_policy_override(self.scanned_blocks)
      grouped_kv_caches = maxtext_utils.prepare_kv_caches_for_scan(
          kv_caches, scan_length, attention_pattern_length, stack=False
      )
      y, self.scanned_blocks, _ = self._apply_layers_sequentially(
          self.scanned_blocks,
          y,
          *layer_args,
          length=scan_length,
          kv_caches_stacked=grouped_kv_caches,
          skip_block_remat=True,
          unroll=block_unroll,
          **layer_kwargs,
      )
      maxtext_utils.update_kv_caches_after_scan(
          kv_caches, grouped_kv_caches, scan_length, attention_pattern_length, stacked=False
      )

    # Apply any remaining layers that did not fit into a full scanned block
    num_remaining_layers = cfg.num_decoder_layers % attention_pattern_length
    if num_remaining_layers > 0:
      y = self._apply_remainder_block(
          self.layers_remainder,
          y,
          layer_args,
          layer_kwargs,
          kv_caches=kv_caches,
          start_idx=scan_length * attention_pattern_length,
          num_remaining_layers=num_remaining_layers,
      )

    return y

  def _apply_remainder_block(
      self,
      block,
      y,
      layer_args,
      layer_kwargs,
      kv_caches,
      start_idx,
      num_remaining_layers,
  ):
    """Applies the trailing scannable block holding the layers left over by the main scan.

    The outer scan runs over whole blocks, so `num_decoder_layers %
    block_length` layers are left over. They live in a single short block,
    applied here behind one block-level remat boundary. The main scan skips
    block-level remat, because there its blocks rematerialize their own
    sub-layers; this one runs once, so a coarse boundary costs nothing.

    Args:
      block: The remainder block module; updated in place with its new state.
      y: Input activations.
      layer_args: Positional arguments forwarded to the block.
      layer_kwargs: Keyword arguments forwarded to the block.
      kv_caches: Flat per-layer external cache list, mutated in place, or None.
      start_idx: Index of the first remainder layer in `kv_caches`.
      num_remaining_layers: How many layers the remainder block covers.

    Returns:
      The output activations.
    """
    cfg = self.config
    remainder_kv = None
    if kv_caches is not None:
      remainder_kv = tuple(kv_caches[start_idx : start_idx + num_remaining_layers])

    def split_output(out_res):
      if isinstance(out_res, tuple):
        return out_res[0], (out_res[1] if len(out_res) > 1 else None)
      return out_res, None

    self._sync_remat_policy_override(block)

    if cfg.use_qwix_quantization or cfg.lora.lora_weight_qtype:
      call_kwargs = dict(layer_kwargs)
      if remainder_kv is not None:
        call_kwargs["kv_cache"] = remainder_kv
      y, updated_remainder_kv = split_output(block(y, *layer_args, **call_kwargs))
    else:

      def pure_block_fn(graphdef, state_in, y_in, kv_in):
        merged_layer = nnx.merge(graphdef, state_in, copy=True)
        call_kwargs = dict(layer_kwargs)
        if kv_in is not None:
          call_kwargs["kv_cache"] = kv_in
        out_y, out_kv = split_output(merged_layer(y_in, *layer_args, **call_kwargs))
        nnx.pop(merged_layer, nnx.RngState)
        return out_y, out_kv, nnx.state(merged_layer)

      if self._remat_enabled():
        remainder_block_fn = jax.checkpoint(
            pure_block_fn,
            policy=self.get_remat_policy(),
            prevent_cse=maxtext_utils.should_prevent_cse_in_remat(cfg),
        )
      else:
        remainder_block_fn = pure_block_fn

      graphdef, state = nnx.split(block)
      y, updated_remainder_kv, new_state = remainder_block_fn(graphdef, state, y, remainder_kv)
      nnx.update(block, new_state)

    if kv_caches is not None and updated_remainder_kv is not None:
      for offset, updated_item in enumerate(updated_remainder_kv):
        kv_caches[start_idx + offset] = updated_item

    return y

  def _resolve_boundary_feature_layers(self) -> list[int]:
    """Returns validated layer indices to sow as `block_boundary_activations`."""
    cfg = self.config
    if cfg.distill_beta <= 0.0:
      return []
    if cfg.distill_layer_indices is None:
      return list(range(cfg.num_decoder_layers))
    layers = list(cfg.distill_layer_indices)
    for idx in layers:
      if not 0 <= idx < cfg.num_decoder_layers:
        raise ValueError(f"distill_layer_indices entry {idx} is out of range for {cfg.num_decoder_layers} layers.")
    return layers

  def _sow_boundary_features(self, boundary_feature_layers: list[int], boundary_features: dict[int, jax.Array]) -> None:
    """Sows captured block-boundary activations stacked along axis 0."""
    if boundary_feature_layers:
      # [len(distill_layer_indices), batch, seq, emb], in distill_layer_indices order.
      self.sow(
          nnx.Intermediate,
          "block_boundary_activations",
          jnp.stack([boundary_features[idx] for idx in boundary_feature_layers], axis=0),
      )

  def _apply_gemma4_small_layers(
      self,
      y,
      decoder_input_tokens,
      decoder_segment_ids,
      decoder_positions,
      deterministic,
      model_mode,
      multimodal_input=None,
      kv_caches=None,
      attention_metadata=None,
      previous_chunk=None,
      slot=None,
  ):
    """Apply Gemma 4 small (E2B/E4B) decoder layers (pure-NNX).

    As in Hugging Face, image tokens attend causally, so the layers get no bidirectional mask.
    """
    cfg = self.config

    per_layer_inputs = None
    if cfg.hidden_size_per_layer_input > 0 and cfg.vocab_size_per_layer_input > 0:
      ple_tokens = decoder_input_tokens

      # As in Hugging Face, image placeholder rows look up the pad token in the per-layer embedding.
      if multimodal_input is not None and multimodal_input.bidirectional_mask is not None:
        is_image_row = multimodal_input.bidirectional_mask
        ple_tokens = jnp.where(is_image_row, gemma4_small.PAD_TOKEN_ID, decoder_input_tokens.astype(jnp.int32))

      per_layer_inputs = self.per_layer_embedder(ple_tokens, y)

    layer_types = gemma4_small.build_layer_types(cfg.num_decoder_layers, cfg.model_name)
    num_kv_shared = cfg.num_kv_shared_layers
    shared_kv_states: dict[int, tuple[jax.Array, jax.Array]] = {}
    # tpu-inference allocates one kv_caches slot per non-shared layer; KV-shared layers reuse the donor's slot.
    cache_index_of = gemma4_small.kv_cache_slot_map(layer_types, num_kv_shared)

    policy = self.get_remat_policy()
    prevent_cse = maxtext_utils.should_prevent_cse_in_remat(cfg)
    boundary_feature_layers = self._resolve_boundary_feature_layers()
    boundary_features: dict[int, jax.Array] = {}
    for lyr in range(cfg.num_decoder_layers):
      layer = getattr(self, f"layers_{lyr}")
      donor_idx = gemma4_small.kv_donor_layer_idx(lyr, layer_types, num_kv_shared)
      is_donor = gemma4_small.is_kv_donor_layer(lyr, layer_types, num_kv_shared)

      shared_key = None
      shared_value = None
      if donor_idx is not None:
        if donor_idx not in shared_kv_states:
          raise RuntimeError(
              f"KV-shared layer {lyr} references donor {donor_idx} but no donor K/V "
              f"have been recorded yet. This indicates the layer iteration order is wrong."
          )
        shared_key, shared_value = shared_kv_states[donor_idx]

      # Donor layers expose their rotated, normed K/V to downstream shared layers, and reuse the
      # just-computed K/V in their own forward to avoid double-computing the K/V projection.
      if is_donor:
        donor_k, donor_v = layer.compute_shared_kv(y, decoder_positions)
        shared_kv_states[lyr] = (donor_k, donor_v)
        shared_key, shared_value = donor_k, donor_v

      ple_slice = per_layer_inputs[..., lyr, :] if per_layer_inputs is not None else None

      cache_idx = cache_index_of[lyr]
      kv_cache = kv_caches[cache_idx] if kv_caches is not None else None

      # When activation rematerialization is enabled (e.g. remat_policy='full' or 'minimal'
      # during training), wrap each unscanned layer in jax.checkpoint to prevent OOMs. When
      # remat is disabled (remat_policy='none' or None), call the layer directly.
      if self._remat_enabled():
        y, kv_cache = self._apply_layer_with_remat(
            layer,
            y,
            policy,
            prevent_cse,
            decoder_segment_ids=decoder_segment_ids,
            decoder_positions=decoder_positions,
            deterministic=deterministic,
            model_mode=model_mode,
            previous_chunk=previous_chunk,
            slot=slot,
            kv_cache=kv_cache,
            attention_metadata=attention_metadata,
            per_layer_input=ple_slice,
            shared_key=shared_key,
            shared_value=shared_value,
        )
      else:
        y, kv_cache = layer(
            y,
            decoder_segment_ids,
            decoder_positions,
            deterministic,
            model_mode,
            previous_chunk=previous_chunk,
            slot=slot,
            kv_cache=kv_cache,
            attention_metadata=attention_metadata,
            per_layer_input=ple_slice,
            shared_key=shared_key,
            shared_value=shared_value,
        )
      if kv_caches is not None and kv_cache is not None:
        kv_caches[cache_idx] = kv_cache
      if lyr in boundary_feature_layers:
        boundary_features[lyr] = y

    self._sow_boundary_features(boundary_feature_layers, boundary_features)

    return y, kv_caches

  def _apply_kimi_layers(
      self,
      y,
      decoder_segment_ids,
      decoder_positions,
      deterministic,
      model_mode,
      kv_caches=None,
      attention_metadata=None,
      previous_chunk=None,
      slot=None,
  ):
    """Apply Kimi-K3 decoder layers with Attention Residuals highway."""
    cfg = self.config
    if cfg.scan_layers:
      return self._apply_kimi_scanned_layers(
          y,
          decoder_segment_ids=decoder_segment_ids,
          decoder_positions=decoder_positions,
          deterministic=deterministic,
          model_mode=model_mode,
          kv_caches=kv_caches,
          attention_metadata=attention_metadata,
          previous_chunk=previous_chunk,
          slot=slot,
      )
    block_residual = None

    for lyr in range(cfg.num_decoder_layers):
      kv_cache = kv_caches[lyr] if kv_caches is not None else None
      y, block_residual, kv_cache = self._apply_kimi_unrolled_layer(
          lyr,
          y,
          block_residual,
          decoder_segment_ids=decoder_segment_ids,
          decoder_positions=decoder_positions,
          deterministic=deterministic,
          model_mode=model_mode,
          previous_chunk=previous_chunk,
          slot=slot,
          kv_cache=kv_cache,
          attention_metadata=attention_metadata,
      )
      if kv_caches is not None and kv_cache is not None:
        kv_caches[lyr] = kv_cache

    # final output pooling before decoder_norm
    y = _apply_attn_res(
        prefix_sum=y,
        block_residual=block_residual,
        proj_weight=self.output_attn_res_proj.kernel.value,
        norm_weight=self.output_attn_res_norm.scale.value,
        epsilon=cfg.normalization_layer_epsilon,
        num_blocks=None,
    )
    return y, kv_caches

  def _apply_kimi_unrolled_layer(self, lyr, y, block_residual, **layer_kwargs):
    """Applies Kimi-K3 layer `layers_{lyr}` (with per-layer remat), returning (y, block_residual, kv_cache)."""
    cfg = self.config
    layer = getattr(self, f"layers_{lyr}")
    if cfg.remat_policy and cfg.remat_policy != "none":
      policy = self.get_remat_policy()
      prevent_cse = maxtext_utils.should_prevent_cse_in_remat(cfg)
      return self._apply_layer_with_remat(layer, y, policy, prevent_cse, block_residual=block_residual, **layer_kwargs)
    return layer(y, block_residual=block_residual, **layer_kwargs)

  def _apply_kimi_scanned_layers(
      self,
      y,
      *,
      decoder_segment_ids,
      decoder_positions,
      deterministic,
      model_mode,
      kv_caches=None,
      attention_metadata=None,
      previous_chunk=None,
      slot=None,
  ):
    """Scanned Kimi-K3: unrolled prefix, lax.scan over whole cycles, unrolled suffix.

    The AttnRes highway is a fixed-shape `AttnResBuffer` (padded block slots + committed
    count) so it can ride in the scan carry; block commits inside the scan are decided from
    the traced layer index.
    """
    cfg = self.config
    if kv_caches is not None:
      raise NotImplementedError("Kimi-K3 scan_layers=True does not support external kv_caches.")
    num_prefix, num_blocks, suffix_start, _ = kimi_k3.kimi_scan_layout(cfg)
    num_slots = attn_res_num_buffer_slots(cfg.num_decoder_layers, cfg.attn_res_block_size)
    attn_res_state = init_attn_res_buffer(y, num_slots)
    attn_res_state = attn_res_state._replace(
        blocks=sharding.maybe_shard_with_logical(
            attn_res_state.blocks,
            ("activation_batch", "activation_norm_length", None, "activation_embed"),
            mesh=self.mesh,
            shard_mode=cfg.shard_mode,
            debug_sharding=cfg.debug_sharding,
        )
    )
    layer_kwargs = {
        "decoder_segment_ids": decoder_segment_ids,
        "decoder_positions": decoder_positions,
        "deterministic": deterministic,
        "model_mode": model_mode,
        "previous_chunk": previous_chunk,
        "slot": slot,
        "attention_metadata": attention_metadata,
    }

    for lyr in range(num_prefix):
      y, attn_res_state, _ = self._apply_kimi_unrolled_layer(lyr, y, attn_res_state, **layer_kwargs)

    if num_blocks > 0:
      carry = (y, attn_res_state, jnp.asarray(num_prefix, jnp.int32))
      carry, self.scanned_blocks, _ = self._apply_layers_sequentially(
          self.scanned_blocks,
          carry,
          decoder_segment_ids,
          decoder_positions,
          deterministic,
          model_mode,
          length=num_blocks,
          metadata_axis_name="scanned_blocks",
          skip_block_remat=True,
          previous_chunk=previous_chunk,
          slot=slot,
          attention_metadata=attention_metadata,
      )
      y, attn_res_state, _ = carry

    for lyr in range(suffix_start, cfg.num_decoder_layers):
      y, attn_res_state, _ = self._apply_kimi_unrolled_layer(lyr, y, attn_res_state, **layer_kwargs)

    # final output pooling before decoder_norm
    y = _apply_attn_res(
        prefix_sum=y,
        block_residual=attn_res_state.blocks,
        proj_weight=self.output_attn_res_proj.kernel.value,
        norm_weight=self.output_attn_res_norm.scale.value,
        epsilon=cfg.normalization_layer_epsilon,
        num_blocks=num_slots,
        num_committed=attn_res_state.count,
    )
    return y, kv_caches

  def get_layers(self) -> list[nnx.Module]:
    """Returns all decoder layer modules/blocks in their forward-pass execution order."""
    layers = []
    seen = set()

    def _add(module):
      if module is not None and id(module) not in seen:
        seen.add(id(module))
        layers.append(module)

    def _append_unscanned(prefix):
      i = 0
      while hasattr(self, f"{prefix}_{i}"):
        _add(getattr(self, f"{prefix}_{i}"))
        i += 1

    def _append_scanned(name):
      if hasattr(self, name):
        val = getattr(self, name)
        if name == "layers_remainder" and getattr(val, "num_of_layers", 0) == 0:
          return
        if isinstance(val, (nnx.Module, list)):
          _add(val)

    if self.is_kimi_linear:
      if self.config.scan_layers:
        # Unrolled prefix `layers_{i}`, scanned cycles, then the unrolled suffix (see _init_scanned_kimi);
        # the layer indices are not contiguous, so `_append_unscanned` would stop after the prefix.
        num_prefix, _, suffix_start, _ = kimi_k3.kimi_scan_layout(self.config)
        for lyr in range(num_prefix):
          _add(getattr(self, f"layers_{lyr}", None))
        _append_scanned("scanned_blocks")
        for lyr in range(suffix_start, self.config.num_decoder_layers):
          _add(getattr(self, f"layers_{lyr}", None))
      else:
        _append_unscanned("layers")
    elif self.is_deepseek:
      _append_scanned("dense_layers")
      _append_unscanned("dense_layers")

      _append_scanned("moe_layers")
      _append_unscanned("moe_layers")

      _append_scanned("moe_layers_outside_pipeline")
      _append_unscanned("moe_layers_outside_pipeline")

      if hasattr(self, "pipeline_module"):
        _add(getattr(self.pipeline_module, "layers", None))
    elif (self.is_muse_spark or self.is_flint) and self.config.scan_layers:
      if self.is_muse_spark:
        num_prefix_layers, _ = muse_spark.scan_layout(self.config)
        remainder_start = self.config.num_decoder_layers
      else:
        num_prefix_layers, _, remainder_start = flint.scan_layout(self.config)
      for i in range(num_prefix_layers):
        _add(getattr(self, f"layers_{i}", None))
      _append_scanned("scanned_blocks")
      for i in range(remainder_start, self.config.num_decoder_layers):
        _add(getattr(self, f"layers_{i}", None))
    else:
      if hasattr(self, "pipeline_module"):
        _add(getattr(self.pipeline_module, "layers", None))

      _append_scanned("scanned_blocks")  # Gemma 4
      _append_unscanned("segments")  # DeepSeek-V4.1 scanned segments
      _append_scanned("layers")
      _append_unscanned("layers")

      _append_scanned("layers_remainder")  # Gemma 3/4

      _append_scanned("layers_outside_pipeline")
      _append_unscanned("layers_outside_pipeline")

    # Fallback for dynamic/chunked layer attributes (e.g. Engram dense_layers_0_3)
    if not layers:
      for k, m in vars(self).items():
        if k.startswith(("dense_layers", "moe_layers", "layers", "scanned_blocks")) and isinstance(m, (nnx.Module, list)):
          _add(m)

    return layers
