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

"""Recursive Flint (`FlintForCausalLM`) decoder layers.

Reference: https://huggingface.co/RecursiveSI/flint-v1.1
(`transformers.models.flint.modeling_flint`).

Architecture summary for the 49-layer `flint-v1.1` model:
  * Layers `0..1` (`first_num_dense_layers = 2`): global NoPE attention + dense SwiGLU MLP.
  * Layers `2..45` (11 scanned 4-layer cycles): `[SWA+RoPE, SWA+RoPE, SWA+RoPE, Full+NoPE]`
    with sigmoid-routed sparse MoE (256 experts, top-6, renormalized, no expert bias) +
    always-active ungated shared expert.
  * Layers `46..48` (3-layer unrolled remainder): `[SWA+RoPE, SWA+RoPE, Full+NoPE]` with MoE.
  * Every attention layer uses per-head QK RMSNorm (before RoPE on sliding layers) and
    learned per-head attention sinks (`self_attn.softmax_offset` in HF checkpoints).
  * Every RMSNorm computes `(weight * normed)` in fp32 before casting back to activation dtype.
"""

# pylint: disable=arguments-differ
# pylint: disable=no-name-in-module

import functools
from typing import Any

from flax import nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import Mesh

from maxtext.common.common_types import (
    AttentionType,
    Config,
    DECODE_BATCH,
    DECODE_LENGTH,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_PREFILL,
    MODEL_MODE_TRAIN,
)
from maxtext.layers import initializers
from maxtext.layers import linears
from maxtext.layers import moe
from maxtext.layers import quantizations
from maxtext.layers.attentions import Attention
from maxtext.layers.normalizations import RMSNorm
from maxtext.layers.quantizations import AqtQuantization as Quant
from maxtext.utils import max_utils
from maxtext.utils.sharding import create_sharding, get_logical_axis_rules, maybe_shard_with_logical


def is_full_attention_layer(layer_idx: int, config: Config) -> bool:
  """Returns True when `layer_idx` uses global NoPE attention instead of sliding-window RoPE attention.

  Matches `FlintConfig`:
    Full attention on the first `first_num_dense_layers` layers (`i < 2`), every `cycle`-th
    layer after the dense prefix (`(i - first_num_dense_layers) % cycle == cycle - 1`, i.e.
    `i % 4 == 1`), and the final layer (`i == num_decoder_layers - 1`).
  """
  cycle = config.inhomogeneous_layer_cycle_interval
  if layer_idx < config.first_num_dense_layers or layer_idx == config.num_decoder_layers - 1:
    return True
  if cycle <= 0:
    return True
  return (layer_idx - config.first_num_dense_layers) % cycle == cycle - 1


def is_moe_layer(layer_idx: int, config: Config) -> bool:
  """Returns True when `layer_idx` uses the sparse MoE + shared expert block."""
  return config.num_experts > 1 and layer_idx >= config.first_num_dense_layers


def scan_layout(config: Config) -> tuple[int, int, int]:
  """Static `scan_layers=True` layout: `(num_prefix_layers, num_scanned_blocks, remainder_start)`.

  Layers `[0, num_prefix_layers)` are unrolled (`first_num_dense_layers`, i.e. Layers 0..1).
  The following `num_scanned_blocks` cycles of `inhomogeneous_layer_cycle_interval` (4) layers are
  homogeneous MoE cycles `[SWA+RoPE, SWA+RoPE, SWA+RoPE, Full+NoPE]` and are scanned as
  `FlintScannableBlock`s. Any trailing layers `[remainder_start, num_decoder_layers)` (e.g.
  Layers 46..48 in the 49-layer model) are unrolled so the final layer stays Full+NoPE.
  """
  cycle = config.inhomogeneous_layer_cycle_interval
  num_layers = config.num_decoder_layers
  if config.num_experts <= 1 or cycle <= 0:
    return num_layers, 0, num_layers
  num_prefix = min(num_layers, config.first_num_dense_layers)
  num_blocks = (num_layers - num_prefix) // cycle
  return num_prefix, num_blocks, num_prefix + num_blocks * cycle


class FlintDecoderLayer(nnx.Module):
  """Pre-norm Flint decoder layer: hybrid SWA/Full attention + dense SwiGLU or sparse MoE."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      model_mode: str = MODEL_MODE_TRAIN,
      quant: Quant | None = None,
      layer_idx: int = 0,
      *,
      is_full_attention_override: bool | None = None,
      is_moe_override: bool | None = None,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.model_mode = model_mode
    self.quant = quant
    self.layer_idx = layer_idx

    self.is_full_attention = (
        is_full_attention_layer(layer_idx, config) if is_full_attention_override is None else is_full_attention_override
    )
    self.is_moe = is_moe_layer(layer_idx, config) if is_moe_override is None else is_moe_override
    self.attention_type = AttentionType.GLOBAL if self.is_full_attention else AttentionType.LOCAL_SLIDING

    batch_size, seq_len = max_utils.get_batch_seq_len_for_mode(config, model_mode)
    dummy_inputs_shape = (batch_size, seq_len, config.emb_dim)

    self._maybe_shard_with_logical = functools.partial(
        maybe_shard_with_logical,
        mesh=mesh,
        shard_mode=config.shard_mode,
        debug_sharding=config.debug_sharding,
    )

    norm = functools.partial(
        RMSNorm,
        num_features=config.emb_dim,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        shard_mode=config.shard_mode,
        kernel_axes=("norm",),
        epsilon=config.normalization_layer_epsilon,
        scale_in_fp32=True,
        rngs=rngs,
    )
    self.pre_self_attention_layer_norm = norm()
    self.post_self_attention_layer_norm = norm()

    self.self_attention = Attention(
        config=config,
        num_query_heads=config.num_query_heads,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        max_target_length=config.max_target_length,
        max_prefill_predict_length=config.max_prefill_predict_length,
        attention_kernel=config.attention,
        inputs_q_shape=dummy_inputs_shape,
        inputs_kv_shape=dummy_inputs_shape,
        mesh=mesh,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        dropout_rate=config.dropout_rate,
        float32_qk_product=config.float32_qk_product,
        float32_logits=config.float32_logits,
        quant=quant,
        kv_quant=quantizations.configure_kv_quant(config),
        use_bias_in_projections=config.attention_bias,
        attention_type=self.attention_type,
        sliding_window_size=None if self.is_full_attention else config.sliding_window_size,
        query_pre_attn_scalar=config.head_dim**-0.5,
        use_qk_norm=config.use_qk_norm,
        qk_norm_scale_in_fp32=True,
        sinks_dtype=jnp.float32,
        is_nope_layer=self.is_full_attention,
        model_mode=model_mode,
        rngs=rngs,
    )

    if self.is_moe:
      self.moe_block = moe.RoutedAndSharedMoE(
          config=config,
          mesh=mesh,
          kernel_init=initializers.nd_dense_init(config.dense_init_scale, "fan_in", "truncated_normal"),
          kernel_axes=("embed", None),
          dtype=config.dtype,
          weight_dtype=config.weight_dtype,
          quant=quant,
          rngs=rngs,
      )
    else:
      self.mlp = linears.MlpBlock(
          in_features=config.emb_dim,
          intermediate_dim=config.mlp_dim,
          activations=config.mlp_activations,
          intermediate_dropout_rate=config.dropout_rate,
          dtype=config.dtype,
          weight_dtype=config.weight_dtype,
          config=config,
          mesh=mesh,
          quant=quant,
          model_mode=model_mode,
          rngs=rngs,
      )

    self.dropout = linears.Dropout(rate=config.dropout_rate, broadcast_dims=(-2,), rngs=rngs)

  @staticmethod
  def _activation_axis_names_for_mode(model_mode: str) -> tuple[str, str, str]:
    if model_mode == MODEL_MODE_PREFILL:
      return ("activation_batch", "prefill_activation_norm_length", "activation_embed")
    if model_mode == MODEL_MODE_AUTOREGRESSIVE:
      return (DECODE_BATCH, DECODE_LENGTH, "activation_embed")
    return ("activation_batch", "activation_norm_length", "activation_embed")

  @staticmethod
  def _mlp_intermediate_axis_names_for_mode(model_mode: str) -> tuple[str, str, str]:
    if model_mode == MODEL_MODE_PREFILL:
      return ("activation_batch", "prefill_activation_length", "activation_mlp")
    if model_mode == MODEL_MODE_AUTOREGRESSIVE:
      return (DECODE_BATCH, DECODE_LENGTH, "activation_mlp")
    return ("activation_batch", "activation_length", "activation_mlp")

  def __call__(
      self,
      inputs: jax.Array,
      decoder_segment_ids: jax.Array | None,
      decoder_positions: jax.Array | None,
      deterministic: bool,
      model_mode: str,
      previous_chunk: Any = None,
      slot: int | None = None,
      kv_cache: jax.Array | None = None,
      attention_metadata: dict[str, Any] | None = None,
      forced_routed_experts: jax.Array | None = None,
      **kwargs,
  ):
    del kwargs
    cfg = self.config
    if isinstance(inputs, tuple):
      inputs = inputs[0]

    activation_axis_names = self._activation_axis_names_for_mode(model_mode)
    rules = get_logical_axis_rules()
    out_sharding = create_sharding(self.mesh, activation_axis_names, rules=rules)
    mlp_intermediate_sharding = create_sharding(
        self.mesh, self._mlp_intermediate_axis_names_for_mode(model_mode), rules=rules
    )

    inputs = self._maybe_shard_with_logical(inputs, activation_axis_names)
    inputs = checkpoint_name(inputs, "decoder_layer_input")

    # 1. Self-Attention sub-block
    lnx = self.pre_self_attention_layer_norm(inputs, out_sharding=out_sharding)
    lnx = self._maybe_shard_with_logical(lnx, activation_axis_names)
    attention_lnx, kv_cache = self.self_attention(
        lnx,
        lnx,
        decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
        deterministic=deterministic,
        model_mode=model_mode,
        previous_chunk=previous_chunk,
        slot=slot,
        out_sharding=out_sharding,
        kv_cache=kv_cache,
        attention_metadata=attention_metadata,
    )
    attention_lnx = self._maybe_shard_with_logical(attention_lnx, activation_axis_names)
    intermediate_inputs = inputs + attention_lnx

    # 2. Dense SwiGLU MLP or Sparse MoE + Shared Expert sub-block
    hidden_states = self.post_self_attention_layer_norm(intermediate_inputs, out_sharding=out_sharding)
    hidden_states = self._maybe_shard_with_logical(hidden_states, activation_axis_names)

    load_balance_loss = None
    if self.is_moe:
      mlp_lnx, load_balance_loss, _ = self.moe_block(
          hidden_states,
          intermediate_sharding=mlp_intermediate_sharding,
          out_sharding=out_sharding,
          forced_routed_experts=forced_routed_experts,
          token_mask=moe.routing_token_mask(cfg, decoder_segment_ids, model_mode),
      )
    else:
      mlp_lnx = self.mlp(
          hidden_states,
          deterministic=deterministic,
          intermediate_sharding=mlp_intermediate_sharding,
          out_sharding=out_sharding,
      )
    mlp_lnx = self._maybe_shard_with_logical(mlp_lnx, activation_axis_names)

    layer_output = mlp_lnx + intermediate_inputs
    layer_output = self.dropout(layer_output, deterministic=deterministic)
    layer_output = self._maybe_shard_with_logical(layer_output, activation_axis_names)

    if cfg.load_balance_loss_weight > 0.0 and load_balance_loss is not None:
      self.sow(nnx.Intermediate, "moe_lb_loss", load_balance_loss)

    if cfg.record_internal_nn_metrics:
      self.sow(nnx.Intermediate, "activation_mean", jnp.mean(layer_output))
      self.sow(nnx.Intermediate, "activation_stdev", jnp.std(layer_output))
      self.sow(
          nnx.Intermediate,
          "activation_fraction_zero",
          jnp.sum(layer_output == 0) / jnp.size(layer_output),
      )

    return layer_output, kv_cache


class FlintScannableBlock(nnx.Module):
  """One homogeneous MoE cycle of `inhomogeneous_layer_cycle_interval` (4) Flint decoder layers.

  Sub-layers `0 .. cycle - 2` use sliding-window RoPE attention (`is_full_attention=False`);
  sub-layer `cycle - 1` uses global NoPE attention (`is_full_attention=True`). All sub-layers
  use sparse MoE + ungated shared expert.
  """

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      model_mode: str = MODEL_MODE_TRAIN,
      quant: Quant | None = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.model_mode = model_mode
    self.quant = quant
    self.num_of_layers = int(config.inhomogeneous_layer_cycle_interval)
    for sub_id in range(self.num_of_layers):
      layer = FlintDecoderLayer(
          config=config,
          mesh=mesh,
          model_mode=model_mode,
          quant=quant,
          layer_idx=sub_id,
          is_full_attention_override=(sub_id == self.num_of_layers - 1),
          is_moe_override=True,
          rngs=rngs,
      )
      setattr(self, f"layers_{sub_id}", layer)

  def __call__(
      self,
      inputs: jax.Array,
      decoder_segment_ids: jax.Array | None,
      decoder_positions: jax.Array | None,
      deterministic: bool,
      model_mode: str,
      previous_chunk: Any = None,
      slot: int | None = None,
      kv_cache: Any = None,
      attention_metadata: Any = None,
      forced_routed_experts: jax.Array | None = None,
      **kwargs,
  ):
    del kwargs
    y = inputs[0] if isinstance(inputs, tuple) else inputs
    updated_kvs = []
    for sub_id in range(self.num_of_layers):
      sub_forced = forced_routed_experts[sub_id] if forced_routed_experts is not None else None
      sub_kv = kv_cache[sub_id] if kv_cache is not None else None
      sub_attn_meta = attention_metadata[sub_id] if isinstance(attention_metadata, tuple) else attention_metadata
      layer = getattr(self, f"layers_{sub_id}")
      y, new_kv = layer(
          y,
          decoder_segment_ids,
          decoder_positions,
          deterministic,
          model_mode,
          previous_chunk=previous_chunk,
          slot=slot,
          kv_cache=sub_kv,
          attention_metadata=sub_attn_meta,
          forced_routed_experts=sub_forced,
      )
      if kv_cache is not None:
        updated_kvs.append(new_kv)
    return y, (tuple(updated_kvs) if kv_cache is not None else None)
