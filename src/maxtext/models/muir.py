# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Muir decoder layer definition for MaxText."""

# pylint: disable=arguments-differ
# pylint: disable=no-name-in-module

import functools

from flax import nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common.common_types import Config
from maxtext.common.common_types import MODEL_MODE_PREFILL
from maxtext.layers.attention_muir import MuirAttention
from maxtext.layers.linears import Dropout
from maxtext.layers.linears import MlpBlock
from maxtext.layers.normalizations import RMSNorm
from maxtext.layers.quantizations import AqtQuantization as Quant
from maxtext.models import qwen3_5
from maxtext.utils.sharding import create_sharding
from maxtext.utils.sharding import maybe_shard_with_logical


class MuirDecoderLayer(nnx.Module):
  """Pre-RMSNorm Muir linear attention + MLP residual decoder block."""

  def __init__(
      self,
      config: Config,
      model_mode: str,
      mesh: Mesh,
      rngs: nnx.Rngs,
      quant: None | Quant = None,
  ):
    self.config = config
    self.mesh = mesh
    self.quant = quant

    if model_mode == MODEL_MODE_PREFILL:
      self.activation_axis_names = (
          "activation_batch",
          "prefill_activation_norm_length",
          "activation_embed",
      )
    else:
      self.activation_axis_names = (
          "activation_batch",
          "activation_norm_length",
          "activation_embed",
      )

    self.pre_self_attention_layer_norm = RMSNorm(
        num_features=config.emb_dim,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        shard_mode=config.shard_mode,
        kernel_axes=("norm",),
        epsilon=config.normalization_layer_epsilon,
        parameter_memory_host_offload=config.parameter_memory_host_offload,
        rngs=rngs,
    )

    self.self_attention = MuirAttention(
        config=config,
        mesh=mesh,
        quant=self.quant,
        rngs=rngs,
    )

    self.post_self_attention_layer_norm = RMSNorm(
        num_features=config.emb_dim,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        shard_mode=config.shard_mode,
        kernel_axes=("norm",),
        epsilon=config.normalization_layer_epsilon,
        parameter_memory_host_offload=config.parameter_memory_host_offload,
        rngs=rngs,
    )

    self.mlp = MlpBlock(
        in_features=config.emb_dim,
        intermediate_dim=config.mlp_dim,
        activations=config.mlp_activations,
        intermediate_dropout_rate=config.dropout_rate,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        config=config,
        mesh=mesh,
        quant=self.quant,
        model_mode=model_mode,
        rngs=rngs,
    )

    self.dropout = Dropout(rate=config.dropout_rate, broadcast_dims=(-2,), rngs=rngs)

    self._maybe_shard_with_logical = functools.partial(
        maybe_shard_with_logical,
        mesh=self.mesh,
        shard_mode=config.shard_mode,
        debug_sharding=config.debug_sharding,
    )

  def __call__(
      self,
      inputs,
      decoder_segment_ids,
      decoder_positions,
      deterministic,
      model_mode,
      previous_chunk=None,
      slot: None | int = None,
      kv_cache=None,
      attention_metadata=None,
  ):
    del decoder_positions, previous_chunk, slot, attention_metadata
    cfg = self.config

    is_scan_carry = False
    if isinstance(inputs, tuple) and len(inputs) == 3:
      hidden_states, stacked_kv_cache, layer_idx = inputs
      kv_cache = stacked_kv_cache[layer_idx]
      inputs = hidden_states
      is_scan_carry = True
    elif isinstance(inputs, tuple):
      inputs = inputs[0]

    inputs = self._maybe_shard_with_logical(inputs, self.activation_axis_names)
    inputs = checkpoint_name(inputs, "decoder_layer_input")
    lnx_sharding = create_sharding(self.mesh, self.activation_axis_names)
    lnx = self.pre_self_attention_layer_norm(inputs, out_sharding=lnx_sharding)
    lnx = self._maybe_shard_with_logical(lnx, self.activation_axis_names)

    conv_state, recurrent_state = None, None
    output_final_state = False
    if isinstance(kv_cache, tuple) and len(kv_cache) == 2:
      conv_state, recurrent_state = kv_cache
      output_final_state = True

    attention_lnx, next_cache = self.self_attention(
        lnx,
        decoder_segment_ids=decoder_segment_ids,
        model_mode=model_mode,
        conv_state=conv_state,
        recurrent_state=recurrent_state,
        output_final_state=output_final_state,
        out_sharding=lnx_sharding,
    )
    if next_cache is not None:
      kv_cache = next_cache

    attention_lnx = self._maybe_shard_with_logical(attention_lnx, self.activation_axis_names)
    intermediate_inputs = inputs + attention_lnx

    hidden_states = self.post_self_attention_layer_norm(intermediate_inputs, out_sharding=lnx_sharding)
    hidden_states = self._maybe_shard_with_logical(hidden_states, self.activation_axis_names)

    mlp_intermediate_sharding = create_sharding(self.mesh, ("activation_batch", "activation_length", "activation_mlp"))
    mlp_lnx = self.mlp(
        hidden_states,
        deterministic=deterministic,
        intermediate_sharding=mlp_intermediate_sharding,
        out_sharding=lnx_sharding,
    )
    mlp_lnx = self._maybe_shard_with_logical(mlp_lnx, self.activation_axis_names)

    layer_output = mlp_lnx + intermediate_inputs
    layer_output = self.dropout(layer_output, deterministic=deterministic)
    layer_output = self._maybe_shard_with_logical(layer_output, self.activation_axis_names)

    if getattr(cfg, "record_internal_nn_metrics", False):
      self.sow(nnx.Intermediate, "activation_mean", jnp.mean(layer_output))
      self.sow(nnx.Intermediate, "activation_stdev", jnp.std(layer_output))
      self.sow(
          nnx.Intermediate,
          "activation_fraction_zero",
          jnp.sum(layer_output == 0) / jnp.size(layer_output),
      )

    if is_scan_carry:

      def update_cache(cache, val):
        if jnp.size(val) > 0:
          return cache.at[layer_idx].set(val)
        return cache

      stacked_kv_cache = jax.tree_util.tree_map(update_cache, stacked_kv_cache, kv_cache)  # pyrefly: ignore[unbound-name]
      return (layer_output, stacked_kv_cache, layer_idx + 1), None  # pyrefly: ignore[unbound-name]
    return layer_output, kv_cache


# ==============================================================================
# Hybrid 3:1 Muir + Gated-GQA + Sparse MoE Decoder Layer
# ==============================================================================


class MuirHDecoderLayer(qwen3_5.Qwen3_5DecoderLayer):
  """Hybrid 3:1 Muir linear attention + Gated-GQA + Sparse MoE decoder layer."""

  def _make_linear_attention(self, *, rngs: nnx.Rngs):
    return MuirAttention(
        config=self.config,
        mesh=self.mesh,
        quant=self.quant,
        rngs=rngs,
    )


class MuirHScannableBlock(qwen3_5.Qwen3_5ScannableBlock):
  """Nested-scanned inhomogeneous cycle block ([Muir x (K-1), Gated-GQA] + MoE)."""

  def _make_decoder_layer(self, *, layer_idx, is_full_attention_layer, rngs):
    return MuirHDecoderLayer(
        config=self.config,
        mesh=self.mesh,
        model_mode=self.model_mode,
        quant=self.quant,
        layer_idx=layer_idx,
        is_full_attention_layer=is_full_attention_layer,
        rngs=rngs,
    )
