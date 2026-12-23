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

"""Qwen3.5 family of model decoder layers."""
# pylint: disable=arguments-differ
# pylint: disable=no-name-in-module

from flax import nnx
from maxtext.common.common_types import get_weight_dtype
from maxtext.layers.linears import MlpBlock
from maxtext.models.qwen3 import (
    Qwen3NextDecoderLayer,
    Qwen3NextFullAttention,
    Qwen3NextGatedDeltaNet,
    Qwen3NextScannableBlock,
    Qwen3NextSparseMoeBlock,
)
from maxtext.utils import max_utils

# -----------------------------------------
# Qwen3.5 Layer Implementations
# -----------------------------------------


class Qwen3_5GatedDeltaNet(Qwen3NextGatedDeltaNet):
  """Qwen3.5 GatedDeltaNet layer that is identical to Qwen3-Next GatedDeltaNet"""


class Qwen3_5FullAttention(Qwen3NextFullAttention):
  """Qwen3.5 Gated Attention layer that is identical to Qwen3-Next"""


class Qwen3_5SparseMoEBlock(Qwen3NextSparseMoeBlock):
  """Shares same MoE code as Qwen3-Next"""


class Qwen3_5ScannableBlock(Qwen3NextScannableBlock):
  """Scanned Structure for Text-only Architecture, explicitly invoking Qwen3_5 layers."""

  def _make_decoder_layer(self, *, layer_idx, is_full_attention_layer, rngs):
    return Qwen3_5DecoderLayer(
        config=self.config,
        mesh=self.mesh,
        model_mode=self.model_mode,
        quant=self.quant,
        layer_idx=layer_idx,
        is_full_attention_layer=is_full_attention_layer,
        rngs=rngs,
    )


class Qwen3_5DecoderLayer(Qwen3NextDecoderLayer):
  """Qwen3.5 hybrid decoder layer.

  Attributes:
    config: The model configuration object.
    mesh: The device mesh for sharding.
    model_mode: The operational mode (e.g., 'train', 'prefill').
    layer_idx: The index of the current layer in the transformer stack.
    quant: Optional quantization configuration.
  """

  def _norm_weight_dtype(self):
    return get_weight_dtype(self.config, "norm")

  def _make_full_attention(self, *, rngs: nnx.Rngs):
    return Qwen3_5FullAttention(
        config=self.config,
        mesh=self.mesh,
        quant=self.quant,
        model_mode=self.model_mode,
        layer_idx=self.layer_idx,
        rngs=rngs,
    )

  def _make_linear_attention(self, *, rngs: nnx.Rngs):
    cfg = self.config
    batch_size, seq_len = max_utils.get_batch_seq_len_for_mode(cfg, self.model_mode)
    dummy_inputs_shape = (batch_size, seq_len, cfg.emb_dim)
    return Qwen3_5GatedDeltaNet(
        config=cfg,
        inputs_shape=dummy_inputs_shape,
        mesh=self.mesh,
        dtype=cfg.dtype,
        model_mode=self.model_mode,
        quant=self.quant,
        rngs=rngs,
    )

  def _make_mlp(self, *, rngs: nnx.Rngs):
    cfg = self.config
    if getattr(cfg, "num_experts", 1) > 1:
      return Qwen3_5SparseMoEBlock(config=cfg, mesh=self.mesh, quant=self.quant, rngs=rngs)
    return MlpBlock(
        config=cfg,
        mesh=self.mesh,
        in_features=cfg.emb_dim,
        intermediate_dim=cfg.mlp_dim,
        activations=tuple(cfg.mlp_activations),
        intermediate_dropout_rate=cfg.dropout_rate,
        dtype=cfg.dtype,
        weight_dtype=get_weight_dtype(cfg, "mlp"),
        quant=self.quant,
        model_mode=self.model_mode,
        rngs=rngs,
    )

  def _apply_mlp(
      self,
      hidden_states,
      deterministic,
      forced_routed_experts,
      token_mask=None,
      moe_qwag_weight_amax=None,
  ):
    """Applies the MoE block when `num_experts > 1`, otherwise the dense MLP.

    Args:
      hidden_states: Normalized decoder-layer activations of shape `[batch, seq, emb_dim]`.
      deterministic: Whether to disable dropout.
      forced_routed_experts: Expert indices to replay in the MoE router, or None; ignored by the dense MLP.
      token_mask: Optional `[batch, seq]` mask of real (non-padding) tokens, forwarded to the MoE block so padded
        rows stay out of routing; ignored by the dense MLP.
      moe_qwag_weight_amax: Optional precomputed `(wi_0, wi_1, wo)` dynamic-QWAG amax tuple for routed experts.

    Returns:
      A tuple of the MLP output and the MoE load-balance loss (None for the dense MLP).
    """
    if getattr(self.config, "num_experts", 1) > 1:
      return super()._apply_mlp(
          hidden_states,
          deterministic,
          forced_routed_experts,
          token_mask=token_mask,
          moe_qwag_weight_amax=moe_qwag_weight_amax,
      )
    # A dense MLP routes nothing, so there is no routing to replay and no load-balance loss.
    mlp_output = self.mlp(
        hidden_states,
        deterministic=deterministic,
        intermediate_sharding=self.mlp_intermediate_sharding,
        out_sharding=self.out_sharding,
    )
    return mlp_output, None
