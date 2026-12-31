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

"""Transformer model definition."""

# pylint: disable=arguments-differ
# pylint: disable=no-name-in-module

import collections
import functools
import hashlib
import hmac
import os
import threading
from typing import Optional

from flax import nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common.common_types import Config, AttentionType
from maxtext.common.common_types import (
    HyperConnectionType,
    MODEL_MODE_PREFILL,
    MODEL_MODE_TRAIN,
    DecoderBlockType,
    ReorderStrategy,
)
from maxtext.layers import attention_mla
from maxtext.layers import initializers
from maxtext.layers import linears
from maxtext.layers import mhc
from maxtext.layers import moe
from maxtext.layers import quantizations
from maxtext.layers.linears import Dropout
from maxtext.layers.engram import Engram
from maxtext.layers.engram import NgramHashMapping
from maxtext.layers.normalizations import RMSNorm
from maxtext.models import deepseek_batchsplit
from maxtext.models import deepseek_batchsplit_fp8
from maxtext.utils import max_utils
from maxtext.utils.sharding import create_sharding
from maxtext.utils.sharding import maybe_shard_with_logical
from maxtext.utils.sharding import get_logical_axis_rules

import transformers


_NGRAM_HASH_CACHE_MAXSIZE = 8
_NGRAM_HASH_CACHE_SALT = os.urandom(32)
_NGRAM_HASH_CACHE_LOCK = threading.Lock()
_NGRAM_HASH_CACHE: collections.OrderedDict[tuple[object, ...], NgramHashMapping] = collections.OrderedDict()


def _token_cache_digest(hf_access_token: Optional[str]) -> Optional[bytes]:
  """Returns a per-process salted HMAC digest so cache keys do not retain plaintext tokens."""
  if hf_access_token is None:
    return None
  return hmac.new(_NGRAM_HASH_CACHE_SALT, str(hf_access_token).encode("utf-8"), hashlib.sha256).digest()


def _get_ngram_hash_mapping(
    tokenizer_path: str,
    hf_access_token: Optional[str],
    engram_vocab_bases: tuple[int, ...],
    max_ngram_size: int,
    engram_num_heads: int,
    layer_ids: tuple[int, ...],
    seed: int,
) -> NgramHashMapping:
  """Returns the n-gram hash tables shared by every engram layer, built once per distinct config.

  Building them loads the tokenizer and decodes and normalizes its whole vocabulary in Python, which takes tens of
  seconds; uncached, that repeats for every engram layer on every model construction (one AOT compile alone builds the
  model three times). `NgramHashMapping` only holds host NumPy tables that it never mutates after `__init__` (see
  `CompressedTokenizer.lookup_table`), so one instance can be shared across layers and model builds.
  """
  cache_key = (
      tokenizer_path,
      _token_cache_digest(hf_access_token),
      engram_vocab_bases,
      max_ngram_size,
      engram_num_heads,
      layer_ids,
      seed,
  )
  with _NGRAM_HASH_CACHE_LOCK:
    cached = _NGRAM_HASH_CACHE.get(cache_key)
    if cached is not None:
      _NGRAM_HASH_CACHE.move_to_end(cache_key)
      return cached

  tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_path, token=hf_access_token)
  mapping = NgramHashMapping(
      engram_vocab_bases=list(engram_vocab_bases),
      max_ngram_size=max_ngram_size,
      engram_num_heads=engram_num_heads,
      layer_ids=list(layer_ids),
      tokenizer=tokenizer,
      pad_id=tokenizer.pad_token_id,
      seed=seed,
  )
  with _NGRAM_HASH_CACHE_LOCK:
    existing = _NGRAM_HASH_CACHE.get(cache_key)
    if existing is not None:
      _NGRAM_HASH_CACHE.move_to_end(cache_key)
      return existing
    _NGRAM_HASH_CACHE[cache_key] = mapping
    if len(_NGRAM_HASH_CACHE) > _NGRAM_HASH_CACHE_MAXSIZE:
      _NGRAM_HASH_CACHE.popitem(last=False)
  return mapping


# -----------------------------------------
# The Decoder Layer for DeepSeek v3
# -----------------------------------------


class DeepSeekGenericLayer(nnx.Module):
  """Generic DeepSeek layer with Multi-Head Latent Attention.

  This is to be used as a base class for DeepSeek layers with dense/sparse MLPs.
  This class follows a pattern of separating module creation from execution.
  """

  def __init__(
      self,
      config: Config,
      model_mode: str,
      mesh: Mesh,
      rngs: nnx.Rngs,
      quant: Optional[quantizations.AqtQuantization] = None,
      layer_idx: int = -1,
  ) -> None:
    self.config = config
    self.model_mode = model_mode
    self.mesh = mesh
    self.quant = quant
    self.rngs = rngs
    self.is_mhc_enabled = config.mhc_expansion_rate > 1
    self.layer_idx = layer_idx
    self.is_engram_enabled = config.engram_layers and layer_idx in config.engram_layers

    batch_size, sequence_length = max_utils.get_batch_seq_len_for_mode(self.config, self.model_mode)
    self.dummy_inputs_shape = (batch_size, sequence_length, self.config.emb_dim)

    self.out_sharding = create_sharding(self.mesh, self.logical_axis_names, rules=get_logical_axis_rules())
    self.mlp_intermediate_sharding = create_sharding(
        self.mesh, self.mlp_logical_axis_names, rules=get_logical_axis_rules()
    )

    self.pre_self_attention_layer_norm = RMSNorm(
        num_features=self.dummy_inputs_shape[-1],
        dtype=self.config.dtype,
        weight_dtype=self.config.weight_dtype,
        kernel_axes=("norm",),
        epsilon=self.config.normalization_layer_epsilon,
        mesh=self.mesh,
        rngs=rngs,
    )

    self.post_self_attention_layer_norm = RMSNorm(
        num_features=self.dummy_inputs_shape[-1],
        dtype=self.config.dtype,
        weight_dtype=self.config.weight_dtype,
        kernel_axes=("norm",),
        epsilon=self.config.normalization_layer_epsilon,
        mesh=self.mesh,
        rngs=rngs,
    )

    if self.is_engram_enabled:
      self.engram_layer_norm = RMSNorm(
          num_features=self.dummy_inputs_shape[-1],
          dtype=self.config.dtype,
          weight_dtype=self.config.weight_dtype,
          kernel_axes=("norm",),
          epsilon=self.config.normalization_layer_epsilon,
          rngs=rngs,
      )
      self.ngram_hash_mapping = _get_ngram_hash_mapping(
          tokenizer_path=config.tokenizer_path,
          hf_access_token=config.hf_access_token,
          engram_vocab_bases=tuple(config.engram_vocab_bases),
          max_ngram_size=config.engram_max_ngram_size,
          engram_num_heads=config.engram_num_heads,
          layer_ids=tuple(config.engram_layers),
          seed=config.engram_seed,
      )
      self.engram = Engram(
          config=config,
          mesh=mesh,
          vocab_sizes=self.ngram_hash_mapping.get_vocab_sizes(layer_idx),
          engram_num_heads=config.engram_num_heads,
          engram_head_dim=config.engram_head_dim,
          engram_max_ngram_size=config.engram_max_ngram_size,
          engram_kernel_size=config.engram_kernel_size,
          mhc_expansion_rate=config.mhc_expansion_rate,
          quant=quant,
          rngs=rngs,
      )
    else:
      self.engram_layer_norm = None
      self.engram = None

    self.is_shared_layer = False
    self.served_group_size = 1
    # DeepSeek V4 natively overrides this block with CompressedAttention.
    if self.config.decoder_block != DecoderBlockType.DEEPSEEK4:
      self._init_self_attention()

    self.dropout = Dropout(rate=self.config.dropout_rate, broadcast_dims=(-2,), rngs=self.rngs)
    if self.is_mhc_enabled:
      self.mhc_attention = mhc.ManifoldConstrainedHyperConnections(self.config, self.config.emb_dim, self.mesh, self.rngs)
      self.mhc_mlp = mhc.ManifoldConstrainedHyperConnections(self.config, self.config.emb_dim, self.mesh, self.rngs)

  def _init_self_attention(self) -> None:
    """Initializes the MLA self-attention submodule."""
    self.self_attention = attention_mla.MLA(
        config=self.config,
        num_query_heads=self.config.num_query_heads,
        num_kv_heads=self.config.num_kv_heads,
        head_dim=self.config.head_dim,
        max_target_length=self.config.max_target_length,
        max_prefill_predict_length=self.config.max_prefill_predict_length,
        attention_kernel=self.config.attention,
        attention_type=AttentionType(self.config.attention_type),
        inputs_q_shape=self.dummy_inputs_shape,
        inputs_kv_shape=self.dummy_inputs_shape,
        mesh=self.mesh,
        dtype=self.config.dtype,
        weight_dtype=self.config.weight_dtype,
        dropout_rate=self.config.dropout_rate,
        name="self_attention",
        quant=self.quant,
        kv_quant=quantizations.configure_kv_quant(self.config),
        q_lora_rank=self.config.q_lora_rank,
        kv_lora_rank=self.config.kv_lora_rank,
        qk_nope_head_dim=self.config.qk_nope_head_dim,
        qk_rope_head_dim=self.config.qk_rope_head_dim,
        v_head_dim=self.config.v_head_dim,
        max_position_embeddings=self.config.max_position_embeddings,
        original_max_position_embeddings=self.config.original_max_position_embeddings,
        mscale=self.config.mscale,
        rope_factor=self.config.rope_factor,
        model_mode=self.model_mode,
        is_shared_layer=self.is_shared_layer,
        served_group_size=self.served_group_size,
        rngs=self.rngs,
        attn_logits_soft_cap=self.config.attn_logits_soft_cap,
    )

  def mlp_op(self, x, deterministic, *args, **kwargs):
    """Executes the MLP operation. To be implemented by subclasses."""
    raise NotImplementedError()

  def with_logical_constraint(self, x):
    return maybe_shard_with_logical(
        x,
        logical_axes=self.logical_axis_names,
        mesh=self.mesh,
        shard_mode=self.config.shard_mode,
        debug_sharding=self.config.debug_sharding,
        extra_stack_level=1,
        rules=get_logical_axis_rules(),
    )

  def dropout_op(self, x, deterministic):
    dropout = self.dropout(x, deterministic=deterministic)
    return self.with_logical_constraint(dropout)

  def pre_attention_norm_op(self, x):
    pre_attention_norm = self.pre_self_attention_layer_norm(x)
    return self.with_logical_constraint(pre_attention_norm)

  def post_attention_norm_op(self, x):
    post_attention_norm = self.post_self_attention_layer_norm(x)
    return self.with_logical_constraint(post_attention_norm)

  def attention_op(
      self,
      x,
      decoder_segment_ids,
      decoder_positions,
      deterministic,
      model_mode,
      previous_chunk=None,
      slot: None | int = None,
      cached_indexer_state=None,
      layer_idx=None,
  ):
    """Executes the attention layer."""
    attention_result, _, new_indexer_state = self.self_attention(
        x,
        x,
        decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
        deterministic=deterministic,
        model_mode=model_mode,
        out_sharding=self.out_sharding,
        previous_chunk=previous_chunk,
        slot=slot,
        cached_indexer_state=cached_indexer_state,
        layer_idx=layer_idx,
        return_indexer_state=True,
    )
    return self.with_logical_constraint(attention_result), new_indexer_state

  @property
  def logical_axis_names(self):
    """Generate logical names for activations generally."""
    length_name = "prefill_activation_norm_length" if self.model_mode == MODEL_MODE_PREFILL else "activation_norm_length"
    axis_names = ["activation_batch", length_name, "activation_embed"]
    return axis_names

  @property
  def mlp_logical_axis_names(self):
    """Generate logical names for activations in MLP."""
    length_name = "prefill_activation_length" if self.model_mode == MODEL_MODE_PREFILL else "activation_length"
    axis_names = ["activation_batch", length_name, "activation_mlp"]
    return axis_names

  def _format_layer_return(self, layer_output, kv_cache, cached_indexer_state=None):
    """Formats the layer return tuple for sequential and scanned execution."""
    del cached_indexer_state
    return layer_output, (None if self.config.scan_layers else kv_cache)

  def post_process(
      self,
      layer_output,
      load_balance_loss,
      moe_bias_updates,
      kv_cache=None,
      cached_indexer_state=None,
  ):
    """postprocessing."""

    if self.config.load_balance_loss_weight > 0.0 and load_balance_loss is not None:
      self.sow(nnx.Intermediate, "moe_lb_loss", load_balance_loss)

    if self.config.te_moe_block and moe_bias_updates is not None:
      total_recv_tokens, recv_capacity_per_rank, routed_bias_updates = moe_bias_updates
      self.sow(nnx.Intermediate, "te_moe_total_recv_tokens", total_recv_tokens)
      self.sow(nnx.Intermediate, "te_moe_recv_capacity_per_rank", recv_capacity_per_rank)
      self.sow(
          nnx.Intermediate,
          "te_moe_capacity_overflow",
          jnp.any(total_recv_tokens > recv_capacity_per_rank),
      )
      moe_bias_updates = routed_bias_updates
    if self.config.routed_bias and self.config.routed_bias_update_rate > 0.0 and moe_bias_updates is not None:
      self.sow(nnx.Intermediate, "moe_bias_updates", moe_bias_updates)

    if getattr(self.config, "record_internal_nn_metrics", False):
      self.sow(nnx.Intermediate, "activation_mean", jnp.mean(layer_output))
      self.sow(nnx.Intermediate, "activation_stdev", jnp.std(layer_output))
      self.sow(
          nnx.Intermediate,
          "activation_fraction_zero",
          jnp.sum(layer_output == 0) / jnp.size(layer_output),
      )

    return self._format_layer_return(layer_output, kv_cache, cached_indexer_state)

  def _self_attention_with_norm_and_indexer_op(
      self,
      inputs,
      decoder_segment_ids,
      decoder_positions,
      deterministic,
      model_mode,
      previous_chunk=None,
      slot: None | int = None,
      cached_indexer_state=None,
      layer_idx=None,
  ):
    """Self-attention with normalization and optional IndexShare state propagation."""
    if self.is_mhc_enabled:
      if self.config.use_index_share:
        raise ValueError("use_index_share=True is not supported with mhc_expansion_rate > 1.")
      intermediate_inputs, _ = self.mhc_attention(
          self.pre_attention_norm_op,
          self.self_attention,
          x=inputs,
          mhc_type=HyperConnectionType.ATTENTION,
          decoder_segment_ids=decoder_segment_ids,
          inputs_positions=decoder_positions,
          deterministic=deterministic,
          model_mode=model_mode,
          out_sharding=self.out_sharding,
          previous_chunk=previous_chunk,
          slot=slot,
      )
      new_indexer_state = None
    else:
      lnx = self.pre_attention_norm_op(inputs)
      attention_lnx, new_indexer_state = self.attention_op(
          lnx,
          decoder_segment_ids,
          decoder_positions,
          deterministic,
          model_mode,
          previous_chunk,
          slot,
          cached_indexer_state=cached_indexer_state,
          layer_idx=layer_idx,
      )
      intermediate_inputs = inputs + attention_lnx
    # When Manifold-Constrained Hyper-Connections (is_mhc_enabled) are active,
    # mhc_mlp applies post_attention_norm_op after mixing the streams to 3D.
    hidden_states = intermediate_inputs if self.is_mhc_enabled else self.post_attention_norm_op(intermediate_inputs)
    return hidden_states, intermediate_inputs, new_indexer_state

  def self_attention_with_norm_op(
      self,
      inputs,
      decoder_segment_ids,
      decoder_positions,
      deterministic,
      model_mode,
      previous_chunk=None,
      slot: None | int = None,
  ):
    """self-attention with normalization"""
    hidden_states, intermediate_inputs, _ = self._self_attention_with_norm_and_indexer_op(
        inputs,
        decoder_segment_ids,
        decoder_positions,
        deterministic,
        model_mode,
        previous_chunk,
        slot,
    )
    return hidden_states, intermediate_inputs

  def engram_op(self, x, decoder_input_tokens, model_mode):
    """Engram memory lookup for this layer, added to the residual stream by the caller."""
    normed_x = self.engram_layer_norm(x)  # pyrefly: ignore[not-callable]
    # Under context_parallel_load_balance the training input pipeline (`setup_train_loop`) hands the
    # model every sequence in DUAL_CHUNK_SWAP order (see max_utils.reorder_sequence). The n-gram
    # history and the causal convolution are the two places Engram looks at neighbouring tokens;
    # both take the permutation into account. Inference (prefill / autoregressive) never reorders.
    # Use the call-time model_mode: one model object serves train and inference calls.
    load_balanced_cp_size = 1
    if model_mode == MODEL_MODE_TRAIN:
      load_balanced_cp_size = max_utils.reordered_cp_size(self.config, self.mesh)
    if load_balanced_cp_size > 1:
      reorder_strategy = max_utils.resolve_reorder_strategy(self.config)
      if reorder_strategy != ReorderStrategy.DUAL_CHUNK_SWAP:
        raise ValueError(
            "Engram with context_parallel_load_balance only supports the dual_chunk_swap reorder strategy, got"
            f" {reorder_strategy.value!r}."
        )
    hash_ids = self.ngram_hash_mapping(decoder_input_tokens, load_balanced_cp_size=load_balanced_cp_size)[self.layer_idx]
    return self.engram(normed_x, hash_ids, load_balanced_cp_size=load_balanced_cp_size)  # pyrefly: ignore[not-callable]


class DeepSeekDenseLayer(DeepSeekGenericLayer):
  """DeepSeek-style dense layer with Multi-Head Latent Attention."""

  def __init__(
      self,
      config: Config,
      model_mode: str,
      mesh: Mesh,
      rngs: nnx.Rngs,
      quant: Optional[quantizations.AqtQuantization] = None,
      layer_idx: int = -1,
  ) -> None:
    super().__init__(config, model_mode, mesh, rngs, quant, layer_idx)
    self.mlp = linears.MlpBlock(
        in_features=self.dummy_inputs_shape[-1],
        intermediate_dim=self.config.mlp_dim,
        activations=self.config.mlp_activations,
        intermediate_dropout_rate=self.config.dropout_rate,
        dtype=self.config.dtype,
        weight_dtype=self.config.weight_dtype,
        config=self.config,
        quant=quant,
        model_mode=model_mode,
        mesh=mesh,
        rngs=self.rngs,
    )

  def mlp_op(self, x, deterministic, *args, **kwargs):
    mlp = self.mlp(x, deterministic, intermediate_sharding=self.mlp_intermediate_sharding, out_sharding=self.out_sharding)
    return self.with_logical_constraint(mlp)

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
      decoder_input_tokens=None,
      cached_indexer_state=None,
      layer_idx=None,
  ):
    # Unpack inputs if it's a tuple (e.g. from a previous layer returning (hidden_states, kv_cache))
    if isinstance(inputs, tuple):
      inputs = inputs[0]
    x = self.with_logical_constraint(inputs)
    x = checkpoint_name(x, "decoder_layer_input")

    if self.is_engram_enabled:
      engram_output = self.engram_op(x, decoder_input_tokens, model_mode)
      x = x + engram_output

    hidden_states, intermediate_inputs, new_indexer_state = self._self_attention_with_norm_and_indexer_op(
        x,
        decoder_segment_ids,
        decoder_positions,
        deterministic,
        model_mode,
        previous_chunk,
        slot,
        cached_indexer_state=cached_indexer_state,
        layer_idx=layer_idx,
    )

    if self.is_mhc_enabled:
      layer_output, _ = self.mhc_mlp(
          self.post_attention_norm_op,
          self.mlp,
          x=intermediate_inputs,
          mhc_type=HyperConnectionType.MLP_DENSE,
          deterministic=deterministic,
      )
    else:
      mlp_lnx = self.mlp_op(hidden_states, deterministic)
      layer_output = mlp_lnx + intermediate_inputs
    layer_output = self.dropout_op(layer_output, deterministic=deterministic)

    return self.post_process(layer_output, None, None, kv_cache, new_indexer_state)


class DeepSeekMoELayer(DeepSeekGenericLayer):
  """DeepSeek-style MoE layer with Multi-Head Latent Attention.

  Supports dropless and dropping base on configs. Uses a bias in routing instead
  of load balancing loss.
  """

  def __init__(
      self,
      config: Config,
      model_mode: str,
      mesh: Mesh,
      rngs: nnx.Rngs,
      quant: Optional[quantizations.AqtQuantization] = None,
      layer_idx: int = -1,
  ) -> None:
    super().__init__(config, model_mode, mesh, rngs, quant, layer_idx)
    self.DeepSeekMoeBlock_0 = moe.RoutedAndSharedMoE(
        config=self.config,
        mesh=mesh,
        kernel_init=initializers.nd_dense_init(self.config.dense_init_scale, "fan_in", "truncated_normal"),
        kernel_axes=("embed", None),
        dtype=self.config.dtype,
        weight_dtype=self.config.weight_dtype,
        quant=quant,
        rngs=self.rngs,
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
      decoder_input_tokens=None,
      moe_qwag_weight_amax=None,
      cached_indexer_state=None,
      layer_idx=None,
  ):
    # Unpack inputs if it's a tuple (e.g. from a previous layer returning (hidden_states, kv_cache))
    if isinstance(inputs, tuple):
      inputs = inputs[0]

    # This code should only be traced during initialization when using
    # batch-split schedule. It is never run during model execution, since
    # `Decoder` directly calls `batch_split_schedule` during execution.
    # That is also why we can split/merge activations here as well as
    # in `Decoder`, since they will never be executed together.
    if self.config.use_batch_split_schedule:
      # The older version of batch-split that fully uses qwix quantization.
      if self.config.quantization and self.config.use_qwix_quantization and not self.config.use_manual_quantization:
        activation_pspec = jax.sharding.PartitionSpec(
            ("data", "fsdp", "fsdp_transpose", "expert", "context"),
            None,
            None,
        )
        inputs = jax.shard_map(
            functools.partial(
                deepseek_batchsplit_fp8.split,
                split_factor=self.config.batch_split_factor,
            ),
            mesh=self.mesh,
            in_specs=activation_pspec,
            out_specs=[activation_pspec] * self.config.batch_split_factor,
        )(inputs)
        dpos = deepseek_batchsplit_fp8.split(decoder_positions, self.config.batch_split_factor)
        dseg = deepseek_batchsplit_fp8.split(decoder_segment_ids, self.config.batch_split_factor)
        weights = deepseek_batchsplit_fp8.fetch_weights(
            nnx.to_pure_dict(nnx.state(self, (nnx.Param, moe.MoEBiasVar))), self.config.dtype
        )
        outputs = deepseek_batchsplit_fp8.batch_split_schedule(
            inputs,
            weights,
            dpos,
            dseg,
            model_mode=model_mode,
            mesh=self.mesh,
            quant=self.quant,
            cfg=self.config,
        )
        outputs = jax.shard_map(
            functools.partial(
                deepseek_batchsplit_fp8.merge,
                split_factor=self.config.batch_split_factor,
            ),
            mesh=self.mesh,
            in_specs=([activation_pspec] * self.config.batch_split_factor,),
            out_specs=activation_pspec,
        )(outputs)
        return self._format_layer_return(outputs, None, None)

      # bf16 and fp8 code path for pure-JAX batch-split.
      # fp8 code path supports both manual quantization and qwix
      # quantization.
      input_sharding = jax.typeof(inputs).sharding
      activation_pspec = jax.sharding.PartitionSpec(
          ("data", "fsdp", "expert"),
          None,
          None,
      )
      inputs = jax.reshard(inputs, jax.sharding.NamedSharding(self.mesh, activation_pspec))
      yarn_freqs = deepseek_batchsplit.initialize_yarn_freqs(
          decoder_positions,
          embedding_dims=self.config.qk_rope_head_dim,
          rope_theta=self.config.rope_max_timescale,
          max_position_embeddings=self.config.max_position_embeddings,
          original_max_position_embeddings=self.config.original_max_position_embeddings,
          beta_fast=self.config.beta_fast,
          beta_slow=self.config.beta_slow,
          rope_factor=self.config.rope_factor,
          mesh=self.mesh,
          activation_pspec=activation_pspec,
      )
      yarn_mask = deepseek_batchsplit.initialize_yarn_mask(self.config.qk_rope_head_dim)
      splash_kernel = deepseek_batchsplit.init_splash_kernel(self.config)
      inputs = jax.shard_map(
          functools.partial(
              deepseek_batchsplit.split,
              split_factor=self.config.batch_split_factor,
          ),
          mesh=self.mesh,
          in_specs=activation_pspec,
          out_specs=[activation_pspec] * self.config.batch_split_factor,
      )(inputs)
      yarn_freqs = deepseek_batchsplit.split_freqs(
          yarn_freqs, mesh=self.mesh, cfg=self.config, activation_pspec=activation_pspec
      )

      def extract_fn(x):
        if isinstance(x, nnx.variablelib.Variable):
          return maybe_shard_with_logical(
              x.value,
              x.sharding_names,
              self.mesh,
              shard_mode=self.config.shard_mode,
              rules=get_logical_axis_rules(),
          )
        return x

      weights = deepseek_batchsplit.fetch_weights(
          nnx.to_pure_dict(nnx.state(self, (nnx.Param, moe.MoEBiasVar)), extract_fn), self.config.dtype
      )
      weights = deepseek_batchsplit.gather_weights(weights, self.mesh)
      outputs, _ = deepseek_batchsplit.batch_split_schedule(
          inputs,
          weights,
          yarn_freqs,
          mesh=self.mesh,
          cfg=self.config,
          splash_kernel=splash_kernel,
          activation_pspec=activation_pspec,
          pairwise_swap_and_negate_mask=yarn_mask,
      )
      moe_inputs, routed_expert_out, shared_expert_out, selected_experts = outputs[1]
      outputs[1], _ = deepseek_batchsplit.unroute_ubatch_shard_mapped(
          moe_inputs,
          routed_expert_out,
          shared_expert_out,
          selected_experts,
          expert_axis_name="expert",
          use_gather_mosaic_kernel=False,
          target_length=self.config.max_target_length,
          mesh=self.mesh,
          activation_pspec=activation_pspec,
      )
      outputs = jax.shard_map(
          functools.partial(
              deepseek_batchsplit.merge,
              split_factor=self.config.batch_split_factor,
          ),
          mesh=self.mesh,
          in_specs=([activation_pspec] * self.config.batch_split_factor,),
          out_specs=activation_pspec,
      )(outputs)
      outputs = jax.reshard(outputs, input_sharding)
      return self._format_layer_return(outputs, None, None)

    x = self.with_logical_constraint(inputs)
    x = checkpoint_name(x, "decoder_layer_input")

    if self.is_engram_enabled:
      engram_output = self.engram_op(x, decoder_input_tokens, model_mode)
      x = x + engram_output

    hidden_states, intermediate_inputs, new_indexer_state = self._self_attention_with_norm_and_indexer_op(
        x,
        decoder_segment_ids,
        decoder_positions,
        deterministic,
        model_mode,
        previous_chunk,
        slot,
        cached_indexer_state=cached_indexer_state,
        layer_idx=layer_idx,
    )

    token_mask = moe.routing_token_mask(self.config, decoder_segment_ids, model_mode)
    if self.is_mhc_enabled:
      layer_output, metadata = self.mhc_mlp(
          self.post_attention_norm_op,
          self.DeepSeekMoeBlock_0,
          x=intermediate_inputs,
          mhc_type=HyperConnectionType.MLP_MOE,
          input_ids=decoder_input_tokens,
          token_mask=token_mask,
      )
      load_balance_loss = metadata["load_balance_loss"]
      moe_bias_updates = metadata["moe_bias_updates"]
    else:
      mlp_lnx, load_balance_loss, moe_bias_updates = self.mlp_op(
          hidden_states,
          deterministic,
          input_ids=decoder_input_tokens,
          token_mask=token_mask,
          moe_qwag_weight_amax=moe_qwag_weight_amax,
      )
      layer_output = mlp_lnx + intermediate_inputs
    layer_output = self.dropout_op(layer_output, deterministic=deterministic)

    return self.post_process(layer_output, load_balance_loss, moe_bias_updates, kv_cache, new_indexer_state)

  def mlp_op(self, x, deterministic, *args, moe_qwag_weight_amax=None, **kwargs):
    mlp_lnx, load_balance_loss, moe_bias_updates = self.DeepSeekMoeBlock_0(
        x,
        intermediate_sharding=self.mlp_intermediate_sharding,
        out_sharding=self.out_sharding,
        input_ids=kwargs.get("input_ids"),
        token_mask=kwargs.get("token_mask"),
        moe_qwag_weight_amax=moe_qwag_weight_amax,
    )
    return self.with_logical_constraint(mlp_lnx), load_balance_loss, moe_bias_updates
