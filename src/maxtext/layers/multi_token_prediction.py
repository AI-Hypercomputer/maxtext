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

"""JAX implementation of the Multi Token Prediction https://arxiv.org/pdf/2412.19437"""

# pylint: disable=no-name-in-module

from typing import Type

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common.common_types import Config, DecoderBlockType, get_quant, get_weight_dtype, MODEL_MODE_TRAIN, ShardMode
from maxtext.layers import mhc
from maxtext.layers import moe
from maxtext.layers.linears import DenseGeneral
from maxtext.layers.nnx_decoders import NNXDecoderLayer
from maxtext.layers.normalizations import Qwen3NextRMSNorm, RMSNorm
from maxtext.models import deepseek4
from maxtext.models import deepseek_batchsplit
from maxtext.models import qwen3
from maxtext.models import qwen3_5
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from maxtext.utils.globals import EPS


def _is_deepseek4(config: Config) -> bool:
  """Returns True when the model uses the DeepSeek-V4 decoder block.

  `decoder_block` may hold either the `DecoderBlockType` enum or its raw string value
  depending on how the config was constructed, so both are accepted.
  """
  return config.decoder_block in (DecoderBlockType.DEEPSEEK4, DecoderBlockType.DEEPSEEK4.value)


def _is_qwen3_next_or_5(config: Config) -> bool:
  """Returns True when the model uses the Qwen3-Next or Qwen3.5 decoder block."""
  return config.decoder_block in (
      DecoderBlockType.QWEN3_NEXT,
      DecoderBlockType.QWEN3_NEXT.value,
      DecoderBlockType.QWEN3_5,
      DecoderBlockType.QWEN3_5.value,
  )


# Custom Variable types for MTP intermediate outputs
# These will be automatically converted to Linen mutable collections by ToLinen wrapper
# The class names become collection names directly (no case conversion)
class mtp_losses(nnx.Intermediate):  # pylint: disable=invalid-name
  """Variable type for storing MTP loss components -> 'mtp_losses' collection."""


class mtp_acceptance(nnx.Intermediate):  # pylint: disable=invalid-name
  """Variable type for storing MTP acceptance predictions -> 'mtp_acceptance' collection."""


def _shift_left_one_cp_aware(x: jnp.ndarray, axis_name: str = "context") -> jnp.ndarray:
  """Left-shift x by 1 along axis=1, pulling the next token across CP ranks.

  Standard ``jnp.roll(x, -1, axis=1)`` only rolls WITHIN a local shard. Under
  context parallelism the sequence is split across the ``axis_name`` mesh
  axis, so the last token of rank r should receive the first token of rank
  r+1. We use ``jax.lax.ppermute`` to fetch that token and stitch it in.

  Rank cp_size - 1 has no successor; its last position receives 0 (matching
  the no-CP semantics where position T-1 is always masked out).

  Falls back to a plain local roll when ``axis_name`` is not in scope (no
  shard_map / no CP) or when CP size is 1.

  Args:
    x: Input array with sequence dim at axis=1.
    axis_name: Mesh axis along which the sequence is sharded.

  Returns:
    Array shaped like x, left-shifted by 1 across CP boundaries.
  """
  # jnp.roll cannot slice an explicitly sharded sequence axis, so shift a copy
  # gathered along it and restore the original sharding.
  x_sharding = jax.typeof(x).sharding
  spec = x_sharding.spec.partitions
  if len(spec) > 1 and spec[1] is not None:
    gathered = jax.sharding.NamedSharding(x_sharding.mesh, jax.sharding.PartitionSpec(spec[0], None, *spec[2:]))
    return jax.reshard(_shift_left_one_cp_aware(jax.reshard(x, gathered), axis_name), x_sharding)

  local_rolled = jnp.roll(x, -1, axis=1)

  # Mask for the last position along axis=1 (avoids .at[...].set() scatter).
  last_mask = jnp.arange(local_rolled.shape[1]) == local_rolled.shape[1] - 1
  last_mask = last_mask.reshape((1, -1) + (1,) * (local_rolled.ndim - 2))
  local_rolled = jnp.where(last_mask, 0, local_rolled)

  try:
    cp_size = jax.lax.axis_size(axis_name)
  except NameError:
    return local_rolled
  if cp_size == 1:
    return local_rolled

  cp_rank = jax.lax.axis_index(axis_name)
  first_token = jax.lax.dynamic_slice_in_dim(x, 0, 1, axis=1)
  # Backward ring: rank r sends first_token to rank r-1.
  perm = [(r, (r - 1) % cp_size) for r in range(cp_size)]
  next_first = jax.lax.ppermute(first_token, axis_name=axis_name, perm=perm)
  next_first = jnp.where(cp_rank == cp_size - 1, jnp.zeros_like(next_first), next_first)
  return jnp.where(last_mask, next_first, local_rolled)


def roll_and_mask(x: jnp.ndarray, shift: int = -1) -> jnp.ndarray:
  """Performs a leftward roll on sequence axis and masks invalid positions.

  When ``shift=-1``, the roll is CP-aware: it pulls the next token across
  CP rank boundaries via ``_shift_left_one_cp_aware`` rather than wrapping
  locally.

  Args:
    x: Input array of shape [batch, seq_len, ...].
    shift: Number of positions to shift left.

  Returns:
    Rolled array with masked positions set to zero.
  """
  if shift == 0:
    return x
  if shift == -1:
    return _shift_left_one_cp_aware(x)
  return jnp.roll(x, shift, axis=1).at[:, shift:, ...].set(0)


def roll_and_mask_by_segment(x: jnp.ndarray, segment_ids: jnp.ndarray | None, shift: int = -1) -> jnp.ndarray:
  """Rolls sequence left within document boundaries defined by segment_ids.

  For each position, if the next position belongs to a different segment (or
  is the last position), the rolled value is zeroed out instead of wrapping
  around from the next document.

  When ``segment_ids`` is None, this behaves like ``roll_and_mask``, only
  zeroing the last position.

  Args:
    x: Input array of shape [batch, seq_len, ...].
    segment_ids: Integer segment IDs of shape [batch, seq_len], or None.
      Same segment ID = same document. 0 = padding/EOD.
      If None, falls back to simple roll_and_mask behavior.
    shift: Number of positions to shift left (must be -1).

  Returns:
    Rolled array with cross-boundary and tail positions zeroed.
  """
  assert shift == -1, f"roll_and_mask_by_segment only supports shift=-1, got {shift}"

  if segment_ids is None:
    return roll_and_mask(x, shift)

  rolled = _shift_left_one_cp_aware(x)

  seg_current = segment_ids
  seg_next = _shift_left_one_cp_aware(segment_ids)

  # A position is a boundary if:
  #   1. current segment != next segment (document boundary), OR
  #   2. current segment == 0 (padding/EOD position)
  is_boundary = (seg_current != seg_next) | (seg_current == 0)

  mask = is_boundary[(...,) + (None,) * (x.ndim - 2)]

  return jnp.where(mask, 0, rolled)


class MultiTokenPredictionLayer(nnx.Module):
  """Multi-Token Prediction layer: normalize, concatenate, project, and transform.

  Implements: h_next = TransformerLayer(W_p(concat(RMSNorm(h_prev),
  RMSNorm(e_target))))
  """

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      layer_number: int,
      transformer_layer_module: Type[NNXDecoderLayer],
      model_mode: str = MODEL_MODE_TRAIN,
      quant=None,
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.layer_number = layer_number
    self.transformer_layer_module = transformer_layer_module
    self.rngs = rngs
    cfg = self.config

    norm_fn = Qwen3NextRMSNorm if _is_qwen3_next_or_5(cfg) else RMSNorm
    block_size = getattr(cfg, "weight_block_size", None)
    self.embedding_norm = norm_fn(
        num_features=cfg.emb_dim,
        epsilon=cfg.normalization_layer_epsilon,
        dtype=cfg.dtype,
        weight_dtype=get_weight_dtype(cfg, "norm"),
        shard_mode=cfg.shard_mode,
        kernel_axes=("norm",),
        rngs=rngs,
    )
    self.hidden_state_norm = norm_fn(
        num_features=cfg.emb_dim,
        epsilon=cfg.normalization_layer_epsilon,
        dtype=cfg.dtype,
        weight_dtype=get_weight_dtype(cfg, "norm"),
        shard_mode=cfg.shard_mode,
        kernel_axes=("norm",),
        rngs=rngs,
    )
    self.projection_layer = DenseGeneral(
        in_features_shape=2 * cfg.emb_dim,
        out_features_shape=cfg.emb_dim,
        dtype=cfg.dtype,
        weight_dtype=get_weight_dtype(cfg, "mtp_projection"),
        use_bias=False,
        shard_mode=cfg.shard_mode,
        matmul_precision=cfg.matmul_precision,
        kernel_axes=("embed", None),
        quant=get_quant(cfg, "mtp_projection", quant),
        block_size=block_size,
        rngs=rngs,
    )
    # Use MODEL_MODE_TRAIN for initialization by default; runtime model_mode is passed dynamically.
    self.is_mhc = _is_deepseek4(cfg) and cfg.mhc_expansion_rate > 1
    if _is_deepseek4(cfg):
      # `Decoder.get_decoder_layers()` returns `DeepSeek4ScannableBlock` when
      # `scan_layers=True`, which bundles one HCA and one CSA layer. An MTP module is a
      # single standard layer, so build `DeepSeek4DecoderLayer` directly rather than
      # using the passed-in blueprint. `compress_ratio=0` selects sliding-window
      # attention and `is_hash_routing=False` keeps it out of the hash-routed prefix,
      # matching the reference MTP block. `layer_idx` places this layer after the main
      # trunk, as the reference does with `MTPBlock(args.n_layers + layer_id)`.
      self.transformer_layer = deepseek4.DeepSeek4DecoderLayer(
          config=cfg,
          mesh=mesh,
          model_mode=model_mode,
          rngs=rngs,
          layer_idx=cfg.base_num_decoder_layers + layer_number - 1,
          compress_ratio=0,
          is_hash_routing=False,
      )
    elif _is_qwen3_next_or_5(cfg):
      # `Decoder.get_decoder_layers()` returns `Qwen3_5ScannableBlock` / `Qwen3NextScannableBlock`
      # when `scan_layers=True`. An MTP module is always a single full-attention MoE decoder layer
      # placed immediately after the trunk layers (`base_num_decoder_layers + layer_number - 1`).
      if cfg.decoder_block in (DecoderBlockType.QWEN3_5, DecoderBlockType.QWEN3_5.value):
        layer_cls = qwen3_5.Qwen3_5DecoderLayer
      else:
        layer_cls = qwen3.Qwen3NextDecoderLayer
      self.transformer_layer = layer_cls(
          config=cfg,
          mesh=mesh,
          model_mode=model_mode,
          layer_idx=cfg.base_num_decoder_layers + layer_number - 1,
          rngs=rngs,
          quant=quant,
          is_full_attention_layer=True,
      )
    else:
      self.transformer_layer = transformer_layer_module(
          config=cfg,
          mesh=mesh,
          model_mode=model_mode,
          rngs=rngs,
      )

    if self.is_mhc:
      # Collapses this module's `[batch, seq, mhc_expansion_rate, emb]` output down to
      # `[batch, seq, emb]` for the logits head. The main decoder's `hc_head` is not
      # reused: each MTP depth is a separate sublayer with its own learned collapse,
      # mirroring the reference implementation.
      self.hc_head = mhc.DeepSeek4HyperHead(
          config=cfg,
          mesh=mesh,
          rngs=rngs,
      )

    self.final_norm = norm_fn(
        num_features=cfg.emb_dim,
        epsilon=cfg.normalization_layer_epsilon,
        dtype=cfg.dtype,
        weight_dtype=get_weight_dtype(cfg, "norm"),
        shard_mode=cfg.shard_mode,
        kernel_axes=("norm",),
        rngs=rngs,
    )

  @property
  def embedding_norm(self):
    return getattr(self, f"mtp_{self.layer_number}_embedding_norm")

  @embedding_norm.setter
  def embedding_norm(self, module):
    setattr(self, f"mtp_{self.layer_number}_embedding_norm", module)

  @property
  def hidden_state_norm(self):
    return getattr(self, f"mtp_{self.layer_number}_hidden_state_norm")

  @hidden_state_norm.setter
  def hidden_state_norm(self, module):
    setattr(self, f"mtp_{self.layer_number}_hidden_state_norm", module)

  @property
  def projection_layer(self):
    return getattr(self, f"mtp_{self.layer_number}_projection")

  @projection_layer.setter
  def projection_layer(self, module):
    setattr(self, f"mtp_{self.layer_number}_projection", module)

  @property
  def transformer_layer(self):
    return getattr(self, f"mtp_{self.layer_number}_transformer_layer")

  @transformer_layer.setter
  def transformer_layer(self, module):
    setattr(self, f"mtp_{self.layer_number}_transformer_layer", module)

  @property
  def final_norm(self):
    return getattr(self, f"mtp_{self.layer_number}_final_norm")

  @final_norm.setter
  def final_norm(self, module):
    setattr(self, f"mtp_{self.layer_number}_final_norm", module)

  def __call__(
      self,
      prev_hidden_state: jnp.ndarray,
      target_token_embedding: jnp.ndarray,
      *,
      position_ids: jnp.ndarray,
      decoder_segment_ids: None | jnp.ndarray,
      deterministic: bool,
      model_mode: str = MODEL_MODE_TRAIN,
      kv_cache=None,
      attention_metadata=None,
      return_kv_cache: bool = False,
  ) -> jnp.ndarray | tuple[jnp.ndarray, object]:
    """Applies MTP combination, projection, and transformer processing.

    Args:
        prev_hidden_state: Shape [batch, seq_len, hidden_size].
        target_token_embedding: Embedding for token t+k. Shape [batch, seq_len,
          embed_dim].
        position_ids: Shape [batch, seq_len].
        decoder_segment_ids: Shape [batch, seq_len] or None.
        deterministic: Whether to disable dropout.
        model_mode: Operational mode (train, eval, decode).
        kv_cache: Optional KV cache passed to the inner transformer layer.
        attention_metadata: Optional vLLM attention metadata passed to the inner transformer layer.
        return_kv_cache: If True and the inner layer returns `(hidden_states, kv_cache)`, returns the full tuple.

    Returns:
        Processed hidden state (or `(hidden_state, kv_cache)` when `return_kv_cache=True`).
        Shape [batch, seq_len, hidden_size].
    """
    target_token_embedding = sharding.maybe_shard_with_logical(
        target_token_embedding,
        ("activation_batch", "activation_length", "activation_embed"),
        self.mesh,
        self.config.shard_mode,
        sharding.get_logical_axis_rules(),
    )

    embedding_norm = self.embedding_norm(target_token_embedding)
    hidden_state_norm = self.hidden_state_norm(prev_hidden_state)

    if self.is_mhc:
      # `prev_hidden_state` arrives as `[batch, seq, mhc_expansion_rate, emb]` because the
      # decoder no longer collapses its mHC streams. The target embedding is `[batch, seq,
      # emb]`, so broadcast it across the stream axis to make the two concatenable.
      mhc_expand, _ = mhc.get_functions(self.config.mhc_expansion_rate)
      embedding_norm = mhc_expand(embedding_norm)

    if self.config.shard_mode == ShardMode.EXPLICIT:
      # Ensure that the embedding norm has the same sharding as the hidden state
      # norm.
      hidden_state_pspec = jax.sharding.NamedSharding(self.mesh, jax.typeof(hidden_state_norm).sharding.spec)
      embedding_norm = jax.reshard(embedding_norm, hidden_state_pspec)

    concatenated_features = jnp.concatenate([embedding_norm, hidden_state_norm], axis=-1)
    projected_features = self.projection_layer(concatenated_features)

    if self.config.decoder_block == DecoderBlockType.DEEPSEEK and self.config.use_batch_split_schedule:

      def extract_fn(x):
        if isinstance(x, nnx.variablelib.Variable):
          return sharding.maybe_shard_with_logical(
              x.value,
              x.sharding_names,
              self.mesh,
              shard_mode=self.config.shard_mode,
              rules=sharding.get_logical_axis_rules(),
          )
        return x

      output = deepseek_batchsplit.batch_split_layer(
          inputs=projected_features,
          positions=position_ids,
          params=nnx.to_pure_dict(nnx.state(self, (nnx.Param, moe.MoEBiasVar)), extract_fn)[
              f"mtp_{self.layer_number}_transformer_layer"
          ],
          mesh=self.mesh,
          cfg=self.config,
      )
    elif kv_cache is not None or attention_metadata is not None:
      output = self.transformer_layer(
          inputs=projected_features,
          decoder_segment_ids=decoder_segment_ids,
          decoder_positions=position_ids,
          deterministic=deterministic,
          model_mode=model_mode,
          kv_cache=kv_cache,
          attention_metadata=attention_metadata,
      )
    else:
      output = self.transformer_layer(
          inputs=projected_features,
          decoder_segment_ids=decoder_segment_ids,
          decoder_positions=position_ids,
          deterministic=deterministic,
          model_mode=model_mode,
      )

    if return_kv_cache:
      return output if isinstance(output, tuple) else (output, None)
    return output[0] if isinstance(output, tuple) else output


def _cross_entropy_with_integer_labels(logits: jnp.ndarray, labels: jnp.ndarray) -> jnp.ndarray:
  """Memory-efficient cross entropy loss from integer target labels.

  Avoids materializing a dense 3D [batch, seq_len, vocab_size] one-hot target
  tensor in HBM, significantly reducing memory consumption during MTP training.

  Args:
    logits: Unscaled logit tensor of shape [..., vocab_size].
    labels: Integer target label IDs of shape [...].

  Returns:
    Cross-entropy loss tensor of shape [...].
  """
  log_sum_exp = jax.scipy.special.logsumexp(logits, axis=-1, keepdims=True)
  target_logits = jnp.take_along_axis(logits, labels[..., None], axis=-1)
  return jnp.squeeze(log_sum_exp - target_logits, axis=-1)


class MultiTokenPredictionBlock(nnx.Module):
  """Orchestrates DeepSeek Multi-Token Prediction (MTP) over K future positions.

  Architecture:
    For each prediction depth k in [1, K]:
      1. Dual Input Norm & Projection:
           h_in_k = W_p [ RMSNorm(h_{k-1}) ; RMSNorm(emb(x_{t+k})) ]
      2. Transformer Layer (MLA + MoE):
           h_k = TransformerLayer_k(h_in_k)
      3. Dedicated Final Norm & Shared Output Head:
           h_normed_k = mtp_k_final_norm(h_k)   # Dedicated MTP RMSNorm
           logits_k   = lm_head(h_normed_k)     # Shared with main model
      4. Loss Computation:
           loss_k = CrossEntropy(logits_k, target=x_{t+k+1})

  Dataflow:
    Main Backbone ──► h_0
                       │
    x_{t+1} ──► emb ───┴──► [MTP Layer 1] ──► h_1 (unnormalized)
                                                │
                         ┌──────────────────────┴────────────────┐
                         ▼                                       ▼
                 mtp_1_final_norm                      To Layer 2 (if K > 1)
                         │
                         ▼
            lm_head (normalize_y=False)
                         │
                         ▼
                     MTP Logits ──► Loss_1

  Norm Decoupling:
    DeepSeek-V3 ties the projection head (shared_head.head == lm_head),
    but keeps the final normalization separate (shared_head.norm != model.norm).
    Passing normalize_y=False to apply_output_head prevents double-normalizing
    with the main model's decoder_norm.
    Reference: NVIDIA Megatron-LM multi_token_prediction.py:
    https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/multi_token_prediction.py

  Attributes:
    config: Model hyperparameters.
    mesh: Device mesh for tensor and activation sharding.
    decoder: Decoder instance providing shared embedding and apply_output_head.
    mtp_layer_{k}: MultiTokenPredictionLayer dynamically assigned for each depth
      k in [1, mtp_num_layers], predicting token position t + k + 1.
  """

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      transformer_layer_module: Type[NNXDecoderLayer] | None,
      decoder: nnx.Module | None,
      rngs: nnx.Rngs,
      *,
      model_mode: str | None = None,
      quant=None,
  ):
    self.config = config
    self.mesh = mesh
    self.transformer_layer_module = transformer_layer_module
    self.decoder = decoder
    self.rngs = rngs if rngs is not None else nnx.Rngs(0)
    resolved_model_mode = model_mode if model_mode is not None else getattr(decoder, "model_mode", MODEL_MODE_TRAIN)
    resolved_quant = quant if quant is not None else getattr(decoder, "quant", None)

    # 1-indexed to match paper convention.
    for k in range(1, config.mtp_num_layers + 1):
      layer = MultiTokenPredictionLayer(
          config=config,
          mesh=mesh,
          layer_number=k,
          transformer_layer_module=transformer_layer_module,
          model_mode=resolved_model_mode,
          quant=resolved_quant,
          rngs=self.rngs.fork(),
      )
      setattr(self, f"mtp_layer_{k}", layer)

  def __call__(
      self,
      shared_embedding,
      main_hidden_state,
      input_ids,
      target_ids,
      target_mask,
      *,
      position_ids,
      decoder_segment_ids,
      model_mode,
      deterministic,
      main_token_embeddings=None,
  ) -> dict:
    """Runs the MTP layers and sows their losses.

    Args:
      shared_embedding: Shared token embedding, used for the MTP input embeddings and the output head.
      main_hidden_state: Final hidden state of the main decoder: pre-norm by default, or the
        `decoder_norm` output when `mtp_norm_main_hidden_state` is enabled (as in Megatron-LM,
        where `final_layernorm` precedes the MTP `hnorm`).
      input_ids: Main decoder input tokens.
      target_ids: Main decoder target tokens.
      target_mask: Main decoder target mask or packed segment ids.
      position_ids: Main decoder positions.
      decoder_segment_ids: Main decoder segment ids.
      model_mode: Operational mode.
      deterministic: Whether dropout is disabled.
      main_token_embeddings: Token embeddings of ``input_ids`` from the main decoder (mtp_reuse_input_embedding).
    """
    cfg = self.config
    cp_size = self.mesh.shape.get(cfg.context_sharding, 1) if self.mesh is not None else 1

    # Under packing, target_mask carries segment IDs (1, 2, ...) rather
    # than a 0/1 loss mask. Normalize to 0/1 so downstream
    # ``mtp_xent * target_mask`` scales loss correctly.
    # When mtp_num_layers=0 and quantize_model traces the MTP block,
    # decoder_target_tokens / decoder_target_mask may be None (the
    # quantization path skips dummy targets when MTP is disabled).
    if target_mask is None:
      target_mask = jnp.ones_like(input_ids, dtype=jnp.int32)
    else:
      target_mask = jnp.asarray(target_mask)
      target_mask = (target_mask != 0).astype(jnp.int32)

    # Same guard: target_ids may be None during mtp_num_layers=0 quantization.
    if target_ids is None:
      target_ids = jnp.ones_like(input_ids, dtype=jnp.int32)

    # CP load_balance shuffles token order via DUAL_CHUNK_SWAP, which breaks
    # the ppermute-based neighbor fetch in _shift_left_one_cp_aware.
    if max_utils.reordered_cp_size(cfg, self.mesh) > 1:
      raise ValueError(
          "MTP does not support context_parallel_load_balance. "
          "DUAL_CHUNK_SWAP reorder breaks the ppermute-based neighbor "
          "fetch in _shift_left_one_cp_aware."
      )

    # Segment tracking alignment: with mtp_num_layers > 1, rolled_segment_ids
    # drifts one position behind target_ids each iteration, breaking boundary
    # detection for layers k >= 2. Reject until multi-layer tracking is fixed.
    if cp_size > 1 and cfg.packing and cfg.mtp_num_layers > 1:
      raise ValueError(
          "MTP with CP and packing only supports mtp_num_layers=1. "
          "Multi-layer segment tracking alignment is not yet implemented."
      )

    stop_grad = bool(getattr(cfg, "mtp_stop_gradient_to_backbone", False))
    mtp_hidden_state = jax.lax.stop_gradient(main_hidden_state) if stop_grad else main_hidden_state

    # Rolling variables move prediction window one token to the right per iteration.
    rolled_input_ids = input_ids
    rolled_target_ids = target_ids
    # Packed datasets use positive integer segment IDs (1, 2, ...) in
    # targets_segmentation. MTP consumes this value as a loss/metric mask, so
    # normalize it to binary validity before rolling
    rolled_target_mask = target_mask != 0
    rolled_position_id = position_ids
    # Track segment boundaries for segment-aware rolling.
    # decoder_segment_ids itself is NOT rolled when passed to each MTP layer --
    # the hidden state maintains original doc identity through properly masked
    # self-attention. Only the rolling variables need segment-aware shift to
    # avoid cross-document target leakage.
    rolled_segment_ids = decoder_segment_ids

    mtp_losses_list = []
    mtp_weights_list = []
    mtp_preds_list = []
    mtp_masks_list = []

    # Token embeddings of rolled_input_ids, when shifted from the main decoder's embeddings.
    rolled_token_embeddings = main_token_embeddings
    if main_token_embeddings is not None:
      # Rolled-in positions hold token id 0, so they take the embedding of token 0.
      token_zero_embedding = shared_embedding.embed_single_token(0)
      not_filled = jnp.ones(input_ids.shape, dtype=jnp.int32)
      batch_split_on = getattr(cfg, "enable_batch_split", False)
      if cfg.shard_mode == ShardMode.EXPLICIT:
        # Slicing row 0 retains `embed_vocab` sharding (often sharded over batch/FSDP axes);
        # reshard to `rolled_token_embeddings`'s trailing axis so `jnp.where` broadcast below
        # does not collide with the token-sharded `is_filled` mask. Outside batch split this
        # only reshards when the layouts differ, leaving already-compatible programs unchanged.
        emb_sharding = getattr(jax.typeof(rolled_token_embeddings), "sharding", None)
        zero_sharding = getattr(jax.typeof(token_zero_embedding), "sharding", None)
        if isinstance(emb_sharding, jax.sharding.NamedSharding) and isinstance(zero_sharding, jax.sharding.NamedSharding):
          emb_spec = emb_sharding.spec
          emb_axis = emb_spec[2] if len(emb_spec) > 2 else None
          zero_spec = tuple(zero_sharding.spec) or (None,)
          if batch_split_on or zero_spec != (emb_axis,):
            token_zero_embedding = jax.reshard(
                token_zero_embedding,
                jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(emb_axis)),
            )
        if batch_split_on:
          not_filled = jnp.ones_like(input_ids, dtype=jnp.int32)

    for k in range(1, cfg.mtp_num_layers + 1):
      if main_token_embeddings is not None:
        # roll_and_mask_by_segment zero-fills the positions whose token id it replaces with 0.
        is_filled = roll_and_mask_by_segment(not_filled, rolled_segment_ids) == 0
        rolled_token_embeddings = jnp.where(
            is_filled[..., None],
            token_zero_embedding,
            roll_and_mask_by_segment(rolled_token_embeddings, rolled_segment_ids),
        )
      rolled_input_ids = roll_and_mask_by_segment(rolled_input_ids, rolled_segment_ids)
      rolled_target_ids = roll_and_mask_by_segment(rolled_target_ids, rolled_segment_ids)
      rolled_target_mask = roll_and_mask_by_segment(rolled_target_mask, rolled_segment_ids)
      rolled_position_id = roll_and_mask_by_segment(rolled_position_id, rolled_segment_ids)
      # Roll segment_ids itself for the next iteration (using plain roll).
      if rolled_segment_ids is not None:
        rolled_segment_ids = roll_and_mask(rolled_segment_ids)

      embedding_kwargs = {} if main_token_embeddings is None else {"decoder_input_embeddings": rolled_token_embeddings}
      target_token_embedding = self.decoder._apply_embedding(
          shared_embedding,
          rolled_input_ids,
          rolled_position_id,
          deterministic,
          model_mode=self.decoder.model_mode,
          **embedding_kwargs,
      )
      if stop_grad:
        target_token_embedding = jax.lax.stop_gradient(target_token_embedding)

      mtp_layer = getattr(self, f"mtp_layer_{k}")
      mtp_hidden_state = mtp_layer(
          prev_hidden_state=mtp_hidden_state,
          target_token_embedding=target_token_embedding,
          position_ids=position_ids,
          decoder_segment_ids=decoder_segment_ids,
          deterministic=deterministic,
          model_mode=self.decoder.model_mode,
      )

      # Collapse the parallel mHC streams before the head. `mtp_hidden_state` itself stays
      # in its expanded, unnormalized form so the next MTP depth receives the full state,
      # exactly as the main decoder hands it over.
      mtp_hidden_state_to_head = mtp_hidden_state
      if mtp_layer.is_mhc:
        mtp_hidden_state_to_head = mtp_layer.hc_head(mtp_hidden_state)

      # Apply separate normalization to the MTP hidden state before projecting to logits.
      normed_mtp_hidden_state = mtp_layer.final_norm(mtp_hidden_state_to_head)
      normed_mtp_hidden_state = sharding.maybe_shard_with_logical(
          normed_mtp_hidden_state,
          ("activation_batch", "activation_length", "activation_embed"),
          self.mesh,
          cfg.shard_mode,
          sharding.get_logical_axis_rules(),
      )

      # `reduce_mhc=False` because the collapse already happened above with this layer's own
      # `hc_head`; `normalize_y=False` because `final_norm` already ran.
      mtp_logits = self.decoder.apply_output_head(
          shared_embedding,
          normed_mtp_hidden_state,
          deterministic,
          model_mode,
          normalize_y=False,
          reduce_mhc=False,
          stop_gradient_weights=stop_grad,
      )

      vocab_parallel = cfg.lm_head_fsdp_as_vocab_tp and model_mode == MODEL_MODE_TRAIN
      logits_logical_axes = sharding.lm_head_logical_axes(vocab_parallel)[2]
      mtp_logits = sharding.maybe_shard_with_logical(
          mtp_logits,
          logits_logical_axes,
          self.mesh,
          cfg.shard_mode,
          debug_sharding=cfg.debug_sharding,
      )

      if vocab_parallel:
        one_hot_targets = sharding.vocab_parallel_one_hot(
            rolled_target_ids,
            cfg.vocab_size,
            self.mesh,
            logits_logical_axes,
            cfg.shard_mode,
        )
        mtp_xent, _ = max_utils.cross_entropy_with_logits(
            mtp_logits,
            one_hot_targets,
            z_loss=0.0,
            residual_dtype=jnp.dtype(cfg.dtype) if cfg.ce_bf16_logits_residual else None,
        )
      else:
        mtp_xent = _cross_entropy_with_integer_labels(mtp_logits, rolled_target_ids)
      mtp_xent = sharding.maybe_shard_with_logical(
          mtp_xent,
          ("activation_embed_and_logits_batch", "activation_length"),
          self.mesh,
          cfg.shard_mode,
          debug_sharding=cfg.debug_sharding,
      )
      mtp_xent_masked = mtp_xent * rolled_target_mask

      if model_mode == MODEL_MODE_TRAIN:
        mtp_losses_list.append(jnp.sum(mtp_xent_masked))
        mtp_weights_list.append(jnp.sum(rolled_target_mask).astype(jnp.float32))

      if cfg.mtp_eval_target_module == k:
        # Float32 to avoid gradient errors; converted back to int32 in acceptance calculation.
        mtp_preds = sharding.maybe_shard_with_logical(
            jnp.argmax(mtp_logits, axis=-1).astype(jnp.float32),
            ("activation_embed_and_logits_batch", "activation_length"),
            self.mesh,
            cfg.shard_mode,
            debug_sharding=cfg.debug_sharding,
        )
        mtp_preds_list.append(mtp_preds)
        mtp_masks_list.append(rolled_target_mask)

    if mtp_losses_list:
      # Not part of checkpoints, don't declare in __init__
      self.losses = mtp_losses(jnp.stack(mtp_losses_list))
      self.weights = mtp_losses(jnp.stack(mtp_weights_list))
    if mtp_preds_list:
      # Not part of checkpoints, don't declare in __init__
      self.mtp_preds = mtp_acceptance(jnp.stack(mtp_preds_list))
      self.mtp_mask = mtp_acceptance(jnp.stack(mtp_masks_list))

    return {}


def calculate_mtp_loss(intermediate_outputs, config):
  """Calculates Multi-Token Prediction loss from intermediate outputs."""
  mtp_losses_data = maxtext_utils.get_nested_value(
      intermediate_outputs, ("mtp_losses", "mtp_block", "losses"), default=None
  )
  mtp_weights_data = maxtext_utils.get_nested_value(
      intermediate_outputs, ("mtp_losses", "mtp_block", "weights"), default=None
  )

  if mtp_losses_data is None:
    return 0.0

  # Handle both tuple (Linen sow) and array (NNX Variable) formats.
  if isinstance(mtp_losses_data, (tuple, list)):
    if not mtp_losses_data:
      return 0.0
    mtp_losses_array = jnp.array(mtp_losses_data)
    mtp_weights_array = jnp.array(mtp_weights_data)
  else:
    if mtp_losses_data.size == 0:
      return 0.0
    mtp_losses_array = mtp_losses_data
    mtp_weights_array = mtp_weights_data

  avg_mtp_loss = jnp.sum(mtp_losses_array) / (jnp.sum(mtp_weights_array) + EPS)
  return avg_mtp_loss * config.mtp_loss_scaling_factor


def calculate_mtp_acceptance_rate(intermediate_outputs, config):
  """Calculates MTP acceptance rate from intermediate outputs."""
  sown_data = maxtext_utils.get_nested_value(intermediate_outputs, ("mtp_acceptance", "mtp_block"), {})

  # Handle both tuple (Linen sow) and array (NNX Variable) formats.
  mtp_preds_raw = maxtext_utils.get_nested_value(sown_data, ("mtp_preds",), None)
  valid_mask_raw = maxtext_utils.get_nested_value(sown_data, ("mtp_mask",), None)

  mtp_preds = mtp_preds_raw[0] if isinstance(mtp_preds_raw, (tuple, list)) and mtp_preds_raw else mtp_preds_raw
  valid_mask = valid_mask_raw[0] if isinstance(valid_mask_raw, (tuple, list)) and valid_mask_raw else valid_mask_raw

  # Only populated during eval for the target MTP module.
  if mtp_preds is None or valid_mask is None:
    return 0.0

  mtp_preds = mtp_preds.astype(jnp.int32)
  main_model_preds = jnp.argmax(intermediate_outputs["logits"], axis=-1)

  # Align main model predictions with MTP head target by rolling k steps.
  rolled_main_preds = main_model_preds
  for _ in range(config.mtp_eval_target_module):
    rolled_main_preds = roll_and_mask(rolled_main_preds)

  if config.shard_mode in (ShardMode.EXPLICIT, ShardMode.EXPLICIT.value):
    valid_sharding = getattr(jax.typeof(valid_mask), "sharding", None)
    if isinstance(valid_sharding, jax.sharding.NamedSharding) and valid_mask.ndim >= rolled_main_preds.ndim:
      spec = tuple(valid_sharding.spec) + (None,) * (valid_mask.ndim - len(valid_sharding.spec))
      pred_sharding = jax.sharding.NamedSharding(
          valid_sharding.mesh, jax.sharding.PartitionSpec(*spec[-rolled_main_preds.ndim :])
      )
      rolled_main_preds = jax.reshard(rolled_main_preds, pred_sharding)
      mtp_preds = jax.reshard(mtp_preds, valid_sharding)

  correct_predictions = jnp.sum((mtp_preds == rolled_main_preds) * valid_mask)
  total_valid_tokens = jnp.sum(valid_mask)

  return (correct_predictions / (total_valid_tokens + EPS)) * 100
