# Copyright 2025-2026 Google LLC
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

"""Functions for vocabulary tiling (VT)"""

import functools
import logging
import math

from flax import nnx

import jax
import jax.numpy as jnp
from maxtext.utils.sharding import (
    maybe_shard_with_name,
    create_sharding,
    get_logical_axis_rules,
    get_physical_spec_without_axes,
    FSDP_MESH_AXES,
    mesh_axes_for_dim,
)
from maxtext.common.common_types import ShardMode

logger = logging.getLogger(__name__)


# Submodule names whose params are used by logits_from_hidden_states_for_vocab_tiling:
# the final norm, the LM-head dense, and the embedding table when logits are tied.
# vocab_tiling_nnx_loss splits these out as the only params the loss differentiates.
# TODO(m3): Remove HF-named m3 keys (`lm_head`, `final_norm`, `embed_tokens`, final `norm`) once
# use_m3_model=true vocab tiling migrates off legacy `train.py` / `vocabulary_tiling.py`.
_OUTPUT_HEAD_PATH_KEYS = (
    "token_embedder",
    "shared_embedding",
    "decoder_norm",
    "final_norm",
    "logits_dense",
    "lm_head",
)
_FINAL_NORM_CONTAINERS = ("model", "language_model", "decoder")


def _path_key_name(key):
  # JAX path entries differ by key type: DictKey uses .key, GetAttrKey uses .name
  # in newer Flax and .attr in older. Check all three so the filter survives
  # version upgrades.
  for attr in ("key", "attr", "name"):
    v = getattr(key, attr, None)
    if v is not None:
      return str(v)
  return str(key)


def _make_output_head_param_filter(model):
  """Returns an `nnx.split` filter matching only output-head params for `model`."""
  # Include HF `embed_tokens` only when tied (no separate `lm_head`, or `tie_word_embeddings=True`)
  # so untied models do not all-gather the full input embedding table under `vocab_tiling_ag_once`.
  tied_embed_tokens = getattr(model, "lm_head", None) is None or bool(
      getattr(getattr(model, "config", None), "tie_word_embeddings", False)
  )
  head_keys = _OUTPUT_HEAD_PATH_KEYS + (("embed_tokens",) if tied_embed_tokens else ())

  def _is_output_head_param_path(path, _value):
    keys = [_path_key_name(k) for k in path]
    is_final_norm = (bool(keys) and keys[0] == "norm") or (
        len(keys) >= 2 and keys[0] in _FINAL_NORM_CONTAINERS and keys[1] == "norm"
    )
    return is_final_norm or any(k in keys for k in head_keys)

  return _is_output_head_param_path


def _target_logits_from_integer_labels(logits_f32, labels):
  """Gathers target logits safely, returning 0.0 for out-of-range labels to match one-hot."""
  vocab_size = logits_f32.shape[-1]
  in_range = (labels >= 0) & (labels < vocab_size)
  safe_labels = jnp.where(in_range, labels, 0)
  gathered = jnp.take_along_axis(
      logits_f32, jnp.expand_dims(safe_labels, -1), axis=-1, mode="clip"
  ).squeeze(-1)
  return jnp.where(in_range, gathered, jnp.zeros((), dtype=jnp.float32))


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _fused_masked_ce_with_integer_labels(logits, labels, mask, z_loss=0.0):
  """Computes masked cross-entropy and z-loss directly from integer labels.

  Uses a custom VJP that gathers target logits in forward and computes gradients
  via comparison mask in backward, avoiding one-hot materialization and backward
  scatter-add. Out-of-range labels (for example, -100 ignore indices or values
  >= vocab_size) are masked to 0.0 target logit rather than producing NaN.

  Args:
    logits: Tensor of shape (..., vocab_size).
    labels: Integer target token IDs of shape (...).
    mask: Boolean or float mask of shape (...) marking active tokens.
    z_loss: Optional z-loss coefficient.

  Returns:
    Tuple of scalar float32 sums (total_loss_with_z, total_z_loss).
  """
  logits_f32 = logits.astype(jnp.float32)
  lse = jax.scipy.special.logsumexp(logits_f32, axis=-1, keepdims=True)
  log_z = jnp.squeeze(lse, axis=-1)
  tgt = _target_logits_from_integer_labels(logits_f32, labels)
  ce = log_z - tgt
  z_term = z_loss * jax.lax.square(log_z)
  m = mask.astype(jnp.float32)
  return jnp.sum((ce + z_term) * m), jnp.sum(z_term * m)


def _fused_masked_ce_fwd(logits, labels, mask, z_loss):
  """Forward pass saving logits, logsumexp, labels, and mask for backward."""
  logits_f32 = logits.astype(jnp.float32)
  lse = jax.scipy.special.logsumexp(logits_f32, axis=-1, keepdims=True)
  log_z = jnp.squeeze(lse, axis=-1)
  tgt = _target_logits_from_integer_labels(logits_f32, labels)
  ce = log_z - tgt
  z_term = z_loss * jax.lax.square(log_z)
  m = mask.astype(jnp.float32)
  return (jnp.sum((ce + z_term) * m), jnp.sum(z_term * m)), (logits, lse, labels, m)


def _fused_masked_ce_bwd(z_loss, res, cts):
  """Backward pass computing d_logits without scatter-add."""
  logits, lse, labels, m = res
  ct_tot, ct_z = cts
  logits_f32 = logits.astype(jnp.float32)
  probs = jnp.exp(logits_f32 - lse)
  log_z = jnp.squeeze(lse, axis=-1)
  p_scale = m * (ct_tot + 2.0 * z_loss * log_z * (ct_tot + ct_z))
  t_scale = m * ct_tot
  v_idx = jnp.arange(logits.shape[-1], dtype=labels.dtype)
  is_tgt = v_idx == jnp.expand_dims(labels, -1)
  d_logits = probs * jnp.expand_dims(p_scale, -1) - jnp.where(
      is_tgt, jnp.expand_dims(t_scale, -1), jnp.zeros((), jnp.float32)
  )
  return d_logits.astype(logits.dtype), None, None


_fused_masked_ce_with_integer_labels.defvjp(_fused_masked_ce_fwd, _fused_masked_ce_bwd)


def vocab_tiling_nnx_loss(model, hidden_states, data, config, is_train):
  """Computes cross-entropy loss with vocab tiling for NNX models.

  A `custom_vjp` runs the loss in
  vocab chunks via `jax.lax.scan` so the backward only holds one chunk's logits
  at a time, matching the Linen path's memory profile. `nnx.split` separates the
  output-head params (which the loss differentiates) from everything else; the
  rest of the model is passed through but not differentiated, so the scan's
  residuals stay small.

  Args:
    model: NNX model exposing ``logits_from_hidden_states_for_vocab_tiling``.
    hidden_states: Final hidden states from the decoder.
    data: Dict with ``targets`` and ``targets_segmentation``.
    config: Model and training config.
    is_train: Whether the model is in training mode.

  Returns:
    A tuple ``(total_loss, total_z_loss)``.
  """
  labels = data["targets"]
  segmentation = data["targets_segmentation"]
  deterministic = not config.enable_dropout if is_train else True
  model_mode = "train"

  hidden_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch", "activation_length", "activation_embed"),
  )
  label_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch", "activation_length"),
  )
  reshaped_hidden_spec = create_sharding(
      model.mesh,
      ("num_tile", "activation_embed_and_logits_batch_sequence", "activation_embed"),
  )
  reshaped_data_spec = create_sharding(
      model.mesh,
      ("num_tile", "activation_embed_and_logits_batch_sequence"),
  )
  chunked_hidden_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence", "activation_embed"),
  )
  chunked_data_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence",),
  )
  chunked_logits_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence", "activation_vocab"),
  )

  _maybe_shard_with_name = functools.partial(
      maybe_shard_with_name,
      shard_mode=config.shard_mode,
      debug_sharding=config.debug_sharding,
  )

  def _reshape(inputs, out_shape, out_sharding):
    reshape_out_sharding = out_sharding if config.shard_mode == ShardMode.EXPLICIT else None
    inputs = jax.lax.reshape(inputs, out_shape, out_sharding=reshape_out_sharding)
    return _maybe_shard_with_name(inputs, out_sharding)

  hidden_states = _maybe_shard_with_name(hidden_states, hidden_spec)
  labels = _maybe_shard_with_name(labels, label_spec)
  segmentation = _maybe_shard_with_name(segmentation, label_spec)

  # head_params is what the loss differentiates; other_params (transformer layers) and
  # rest (rngs) are passed through the custom_vjp but not differentiated. They go through
  # as primals rather than closure captures: capturing them leaks tracers across the
  # custom_vjp + lax.scan boundary, which fails for tied embeddings.
  graphdef, head_params, other_params, rest = nnx.split(model, _make_output_head_param_filter(model), nnx.Param, ...)

  if config.vocab_tiling_ag_once:
    # all gather the output head over the embed-sharding axes; doing it before
    # the custom_vjp lets the backward reuse the gathered table instead of
    # re-gathering it for every chunk
    head_physical_spec = get_physical_spec_without_axes(
        nnx.get_partition_spec(head_params),
        model.mesh,
        FSDP_MESH_AXES + ("context", "context_usp_ulysses", "expert"),
        get_logical_axis_rules(),
    )
    head_params = maybe_shard_with_name(head_params, head_physical_spec, shard_mode=config.shard_mode)

  head_dtypes = jax.tree_util.tree_map(lambda x: x.dtype, head_params)

  def _logits_for_chunk(chunk_head_params, chunk_other_params, chunk_rest, hidden_chunk):
    local_model = nnx.merge(graphdef, chunk_head_params, chunk_other_params, chunk_rest, copy=True)
    chunk_logits = local_model.logits_from_hidden_states_for_vocab_tiling(hidden_chunk, deterministic, model_mode)
    return _maybe_shard_with_name(chunk_logits, chunked_logits_spec)

  batch_axes = mesh_axes_for_dim(label_spec.spec[0])
  batch_shard_factor = math.prod(model.mesh.shape[ax] for ax in batch_axes)
  seq_axes = mesh_axes_for_dim(label_spec.spec[1])
  seq_shard_factor = math.prod(model.mesh.shape[ax] for ax in seq_axes)

  # Tiling directly via reshape((B, S, E) -> (T, B*S//T, E)) splits the sharded
  # batch axis across the replicated tile axis, forcing XLA to insert all-to-all
  # collectives on 1D FSDP and full-batch all-gathers under 2D (data, fsdp).
  # When each device's local sequence length is divisible by num_vocab_tiling and
  # merging (batch, seq) preserves the exact physical axis order of
  # activation_embed_and_logits_batch_sequence (e.g., no expert-before-context
  # inversion under simultaneous EP > 1 and CP > 1), factor num_vocab_tiling out
  # of seq_len instead so every reshape/transpose is 100% device-local.
  seq_tile_div = config.num_vocab_tiling * seq_shard_factor
  axes_order_compatible = (
      batch_axes + seq_axes == mesh_axes_for_dim(reshaped_data_spec.spec[1])
      and tuple(hidden_spec.spec[:2]) == tuple(label_spec.spec)
      and tuple(reshaped_hidden_spec.spec[:2]) == tuple(reshaped_data_spec.spec)
  )
  batch_divisible_for_cp = seq_shard_factor == 1 or (hidden_states.shape[0] % batch_shard_factor == 0)
  tile_along_seq = (hidden_states.shape[1] % seq_tile_div == 0) and axes_order_compatible and batch_divisible_for_cp
  # Under sequence sharding (e.g., CP > 1) with > 1 local batch row per batch
  # shard, flattening (B, S // T) directly into (B * S // T) interleaves local
  # batch rows across sequence shards and triggers an all-to-all. Factor
  # (batch_shards, seq_shards) outermost so every shard's tokens stay contiguous.
  group_cp_batch_shards = tile_along_seq and (seq_shard_factor > 1) and (hidden_states.shape[0] > batch_shard_factor)
  if not tile_along_seq and batch_shard_factor > 1:
    logger.warning(
        "Vocabulary tiling falling back to cross-shard 2D reshape (seq_len=%d, num_vocab_tiling=%d, "
        "batch_axes=%s, seq_axes=%s, merged_axes=%s).",
        hidden_states.shape[1],
        config.num_vocab_tiling,
        batch_axes,
        seq_axes,
        mesh_axes_for_dim(reshaped_data_spec.spec[1]),
    )

  seq_split_hidden_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch", "activation_length", "num_tile", "activation_embed"),
  )
  seq_transposed_hidden_spec = create_sharding(
      model.mesh,
      ("num_tile", "activation_embed_and_logits_batch", "activation_length", "activation_embed"),
  )
  seq_split_data_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch", "activation_length", "num_tile"),
  )
  seq_transposed_data_spec = create_sharding(
      model.mesh,
      ("num_tile", "activation_embed_and_logits_batch", "activation_length"),
  )
  cp_split_hidden_spec = jax.sharding.NamedSharding(
      model.mesh,
      jax.sharding.PartitionSpec(label_spec.spec[0], None, label_spec.spec[1], None, None, hidden_spec.spec[2]),
  )
  cp_transposed_hidden_spec = jax.sharding.NamedSharding(
      model.mesh,
      jax.sharding.PartitionSpec(None, label_spec.spec[0], label_spec.spec[1], None, None, hidden_spec.spec[2]),
  )
  cp_split_data_spec = jax.sharding.NamedSharding(
      model.mesh,
      jax.sharding.PartitionSpec(label_spec.spec[0], None, label_spec.spec[1], None, None),
  )
  cp_transposed_data_spec = jax.sharding.NamedSharding(
      model.mesh,
      jax.sharding.PartitionSpec(None, label_spec.spec[0], label_spec.spec[1], None, None),
  )

  def _prepare_chunks(hidden_states, labels, segmentation):
    batch_size, seq_len, emb_dim = hidden_states.shape
    num_tiles = config.num_vocab_tiling
    vocab_tile_size = (batch_size * seq_len) // num_tiles

    if group_cp_batch_shards:
      local_bs = batch_size // batch_shard_factor
      local_seq_per_tile = seq_len // (seq_shard_factor * num_tiles)

      def _split_cp_local(x, split_spec, trans_spec, out_spec, trailing=()):
        x_split = _reshape(
            x,
            (batch_shard_factor, local_bs, seq_shard_factor, local_seq_per_tile, num_tiles) + trailing,
            split_spec,
        )
        perm = (4, 0, 2, 1, 3) + tuple(range(5, 5 + len(trailing)))
        x_trans = _maybe_shard_with_name(jnp.transpose(x_split, perm), trans_spec)
        return _reshape(x_trans, (num_tiles, vocab_tile_size) + trailing, out_spec)

      reshaped_hidden_states = _split_cp_local(
          hidden_states, cp_split_hidden_spec, cp_transposed_hidden_spec, reshaped_hidden_spec, (emb_dim,)
      )
      reshaped_labels = _split_cp_local(labels, cp_split_data_spec, cp_transposed_data_spec, reshaped_data_spec)
      reshaped_segmentation = _split_cp_local(
          segmentation, cp_split_data_spec, cp_transposed_data_spec, reshaped_data_spec
      )
    elif tile_along_seq:
      seq_per_tile = seq_len // num_tiles
      h_split = _reshape(hidden_states, (batch_size, seq_per_tile, num_tiles, emb_dim), seq_split_hidden_spec)
      h_trans = _maybe_shard_with_name(jnp.transpose(h_split, (2, 0, 1, 3)), seq_transposed_hidden_spec)
      reshaped_hidden_states = _reshape(h_trans, (num_tiles, vocab_tile_size, emb_dim), reshaped_hidden_spec)

      l_split = _reshape(labels, (batch_size, seq_per_tile, num_tiles), seq_split_data_spec)
      l_trans = _maybe_shard_with_name(jnp.transpose(l_split, (2, 0, 1)), seq_transposed_data_spec)
      reshaped_labels = _reshape(l_trans, (num_tiles, vocab_tile_size), reshaped_data_spec)

      s_split = _reshape(segmentation, (batch_size, seq_per_tile, num_tiles), seq_split_data_spec)
      s_trans = _maybe_shard_with_name(jnp.transpose(s_split, (2, 0, 1)), seq_transposed_data_spec)
      reshaped_segmentation = _reshape(s_trans, (num_tiles, vocab_tile_size), reshaped_data_spec)
    else:
      reshaped_hidden_states = _reshape(
          hidden_states,
          (num_tiles, vocab_tile_size, emb_dim),
          reshaped_hidden_spec,
      )
      reshaped_labels = _reshape(labels, (num_tiles, vocab_tile_size), reshaped_data_spec)
      reshaped_segmentation = _reshape(
          segmentation,
          (num_tiles, vocab_tile_size),
          reshaped_data_spec,
      )
    return (
        reshaped_hidden_states,
        reshaped_labels,
        reshaped_segmentation,
        batch_size,
        seq_len,
        emb_dim,
    )

  def _single_chunk_loss_fn(
      input_head_params,
      input_other_params,
      input_rest,
      input_hidden_chunk,
      input_label_chunk,
      input_segmentation_chunk,
  ):
    chunk_logits = _logits_for_chunk(input_head_params, input_other_params, input_rest, input_hidden_chunk)
    return _fused_masked_ce_with_integer_labels(
        chunk_logits, input_label_chunk, input_segmentation_chunk != 0, config.z_loss_multiplier
    )

  @jax.custom_vjp
  def chunked_cross_entropy_loss(
      chunk_head_params,
      chunk_other_params,
      chunk_rest,
      hidden_states,
      labels,
      segmentation,
  ):
    reshaped_hidden_states, reshaped_labels, reshaped_segmentation, _, _, _ = _prepare_chunks(
        hidden_states, labels, segmentation
    )

    def _fwd_scan_body(accumulators, chunk_data):
      loss_accumulator, z_loss_accumulator = accumulators
      hidden_chunk, label_chunk, segmentation_chunk = chunk_data
      hidden_chunk = _maybe_shard_with_name(hidden_chunk, chunked_hidden_spec)
      label_chunk = _maybe_shard_with_name(label_chunk, chunked_data_spec)
      segmentation_chunk = _maybe_shard_with_name(segmentation_chunk, chunked_data_spec)

      masked_xent, masked_z_loss = _single_chunk_loss_fn(
          chunk_head_params,
          chunk_other_params,
          chunk_rest,
          hidden_chunk,
          label_chunk,
          segmentation_chunk,
      )
      return (loss_accumulator + masked_xent, z_loss_accumulator + masked_z_loss), None

    # Accumulate in fp32 because _fused_masked_ce_with_integer_labels returns fp32
    # regardless of logits dtype, avoiding a bf16 carry mismatch in lax.scan.
    initial_acc = (jnp.zeros((), dtype=jnp.float32), jnp.zeros((), dtype=jnp.float32))
    (total_loss, total_z_loss), _ = jax.lax.scan(
        _fwd_scan_body, initial_acc, (reshaped_hidden_states, reshaped_labels, reshaped_segmentation)
    )
    return total_loss, total_z_loss

  def _chunked_cross_entropy_loss_fwd(
      chunk_head_params,
      chunk_other_params,
      chunk_rest,
      hidden_states,
      labels,
      segmentation,
  ):
    (
        reshaped_hidden_states,
        reshaped_labels,
        reshaped_segmentation,
        batch_size,
        seq_len,
        emb_dim,
    ) = _prepare_chunks(hidden_states, labels, segmentation)

    def _fwd_and_bwd_scan_body(accumulators, chunk_data):
      loss_accumulator, z_loss_accumulator, grad_head_acc = accumulators
      hidden_chunk, label_chunk, segmentation_chunk = chunk_data
      hidden_chunk = _maybe_shard_with_name(hidden_chunk, chunked_hidden_spec)
      label_chunk = _maybe_shard_with_name(label_chunk, chunked_data_spec)
      segmentation_chunk = _maybe_shard_with_name(segmentation_chunk, chunked_data_spec)

      # pylint: disable=unnecessary-lambda-assignment
      loss_fn_for_vg = lambda p, h: _single_chunk_loss_fn(
          p, chunk_other_params, chunk_rest, h, label_chunk, segmentation_chunk
      )
      (masked_xent, masked_z_loss), (grad_head_update, grad_hidden_chunk) = jax.value_and_grad(
          loss_fn_for_vg, argnums=(0, 1), has_aux=True
      )(chunk_head_params, hidden_chunk)
      grad_hidden_chunk = _maybe_shard_with_name(grad_hidden_chunk, chunked_hidden_spec)
      grad_head_acc = jax.tree_util.tree_map(
          lambda acc, update: acc + update.astype(jnp.float32), grad_head_acc, grad_head_update
      )

      return (loss_accumulator + masked_xent, z_loss_accumulator + masked_z_loss, grad_head_acc), grad_hidden_chunk

    # Accumulate loss, z_loss, and unnormalized head gradients in fp32 across chunks before
    # scaling by loss_cotangent (1 / total_weights) in _chunked_cross_entropy_loss_bwd.
    initial_grad_head = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), chunk_head_params)
    initial_acc = (jnp.zeros((), dtype=jnp.float32), jnp.zeros((), dtype=jnp.float32), initial_grad_head)
    (total_loss, total_z_loss, grad_head), grad_reshaped_hidden_states = jax.lax.scan(
        _fwd_and_bwd_scan_body,
        initial_acc,
        (reshaped_hidden_states, reshaped_labels, reshaped_segmentation),
    )
    grad_reshaped_hidden_states = _maybe_shard_with_name(grad_reshaped_hidden_states, reshaped_hidden_spec)
    residuals = (
        grad_head,
        grad_reshaped_hidden_states,
        chunk_other_params,
        chunk_rest,
        batch_size,
        seq_len,
        emb_dim,
    )
    return (total_loss, total_z_loss), residuals

  def _chunked_cross_entropy_loss_bwd(residuals, cotangents):
    # z_loss is folded into the xent loss inside cross_entropy_with_logits.
    loss_cotangent, _ = cotangents

    (
        grad_head,
        grad_reshaped_hidden_states,
        chunk_other_params,
        chunk_rest,
        batch_size,
        seq_len,
        emb_dim,
    ) = residuals

    grad_head = jax.tree_util.tree_map(lambda g, dt: (g * loss_cotangent).astype(dt), grad_head, head_dtypes)
    grad_reshaped_hidden_states = (grad_reshaped_hidden_states.astype(jnp.float32) * loss_cotangent).astype(
        grad_reshaped_hidden_states.dtype
    )
    if group_cp_batch_shards:
      num_tiles = config.num_vocab_tiling
      local_bs = batch_size // batch_shard_factor
      local_seq_per_tile = seq_len // (seq_shard_factor * num_tiles)
      g_6d = _reshape(
          grad_reshaped_hidden_states,
          (num_tiles, batch_shard_factor, seq_shard_factor, local_bs, local_seq_per_tile, emb_dim),
          cp_transposed_hidden_spec,
      )
      g_trans = _maybe_shard_with_name(jnp.transpose(g_6d, (1, 3, 2, 4, 0, 5)), cp_split_hidden_spec)
      grad_reshaped_hidden_states = _reshape(g_trans, (batch_size, seq_len, emb_dim), hidden_spec)
    elif tile_along_seq:
      num_tiles = config.num_vocab_tiling
      seq_per_tile = seq_len // num_tiles
      g_4d = _reshape(
          grad_reshaped_hidden_states,
          (num_tiles, batch_size, seq_per_tile, emb_dim),
          seq_transposed_hidden_spec,
      )
      g_trans = _maybe_shard_with_name(jnp.transpose(g_4d, (1, 2, 0, 3)), seq_split_hidden_spec)
      grad_reshaped_hidden_states = _reshape(g_trans, (batch_size, seq_len, emb_dim), hidden_spec)
    else:
      grad_reshaped_hidden_states = _reshape(grad_reshaped_hidden_states, (batch_size, seq_len, emb_dim), hidden_spec)

    # Return explicit zeros for other_params and rest, not None. With None, JAX builds
    # the zero cotangents with the wrong layer-axis order for scanned params, and the
    # AOT trace fails the cotangent shape check.
    grad_other = jax.tree_util.tree_map(jnp.zeros_like, chunk_other_params)
    grad_rest = jax.tree_util.tree_map(jnp.zeros_like, chunk_rest)
    return (
        grad_head,
        grad_other,
        grad_rest,
        grad_reshaped_hidden_states,
        None,
        None,
    )

  chunked_cross_entropy_loss.defvjp(_chunked_cross_entropy_loss_fwd, _chunked_cross_entropy_loss_bwd)

  total_loss, total_z_loss = chunked_cross_entropy_loss(
      head_params, other_params, rest, hidden_states, labels, segmentation
  )
  return total_loss, total_z_loss
