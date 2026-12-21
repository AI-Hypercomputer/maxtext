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

"""TFLOPs accounting and `MaxTextTrainingEngine` adapters for Ergo `m3` models."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.ergo import modeling_ergo
import optax

if TYPE_CHECKING:
  from maxtext.training_engine import abstract_engine

_ERGO_LOSS_BATCH_KEYS = (
    "inputs",
    "targets",
    "inputs_position",
    "inputs_segmentation",
    "targets_segmentation",
    "targets_position",
)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _FallbackWeightedMetric:
  """JAX-pytree fallback for `abstract_engine.WeightedMetric` when `training_engine` is unavailable."""

  unreduced_sum: jax.Array
  denominator: jax.Array


def _resolve_weighted_metric_cls() -> type[Any]:
  """Returns `abstract_engine.WeightedMetric` when `training_engine` is importable, else local pytree fallback."""
  try:
    from maxtext.training_engine import abstract_engine  # pylint: disable=import-outside-toplevel,redefined-outer-name

    return abstract_engine.WeightedMetric
  except ImportError:
    return _FallbackWeightedMetric


def calculate_ergo_tflops_per_device(config: Any, log: bool = True) -> tuple[float, float, float]:
  """Calculates `(total_tflops, learnable_weight_tflops, attention_tflops)` per device for Ergo."""
  ergo_cfg = modeling_ergo.ErgoConfig.from_maxtext_config(config)
  batch = float(config.per_device_batch_size)
  seq_len = int(config.max_target_length)
  emb_dim = ergo_cfg.hidden_size
  num_layers = ergo_cfg.num_hidden_layers
  num_q_heads = ergo_cfg.num_attention_heads
  num_kv_heads = ergo_cfg.num_key_value_heads
  head_dim = ergo_cfg.head_dim
  vocab_size = ergo_cfg.vocab_size

  dense_inter = ergo_cfg.first_dense_intermediate_size
  moe_inter = ergo_cfg.moe_intermediate_size
  num_experts = ergo_cfg.num_experts
  topk = ergo_cfg.num_experts_per_tok
  shared_inter = ergo_cfg.shared_intermediate_size

  num_dense = ergo_cfg.num_dense_blocks
  num_moe = num_layers - num_dense
  cycle = ergo_cfg.global_attention_every_n_layers
  num_global = num_layers // cycle
  num_sliding = num_layers - num_global

  window = ergo_cfg.sliding_window
  eff_w = min(window, seq_len)

  # Attention projection matmuls: Q, K, V, and O across all layers.
  attn_weight_flops_per_layer = 4 * batch * seq_len * emb_dim * (num_q_heads + num_kv_heads) * head_dim
  # Causal attention QK^T + AV flops (global vs sliding window).
  global_attn_flops_per_layer = 2 * batch * (seq_len**2) * num_q_heads * head_dim
  sliding_attn_flops_per_layer = 4 * batch * (seq_len * eff_w - 0.5 * (eff_w**2)) * num_q_heads * head_dim

  # Ergo uses ungated 2-matrix ReLU^2 MLPs (`up_proj` + `down_proj`).
  dense_ffn_flops_per_layer = 4 * batch * seq_len * emb_dim * dense_inter
  moe_ffn_flops_per_layer = 2 * batch * seq_len * emb_dim * (2 * moe_inter * topk + 2 * shared_inter + num_experts)
  unembed_flops = 2 * batch * seq_len * emb_dim * vocab_size

  total_weight_flops = (
      attn_weight_flops_per_layer * num_layers
      + dense_ffn_flops_per_layer * num_dense
      + moe_ffn_flops_per_layer * num_moe
      + unembed_flops
  )
  total_attn_flops = num_global * global_attn_flops_per_layer + num_sliding * sliding_attn_flops_per_layer

  grad_accum = max(1, int(config.gradient_accumulation_steps))
  learnable_weight_tflops = total_weight_flops * 3 / 10**12 * grad_accum
  attention_tflops = total_attn_flops * 3 / 10**12 * grad_accum
  if bool(config.use_dpo):
    ref_weight_tflops = learnable_weight_tflops / 3
    attention_tflops = attention_tflops + attention_tflops / 3
  else:
    ref_weight_tflops = 0.0
  total_tflops = learnable_weight_tflops + attention_tflops + ref_weight_tflops

  if log and total_tflops > 0:
    print(
        f"{config.model_name} per train step:\n",
        f"Total TFLOPs: {total_tflops:.2f} \n",
        f"split as {100 * learnable_weight_tflops / total_tflops:.2f}% learnable weight flops",
        f"and {100 * attention_tflops / total_tflops:.2f}% attention flops",
    )
  return total_tflops, learnable_weight_tflops, attention_tflops


def _cross_entropy_losses(logits: jax.Array, targets: jax.Array) -> jax.Array:
  """Computes per-token float32 cross entropy, respecting Explicit sharding when active."""
  logits_f32 = logits.astype(jnp.float32)
  if not jax.sharding.get_abstract_mesh().empty and m3_sharding.ambient_mesh_is_explicit():
    target_sharding = jax.typeof(targets).sharding
    target_spec = target_sharding.spec if hasattr(target_sharding, "spec") else jax.sharding.PartitionSpec()
    ce_fn = jax.sharding.auto_axes(
        optax.softmax_cross_entropy_with_integer_labels,
        out_sharding=target_spec,
    )
    return ce_fn(logits_f32, targets)  # pylint: disable=too-many-function-args
  return optax.softmax_cross_entropy_with_integer_labels(logits_f32, targets)


def ergo_engine_loss_fn(
    model: modeling_ergo.ErgoModel,
    config: Any,
    data: Mapping[str, Any],
    dropout_rng: Any = None,
    params: Any = None,
    *,
    is_train: bool = True,
) -> tuple[Any, dict[str, jax.Array]]:
  """`MaxTextTrainingEngine` loss adapter combining fp32 cross entropy and MoE load-balance loss."""
  if not isinstance(is_train, bool):
    raise TypeError(f"is_train must be bool, got {type(is_train).__name__}.")
  del config, dropout_rng, params
  filtered = {k: data[k] for k in _ERGO_LOSS_BATCH_KEYS if k in data}
  out = model.forward_with_aux(
      decoder_input_tokens=filtered["inputs"],
      decoder_positions=filtered.get("inputs_position"),
      decoder_segment_ids=filtered.get("inputs_segmentation"),
  )
  token_nll = _cross_entropy_losses(out.logits, filtered["targets"])
  target_mask = filtered.get("targets_segmentation")
  if target_mask is None:
    mask_f32 = jnp.ones(filtered["targets"].shape, dtype=jnp.float32)
  else:
    mask_f32 = (target_mask != 0).astype(jnp.float32)
  total_weights = jnp.sum(mask_f32).astype(jnp.float32)
  xent_sum = jnp.sum(token_nll * mask_f32).astype(jnp.float32)
  ce_loss = (xent_sum / jnp.maximum(total_weights, 1.0)).astype(jnp.float32)
  moe_lb_loss = jnp.asarray(out.aux["moe_lb_loss"], dtype=jnp.float32)

  coef = model.config.router_aux_loss_coef
  total_loss = (ce_loss + jnp.asarray(coef, dtype=jnp.float32) * moe_lb_loss).astype(jnp.float32)
  aux = {
      "ce_loss": ce_loss,
      "moe_lb_loss": moe_lb_loss,
      "xent_sum": xent_sum,
      "total_weights": total_weights,
  }
  metric_cls = _resolve_weighted_metric_cls()
  return (
      metric_cls(
          unreduced_sum=(total_loss * total_weights).astype(jnp.float32),
          denominator=total_weights,
      ),
      aux,
  )


def configure_ergo_engine(engine: Any) -> Any:
  """Registers `ergo_engine_loss_fn` on `MaxTextTrainingEngine` via `with_loss_fn(..., has_aux=True)`."""
  engine.with_loss_fn(ergo_engine_loss_fn, has_aux=True)
  engine.with_gen_model_input_fn(None)
  return engine
