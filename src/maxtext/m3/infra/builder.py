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

"""Shared m3 model transform builder and loss/step helpers used by train and infra."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
import optax

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.m3 import models as m3_models
from maxtext.m3.core.sharding import Sharding, TensorType, ambient_mesh_is_explicit, sharding_from_config
from maxtext.m3.infra import offload as m3_offload
from maxtext.m3.infra import pipeline as m3_pipeline
from maxtext.m3.infra import quantization, remat as m3_remat, scan as m3_scan
from maxtext.m3.infra.named_scopes import add_named_scopes


def apply_model_transforms(
    model: nnx.Module,
    config: Any,
    mesh: Mesh,
    *,
    sharding: Sharding | None = None,
    model_mode: str = MODEL_MODE_TRAIN,
    quant_inputs: tuple[Any, ...] | None = None,
    quantize_fn: Callable[[nnx.Module, Any], nnx.Module] | None = None,
    named_scopes: bool = True,
) -> nnx.Module:
  """Applies pipeline, scan, remat, quantization, named scopes, and offload in canonical order."""
  model = m3_pipeline.maybe_apply_pipeline(model, config, mesh, sharding=getattr(model, "sharding", None) or sharding)
  model = m3_scan.maybe_apply_scan(model, config)
  model = m3_remat.maybe_apply_remat(model, config, model_mode=model_mode)
  if model_mode == MODEL_MODE_TRAIN:
    m3_remat.check_model_tags(model, config, mesh=mesh, sharding=sharding or sharding_from_config(config))
  if getattr(config, "quantization", "") and ambient_mesh_is_explicit():
    raise ValueError(
        "quantization is not supported with shard_mode='explicit' yet: qwix drops out_sharding on quantized matmuls. "
        "Use shard_mode='auto'."
    )
  if quantize_fn is not None:
    model = quantize_fn(model, config)
  else:
    ex_inputs = quant_inputs if quant_inputs is not None else quantization.example_inputs(config)
    model = quantization.maybe_quantize(model, config, *ex_inputs)
  if named_scopes:
    model = add_named_scopes(model)
  return m3_offload.maybe_offload_parameters(model, config) if model_mode == MODEL_MODE_TRAIN else model


def setup_model_only(
    config: Any,
    mesh: Mesh,
    sharding: Sharding | None = None,
    *,
    quant_inputs: tuple[Any, ...] | None = None,
    named_scopes: bool = True,
) -> nnx.Module:
  """Instantiates an m3 model and applies canonical training transforms."""
  create_kw = {"sharding": sharding} if sharding is not None else {}
  model = m3_models.create_model(config, mesh, rngs=nnx.Rngs(config.init_weights_seed), **create_kw)
  return apply_model_transforms(
      model, config, mesh, sharding=sharding, quant_inputs=quant_inputs, named_scopes=named_scopes
  )


def _clip_threshold(config: Any) -> float:
  return float(getattr(config, "gradient_clipping_threshold", 0.0) or 0.0)  # jmp-waiver: SILENT_CONFIG_FALLBACK


def clip_optimizer(config: Any, tx: optax.GradientTransformation) -> optax.GradientTransformation:
  """Chains global-norm gradient clipping onto `tx` when `gradient_clipping_threshold > 0`."""
  clip_thresh = _clip_threshold(config)
  return optax.chain(optax.clip_by_global_norm(clip_thresh), tx) if clip_thresh > 0 else tx


def setup_optimizer(model: nnx.Module, base_tx: optax.GradientTransformation, config: Any) -> nnx.Optimizer:
  """Clips and wraps `base_tx` for `model`, passing `clip_max_norm` under selective host offload."""
  if m3_offload.is_selective_host_offload_enabled(config):
    # Global-norm clipping must span device and row-sparse host gradients together.
    return m3_offload.make_optimizer(model, base_tx, config, clip_max_norm=_clip_threshold(config))
  return m3_offload.make_optimizer(model, clip_optimizer(config, base_tx), config)


def batch_spec(sharding: Sharding) -> P:
  """How a `(batch, length)` token array is laid out: the strategy's activation rule for `batch`."""
  return sharding("input_tokens", ("batch", "length"), TensorType.ACTIVATION)


def _moe_aux_config(model: nnx.Module) -> tuple[float, int]:
  """Returns `(aux_weight, num_experts)` from `model.config`."""
  cfg = getattr(model, "config", None)
  if cfg is None:
    return 0.0, 1
  weights = [
      float(v)
      for k in ("router_aux_loss_coef", "moe_lb_loss_weight", "load_balance_loss_weight")
      if (v := getattr(cfg, k, None)) is not None
  ]
  if any(w < 0.0 for w in weights):
    raise ValueError(f"Negative MoE auxiliary loss weight in {weights}")
  aux_weight = next((w for w in weights if w > 0.0), 0.0)
  num_experts = next(
      (
          int(v)
          for k in ("n_routed_experts", "num_experts", "num_local_experts")
          if (v := getattr(cfg, k, None)) is not None
      ),
      1,
  )
  return aux_weight, num_experts


def _extract_moe_lb_loss(aux: Any, num_experts: int) -> jax.Array:
  """Extracts scalar `moe_lb_loss` or aggregates Switch load-balance loss from router aux."""
  if isinstance(aux, Mapping) and aux.get("moe_lb_loss") is not None:
    return jnp.asarray(aux["moe_lb_loss"], dtype=jnp.float32)
  layers = (
      list(aux["layer_aux"]) + ([aux["mtp_aux"]] if aux.get("mtp_aux") is not None else [])
      if isinstance(aux, Mapping) and "layer_aux" in aux
      else (list(aux) if isinstance(aux, Sequence) and not isinstance(aux, (str, bytes)) else [])
  )
  if not layers or any(
      not isinstance(layer, Mapping) or "router_probs" not in layer or "router_indices" not in layer for layer in layers
  ):
    raise ValueError("MoE model with nonzero load-balance loss weight returned no 'moe_lb_loss' or router aux.")
  tokens_sum, probs_sum, total_rows = (
      jnp.zeros(num_experts, jnp.float32),
      jnp.zeros(num_experts, jnp.float32),
      jnp.array(0.0, jnp.float32),
  )
  for layer in layers:
    r_probs = layer["router_probs"].astype(jnp.float32)
    oh = jax.nn.one_hot(layer["router_indices"], num_experts, dtype=jnp.float32)
    tokens_sum = tokens_sum + jnp.sum(oh, axis=tuple(range(oh.ndim - 1)))
    probs_sum = probs_sum + jnp.sum(r_probs, axis=tuple(range(r_probs.ndim - 1)))
    total_rows = total_rows + float(r_probs.size // num_experts)
  denom = jnp.maximum(total_rows, 1.0)
  return (num_experts * jnp.sum((tokens_sum / denom) * (probs_sum / denom))).astype(jnp.float32)


def loss_fn(model: nnx.Module, batch: dict[str, jax.Array]) -> jax.Array:
  """Mean next-token cross entropy plus scaled MoE load-balancing loss when active, in float32."""
  aux_weight, num_experts = _moe_aux_config(model)
  if aux_weight > 0.0 and num_experts > 1:
    try:
      out = model(batch["inputs"], batch["positions"], return_aux=True)
    except TypeError as exc:
      raise ValueError("MoE model with nonzero load-balance loss weight must accept `return_aux=True`.") from exc
    if not isinstance(out, tuple) or len(out) < 2:
      raise ValueError("MoE model with nonzero load-balance loss weight must return `(logits, aux)`.")
    logits, aux_loss = out[0], _extract_moe_lb_loss(out[1], num_experts)
  else:
    logits = model(batch["inputs"], batch["positions"])
    if isinstance(logits, tuple):
      raise ValueError("Unexpected tuple output from model without return_aux=True.")
    aux_loss = None
  with jax.named_scope("cross_entropy"):
    logits_fp32 = logits.astype(jnp.float32)
    if not jax.sharding.get_abstract_mesh().empty and ambient_mesh_is_explicit():
      ts = jax.typeof(batch["targets"]).sharding
      losses = jax.sharding.auto_axes(
          optax.softmax_cross_entropy_with_integer_labels, out_sharding=getattr(ts, "spec", P())
      )(logits_fp32, batch["targets"])
    else:
      losses = optax.softmax_cross_entropy_with_integer_labels(logits_fp32, batch["targets"])
    ce_loss = jnp.mean(losses)
    return ce_loss + jnp.float32(aux_weight) * aux_loss if aux_loss is not None else ce_loss


@nnx.jit(donate_argnums=(0, 1))
def train_step(model: nnx.Module, optimizer: nnx.Optimizer, batch: dict[str, jax.Array]) -> jax.Array:
  """One forward/backward/update. Mutates `model` and `optimizer` in place."""
  if m3_offload.has_selective_host_offload(model):
    loss, grads = m3_offload.value_and_grad(
        loss_fn,
        model,
        batch,
        input_tokens=batch.get("inputs"),
        segment_ids=batch.get("inputs_segmentation"),
    )
  else:
    loss, grads = nnx.value_and_grad(loss_fn)(model, batch)
  with jax.named_scope("optimizer"):
    optimizer.update(model, grads)
  return loss


get_device_hbm_stats = m3_offload.get_device_hbm_stats
