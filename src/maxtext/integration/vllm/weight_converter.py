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

"""Converters that translate MaxText trainer weights into vLLM rollout weights."""

import abc
import dataclasses
import functools
import gc
import logging
import math
import operator
import re
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from flax import nnx, traverse_util
import jax
import jax.numpy as jnp
from maxtext.integration.vllm.convert_utils import (
    MoEFusedLayout,
    _align_per_axis,
    _apply_dtype_cast,
    _bulk_align_and_unstack,
    _device_ids,
    _fuse_and_unstack_moe,
    _get_n_shards,
    _jit_repeat_axes,
    _jit_unstack,
    _partition_size,
    _scanned_sharding_from_per_layer,
    _sharding_summary,
    normalize_dtype,
    pad_to_tpu_lanes,
    resolve_rollout_tp,
    rollout_fuses_mlp_wi,
)
from maxtext.common.common_types import is_module_unquantized, is_quantized_weight_dtype, moe_dtype_is
from maxtext.layers.linears import stack_mlp_wi_leaves
from maxtext.layers.quantizations import quantize_weight_for_scale, quantize_weight_per_channel

DEFAULT_ALIGN_REPLICATE_MAX_BYTES = 16 * 1024 * 1024
DEFAULT_ALIGN_MAX_REPLICATED_SHARD_BYTES = 4 * 1024 * 1024


# ==========================================
# 1. Operations
# ==========================================
class Operation(abc.ABC):
  """Base class for weight transformation operations."""

  @abc.abstractmethod
  def __call__(self, tensors: List[Any], **kwargs) -> Any:
    pass


class Transpose(Operation):
  """Transposes the input tensor along specified axes."""

  def __init__(self, axes):
    self.axes = axes

  def __call__(self, tensors, **kwargs):
    @jax.jit
    def _f(t):
      return jnp.transpose(t, self.axes)

    return _f(tensors[0])


class TransposeUnstack(Operation):
  """Transposes the input tensor and unstacks along axis 0."""

  def __init__(self, axes):
    self.axes = axes

  def __call__(self, tensors, **kwargs):
    @jax.jit
    def _f(t):
      return jnp.transpose(t, self.axes)

    return list(jnp.unstack(_f(tensors[0]), axis=0))


class AttentionOut(Operation):
  """Transforms and unstacks attention output projection weights."""

  def __call__(self, tensors, **kwargs):
    @jax.jit
    def _f(t):
      # t shape: [heads?, num_layers, head_dim, d_model]
      o = jnp.transpose(t, (1, 3, 0, 2))
      return o.reshape(o.shape[0], o.shape[1], -1)

    return list(jnp.unstack(_f(tensors[0]), axis=0))


class AttentionQKV(Operation):
  """Combines and transforms Q, K, V projections into interleaved QKV format."""

  def __call__(self, tensors, **kwargs):
    tp = kwargs.get("tp", 1)

    @jax.jit
    def _f(q_in, k_in, v_in):
      q = jnp.transpose(q_in, (1, 0, 2, 3))
      k = jnp.transpose(k_in, (1, 0, 2, 3))
      v = jnp.transpose(v_in, (1, 0, 2, 3))

      num_layers, d_model, num_q_heads, head_dim = q.shape
      num_kv_heads = k.shape[2]
      actual_tp = min(tp, num_kv_heads)

      kv_per_tp = num_kv_heads // actual_tp
      q_per_tp = num_q_heads // actual_tp

      q_by_tp = q.reshape(num_layers, d_model, actual_tp, q_per_tp, head_dim)
      k_by_tp = k.reshape(num_layers, d_model, actual_tp, kv_per_tp, head_dim)
      v_by_tp = v.reshape(num_layers, d_model, actual_tp, kv_per_tp, head_dim)

      qkv_by_tp = jnp.concatenate([q_by_tp, k_by_tp, v_by_tp], axis=3)
      qkv_flat = qkv_by_tp.reshape(num_layers, d_model, -1)
      qkv_proj = jnp.transpose(qkv_flat, (0, 2, 1))
      return qkv_proj

    res = _f(tensors[0], tensors[1], tensors[2])
    return list(jnp.unstack(res, axis=0))


class MoEExpertDown(Operation):
  """Transposes MoE expert down projection weights across layer axis."""

  def __call__(self, tensors, **kwargs):
    @jax.jit
    def _f(t_in):
      # t_in is shape [num_experts, num_layers, d_inner, d_model]
      # transpose (1, 0, 2, 3) makes it [num_layers, num_experts, d_inner, d_model]
      return jnp.transpose(t_in, (1, 0, 2, 3))

    t_transposed = _f(tensors[0])
    return list(jnp.unstack(t_transposed, axis=0))


class MoEFuseGateUp(Operation):
  """Fuses separate gate (wi_0) and up (wi_1) MoE projections with TP chunking."""

  def __call__(self, tensors, **kwargs):
    tp = kwargs.get("tp", 1)

    @jax.jit
    def _fuse_all(wi_0, wi_1):
      wi_0 = jnp.transpose(wi_0, (1, 0, 2, 3))
      wi_1 = jnp.transpose(wi_1, (1, 0, 2, 3))

      def _fuse_single(w0, w1):
        w0 = jnp.transpose(w0, (0, 2, 1))
        w1 = jnp.transpose(w1, (0, 2, 1))
        num_experts, d_inner, d_model = w0.shape
        chunk_size = d_inner // tp
        padded_chunk_size = pad_to_tpu_lanes(chunk_size)
        pad_amount = padded_chunk_size - chunk_size
        gate_chunks = w0.reshape(num_experts, tp, chunk_size, d_model)
        up_chunks = w1.reshape(num_experts, tp, chunk_size, d_model)
        if pad_amount > 0:
          gate_chunks = jnp.pad(gate_chunks, ((0, 0), (0, 0), (0, pad_amount), (0, 0)))
          up_chunks = jnp.pad(up_chunks, ((0, 0), (0, 0), (0, pad_amount), (0, 0)))
        combined = jnp.stack([gate_chunks, up_chunks], axis=2)
        res = combined.reshape(num_experts, 2 * padded_chunk_size * tp, d_model)
        return jnp.transpose(res, (0, 2, 1))

      return jax.vmap(_fuse_single)(wi_0, wi_1)

    fused = _fuse_all(tensors[0], tensors[1])
    return list(jnp.unstack(fused, axis=0))


class MoEFuseGateUpPrefused(Operation):
  """Restructures pre-fused gate/up MoE projections with TP chunking."""

  def __call__(self, tensors, **kwargs):
    tp = kwargs.get("tp", 1)

    @jax.jit
    def _fuse_all(wi):
      wi = jnp.transpose(wi, (1, 0, 2, 3))

      def _fuse_single(w):
        w = jnp.transpose(w, (0, 2, 1))
        num_experts, double_d_inner, d_model = w.shape
        d_inner = double_d_inner // 2
        w0 = w[:, :d_inner, :]
        w1 = w[:, d_inner:, :]
        chunk_size = d_inner // tp
        padded_chunk_size = pad_to_tpu_lanes(chunk_size)
        pad_amount = padded_chunk_size - chunk_size
        gate_chunks = w0.reshape(num_experts, tp, chunk_size, d_model)
        up_chunks = w1.reshape(num_experts, tp, chunk_size, d_model)
        if pad_amount > 0:
          gate_chunks = jnp.pad(gate_chunks, ((0, 0), (0, 0), (0, pad_amount), (0, 0)))
          up_chunks = jnp.pad(up_chunks, ((0, 0), (0, 0), (0, pad_amount), (0, 0)))
        combined = jnp.stack([gate_chunks, up_chunks], axis=2)
        res = combined.reshape(num_experts, 2 * padded_chunk_size * tp, d_model)
        return jnp.transpose(res, (0, 2, 1))

      return jax.vmap(_fuse_single)(wi)

    fused = _fuse_all(tensors[0])
    return list(jnp.unstack(fused, axis=0))


# ==========================================
# 2. Rule
# ==========================================
class Rule:
  """Unified rule format for converting weights."""

  def __init__(self, source_patterns: Union[str, List[str]], target_pattern: str, operations: List[Operation] = None):
    if isinstance(source_patterns, str):
      self.source_patterns = [source_patterns]
    else:
      self.source_patterns = source_patterns
    self.target_pattern = target_pattern
    self.operations = operations or []


# ==========================================
# 3. Engine
# ==========================================
class WeightConverter:
  """Converts MaxText trainer weights into the rollout engine's layout.

  Two modes, selected by `rules`:

  1. `rules=None` -- **direct MaxText-to-MaxText**. vLLM is running the MaxText
     model itself (`MaxTextForCausalLM`), so no name translation is needed and
     the differences are purely structural: the trainer scans decoder layers
     while the rollout unrolls them, and the rollout pre-fuses MoE `wi_0`/`wi_1`
     into a padded `wi`. This is the replacement for Tunix's
     `transfer_state_directly`. Requires `config`; `prefuse_moe_weights` is
     assumed true on the rollout side.

  2. `rules=[Rule(...), ...]` -- **standalone torchax conversion**. vLLM is
     running its own HuggingFace-shaped model, so weights are renamed and
     restructured (QKV fusion with GQA interleave, MoE gate+up fusion into
     `w13_weight`, layer-norm and lm-head transposes) per the rule table in
     `MODEL_TO_CONVERSION_RULES`.

  An empty rule list is rejected: it would silently convert nothing and leave
  the rollout on its randomly-initialized dummy weights. Pass `None` to mean
  "direct".

  `debug` (direct mode only) logs the device placement of every operand and
  barriers between conversion steps, so a device or sharding failure names the
  parameter that caused it. It serializes the sync; keep it off in steady
  state.
  """

  def __init__(
      self,
      rules: Optional[List[Rule]] = None,
      tp: int = 1,
      kv_tp_size: Optional[int] = None,
      moe_mlp_tp_size: Optional[int] = None,
      fp8_moe: Optional[bool] = None,
      fp4_moe: Optional[bool] = None,
      fp8_full: Optional[bool] = None,
      num_kv_heads: Optional[int] = None,
      head_dim: Optional[int] = None,
      config: Any = None,
      trainer_config: Any = None,
      rollout_backend: str = "maxtext",
      # None resolves to MoEFusedLayout.PER_SHARD_INTERLEAVE.
      moe_fused_layout: Optional[str] = None,
      allow_unused_source_keys: Tuple[str, ...] = (),
      debug: bool = False,
      prefuse_moe_weights: Optional[bool] = None,
      target_dtype: Optional[Any] = None,
  ):
    config = trainer_config if config is None else config
    if rules is not None and not rules:
      raise ValueError(
          "WeightConverter(rules=[]) would convert nothing and leave the "
          "rollout on dummy weights. Pass rules=None for the direct "
          "MaxText-to-MaxText path, or a non-empty rule list."
      )
    self.rules = rules

    # Read by the rollout engine to decide whether to trace the reshard
    # step that runs after conversion.
    self.debug = debug
    self.rollout_backend = rollout_backend

    self._direct: Optional["MaxTextToMaxTextConverter"] = None
    if rollout_backend == "maxtext" and rules is None:
      if config is None:
        raise ValueError(
            "WeightConverter(rules=None) needs `config` to derive the "
            "scanned-to-unrolled layer plan (num_decoder_layers, "
            "inhomogeneous_layer_cycle_interval, param_scan_axis)."
        )
      self.tp = resolve_rollout_tp(config, tp)
      self.kv_tp_size = kv_tp_size if kv_tp_size is not None else (config.kv_tp_size or self.tp)
      self.moe_mlp_tp_size = moe_mlp_tp_size if moe_mlp_tp_size is not None else (config.moe_mlp_tp_size or self.tp)
      self.fp8_full = fp8_full if fp8_full is not None else config.rollout_fp8_full
      self.fp8_moe = fp8_moe if fp8_moe is not None else bool(config.fp8_moe or config.rollout_fp8_moe or self.fp8_full)
      self.fp4_moe = fp4_moe if fp4_moe is not None else _config_fp4_moe(config)
      _reject_fp8_and_fp4_moe(self.fp8_moe, self.fp4_moe)

      self._direct = MaxTextToMaxTextConverter(
          config=config,
          tp=self.tp,
          kv_tp_size=self.kv_tp_size,
          moe_mlp_tp_size=self.moe_mlp_tp_size,
          moe_fused_layout=(moe_fused_layout or MoEFusedLayout.PER_SHARD_INTERLEAVE),
          allow_unused_source_keys=allow_unused_source_keys,
          debug=debug,
          prefuse_moe_weights=prefuse_moe_weights,
          target_dtype=target_dtype,
          fp8_moe=self.fp8_moe,
          fp4_moe=self.fp4_moe,
          fp8_full=self.fp8_full,
      )
      logging.info("WeightConverter: direct MaxText-to-MaxText mode (debug=%s).", debug)
    else:
      self.tp = resolve_rollout_tp(config, tp)
      self.kv_tp_size = kv_tp_size if kv_tp_size is not None else (config.kv_tp_size if config else self.tp)
      self.moe_mlp_tp_size = (
          moe_mlp_tp_size if moe_mlp_tp_size is not None else (config.moe_mlp_tp_size if config else self.tp)
      )
      self.fp8_moe = (
          fp8_moe if fp8_moe is not None else (bool(config.fp8_moe or config.rollout_fp8_moe) if config else False)
      )
      self.fp4_moe = fp4_moe if fp4_moe is not None else _config_fp4_moe(config)
      _reject_fp8_and_fp4_moe(self.fp8_moe, self.fp4_moe)

      if self.rules is None and config is not None:
        keys = [
            config.model_name,
            config.decoder_block.value if hasattr(config.decoder_block, "value") else config.decoder_block,
        ]
        for candidate_key in keys:
          if (
              candidate_key
              and candidate_key in MODEL_TO_CONVERSION_RULES
              and MODEL_TO_CONVERSION_RULES[candidate_key] is not None
          ):
            self.rules = MODEL_TO_CONVERSION_RULES[candidate_key]
            break
      logging.info(
          "WeightConverter: torchax rule mode (tp=%d, %d rules).",
          self.tp,
          len(self.rules) if self.rules else 0,
      )

  def convert(self, src_pytree: Any, target_state: Any = None) -> Any:
    """Converts source weights pytree into target format using rules or direct converter."""
    if self.rollout_backend == "maxtext" and self.rules is None:
      return self._direct.convert(src_pytree, target_state=target_state)

    if self.rules is None:
      raise ValueError("WeightConverter in torchax mode requires conversion rules.")

    flat_src = traverse_util.flatten_dict(_to_pure_dict(src_pytree), sep=".")
    gc.collect()

    # HuggingFace-shaped target: rename and restructure per the rule table.
    result = {}
    unfired = []
    for rule in self.rules:
      tensors = [flat_src.pop(src_pat) for src_pat in rule.source_patterns if src_pat in flat_src]
      if not tensors:
        # A rule can legitimately not fire (e.g. the `wi` rule when the
        # trainer stores split `wi_0`/`wi_1`), but a table where *many*
        # rules miss means the source layout has drifted.
        unfired.append(rule.target_pattern)
        continue

      out = tensors
      for op in rule.operations:
        out = op(out, tp=self.tp)

      if isinstance(out, list) and len(out) > 1 and "{}" in rule.target_pattern:
        for i, tensor in enumerate(out):
          result[rule.target_pattern.format(i)] = tensor
      elif isinstance(out, list) and len(out) == 1:
        result[rule.target_pattern] = out[0]
      else:
        result[rule.target_pattern] = out

      del out, tensors
      gc.collect()

    if not result:
      raise ValueError(
          "No conversion rule matched the trainer state; the rollout would "
          f"keep its dummy weights. Rule targets: {unfired}"
      )
    if unfired:
      logging.info("Conversion rules that did not fire: %s", unfired)

    return _rekey_to_target(result, target_state)

  def convert_streaming(
      self,
      src_pytree: Any,
      target_state: Any = None,
      *,
      groups_per_piece: int = 1,
  ) -> Iterator[Dict[str, Any]]:
    """Yields converted weight pieces incrementally in direct MaxText-to-MaxText mode."""
    if self.rollout_backend == "maxtext" and self.rules is None:
      return self._direct.convert_streaming(src_pytree, target_state=target_state, groups_per_piece=groups_per_piece)
    raise NotImplementedError(
        "convert_streaming is only supported in direct MaxText-to-MaxText mode (rollout_backend='maxtext' and rules=None)."
    )

  def set_rollout_mesh_shapes(
      self,
      mesh_shapes: Optional[Mapping[str, Sequence[int]]],
      *,
      replicate_max_bytes: int = DEFAULT_ALIGN_REPLICATE_MAX_BYTES,
  ) -> None:
    """Configures rollout per-weight mesh shapes for target-free ICI alignment.

    Applies only in direct MaxText-to-MaxText mode (`rules=None`) during
    target-free conversion (`target_state=None`); torchax rule mode validates
    the arguments and logs before ignoring them.

    Args:
      mesh_shapes: Mapping from parameter key to positive per-axis rollout shard
        counts, or None to disable alignment.
      replicate_max_bytes: Global byte threshold below which unused trainer mesh
        axes stay replicated to match the rollout shard grid directly.
    """
    validated_max_bytes = validate_replicate_max_bytes(replicate_max_bytes)
    if self._direct is not None:
      self._direct.set_rollout_mesh_shapes(mesh_shapes, replicate_max_bytes=validated_max_bytes)
    elif mesh_shapes is not None:
      normalize_rollout_mesh_shapes(mesh_shapes)
      logging.info("WeightConverter: ignoring rollout mesh shapes in torchax rule mode.")


# ==========================================
# 4. Registries and Builders
# ==========================================
# Rule tables for the torchax (HuggingFace-target) mode, replacing the legacy
# transfer_state_with_mappings(). `None` means the model has no HF-target rules
# and is only supported on the direct MaxText-to-MaxText path.
MODEL_TO_CONVERSION_RULES = {
    "qwen3": None,
    "qwen35_moe": None,
    "qwen3_moe": [
        Rule(["base.token_embedder.embedding"], "vllm_model.model.embed_tokens.weight"),
        Rule(["base.decoder.decoder_norm.scale"], "vllm_model.model.norm.weight"),
        Rule(["base.decoder.logits_dense.kernel"], "vllm_model.lm_head.weight", [Transpose(axes=(1, 0))]),
        Rule(
            ["base.decoder.layers.pre_self_attention_layer_norm.scale"],
            "vllm_model.model.layers.{}.input_layernorm.weight",
            [TransposeUnstack(axes=(1, 0))],
        ),
        Rule(
            ["base.decoder.layers.post_self_attention_layer_norm.scale"],
            "vllm_model.model.layers.{}.post_attention_layernorm.weight",
            [TransposeUnstack(axes=(1, 0))],
        ),
        Rule(
            ["base.decoder.layers.self_attention.out.kernel"],
            "vllm_model.model.layers.{}.self_attn.o_proj.weight",
            [AttentionOut()],
        ),
        Rule(
            [
                "base.decoder.layers.self_attention.query.kernel",
                "base.decoder.layers.self_attention.key.kernel",
                "base.decoder.layers.self_attention.value.kernel",
            ],
            "vllm_model.model.layers.{}.self_attn.qkv_proj.weight",
            [AttentionQKV()],
        ),
        Rule(
            ["base.decoder.layers.self_attention.query_norm.scale"],
            "vllm_model.model.layers.{}.self_attn.q_norm.weight",
            [TransposeUnstack(axes=(1, 0))],
        ),
        Rule(
            ["base.decoder.layers.self_attention.key_norm.scale"],
            "vllm_model.model.layers.{}.self_attn.k_norm.weight",
            [TransposeUnstack(axes=(1, 0))],
        ),
        Rule(
            ["base.decoder.layers.moe_block.gate.kernel"],
            "vllm_model.model.layers.{}.mlp.gate.weight",
            [TransposeUnstack(axes=(1, 2, 0))],
        ),
        Rule(["base.decoder.layers.moe_block.wo"], "vllm_model.model.layers.{}.mlp.experts.w2_weight", [MoEExpertDown()]),
        Rule(
            ["base.decoder.layers.moe_block.wi_0", "base.decoder.layers.moe_block.wi_1"],
            "vllm_model.model.layers.{}.mlp.experts.w13_weight",
            [MoEFuseGateUp()],
        ),
        Rule(
            ["base.decoder.layers.moe_block.wi"],
            "vllm_model.model.layers.{}.mlp.experts.w13_weight",
            [MoEFuseGateUpPrefused()],
        ),
    ],
}


# ==========================================
# 5. MaxText -> MaxText structural converter
# ==========================================
# Used when vLLM runs the MaxText model itself (`MaxTextForCausalLM`), i.e. the
# "direct / no-op mappings" sync path. Both trees are MaxText, so no name
# translation is needed; the only structural differences are:
#   1. the trainer scans decoder layers while the rollout unrolls them
#      (`scan_layers: false` in configs/inference/vllm.yml), and
#   2. the rollout may pre-fuse MoE `wi_0`/`wi_1` into a single `wi`
#      (`prefuse_moe_weights`) and pad the intermediate dim for GMM_v2.

# Matches an unrolled layer attribute, e.g. "layers_7" or "layer_7".
_UNROLLED_LAYER_TOKEN = re.compile(r"^layers?_(\d+)$")

# Fallback filter for runtime state rather than transferable weights, used when
# the target state has been flattened past its nnx variable types. Prefix
# matching (not exact) so it also covers `cached_prefill_*` / `cached_ar_*`.
_NON_WEIGHT_PATH_PREFIXES = ("cache", "rngs", "intermediates")

_SUPPORTED_TARGET_FREE_DTYPES = frozenset({jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32)})

# Matches `tunix.rl.weight_sync.weight_utils.param_key` so rollout mesh
# shape keys pair identically with converter target keys.
_PARAM_PATH_COMPONENT_RE = re.compile(r"\[([^\]]*)\]|([^.\[\]]+)")
_FOLDED_INDEX_RE = re.compile(r"^(.+?)_(\d+)$")


def canonical_param_key(key: Union[str, Sequence[Any]]) -> str:
  """Returns the canonical dotted key matching Tunix `weight_utils.param_key`."""
  segments: List[str] = []
  if isinstance(key, str):
    raw_parts = [(bracketed or dotted).strip("'\"") for bracketed, dotted in _PARAM_PATH_COMPONENT_RE.findall(key)]
  else:
    raw_parts = [str(part).strip("'\"") for part in key]
  for component in raw_parts:
    if not component:
      continue
    folded = _FOLDED_INDEX_RE.match(component)
    segments.extend(folded.groups() if folded else (component,))
  while segments and segments[0] in ("base", "model"):
    segments.pop(0)
  if segments and segments[-1] == "value":
    segments.pop()
  return ".".join(segments)


def _require_int(value: Any, label: str, *, min_value: int) -> int:
  """Validates `value` as a non-bool integer >= `min_value`."""
  if isinstance(value, bool):
    raise ValueError(f"{label} must be an int >= {min_value}, got {value!r}")
  try:
    result = operator.index(value)
  except TypeError as exc:
    raise ValueError(f"{label} must be an int >= {min_value}, got {value!r}") from exc
  if result < min_value:
    raise ValueError(f"{label} must be >= {min_value}, got {result}")
  return result


def validate_replicate_max_bytes(replicate_max_bytes: int) -> int:
  """Validates and returns a non-negative integer `replicate_max_bytes` threshold."""
  return _require_int(replicate_max_bytes, "replicate_max_bytes", min_value=0)


def normalize_rollout_mesh_shapes(
    mesh_shapes: Optional[Mapping[str, Sequence[int]]],
) -> Optional[Dict[str, Tuple[int, ...]]]:
  """Normalizes and validates rollout per-weight mesh shapes keyed canonically."""
  if mesh_shapes is None:
    return None
  normalized: Dict[str, Tuple[int, ...]] = {}
  for raw_key, raw_mesh_shape in mesh_shapes.items():
    canon = canonical_param_key(raw_key)
    if not canon:
      continue
    dims = tuple(_require_int(d, f"Rollout mesh shape dim for {raw_key!r}", min_value=1) for d in raw_mesh_shape)
    prev = normalized.get(canon)
    if prev is not None and prev != dims:
      raise ValueError(f"Conflicting rollout mesh shapes for canonical key {canon!r}: {prev} vs {dims}")
    normalized[canon] = dims
  return normalized


def _pspec_mesh_shape(pspec: jax.sharding.PartitionSpec, trainer_mesh: jax.sharding.Mesh, rank: int) -> Tuple[int, ...]:
  """Logical shard count per tensor axis for `pspec` on `trainer_mesh`."""
  return tuple(int(_partition_size(pspec[dim] if dim < len(pspec) else None, trainer_mesh)) for dim in range(rank))


def _current_mesh_shape(shape: Tuple[int, ...], sharding: jax.sharding.NamedSharding) -> Optional[Tuple[int, ...]]:
  """Returns per-axis shard counts for `shape` under `sharding`, or None if uneven."""
  try:
    local = sharding.shard_shape(shape)
  except ValueError:
    return None
  if any(s <= 0 or g % s != 0 for g, s in zip(shape, local)):
    return None
  return tuple(int(g // s) for g, s in zip(shape, local))


def _has_explicit_mesh_axes(sharding: jax.sharding.NamedSharding) -> bool:
  """Returns True when `sharding.mesh` uses explicit sharding axes."""
  return any(t == jax.sharding.AxisType.Explicit for t in getattr(sharding.mesh, "axis_types", ()))


def _constrain_or_reshard(arr: Any, sharding: jax.sharding.NamedSharding) -> Any:
  """Reshards `arr` via `jax.sharding.reshard` on explicit meshes or `with_sharding_constraint` on auto meshes."""
  if _has_explicit_mesh_axes(sharding):
    return jax.sharding.reshard(arr, sharding)
  return jax.lax.with_sharding_constraint(arr, sharding)


def _triggers_tpu_compact_tile_bitcast_bug(shape: Tuple[int, ...], itemsize: int, mesh_shape: Tuple[int, ...]) -> bool:
  """Returns True for 3D+ 16-bit shards hitting an XLA TPU7x compact-tile bug.

  Under `compute_on("device_host")` D2H lowering on TPU7x, XLA post-optimization
  can emit an invalid `u16[...,8,1,256]{...:T(2,128)(2,1)} bitcast` (4x physical
  size mismatch against `bf16[...,1,256]{2,1,0}`) when a rank >= 3, 2-byte
  (bf16/fp16) local shard has `shard[-2] == 1` and `shard[-3] >= 8`.

  Args:
    shape: Global tensor shape.
    itemsize: Element size in bytes.
    mesh_shape: Per-dimension shard counts across the tensor axes.

  Returns:
    Whether the local shard geometry hits the TPU7x compact-tile bitcast bug.
  """
  if len(shape) < 3 or itemsize != 2:
    return False
  return (shape[-2] // mesh_shape[-2]) == 1 and (shape[-3] // mesh_shape[-3]) >= 8


def _subsets_with_product(
    pool: Sequence[Tuple[str, int]],
    target: int,
    axis_order: Mapping[str, int],
) -> List[Tuple[str, ...]]:
  """Returns subsets of `pool` whose sizes multiply to `target`, preferring fewer rightmost axes."""
  matches: List[Tuple[str, ...]] = []
  n = len(pool)

  def _dfs(idx: int, cur_prod: int, chosen: List[str]) -> None:
    if cur_prod == target:
      matches.append(tuple(chosen))
      return
    if idx == n or cur_prod > target:
      return
    name, sz = pool[idx]
    if target % (cur_prod * sz) == 0:
      chosen.append(name)
      _dfs(idx + 1, cur_prod * sz, chosen)
      chosen.pop()
    _dfs(idx + 1, cur_prod, chosen)

  _dfs(0, 1, [])
  matches.sort(key=lambda sub: (len(sub), -sum(axis_order[a] for a in sub)))
  return matches


def _assign_exact(
    targets: Sequence[Tuple[int, int]],
    pool: Sequence[Tuple[str, int]],
    axis_order: Mapping[str, int],
) -> Optional[Dict[int, Tuple[str, ...]]]:
  """Assigns disjoint subsets of `pool` to satisfy every `(dim, required_shards)` target."""
  if not targets:
    return {}
  dim, req = targets[0]
  for sub in _subsets_with_product(pool, req, axis_order):
    sub_set = set(sub)
    rem_pool = [item for item in pool if item[0] not in sub_set]
    rest = _assign_exact(targets[1:], rem_pool, axis_order)
    if rest is not None:
      rest[dim] = sub
      return rest
  return None


def _format_pspec(dim_axes: Sequence[Sequence[str]], axis_order: Mapping[str, int]) -> jax.sharding.PartitionSpec:
  """Builds a `PartitionSpec` with mesh axes ordered by `axis_order` on each tensor axis."""
  entries: List[Optional[Union[str, Tuple[str, ...]]]] = []
  for axes in dim_axes:
    ordered = tuple(sorted(axes, key=lambda a: axis_order[a]))
    if not ordered:
      entries.append(None)
    elif len(ordered) == 1:
      entries.append(ordered[0])
    else:
      entries.append(ordered)
  return jax.sharding.PartitionSpec(*entries)


def _compute_aligned_pspec(
    shape: Tuple[int, ...],
    itemsize: int,
    dst_mesh_shape: Sequence[int],
    trainer_mesh: jax.sharding.Mesh,
    *,
    replicate_max_bytes: int = DEFAULT_ALIGN_REPLICATE_MAX_BYTES,
    max_replicated_shard_bytes: int = DEFAULT_ALIGN_MAX_REPLICATED_SHARD_BYTES,
) -> Optional[jax.sharding.PartitionSpec]:
  """Computes a trainer-mesh `PartitionSpec` aligned to `dst_mesh_shape`.

  Aligns trainer sharding `T'` to rollout sharding `R` so Raiden transfers are
  fan-out-free (`T'_d % R_d == 0` for all `d`) and prefer contiguous inner axes
  (`T'_d == R_d` for `d > d_outer`):

  - For small tensors (`global_nbytes < replicate_max_bytes`), matches `R`
    directly and leaves unused trainer mesh axes replicated.
  - For large tensors (`global_nbytes >= replicate_max_bytes`), matches inner
    axes `d > d_outer` to `R_d` and places remaining trainer mesh axes onto
    `d_outer` (the first non-singleton axis). If leftover axes cannot fit on
    `d_outer` and per-shard size exceeds `max_replicated_shard_bytes`, leftover
    axes are absorbed onto divisible inner axes (preserving `T'_d % R_d == 0`,
    though striding those inner axes).
  - When no exact candidate exists or matching `dst[-2]` would emit a 3D+
    16-bit shard hitting the TPU7x compact-tile bitcast bug, relaxes axis `-2`
    to the largest divisor of `dst[-2]` keeping `shard[-2] >= 2` (or returns
    None if no safe alignment exists).

  Args:
    shape: Global tensor shape.
    itemsize: Element size in bytes.
    dst_mesh_shape: Rollout per-dimension shard counts.
    trainer_mesh: Physical trainer JAX mesh.
    replicate_max_bytes: Global byte threshold below which unused trainer axes
      stay replicated to match `dst_mesh_shape` directly.
    max_replicated_shard_bytes: Upper bound on per-shard byte size for partially
      replicated outer-axis placements.

  Returns:
    Aligned `PartitionSpec` on `trainer_mesh`, or None if no valid alignment
    exists (caller keeps the original sharding).
  """
  rank = len(shape)
  if rank == 0 or len(dst_mesh_shape) != rank or itemsize <= 0:
    return None
  dst = tuple(int(x) for x in dst_mesh_shape)
  if any(dst_shards <= 0 or dim_size <= 0 or (dim_size % dst_shards) != 0 for dim_size, dst_shards in zip(shape, dst)):
    return None

  axis_order = {name: idx for idx, name in enumerate(trainer_mesh.axis_names)}
  nontrivial = [
      (name, int(trainer_mesh.shape[name])) for name in trainer_mesh.axis_names if int(trainer_mesh.shape[name]) > 1
  ]
  if not nontrivial:
    if any(d != 1 for d in dst) or _triggers_tpu_compact_tile_bitcast_bug(shape, itemsize, (1,) * rank):
      return None
    return jax.sharding.PartitionSpec(*([None] * rank))

  nbytes = math.prod(shape) * itemsize

  def _solve_for_dst(target_dst: Tuple[int, ...]) -> Optional[jax.sharding.PartitionSpec]:
    if nbytes < replicate_max_bytes:
      small_targets = [(d, target_dst[d]) for d in range(rank - 1, -1, -1) if target_dst[d] > 1]
      exact = _assign_exact(small_targets, nontrivial, axis_order)
      if exact is not None:
        dim_axes: List[List[str]] = [[] for _ in range(rank)]
        for d, axes in exact.items():
          dim_axes[d] = list(axes)
        return _format_pspec(dim_axes, axis_order)

    d_outer = next((d for d, s in enumerate(shape) if s > 1), 0)
    inner_targets = [(d, target_dst[d]) for d in range(rank - 1, d_outer, -1) if target_dst[d] > 1]
    inner_assign = _assign_exact(inner_targets, nontrivial, axis_order)
    if inner_assign is None:
      return None

    used: set[str] = set()
    for axes in inner_assign.values():
      used.update(axes)
    rem_pool = [(name, sz) for name, sz in nontrivial if name not in used]

    # Pick the largest-product subset of `rem_pool` for `d_outer` that is both a
    # multiple of `target_dst[d_outer]` and divides `shape[d_outer]`.
    def _search_outer(
        idx: int, cur_prod: int, chosen: Tuple[str, ...]
    ) -> Optional[Tuple[int, int, int, Tuple[str, ...]]]:
      if idx == len(rem_pool):
        if cur_prod % target_dst[d_outer] == 0 and shape[d_outer] % cur_prod == 0:
          score = (cur_prod, -len(chosen), -sum(axis_order[a] for a in chosen))
          return (*score, chosen)
        return None
      name, sz = rem_pool[idx]
      best: Optional[Tuple[int, int, int, Tuple[str, ...]]] = None
      if shape[d_outer] % (cur_prod * sz) == 0:
        best = _search_outer(idx + 1, cur_prod * sz, chosen + (name,))
      without_axis = _search_outer(idx + 1, cur_prod, chosen)
      if without_axis is not None and (best is None or without_axis[:3] > best[:3]):
        best = without_axis
      return best

    best_outer = _search_outer(0, 1, ())
    if best_outer is None:
      return None

    outer_prod, _, _, outer_axes = best_outer
    dim_axes = [[] for _ in range(rank)]
    current_ways = [1] * rank
    for d, axes in inner_assign.items():
      dim_axes[d] = list(axes)
      current_ways[d] = target_dst[d]
    dim_axes[d_outer] = list(outer_axes)
    current_ways[d_outer] = outer_prod

    outer_set = set(outer_axes)
    leftover = [(name, sz) for name, sz in rem_pool if name not in outer_set]
    if not leftover:
      return _format_pspec(dim_axes, axis_order)

    shard_bytes = nbytes // math.prod(current_ways)
    if nbytes < replicate_max_bytes or shard_bytes <= max_replicated_shard_bytes:
      return _format_pspec(dim_axes, axis_order)

    for name, sz in sorted(leftover, key=lambda item: (-item[1], axis_order[item[0]])):
      for d in range(d_outer + 1, rank):
        if shape[d] % (current_ways[d] * sz) == 0:
          dim_axes[d].append(name)
          current_ways[d] *= sz
          break

    if (nbytes // math.prod(current_ways)) > max_replicated_shard_bytes:
      return None
    return _format_pspec(dim_axes, axis_order)

  candidate = _solve_for_dst(dst)
  if candidate is not None and not _triggers_tpu_compact_tile_bitcast_bug(
      shape, itemsize, _pspec_mesh_shape(candidate, trainer_mesh, rank)
  ):
    return candidate

  if rank >= 3 and itemsize == 2 and dst[-2] > 1 and shape[-2] >= 2:
    for relaxed_m2 in range(dst[-2] - 1, 0, -1):
      if dst[-2] % relaxed_m2 != 0 or (shape[-2] // relaxed_m2) < 2:
        continue
      relaxed = _solve_for_dst(dst[:-2] + (relaxed_m2, dst[-1]))
      if relaxed is not None and not _triggers_tpu_compact_tile_bitcast_bug(
          shape, itemsize, _pspec_mesh_shape(relaxed, trainer_mesh, rank)
      ):
        return relaxed

  return None


# Modules whose `kernel` belongs to an `nnx.Conv`, not a DenseGeneral (e.g. GDN `conv1d`, Engram `short_conv.conv`,
# audio `conv2d1`, vision `patch_embed.proj`, Gemma3 vision `embedding`). Target-free conversion cannot see module
# types, so it matches their names; the rollout allocates no `kernel_scale` for them.
_NON_DENSE_KERNEL_MODULE = re.compile(r"conv|^patch_embed$|^embedding$", re.IGNORECASE)


def _pads_last_moe_axis(last_key: str, unrolled_ndim: int) -> bool:
  """Whether target-free conversion pads this MoE leaf's last (intermediate) axis to `padded_base_moe_mlp_dim`.

  `wi_0`/`wi_1`/`wi` weights, and the per-channel or block-wise `(E, K, N)` scales of a pre-quantized trainer
  (zero-padded like their weights; 1D per-expert `(E,)` scales have no intermediate axis).
  """
  return last_key in ("wi_0", "wi_1", "wi") or (last_key in ("wi_0_scale", "wi_1_scale") and unrolled_ndim == 3)


# Decoder blocks whose gated MLPs are not `MlpBlock`s (e.g. Kimi's `KimiDenseMLP`, which also names its projections
# `wi_0`/`wi_1`): `linears.fuse_model_mlp_wi` never fuses them, so target-free conversion must keep them split.
_DECODER_BLOCKS_WITHOUT_FUSABLE_MLP = frozenset({"kimi_linear"})


def _target_free_fuses_mlp_wi(config: Any) -> bool:
  """Whether target-free conversion emits fused `wi` for `wi_0`/`wi_1` pairs, matching the rollout adapter."""
  decoder_block = getattr(config, "decoder_block", None)
  decoder_block = getattr(decoder_block, "value", decoder_block)
  return rollout_fuses_mlp_wi(config) and decoder_block not in _DECODER_BLOCKS_WITHOUT_FUSABLE_MLP


def _cast_target_free_floating_leaf(val: Any, target_dtype: Any, path: str) -> Any:
  """Casts floating-point leaves to `target_dtype`, leaving non-floating leaves untouched."""
  if target_dtype is None or not hasattr(val, "dtype"):
    return val
  # FP8/FP4 weights of a pre-quantized trainer pass through unchanged with their `*_scale` leaves, which keep their
  # (float32) dtype as in the rollout model.
  if not jnp.issubdtype(val.dtype, jnp.floating) or is_quantized_weight_dtype(val.dtype) or path.endswith("_scale"):
    return val
  return _apply_dtype_cast(val, target_dtype, path)


@dataclasses.dataclass(frozen=True)
class _PlanEntry:
  """One target leaf and how to produce it from the source tree."""

  target_key: Tuple[Any, ...]
  source_keys: Tuple[Tuple[Any, ...], ...]
  # Index along the scan axis, or None when the source is already per-layer.
  slice_index: Optional[int]
  op: str  # "identity" | "slice" | "fuse_moe"
  local_index: Optional[int] = None


@dataclasses.dataclass(frozen=True)
class _PlanGroup:
  """Every target leaf produced from one source parameter, in one operation.

  The unrolled rollout reads N layers out of a single scanned trainer
  parameter. Executing that per target leaf means N slices, N alignments and
  -- for MoE -- N separate fuse programs against the same operand. Grouping
  lets the whole scanned tensor be cast, aligned and fused once, with the
  per-layer arrays falling out of a single unstack.

  `targets` is ordered by `slice_index`, but is *not* assumed dense: a
  trainer may legitimately have blocks that no rollout layer reads, so the
  slice index is carried explicitly rather than inferred from position.
  """

  source_keys: Tuple[Tuple[Any, ...], ...]
  op: str  # "identity" | "slice" | "fuse_moe"
  # (slice_index, target_key) pairs. slice_index is None only for "identity".
  targets: Tuple[Tuple[Optional[int], Tuple[Any, ...]], ...]
  # Dot-joined source path, precomputed for diagnostics and for the
  # leaf-name check inside `_align_per_axis`.
  source_path: str
  quantize_to_fp8: bool = False
  quantize_to_fp4: bool = False
  local_index: Optional[int] = None
  # `rollout_fp8_full`: a non-MoE DenseGeneral `kernel` quantized to FP8 alongside its `kernel_scale`.
  quantize_dense_to_fp8: bool = False

  @property
  def is_quantized(self) -> bool:
    """Whether this group emits FP8/FP4 MoE weights or FP8 dense kernels plus `*_scale` leaves."""
    return self.quantize_to_fp8 or self.quantize_to_fp4 or self.quantize_dense_to_fp8


def _is_expert_tensor(val: Any, is_nested: bool, is_scanned: bool = True) -> bool:
  """Returns True if the tensor's unrolled shape has rank 3 (experts, in_dim, out_dim)."""
  unrolled_ndim = val.ndim - (2 if is_nested else (1 if is_scanned else 0))
  return unrolled_ndim == 3


@functools.partial(jax.jit, static_argnames=("scan_axis", "is_scale"))
def _fuse_and_unstack_mlp(wi_0, wi_1, scan_axis: int, is_scale: bool) -> Tuple[jax.Array, ...]:
  """Unstacks scanned `MlpBlock` `wi_0` / `wi_1` leaves and stacks each block into the fused `wi` layout."""
  return tuple(
      stack_mlp_wi_leaves((w0, w1), is_scale=is_scale)
      for w0, w1 in zip(jnp.unstack(wi_0, axis=scan_axis), jnp.unstack(wi_1, axis=scan_axis))
  )


def _fused_mlp_leaf_shape(leaf_shape: Tuple[int, ...], is_scale: bool) -> Tuple[int, ...]:
  """The fused `wi` shape `stack_mlp_wi_leaves` gives for two unscanned leaves of shape `leaf_shape`."""
  dummy = jax.ShapeDtypeStruct(leaf_shape, jnp.float32)
  return jax.eval_shape(lambda a, b: stack_mlp_wi_leaves((a, b), is_scale=is_scale), dummy, dummy).shape


def _check_fused_mlp_scale_target(tgt_key, tgt_val, source_keys) -> None:
  """Rejects fusing two per-branch `wi_0` / `wi_1` scales into one per-tensor `()` scale.

  The kernels are stacked without rescaling, so a single shared scale would silently rescale the branch with the
  smaller scale. (Quantizing the fused kernel itself to one scale is fine; its sources are kernels, not scales.)
  """
  is_scale_to_scale = str(tgt_key[-1]).endswith("_scale") and all(str(k[-1]).endswith("_scale") for k in source_keys)
  if is_scale_to_scale and not tuple(getattr(tgt_val, "shape", ())):
    raise ConversionPlanError(
        f"Cannot fuse {', '.join('.'.join(map(str, k)) for k in source_keys)} into the per-tensor scale "
        f"{'.'.join(map(str, tgt_key))}: the fused wi needs one scale per branch. Give the rollout per-channel or "
        "block-wise FP8 scales (e.g. fuse the rollout's split wi_0/wi_1 in place with rollout_fused_mlp, which keeps "
        "a (1, 2, 1) scale) or keep the rollout's wi_0/wi_1 split."
    )


def _group_plan(
    plan: List[_PlanEntry],
    fp8_moe: bool = False,
    src_flat: Optional[Mapping[Tuple[Any, ...], Any]] = None,
    fp4_moe: bool = False,
    fp8_full: bool = False,
) -> List[_PlanGroup]:
  """Collapses per-leaf plan entries into one group per source parameter.

  Entries are grouped by `(source_keys, op, local_index)`. Target shape is
  deliberately *not* part of the key: every rollout layer reading a given
  scanned source must share a shape, and if two did not, the bulk unstack would
  produce the wrong shape for one of them -- which `convert()`'s post-execution
  shape check catches loudly rather than silently writing incorrect weights.

  A group whose sources are trainer `*_scale` leaves, or whose MoE source weight is already FP8/FP4, is passed
  through unchanged: the trainer already holds the quantized weight and its scale.
  """
  _reject_fp8_and_fp4_moe(fp8_moe, fp4_moe)
  is_quantized_moe = fp8_moe or fp4_moe
  quant_label = "FP4" if fp4_moe else "FP8"
  flag_label = "fp4_moe" if fp4_moe else "fp8_moe"
  grouped: Dict[Tuple[Any, ...], List[_PlanEntry]] = {}
  order: List[Tuple[Any, ...]] = []
  for entry in plan:
    key = (entry.source_keys, entry.op, entry.local_index)
    if key not in grouped:
      grouped[key] = []
      order.append(key)
    grouped[key].append(entry)

  groups: List[_PlanGroup] = []
  for key in order:
    entries = grouped[key]
    source_keys, op, local_index = key
    source_path = ".".join(map(str, source_keys[0]))
    source_is_scale = all(str(k[-1]).endswith("_scale") for k in source_keys)
    has_scale_target = not source_is_scale and any(str(e.target_key[-1]).endswith("_scale") for e in entries)
    is_prequantized = False
    if src_flat is not None and source_keys[0] in src_flat:
      val = src_flat[source_keys[0]]
      is_nested = local_index is not None
      is_scanned = op in ("slice", "fuse_moe", "fuse_mlp")
      is_expert = _is_expert_tensor(val, is_nested=is_nested, is_scanned=is_scanned)
      is_moe_weight = (
          not source_is_scale
          and is_expert
          and (op == "fuse_moe" or str(source_keys[0][-1]) in ("wi", "wi_0", "wi_1", "wo"))
      )
      is_prequantized = is_quantized_weight_dtype(val.dtype)
    else:
      if is_quantized_moe:
        raise ConversionPlanError(f"Cannot classify expert tensor {source_path} without src_flat.")
      is_moe_weight = False
    is_dense_kernel = not is_moe_weight and str(source_keys[0][-1]) == "kernel"
    if is_prequantized and (is_moe_weight or is_dense_kernel):
      if has_scale_target:
        raise ConversionPlanError(
            f"Trainer weight {source_path} is already quantized, but the trainer has no `*_scale` leaf for the "
            "rollout's scale target."
        )
      is_moe_weight = is_dense_kernel = False
    quantize_dense = has_scale_target and is_dense_kernel and fp8_full
    if has_scale_target and not quantize_dense:
      dense_hint = " Set rollout_fp8_full to quantize DenseGeneral kernels." if is_dense_kernel else ""
      if not is_quantized_moe:
        raise ConversionPlanError(
            f"Rollout expects an {quant_label} scale for {source_path}, but {flag_label} is False.{dense_hint}"
        )
      if not is_moe_weight:
        raise ConversionPlanError(
            f"Rollout expects an {quant_label} scale for {source_path}, which is not an "
            f"{quant_label}-quantized MoE expert weight.{dense_hint}"
        )
    if is_quantized_moe and is_moe_weight and not has_scale_target:
      raise ConversionPlanError(
          f"Converter has {flag_label}=True for {source_path}, but rollout target "
          f"state has no corresponding {quant_label} scale."
      )
    groups.append(
        _PlanGroup(
            source_keys=source_keys,
            op=op,
            local_index=local_index,
            targets=tuple(
                (e.slice_index, e.target_key)
                # `identity` entries carry no index; -1 keeps the sort key
                # totally ordered so None is never compared against an int
                # (or against another None).
                for e in sorted(
                    entries,
                    key=lambda e: -1 if e.slice_index is None else e.slice_index,
                )
            ),
            source_path=source_path,
            quantize_to_fp8=bool(fp8_moe and is_moe_weight),
            quantize_to_fp4=bool(fp4_moe and is_moe_weight),
            quantize_dense_to_fp8=quantize_dense,
        )
    )
  return groups


def _last_group_reading(groups: List[_PlanGroup]) -> Dict[Tuple[Any, ...], int]:
  """Maps each source key to the index of the last group that reads it.

  A nested `local_layers` source feeds one group per cycle slot, so it can only
  be released once the last of those groups has run.
  """
  last: Dict[Tuple[Any, ...], int] = {}
  for idx, group in enumerate(groups):
    for key in group.source_keys:
      last[key] = idx
  return last


def _quantize_moe_targets(
    group: _PlanGroup,
    per_block,
    moe_weight_block_size: Optional[int] = None,
) -> List[Tuple[Tuple[Any, ...], Any]]:
  """Returns (target_key, array) pairs for an FP8/FP4 group: each block's quantized weight or its scale.

  A block feeds both a weight and a `_scale` target, so quantize it once and hand out both halves.
  FP8 uses per-channel scales; FP4 uses per-channel or, with `moe_weight_block_size`, K-block scales.
  """
  if group.quantize_to_fp4:
    quant_kwargs = {"weight_dtype": jnp.float4_e2m1fn, "block_size": moe_weight_block_size}
  else:
    quant_kwargs = {}
  quantized = {
      idx: quantize_weight_per_channel(per_block[0 if idx is None else idx], channel_axis=2, **quant_kwargs)
      for idx in dict.fromkeys(idx for idx, _ in group.targets)
  }
  return [
      (tgt_key, quantized[idx][1] if str(tgt_key[-1]).endswith("_scale") else quantized[idx][0])
      for idx, tgt_key in group.targets
  ]


def _quantize_dense_targets(
    group: _PlanGroup,
    per_block,
    scale_shape: Tuple[int, ...],
    weight_dtype: Any = jnp.float8_e4m3fn,
) -> List[Tuple[Tuple[Any, ...], Any]]:
  """Returns (target_key, array) pairs for a `rollout_fp8_full` DenseGeneral group: FP8 `kernel` or `kernel_scale`.

  `scale_shape` is the rollout `kernel_scale` shape (per-tensor `()`, block-wise or broadcastable per-channel).
  `identity` groups carry a single block under slice index None.
  """
  quantized = {
      idx: quantize_weight_for_scale(per_block[0 if idx is None else idx], scale_shape, weight_dtype)
      for idx in dict.fromkeys(idx for idx, _ in group.targets)
  }
  return [
      (tgt_key, quantized[idx][1] if str(tgt_key[-1]).endswith("_scale") else quantized[idx][0])
      for idx, tgt_key in group.targets
  ]


def _dense_fp8_scale_shape(kernel_shape: Sequence[int], block_size: Union[None, int, Sequence[int]]) -> Tuple[int, ...]:
  """The `kernel_scale` shape an FP8 `DenseGeneral` allocates: block-wise for `weight_block_size`, else per-tensor.

  Mirrors `DenseGeneral.__init__` so target-free conversion emits the leaf shape the rollout model expects.
  """
  if block_size is None:
    return ()
  if isinstance(block_size, int):
    block_sizes = (block_size,) * len(kernel_shape)
  elif len(block_size) == len(kernel_shape):
    block_sizes = tuple(block_size)
  else:
    block_sizes = (block_size[0],) * len(kernel_shape)
  return tuple(d if d < b else d // b for d, b in zip(kernel_shape, block_sizes))


def _reject_fp8_and_fp4_moe(fp8_moe: bool, fp4_moe: bool) -> None:
  """Raises if both FP8 and FP4 routed-MoE quantization are requested: each group can only hold one format."""
  if fp8_moe and fp4_moe:
    raise ValueError(
        "Cannot enable both fp8_moe and fp4_moe on the same converter (e.g. moe_quant_dtype and rollout_moe_dtype "
        "set to different quantized dtypes, or an explicit fp8_moe=/fp4_moe= override against the config)."
    )


def _config_fp4_moe(config) -> bool:
  """Whether `config` asks for FP4 routed-MoE weights on the trainer or the rollout side."""
  return moe_dtype_is(config, "moe_quant_dtype", "fp4") or moe_dtype_is(config, "rollout_moe_dtype", "fp4")


class ConversionPlanError(ValueError):
  """Raised when the source and target trees cannot be fully reconciled."""


def _is_non_weight_path(key_tuple: Tuple[Any, ...]) -> bool:
  return any(isinstance(part, str) and part.lstrip("_").startswith(_NON_WEIGHT_PATH_PREFIXES) for part in key_tuple)


def _non_param_paths(state: Any) -> frozenset:
  """Paths in `state` held by an nnx variable that is not a Param.

  Preferred over `_is_non_weight_path`: KV caches, RNG state and intermediates
  are distinguished by their variable type, which is exact, where a name-based
  filter is guesswork. Returns an empty set when the target has already been
  reduced to plain arrays, in which case the name filter is all we have.
  """
  flat_state = getattr(state, "flat_state", None)
  if flat_state is None or not callable(flat_state):
    return frozenset()
  return frozenset(tuple(path) for path, var in flat_state() if not isinstance(var, nnx.Param))


def _find_unrolled_layer(key_tuple: Tuple[Any, ...]) -> Tuple[int, int, int]:
  """Locates an unrolled layer index in a target key.

  Handles both spellings MaxText produces: a fused attribute name
  (`("decoder", "layers_7", ...)`, from `_create_and_register_layer`) and a
  container plus index (`("decoder", "layers", 7, ...)`, from `nnx.List`).

  Returns:
    `(layer_index, prefix_len, suffix_start)` where the source key is rebuilt
    as `key[:prefix_len] + <scanned container> + key[suffix_start:]`, or
    `(-1, -1, -1)` when the key is not inside a decoder layer.
  """
  for i, part in enumerate(key_tuple):
    if isinstance(part, str):
      match = _UNROLLED_LAYER_TOKEN.match(part)
      if match:
        return int(match.group(1)), i, i + 1
      if part.isdigit() and i > 0 and key_tuple[i - 1] in ("layers", "layer"):
        return int(part), i - 1, i + 1
    elif isinstance(part, int) and i > 0 and key_tuple[i - 1] in ("layers", "layer"):
      return part, i - 1, i + 1
  return -1, -1, -1


def _summarize_tree_placement(flat: Mapping[Tuple[Any, ...], Any]) -> str:
  """Device-id span covering every leaf of a flattened tree.

  Used by the debug path to state up front which half of a split Pathways
  cluster each tree lives on, so a per-entry log line that falls outside its
  tree's span stands out.
  """
  ids = set()
  for v in flat.values():
    ids.update(_device_ids(v))
  if not ids:
    return "[unknown]"
  return f"[{min(ids)}..{max(ids)}]({len(ids)})"


class MaxTextToMaxTextConverter:
  """Structural converter for the direct (no-op mappings) sync path.

  The mapping between the scanned trainer tree and the unrolled rollout tree
  is fully determined by the model config, so the plan is derived once and
  reused for every subsequent weight sync.

  Execution is **grouped by source parameter**, not by target leaf. All N
  rollout layers that read one scanned trainer parameter are produced by a
  single cast + align + (for MoE) fuse, with the per-layer arrays falling out
  of one unstack. Running per target leaf instead would re-slice the same
  operand N times and, for MoE, dispatch N independent fuse programs -- on a
  48-layer model that is hundreds of extra dispatches and N sets of padded
  intermediates rather than one.

  When `target_state` is provided, the rollout's shapes, shardings, and dtypes
  all come from `target_state` at convert time. In target-free mode
  (`target_state=None`), rollout conversion settings (`prefuse_moe_weights`,
  `padded_base_moe_mlp_dim`, `rollout_weight_dtype` / `weight_dtype`, and TP
  sizes) are resolved from explicit constructor arguments or `config`.

  Args:
    config: The MaxText config describing the **trainer's** layer structure
      (`num_decoder_layers`, `inhomogeneous_layer_cycle_interval`,
      `param_scan_axis`) and fallback target-free conversion settings
      (`rollout_weight_dtype`, `weight_dtype`, `prefuse_moe_weights`,
      `padded_base_moe_mlp_dim`).
    moe_fused_layout: See `MoEFusedLayout`.
    allow_unused_source_keys: Source leaves permitted to have no target, as
      dot-joined substrings (e.g. a vision tower present only in the trainer).
    debug: Logs the placement of every operand and forces each conversion
      group to complete before the next is dispatched. Off by default because
      the barrier serializes what is otherwise a pipelined sync; turn it on
      to attribute a device/sharding failure to a specific parameter. The
      barrier is per *source parameter*, which is the granularity that
      matters -- shape and sharding are properties of the source, so every
      layer reading it fails or succeeds together.
    target_dtype: Optional target dtype for target-free weight conversion. When
      `None`, falls back to `config.rollout_weight_dtype` and then
      `config.weight_dtype`.
    fp8_full: Full-model FP8 rollout (`config.rollout_fp8_full` when None):
      besides the FP8 routed-MoE experts (`fp8_moe`), every DenseGeneral
      `kernel` with a rollout `kernel_scale` is quantized to FP8. Target-free
      conversion emits a `kernel_scale` (per-tensor, or block-wise for
      `weight_block_size`) for each kernel not matched by
      `common_types.is_module_unquantized(config, ..., fp8=True)`. It does not
      support `fp8_dense_per_channel` (raises; pass the rollout target_state).
    fuse_mlp: Whether target-free conversion fuses MlpBlock `wi_0`/`wi_1`
      into the rollout's `wi`; when None, the adapter's condition
      (`convert_utils.rollout_fuses_mlp_wi`). With a target state, the
      rollout's own layout decides.
  """

  def __init__(
      self,
      config: Any,
      tp: int = 1,
      moe_fused_layout: str = MoEFusedLayout.PER_SHARD_INTERLEAVE,
      allow_unused_source_keys: Tuple[str, ...] = (),
      debug: bool = False,
      prefuse_moe_weights: Optional[bool] = None,
      target_dtype: Optional[Any] = None,
      fp8_moe: Optional[bool] = None,
      fp4_moe: Optional[bool] = None,
      kv_tp_size: Optional[int] = None,
      moe_mlp_tp_size: Optional[int] = None,
      fp8_full: Optional[bool] = None,
      fuse_mlp: Optional[bool] = None,
  ):
    self.config = config
    self.tp = resolve_rollout_tp(config, tp)
    self.kv_tp_size = kv_tp_size if kv_tp_size is not None else (config.kv_tp_size or self.tp)
    self.moe_mlp_tp_size = moe_mlp_tp_size if moe_mlp_tp_size is not None else (config.moe_mlp_tp_size or self.tp)
    self.fp8_full = fp8_full if fp8_full is not None else config.rollout_fp8_full
    # `rollout_fp8_full` implies FP8 routed-MoE experts, as `rollout_moe_dtype='fp8'` does.
    self.fp8_moe = fp8_moe if fp8_moe is not None else bool(config.fp8_moe or config.rollout_fp8_moe or self.fp8_full)
    self.fp4_moe = fp4_moe if fp4_moe is not None else _config_fp4_moe(config)
    _reject_fp8_and_fp4_moe(self.fp8_moe, self.fp4_moe)
    self.moe_weight_block_size = getattr(config, "moe_weight_block_size", None)
    self.dense_fp8_block_size = config.weight_block_size if self.fp8_full else None
    self.moe_fused_layout = moe_fused_layout
    self.allow_unused_source_keys = allow_unused_source_keys
    self.debug = debug
    if prefuse_moe_weights is not None:
      self.prefuse_moe_weights = prefuse_moe_weights
    else:
      self.prefuse_moe_weights = getattr(config, "prefuse_moe_weights", False)
    # Target-free conversion fuses MlpBlock wi_0/wi_1 into wi exactly when the rollout adapter does, also when the
    # trainer itself keeps fused_mlp=False (its parameter tree and checkpoints stay split).
    self.fuse_mlp = fuse_mlp if fuse_mlp is not None else _target_free_fuses_mlp_wi(config)
    self.padded_base_moe_mlp_dim = getattr(config, "padded_base_moe_mlp_dim", None)
    self.compute_dtype = normalize_dtype(config.dtype)
    cfg_rollout_dtype = getattr(config, "rollout_weight_dtype", None) or None
    if target_dtype is not None:
      self.target_dtype = target_dtype
    elif cfg_rollout_dtype is not None:
      self.target_dtype = cfg_rollout_dtype
    else:
      # A quantized (FP8/FP4) trainer `weight_dtype` is not a cast target: quantized leaves pass through with their
      # scales, and the unquantized ones (norms, logits, ...) keep the trainer's compute dtype.
      cfg_weight_dtype = getattr(config, "weight_dtype", None)
      if cfg_weight_dtype is not None and is_quantized_weight_dtype(cfg_weight_dtype):
        cfg_weight_dtype = getattr(config, "dtype", None)
      self.target_dtype = cfg_weight_dtype

    self.base_num_kv_heads = getattr(config, "base_num_kv_heads", None) or getattr(config, "num_kv_heads", None)
    self.kv_replication = 1
    if self.base_num_kv_heads is not None and self.kv_tp_size > self.base_num_kv_heads:
      if self.kv_tp_size % self.base_num_kv_heads != 0:
        raise ValueError(
            f"kv_tp_size ({self.kv_tp_size}) must be divisible by base_num_kv_heads ({self.base_num_kv_heads})."
        )
      self.kv_replication = self.kv_tp_size // self.base_num_kv_heads

    self.cycle = int(getattr(config, "inhomogeneous_layer_cycle_interval", 1) or 1)
    self.num_decoder_layers = int(config.num_decoder_layers)
    if self.num_decoder_layers % self.cycle:
      raise ConversionPlanError(
          f"num_decoder_layers ({self.num_decoder_layers}) is not a multiple of "
          f"inhomogeneous_layer_cycle_interval ({self.cycle}); the scanned "
          "block structure cannot be unrolled unambiguously."
      )
    self.num_blocks = self.num_decoder_layers // self.cycle
    self.scan_axis = int(getattr(config, "param_scan_axis", 1))

    self._plan: Optional[List[_PlanEntry]] = None
    self._groups: Optional[List[_PlanGroup]] = None
    self._compiled_target_free_groups: Dict[Tuple[int, Optional[int], Any], Callable[..., Tuple[jax.Array, ...]]] = {}
    self._compiled_aligned_target_free_groups: Dict[Any, Callable[..., Tuple[jax.Array, ...]]] = {}
    self._rollout_mesh_shapes: Optional[Dict[str, Tuple[int, ...]]] = None
    self._align_replicate_max_bytes: int = DEFAULT_ALIGN_REPLICATE_MAX_BYTES
    self._jit_reshard_fns: Dict[jax.sharding.NamedSharding, Callable[..., Any]] = {}
    self._jit_unstack_aligned_fns: Dict[Any, Callable[..., Tuple[Any, ...]]] = {}
    self._alignment_summary_logged: bool = False

    logging.info(
        "MaxTextToMaxTextConverter: %d layers, cycle=%d, %d scanned blocks, "
        "scan_axis=%d, moe_fused_layout=%s, prefuse_moe=%s, padded_moe_dim=%s, "
        "kv_tp_size=%d, moe_mlp_tp_size=%d, kv_replication=%d",
        self.num_decoder_layers,
        self.cycle,
        self.num_blocks,
        self.scan_axis,
        self.moe_fused_layout,
        self.prefuse_moe_weights,
        self.padded_base_moe_mlp_dim,
        self.kv_tp_size,
        self.moe_mlp_tp_size,
        self.kv_replication,
    )

  def _resolve_target_dtype(self):
    return normalize_dtype(self.target_dtype)

  def set_rollout_mesh_shapes(
      self,
      mesh_shapes: Optional[Mapping[str, Sequence[int]]],
      *,
      replicate_max_bytes: int = DEFAULT_ALIGN_REPLICATE_MAX_BYTES,
  ) -> None:
    """Configures rollout per-weight mesh shapes for trainer-side ICI alignment."""
    validated_max_bytes = validate_replicate_max_bytes(replicate_max_bytes)
    normalized = normalize_rollout_mesh_shapes(mesh_shapes)
    if (normalized, validated_max_bytes) == (self._rollout_mesh_shapes, self._align_replicate_max_bytes):
      return
    self._align_replicate_max_bytes = validated_max_bytes
    self._rollout_mesh_shapes = normalized
    self._compiled_target_free_groups.clear()
    self._compiled_aligned_target_free_groups.clear()
    self._jit_reshard_fns.clear()
    self._jit_unstack_aligned_fns.clear()
    self._alignment_summary_logged = False
    if normalized is not None:
      logging.info(
          "MaxTextToMaxTextConverter: configured rollout mesh shapes for %d parameter(s) (replicate_max_bytes=%d).",
          len(normalized),
          self._align_replicate_max_bytes,
      )

  def _lookup_dst_mesh_shape(self, tgt_key: Tuple[Any, ...]) -> Optional[Tuple[int, ...]]:
    if not self._rollout_mesh_shapes:
      return None
    return self._rollout_mesh_shapes.get(canonical_param_key(tgt_key))

  def _resolve_aligned_sharding(
      self,
      unrolled_shape: Tuple[int, ...],
      itemsize: int,
      tgt_key: Tuple[Any, ...],
      sharding: Any,
      *,
      current_unrolled_mesh_shape: Optional[Tuple[int, ...]] = None,
      scan_axis_sharded: bool = False,
  ) -> Optional[jax.sharding.NamedSharding]:
    """Returns a target `NamedSharding` if resharding is needed, else None."""
    if not self._rollout_mesh_shapes or not isinstance(sharding, jax.sharding.NamedSharding):
      return None
    dst_mesh_shape = self._lookup_dst_mesh_shape(tgt_key)
    if dst_mesh_shape is None:
      return None
    aligned_pspec = _compute_aligned_pspec(
        unrolled_shape,
        itemsize,
        dst_mesh_shape,
        sharding.mesh,
        replicate_max_bytes=self._align_replicate_max_bytes,
    )
    if aligned_pspec is None:
      return None
    target_mesh_shape = _pspec_mesh_shape(aligned_pspec, sharding.mesh, len(unrolled_shape))
    if not scan_axis_sharded and current_unrolled_mesh_shape == target_mesh_shape:
      return None
    return jax.sharding.NamedSharding(sharding.mesh, aligned_pspec, memory_kind=sharding.memory_kind)

  def _jit_reshard(self, arr: Any, out_sharding: jax.sharding.NamedSharding) -> Any:
    """Reshards `arr` to `out_sharding` using a cached JIT executable."""
    if isinstance(arr, jax.ShapeDtypeStruct):
      return jax.ShapeDtypeStruct(arr.shape, arr.dtype, sharding=out_sharding)
    fn = self._jit_reshard_fns.get(out_sharding)
    if fn is None:
      if _has_explicit_mesh_axes(out_sharding):
        fn = jax.jit(lambda x: jax.sharding.reshard(x, out_sharding))
      else:
        fn = jax.jit(lambda x: x, out_shardings=out_sharding)
      self._jit_reshard_fns[out_sharding] = fn
    return fn(arr)

  def _jit_unstack_aligned(
      self,
      arr: Any,
      axis: int,
      out_sharding: jax.sharding.NamedSharding,
  ) -> Tuple[Any, ...]:
    """Unstacks a scanned tensor along `axis` with one bulk ICI reshard before slicing."""
    norm_axis = axis % arr.ndim
    num_blocks = arr.shape[norm_axis]
    scanned_sharding = _scanned_sharding_from_per_layer(out_sharding, norm_axis)
    cache_key = (norm_axis, num_blocks, scanned_sharding, out_sharding)
    fn = self._jit_unstack_aligned_fns.get(cache_key)
    if fn is None:

      def _unstack(x):
        x = _constrain_or_reshard(x, scanned_sharding)
        return tuple(jnp.unstack(x, axis=norm_axis))

      if _has_explicit_mesh_axes(out_sharding):
        fn = jax.jit(_unstack)
      else:
        fn = jax.jit(_unstack, out_shardings=(out_sharding,) * num_blocks)
      self._jit_unstack_aligned_fns[cache_key] = fn
    return fn(arr)

  def _maybe_reshard_leaf(self, arr: Any, tgt_key: Tuple[Any, ...], *, src_sharding: Any = None) -> Any:
    """Reshards `arr` over trainer ICI to align with rollout sharding if configured."""
    if not self._rollout_mesh_shapes:
      return arr
    sharding = getattr(arr, "sharding", None)
    if sharding is None:
      sharding = src_sharding
    if not isinstance(sharding, jax.sharding.NamedSharding):
      return arr
    shape = tuple(int(d) for d in arr.shape)
    is_abstract = isinstance(arr, jax.ShapeDtypeStruct)
    current_mesh_shape = None if is_abstract else _current_mesh_shape(shape, sharding)
    if not is_abstract and current_mesh_shape is None:
      return arr
    aligned = self._resolve_aligned_sharding(
        shape,
        int(jnp.dtype(arr.dtype).itemsize),
        tgt_key,
        sharding,
        current_unrolled_mesh_shape=current_mesh_shape,
    )
    if aligned is None:
      return arr
    return self._jit_reshard(arr, aligned)

  def _reshard_outputs(
      self,
      pairs: Sequence[Tuple[Tuple[Any, ...], Any]],
      *,
      scales_only: bool = False,
      src_sharding: Any = None,
  ) -> List[Tuple[Tuple[Any, ...], Any]]:
    """Reshards converted `(target_key, array)` pairs when rollout mesh shapes are set.

    For FP8/FP4 MoE groups (`scales_only=True`), expert weight tensors stay in their
    trainer sharding to avoid all-to-all across large expert arrays; only tiny
    per-channel `*_scale` tensors reshard to eliminate micro-stride fan-out.

    Args:
      pairs: Sequence of `(target_key, array)` pairs to consider for resharding.
      scales_only: When True, reshard only `*_scale` leaves.
      src_sharding: Fallback `NamedSharding` for abstract `ShapeDtypeStruct`
        leaves whose sharding was dropped during dtype casting.

    Returns:
      List of `(target_key, array)` pairs with aligned shardings applied.
    """
    if not self._rollout_mesh_shapes:
      return list(pairs)
    return [
        (
            tgt_key,
            self._maybe_reshard_leaf(arr, tgt_key, src_sharding=src_sharding)
            if (not scales_only or str(tgt_key[-1]).endswith("_scale"))
            else arr,
        )
        for tgt_key, arr in pairs
    ]

  def _unrolled_slice_shape(self, scanned_shape: Tuple[int, ...], path: str) -> Tuple[int, ...]:
    """Computes the per-layer shape produced by `_slice_bulk_target_free`."""
    norm_axis = self.scan_axis % len(scanned_shape)
    unrolled_shape = list(scanned_shape[:norm_axis] + scanned_shape[norm_axis + 1 :])
    last_key = path.split(".")[-1]
    if self.padded_base_moe_mlp_dim:
      if last_key == "wo" and self.padded_base_moe_mlp_dim > unrolled_shape[1]:
        unrolled_shape[1] = self.padded_base_moe_mlp_dim
      elif _pads_last_moe_axis(last_key, len(unrolled_shape)) and self.padded_base_moe_mlp_dim > unrolled_shape[-1]:
        unrolled_shape[-1] = self.padded_base_moe_mlp_dim
    is_kv = "key.kernel" in path or "value.kernel" in path
    if (
        is_kv
        and self.kv_replication > 1
        and (self.base_num_kv_heads is None or unrolled_shape[-2] == self.base_num_kv_heads)
    ):
      unrolled_shape[-2] = unrolled_shape[-2] * self.kv_replication
    return tuple(unrolled_shape)

  def _resolve_slice_group_alignment(
      self,
      group: _PlanGroup,
      raw_val: Any,
      calc_dtype: Any,
  ) -> Tuple[Optional[jax.sharding.NamedSharding], bool]:
    """Resolves `(uniform_aligned_sharding, per_target_fallback)` from concrete `raw_val`."""
    if not self._rollout_mesh_shapes or not group.targets or group.is_quantized:
      return None, False
    sharding = getattr(raw_val, "sharding", None)
    if not isinstance(sharding, jax.sharding.NamedSharding):
      return None, False
    dst_shapes = {self._lookup_dst_mesh_shape(tgt_key) for _, tgt_key in group.targets}
    if len(dst_shapes) != 1 or next(iter(dst_shapes)) is None:
      return None, any(s is not None for s in dst_shapes)

    raw_shape = tuple(int(d) for d in raw_val.shape)
    is_abstract = isinstance(raw_val, jax.ShapeDtypeStruct)
    raw_mesh = None if is_abstract else _current_mesh_shape(raw_shape, sharding)
    if not is_abstract and raw_mesh is None:
      return None, False
    slot_sharded = False
    if group.local_index is not None:
      slot_axis = self._cycle_slot_axis(len(raw_shape))
      if len(raw_shape) <= slot_axis:
        return None, False
      scanned_shape = raw_shape[:slot_axis] + raw_shape[slot_axis + 1 :]
      if raw_mesh is not None:
        slot_sharded = raw_mesh[slot_axis] > 1
        scanned_mesh = raw_mesh[:slot_axis] + raw_mesh[slot_axis + 1 :]
      else:
        scanned_mesh = None
    else:
      scanned_shape = raw_shape
      scanned_mesh = raw_mesh
    norm_axis = self.scan_axis % len(scanned_shape)
    unrolled_shape = self._unrolled_slice_shape(scanned_shape, group.source_path)
    unrolled_mesh = None if scanned_mesh is None else scanned_mesh[:norm_axis] + scanned_mesh[norm_axis + 1 :]
    scan_axis_sharded = slot_sharded or (scanned_mesh is not None and scanned_mesh[norm_axis] > 1)
    out_dtype = calc_dtype if (calc_dtype is not None and jnp.issubdtype(raw_val.dtype, jnp.floating)) else raw_val.dtype
    aligned = self._resolve_aligned_sharding(
        unrolled_shape,
        int(jnp.dtype(out_dtype).itemsize),
        group.targets[0][1],
        sharding,
        current_unrolled_mesh_shape=unrolled_mesh,
        scan_axis_sharded=scan_axis_sharded,
    )
    return aligned, False

  # -------------------------------------------------------------- #
  # Plan construction
  # -------------------------------------------------------------- #
  def _scanned_candidates(
      self, key_tuple: Tuple[Any, ...], prefix_len: int, suffix_start: int, slot: int
  ) -> List[Tuple[Tuple[Any, ...], Optional[int]]]:
    """Source keys that could hold the scanned form of a target layer key.

    Each candidate is paired with the index to take along the nested cycle-slot axis, or None when there is none.
    """
    prefix, suffix = key_tuple[:prefix_len], key_tuple[suffix_start:]
    if self.cycle > 1:
      if slot == self.cycle - 1:
        candidates = [(prefix + ("layers", "global_layer") + suffix, None)]
      else:
        candidates = [(prefix + ("layers", "local_layers") + suffix, slot)]
      # Trainer states predating the nested scan kept one module per slot.
      return candidates + [
          (prefix + ("layers", f"layer_{slot}") + suffix, None),
          (prefix + ("layers", str(slot)) + suffix, None),
          (prefix + ("layers", slot) + suffix, None),
      ]
    # Homogeneous: a single scanned `layers` container.
    return [(prefix + ("layers",) + suffix, None)]

  def _is_fp8_full_dense_kernel(self, src_key: Tuple[Any, ...]) -> bool:
    """Whether target-free `rollout_fp8_full` conversion quantizes this DenseGeneral `kernel` to FP8.

    Each module on the path is checked against `get_unquantized_modules(config, fp8=True)` (`unquantized_modules`,
    or `DEFAULT_FP8_UNQUANTIZED_MODULES` when it is empty), so both the kernel's own module (e.g. `gate`,
    `logits_dense`) and an enclosing one (e.g. `mlp`, as `MlpBlock` checks) exclude it. Layer containers
    (`layers`, `local_layers`, `layers_3`) never match a module pattern.
    """
    if not self.fp8_full or not src_key or src_key[-1] != "kernel":
      return False
    modules = [str(part) for part in src_key[:-1]]
    if any(_NON_DENSE_KERNEL_MODULE.search(m) for m in modules):
      return False  # `nnx.Conv` kernels (no `kernel_scale` in the rollout).
    return not any(is_module_unquantized(self.config, ".".join(modules[: i + 1]), fp8=True) for i in range(len(modules)))

  def _build_target_free_plan(
      self,
      src_flat: Mapping[Tuple[Any, ...], Any],
  ) -> List[_PlanEntry]:
    """Builds the conversion plan directly from source keys and config without target state."""
    if self.fp8_full and getattr(self.config, "fp8_dense_per_channel", False):
      # DenseGeneral then allocates `(1,) * len(in_features_shape) + out_features_shape` scales, which the kernel
      # shape alone does not determine (e.g. (E, H, D) -> (1, H, D) vs (H, D, E) -> (1, 1, E)).
      raise ConversionPlanError(
          "Target-free rollout_fp8_full conversion emits per-tensor or block-wise kernel_scale leaves and cannot "
          "infer fp8_dense_per_channel scale shapes; pass the rollout target_state."
      )
    plan: List[_PlanEntry] = []
    consumed_wi_1 = set()

    for src_key in src_flat:
      if _is_non_weight_path(src_key):
        continue
      if src_key in consumed_wi_1:
        continue

      # A pre-quantized (FP8/FP4) trainer weight passes through with its own `*_scale` leaf; no scale is synthesized.
      is_prequantized = is_quantized_weight_dtype(getattr(src_flat[src_key], "dtype", None))
      if "layers" not in src_key:
        # Unscanned MlpBlock (e.g. `mtp_block`, `dense_layers`, or an unscanned `layers_N` trainer) that the rollout
        # fuses: `wi_0`/`wi_1` -> `wi` at the same path.
        fused_entries = self._unscanned_fused_mlp_entries(src_key, src_flat)
        if fused_entries is not None:
          plan.extend(fused_entries)
          continue
        plan.append(_PlanEntry(src_key, (src_key,), None, "identity"))
        if self._is_fp8_full_dense_kernel(src_key) and not is_prequantized:
          plan.append(_PlanEntry(src_key[:-1] + ("kernel_scale",), (src_key,), None, "identity"))
        continue

      idx = src_key.index("layers")
      prefix = src_key[:idx]
      rest = src_key[idx + 1 :]

      # (cycle slot, index along the nested cycle-slot axis or None) pairs this source feeds.
      if self.cycle == 1:
        slot_refs = ((0, None),)
        suffix = rest
      else:
        # Inhomogeneous hybrid cycle: ("decoder", "layers", "layer_0", "input_layernorm", "scale"),
        # or the nested `Qwen3NextScannableBlock` layout, where `local_layers` stacks every slot
        # but the last on `scan_axis + 1` and `global_layer` is the last slot.
        slot_token = rest[0]
        match = re.fullmatch(r"layer_(\d+)", slot_token) if isinstance(slot_token, str) else None
        if slot_token == "local_layers":
          slot_refs = tuple((slot, slot) for slot in range(self.cycle - 1))
        elif slot_token == "global_layer":
          slot_refs = ((self.cycle - 1, None),)
        elif match:
          slot_refs = ((int(match.group(1)), None),)
        elif isinstance(slot_token, str) and slot_token.isdigit():
          slot_refs = ((int(slot_token), None),)
        elif isinstance(slot_token, int):
          slot_refs = ((slot_token, None),)
        else:
          raise ConversionPlanError(f"Unexpected slot token {slot_token!r} in key {src_key}")
        suffix = rest[1:]

      val = src_flat[src_key]
      is_nested = (slot_token == "local_layers") if self.cycle > 1 else False
      is_expert_kernel = _is_expert_tensor(val, is_nested=is_nested, is_scanned=True)

      is_wi_0 = bool(suffix and suffix[-1] == "wi_0")
      wi_1_key = src_key[:-1] + ("wi_1",) if is_wi_0 else None
      fuse_moe = self.prefuse_moe_weights and is_wi_0 and (wi_1_key in src_flat)

      is_mlp_wi_0 = bool(len(suffix) >= 2 and suffix[-2] == "wi_0")
      mlp_wi_1_key = src_key[:-2] + ("wi_1", suffix[-1]) if is_mlp_wi_0 else None
      fuse_mlp = self.fuse_mlp and is_mlp_wi_0 and (mlp_wi_1_key in src_flat)

      if fuse_moe and is_prequantized:
        raise ConversionPlanError(
            f"Target-free conversion cannot fuse the pre-quantized trainer weights {'.'.join(map(str, src_key))} / "
            "wi_1 and their scales into the rollout's pre-fused wi; pass the rollout target_state."
        )
      if fuse_moe:
        consumed_wi_1.add(wi_1_key)
        for slot, local_index in slot_refs:
          for b in range(self.num_blocks):
            global_idx = b * self.cycle + slot
            tgt_key = prefix + (f"layers_{global_idx}",) + suffix[:-1] + ("wi",)
            plan.append(_PlanEntry(tgt_key, (src_key, wi_1_key), b, "fuse_moe", local_index))
            if (self.fp8_moe or self.fp4_moe) and is_expert_kernel:
              tgt_scale_key = prefix + (f"layers_{global_idx}",) + suffix[:-1] + ("wi_scale",)
              plan.append(_PlanEntry(tgt_scale_key, (src_key, wi_1_key), b, "fuse_moe", local_index))
      elif self.prefuse_moe_weights and suffix and suffix[-1] == "wi_1" and (src_key[:-1] + ("wi_0",) in src_flat):
        continue
      elif fuse_mlp:
        consumed_wi_1.add(mlp_wi_1_key)
        # `rollout_fp8_full`: the fused `wi.kernel` is quantized with its own `wi.kernel_scale` (same group).
        is_fp8_dense = (
            self._is_fp8_full_dense_kernel(src_key)
            and self._is_fp8_full_dense_kernel(mlp_wi_1_key)
            and not is_prequantized
        )
        for slot, local_index in slot_refs:
          for b in range(self.num_blocks):
            global_idx = b * self.cycle + slot
            tgt_key = prefix + (f"layers_{global_idx}",) + suffix[:-2] + ("wi", suffix[-1])
            plan.append(_PlanEntry(tgt_key, (src_key, mlp_wi_1_key), b, "fuse_mlp", local_index))
            if is_fp8_dense:
              tgt_scale_key = prefix + (f"layers_{global_idx}",) + suffix[:-2] + ("wi", "kernel_scale")
              plan.append(_PlanEntry(tgt_scale_key, (src_key, mlp_wi_1_key), b, "fuse_mlp", local_index))
      elif (
          self.fuse_mlp
          and len(suffix) >= 2
          and suffix[-2] == "wi_1"
          and (src_key[:-2] + ("wi_0", suffix[-1]) in src_flat)
      ):
        continue
      else:
        is_wo = bool(suffix and suffix[-1] == "wo")
        is_wi = bool(suffix and suffix[-1] in ("wi", "wi_0", "wi_1"))
        is_fp8_dense = self._is_fp8_full_dense_kernel(src_key) and not is_prequantized
        is_expert_kernel = is_expert_kernel and not is_prequantized
        for slot, local_index in slot_refs:
          for b in range(self.num_blocks):
            global_idx = b * self.cycle + slot
            tgt_key = prefix + (f"layers_{global_idx}",) + suffix
            plan.append(_PlanEntry(tgt_key, (src_key,), b, "slice", local_index))
            if (self.fp8_moe or self.fp4_moe) and is_expert_kernel and (is_wo or is_wi):
              scale_name = suffix[-1] + "_scale"
              tgt_scale_key = prefix + (f"layers_{global_idx}",) + suffix[:-1] + (scale_name,)
              plan.append(_PlanEntry(tgt_scale_key, (src_key,), b, "slice", local_index))
            elif is_fp8_dense:
              tgt_scale_key = prefix + (f"layers_{global_idx}",) + suffix[:-1] + ("kernel_scale",)
              plan.append(_PlanEntry(tgt_scale_key, (src_key,), b, "slice", local_index))

    return plan

  def _unscanned_fused_mlp_entries(self, src_key, src_flat) -> Optional[List[_PlanEntry]]:
    """Target-free entries for an unscanned `wi_0`/`wi_1` leaf the rollout fuses into `wi`; None if not fused.

    The `wi_0` leaf emits the fused entry (and, with `rollout_fp8_full`, the fused `wi.kernel_scale` in the same
    group); the `wi_1` leaf emits nothing.
    """
    if not (self.fuse_mlp and len(src_key) >= 2 and src_key[-2] in ("wi_0", "wi_1")):
      return None
    pair = (src_key[:-2] + ("wi_0", src_key[-1]), src_key[:-2] + ("wi_1", src_key[-1]))
    if not all(k in src_flat for k in pair):
      return None
    if src_key[-2] == "wi_1":
      return []
    entries = [_PlanEntry(src_key[:-2] + ("wi", src_key[-1]), pair, None, "fuse_mlp_identity")]
    is_prequantized = is_quantized_weight_dtype(getattr(src_flat[src_key], "dtype", None))
    if all(self._is_fp8_full_dense_kernel(k) for k in pair) and not is_prequantized:
      entries.append(_PlanEntry(src_key[:-2] + ("wi", "kernel_scale"), pair, None, "fuse_mlp_identity"))
    return entries

  def _build_plan(
      self,
      src_flat: Mapping[Tuple[Any, ...], Any],
      tgt_flat: Mapping[Tuple[Any, ...], Any],
      skip_paths: frozenset = frozenset(),
  ) -> List[_PlanEntry]:
    """Builds the conversion plan mapping source keys to target keys."""
    plan: List[_PlanEntry] = []
    unmatched: List[Tuple[Any, ...]] = []
    consumed: set = set()

    for tgt_key in tgt_flat:
      if tgt_key in skip_paths or _is_non_weight_path(tgt_key):
        continue

      # 1. Identical path on both sides (embeddings, final norm, lm head,
      #    and any layer already stored unscanned).
      if tgt_key in src_flat:
        plan.append(_PlanEntry(tgt_key, (tgt_key,), None, "identity"))
        consumed.add(tgt_key)
        continue

      is_scale = str(tgt_key[-1]).endswith("_scale")
      lookup_key = tgt_key[:-1] + (str(tgt_key[-1])[:-6],) if is_scale else tgt_key
      # An unscanned trainer weight feeding a rollout scale (e.g. `rollout_fp8_full` on an unscanned kernel).
      if is_scale and lookup_key in src_flat:
        plan.append(_PlanEntry(tgt_key, (lookup_key,), None, "identity"))
        consumed.add(lookup_key)
        continue

      # Unscanned MlpBlock (`mtp_block`, `dense_layers`, or an unscanned `layers_N` trainer) whose rollout fuses
      # `wi_0`/`wi_1` -> `wi`: the pair sits at the same path on both sides.
      if len(tgt_key) >= 2 and tgt_key[-2] == "wi":
        wi_0 = tgt_key[:-2] + ("wi_0", tgt_key[-1])
        wi_1 = tgt_key[:-2] + ("wi_1", tgt_key[-1])
        if is_scale and not (wi_0 in src_flat and wi_1 in src_flat):
          # `rollout_fp8_full` with an unquantized trainer: quantize the fused kernels (same group as `wi.kernel`).
          wi_0, wi_1 = tgt_key[:-2] + ("wi_0", lookup_key[-1]), tgt_key[:-2] + ("wi_1", lookup_key[-1])
        if wi_0 in src_flat and wi_1 in src_flat:
          _check_fused_mlp_scale_target(tgt_key, tgt_flat[tgt_key], (wi_0, wi_1))
          plan.append(_PlanEntry(tgt_key, (wi_0, wi_1), None, "fuse_mlp_identity"))
          consumed.update((wi_0, wi_1))
          continue

      layer_idx, prefix_len, suffix_start = _find_unrolled_layer(lookup_key)
      if layer_idx < 0:
        unmatched.append(tgt_key)
        continue
      if layer_idx >= self.num_decoder_layers:
        raise ConversionPlanError(
            f"Target key {'.'.join(map(str, tgt_key))} refers to layer "
            f"{layer_idx}, beyond num_decoder_layers={self.num_decoder_layers}."
        )

      slot, block = layer_idx % self.cycle, layer_idx // self.cycle
      if is_scale:
        # A pre-quantized trainer already holds the scale: slice it, or fuse its (wi_0_scale, wi_1_scale) into the
        # rollout's pre-fused `wi_scale` the same way `wi_0`/`wi_1` fuse into `wi`.
        scale_entry = self._match_trainer_scale(tgt_key, prefix_len, suffix_start, slot, block, src_flat)
        if scale_entry is not None:
          plan.append(scale_entry)
          consumed.update(scale_entry.source_keys)
          continue
      candidates = self._scanned_candidates(lookup_key, prefix_len, suffix_start, slot)
      search_candidates = (
          self._scanned_candidates(tgt_key, prefix_len, suffix_start, slot) + candidates if is_scale else candidates
      )

      # 2. Scanned source, sliced at this block index.
      matched = next(((c, li) for c, li in search_candidates if c in src_flat), None)
      if matched is not None:
        matched_key, local_index = matched
        plan.append(_PlanEntry(tgt_key, (matched_key,), block, "slice", local_index))
        consumed.add(matched_key)
        continue

      # 3. Rollout pre-fuses MoE `wi`; trainer still has `wi_0`/`wi_1`.
      if lookup_key and lookup_key[-1] == "wi":
        for cand, local_index in candidates:
          wi_0, wi_1 = cand[:-1] + ("wi_0",), cand[:-1] + ("wi_1",)
          if wi_0 in src_flat and wi_1 in src_flat:
            plan.append(_PlanEntry(tgt_key, (wi_0, wi_1), block, "fuse_moe", local_index))
            consumed.update((wi_0, wi_1))
            break
        else:
          unmatched.append(tgt_key)
        continue

      # 4. Rollout fuses MlpBlock (e.g. `shared_expert` or dense `mlp`) `wi_0`/`wi_1` -> `wi`.
      if len(tgt_key) >= 2 and tgt_key[-2] == "wi":
        leaf_name = tgt_key[-1]
        for cand, local_index in candidates:
          wi_0 = cand[:-2] + ("wi_0", leaf_name)
          wi_1 = cand[:-2] + ("wi_1", leaf_name)
          if is_scale and not (wi_0 in src_flat and wi_1 in src_flat):
            # `rollout_fp8_full` with an unquantized trainer: the fused `wi.kernel_scale` comes from quantizing
            # the fused `wi_0`/`wi_1` kernels (same group as `wi.kernel`).
            wi_0 = cand[:-2] + ("wi_0", lookup_key[-1])
            wi_1 = cand[:-2] + ("wi_1", lookup_key[-1])
          if wi_0 in src_flat and wi_1 in src_flat:
            _check_fused_mlp_scale_target(tgt_key, tgt_flat[tgt_key], (wi_0, wi_1))
            plan.append(_PlanEntry(tgt_key, (wi_0, wi_1), block, "fuse_mlp", local_index))
            consumed.update((wi_0, wi_1))
            break
        else:
          unmatched.append(tgt_key)
        continue

      unmatched.append(tgt_key)

    self._validate_plan(src_flat, tgt_flat, unmatched, consumed)
    return plan

  def _match_trainer_scale(
      self,
      tgt_key: Tuple[Any, ...],
      prefix_len: int,
      suffix_start: int,
      slot: int,
      block: int,
      src_flat: Mapping[Tuple[Any, ...], Any],
  ) -> Optional[_PlanEntry]:
    """Plan entry reading a rollout `*_scale` leaf from the trainer's own scale leaves, or None if it has none."""
    candidates = self._scanned_candidates(tgt_key, prefix_len, suffix_start, slot)
    matched = next(((c, li) for c, li in candidates if c in src_flat), None)
    if matched is not None:
      return _PlanEntry(tgt_key, (matched[0],), block, "slice", matched[1])
    if tgt_key[-1] == "wi_scale":
      for cand, local_index in candidates:
        wi_0_scale, wi_1_scale = cand[:-1] + ("wi_0_scale",), cand[:-1] + ("wi_1_scale",)
        if wi_0_scale in src_flat and wi_1_scale in src_flat:
          # Per-layer rank, without the scan axis and the nested cycle-slot axis.
          per_layer_ndim = src_flat[wi_0_scale].ndim - 1 - (local_index is not None)
          if per_layer_ndim < 3:
            raise ConversionPlanError(
                f"Cannot fuse the trainer's {per_layer_ndim}D wi_0_scale/wi_1_scale into the rollout's pre-fused "
                f"{'.'.join(map(str, tgt_key))}; it needs per-channel or block-wise (E, K, N) scales."
            )
          return _PlanEntry(tgt_key, (wi_0_scale, wi_1_scale), block, "fuse_moe", local_index)
    return None

  def _validate_plan(self, src_flat, tgt_flat, unmatched, consumed) -> None:
    """Fails loudly rather than leaving rollout weights at their dummy values.

    vLLM boots with `load_format="dummy"`, so a target leaf we never write
    keeps *random* weights. That produces a quietly wrong reward curve
    instead of an error, which is far more expensive to debug than a crash
    at startup.
    """
    if unmatched:
      shown = "\n  ".join(".".join(map(str, k)) for k in sorted(unmatched)[:40])
      raise ConversionPlanError(
          f"{len(unmatched)} rollout parameter(s) have no source in the trainer "
          f"state and would keep vLLM's random dummy weights:\n  {shown}" + ("\n  ..." if len(unmatched) > 40 else "")
      )

    unused = [
        k
        for k in src_flat
        if k not in consumed
        and not _is_non_weight_path(k)
        and not any(m in ".".join(map(str, k)) for m in self.allow_unused_source_keys)
    ]
    if unused:
      shown = "\n  ".join(".".join(map(str, k)) for k in sorted(unused)[:40])
      raise ConversionPlanError(
          f"{len(unused)} trainer parameter(s) were not transferred to the "
          f"rollout. This usually means a layer was renamed on one side:\n  {shown}"
          + ("\n  ..." if len(unused) > 40 else "")
          + "\nPass `allow_unused_source_keys` if the omission is intentional."
      )

    logging.info(
        "MaxTextToMaxTextConverter: plan covers %d rollout parameters from " "%d trainer parameters.",
        len(tgt_flat),
        len(consumed),
    )

  # -------------------------------------------------------------- #
  # Plan execution
  # -------------------------------------------------------------- #
  def _fuse_moe_bulk(self, wi_0, wi_1, tgt_val, key_path: str):
    """Fuses the *scanned* gate/up kernels, returning one array per block."""
    tgt_shape = tgt_val.shape
    # MaxText stores MoE kernels as (experts, in_dim, intermediate); the
    # gate/up fusion always doubles the trailing intermediate axis.
    tgt_fused_axis = len(tgt_shape) - 1
    # Same logical axis, shifted by the scan dim the trainer inserted.
    scan_fused_axis = tgt_fused_axis if tgt_fused_axis < self.scan_axis else tgt_fused_axis + 1

    if self.moe_fused_layout == MoEFusedLayout.PER_SHARD_INTERLEAVE:
      if isinstance(getattr(tgt_val, "sharding", None), jax.sharding.NamedSharding):
        n_shards = _get_n_shards(tgt_val, tgt_fused_axis)
      elif self.moe_mlp_tp_size > 1:
        n_shards = self.moe_mlp_tp_size
      elif self.kv_tp_size > 1 and self.moe_mlp_tp_size == 1:
        n_shards = 1
      else:
        n_shards = self.tp if self.tp > 1 else _get_n_shards(tgt_val, tgt_fused_axis)
      return _fuse_and_unstack_moe(
          wi_0,
          wi_1,
          self.scan_axis,
          n_shards,
          tgt_shape,
          scan_fused_axis,
          tgt_fused_axis,
      )

    if self.moe_fused_layout == MoEFusedLayout.CONCAT:
      half = tgt_shape[tgt_fused_axis] // 2
      half_shape = tgt_shape[:tgt_fused_axis] + (half,) + tgt_shape[tgt_fused_axis + 1 :]
      scanned_half_shape = half_shape[: self.scan_axis] + (wi_0.shape[self.scan_axis],) + half_shape[self.scan_axis :]
      scanned_sharding = _scanned_sharding_from_per_layer(getattr(tgt_val, "sharding", None), self.scan_axis)
      padded = [_align_per_axis(w, scanned_half_shape, scanned_sharding, key_path) for w in (wi_0, wi_1)]
      fused = jnp.concatenate(padded, axis=scan_fused_axis)
      return _jit_unstack(fused, self.scan_axis)

    raise ConversionPlanError(f"Unknown moe_fused_layout: {self.moe_fused_layout!r}")

  def _slice_bulk_target_free(
      self,
      val: Any,
      path: str,
      *,
      aligned_sharding: Optional[jax.sharding.NamedSharding] = None,
      inside_jit: bool = False,
  ):
    """Returns target-free slices for a scanned parameter."""
    last_key = path.split(".")[-1]
    is_kv = "key.kernel" in path or "value.kernel" in path
    if isinstance(val, jax.ShapeDtypeStruct):
      unrolled_shape = self._unrolled_slice_shape(tuple(int(d) for d in val.shape), path)
      return tuple(
          jax.ShapeDtypeStruct(unrolled_shape, val.dtype, sharding=aligned_sharding)
          for _ in range(val.shape[self.scan_axis])
      )

    if self.padded_base_moe_mlp_dim is not None:
      if last_key == "wo":
        intermediate_axis = 2 if self.scan_axis <= 1 else 1
        if self.padded_base_moe_mlp_dim > val.shape[intermediate_axis]:
          pad_amount = self.padded_base_moe_mlp_dim - val.shape[intermediate_axis]
          pad_spec = [(0, 0)] * val.ndim
          pad_spec[intermediate_axis] = (0, pad_amount)
          val = jnp.pad(val, pad_spec)
      elif _pads_last_moe_axis(last_key, val.ndim - 1):  # Unrolled rank: without the scan axis.
        intermediate_axis = len(val.shape) - 1
        if self.padded_base_moe_mlp_dim > val.shape[intermediate_axis]:
          pad_amount = self.padded_base_moe_mlp_dim - val.shape[intermediate_axis]
          pad_spec = [(0, 0)] * val.ndim
          pad_spec[intermediate_axis] = (0, pad_amount)
          val = jnp.pad(val, pad_spec)

    if is_kv and self.kv_replication > 1 and (self.base_num_kv_heads is None or val.shape[-2] == self.base_num_kv_heads):
      val = _jit_repeat_axes(val, ((-2, self.kv_replication),))

    if aligned_sharding is not None:
      if inside_jit:
        norm_axis = self.scan_axis % val.ndim
        scanned_sharding = _scanned_sharding_from_per_layer(aligned_sharding, norm_axis)
        val = _constrain_or_reshard(val, scanned_sharding)
        return tuple(jnp.unstack(val, axis=norm_axis))
      return self._jit_unstack_aligned(val, self.scan_axis, aligned_sharding)

    return _jit_unstack(val, self.scan_axis)

  def _fuse_moe_bulk_target_free(
      self,
      wi_0: Any,
      wi_1: Any,
      path: str,
      *,
      n_shards_override: Optional[int] = None,
  ):
    """Fuses gate/up MoE kernels without a target state."""
    del path
    unpadded_dim = wi_0.shape[-1]
    target_intermediate = (
        self.padded_base_moe_mlp_dim
        if (self.padded_base_moe_mlp_dim is not None and self.padded_base_moe_mlp_dim > unpadded_dim)
        else unpadded_dim
    )
    unrolled_shape = list(wi_0.shape[: self.scan_axis] + wi_0.shape[self.scan_axis + 1 :])
    tgt_shape = tuple(unrolled_shape[:-1] + [2 * target_intermediate])
    if isinstance(wi_0, jax.ShapeDtypeStruct):
      return tuple(jax.ShapeDtypeStruct(tgt_shape, wi_0.dtype) for _ in range(wi_0.shape[self.scan_axis]))

    tgt_fused_axis = len(tgt_shape) - 1
    scan_fused_axis = tgt_fused_axis if tgt_fused_axis < self.scan_axis else tgt_fused_axis + 1

    if self.moe_fused_layout == MoEFusedLayout.PER_SHARD_INTERLEAVE:
      if self.moe_mlp_tp_size > 1:
        n_shards = self.moe_mlp_tp_size
      elif self.kv_tp_size > 1 and self.moe_mlp_tp_size == 1:
        n_shards = 1
      elif self.tp > 1:
        n_shards = self.tp
      elif n_shards_override is not None:
        n_shards = n_shards_override
      else:
        n_shards = _get_n_shards(wi_0, scan_fused_axis)
      return _fuse_and_unstack_moe(
          wi_0,
          wi_1,
          self.scan_axis,
          n_shards,
          tgt_shape,
          scan_fused_axis,
          tgt_fused_axis,
      )

    if self.moe_fused_layout == MoEFusedLayout.CONCAT:
      if target_intermediate > unpadded_dim:
        pad_spec = [(0, 0)] * wi_0.ndim
        pad_spec[-1] = (0, target_intermediate - unpadded_dim)
        wi_0 = jnp.pad(wi_0, pad_spec)
        wi_1 = jnp.pad(wi_1, pad_spec)
      fused = jnp.concatenate([wi_0, wi_1], axis=scan_fused_axis)
      return _jit_unstack(fused, self.scan_axis)

    raise ConversionPlanError(f"Unknown moe_fused_layout: {self.moe_fused_layout!r}")

  def _execute_group_target_free(
      self,
      group: _PlanGroup,
      src_flat,
      *,
      n_shards_override: Optional[int] = None,
      aligned_sharding: Optional[jax.sharding.NamedSharding] = None,
      apply_post_reshard: bool = True,
  ):
    """Executes a conversion plan group without a target state."""
    path = group.source_path
    target_dtype = self._resolve_target_dtype()

    if group.op == "identity":
      raw_val = src_flat[group.source_keys[0]]
      calc_dtype = self.compute_dtype if group.quantize_dense_to_fp8 else target_dtype
      val = _cast_target_free_floating_leaf(raw_val, calc_dtype, path)
      is_kv = "key.kernel" in path or "value.kernel" in path
      if (
          is_kv
          and self.kv_replication > 1
          and (self.base_num_kv_heads is None or val.shape[-2] == self.base_num_kv_heads)
      ):
        if isinstance(val, jax.ShapeDtypeStruct):
          new_shape = list(val.shape)
          new_shape[-2] = new_shape[-2] * self.kv_replication
          val = jax.ShapeDtypeStruct(tuple(new_shape), val.dtype)
        else:
          val = _jit_repeat_axes(val, ((-2, self.kv_replication),))
      if group.quantize_dense_to_fp8:
        pairs = self._quantize_targets_target_free(group, (val,))
      else:
        pairs = [(tgt_key, val) for _, tgt_key in group.targets]
      if apply_post_reshard and self._rollout_mesh_shapes:
        return self._reshard_outputs(
            pairs, scales_only=group.quantize_dense_to_fp8, src_sharding=getattr(raw_val, "sharding", None)
        )
      return pairs

    # For FP8/FP4 MoE quantization, quantize from self.compute_dtype (the trainer's
    # `dtype`, typically bfloat16) to match the trainer's forward pass in
    # RoutedMoE, which casts weights to compute_dtype before fake-quantization.
    is_quantized = group.is_quantized
    calc_dtype = self.compute_dtype if is_quantized else target_dtype
    if group.op == "fuse_moe":
      raw_0 = src_flat[group.source_keys[0]]
      raw_1 = src_flat[group.source_keys[1]]
      wi_0, wi_1 = (
          _cast_target_free_floating_leaf(self._take_cycle_slot(raw_0, group), calc_dtype, path),
          _cast_target_free_floating_leaf(self._take_cycle_slot(raw_1, group), calc_dtype, path),
      )
      self._check_scan_axis(wi_0, path)
      per_block = self._fuse_moe_bulk_target_free(wi_0, wi_1, path, n_shards_override=n_shards_override)
      pairs = (
          self._quantize_targets_target_free(group, per_block)
          if is_quantized
          else [(tgt_key, per_block[idx]) for idx, tgt_key in group.targets]
      )
      if apply_post_reshard and self._rollout_mesh_shapes:
        return self._reshard_outputs(pairs, scales_only=is_quantized, src_sharding=getattr(raw_0, "sharding", None))
      return pairs

    if group.op == "fuse_mlp_identity":
      raw_0 = src_flat[group.source_keys[0]]
      wi_0, wi_1 = (_cast_target_free_floating_leaf(src_flat[k], calc_dtype, path) for k in group.source_keys)
      is_scale = str(group.source_keys[0][-1]).endswith("_scale")
      if isinstance(wi_0, jax.ShapeDtypeStruct):
        out = jax.ShapeDtypeStruct(_fused_mlp_leaf_shape(wi_0.shape, is_scale), wi_0.dtype)
      else:
        out = stack_mlp_wi_leaves((wi_0, wi_1), is_scale=is_scale)
      if is_quantized:
        pairs = self._quantize_targets_target_free(group, (out,))
      else:
        pairs = [(tgt_key, out) for _, tgt_key in group.targets]
      if apply_post_reshard and self._rollout_mesh_shapes:
        return self._reshard_outputs(pairs, scales_only=is_quantized, src_sharding=getattr(raw_0, "sharding", None))
      return pairs

    if group.op == "fuse_mlp":
      raw_0 = src_flat[group.source_keys[0]]
      raw_1 = src_flat[group.source_keys[1]]
      wi_0, wi_1 = (
          _cast_target_free_floating_leaf(self._take_cycle_slot(raw_0, group), calc_dtype, path),
          _cast_target_free_floating_leaf(self._take_cycle_slot(raw_1, group), calc_dtype, path),
      )
      is_scale = str(group.source_keys[0][-1]).endswith("_scale")
      scan_axis = self._mlp_scan_axis(wi_0)
      self._check_scan_axis(wi_0, path, scan_axis)
      if isinstance(wi_0, jax.ShapeDtypeStruct):
        unrolled = wi_0.shape[:scan_axis] + wi_0.shape[scan_axis + 1 :]
        fused_shape = _fused_mlp_leaf_shape(unrolled, is_scale)
        per_block = tuple(jax.ShapeDtypeStruct(fused_shape, wi_0.dtype) for _ in range(wi_0.shape[scan_axis]))
      else:
        per_block = _fuse_and_unstack_mlp(wi_0, wi_1, scan_axis, is_scale)
      if is_quantized:
        pairs = self._quantize_targets_target_free(group, per_block)
      else:
        pairs = [(tgt_key, per_block[idx]) for idx, tgt_key in group.targets]
      if apply_post_reshard and self._rollout_mesh_shapes:
        return self._reshard_outputs(pairs, scales_only=is_quantized, src_sharding=getattr(raw_0, "sharding", None))
      return pairs

    # group.op == "slice"
    raw_val = src_flat[group.source_keys[0]]
    per_target_fallback = False
    slice_aligned = aligned_sharding
    if apply_post_reshard and slice_aligned is None and not is_quantized and self._rollout_mesh_shapes:
      slice_aligned, per_target_fallback = self._resolve_slice_group_alignment(group, raw_val, calc_dtype)
    val = _cast_target_free_floating_leaf(self._take_cycle_slot(raw_val, group), calc_dtype, path)
    scalar_blocks = self._unstack_scanned_scalar_scale(val, group, path)
    if scalar_blocks is not None:
      return [(tgt_key, scalar_blocks[idx]) for idx, tgt_key in group.targets]
    self._check_scan_axis(val, path)
    per_block = self._slice_bulk_target_free(
        val,
        path,
        aligned_sharding=slice_aligned,
        inside_jit=not apply_post_reshard,
    )
    if not is_quantized:
      pairs = [(tgt_key, per_block[idx]) for idx, tgt_key in group.targets]
      if apply_post_reshard and per_target_fallback:
        return self._reshard_outputs(pairs, src_sharding=getattr(raw_val, "sharding", None))
      return pairs
    pairs = self._quantize_targets_target_free(group, per_block)
    if apply_post_reshard and self._rollout_mesh_shapes:
      return self._reshard_outputs(pairs, scales_only=True, src_sharding=getattr(raw_val, "sharding", None))
    return pairs

  def _quantize_targets_target_free(self, group: _PlanGroup, per_block) -> List[Tuple[Tuple[Any, ...], Any]]:
    """Quantizes a target-free group: MoE experts per channel, or `rollout_fp8_full` dense kernels like DenseGeneral."""
    if group.quantize_dense_to_fp8:
      kernel_shape = tuple(per_block[0].shape)
      if group.op in ("fuse_mlp", "fuse_mlp_identity") and not getattr(self.config, "fused_mlp", False):
        # The rollout fuses its split wi_0/wi_1 in place (`rollout_fused_mlp`), so each branch keeps the scale its own
        # DenseGeneral allocated, stacked like `MlpBlock.fuse_wi_weights` does: () -> (1, 2, 1), (K/b, N/b) ->
        # (K/b, 2, N/b). A rollout built with `fused_mlp=True` allocates one scale for the fused (K, 2, N) kernel.
        branch_scale = _dense_fp8_scale_shape(kernel_shape[:-2] + kernel_shape[-1:], self.dense_fp8_block_size)
        scale_shape = _fused_mlp_leaf_shape(branch_scale, is_scale=True)
      else:
        scale_shape = _dense_fp8_scale_shape(kernel_shape, self.dense_fp8_block_size)
      return _quantize_dense_targets(group, per_block, scale_shape)
    return _quantize_moe_targets(group, per_block, moe_weight_block_size=self.moe_weight_block_size)

  def _resolve_target_free_moe_shards(self, group: _PlanGroup, raw_0: jax.Array) -> Optional[int]:
    """Resolves MoE shard count from concrete `raw_0` before `jax.jit`."""
    if (
        group.op != "fuse_moe"
        or self.moe_fused_layout != MoEFusedLayout.PER_SHARD_INTERLEAVE
        or self.moe_mlp_tp_size > 1
        or (self.kv_tp_size > 1 and self.moe_mlp_tp_size == 1)
        or self.tp > 1
    ):
      return None
    post_slot_ndim = raw_0.ndim - (1 if group.local_index is not None else 0)
    tgt_fused_axis = post_slot_ndim - 2
    wi_0_fused_axis = tgt_fused_axis if tgt_fused_axis < self.scan_axis else tgt_fused_axis + 1
    has_slot_before_fused = group.local_index is not None and wi_0_fused_axis >= self.scan_axis + 1
    raw_fused_axis = wi_0_fused_axis + 1 if has_slot_before_fused else wi_0_fused_axis
    return _get_n_shards(raw_0, raw_fused_axis)

  def _build_cached_target_free_fn(
      self,
      group: _PlanGroup,
      n_shards_override: Optional[int],
      *,
      aligned_sharding: Optional[jax.sharding.NamedSharding] = None,
      skip_inner_reshard: bool = False,
  ) -> Callable[..., Tuple[jax.Array, ...]]:
    """Builds a jitted executor for one non-identity target-free plan group."""
    src_keys = group.source_keys

    def _group_fn(*group_ops):
      local_src = dict(zip(src_keys, group_ops))
      if aligned_sharding is not None:
        pairs = self._execute_group_target_free(
            group,
            local_src,
            n_shards_override=n_shards_override,
            aligned_sharding=aligned_sharding,
            apply_post_reshard=False,
        )
      elif skip_inner_reshard:
        pairs = self._execute_group_target_free(
            group, local_src, n_shards_override=n_shards_override, apply_post_reshard=False
        )
      else:
        # Preserve the exact default-off call shape for legacy wrappers around `_execute_group_target_free`.
        pairs = self._execute_group_target_free(group, local_src, n_shards_override=n_shards_override)
      return tuple(arr for _, arr in pairs)

    if aligned_sharding is not None:
      if _has_explicit_mesh_axes(aligned_sharding):
        return jax.jit(_group_fn)
      return jax.jit(_group_fn, out_shardings=(aligned_sharding,) * len(group.targets))
    return jax.jit(_group_fn)

  def _execute_group_target_free_cached(self, group_idx: int, group: _PlanGroup, src_flat):
    """Executes non-identity `group` via a cached per-group `jax.jit` executable."""
    if group.op == "identity" or self.debug:
      return self._execute_group_target_free(group, src_flat)
    ops = tuple(src_flat[k] for k in group.source_keys)
    if not all(isinstance(op, jax.Array) for op in ops):
      return self._execute_group_target_free(group, src_flat)
    n_shards_override = self._resolve_target_free_moe_shards(group, ops[0])
    target_dtype = self._resolve_target_dtype()

    per_target_fallback = False
    if self._rollout_mesh_shapes and group.op == "slice" and not group.is_quantized:
      uniform_aligned, per_target_fallback = self._resolve_slice_group_alignment(group, ops[0], target_dtype)
      if uniform_aligned is not None:
        aligned_key = (group_idx, n_shards_override, target_dtype, ops[0].sharding, uniform_aligned)
        compiled_fn = self._compiled_aligned_target_free_groups.get(aligned_key)
        if compiled_fn is None:
          compiled_fn = self._build_cached_target_free_fn(group, n_shards_override, aligned_sharding=uniform_aligned)
          self._compiled_aligned_target_free_groups[aligned_key] = compiled_fn
        return [(tgt_key, arr) for (_, tgt_key), arr in zip(group.targets, compiled_fn(*ops))]

    cache_key = (group_idx, n_shards_override, target_dtype)
    compiled_fn = self._compiled_target_free_groups.get(cache_key)
    if compiled_fn is None:
      compiled_fn = self._build_cached_target_free_fn(
          group, n_shards_override, skip_inner_reshard=bool(self._rollout_mesh_shapes)
      )
      self._compiled_target_free_groups[cache_key] = compiled_fn
    pairs = [(tgt_key, arr) for (_, tgt_key), arr in zip(group.targets, compiled_fn(*ops))]
    if self._rollout_mesh_shapes and (
        per_target_fallback or group.op in ("fuse_moe", "fuse_mlp", "fuse_mlp_identity") or group.is_quantized
    ):
      return self._reshard_outputs(pairs, scales_only=group.is_quantized)
    return pairs

  def _execute_group(self, group: _PlanGroup, src_flat, tgt_flat):
    """Produces every target leaf in `group`. Returns (target_key, array) pairs."""
    # Shape, sharding and dtype come from a weight target: in an FP8/FP4 group the first target may be a scale.
    first_tgt_key = next((k for _, k in group.targets if not str(k[-1]).endswith("_scale")), group.targets[0][1])
    first_tgt = tgt_flat[first_tgt_key]
    path = group.source_path

    # For FP8/FP4 MoE quantization, quantize from self.compute_dtype (the trainer's
    # `dtype`, typically bfloat16) to match the trainer's forward pass in
    # RoutedMoE, which casts weights to compute_dtype before fake-quantization.
    is_quantized = group.is_quantized
    calc_dtype = self.compute_dtype if is_quantized else first_tgt.dtype
    if group.op == "fuse_mlp_identity":
      wi_0, wi_1 = (_apply_dtype_cast(src_flat[k], calc_dtype, path) for k in group.source_keys)
      out = stack_mlp_wi_leaves((wi_0, wi_1), is_scale=str(group.source_keys[0][-1]).endswith("_scale"))
      if not is_quantized:
        return [(tgt_key, out) for _, tgt_key in group.targets]
      per_block = (out,)
    elif group.op == "identity":
      val = _apply_dtype_cast(src_flat[group.source_keys[0]], calc_dtype, path)
      out = _align_per_axis(val, first_tgt.shape, getattr(first_tgt, "sharding", None), path)
      if not is_quantized:
        return [(tgt_key, out) for _, tgt_key in group.targets]
      per_block = (out,)
    elif group.op == "fuse_moe":
      wi_0, wi_1 = (
          _apply_dtype_cast(self._take_cycle_slot(src_flat[k], group), calc_dtype, path) for k in group.source_keys
      )
      self._check_scan_axis(wi_0, path)
      per_block = self._fuse_moe_bulk(wi_0, wi_1, first_tgt, path)
    elif group.op == "fuse_mlp":
      wi_0, wi_1 = (
          _apply_dtype_cast(self._take_cycle_slot(src_flat[k], group), calc_dtype, path) for k in group.source_keys
      )
      scan_axis = self._mlp_scan_axis(wi_0)
      self._check_scan_axis(wi_0, path, scan_axis)
      per_block = _fuse_and_unstack_mlp(wi_0, wi_1, scan_axis, str(group.source_keys[0][-1]).endswith("_scale"))
    else:  # "slice"
      val = _apply_dtype_cast(self._take_cycle_slot(src_flat[group.source_keys[0]], group), calc_dtype, path)
      per_block = self._unstack_scanned_scalar_scale(val, group, path)
      if per_block is None:
        self._check_scan_axis(val, path)
        per_block = _bulk_align_and_unstack(val, self.scan_axis, first_tgt, path)

    if not is_quantized:
      return [(tgt_key, per_block[idx]) for idx, tgt_key in group.targets]

    if group.quantize_dense_to_fp8:
      scale_tgt = tgt_flat[next(k for _, k in group.targets if str(k[-1]).endswith("_scale"))]
      quantized_targets = _quantize_dense_targets(group, per_block, tuple(scale_tgt.shape), first_tgt.dtype)
    else:
      quantized_targets = self._quantize_moe_targets_for_rollout(group, per_block, first_tgt, tgt_flat)

    outs = []
    for tgt_key, arr in quantized_targets:
      tgt_val = tgt_flat[tgt_key]
      if str(tgt_key[-1]).endswith("_scale"):
        arr = arr.astype(tgt_val.dtype)
      if getattr(tgt_val, "sharding", None) is not None:
        arr = jax.lax.with_sharding_constraint(arr, tgt_val.sharding)
      outs.append((tgt_key, arr))
    return outs

  def _quantize_moe_targets_for_rollout(self, group: _PlanGroup, per_block, first_tgt, tgt_flat):
    """Quantizes MoE experts per channel, or for FP4 per `moe_weight_block_size` / the rollout scale's K blocks."""
    if group.quantize_to_fp4:
      moe_block_size = self.moe_weight_block_size
      if moe_block_size is None:
        scale_tgt_key = next((k for _, k in group.targets if str(k[-1]).endswith("_scale")), None)
        if scale_tgt_key is not None and scale_tgt_key in tgt_flat:
          scale_tgt = tgt_flat[scale_tgt_key]
          if len(scale_tgt.shape) == 3 and scale_tgt.shape[1] > 1:
            if first_tgt.shape[1] % scale_tgt.shape[1]:
              raise ConversionPlanError(
                  f"Rollout scale {'.'.join(map(str, scale_tgt_key))} has {scale_tgt.shape[1]} K blocks, which do "
                  f"not evenly divide the contracting dim {first_tgt.shape[1]}."
              )
            moe_block_size = first_tgt.shape[1] // scale_tgt.shape[1]
    else:
      moe_block_size = None
    return _quantize_moe_targets(group, per_block, moe_weight_block_size=moe_block_size)

  def _cycle_slot_axis(self, ndim: int) -> int:
    """Axis of the nested cycle-slot dim in a `local_layers` leaf of rank `ndim`.

    Normally `scan_axis + 1`. A per-tensor `()` scale has no axis at `param_scan_axis`, so the nested scan stacks it to
    `(cycle - 1, num_blocks)` for `param_scan_axis=1` (slots on axis 0), or with the slots on axis 1 otherwise.
    """
    if ndim == 2 and ndim <= self.scan_axis + 1:
      return 0 if self.scan_axis == 1 else 1
    return self.scan_axis + 1

  def _take_cycle_slot(self, val, group: _PlanGroup):
    """Drops the nested cycle-slot axis from a `local_layers` source.

    Runs before any dtype cast, so that only the selected slot is cast.
    """
    if group.local_index is None:
      return val
    slot_axis = self._cycle_slot_axis(val.ndim)
    if val.ndim <= slot_axis or val.shape[slot_axis] != self.cycle - 1:
      raise ConversionPlanError(
          f"Expected a nested cycle-slot axis of {self.cycle - 1} slots "
          f"on axis {slot_axis} of {group.source_path}, found shape "
          f"{val.shape}. Check param_scan_axis and "
          "inhomogeneous_layer_cycle_interval."
      )
    if isinstance(val, jax.ShapeDtypeStruct):
      return jax.ShapeDtypeStruct(val.shape[:slot_axis] + val.shape[slot_axis + 1 :], val.dtype)
    return jax.lax.index_in_dim(val, group.local_index, axis=slot_axis, keepdims=False)

  def _unstack_scanned_scalar_scale(self, val, group: _PlanGroup, path: str):
    """Per-layer `()` scales of a scanned per-tensor `(num_blocks,)` scale, or None for any other leaf.

    `create_scanned_layers` stacks a per-tensor scale on axis 0 (it has no `param_scan_axis`), unlike its kernel.
    """
    if not str(group.source_keys[0][-1]).endswith("_scale") or val.ndim != 1 or self.scan_axis < 1:
      return None
    if val.shape[0] != self.num_blocks:
      raise ConversionPlanError(f"Expected {self.num_blocks} scanned per-tensor scales in {path}, found {val.shape}.")
    if isinstance(val, jax.ShapeDtypeStruct):
      return tuple(jax.ShapeDtypeStruct((), val.dtype) for _ in range(self.num_blocks))
    return _jit_unstack(val, 0)

  def _mlp_scan_axis(self, val) -> int:
    """The scan axis of a scanned `MlpBlock` leaf: a per-tensor scale scans to `(num_blocks,)` on axis 0."""
    return min(self.scan_axis, val.ndim - 1)

  def _check_scan_axis(self, val, path: str, scan_axis: Optional[int] = None) -> None:
    scan_axis = self.scan_axis if scan_axis is None else scan_axis
    if val.ndim <= scan_axis or val.shape[scan_axis] != self.num_blocks:
      raise ConversionPlanError(
          f"Expected {self.num_blocks} scanned blocks on axis "
          f"{scan_axis} of {path}, found shape {val.shape}. Check "
          "param_scan_axis and inhomogeneous_layer_cycle_interval."
      )

  # -------------------------------------------------------------- #
  # Public API
  # -------------------------------------------------------------- #
  def convert(self, src_pytree: Any, target_state: Any = None) -> Dict[str, Any]:
    """Returns a nested dict of rollout weights, keyed by target paths.

    Pure: neither `src_pytree` nor `target_state` is mutated. Leaves are wrapped in nnx.Param.
    """
    if target_state is None:
      flat_result = {}
      for piece in self.convert_streaming(src_pytree, target_state=None):
        flat_result.update(traverse_util.flatten_dict(piece))
      return traverse_util.unflatten_dict(flat_result)

    src_flat = traverse_util.flatten_dict(_to_pure_dict(src_pytree))
    src_flat, _ = _strip_root(src_flat, "base")

    # Read variable types before purifying to plain arrays loses them.
    skip_paths = _non_param_paths(target_state)
    tgt_flat = traverse_util.flatten_dict(_to_pure_dict(target_state))

    # The trainer wraps the model in TunixMaxTextAdapter ("base"); the
    # rollout may nest it under one or more "model" levels. Strip both so
    # the plan is expressed in a single coordinate system, then re-wrap.
    tgt_flat, tgt_root = _strip_root(tgt_flat, "model")
    if tgt_root:
      depth = len(tgt_root)
      skip_paths = frozenset(p[depth:] for p in skip_paths if p[:depth] == tgt_root)

    if self._plan is None:
      self._plan = self._build_plan(src_flat, tgt_flat, skip_paths)
      self._groups = _group_plan(
          self._plan, fp8_moe=self.fp8_moe, src_flat=src_flat, fp4_moe=self.fp4_moe, fp8_full=self.fp8_full
      )

    if self.debug:
      src_span = _summarize_tree_placement(src_flat)
      tgt_span = _summarize_tree_placement(tgt_flat)
      logging.info(
          "weight_sync_debug: converting %d entries in %d source groups | "
          "source tree on devices %s | target tree on devices %s",
          len(self._plan),
          len(self._groups),
          src_span,
          tgt_span,
      )

    result: Dict[Tuple[Any, ...], Any] = {}
    last_reader = _last_group_reading(self._groups)
    for group_idx, group in enumerate(self._groups):
      if self.debug:
        for k in group.source_keys:
          logging.info(
              "weight_sync_debug: op=%s source=%s (%d targets) | src %s | tgt %s",
              group.op,
              ".".join(map(str, k)),
              len(group.targets),
              _sharding_summary(src_flat[k]),
              _sharding_summary(tgt_flat[group.targets[0][1]]),
          )
        # JAX dispatch is asynchronous, so without a barrier a device
        # failure surfaces at an arbitrary later point and the traceback
        # names the wrong parameter. Pay the serialization to find out
        # which source parameter is actually at fault.
        try:
          outs = self._execute_group(group, src_flat, tgt_flat)
          jax.block_until_ready([out for _, out in outs])
        except BaseException:
          logging.exception(
              "weight_sync_debug: FAILED on op=%s sources=%s -> %d "
              "targets (first: %s). Output of the preceding groups "
              "completed successfully.",
              group.op,
              ", ".join(".".join(map(str, k)) for k in group.source_keys),
              len(group.targets),
              ".".join(map(str, group.targets[0][1])),
          )
          raise
        logging.info(
            "weight_sync_debug: ok op=%s source=%s -> %d outputs, first %s",
            group.op,
            group.source_path,
            len(outs),
            _sharding_summary(outs[0][1]),
        )
      else:
        outs = self._execute_group(group, src_flat, tgt_flat)

      for k in group.source_keys:
        if last_reader[k] == group_idx:
          src_flat.pop(k, None)

      for tgt_key, out in outs:
        tgt_val = tgt_flat[tgt_key]
        if out.shape != tgt_val.shape:
          raise ConversionPlanError(
              f"Shape mismatch after conversion for "
              f"{'.'.join(map(str, tgt_key))}: produced {out.shape}, "
              f"rollout expects {tgt_val.shape}."
          )
        if getattr(tgt_val, "dtype", None) is not None and jnp.dtype(out.dtype) != jnp.dtype(tgt_val.dtype):
          raise ConversionPlanError(
              f"Dtype mismatch after conversion for "
              f"{'.'.join(map(str, tgt_key))}: produced {out.dtype}, "
              f"rollout expects {tgt_val.dtype}."
          )
        result[tgt_root + tgt_key] = out
      del outs

    del src_flat, tgt_flat
    gc.collect()
    nested = traverse_util.unflatten_dict(result)
    del result
    return jax.tree_util.tree_map(
        nnx.Param,
        nested,
    )

  def convert_streaming(
      self,
      src_pytree: Any,
      target_state: Any = None,
      *,
      groups_per_piece: int = 1,
  ) -> Iterator[Dict[str, Any]]:
    """Yields converted rollout weight pieces incrementally for target-free conversion.

    Pure: `src_pytree` is not mutated. Each yielded piece is a nested dict of `nnx.Param`s
    corresponding to `groups_per_piece` plan groups. Memory is freed piece-by-piece as
    source keys are consumed.
    """
    if target_state is not None:
      raise NotImplementedError("convert_streaming only supports target-free conversion (target_state=None).")

    resolved_dtype = self._resolve_target_dtype()
    if resolved_dtype is not None and jnp.dtype(resolved_dtype) not in _SUPPORTED_TARGET_FREE_DTYPES:
      raise ConversionPlanError(
          f"Unsupported target_dtype={resolved_dtype!r} for target-free weight conversion; "
          "only unquantized floating-point dtypes (bfloat16, float16, float32) are supported."
      )

    src_flat = traverse_util.flatten_dict(_to_pure_dict(src_pytree))
    src_flat, src_root = _strip_root(src_flat, "base")

    if self._plan is None:
      self._plan = self._build_target_free_plan(src_flat)
      self._groups = _group_plan(
          self._plan, fp8_moe=self.fp8_moe, src_flat=src_flat, fp4_moe=self.fp4_moe, fp8_full=self.fp8_full
      )
      self._compiled_target_free_groups.clear()
      self._compiled_aligned_target_free_groups.clear()

    groups_per_piece = max(1, groups_per_piece)
    last_reader = _last_group_reading(self._groups)
    for i in range(0, len(self._groups), groups_per_piece):
      piece_groups = self._groups[i : i + groups_per_piece]
      piece_result: Dict[Tuple[Any, ...], Any] = {}
      for group_idx, group in enumerate(piece_groups, start=i):
        outs = self._execute_group_target_free_cached(group_idx, group, src_flat)
        for k in group.source_keys:
          if last_reader[k] == group_idx:
            src_flat.pop(k, None)
        for tgt_key, out in outs:
          piece_result[src_root + tgt_key] = out
        del outs

      nested = traverse_util.unflatten_dict(piece_result)
      del piece_result
      yield jax.tree_util.tree_map(
          nnx.Param,
          nested,
      )

    if self._rollout_mesh_shapes and not self._alignment_summary_logged:
      self._alignment_summary_logged = True
      logging.info(
          "TRAINER_ICI_RESHARD_ALIGNMENT: completed target-free conversion with %d cached reshard program(s) and %d"
          " cached aligned-slice program(s) (replicate_max_bytes=%d).",
          len(self._jit_reshard_fns),
          len(self._compiled_aligned_target_free_groups) + len(self._jit_unstack_aligned_fns),
          self._align_replicate_max_bytes,
      )
    del src_flat


def _rekey_to_target(flat_dotted: Dict[str, Any], target_state: Any) -> Dict[str, Any]:
  """Re-keys dotted converter output onto the target state's own key form.

  The rollout engine only assigns what a converter returns; matching its key
  encoding is therefore the converter's job, not the engine's. It matters
  because the two rollout targets are shaped differently: `MaxTextForCausalLM`
  exposes a nested `nnx.State`, while the native vLLM JAX models expose a flat
  dict whose keys are the dotted paths themselves. Joining the target's own
  flattened keys with '.' normalizes both.
  """
  if target_state is None:
    return traverse_util.unflatten_dict(flat_dotted, sep=".")

  target_flat = traverse_util.flatten_dict(_to_pure_dict(target_state))
  by_dotted = {".".join(str(p) for p in key): key for key in target_flat}

  matched, unmatched = {}, []
  for dotted, value in flat_dotted.items():
    key = by_dotted.get(dotted)
    if key is None:
      unmatched.append(dotted)
    else:
      matched[key] = value

  if unmatched:
    logging.warning(
        "%d converted tensors have no counterpart in the rollout state and " "were dropped, e.g. %s",
        len(unmatched),
        sorted(unmatched)[:5],
    )
  return traverse_util.unflatten_dict(matched)


def _to_pure_dict(tree: Any) -> Mapping[str, Any]:
  """Unwraps nnx.State / FrozenDict / nnx.Variable into plain nested dicts."""
  if hasattr(tree, "to_pure_dict"):
    tree = tree.to_pure_dict()
  if hasattr(tree, "unfreeze"):
    tree = tree.unfreeze()
  if hasattr(tree, "items"):
    return {k: _to_pure_dict(v) for k, v in tree.items()}
  if hasattr(tree, "value"):
    return tree.value
  return tree


def _strip_root(flat: Mapping[Tuple[Any, ...], Any], root: str) -> Tuple[Dict[Tuple[Any, ...], Any], Tuple[Any, ...]]:
  """Removes leading `root` levels shared by every key; returns them too."""
  stripped, depth = dict(flat), 0
  while stripped and all(k and k[0] == root for k in stripped):
    stripped = {k[1:]: v for k, v in stripped.items()}
    depth += 1
  return stripped, (root,) * depth
