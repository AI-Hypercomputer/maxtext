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
import gc
import logging
import re
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple, Union

from flax import nnx, traverse_util
import jax
import jax.numpy as jnp
from maxtext.integration.vllm.convert_utils import (
    MOE_MLP_WEIGHTS,
    _align_per_axis,
    _apply_dtype_cast,
    _bulk_align_and_unstack,
    _device_ids,
    _fuse_and_unstack_moe,
    _get_n_shards,
    _jit_repeat_axes,
    _jit_unstack,
    _scanned_sharding_from_per_layer,
    _sharding_summary,
    normalize_dtype,
    pad_to_tpu_lanes,
    resolve_rollout_tp,
)
from maxtext.integration.vllm.maxtext_manifest_generator import (
    flatten_maxtext_state,
    generate_maxtext_to_hf_manifest_dict,
)
from maxtext.integration.vllm.weight_mapping import (
    SCHEMA_VERSION,
    TMP_KEY_PREFIX,
    from_hf_impl,
    to_hf_impl,
    validate_manifest,
)
from maxtext.layers.quantizations import quantize_weight_per_channel


def is_weight_mapping_manifest(obj: Any) -> bool:
  """Return True if ``obj`` is a serialized or dict ``weight_mapping`` manifest."""
  if isinstance(obj, str):
    return '"weight_mapping"' in obj
  return isinstance(obj, Mapping) and obj.get("schema_version") == SCHEMA_VERSION


def validate_weight_sync_against_manifest(
    converted_state: Mapping[str, Any],
    dst_rule: Union[str, Mapping[str, Any]],
    *,
    drop_tied_dsts: bool = False,
) -> List[str]:
  """Compare converted state keys against expected target keys of ``dst_rule``."""
  spec = validate_manifest(dst_rule)
  dropped = set(spec["dropped_keys"])
  expected: set[str] = set()
  for rule in spec["rules"]:
    if dropped.intersection((*rule["source_keys"], *rule["target_keys"])):
      dropped.update(rule["target_keys"])
      continue
    for tk in rule["target_keys"]:
      if not tk.startswith(TMP_KEY_PREFIX):
        expected.add(tk)
  if not drop_tied_dsts:
    for src_k, dst_k in spec["tied_keys"]:
      if src_k in expected and dst_k not in dropped:
        expected.add(dst_k)
  actual = set(converted_state.keys())
  problems: List[str] = []
  for k in sorted(expected - actual):
    problems.append(f"missing_target_key: {k}")
  for k in sorted(actual - expected):
    problems.append(f"unexpected_converted_key: {k}")
  return problems


def _resolve_hf_vocab_size(config: Any, explicit: Optional[int]) -> Optional[int]:
  """Resolve canonical unpadded HuggingFace ``vocab_size`` when available."""
  if explicit is not None:
    return int(explicit)
  model_name = getattr(config, "model_name", None)
  if not model_name:
    return None
  # Deferred import avoids instantiating all 69 HF model configs on module import.
  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS

  hf_cfg = HF_MODEL_CONFIGS.get(model_name)
  if hf_cfg is None:
    return None
  text_cfg = getattr(hf_cfg, "text_config", None)
  vocab = getattr(text_cfg, "vocab_size", None) if text_cfg is not None else getattr(hf_cfg, "vocab_size", None)
  if vocab is None and isinstance(text_cfg, Mapping):
    vocab = text_cfg.get("vocab_size")
  return int(vocab) if isinstance(vocab, int) and not isinstance(vocab, bool) else None


def _pick_trainer_mesh_spec(
    shape: Tuple[int, ...],
    trainer_mesh: Any,
    active_axes: List[str],
) -> List[Any]:
  """Build a PartitionSpec list placing active mesh axes across divisible dims."""
  spec: List[Any] = [None] * len(shape)
  used_dims: set[int] = set()
  remaining_axes: List[str] = []
  for ax in active_axes:
    sz = trainer_mesh.shape[ax]
    dim = next((d for d in range(len(shape)) if d not in used_dims and shape[d] % sz == 0), None)
    if dim is not None:
      spec[dim] = ax
      used_dims.add(dim)
    else:
      remaining_axes.append(ax)
  # Greedily fold remaining axes one-by-one onto any dim divisible by the updated factor.
  for ax in remaining_axes:
    for d, dim_size in enumerate(shape):
      cur = spec[d]
      axes_on_d = (cur,) if isinstance(cur, str) else (tuple(cur) if isinstance(cur, tuple) else ())
      factor = trainer_mesh.shape[ax]
      for existing in axes_on_d:
        factor *= trainer_mesh.shape[existing]
      if dim_size % factor == 0:
        spec[d] = (*axes_on_d, ax) if axes_on_d else ax
        break
  return spec


def _shard_tensors_for_mesh(result: Dict[str, Any], trainer_mesh: Any) -> Dict[str, Any]:
  """Keep converted tensors sharded across ``trainer_mesh`` to bound trainer HBM."""
  active_axes = [ax for ax, sz in trainer_mesh.shape.items() if sz > 1]
  sharded_result: Dict[str, Any] = {}
  local_bytes = 0
  # Pop entries as they are re-sharded so un-resharded copies are released immediately.
  for k in list(result.keys()):
    v = result.pop(k)
    if v.ndim >= 2:
      spec = _pick_trainer_mesh_spec(v.shape, trainer_mesh, active_axes)
      if any(s is not None for s in spec):
        v = jax.device_put(v, jax.sharding.NamedSharding(trainer_mesh, jax.sharding.PartitionSpec(*spec)))
    sharded_result[k] = v
    if hasattr(v, "addressable_shards") and v.addressable_shards:
      local_bytes += v.addressable_shards[0].data.nbytes
  logging.info(
      "WeightConverter(vllm_torch): sharded %d tensors across trainer mesh %s (%.2f GiB/device).",
      len(sharded_result),
      {a: trainer_mesh.shape[a] for a in active_axes},
      local_bytes / (1024**3),
  )
  return sharded_result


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
      num_kv_heads: Optional[int] = None,
      head_dim: Optional[int] = None,
      config: Any = None,
      trainer_config: Any = None,
      rollout_backend: str = "maxtext",
      # Defaults to MoEFusedLayout.PER_SHARD_INTERLEAVE; resolved in the body
      # because MoEFusedLayout is defined further down this module.
      moe_fused_layout: Optional[str] = None,
      allow_unused_source_keys: Tuple[str, ...] = (),
      debug: bool = False,
      prefuse_moe_weights: Optional[bool] = None,
      target_dtype: Optional[Any] = None,
      dst_rule: Optional[Union[str, Mapping[str, Any]]] = None,
      hf_prefix: str = "model",
      hf_vocab_size: Optional[int] = None,
  ):
    config = trainer_config if config is None else config
    if rules is not None and not rules:
      raise ValueError(
          "WeightConverter(rules=[]) would convert nothing and leave the "
          "rollout on dummy weights. Pass rules=None for the direct "
          "MaxText-to-MaxText path, or a non-empty rule list."
      )
    self.rules = rules
    self.config = config
    self.tp = resolve_rollout_tp(config, tp)
    self.kv_tp_size = kv_tp_size if kv_tp_size is not None else (getattr(config, "kv_tp_size", None) or self.tp)
    self.moe_mlp_tp_size = (
        moe_mlp_tp_size if moe_mlp_tp_size is not None else (getattr(config, "moe_mlp_tp_size", None) or self.tp)
    )

    # Read by the rollout engine to decide whether to trace the reshard
    # step that runs after conversion.
    self.debug = debug
    self.rollout_backend = rollout_backend

    self._dst_rule: Optional[Dict[str, Any]] = None
    self._dst_rule_raw: Any = None
    self._src_rule: Optional[Dict[str, Any]] = None
    self._hf_prefix = hf_prefix
    self._hf_vocab_size = _resolve_hf_vocab_size(config, hf_vocab_size)
    self._target_dtype = normalize_dtype(target_dtype) if target_dtype is not None else None
    self._direct: Optional["MaxTextToMaxTextConverter"] = None

    if dst_rule is not None:
      if config is None:
        raise ValueError("WeightConverter(dst_rule=...) requires `config` to generate MaxText src_rule.")
      self._dst_rule = validate_manifest(dst_rule)
      self._dst_rule_raw = dst_rule
      logging.info(
          "WeightConverter: declarative weight_mapping mode (%d dst rules, expert_axis_grouped=%s).",
          len(self._dst_rule["rules"]),
          self._dst_rule["expert_axis_grouped"],
      )
    elif rollout_backend == "vllm_torch" and rules is None:
      logging.info("WeightConverter: vllm_torch declarative mode (awaiting dst_rule manifest via set_target_state).")
    elif rollout_backend == "maxtext" and rules is None:
      if config is None:
        raise ValueError(
            "WeightConverter(rules=None) needs `config` to derive the "
            "scanned-to-unrolled layer plan (num_decoder_layers, "
            "inhomogeneous_layer_cycle_interval, param_scan_axis)."
        )
      self.tp = resolve_rollout_tp(config, tp)
      self.kv_tp_size = kv_tp_size if kv_tp_size is not None else (config.kv_tp_size or self.tp)
      self.moe_mlp_tp_size = moe_mlp_tp_size if moe_mlp_tp_size is not None else (config.moe_mlp_tp_size or self.tp)
      self.fp8_moe = fp8_moe if fp8_moe is not None else bool(config.fp8_moe or config.rollout_fp8_moe)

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
    if is_weight_mapping_manifest(target_state):
      if self._dst_rule is None or target_state != self._dst_rule_raw:
        self._dst_rule = validate_manifest(target_state)
        self._dst_rule_raw = target_state
        self._src_rule = None
      target_state = None

    if self._dst_rule is not None:
      flat_src = flatten_maxtext_state(src_pytree)
      eff_dtype = self._target_dtype if self._target_dtype is not None else jnp.bfloat16
      # Cast master weights to serving HBM dtype (preserving A_log in fp32 for 16-bit rollouts).
      flat_src = {
          k: (
              v.astype(jnp.float32)
              if k.endswith(".A_log") and v.dtype != jnp.float32
              else (
                  v.astype(eff_dtype)
                  if jnp.issubdtype(v.dtype, jnp.floating) and v.dtype != eff_dtype and not k.endswith(".A_log")
                  else v
              )
          )
          for k, v in flat_src.items()
      }
      if self._src_rule is None:
        dst_sources = [sk for r in self._dst_rule["rules"] for sk in r["source_keys"]]
        hf_prefix = self._hf_prefix
        if hf_prefix == "model" and any(sk.startswith("model.language_model.") for sk in dst_sources):
          hf_prefix = "model.language_model"
        split_gdn: Optional[bool] = None
        if any(sk.endswith(".linear_attn.in_proj_qkv.weight") for sk in dst_sources):
          split_gdn = True
        elif any(sk.endswith(".linear_attn.in_proj_qkvz.weight") for sk in dst_sources):
          split_gdn = False
        self._src_rule = generate_maxtext_to_hf_manifest_dict(
            self.config,
            flat_src,
            hf_prefix=hf_prefix,
            hf_vocab_size=self._hf_vocab_size,
            expert_axis_grouped=self._dst_rule["expert_axis_grouped"],
            split_gdn_projections=split_gdn,
        )
      # Capture trainer mesh before deleting flat_src so we can ensure converted
      # tensors stay fully sharded across trainer HBM (avoiding accidental
      # replication from reshape/concat ops when mesh=None).
      trainer_mesh = next(
          (
              getattr(getattr(v, "sharding", None), "mesh", None)
              for v in flat_src.values()
              if getattr(getattr(v, "sharding", None), "mesh", None) is not None
          ),
          None,
      )
      # Execute per-op eagerly rather than caching a giant 40-layer monolithic
      # jax.jit executable on TPU HBM (which adds ~40s compile + hundreds of MB
      # of persistent HBM footprint during trainer fwd_bwd).
      hf_weights = to_hf_impl(self._src_rule, flat_src)
      del flat_src
      result = from_hf_impl(self._dst_rule, hf_weights, mesh=None)
      del hf_weights
      if self.rollout_backend == "vllm_torch":
        # Raiden binds only unique physical TPU buffers (deduplicated by
        # parameter identity / data_ptr) using exact manifest target keys.
        for _, dst_k in self._dst_rule.get("tied_keys", ()):
          result.pop(dst_k, None)
        if trainer_mesh is not None and trainer_mesh.size > 1:
          result = _shard_tensors_for_mesh(result, trainer_mesh)
      return _rekey_to_target(result, target_state) if target_state is not None else result

    if self.rollout_backend == "vllm_torch" and self.rules is None:
      raise ValueError(
          "WeightConverter in vllm_torch mode requires a weight_mapping dst_rule manifest "
          "via WeightConverter(dst_rule=...) or convert(..., target_state=manifest_json)."
      )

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


def _cast_target_free_floating_leaf(val: Any, target_dtype: Any, path: str) -> Any:
  """Casts floating-point leaves to `target_dtype`, leaving non-floating leaves untouched."""
  if target_dtype is None or not hasattr(val, "dtype"):
    return val
  if not jnp.issubdtype(val.dtype, jnp.floating):
    return val
  return _apply_dtype_cast(val, target_dtype, path)


class MoEFusedLayout:
  """How the rollout expects a pre-fused MoE `wi` kernel to be laid out.

  `PER_SHARD_INTERLEAVE` places each tensor-parallel shard's gate chunk
  immediately before its up chunk, zero-padding each chunk to the GMM_v2
  lane requirement. `CONCAT` is a plain `[gate | up]` split on the last axis.

  Which one is correct depends on how `moe.py` hands `wi` to the kernel: with
  `prefuse_moe_weights=True` and `attention="vllm_rpa"` the kernel receives
  `wi` untouched (moe.py:3100) rather than via the `wi[..., :n] / wi[..., n:]`
  split (moe.py:3103), so the layout is the kernel's, not MaxText's. This is
  resolved empirically -- see `validate_converter.py`.
  """

  PER_SHARD_INTERLEAVE = "per_shard_interleave"
  CONCAT = "concat"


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
  local_index: Optional[int] = None


def _is_expert_tensor(val: Any, is_nested: bool, is_scanned: bool = True) -> bool:
  """Returns True if the tensor's unrolled shape has rank 3 (experts, in_dim, out_dim)."""
  unrolled_ndim = val.ndim - (2 if is_nested else (1 if is_scanned else 0))
  return unrolled_ndim == 3


def _group_plan(
    plan: List[_PlanEntry],
    fp8_moe: bool = False,
    src_flat: Optional[Mapping[Tuple[Any, ...], Any]] = None,
) -> List[_PlanGroup]:
  """Collapses per-leaf plan entries into one group per source parameter.

  Entries are grouped by `(source_keys, op, local_index)`. Target shape is
  deliberately *not* part of the key: every rollout layer reading a given
  scanned source must share a shape, and if two did not, the bulk unstack would
  produce the wrong shape for one of them -- which `convert()`'s post-execution
  shape check catches loudly rather than silently writing incorrect weights.
  """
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
    has_scale_target = any(str(e.target_key[-1]).endswith("_scale") for e in entries)
    if src_flat is not None and source_keys[0] in src_flat:
      val = src_flat[source_keys[0]]
      is_nested = local_index is not None
      is_scanned = op in ("slice", "fuse_moe")
      is_expert = _is_expert_tensor(val, is_nested=is_nested, is_scanned=is_scanned)
      is_moe_weight = is_expert and (op == "fuse_moe" or str(source_keys[0][-1]) in ("wi", "wi_0", "wi_1", "wo"))
    else:
      if fp8_moe:
        raise ConversionPlanError(f"Cannot classify expert tensor {'.'.join(map(str, source_keys[0]))} without src_flat.")
      is_moe_weight = False
    if has_scale_target and not fp8_moe:
      raise ConversionPlanError(
          f"Rollout expects an FP8 scale for {'.'.join(map(str, source_keys[0]))}, but fp8_moe is False."
      )
    if has_scale_target and not is_moe_weight:
      raise ConversionPlanError(
          f"Rollout expects an FP8 scale for {'.'.join(map(str, source_keys[0]))}, which is not an "
          "FP8-quantized MoE expert weight."
      )
    if fp8_moe and is_moe_weight and not has_scale_target:
      raise ConversionPlanError(
          f"Converter has fp8_moe=True for {'.'.join(map(str, source_keys[0]))}, but rollout target "
          "state has no corresponding FP8 scale."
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
            source_path=".".join(map(str, source_keys[0])),
            quantize_to_fp8=bool(fp8_moe and is_moe_weight),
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


def _quantize_fp8_targets(group: _PlanGroup, per_block) -> List[Tuple[Tuple[Any, ...], Any]]:
  """Returns (target_key, array) pairs for an FP8 group: each block's FP8 weight or its per-channel scale.

  A block feeds both a weight and a `_scale` target, so quantize it once and hand out both halves.
  """
  quantized = {
      idx: quantize_weight_per_channel(per_block[idx], channel_axis=2)
      for idx in dict.fromkeys(idx for idx, _ in group.targets)
  }
  return [
      (tgt_key, quantized[idx][1] if str(tgt_key[-1]).endswith("_scale") else quantized[idx][0])
      for idx, tgt_key in group.targets
  ]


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
      kv_tp_size: Optional[int] = None,
      moe_mlp_tp_size: Optional[int] = None,
  ):
    self.config = config
    self.tp = resolve_rollout_tp(config, tp)
    self.kv_tp_size = kv_tp_size if kv_tp_size is not None else (config.kv_tp_size or self.tp)
    self.moe_mlp_tp_size = moe_mlp_tp_size if moe_mlp_tp_size is not None else (config.moe_mlp_tp_size or self.tp)
    self.fp8_moe = fp8_moe if fp8_moe is not None else bool(config.fp8_moe or config.rollout_fp8_moe)
    self.moe_fused_layout = moe_fused_layout
    self.allow_unused_source_keys = allow_unused_source_keys
    self.debug = debug
    if prefuse_moe_weights is not None:
      self.prefuse_moe_weights = prefuse_moe_weights
    else:
      self.prefuse_moe_weights = getattr(config, "prefuse_moe_weights", False)
    self.padded_base_moe_mlp_dim = getattr(config, "padded_base_moe_mlp_dim", None)
    self.compute_dtype = normalize_dtype(config.dtype)
    cfg_rollout_dtype = getattr(config, "rollout_weight_dtype", None) or None
    if target_dtype is not None:
      self.target_dtype = target_dtype
    elif cfg_rollout_dtype is not None:
      self.target_dtype = cfg_rollout_dtype
    else:
      self.target_dtype = getattr(config, "weight_dtype", None)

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

  def _build_target_free_plan(
      self,
      src_flat: Mapping[Tuple[Any, ...], Any],
  ) -> List[_PlanEntry]:
    """Builds the conversion plan directly from source keys and config without target state."""
    plan: List[_PlanEntry] = []
    consumed_wi_1 = set()

    for src_key in src_flat:
      if _is_non_weight_path(src_key):
        continue
      if src_key in consumed_wi_1:
        continue

      if "layers" not in src_key:
        plan.append(_PlanEntry(src_key, (src_key,), None, "identity"))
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

      if fuse_moe:
        consumed_wi_1.add(wi_1_key)
        for slot, local_index in slot_refs:
          for b in range(self.num_blocks):
            global_idx = b * self.cycle + slot
            tgt_key = prefix + (f"layers_{global_idx}",) + suffix[:-1] + ("wi",)
            plan.append(_PlanEntry(tgt_key, (src_key, wi_1_key), b, "fuse_moe", local_index))
            if self.fp8_moe and is_expert_kernel:
              tgt_scale_key = prefix + (f"layers_{global_idx}",) + suffix[:-1] + ("wi_scale",)
              plan.append(_PlanEntry(tgt_scale_key, (src_key, wi_1_key), b, "fuse_moe", local_index))
      elif self.prefuse_moe_weights and suffix and suffix[-1] == "wi_1" and (src_key[:-1] + ("wi_0",) in src_flat):
        continue
      else:
        is_wo = bool(suffix and suffix[-1] == "wo")
        is_wi = bool(suffix and suffix[-1] in ("wi", "wi_0", "wi_1"))
        for slot, local_index in slot_refs:
          for b in range(self.num_blocks):
            global_idx = b * self.cycle + slot
            tgt_key = prefix + (f"layers_{global_idx}",) + suffix
            plan.append(_PlanEntry(tgt_key, (src_key,), b, "slice", local_index))
            if self.fp8_moe and is_expert_kernel and (is_wo or is_wi):
              scale_name = suffix[-1] + "_scale"
              tgt_scale_key = prefix + (f"layers_{global_idx}",) + suffix[:-1] + (scale_name,)
              plan.append(_PlanEntry(tgt_scale_key, (src_key,), b, "slice", local_index))

    return plan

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
      candidates = self._scanned_candidates(lookup_key, prefix_len, suffix_start, slot)

      # 2. Scanned source, sliced at this block index.
      matched = next(((c, li) for c, li in candidates if c in src_flat), None)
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

      unmatched.append(tgt_key)

    self._validate_plan(src_flat, tgt_flat, unmatched, consumed)
    return plan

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

  def _slice_bulk_target_free(self, val: Any, path: str):
    """Returns target-free slices for a scanned parameter."""
    last_key = path.split(".")[-1]
    is_kv = "key.kernel" in path or "value.kernel" in path
    if isinstance(val, jax.ShapeDtypeStruct):
      unrolled_shape = list(val.shape[: self.scan_axis] + val.shape[self.scan_axis + 1 :])
      if last_key in MOE_MLP_WEIGHTS and self.padded_base_moe_mlp_dim is not None:
        if last_key == "wo":
          if self.padded_base_moe_mlp_dim > unrolled_shape[1]:
            unrolled_shape[1] = self.padded_base_moe_mlp_dim
        elif last_key in ("wi_0", "wi_1", "wi"):
          if self.padded_base_moe_mlp_dim > unrolled_shape[-1]:
            unrolled_shape[-1] = self.padded_base_moe_mlp_dim
      if (
          is_kv
          and self.kv_replication > 1
          and (self.base_num_kv_heads is None or unrolled_shape[-2] == self.base_num_kv_heads)
      ):
        unrolled_shape[-2] = unrolled_shape[-2] * self.kv_replication
      return tuple(jax.ShapeDtypeStruct(tuple(unrolled_shape), val.dtype) for _ in range(val.shape[self.scan_axis]))

    if last_key in MOE_MLP_WEIGHTS and self.padded_base_moe_mlp_dim is not None:
      if last_key == "wo":
        intermediate_axis = 2 if self.scan_axis <= 1 else 1
        if self.padded_base_moe_mlp_dim > val.shape[intermediate_axis]:
          pad_amount = self.padded_base_moe_mlp_dim - val.shape[intermediate_axis]
          pad_spec = [(0, 0)] * val.ndim
          pad_spec[intermediate_axis] = (0, pad_amount)
          val = jnp.pad(val, pad_spec)
      elif last_key in ("wi_0", "wi_1"):
        intermediate_axis = len(val.shape) - 1
        if self.padded_base_moe_mlp_dim > val.shape[intermediate_axis]:
          pad_amount = self.padded_base_moe_mlp_dim - val.shape[intermediate_axis]
          pad_spec = [(0, 0)] * val.ndim
          pad_spec[intermediate_axis] = (0, pad_amount)
          val = jnp.pad(val, pad_spec)

    if is_kv and self.kv_replication > 1 and (self.base_num_kv_heads is None or val.shape[-2] == self.base_num_kv_heads):
      val = _jit_repeat_axes(val, ((-2, self.kv_replication),))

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
  ):
    """Executes a conversion plan group without a target state."""
    path = group.source_path
    target_dtype = self._resolve_target_dtype()

    if group.op == "identity":
      raw_val = src_flat[group.source_keys[0]]
      val = _cast_target_free_floating_leaf(raw_val, target_dtype, path)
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
      return [(tgt_key, val) for _, tgt_key in group.targets]

    # For FP8 MoE quantization, quantize from self.compute_dtype (the trainer's
    # `dtype`, typically bfloat16) to match the trainer's forward pass in
    # RoutedMoE, which casts weights to compute_dtype before fake-quantization.
    calc_dtype = self.compute_dtype if group.quantize_to_fp8 else target_dtype
    if group.op == "fuse_moe":
      raw_0 = src_flat[group.source_keys[0]]
      raw_1 = src_flat[group.source_keys[1]]
      wi_0, wi_1 = (
          _cast_target_free_floating_leaf(self._take_cycle_slot(raw_0, group), calc_dtype, path),
          _cast_target_free_floating_leaf(self._take_cycle_slot(raw_1, group), calc_dtype, path),
      )
      self._check_scan_axis(wi_0, path)
      per_block = self._fuse_moe_bulk_target_free(wi_0, wi_1, path, n_shards_override=n_shards_override)
      if not group.quantize_to_fp8:
        return [(tgt_key, per_block[idx]) for idx, tgt_key in group.targets]
      return _quantize_fp8_targets(group, per_block)

    # group.op == "slice"
    raw_val = src_flat[group.source_keys[0]]
    val = _cast_target_free_floating_leaf(self._take_cycle_slot(raw_val, group), calc_dtype, path)
    self._check_scan_axis(val, path)
    per_block = self._slice_bulk_target_free(val, path)
    if not group.quantize_to_fp8:
      return [(tgt_key, per_block[idx]) for idx, tgt_key in group.targets]
    return _quantize_fp8_targets(group, per_block)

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

  def _execute_group_target_free_cached(self, group_idx: int, group: _PlanGroup, src_flat):
    """Executes non-identity `group` via a cached per-group `jax.jit` executable."""
    if group.op == "identity" or self.debug:
      return self._execute_group_target_free(group, src_flat)
    ops = tuple(src_flat[k] for k in group.source_keys)
    if not all(isinstance(op, jax.Array) for op in ops):
      return self._execute_group_target_free(group, src_flat)
    n_shards_override = self._resolve_target_free_moe_shards(group, ops[0])
    cache_key = (group_idx, n_shards_override, self._resolve_target_dtype())
    compiled_fn = self._compiled_target_free_groups.get(cache_key)
    if compiled_fn is None:
      src_keys = group.source_keys

      def _group_fn(
          *group_ops,
          _group=group,
          _keys=src_keys,
          _n_shards=n_shards_override,
      ):
        local_src = dict(zip(_keys, group_ops))
        pairs = self._execute_group_target_free(_group, local_src, n_shards_override=_n_shards)
        return tuple(arr for _, arr in pairs)

      compiled_fn = jax.jit(_group_fn)
      self._compiled_target_free_groups[cache_key] = compiled_fn
    out_arrays = compiled_fn(*ops)
    return [(tgt_key, arr) for (_, tgt_key), arr in zip(group.targets, out_arrays)]

  def _execute_group(self, group: _PlanGroup, src_flat, tgt_flat):
    """Produces every target leaf in `group`. Returns (target_key, array) pairs."""
    # Shape, sharding and dtype come from a weight target: in an FP8 group the first target may be an (E, 1, out) scale.
    first_tgt_key = next((k for _, k in group.targets if not str(k[-1]).endswith("_scale")), group.targets[0][1])
    first_tgt = tgt_flat[first_tgt_key]
    path = group.source_path

    if group.op == "identity":
      val = _apply_dtype_cast(src_flat[group.source_keys[0]], first_tgt.dtype, path)
      out = _align_per_axis(val, first_tgt.shape, getattr(first_tgt, "sharding", None), path)
      return [(tgt_key, out) for _, tgt_key in group.targets]

    # For FP8 MoE quantization, quantize from self.compute_dtype (the trainer's
    # `dtype`, typically bfloat16) to match the trainer's forward pass in
    # RoutedMoE, which casts weights to compute_dtype before fake-quantization.
    calc_dtype = self.compute_dtype if group.quantize_to_fp8 else first_tgt.dtype
    if group.op == "fuse_moe":
      wi_0, wi_1 = (
          _apply_dtype_cast(self._take_cycle_slot(src_flat[k], group), calc_dtype, path) for k in group.source_keys
      )
      self._check_scan_axis(wi_0, path)
      per_block = self._fuse_moe_bulk(wi_0, wi_1, first_tgt, path)
    else:  # "slice"
      val = _apply_dtype_cast(self._take_cycle_slot(src_flat[group.source_keys[0]], group), calc_dtype, path)
      self._check_scan_axis(val, path)
      per_block = _bulk_align_and_unstack(val, self.scan_axis, first_tgt, path)

    if not group.quantize_to_fp8:
      return [(tgt_key, per_block[idx]) for idx, tgt_key in group.targets]

    outs = []
    for tgt_key, arr in _quantize_fp8_targets(group, per_block):
      tgt_val = tgt_flat[tgt_key]
      if str(tgt_key[-1]).endswith("_scale"):
        arr = arr.astype(tgt_val.dtype)
      if getattr(tgt_val, "sharding", None) is not None:
        arr = jax.lax.with_sharding_constraint(arr, tgt_val.sharding)
      outs.append((tgt_key, arr))
    return outs

  def _take_cycle_slot(self, val, group: _PlanGroup):
    """Drops the nested cycle-slot axis from a `local_layers` source.

    Runs before any dtype cast, so that only the selected slot is cast.
    """
    if group.local_index is None:
      return val
    slot_axis = self.scan_axis + 1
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

  def _check_scan_axis(self, val, path: str) -> None:
    if val.shape[self.scan_axis] != self.num_blocks:
      raise ConversionPlanError(
          f"Expected {self.num_blocks} scanned blocks on axis "
          f"{self.scan_axis} of {path}, found shape {val.shape}. Check "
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
      self._groups = _group_plan(self._plan, fp8_moe=self.fp8_moe, src_flat=src_flat)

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
      self._groups = _group_plan(self._plan, fp8_moe=self.fp8_moe, src_flat=src_flat)
      self._compiled_target_free_groups.clear()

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
