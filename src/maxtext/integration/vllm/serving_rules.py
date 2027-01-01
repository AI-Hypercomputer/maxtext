# Copyright 2023–2027 Google LLC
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

"""Long-term `maxtext` sampler layout rules and interim `vllm_torchax` RL serving rules."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import functools
import re
from typing import Any

import jax.numpy as jnp
import numpy as np

from maxtext.common import common_types
from maxtext.integration.vllm import convert_utils
from maxtext.utils import checkpoint_dtype_utils
from maxtext.weights import ops
from maxtext.weights.errors import PlanError
from maxtext.weights.layout import DtypePolicy, Layout, LayoutRule, Names
from maxtext.weights.rules import ModelSpec

_TRUE_STRS = frozenset({"true", "1", "yes", "t", "y"})
_FALSE_STRS = frozenset({"false", "0", "no", "f", "n"})
_PATH_COMPONENT_RE = re.compile(r"\[([^\]]*)\]|([^.\[\]]+)")
_FOLDED_INDEX_RE = re.compile(r"^(.+?)_(\d+)$")


def parse_bool(v: Any) -> bool:
  """Parses a Python bool or standard boolean string, raising ValueError otherwise."""
  if isinstance(v, bool):
    return v
  if isinstance(v, str):
    cleaned = v.strip().lower()
    if cleaned in _TRUE_STRS:
      return True
    if cleaned in _FALSE_STRS:
      return False
  raise ValueError(f"Expected bool or boolean string, got {v!r}")


def normalize_target_dtype(dt: Any) -> Any:
  """Normalizes string, enum, numpy, jax, or torch dtype without importing torch."""
  unwrapped = getattr(dt, "value", dt)
  if unwrapped is None:
    return None
  if isinstance(unwrapped, str):
    cleaned = unwrapped.strip()
    if not cleaned or cleaned.lower() == "auto":
      return None
    if cleaned.startswith("torch."):
      cleaned = cleaned[len("torch.") :]
    return convert_utils.normalize_dtype(cleaned)
  if type(unwrapped).__module__ == "torch" or str(unwrapped).startswith("torch."):
    text = str(unwrapped).removeprefix("torch.")
    return convert_utils.normalize_dtype(text)
  return convert_utils.normalize_dtype(unwrapped)


def _first_positive_int(*candidates: Any) -> int | None:
  for val in candidates:
    if val is not None and not isinstance(val, bool) and int(val) > 0:
      return int(val)
  return None


def _resolve_bool(overrides: Mapping[str, Any], hints: Mapping[str, Any], o_key: str, h_key: str, fallback: bool) -> bool:
  if overrides.get(o_key) is not None:
    return parse_bool(overrides[o_key])
  if hints.get(h_key) is not None:
    return parse_bool(hints[h_key])
  return bool(fallback)


def _resolve_tp_dims(
    config: Any,
    hints: Mapping[str, Any],
    strategy: Mapping[str, Any],
    overrides: Mapping[str, Any],
) -> tuple[int, int, int]:
  """Resolves `(tp, kv_tp, moe_tp)` with `overrides > sharding_hints > config` precedence."""
  tp = _first_positive_int(
      overrides.get("tp"), hints.get("tensor_parallel_size"), strategy.get("tensor_parallelism")
  ) or convert_utils.resolve_rollout_tp(config, 1)
  cfg_kv = _first_positive_int(config.kv_tp_size)
  explicit_kv = _first_positive_int(
      overrides.get("kv_tp"), hints.get("kv_tp_size"), cfg_kv if (cfg_kv or 1) > 1 else None
  )
  kv_tp = explicit_kv if explicit_kv is not None else 1

  cfg_moe = _first_positive_int(config.moe_mlp_tp_size)
  moe_tp = _first_positive_int(
      overrides.get("moe_tp"), hints.get("moe_mlp_tp_size"), cfg_moe if (cfg_moe or 1) > 1 else None
  )
  if moe_tp is None:
    moe_tp = 1 if (explicit_kv is not None and explicit_kv > 1 and (cfg_moe or 1) == 1) else tp
  return tp, kv_tp, moe_tp


def _resolve_target_dtype(
    config: Any, hints: Mapping[str, Any], overrides: Mapping[str, Any], backend: str | None
) -> Any:
  explicit = normalize_target_dtype(overrides.get("target_dtype")) or normalize_target_dtype(hints.get("target_dtype"))
  if explicit is not None:
    return explicit
  if backend in ("vllm_torchax", "vllm_torch"):
    return jnp.bfloat16
  return normalize_target_dtype(config.rollout_weight_dtype) or normalize_target_dtype(config.weight_dtype)


def _resolve_present(
    overrides: Mapping[str, Any], hints: Mapping[str, Any] | None, o_key: str, h_key: str, default: Any
) -> Any:
  if o_key in overrides:
    return overrides[o_key]
  if hints is not None and h_key in hints:
    return hints[h_key]
  return default


@dataclasses.dataclass(frozen=True)
class Topology:
  """Sampler parallelism and quantization topology for RL rollout layout derivation."""

  tp: int
  kv_tp: int
  moe_tp: int
  prefuse_moe: bool
  split_prefused_wi: bool = False
  padded_base_moe_mlp_dim: int | None = None
  fp8_moe: bool = False
  compute_dtype: Any = jnp.bfloat16
  target_dtype: Any = None
  moe_fused_layout: str = convert_utils.MoEFusedLayout.PER_SHARD_INTERLEAVE
  vllm_attn_dp: int | None = None
  vllm_enable_dp_attention: bool = False
  vllm_use_ep: bool = False

  @classmethod
  def from_config(
      cls,
      config: Any,
      sharding_hints: Mapping[str, Any] | None = None,
      *,
      backend: str | None = None,
      **overrides: Any,
  ) -> Topology:
    """Resolves sampler topology with strict precedence: `**overrides > sharding_hints > config`."""
    unknown = overrides.keys() - {f.name for f in dataclasses.fields(cls)}
    if unknown:
      raise TypeError(f"Unknown Topology overrides: {sorted(unknown)}")
    hints = sharding_hints or {}
    additional_cfg = convert_utils._as_dict(config.vllm_additional_config)  # pylint: disable=protected-access
    strategy = (additional_cfg.get("sharding") or {}).get("sharding_strategy") or {}
    tp, kv_tp, moe_tp = _resolve_tp_dims(config, hints, strategy, overrides)
    default_ep = bool(config.enable_expert_parallel or int(strategy.get("expert_parallelism", 1) or 1) > 1)
    default_dp_attn = bool(strategy.get("enable_dp_attention", False) or config.enable_dp_attention)
    default_fp8 = bool(config.fp8_moe or config.rollout_fp8_moe)
    compute_raw = overrides["compute_dtype"] if "compute_dtype" in overrides else config.dtype
    return cls(
        tp=tp,
        kv_tp=kv_tp,
        moe_tp=moe_tp,
        prefuse_moe=_resolve_bool(
            overrides, hints, "prefuse_moe", "prefuse_moe", convert_utils.resolve_prefuse_moe_weights(config)
        ),
        split_prefused_wi=parse_bool(overrides["split_prefused_wi"]) if "split_prefused_wi" in overrides else False,
        padded_base_moe_mlp_dim=_resolve_present(
            overrides,
            sharding_hints,
            "padded_base_moe_mlp_dim",
            "padded_base_moe_mlp_dim",
            config.padded_base_moe_mlp_dim,
        ),
        fp8_moe=_resolve_bool(overrides, hints, "fp8_moe", "fp8_moe", default_fp8),
        compute_dtype=normalize_target_dtype(compute_raw),
        target_dtype=_resolve_target_dtype(config, hints, overrides, backend or config.rollout_backend),
        moe_fused_layout=overrides.get("moe_fused_layout", convert_utils.MoEFusedLayout.PER_SHARD_INTERLEAVE),
        vllm_attn_dp=_resolve_present(
            overrides, sharding_hints, "vllm_attn_dp", "attn_dp_size", strategy.get("attn_dp_size")
        ),
        vllm_enable_dp_attention=_resolve_bool(
            overrides, hints, "vllm_enable_dp_attention", "enable_dp_attention", default_dp_attn
        ),
        vllm_use_ep=_resolve_bool(overrides, hints, "vllm_use_ep", "enable_expert_parallel", default_ep),
    )


def _canonical_key(key: str) -> str:
  """Returns the canonical dotted key Tunix `_param_key` reports in Raiden metadata."""
  segments: list[str] = []
  for bracketed, dotted in _PATH_COMPONENT_RE.findall(key):
    component = (bracketed or dotted).strip("'\"")
    folded = _FOLDED_INDEX_RE.match(component)
    segments.extend(folded.groups() if folded else (component,))
  while segments and segments[0] in ("base", "model"):
    segments.pop(0)
  if segments and segments[-1] == "value":
    segments.pop()
  return ".".join(segments)


def _dtype_from_item_sizes(
    item_sizes: Mapping[str, int] | None, dst_keys: tuple[str, ...], target_np: np.dtype[Any] | None
) -> np.dtype[Any] | None:
  """Resolves target dtype from per-variable `item_size` bytes, by exact key then canonical key."""
  if not item_sizes:
    return None
  defaults = {4: np.dtype(np.float32), 2: np.dtype(jnp.bfloat16), 1: ops.np_dtype("float8_e4m3fn")}
  for k in dst_keys:
    sz = item_sizes[k] if k in item_sizes else item_sizes.get(_canonical_key(k))
    if sz is None:
      continue
    if sz not in defaults:
      raise ValueError(f"Unsupported rollout item size {sz} for {k!r}; expected 1, 2, or 4 bytes.")
    return target_np if (target_np is not None and target_np.itemsize == sz) else defaults[sz]
  return None


def _rl_policy_eval(
    model_name: str,
    target_np: np.dtype[Any] | None,
    b3_passthrough: bool,
    upcast_a_log: bool,
    item_sizes: Mapping[str, int] | None,
    src_keys: tuple[str, ...],
    dst_keys: tuple[str, ...],
    current_dtype: np.dtype[Any],
) -> np.dtype[Any] | None:
  """RL dtype policy body: returns the target dtype for one leaf, or None to keep its dtype."""
  if not jnp.issubdtype(np.dtype(current_dtype), jnp.floating):
    return None
  if b3_passthrough:
    return None
  if (override := _dtype_from_item_sizes(item_sizes, dst_keys, target_np)) is not None:
    return override
  if any(checkpoint_dtype_utils.is_full_precision_param_key(k, model_name=model_name) for k in (*src_keys, *dst_keys)):
    return np.dtype(np.float32)
  if any(k.endswith(".e_score_correction_bias") for k in dst_keys):
    return np.dtype(np.float32)
  if upcast_a_log and any(k.endswith(".linear_attn.A_log") for k in dst_keys):
    return np.dtype(np.float32)
  return target_np


def _is_b3_passthrough(spec: ModelSpec, topology: Topology) -> bool:
  """True when an FP8 trainer syncs to an FP8 sampler without `fp8_moe` re-quantization."""
  fp8 = ops.np_dtype("float8_e4m3fn")
  target_is_fp8 = topology.target_dtype is not None and np.dtype(topology.target_dtype) == fp8
  return spec.weight_dtype == fp8 and target_is_fp8 and not topology.fp8_moe


def rl_dtype_policy(
    cfg: Any,
    spec: ModelSpec,
    topology: Topology,
    *,
    backend: str | None = None,
    rollout_item_sizes: Mapping[str, int] | None = None,
) -> DtypePolicy:
  """Returns the RL `DtypePolicy` preserving non-floating, full-precision, and B3 FP8 leaves."""
  resolved_backend = backend or cfg.rollout_backend
  target_np = np.dtype(topology.target_dtype) if topology.target_dtype is not None else None
  item_sizes = dict(rollout_item_sizes) if rollout_item_sizes is not None else None
  return functools.partial(
      _rl_policy_eval,
      spec.model_name,
      target_np,
      _is_b3_passthrough(spec, topology),
      resolved_backend in ("vllm_torchax", "vllm_torch"),
      item_sizes,
  )


def _scale_dim(dim: int, block_size: int) -> int:
  return dim if dim < block_size else dim // block_size


def _canonical_leaf_shapes(src: Layout) -> dict[str, tuple[int, ...]]:
  """Infers canonical (post-invert(src.rules)) per-layer key shapes from `src.leaves` and `src.rules`."""
  if src.leaves is None:
    raise PlanError("invalid_rule", ["maxtext rollout_layout requires populated src.leaves"])
  shapes: dict[str, tuple[int, ...]] = {k: v.shape for k, v in src.leaves.items()}
  consumed: set[str] = set()
  for rule in reversed(src.rules):
    if len(rule.target_keys) != 1 or rule.target_keys[0] not in shapes:
      continue
    in_key = rule.target_keys[0]
    in_shape = shapes[in_key]
    consumed.add(in_key)
    inv_ops = ops.invert(rule.ops)
    if len(inv_ops) == 1 and "unstack" in inv_ops[0]:
      axis = int(inv_ops[0]["unstack"]["axis"]) % len(in_shape)
      out_shape = in_shape[:axis] + in_shape[axis + 1 :]
      for out_k in rule.source_keys:
        shapes[out_k] = out_shape
    elif not inv_ops and len(rule.source_keys) == 1:
      shapes[rule.source_keys[0]] = in_shape
  return {k: v for k, v in shapes.items() if k not in consumed and not k.startswith(ops.TMP_KEY_PREFIX)}


def _per_shard_pad_ops(
    shape: tuple[int, ...], axis: int, padded_dim: int, n_shards: int, layout_mode: str
) -> list[ops.Op]:
  """Ops that zero-pad `axis` to `padded_dim`: per shard when interleaved, on the tail otherwise."""
  dim = shape[axis]
  if padded_dim <= dim:
    return []
  if layout_mode == convert_utils.MoEFusedLayout.CONCAT or n_shards <= 1:
    return [{"pad": {"axis": axis, "sizes": [0, padded_dim - dim]}}]
  chunk, padded_chunk = dim // n_shards, padded_dim // n_shards
  split_shape = [*shape[:axis], n_shards, chunk, *shape[axis + 1 :]]
  padded_shape = [*shape[:axis], n_shards, padded_chunk, *shape[axis + 1 :]]
  final_shape = [*shape[:axis], padded_dim, *shape[axis + 1 :]]
  return [
      {"reshape": {"src_shape": list(shape), "dst_shape": split_shape}},
      {"pad": {"axis": axis + 1, "sizes": [0, padded_chunk - chunk]}},
      {"reshape": {"src_shape": padded_shape, "dst_shape": final_shape}},
  ]


def _fuse_wi_ops(shape: tuple[int, ...], padded_dim: int, n_shards: int, layout_mode: str) -> list[ops.Op]:
  """Ops that pad and fuse `(wi_0, wi_1)` into `wi`: per-shard interleaved or `[gate | up]` concatenated."""
  e, emb, dim = shape
  if layout_mode == convert_utils.MoEFusedLayout.CONCAT:
    pad = [{"pad": {"axis": 2, "sizes": [0, padded_dim - dim]}}] if padded_dim > dim else []
    return [*pad, {"concat": {"axis": 2, "sizes": [padded_dim, padded_dim]}}]
  chunk, padded_chunk = dim // n_shards, padded_dim // n_shards
  out_ops: list[ops.Op] = [{"reshape": {"src_shape": [e, emb, dim], "dst_shape": [e, emb, n_shards, chunk]}}]
  if padded_chunk > chunk:
    out_ops.append({"pad": {"axis": 3, "sizes": [0, padded_chunk - chunk]}})
  out_ops.append({"concat": {"axis": 3, "sizes": [padded_chunk, padded_chunk]}})
  out_ops.append({"reshape": {"src_shape": [e, emb, n_shards, 2 * padded_chunk], "dst_shape": [e, emb, 2 * padded_dim]}})
  return out_ops


def _emit_maybe_fp8_moe_rules(
    src_keys: tuple[str, ...],
    dst_key: str,
    base_ops: list[ops.Op],
    topology: Topology,
) -> list[LayoutRule]:
  """Emits the MoE rule for `dst_key`, routed through `quantize_fp8` tmp keys under `fp8_moe`."""
  if not topology.fp8_moe:
    return [LayoutRule(src_keys, (dst_key,), tuple(base_ops))] if (base_ops or src_keys != (dst_key,)) else []
  q_kw: dict[str, Any] = {"channel_axis": 2, "fp8_dtype": "float8_e4m3fn"}
  if topology.compute_dtype is not None:
    q_kw["input_dtype"] = np.dtype(topology.compute_dtype).name
  q_tmp, s_tmp = f"{ops.TMP_KEY_PREFIX}{dst_key}:q", f"{ops.TMP_KEY_PREFIX}{dst_key}:s"
  return [
      LayoutRule(src_keys, (q_tmp, s_tmp), (*base_ops, {"quantize_fp8": q_kw}), sharding=None),
      LayoutRule((q_tmp,), (dst_key,), (), sharding=None),
      LayoutRule((s_tmp,), (f"{dst_key}_scale",), (), sharding=None),
  ]


def _validate_maxtext_fp8_moe(spec: ModelSpec, topology: Topology, padded_dim: int) -> None:
  """Raises `quant_block_indivisible` when MoE padding or sharding breaks block alignment."""
  b = spec.weight_block_size
  if b is None:
    return
  moe_dim = spec.moe_mlp_dim
  crossed = (moe_dim < b <= 2 * padded_dim) if topology.prefuse_moe else (moe_dim < b <= padded_dim)
  if crossed:
    raise PlanError(
        "quant_block_indivisible", [f"MoE dim crosses weight_block_size={b} (src={moe_dim}, padded={padded_dim})"]
    )
  if padded_dim >= b and padded_dim % b != 0:
    raise PlanError("quant_block_indivisible", [f"padded_dim={padded_dim} not divisible by weight_block_size={b}"])
  is_interleave = topology.moe_fused_layout == convert_utils.MoEFusedLayout.PER_SHARD_INTERLEAVE
  if (
      is_interleave
      and moe_dim >= b
      and ((moe_dim // topology.moe_tp) % b != 0 or (padded_dim // topology.moe_tp) % b != 0)
  ):
    raise PlanError("quant_block_indivisible", [f"Per-shard MoE chunk indivisible by weight_block_size={b}"])


def _validate_maxtext_kv(spec: ModelSpec, topology: Topology, *, is_b3_fp8: bool) -> None:
  if topology.kv_tp % spec.num_kv_heads != 0:
    raise PlanError("sharding_indivisible", [f"kv_tp={topology.kv_tp} not divisible by num_kv_heads={spec.num_kv_heads}"])
  b = spec.weight_block_size
  if is_b3_fp8 and b is not None and (spec.num_kv_heads >= b or topology.kv_tp >= b):
    raise PlanError("quant_block_indivisible", [f"KV scale repeat requires num_kv_heads and kv_tp < {b}"])


def _validate_maxtext_rollout(
    cfg: Any,
    spec: ModelSpec,
    topology: Topology,
    *,
    is_b3_fp8: bool,
    needs_kv: bool,
    needs_moe: bool,
) -> tuple[int, bool]:
  """Validates KV and MoE divisibility upfront and returns `(padded_dim, routed_scales)`."""
  if is_b3_fp8 and spec.weight_block_size is None:
    raise PlanError("invalid_rule", ["B3 RL sync requires blockwise FP8 (weight_block_size must not be None)"])
  if needs_kv:
    _validate_maxtext_kv(spec, topology, is_b3_fp8=is_b3_fp8)

  moe_dim = spec.moe_mlp_dim
  padded_dim = max(moe_dim, topology.padded_base_moe_mlp_dim or moe_dim)
  routed_scales = is_b3_fp8 and not common_types.is_module_unquantized(cfg, "routed_experts")
  if not needs_moe:
    return padded_dim, routed_scales
  is_interleave = topology.moe_fused_layout == convert_utils.MoEFusedLayout.PER_SHARD_INTERLEAVE
  if not is_interleave and topology.moe_fused_layout != convert_utils.MoEFusedLayout.CONCAT:
    raise PlanError("invalid_rule", [f"Unknown moe_fused_layout: {topology.moe_fused_layout!r}"])
  if is_interleave and (moe_dim % topology.moe_tp != 0 or padded_dim % topology.moe_tp != 0):
    raise PlanError("sharding_indivisible", [f"moe_mlp_dim={moe_dim} or padded={padded_dim} % moe_tp={topology.moe_tp}"])
  if routed_scales:
    _validate_maxtext_fp8_moe(spec, topology, padded_dim)
  return padded_dim, routed_scales


def _maxtext_kv_rules(
    canonical_shapes: Mapping[str, tuple[int, ...]],
    spec: ModelSpec,
    topology: Topology,
    *,
    is_b3_fp8: bool,
) -> list[LayoutRule]:
  """Rules that repeat decoder key/value heads (and their B3 FP8 scales) up to `kv_tp`."""
  rep = topology.kv_tp // spec.num_kv_heads
  rules_out: list[LayoutRule] = []
  for key, shape in sorted(canonical_shapes.items()):
    # Vision/audio tower attention shares the `-key-kernel` suffix but is never KV-replicated.
    if not key.startswith("params-decoder-") or not key.endswith(("-key-kernel", "-value-kernel")):
      continue
    if len(shape) < 2 or shape[-2] != spec.num_kv_heads:
      continue
    axis = len(shape) - 2
    rules_out.append(LayoutRule((key,), (key,), ({"repeat": {"axis": axis, "times": rep}},)))
    scale_k = f"{key}_scale"
    if is_b3_fp8 and scale_k in canonical_shapes:
      rules_out.append(LayoutRule((scale_k,), (scale_k,), ({"repeat": {"axis": axis, "times": rep}},)))
  if not rules_out:
    raise PlanError("invalid_rule", ["KV replication applies but no matching key/value kernel keys found in src"])
  return rules_out


def _moe_wi_pair_rules(
    wi_0: str,
    wi_1: str,
    prefix: str,
    canonical_shapes: Mapping[str, tuple[int, ...]],
    topology: Topology,
    padded_dim: int,
    scale_padded: int,
    routed_scales: bool,
) -> list[LayoutRule]:
  """Rules for one `(wi_0, wi_1)` pair: fused into `wi` when prefused, else padded in place."""
  out: list[LayoutRule] = []
  if topology.prefuse_moe:
    ops_wi = _fuse_wi_ops(canonical_shapes[wi_0], padded_dim, topology.moe_tp, topology.moe_fused_layout)
    out.extend(_emit_maybe_fp8_moe_rules((wi_0, wi_1), f"{prefix}-wi", ops_wi, topology))
    if routed_scales and f"{wi_0}_scale" in canonical_shapes and f"{wi_1}_scale" in canonical_shapes:
      s_ops = _fuse_wi_ops(canonical_shapes[f"{wi_0}_scale"], scale_padded, topology.moe_tp, topology.moe_fused_layout)
      out.append(LayoutRule((f"{wi_0}_scale", f"{wi_1}_scale"), (f"{prefix}-wi_scale",), tuple(s_ops)))
    return out
  for wk in (wi_0, wi_1):
    pad_ops = _per_shard_pad_ops(canonical_shapes[wk], 2, padded_dim, topology.moe_tp, topology.moe_fused_layout)
    out.extend(_emit_maybe_fp8_moe_rules((wk,), wk, pad_ops, topology))
    if routed_scales and f"{wk}_scale" in canonical_shapes:
      s_ops = _per_shard_pad_ops(
          canonical_shapes[f"{wk}_scale"], 2, scale_padded, topology.moe_tp, topology.moe_fused_layout
      )
      if s_ops:
        out.append(LayoutRule((f"{wk}_scale",), (f"{wk}_scale",), tuple(s_ops)))
  return out


def _moe_wo_rules(
    key: str,
    shape: tuple[int, ...],
    canonical_shapes: Mapping[str, tuple[int, ...]],
    topology: Topology,
    padded_dim: int,
    scale_padded: int,
    routed_scales: bool,
) -> list[LayoutRule]:
  """Rules that pad one routed `wo` (and its B3 FP8 scale) on the MoE hidden axis."""
  pad_ops = _per_shard_pad_ops(shape, 1, padded_dim, topology.moe_tp, topology.moe_fused_layout)
  out = _emit_maybe_fp8_moe_rules((key,), key, pad_ops, topology)
  scale_k = f"{key}_scale"
  if routed_scales and scale_k in canonical_shapes:
    s_ops = _per_shard_pad_ops(canonical_shapes[scale_k], 1, scale_padded, topology.moe_tp, topology.moe_fused_layout)
    if s_ops:
      out.append(LayoutRule((scale_k,), (scale_k,), tuple(s_ops)))
  return out


def _maxtext_moe_rules(
    canonical_shapes: Mapping[str, tuple[int, ...]],
    spec: ModelSpec,
    topology: Topology,
    padded_dim: int,
    routed_scales: bool,
) -> list[LayoutRule]:
  """Rules for every routed-expert `wi_0`/`wi_1`/`wo` key found structurally in the source."""
  rules_out: list[LayoutRule] = []
  matched = False
  b = spec.weight_block_size
  scale_padded = _scale_dim(padded_dim, b) if (routed_scales and b is not None) else padded_dim
  for key, shape in sorted(canonical_shapes.items()):
    if len(shape) != 3:
      continue
    if key.endswith("-wi_0") and f"{key[: -len('-wi_0')]}-wi_1" in canonical_shapes:
      prefix = key[: -len("-wi_0")]
      matched = True
      rules_out.extend(
          _moe_wi_pair_rules(
              key, f"{prefix}-wi_1", prefix, canonical_shapes, topology, padded_dim, scale_padded, routed_scales
          )
      )
    elif key.endswith("-wo"):
      matched = True
      rules_out.extend(_moe_wo_rules(key, shape, canonical_shapes, topology, padded_dim, scale_padded, routed_scales))
  if not matched:
    raise PlanError("invalid_rule", ["MoE transforms apply but no routed-expert wi_0/wi_1/wo keys matched src"])
  return rules_out


def _validate_torchax_qwen35(spec: ModelSpec, topology: Topology) -> tuple[int, int]:
  """Validates the interim TorchAX scope and divisibility; returns `(attn_shards, moe_shards)`."""
  if spec.decoder_block != "qwen3_5" or spec.num_experts <= 1 or topology.fp8_moe:
    raise PlanError(
        "invalid_rule",
        [f"Interim vllm_torchax supports Qwen3.5 MoE without fp8_moe only (got {spec.decoder_block!r})"],
    )
  if spec.weight_dtype == ops.np_dtype("float8_e4m3fn"):
    raise PlanError("dtype_mismatch", ["Interim vllm_torchax targets bfloat16; FP8 trainer weights require dst_rule RPC"])
  if topology.vllm_enable_dp_attention and topology.vllm_attn_dp is None:
    raise PlanError("invalid_rule", ["vllm_attn_dp must be set when vllm_enable_dp_attention=True"])
  attn_dp = 1 if topology.vllm_attn_dp is None else int(topology.vllm_attn_dp)
  if attn_dp <= 0 or topology.tp % attn_dp != 0:
    raise PlanError("sharding_indivisible", [f"tp={topology.tp} not divisible by vllm_attn_dp={attn_dp}"])
  attn_shards = topology.tp // attn_dp
  moe_shards = 1 if topology.vllm_use_ep else topology.tp
  div_pairs: list[tuple[int, int, str]] = [
      (spec.num_query_heads, attn_shards, "num_query_heads"),
      (max(attn_shards, spec.num_kv_heads), min(attn_shards, spec.num_kv_heads), "kv_heads/attn_shards"),
      (spec.gdn_num_key_heads, attn_shards, "gdn_num_key_heads"),
      (spec.gdn_num_value_heads, attn_shards, "gdn_num_value_heads"),
      (spec.moe_mlp_dim, moe_shards, "moe_mlp_dim/moe_shards"),
  ]
  if spec.shared_experts > 0:
    div_pairs.append((spec.moe_mlp_dim, attn_shards, "shared_expert_dim/attn_shards"))
  bad = [f"{lbl}: {a} % {b} != 0" for a, b, lbl in div_pairs if a % b != 0]
  if bad:
    raise PlanError("sharding_indivisible", bad)
  return attn_shards, moe_shards


def _torchax_full_attn_rules(i: int, hf_p: str, vx_p: str, spec: ModelSpec, attn_shards: int) -> list[LayoutRule]:
  """HF -> TorchAX rules for one full-attention layer: per-shard `[q | k | v]` fuse with KV replication."""
  emb, nq, nkv, hd = spec.emb_dim, spec.num_query_heads, spec.num_kv_heads, spec.head_dim
  q_out, kv_out = 2 * nq * hd, nkv * hd
  kv_rep = attn_shards // nkv if attn_shards > nkv else 1
  eff_kv_out = kv_out * kv_rep
  q_shard, kv_shard = q_out // attn_shards, eff_kv_out // attn_shards
  tq, tk, tv = f"{ops.TMP_KEY_PREFIX}vx_l{i}:q", f"{ops.TMP_KEY_PREFIX}vx_l{i}:k", f"{ops.TMP_KEY_PREFIX}vx_l{i}:v"
  kv_ops: tuple[ops.Op, ...] = (
      (
          {"reshape": {"src_shape": [kv_out, emb], "dst_shape": [nkv, hd, emb]}},
          {"repeat": {"axis": 0, "times": kv_rep}},
          {"reshape": {"src_shape": [nkv * kv_rep, hd, emb], "dst_shape": [attn_shards, kv_shard, emb]}},
      )
      if kv_rep > 1
      else ({"reshape": {"src_shape": [kv_out, emb], "dst_shape": [attn_shards, kv_shard, emb]}},)
  )
  return [
      LayoutRule(
          (f"{hf_p}.self_attn.q_proj.weight",),
          (tq,),
          ({"reshape": {"src_shape": [q_out, emb], "dst_shape": [attn_shards, q_shard, emb]}},),
      ),
      LayoutRule((f"{hf_p}.self_attn.k_proj.weight",), (tk,), kv_ops),
      LayoutRule((f"{hf_p}.self_attn.v_proj.weight",), (tv,), kv_ops),
      LayoutRule(
          (tq, tk, tv),
          (f"{vx_p}.self_attn.qkv_proj.weight",),
          (
              {"concat": {"axis": 1, "sizes": [q_shard, kv_shard, kv_shard]}},
              {
                  "reshape": {
                      "src_shape": [attn_shards, q_shard + 2 * kv_shard, emb],
                      "dst_shape": [q_out + 2 * eff_kv_out, emb],
                  }
              },
              {"transpose": {"axes": [1, 0]}},
          ),
      ),
      LayoutRule(
          (f"{hf_p}.self_attn.o_proj.weight",), (f"{vx_p}.self_attn.o_proj.weight",), ({"transpose": {"axes": [1, 0]}},)
      ),
      LayoutRule((f"{hf_p}.self_attn.q_norm.weight",), (f"{vx_p}.self_attn.q_norm.weight",), ()),
      LayoutRule((f"{hf_p}.self_attn.k_norm.weight",), (f"{vx_p}.self_attn.k_norm.weight",), ()),
  ]


def _torchax_gdn_rules(i: int, hf_p: str, vx_p: str, spec: ModelSpec, attn_shards: int) -> list[LayoutRule]:
  emb = spec.emb_dim
  h_k, h_v, d_k, d_v = spec.gdn_num_key_heads, spec.gdn_num_value_heads, spec.gdn_key_head_dim, spec.gdn_value_head_dim
  k_dim, v_dim = h_k * d_k, h_v * d_v
  k_sh, v_sh, ba_sh = k_dim // attn_shards, v_dim // attn_shards, h_v // attn_shards
  p = f"{ops.TMP_KEY_PREFIX}vx_l{i}_gdn"
  tq, tk, tv = f"{p}:q", f"{p}:k", f"{p}:v"
  tqs, tks, tvs, tzs = f"{p}:qs", f"{p}:ks", f"{p}:vs", f"{p}:zs"
  return [
      LayoutRule(
          (f"{hf_p}.linear_attn.in_proj_qkv.weight",),
          (tq, tk, tv),
          ({"split": {"axis": 0, "sizes": [k_dim, k_dim, v_dim]}},),
      ),
      LayoutRule(
          (tq, tk), (tqs, tks), ({"reshape": {"src_shape": [k_dim, emb], "dst_shape": [attn_shards, k_sh, emb]}},)
      ),
      LayoutRule((tv,), (tvs,), ({"reshape": {"src_shape": [v_dim, emb], "dst_shape": [attn_shards, v_sh, emb]}},)),
      LayoutRule(
          (f"{hf_p}.linear_attn.in_proj_z.weight",),
          (tzs,),
          ({"reshape": {"src_shape": [v_dim, emb], "dst_shape": [attn_shards, v_sh, emb]}},),
      ),
      LayoutRule(
          (tqs, tks, tvs, tzs),
          (f"{vx_p}.linear_attn.in_proj_qkvz.weight",),
          (
              {"concat": {"axis": 1, "sizes": [k_sh, k_sh, v_sh, v_sh]}},
              {
                  "reshape": {
                      "src_shape": [attn_shards, 2 * k_sh + 2 * v_sh, emb],
                      "dst_shape": [2 * k_dim + 2 * v_dim, emb],
                  }
              },
              {"transpose": {"axes": [1, 0]}},
          ),
      ),
      LayoutRule(
          (f"{hf_p}.linear_attn.in_proj_b.weight", f"{hf_p}.linear_attn.in_proj_a.weight"),
          (f"{vx_p}.linear_attn.in_proj_ba.weight",),
          (
              {"reshape": {"src_shape": [h_v, emb], "dst_shape": [attn_shards, ba_sh, emb]}},
              {"concat": {"axis": 1, "sizes": [ba_sh, ba_sh]}},
              {"reshape": {"src_shape": [attn_shards, 2 * ba_sh, emb], "dst_shape": [2 * h_v, emb]}},
              {"transpose": {"axes": [1, 0]}},
          ),
      ),
      LayoutRule(
          (f"{hf_p}.linear_attn.out_proj.weight",),
          (f"{vx_p}.linear_attn.out_proj.weight",),
          ({"transpose": {"axes": [1, 0]}},),
      ),
      LayoutRule((f"{hf_p}.linear_attn.conv1d.weight",), (f"{vx_p}.linear_attn.conv1d.weight",), ()),
      LayoutRule((f"{hf_p}.linear_attn.A_log",), (f"{vx_p}.linear_attn.A_log",), ()),
      LayoutRule((f"{hf_p}.linear_attn.dt_bias",), (f"{vx_p}.linear_attn.dt_bias",), ()),
      LayoutRule((f"{hf_p}.linear_attn.norm.weight",), (f"{vx_p}.linear_attn.norm.weight",), ()),
  ]


def _torchax_moe_rules(hf_p: str, vx_p: str, spec: ModelSpec, attn_shards: int, moe_shards: int) -> list[LayoutRule]:
  """HF -> TorchAX rules for one layer's router, routed `w13`/`w2`, and shared experts."""
  e, emb, moe = spec.num_experts, spec.emb_dim, spec.moe_mlp_dim
  chunk = moe // moe_shards
  padded_chunk = convert_utils.pad_to_tpu_lanes(chunk)
  w13_ops: list[ops.Op] = [
      {"transpose": {"axes": [0, 2, 1]}},
      {"reshape": {"src_shape": [e, emb, moe], "dst_shape": [e, emb, moe_shards, chunk]}},
  ]
  if padded_chunk > chunk:
    w13_ops.append({"pad": {"axis": 3, "sizes": [0, padded_chunk - chunk]}})
  w13_ops.extend(
      [
          {"concat": {"axis": 3, "sizes": [padded_chunk, padded_chunk]}},
          {
              "reshape": {
                  "src_shape": [e, emb, moe_shards, 2 * padded_chunk],
                  "dst_shape": [e, emb, 2 * moe_shards * padded_chunk],
              }
          },
      ]
  )
  out: list[LayoutRule] = [
      LayoutRule((f"{hf_p}.mlp.gate.weight",), (f"{vx_p}.mlp.gate.weight",), ()),
      LayoutRule(
          (f"{hf_p}.mlp.experts.gate_proj.weight", f"{hf_p}.mlp.experts.up_proj.weight"),
          (f"{vx_p}.mlp.experts.routed_experts.w13_weight",),
          tuple(w13_ops),
      ),
      LayoutRule(
          (f"{hf_p}.mlp.experts.down_proj.weight",),
          (f"{vx_p}.mlp.experts.routed_experts.w2_weight",),
          ({"transpose": {"axes": [0, 2, 1]}},),
      ),
  ]
  if spec.shared_experts > 0:
    sh_tp = moe // attn_shards
    out.extend(
        [
            LayoutRule(
                (f"{hf_p}.mlp.shared_expert.gate_proj.weight", f"{hf_p}.mlp.shared_expert.up_proj.weight"),
                (f"{vx_p}.mlp.shared_expert.gate_up_proj.weight",),
                (
                    {"reshape": {"src_shape": [moe, emb], "dst_shape": [attn_shards, sh_tp, emb]}},
                    {"concat": {"axis": 1, "sizes": [sh_tp, sh_tp]}},
                    {"reshape": {"src_shape": [attn_shards, 2 * sh_tp, emb], "dst_shape": [2 * moe, emb]}},
                    {"transpose": {"axes": [1, 0]}},
                ),
            ),
            LayoutRule(
                (f"{hf_p}.mlp.shared_expert.down_proj.weight",),
                (f"{vx_p}.mlp.shared_expert.down_proj.weight",),
                ({"transpose": {"axes": [1, 0]}},),
            ),
            LayoutRule((f"{hf_p}.mlp.shared_expert_gate.weight",), (f"{vx_p}.mlp.shared_expert_gate.weight",), ()),
        ]
    )
  return out


def _torchax_rollout_layout(spec: ModelSpec, topology: Topology, policy: DtypePolicy) -> Layout:
  """Builds the interim `vllm_torchax` Layout for Qwen3.5 MoE from canonical HF keys."""
  attn_shards, moe_shards = _validate_torchax_qwen35(spec, topology)
  hf_prefix = spec.hf_prefix
  rules_out: list[LayoutRule] = [
      LayoutRule((f"{hf_prefix}.embed_tokens.weight",), ("vllm_model.language_model.model.embed_tokens.weight",), ()),
      LayoutRule((f"{hf_prefix}.norm.weight",), ("vllm_model.language_model.model.norm.weight",), ()),
  ]
  tied_keys: tuple[tuple[str, str], ...] = ()
  if spec.tie_word_embeddings:
    tied_keys = (("vllm_model.language_model.model.embed_tokens.weight", "vllm_model.language_model.lm_head.weight"),)
  else:
    rules_out.append(LayoutRule(("lm_head.weight",), ("vllm_model.language_model.lm_head.weight",), ()))

  cycle = spec.inhomogeneous_layer_cycle_interval
  for i in range(spec.num_decoder_layers):
    hf_p, vx_p = f"{hf_prefix}.layers.{i}", f"vllm_model.language_model.model.layers.{i}"
    rules_out.append(LayoutRule((f"{hf_p}.input_layernorm.weight",), (f"{vx_p}.input_layernorm.weight",), ()))
    rules_out.append(
        LayoutRule((f"{hf_p}.post_attention_layernorm.weight",), (f"{vx_p}.post_attention_layernorm.weight",), ())
    )
    if (i % cycle + 1) % cycle == 0:
      rules_out.extend(_torchax_full_attn_rules(i, hf_p, vx_p, spec, attn_shards))
    else:
      rules_out.extend(_torchax_gdn_rules(i, hf_p, vx_p, spec, attn_shards))
    rules_out.extend(_torchax_moe_rules(hf_p, vx_p, spec, attn_shards, moe_shards))

  return Layout(
      names=Names.HF,
      leaves=None,
      rules=tuple(rules_out),
      tied_keys=tied_keys,
      dtype_policy=policy,
      expert_axis_grouped=True,
  )


def rollout_layout(
    cfg: Any,
    spec: ModelSpec,
    topology: Topology,
    *,
    backend: str | None = None,
    src: Layout | None = None,
) -> Layout:
  """Builds the target RL sampler `Layout` for `maxtext` (long-term) or `vllm_torchax` (interim)."""
  resolved_backend = backend or cfg.rollout_backend
  policy = rl_dtype_policy(cfg, spec, topology, backend=resolved_backend)
  if resolved_backend == "vllm_torchax":
    return _torchax_rollout_layout(spec, topology, policy)
  if resolved_backend != "maxtext":
    raise PlanError("invalid_rule", [f"Unsupported rollout backend {resolved_backend!r} in serving_rules"])

  is_b3_fp8 = _is_b3_passthrough(spec, topology)
  needs_kv = topology.kv_tp > spec.num_kv_heads
  needs_moe = spec.num_experts > 1
  padded_dim, routed_scales = _validate_maxtext_rollout(
      cfg, spec, topology, is_b3_fp8=is_b3_fp8, needs_kv=needs_kv, needs_moe=needs_moe
  )
  if not needs_kv and not needs_moe:
    return Layout(names=Names.MAXTEXT, leaves=None, rules=(), dtype_policy=policy, expert_axis_grouped=None)
  if src is None:
    raise PlanError("invalid_rule", ["maxtext rollout_layout requires src Layout when KV or MoE transforms apply"])
  canonical_shapes = _canonical_leaf_shapes(src)
  rules_out: list[LayoutRule] = []
  if needs_kv:
    rules_out.extend(_maxtext_kv_rules(canonical_shapes, spec, topology, is_b3_fp8=is_b3_fp8))
  if needs_moe:
    rules_out.extend(_maxtext_moe_rules(canonical_shapes, spec, topology, padded_dim, routed_scales))
  return Layout(
      names=Names.MAXTEXT,
      leaves=None,
      rules=tuple(rules_out),
      dtype_policy=policy,
      expert_axis_grouped=True if needs_moe else None,
  )
