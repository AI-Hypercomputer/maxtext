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

"""Sampler topology and dtype policy for RL rollout weight sync."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import functools
import re
from typing import Any

import jax.numpy as jnp
import numpy as np

from maxtext.integration.vllm import convert_utils
from maxtext.utils import checkpoint_dtype_utils
from maxtext.weights import ops
from maxtext.weights.layout import DtypePolicy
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
