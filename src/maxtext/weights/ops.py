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

"""Protocol primitive tensor ops, extensions, execution, inversion, and simplification."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import itertools
import json
import math
from typing import Any, Final, TypeAlias

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from maxtext.weights.errors import PlanError

SCHEMA_VERSION: Final[str] = "weight_mapping"
TMP_KEY_PREFIX: Final[str] = "__tmp__:"

RULE_KEYS: Final[frozenset[str]] = frozenset({"source_keys", "target_keys", "ops", "sharding"})

MANIFEST_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "model_type",
        "expert_axis_grouped",
        "stripes",
        "tied_keys",
        "dropped_keys",
        "default_float_dtype",
        "rules",
    }
)

VALID_OP_SIGNATURES: Final[frozenset[tuple[str, frozenset[str]]]] = frozenset(
    {
        ("stack", frozenset({"axis"})),
        ("unstack", frozenset({"axis"})),
        ("reshape", frozenset({"src_shape", "dst_shape"})),
        ("transpose", frozenset({"axes"})),
        ("scale", frozenset({"factor"})),
        ("concat", frozenset({"axis", "sizes"})),
        ("split", frozenset({"axis", "sizes"})),
        ("pad", frozenset({"axis", "sizes"})),
        ("unpad", frozenset({"axis", "sizes"})),
        ("cast", frozenset({"src_dtype", "dst_dtype"})),
        ("repeat", frozenset({"axis", "times"})),
        ("unrepeat", frozenset({"axis", "times"})),
    }
)

EXTENSION_OP_SIGNATURES: Final[Mapping[str, tuple[frozenset[str], frozenset[str]]]] = {
    "add": (frozenset({"value"}), frozenset()),
    "quantize_fp8": (
        frozenset({"channel_axis", "fp8_dtype"}),
        frozenset({"batch_axes", "scale_dtype", "input_dtype"}),
    ),
}

ONE_WAY_OPS: Final[frozenset[str]] = frozenset({"quantize_fp8"})

_DTYPE_ALIASES: Final[Mapping[str, str]] = {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16", "fp64": "float64"}

FLOATING_DTYPES: Final[frozenset[str]] = frozenset(
    {
        "float32",
        "bfloat16",
        "float16",
        "float64",
        "float8_e4m3fn",
        "float8_e5m2",
        *_DTYPE_ALIASES,
    }
)

_FP8_DTYPES: Final[frozenset[str]] = frozenset({"float8_e4m3fn", "float8_e5m2"})

SUPPORTED_DTYPES: Final[frozenset[str]] = FLOATING_DTYPES | frozenset({"int32", "int64", "int8", "uint8", "bool"})

Array: TypeAlias = jax.Array | np.ndarray
Op: TypeAlias = Mapping[str, Mapping[str, Any]]

_INV_OPS: Final[Mapping[str, str]] = {
    "stack": "unstack",
    "unstack": "stack",
    "concat": "split",
    "split": "concat",
    "pad": "unpad",
    "unpad": "pad",
    "repeat": "unrepeat",
    "unrepeat": "repeat",
}


def _with_aliases(table: Mapping[str, Any]) -> dict[str, Any]:
  return {**table, **{alias: table[name] for alias, name in _DTYPE_ALIASES.items()}}


_JAX_DTYPES: Final[Mapping[str, Any]] = _with_aliases(
    {
        "float32": jnp.float32,
        "bfloat16": jnp.bfloat16,
        "float16": jnp.float16,
        "float64": jnp.float64,
        "float8_e4m3fn": jnp.float8_e4m3fn,
        "float8_e5m2": jnp.float8_e5m2,
        "int32": jnp.int32,
        "int64": jnp.int64,
        "int8": jnp.int8,
        "uint8": jnp.uint8,
        "bool": jnp.bool_,
    }
)

_NP_DTYPES: Final[Mapping[str, Any]] = _with_aliases(
    {
        "float32": np.float32,
        "bfloat16": ml_dtypes.bfloat16,
        "float16": np.float16,
        "float64": np.float64,
        "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
        "float8_e5m2": ml_dtypes.float8_e5m2,
        "int32": np.int32,
        "int64": np.int64,
        "int8": np.int8,
        "uint8": np.uint8,
        "bool": np.bool_,
    }
)


def np_dtype(name: str) -> np.dtype[Any]:
  """Returns the NumPy/ml_dtypes dtype for a supported protocol wire dtype string."""
  if name not in _NP_DTYPES:
    raise PlanError("invalid_rule", [f"Unsupported dtype string: {name!r}"])
  return np.dtype(_NP_DTYPES[name])


def _wire_dtype(xp: Any, name: str) -> Any:
  """Returns the NumPy or JAX dtype for a wire dtype string, raising if JAX would narrow it."""
  if xp is np:
    return _NP_DTYPES[name]
  # Without jax_enable_x64, JAX silently narrows 64-bit dtypes to 32 bits.
  if np.dtype(jax.dtypes.canonicalize_dtype(_JAX_DTYPES[name])) != np.dtype(_NP_DTYPES[name]):
    raise ValueError(f"JAX cannot produce dtype {name!r} unless jax_enable_x64 is set")
  return _JAX_DTYPES[name]


def _is_int(val: Any) -> bool:
  return isinstance(val, int) and not isinstance(val, bool)


def _is_number(val: Any) -> bool:
  return isinstance(val, (int, float)) and not isinstance(val, bool)


def _is_seq(val: Any) -> bool:
  return isinstance(val, Sequence) and not isinstance(val, (str, bytes))


def _is_int_seq(val: Any, *, allow_empty: bool = False) -> bool:
  return _is_seq(val) and (allow_empty or bool(val)) and all(_is_int(x) for x in val)


def _is_dtype_name(val: Any, allowed: frozenset[str] = SUPPORTED_DTYPES) -> bool:
  return isinstance(val, str) and val in allowed


def _valid_quantize_fp8(kw: Mapping[str, Any]) -> bool:
  """Returns whether `quantize_fp8` kwargs have valid axes and wire dtype names."""
  if not _is_int(kw["channel_axis"]):
    return False
  if not _is_dtype_name(kw["fp8_dtype"], _FP8_DTYPES):
    return False
  batch_axes = kw.get("batch_axes", [0])
  if not _is_int_seq(batch_axes, allow_empty=True):
    return False
  if not _is_dtype_name(kw.get("scale_dtype", "float32")):
    return False
  input_dtype = kw.get("input_dtype", None)
  return input_dtype is None or _is_dtype_name(input_dtype)


_OP_CHECKS: Final[Mapping[str, Callable[[Mapping[str, Any]], bool]]] = {
    "stack": lambda kw: _is_int(kw["axis"]),
    "unstack": lambda kw: _is_int(kw["axis"]),
    "reshape": lambda kw: (
        _is_int_seq(kw["src_shape"])
        and _is_int_seq(kw["dst_shape"])
        and min(kw["src_shape"]) > 0
        and min(kw["dst_shape"]) > 0
        and math.prod(kw["src_shape"]) == math.prod(kw["dst_shape"])
    ),
    "transpose": lambda kw: _is_int_seq(kw["axes"]) and sorted(kw["axes"]) == list(range(len(kw["axes"]))),
    "scale": lambda kw: _is_number(kw["factor"]) and math.isfinite(float(kw["factor"])) and float(kw["factor"]) != 0.0,
    "concat": lambda kw: _is_int(kw["axis"]) and _is_int_seq(kw["sizes"]) and min(kw["sizes"]) > 0,
    "split": lambda kw: _is_int(kw["axis"]) and _is_int_seq(kw["sizes"]) and min(kw["sizes"]) > 0,
    "pad": lambda kw: _is_int(kw["axis"])
    and _is_int_seq(kw["sizes"])
    and len(kw["sizes"]) == 2
    and min(kw["sizes"]) >= 0,
    "unpad": lambda kw: _is_int(kw["axis"])
    and _is_int_seq(kw["sizes"])
    and len(kw["sizes"]) == 2
    and min(kw["sizes"]) >= 0,
    "cast": lambda kw: _is_dtype_name(kw["src_dtype"]) and _is_dtype_name(kw["dst_dtype"]),
    "repeat": lambda kw: _is_int(kw["axis"]) and _is_int(kw["times"]) and kw["times"] >= 1,
    "unrepeat": lambda kw: _is_int(kw["axis"]) and _is_int(kw["times"]) and kw["times"] >= 1,
    "add": lambda kw: _is_number(kw["value"]) and math.isfinite(float(kw["value"])),
    "quantize_fp8": _valid_quantize_fp8,
}


def _unpack_op(op: Op) -> tuple[str, Mapping[str, Any]]:
  if not isinstance(op, Mapping) or len(op) != 1:
    raise PlanError("invalid_rule", [f"Each op must be a 1-key mapping, got {op!r}"])
  op_name, kw = next(iter(op.items()))
  if not isinstance(op_name, str) or not isinstance(kw, Mapping):
    raise PlanError("invalid_rule", [f"Invalid op entry {op!r}"])
  return op_name, kw


def validate(op: Op) -> None:
  """Validates a protocol primitive or MaxText extension op, raising PlanError('invalid_rule')."""
  op_name, kw = _unpack_op(op)
  kw_keys = frozenset(kw)
  if (op_name, kw_keys) in VALID_OP_SIGNATURES:
    if not _OP_CHECKS[op_name](kw):
      raise PlanError("invalid_rule", [f"Invalid parameters for {op_name!r}: {dict(kw)}"])
    return
  if op_name in EXTENSION_OP_SIGNATURES:
    required, optional = EXTENSION_OP_SIGNATURES[op_name]
    if required <= kw_keys <= (required | optional) and _OP_CHECKS[op_name](kw):
      return
    raise PlanError("invalid_rule", [f"Invalid parameters for extension op {op_name!r}: {dict(kw)}"])
  raise PlanError("invalid_rule", [f"Unknown or malformed op {op_name!r} with kwargs {dict(kw)!r}"])


def _slice_axis(t: Any, axis: int, start: int, stop: int, step: int = 1) -> Any:
  idx: list[slice] = [slice(None)] * t.ndim
  idx[axis] = slice(start, stop, step)
  return t[tuple(idx)]


def _unrepeat_axis(xp: Any, t: Any, kw: Mapping[str, Any]) -> Any:
  axis, times = int(kw["axis"]), int(kw["times"])
  first = _slice_axis(t, axis, 0, t.shape[axis], times)
  if xp is np and times > 1 and not np.array_equal(t, np.repeat(first, times, axis=axis), equal_nan=True):
    raise ValueError(f"Non-identical repeated slices along axis={axis} (times={times})")
  return first


def _quantize_fp8_tensor(xp: Any, w: Any, kw: Mapping[str, Any]) -> tuple[Any, Any]:
  """Quantizes `w` per channel to FP8 and returns `(quantized, scale)`."""
  dt_fp8 = _wire_dtype(xp, str(kw["fp8_dtype"]))
  dt_scale = _wire_dtype(xp, str(kw.get("scale_dtype", "float32")))
  input_dtype = kw.get("input_dtype")
  if input_dtype is not None:
    w = w.astype(_wire_dtype(xp, str(input_dtype)))
  channel_axis = int(kw["channel_axis"]) % w.ndim
  batch_axes = {int(a) % w.ndim for a in kw.get("batch_axes", [0])}
  keep_axes = batch_axes | {channel_axis}
  reduce_axes = tuple(d for d in range(w.ndim) if d not in keep_axes)
  fp8_max = float(ml_dtypes.finfo(dt_fp8).max) if xp is np else float(jnp.finfo(dt_fp8).max)
  # Same numerics as quantize_weight_per_channel (vllm-torchtpu's quantize_tensor): float32 absmax scale times
  # the float32 reciprocal of fp8_max, 0 for an all-zero channel, values multiplied by the reciprocal scale.
  w = w.astype(_wire_dtype(xp, "float32"))
  max_val = xp.max(xp.abs(w), axis=reduce_axes, keepdims=True)
  scale = max_val * xp.asarray(1.0 / fp8_max, dtype=w.dtype)
  # XLA flushes subnormals to zero, so for a tiny channel (0 < absmax < 448 * FLT_MIN) JAX gets scale 0. NumPy
  # keeps the subnormal scale, whose reciprocal overflows to inf (0 * inf = NaN). Treat it as an all-zero channel.
  is_zero = scale < xp.finfo(xp.float32).tiny
  scale = xp.where(is_zero, xp.zeros_like(scale), scale)
  scale_inv = xp.where(is_zero, xp.zeros_like(scale), 1.0 / xp.where(is_zero, xp.ones_like(scale), scale))
  q_w = xp.clip(w * scale_inv, -fp8_max, fp8_max).astype(dt_fp8)
  return q_w, scale.astype(dt_scale)


_RUNTIME_SHAPE_CHECKS: Final[Mapping[str, Callable[[Sequence[Any], Mapping[str, Any]], bool]]] = {
    "stack": lambda ts, _kw: bool(ts),
    "unstack": lambda ts, _kw: len(ts) == 1,
    "reshape": lambda ts, kw: [t.shape for t in ts] == [tuple(kw["src_shape"])] * len(ts),
    "concat": lambda ts, kw: (
        bool(ts)
        and len(ts) % len(kw["sizes"]) == 0
        and [t.shape[int(kw["axis"])] for t in ts] == list(kw["sizes"]) * (len(ts) // len(kw["sizes"]))
    ),
    "split": lambda ts, kw: [t.shape[int(kw["axis"])] for t in ts] == [sum(kw["sizes"])] * len(ts),
    "unpad": lambda ts, kw: all(t.shape[int(kw["axis"])] > sum(kw["sizes"]) for t in ts),
    "unrepeat": lambda ts, kw: not any(t.shape[int(kw["axis"])] % int(kw["times"]) for t in ts),
    "cast": lambda ts, kw: all(np.dtype(t.dtype) == np.dtype(_NP_DTYPES[str(kw["src_dtype"])]) for t in ts),
}


def _exec_pad(xp: Any, ts: tuple[Array, ...], kw: Mapping[str, Any]) -> tuple[Array, ...]:
  axis, pad_pair = int(kw["axis"]), (int(kw["sizes"][0]), int(kw["sizes"][1]))
  out = []
  for t in ts:
    pads = [(0, 0)] * t.ndim
    pads[axis] = pad_pair
    out.append(xp.pad(t, pads))
  return tuple(out)


def _exec_cast(xp: Any, ts: tuple[Array, ...], kw: Mapping[str, Any]) -> tuple[Array, ...]:
  dst = _wire_dtype(xp, str(kw["dst_dtype"]))
  if xp is np:
    return tuple(np.asarray(t, dtype=dst) for t in ts)
  return tuple(jax.lax.convert_element_type(t, dst) for t in ts)


_OP_IMPLS: Final[Mapping[str, Callable[[Any, tuple[Array, ...], Mapping[str, Any]], tuple[Array, ...]]]] = {
    "stack": lambda xp, ts, kw: (xp.stack(ts, axis=int(kw["axis"])),),
    "unstack": lambda xp, ts, kw: tuple(
        xp.squeeze(s, axis=int(kw["axis"])) for s in xp.split(ts[0], ts[0].shape[int(kw["axis"])], axis=int(kw["axis"]))
    ),
    "reshape": lambda xp, ts, kw: tuple(xp.reshape(t, tuple(kw["dst_shape"])) for t in ts),
    "transpose": lambda xp, ts, kw: tuple(xp.transpose(t, tuple(kw["axes"])) for t in ts),
    "scale": lambda xp, ts, kw: tuple((t.astype(xp.float32) * float(kw["factor"])).astype(t.dtype) for t in ts),
    "add": lambda xp, ts, kw: tuple((t.astype(xp.float32) + float(kw["value"])).astype(t.dtype) for t in ts),
    "concat": lambda xp, ts, kw: tuple(
        xp.concatenate(ts[i : i + len(kw["sizes"])], axis=int(kw["axis"])) for i in range(0, len(ts), len(kw["sizes"]))
    ),
    "split": lambda xp, ts, kw: tuple(
        itertools.chain.from_iterable(
            xp.split(t, tuple(itertools.accumulate(kw["sizes"][:-1])), axis=int(kw["axis"])) for t in ts
        )
    ),
    "pad": _exec_pad,
    "unpad": lambda _xp, ts, kw: tuple(
        _slice_axis(t, int(kw["axis"]), int(kw["sizes"][0]), t.shape[int(kw["axis"])] - int(kw["sizes"][1])) for t in ts
    ),
    "cast": _exec_cast,
    "repeat": lambda xp, ts, kw: tuple(xp.repeat(t, int(kw["times"]), axis=int(kw["axis"])) for t in ts),
    "unrepeat": lambda xp, ts, kw: tuple(_unrepeat_axis(xp, t, kw) for t in ts),
    "quantize_fp8": lambda xp, ts, kw: tuple(itertools.chain.from_iterable(_quantize_fp8_tensor(xp, t, kw) for t in ts)),
}


def execute(ops: Sequence[Op], xp: Any, xs: tuple[Array, ...]) -> tuple[Array, ...]:
  """Executes a sequence of validated wire ops on NumPy (`np`) or JAX (`jnp`) arrays."""
  ts: tuple[Array, ...] = tuple(xs)
  for op in ops:
    validate(op)
    op_name, kw = _unpack_op(op)
    if op_name in _RUNTIME_SHAPE_CHECKS and not _RUNTIME_SHAPE_CHECKS[op_name](ts, kw):
      raise ValueError(f"Runtime shape/dtype mismatch for {op_name!r} with {dict(kw)}: {[t.shape for t in ts]}")
    ts = _OP_IMPLS[op_name](xp, ts, kw)
  return ts


def _invert_one(op: Op) -> dict[str, dict[str, Any]]:
  """Returns the inverse wire op, raising PlanError('invalid_rule') for one-way ops."""
  validate(op)
  op_name, kw = _unpack_op(op)
  if op_name in ONE_WAY_OPS:
    raise PlanError("invalid_rule", [f"Cannot invert one-way op {op_name!r}"])
  if op_name in _INV_OPS:
    return {_INV_OPS[op_name]: {k: list(v) if _is_seq(v) else v for k, v in kw.items()}}
  if op_name == "reshape":
    return {"reshape": {"src_shape": list(kw["dst_shape"]), "dst_shape": list(kw["src_shape"])}}
  if op_name == "transpose":
    axes = list(kw["axes"])
    return {"transpose": {"axes": [axes.index(i) for i in range(len(axes))]}}
  if op_name == "scale":
    return {"scale": {"factor": 1.0 / float(kw["factor"])}}
  if op_name == "add":
    return {"add": {"value": -float(kw["value"])}}
  if op_name == "cast":
    return {"cast": {"src_dtype": str(kw["dst_dtype"]), "dst_dtype": str(kw["src_dtype"])}}
  raise PlanError("invalid_rule", [f"Cannot invert op {op_name!r}"])


def invert(ops: Sequence[Op]) -> list[Op]:
  """Returns the reversed algebraic inverse of an op sequence, rejecting one-way ops."""
  return [_invert_one(op) for op in reversed(ops)]


def _cancels(prev: Op, curr: Op) -> bool:
  """Returns whether `curr` exactly undoes the adjacent `prev` op."""
  p_name, p_kw = _unpack_op(prev)
  c_name, c_kw = _unpack_op(curr)
  if p_name == "unstack" and c_name == "stack":
    return int(p_kw["axis"]) == int(c_kw["axis"])
  if p_name == "split" and c_name == "concat":
    return int(p_kw["axis"]) == int(c_kw["axis"]) and list(p_kw["sizes"]) == list(c_kw["sizes"])
  if p_name == "transpose" and c_name == "transpose":
    p_axes, c_axes = list(p_kw["axes"]), list(c_kw["axes"])
    return len(p_axes) == len(c_axes) and [p_axes[i] for i in c_axes] == list(range(len(p_axes)))
  if p_name == "add" and c_name == "add":
    return float(p_kw["value"]) + float(c_kw["value"]) == 0.0
  return False


def simplify(ops: Sequence[Op]) -> list[Op]:
  """Cancels adjacent inverse unstack->stack, split->concat, transpose, and add pairs."""
  out: list[Op] = []
  for op in ops:
    validate(op)
    if out and _cancels(out[-1], op):
      out.pop()
    else:
      out.append(op)
  return out


def _is_str_seq(val: Any, *, allow_empty: bool = False) -> bool:
  return _is_seq(val) and (allow_empty or bool(val)) and all(isinstance(s, str) and bool(s) for s in val)


def _is_sharding_spec(val: Any) -> bool:
  return val is None or (_is_seq(val) and all(a is None or _is_str_seq([a] if isinstance(a, str) else a) for a in val))


def _validate_manifest_keys(raw: Mapping[str, Any]) -> None:
  """Checks required keys, the top-level allowlist, non-null collections, and `stripes`."""
  missing = sorted({"schema_version", "rules"} - set(raw))
  if missing:
    raise PlanError("invalid_rule", [f"Manifest is missing required keys: {missing!r}"])
  unknown = sorted(str(k) for k in set(raw) - MANIFEST_KEYS)
  if unknown:
    raise PlanError("invalid_rule", [f"Unknown top-level manifest keys: {unknown!r}"])
  nulls = [k for k in ("expert_axis_grouped", "stripes", "tied_keys", "dropped_keys") if k in raw and raw[k] is None]
  if nulls:
    raise PlanError("invalid_rule", [f"Manifest fields must not be null: {nulls!r}"])
  if not isinstance(raw.get("expert_axis_grouped", True), bool):
    raise PlanError("invalid_rule", [f"expert_axis_grouped must be a bool, got {raw['expert_axis_grouped']!r}"])
  stripes = raw.get("stripes", {})
  if not isinstance(stripes, Mapping) or not all(
      isinstance(k, str) and k and _is_int(v) and v > 0 for k, v in stripes.items()
  ):
    raise PlanError("invalid_rule", [f"stripes must map non-empty names to positive ints, got {stripes!r}"])


def _validate_manifest_header(spec: Mapping[str, Any]) -> tuple[list[list[str]], list[str]]:
  """Validates top-level manifest fields and returns `(tied_keys, dropped_keys)`."""
  if spec["schema_version"] != SCHEMA_VERSION:
    raise PlanError("invalid_rule", [f"Unsupported schema_version: {spec['schema_version']!r}"])
  model_type = spec.get("model_type", "")
  if not isinstance(model_type, str):
    raise PlanError("invalid_rule", [f"Invalid model_type: {model_type!r}"])
  default_dt = spec.get("default_float_dtype")
  if default_dt is not None and (not isinstance(default_dt, str) or default_dt not in FLOATING_DTYPES):
    raise PlanError("invalid_rule", [f"Invalid default_float_dtype: {default_dt!r}"])
  dropped_keys = spec["dropped_keys"]
  if not _is_str_seq(dropped_keys, allow_empty=True):
    raise PlanError("invalid_rule", [f"Invalid dropped_keys: {dropped_keys!r}"])
  if any(k.startswith(TMP_KEY_PREFIX) for k in dropped_keys):
    raise PlanError("invalid_rule", [f"dropped_keys must not reference {TMP_KEY_PREFIX!r} keys"])
  tied_keys = spec["tied_keys"]
  if not _is_seq(tied_keys) or not all(_is_str_seq(p) and len(p) == 2 for p in tied_keys):
    raise PlanError("invalid_rule", [f"Invalid tied_keys: {tied_keys!r}"])
  if any(a.startswith(TMP_KEY_PREFIX) or b.startswith(TMP_KEY_PREFIX) for a, b in tied_keys):
    raise PlanError("invalid_rule", [f"tied_keys must not reference {TMP_KEY_PREFIX!r} keys"])
  return [[str(a), str(b)] for a, b in tied_keys], [str(k) for k in dropped_keys]


def _validate_rule_entry(rule: Any) -> tuple[list[str], list[str]]:
  """Validates one rule's schema, keys, sharding, and ops; returns `(source_keys, target_keys)`."""
  if not isinstance(rule, Mapping) or (set(rule) | {"sharding"}) != RULE_KEYS:
    raise PlanError("invalid_rule", [f"Invalid rule schema: {rule!r}"])
  src_keys = rule["source_keys"]
  tgt_keys = rule["target_keys"]
  sharding = rule.get("sharding")
  if not (_is_str_seq(src_keys) and _is_str_seq(tgt_keys) and _is_seq(rule["ops"]) and _is_sharding_spec(sharding)):
    raise PlanError("invalid_rule", [f"Invalid rule keys, ops, or sharding: {rule!r}"])
  src_list, tgt_list = [str(k) for k in src_keys], [str(k) for k in tgt_keys]
  if any(k == TMP_KEY_PREFIX for k in (*src_list, *tgt_list)):
    raise PlanError("invalid_rule", [f"Bare temporary key {TMP_KEY_PREFIX!r} is forbidden"])
  if len(src_list) != len(set(src_list)):
    raise PlanError("invalid_rule", [f"Duplicate source_keys in rule: {src_list!r}"])
  tmp_flags = [k.startswith(TMP_KEY_PREFIX) for k in tgt_list]
  if any(tmp_flags) and not all(tmp_flags):
    raise PlanError("invalid_rule", [f"Rule target_keys cannot mix real and {TMP_KEY_PREFIX!r} keys: {tgt_list!r}"])
  if all(tmp_flags) and sharding is not None:
    raise PlanError("invalid_rule", [f"Temporary rule must not specify sharding: {tgt_list!r}"])
  for op in rule["ops"]:
    validate(op)
  return src_list, tgt_list


def _check_tmp_sources(src_list: Sequence[str], produced_tmp: set[str], consumed_tmp: set[str]) -> None:
  for key in src_list:
    if not key.startswith(TMP_KEY_PREFIX):
      continue
    if key not in produced_tmp:
      raise PlanError("invalid_rule", [f"Temporary key consumed before production: {key!r}"])
    if key in consumed_tmp:
      raise PlanError("invalid_rule", [f"Temporary key fan-out (consumed more than once): {key!r}"])
    consumed_tmp.add(key)


def _record_targets(tgt_list: Sequence[str], seen_targets: set[str], produced_tmp: set[str]) -> None:
  for key in tgt_list:
    if key in seen_targets:
      raise PlanError("invalid_rule", [f"Duplicate target_key in manifest: {key!r}"])
    seen_targets.add(key)
    if key.startswith(TMP_KEY_PREFIX):
      produced_tmp.add(key)


def _validate_manifest_dataflow(
    rules: Sequence[Any], tied_keys: Sequence[Sequence[str]], dropped_keys: Sequence[str]
) -> None:
  """Checks unique targets and linear single-use `__tmp__:*` chains across all rules."""
  produced_tmp: set[str] = set()
  consumed_tmp: set[str] = set()
  seen_targets: set[str] = set()
  for rule in rules:
    src_list, tgt_list = _validate_rule_entry(rule)
    _check_tmp_sources(src_list, produced_tmp, consumed_tmp)
    _record_targets(tgt_list, seen_targets, produced_tmp)

  dangling = sorted(produced_tmp - consumed_tmp)
  if dangling:
    raise PlanError("invalid_rule", [f"Dangling temporary keys never consumed: {dangling!r}"])

  dropped_set = set(dropped_keys)
  for _, dst in tied_keys:
    if dst in dropped_set:
      continue
    if dst in seen_targets:
      raise PlanError("invalid_rule", [f"Duplicate target_key via tied_keys: {dst!r}"])
    seen_targets.add(dst)


def validate_manifest(manifest: Mapping[str, Any] | str) -> dict[str, Any]:
  """Validates a Protocol weight_mapping manifest including Showcase 3 linear __tmp__:* invariants."""
  if isinstance(manifest, str):
    try:
      raw = json.loads(manifest)
    except json.JSONDecodeError as exc:
      raise PlanError("invalid_rule", [f"Malformed JSON manifest: {exc}"]) from exc
  else:
    raw = manifest
  if not isinstance(raw, Mapping):
    raise PlanError("invalid_rule", ["Manifest must be a mapping"])
  _validate_manifest_keys(raw)
  spec: dict[str, Any] = {"tied_keys": [], "dropped_keys": [], **raw}
  tied_keys, dropped_keys = _validate_manifest_header(spec)
  if not _is_seq(spec["rules"]):
    raise PlanError("invalid_rule", [f"Manifest rules must be a sequence, got {type(spec['rules']).__name__}"])
  _validate_manifest_dataflow(spec["rules"], tied_keys, dropped_keys)
  spec["tied_keys"] = tied_keys
  spec["dropped_keys"] = dropped_keys
  return spec


def invert_manifest(manifest: Mapping[str, Any] | str) -> dict[str, Any]:
  """Inverts a validated manifest, including its linear single-use `__tmp__:*` chains."""
  spec = validate_manifest(manifest)
  dropped = set(spec["dropped_keys"])
  skipped_tmp: set[str] = set()
  extra_dropped: list[str] = []
  inv_rules: list[dict[str, Any]] = []

  for rule in spec["rules"]:
    via_tmp = bool(skipped_tmp.intersection(rule["source_keys"]))
    if not (via_tmp or dropped.intersection(rule["source_keys"])):
      continue
    for tgt in rule["target_keys"]:
      if tgt.startswith(TMP_KEY_PREFIX):
        skipped_tmp.add(tgt)
      # Only chain-propagated skips add targets; a chain-free manifest keeps just its own drops and tied targets.
      elif via_tmp and tgt not in dropped:
        extra_dropped.append(tgt)

  for rule in reversed(spec["rules"]):
    inv_rules.append(
        {
            "source_keys": list(rule["target_keys"]),
            "target_keys": list(rule["source_keys"]),
            "ops": invert(rule["ops"]),
        }
    )

  tied_dst = [dst for _, dst in spec["tied_keys"]]
  inv_dropped = list(dict.fromkeys([*spec["dropped_keys"], *tied_dst, *extra_dropped]))
  out: dict[str, Any] = {
      **spec,
      "rules": inv_rules,
      "tied_keys": [],
      "dropped_keys": inv_dropped,
  }
  out.pop("default_float_dtype", None)
  return validate_manifest(out)
