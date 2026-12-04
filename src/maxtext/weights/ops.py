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

"""Protocol primitive tensor ops, extensions, validation, and execution."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import itertools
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

FLOATING_DTYPES: Final[frozenset[str]] = frozenset(
    {
        "float32",
        "bfloat16",
        "float16",
        "float8_e4m3fn",
        "float8_e5m2",
    }
)

_FP8_DTYPES: Final[frozenset[str]] = frozenset({"float8_e4m3fn", "float8_e5m2"})

SUPPORTED_DTYPES: Final[frozenset[str]] = FLOATING_DTYPES | frozenset({"int32", "int8", "uint8"})

Array: TypeAlias = jax.Array | np.ndarray
Op: TypeAlias = Mapping[str, Mapping[str, Any]]

_JAX_DTYPES: Final[Mapping[str, Any]] = {
    "float32": jnp.float32,
    "bfloat16": jnp.bfloat16,
    "float16": jnp.float16,
    "float8_e4m3fn": jnp.float8_e4m3fn,
    "float8_e5m2": jnp.float8_e5m2,
    "int32": jnp.int32,
    "int8": jnp.int8,
    "uint8": jnp.uint8,
}

_NP_DTYPES: Final[Mapping[str, Any]] = {
    "float32": np.float32,
    "bfloat16": ml_dtypes.bfloat16,
    "float16": np.float16,
    "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
    "float8_e5m2": ml_dtypes.float8_e5m2,
    "int32": np.int32,
    "int8": np.int8,
    "uint8": np.uint8,
}


def np_dtype(name: str) -> np.dtype[Any]:
  """Returns the NumPy/ml_dtypes dtype for a supported protocol wire dtype string."""
  if name not in _NP_DTYPES:
    raise PlanError("invalid_rule", [f"Unsupported dtype string: {name!r}"])
  return np.dtype(_NP_DTYPES[name])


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
  dtypes = _NP_DTYPES if xp is np else _JAX_DTYPES
  input_dtype = kw.get("input_dtype")
  if input_dtype is not None:
    w = w.astype(dtypes[str(input_dtype)])
  channel_axis = int(kw["channel_axis"]) % w.ndim
  batch_axes = {int(a) % w.ndim for a in kw.get("batch_axes", [0])}
  keep_axes = batch_axes | {channel_axis}
  reduce_axes = tuple(d for d in range(w.ndim) if d not in keep_axes)
  dt_fp8 = dtypes[str(kw["fp8_dtype"])]
  dt_scale = dtypes[str(kw.get("scale_dtype", "float32"))]
  fp8_max = float(ml_dtypes.finfo(dt_fp8).max) if xp is np else float(jnp.finfo(dt_fp8).max)
  # Divide and floor in w.dtype: NumPy would otherwise promote the scale past quantize_weight_per_channel's.
  fp8_max_w, floor_w = xp.asarray(fp8_max, dtype=w.dtype), xp.asarray(1e-12, dtype=w.dtype)
  max_val = xp.max(xp.abs(w), axis=reduce_axes, keepdims=True)
  scale = xp.maximum(max_val / fp8_max_w, floor_w).astype(dt_scale)
  q_w = xp.clip(w / scale, -fp8_max, fp8_max).astype(dt_fp8)
  return q_w, scale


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
  dst = str(kw["dst_dtype"])
  if xp is np:
    return tuple(np.asarray(t, dtype=_NP_DTYPES[dst]) for t in ts)
  return tuple(jax.lax.convert_element_type(t, _JAX_DTYPES[dst]) for t in ts)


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
