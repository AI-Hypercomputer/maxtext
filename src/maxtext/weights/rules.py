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

"""Typed bidirectional weight-conversion steps and rule types."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import math
from typing import Any, Literal, TypeAlias

import numpy as np

from maxtext.weights import ops
from maxtext.weights.errors import PlanError
from maxtext.weights.layout import LayoutRule, Names

__all__ = [
    "Add",
    "Concat",
    "Drop",
    "LayoutRule",
    "Names",
    "PermuteConv",
    "QueryScale",
    "Reshape",
    "RopePermute",
    "Rule",
    "Split",
    "Step",
    "Synthesize",
    "Tie",
    "Tower",
    "Transpose",
    "WeightConverter",
    "WeightRenaming",
]

Tower: TypeAlias = Literal["language", "vision", "audio", "mtp"]


@dataclasses.dataclass(frozen=True)
class Step:
  """Typed bidirectional tensor transformation lowered eagerly to wire-form primitive ops."""

  name: str
  to_hf: tuple[ops.Op, ...]
  to_maxtext: tuple[ops.Op, ...]
  lora_effect: Any = None


def _structural_step(name: str, to_hf_ops: Sequence[ops.Op]) -> Step:
  for op in to_hf_ops:
    ops.validate(op)
  fwd = tuple(to_hf_ops)
  return Step(name=name, to_hf=fwd, to_maxtext=tuple(ops.invert(fwd)))


def Transpose(axes: Sequence[int]) -> Step:  # pylint: disable=invalid-name
  return _structural_step("transpose", ({"transpose": {"axes": [int(a) for a in axes]}},))


def PermuteConv(axes: Sequence[int]) -> Step:  # pylint: disable=invalid-name
  return _structural_step("permute_conv", ({"transpose": {"axes": [int(a) for a in axes]}},))


def Reshape(src_shape: Sequence[int], dst_shape: Sequence[int]) -> Step:  # pylint: disable=invalid-name
  return _structural_step(
      "reshape",
      ({"reshape": {"src_shape": [int(d) for d in src_shape], "dst_shape": [int(d) for d in dst_shape]}},),
  )


def Split(axis: int, sizes: Sequence[int]) -> Step:  # pylint: disable=invalid-name
  return _structural_step("split", ({"split": {"axis": int(axis), "sizes": [int(s) for s in sizes]}},))


def Concat(axis: int, sizes: Sequence[int]) -> Step:  # pylint: disable=invalid-name
  return _structural_step("concat", ({"concat": {"axis": int(axis), "sizes": [int(s) for s in sizes]}},))


def RopePermute(src_shape: Sequence[int], head_dim: int, axis: int = -1) -> Step:  # pylint: disable=invalid-name
  """Interleaved MaxText RoPE -> concatenated HF RoPE (and exact inverse) with concrete positive dims."""
  shape = [int(d) for d in src_shape]
  if not shape or min(shape) <= 0:
    raise PlanError("invalid_rule", [f"RopePermute requires positive concrete src_shape, got {shape!r}"])
  if head_dim <= 0 or head_dim % 2 != 0:
    raise PlanError("invalid_rule", [f"RopePermute requires positive even head_dim, got {head_dim}"])
  norm_axis = axis % len(shape)
  if shape[norm_axis] != head_dim:
    raise PlanError("invalid_rule", [f"RopePermute axis {axis} has size {shape[norm_axis]} != head_dim {head_dim}"])
  half = head_dim // 2
  before, after = shape[:norm_axis], shape[norm_axis + 1 :]
  split_shape = [*before, half, 2, *after]
  perm_shape = [*before, 2, half, *after]
  perm = list(range(len(split_shape)))
  perm[norm_axis], perm[norm_axis + 1] = perm[norm_axis + 1], perm[norm_axis]
  return _structural_step(
      "rope_permute",
      (
          {"reshape": {"src_shape": shape, "dst_shape": split_shape}},
          {"transpose": {"axes": perm}},
          {"reshape": {"src_shape": perm_shape, "dst_shape": shape}},
      ),
  )


def QueryScale(head_dim: int) -> Step:  # pylint: disable=invalid-name
  """Exact per-direction float32 query scaling matching legacy param_mapping.scale_query_layer."""
  if head_dim <= 0:
    raise PlanError("invalid_rule", [f"QueryScale requires positive head_dim, got {head_dim}"])
  fwd_factor = float(np.float32(np.sqrt(head_dim)))
  rev_factor = float(np.float32(1.0 / np.sqrt(head_dim)))
  return Step(
      name="query_scale",
      to_hf=({"scale": {"factor": fwd_factor}},),
      to_maxtext=({"scale": {"factor": rev_factor}},),
  )


def Add(value: float) -> Step:  # pylint: disable=invalid-name
  if not math.isfinite(float(value)):
    raise PlanError("invalid_rule", [f"Add requires finite value, got {value!r}"])
  val = float(value)
  return Step(name="add", to_hf=({"add": {"value": val}},), to_maxtext=({"add": {"value": -val}},))


@dataclasses.dataclass(frozen=True)
class WeightRenaming:
  """Pure 1-to-1 rename between canonical MaxText and canonical HF parameter names."""

  maxtext: str
  hf: str
  tower: Tower = dataclasses.field(default="language", kw_only=True)
  optional: bool = dataclasses.field(default=False, kw_only=True)


@dataclasses.dataclass(frozen=True)
class WeightConverter:
  """Bidirectional M-to-N tensor conversion rule between MaxText and HF (or `__tmp__:*` chains)."""

  maxtext: tuple[str, ...]
  hf: tuple[str, ...]
  steps: tuple[Step, ...]
  tower: Tower = dataclasses.field(default="language", kw_only=True)
  optional: bool = dataclasses.field(default=False, kw_only=True)

  def __init__(
      self,
      maxtext: str | Sequence[str],
      hf: str | Sequence[str],
      steps: Sequence[Step],
      *,
      tower: Tower = "language",
      optional: bool = False,
  ) -> None:
    mt_tuple = (maxtext,) if isinstance(maxtext, str) else tuple(maxtext)
    hf_tuple = (hf,) if isinstance(hf, str) else tuple(hf)
    object.__setattr__(self, "maxtext", mt_tuple)
    object.__setattr__(self, "hf", hf_tuple)
    object.__setattr__(self, "steps", tuple(steps))
    object.__setattr__(self, "tower", tower)
    object.__setattr__(self, "optional", optional)


@dataclasses.dataclass(frozen=True)
class Tie:
  """Directional weight tying rule: suppresses source side or aliases/re-reads target side."""

  side: Names
  name: str
  same_as: str


@dataclasses.dataclass(frozen=True)
class Drop:
  """Explicitly drops a key on `side` with an auditable reason."""

  side: Names
  name: str
  reason: str
  optional: bool = dataclasses.field(default=False, kw_only=True)


@dataclasses.dataclass(frozen=True)
class Synthesize:
  """Emits a zero-source constant tensor on `side`."""

  side: Names
  name: str
  shape: tuple[int, ...]
  dtype: np.dtype[Any]
  fill: float


Rule: TypeAlias = WeightRenaming | WeightConverter | Tie | Drop | Synthesize
