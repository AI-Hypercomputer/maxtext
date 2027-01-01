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

"""Structured errors raised by weight conversion planning and validation."""

from collections.abc import Sequence
from typing import Literal

PlanErrorKind = Literal[
    "invalid_rule",
    "unmapped_source",
    "unmapped_target",
    "unfired_rule",
    "shape_mismatch",
    "dtype_mismatch",
    "sharding_indivisible",
    "quant_block_indivisible",
    "output_size_exceeded",
    "weight_spec_mismatch",
]

_MAX_PROBLEMS_SHOWN = 40


def _format_message(kind: PlanErrorKind, problems: tuple[str, ...]) -> str:
  """Formats `kind` and up to `_MAX_PROBLEMS_SHOWN` problem lines with total count."""
  total = len(problems)
  if total == 0:
    return str(kind)
  shown = problems[:_MAX_PROBLEMS_SHOWN]
  lines = [f"{kind} ({total} total):"]
  lines.extend(f"  - {problem}" for problem in shown)
  omitted = total - len(shown)
  if omitted:
    lines.append(f"  ... and {omitted} more ({total} total)")
  return "\n".join(lines)


class PlanError(ValueError):
  """Structured failure raised when weight conversion planning or spec checks fail."""

  kind: PlanErrorKind
  problems: tuple[str, ...]

  def __init__(self, kind: PlanErrorKind, problems: Sequence[str] = ()) -> None:
    self.kind = kind
    self.problems = tuple(problems)
    super().__init__(_format_message(self.kind, self.problems))
