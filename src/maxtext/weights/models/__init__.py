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

"""Static registry of pure-Python model family weight-conversion rules."""

from __future__ import annotations

from maxtext.weights.models import qwen3_5
from maxtext.weights.rules import Family, ModelSpec, Rule

__all__ = ["FAMILIES", "Family", "has_rules", "rules_for"]

FAMILIES: tuple[Family, ...] = (*qwen3_5.FAMILIES,)

_BY_MODEL_NAME: dict[str, Family] = {model_name: family for family in FAMILIES for model_name in family.model_names}


def has_rules(model_name: str) -> bool:
  """Returns whether `model_name` is registered in the static weight-rule registry."""
  return model_name in _BY_MODEL_NAME


def rules_for(model_name: str, spec: ModelSpec) -> list[Rule]:
  """Returns the canonical bidirectional weight rules for `model_name`."""
  family = _BY_MODEL_NAME.get(model_name)
  if family is None:
    known = ", ".join(sorted(_BY_MODEL_NAME))
    raise KeyError(f"No weight rules registered for model {model_name!r}; known models: [{known}]")
  return family.rules(spec)
