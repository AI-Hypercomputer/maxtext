# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The conversation protocol every robot-use environment family shares.

A turn of the model ends with exactly one fenced ```json block whose object is the action: per part, the change of
every quantity the family's SCHEMA lists. The protocol renders the system prompt, the text of a user turn and extracts
and validates the action of an answer. The same protocol is used in simulation and would be on a real robot.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

PROMPTS_DIR = Path(__file__).with_name("prompts")
SYSTEM_PROMPT_TEMPLATE = (PROMPTS_DIR / "robot_system_prompt.md").read_text()
# repeated every turn: without it small models drop the json block
REMINDER = "The current camera frames follow. End your response with one json block containing the next action."
# a fenced json block and its object; the last one of the answer counts
JSON_BLOCK_PATTERN = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
THINK_END = "</think>"  # the answer is what follows the last one; absent: the whole text
READ_ONLY_PARTS = ("target",)  # state-only parts a model may echo back in an action; ignored rather than rejected


class InvalidAction(ValueError):
  """The json block parses but is no action of the family's SCHEMA (its message says why)."""


class NoAction(ValueError):
  """The answer has no usable json block; ``text`` is what the model generated, ``answer`` what follows its thinking."""

  def __init__(self, reason: str, text: str, answer: str) -> None:
    super().__init__(reason)
    self.text = text
    self.answer = answer


def system_prompt(environment: str, instruction: str, example_action: str) -> str:
  """Returns the system prompt: the template with the family's facts (ENVIRONMENT section, none if empty), an example
  action in the family's schema and the episode's task."""
  section = f"## ENVIRONMENT\n\n{environment}\n\n" if environment else ""
  return (
      SYSTEM_PROMPT_TEMPLATE.replace("{environment}", section)
      .replace("{example_action}", example_action)
      .replace("{instruction}", instruction)
  )


def turn_text(state: dict[str, dict[str, float]] | None, reminder: str = REMINDER) -> str:
  """Returns the text of a user turn: the parts' quantities as JSON (or a note that they are unreadable), then the
  reminder."""
  state_text = json.dumps(state) if state is not None else "The robot's state could not be read."
  return f"{state_text}\n{reminder}"


def extract_action(text: str) -> tuple[str, dict[str, Any]]:
  """Returns ``(answer, action)`` from the last ```json block after the model's thinking; raises NoAction."""
  answer = text.rpartition(THINK_END)[2] if THINK_END in text else text
  blocks = JSON_BLOCK_PATTERN.findall(answer)
  if not blocks:
    raise NoAction("no ```json block found", text, answer)
  try:
    action = json.loads(blocks[-1])
  except json.JSONDecodeError as exc:
    raise NoAction(f"the ```json block is not valid JSON ({exc.msg} at line {exc.lineno})", text, answer) from None
  if not isinstance(action, dict):
    raise NoAction("the ```json block is not an object", text, answer)
  return answer, action


def check_action(
    action: Any, schema: dict[str, tuple[str, ...]], limits: dict[str, float] | None = None
) -> dict[str, dict[str, float]]:
  """Returns ``action`` normalized to ``{part: {quantity: float change}}`` with every quantity of ``schema`` present
  (a missing quantity counts as 0) and each change clipped to ±``limits[quantity]`` when given; raises InvalidAction
  for unknown parts/quantities or non-finite numbers."""
  if not isinstance(action, dict):
    raise InvalidAction("the action must be a JSON object keyed by part")
  unknown_parts = sorted(set(action) - set(schema) - set(READ_ONLY_PARTS))
  if unknown_parts:
    raise InvalidAction(f"unknown parts {unknown_parts}; the parts are {sorted(schema)}")
  normalized: dict[str, dict[str, float]] = {}
  for part, quantities in schema.items():
    changes = action.get(part, {})
    if not isinstance(changes, dict):
      raise InvalidAction(f"{part!r} must map quantities to changes")
    unknown = sorted(set(changes) - set(quantities))
    if unknown:
      raise InvalidAction(f"unknown quantities {unknown} of {part!r}; its quantities are {list(quantities)}")
    normalized[part] = {}
    for quantity in quantities:
      value = changes.get(quantity, 0.0)
      if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidAction(f"{part}.{quantity} must be a number, got {value!r}")
      if not math.isfinite(value):
        raise InvalidAction(f"{part}.{quantity} must be finite, got {value!r}")
      value = float(value)
      if limits and quantity in limits:
        value = max(-limits[quantity], min(limits[quantity], value))
      normalized[part][quantity] = value
  return normalized
