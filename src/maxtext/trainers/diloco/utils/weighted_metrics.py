# Copyright 2023-2026 Google LLC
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

"""Pure host-side token counters and merge weighting strategies for Decoupled DiLoCo.

All types and functions in this module operate strictly on Python and NumPy
host scalars (zero JAX imports or device arrays), so weighting metadata can be
updated, inspected, and serialized on the host without device synchronization.
"""

from collections.abc import Iterable, Mapping, Sequence
import enum
import math
import threading
from typing import Any

import numpy as np


def _reject_jax_value(value: Any, *, field_name: str) -> None:
  """Rejects JAX arrays or tracers to keep host metadata strictly device-free."""
  cls_module = getattr(type(value), "__module__", "")
  if cls_module == "jax" or cls_module.startswith("jax.") or cls_module.startswith("jaxlib"):
    raise TypeError(f"{field_name} must be a Python or NumPy scalar (no JAX arrays), got {type(value).__name__}.")


def _as_host_int(value: Any, *, field_name: str) -> int:
  """Converts a Python/NumPy integer scalar to `int`, rejecting bools and JAX values."""
  _reject_jax_value(value, field_name=field_name)
  if isinstance(value, bool):
    raise TypeError(f"{field_name} must be an integer, got bool ({value!r}).")
  if isinstance(value, (int, np.integer)):
    return int(value)
  raise TypeError(f"{field_name} must be a Python or NumPy integer, got {type(value).__name__}.")


def _as_host_float(value: Any, *, field_name: str) -> float:
  """Converts a Python/NumPy real scalar to finite `float`, rejecting bools and JAX values."""
  _reject_jax_value(value, field_name=field_name)
  if isinstance(value, bool):
    raise TypeError(f"{field_name} must be a real number, got bool ({value!r}).")
  if isinstance(value, (int, float, np.integer, np.floating)):
    result = float(value)
    if not math.isfinite(result):
      raise ValueError(f"{field_name} must be finite, got {value!r}.")
    return result
  raise TypeError(f"{field_name} must be a Python or NumPy real number, got {type(value).__name__}.")


class WeightStrategy(enum.Enum):
  """Strategy for computing per-learner merge weights during outer synchronization."""

  UNIFORM = "uniform"
  TOKENS = "tokens"
  FRAGMENT_EFFECTIVE_TOKENS = "fragment_effective_tokens"


def effective_tokens(tokens: float, steps: float) -> float:
  """Computes effective-token weight `tokens * (tokens / steps)`.

  Combines quantity (`tokens`) with per-step throughput/batch quality
  (`tokens / steps`). Strictly positive whenever `tokens > 0` and `steps > 0`,
  and strictly increasing in `tokens` for fixed `steps > 0`.

  Args:
    tokens: Strictly positive finite token count accumulated since last sync.
    steps: Strictly positive finite step count accumulated since last sync.

  Returns:
    The strictly positive effective-token weight `tokens * (tokens / steps)`.

  Raises:
    TypeError: If `tokens` or `steps` is a bool, JAX array, or non-numeric type.
    ValueError: If `tokens <= 0`, `steps <= 0`, or either value is non-finite.
  """
  t = _as_host_float(tokens, field_name="tokens")
  s = _as_host_float(steps, field_name="steps")
  if t <= 0.0:
    raise ValueError(f"effective_tokens requires tokens > 0, got {tokens!r}.")
  if s <= 0.0:
    raise ValueError(f"effective_tokens requires steps > 0, got {steps!r}.")
  return t * (t / s)


class TokenCounters:
  """Thread-safe host tracker for per-learner and per-fragment token and step counts.

  Tracks tokens and inner steps accumulated by each learner (both overall and
  per parameter fragment) since the last synchronization, and computes strictly
  positive per-learner merge weights under a chosen `WeightStrategy`.
  """

  def __init__(self, num_learners: int, num_fragments: int = 1) -> None:
    self._num_learners = _as_host_int(num_learners, field_name="num_learners")
    self._num_fragments = _as_host_int(num_fragments, field_name="num_fragments")
    if self._num_learners < 1:
      raise ValueError(f"num_learners must be >= 1, got {self._num_learners}.")
    if self._num_fragments < 1:
      raise ValueError(f"num_fragments must be >= 1, got {self._num_fragments}.")

    self._lock = threading.Lock()
    self._learner_tokens = np.zeros(self._num_learners, dtype=np.float64)
    self._learner_steps = np.zeros(self._num_learners, dtype=np.int64)
    self._fragment_tokens = np.zeros((self._num_learners, self._num_fragments), dtype=np.float64)
    self._fragment_steps = np.zeros((self._num_learners, self._num_fragments), dtype=np.int64)

  @property
  def num_learners(self) -> int:
    return self._num_learners

  @property
  def num_fragments(self) -> int:
    return self._num_fragments

  def _validate_learner_id(self, learner_id: int) -> int:
    lid = _as_host_int(learner_id, field_name="learner_id")
    if not 0 <= lid < self._num_learners:
      raise ValueError(f"learner_id ({lid}) out of range [0, {self._num_learners}).")
    return lid

  def _validate_fragment_idx(self, fragment_idx: int) -> int:
    fidx = _as_host_int(fragment_idx, field_name="fragment_idx")
    if not 0 <= fidx < self._num_fragments:
      raise ValueError(f"fragment_idx ({fidx}) out of range [0, {self._num_fragments}).")
    return fidx

  def record_step(
      self,
      learner_id: int,
      tokens: int | float,
      steps: int = 1,
      fragment_idx: int | None = None,
  ) -> None:
    """Records `tokens` and `steps` trained by `learner_id`.

    When `fragment_idx` is `None`, all fragments of `learner_id` are credited
    (matching full-model inner steps where every fragment trains on the batch).
    When `fragment_idx` is provided, only that fragment's counters are updated
    alongside the learner-level totals.

    Args:
      learner_id: Learner index in `[0, num_learners)`.
      tokens: Non-negative finite token count processed.
      steps: Non-negative integer step count (default 1).
      fragment_idx: Optional fragment index in `[0, num_fragments)`.
    """
    lid = self._validate_learner_id(learner_id)
    tok = _as_host_float(tokens, field_name="tokens")
    stp = _as_host_int(steps, field_name="steps")
    if tok < 0.0:
      raise ValueError(f"tokens must be non-negative, got {tokens!r}.")
    if stp < 0:
      raise ValueError(f"steps must be non-negative, got {steps!r}.")
    fidx = None if fragment_idx is None else self._validate_fragment_idx(fragment_idx)

    with self._lock:
      self._learner_tokens[lid] += tok
      self._learner_steps[lid] += stp
      if fidx is None:
        self._fragment_tokens[lid, :] += tok
        self._fragment_steps[lid, :] += stp
      else:
        self._fragment_tokens[lid, fidx] += tok
        self._fragment_steps[lid, fidx] += stp

  def get_learner_counts(self, learner_id: int) -> tuple[float, int]:
    """Returns `(tokens, steps)` accumulated for `learner_id` since last reset."""
    lid = self._validate_learner_id(learner_id)
    with self._lock:
      return float(self._learner_tokens[lid]), int(self._learner_steps[lid])

  def get_fragment_counts(self, learner_id: int, fragment_idx: int) -> tuple[float, int]:
    """Returns `(tokens, steps)` accumulated for `(learner_id, fragment_idx)` since last reset."""
    lid = self._validate_learner_id(learner_id)
    fidx = self._validate_fragment_idx(fragment_idx)
    with self._lock:
      return float(self._fragment_tokens[lid, fidx]), int(self._fragment_steps[lid, fidx])

  def reset_fragment(self, learner_id: int, fragment_idx: int) -> None:
    """Resets `(tokens, steps)` to zero for `(learner_id, fragment_idx)`."""
    lid = self._validate_learner_id(learner_id)
    fidx = self._validate_fragment_idx(fragment_idx)
    with self._lock:
      self._fragment_tokens[lid, fidx] = 0.0
      self._fragment_steps[lid, fidx] = 0

  def reset_learners_for_fragment(self, learner_ids: Iterable[int], fragment_idx: int) -> None:
    """Resets fragment counters for every learner in `learner_ids`."""
    fidx = self._validate_fragment_idx(fragment_idx)
    validated = [self._validate_learner_id(lid) for lid in learner_ids]
    with self._lock:
      for lid in validated:
        self._fragment_tokens[lid, fidx] = 0.0
        self._fragment_steps[lid, fidx] = 0

  def reset_learner(self, learner_id: int, *, include_fragments: bool = True) -> None:
    """Resets learner-level counters (and optionally all fragment counters) for `learner_id`."""
    lid = self._validate_learner_id(learner_id)
    with self._lock:
      self._learner_tokens[lid] = 0.0
      self._learner_steps[lid] = 0
      if include_fragments:
        self._fragment_tokens[lid, :] = 0.0
        self._fragment_steps[lid, :] = 0

  def reset_all(self) -> None:
    """Resets all learner and fragment counters to zero."""
    with self._lock:
      self._learner_tokens.fill(0.0)
      self._learner_steps.fill(0)
      self._fragment_tokens.fill(0.0)
      self._fragment_steps.fill(0)

  def compute_weights(
      self,
      learner_ids: Sequence[int],
      strategy: WeightStrategy = WeightStrategy.UNIFORM,
      fragment_idx: int | None = None,
      *,
      fallback_weight: float = 1.0,
  ) -> dict[int, float]:
    """Computes strictly positive merge weights keyed by learner ID.

    When a participating learner has zero recorded tokens (or zero steps under
    `FRAGMENT_EFFECTIVE_TOKENS`), `fallback_weight` is used so every
    participating learner retains a strictly positive finite weight and the
    merge denominator is guaranteed strictly positive.

    Args:
      learner_ids: Non-empty sequence of participating learner IDs.
      strategy: `WeightStrategy` governing weight computation.
      fragment_idx: Optional fragment index. Used for per-fragment counts under
        `TOKENS` and `FRAGMENT_EFFECTIVE_TOKENS`; when `None`, learner-level
        totals are used.
      fallback_weight: Strictly positive fallback weight when counts are zero.

    Returns:
      Dictionary mapping each learner ID in `learner_ids` to a strictly
      positive finite float weight.

    Raises:
      TypeError: If `strategy` is not a `WeightStrategy` or IDs/weights are invalid types.
      ValueError: If `learner_ids` is empty, contains invalid IDs, or `fallback_weight <= 0`.
    """
    if not isinstance(strategy, WeightStrategy):
      raise TypeError(f"strategy must be a WeightStrategy, got {type(strategy).__name__}.")
    if not learner_ids:
      raise ValueError("learner_ids must be non-empty.")
    fb = _as_host_float(fallback_weight, field_name="fallback_weight")
    if fb <= 0.0:
      raise ValueError(f"fallback_weight must be > 0, got {fallback_weight!r}.")
    validated_ids = [self._validate_learner_id(lid) for lid in learner_ids]
    fidx = None if fragment_idx is None else self._validate_fragment_idx(fragment_idx)

    if strategy is WeightStrategy.UNIFORM:
      return {lid: 1.0 for lid in validated_ids}

    with self._lock:
      weights: dict[int, float] = {}
      for lid in validated_ids:
        if fidx is not None:
          tok = float(self._fragment_tokens[lid, fidx])
          stp = int(self._fragment_steps[lid, fidx])
        else:
          tok = float(self._learner_tokens[lid])
          stp = int(self._learner_steps[lid])

        if strategy is WeightStrategy.TOKENS:
          weights[lid] = tok if tok > 0.0 else fb
        elif strategy is WeightStrategy.FRAGMENT_EFFECTIVE_TOKENS:
          weights[lid] = effective_tokens(tok, float(stp)) if (tok > 0.0 and stp > 0) else fb
      return weights

  def compute_weight_list(
      self,
      learner_ids: Sequence[int],
      strategy: WeightStrategy = WeightStrategy.UNIFORM,
      fragment_idx: int | None = None,
      *,
      fallback_weight: float = 1.0,
  ) -> list[float]:
    """Computes strictly positive merge weights aligned with `learner_ids` order."""
    weight_map = self.compute_weights(
        learner_ids,
        strategy=strategy,
        fragment_idx=fragment_idx,
        fallback_weight=fallback_weight,
    )
    return [weight_map[lid] for lid in learner_ids]

  def compute_and_reset_weight_list(
      self,
      learner_ids: Sequence[int],
      strategy: WeightStrategy = WeightStrategy.UNIFORM,
      fragment_idx: int | None = None,
      *,
      fallback_weight: float = 1.0,
  ) -> list[float]:
    """Atomically computes merge weights and resets fragment counters under `_lock`."""
    if not isinstance(strategy, WeightStrategy):
      raise TypeError(f"strategy must be a WeightStrategy, got {type(strategy).__name__}.")
    if not learner_ids:
      raise ValueError("learner_ids must be non-empty.")
    fb = _as_host_float(fallback_weight, field_name="fallback_weight")
    if fb <= 0.0:
      raise ValueError(f"fallback_weight must be > 0, got {fallback_weight!r}.")
    validated_ids = [self._validate_learner_id(lid) for lid in learner_ids]
    fidx = None if fragment_idx is None else self._validate_fragment_idx(fragment_idx)

    with self._lock:
      weights: list[float] = []
      for lid in validated_ids:
        if strategy is WeightStrategy.UNIFORM:
          weights.append(1.0)
        else:
          if fidx is not None:
            tok = float(self._fragment_tokens[lid, fidx])
            stp = int(self._fragment_steps[lid, fidx])
          else:
            tok = float(self._learner_tokens[lid])
            stp = int(self._learner_steps[lid])
          if strategy is WeightStrategy.TOKENS:
            weights.append(tok if tok > 0.0 else fb)
          elif strategy is WeightStrategy.FRAGMENT_EFFECTIVE_TOKENS:
            weights.append(effective_tokens(tok, float(stp)) if (tok > 0.0 and stp > 0) else fb)
      if fidx is not None:
        for lid in validated_ids:
          self._fragment_tokens[lid, fidx] = 0.0
          self._fragment_steps[lid, fidx] = 0
      return weights

  def to_dict(self) -> dict[str, Any]:
    """Serializes counters to a JSON-compatible host dictionary."""
    with self._lock:
      return {
          "num_learners": self._num_learners,
          "num_fragments": self._num_fragments,
          "learner_tokens": self._learner_tokens.tolist(),
          "learner_steps": self._learner_steps.tolist(),
          "fragment_tokens": self._fragment_tokens.tolist(),
          "fragment_steps": self._fragment_steps.tolist(),
      }

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> "TokenCounters":
    """Reconstructs `TokenCounters` from a dictionary produced by `to_dict`."""
    required = (
        "num_learners",
        "num_fragments",
        "learner_tokens",
        "learner_steps",
        "fragment_tokens",
        "fragment_steps",
    )
    missing = [key for key in required if key not in data]
    if missing:
      raise KeyError(f"Serialized TokenCounters is missing required keys: {missing}.")
    counters = cls(num_learners=data["num_learners"], num_fragments=data["num_fragments"])
    lt = np.asarray(data["learner_tokens"], dtype=np.float64)
    ls = np.asarray(data["learner_steps"], dtype=np.int64)
    ft = np.asarray(data["fragment_tokens"], dtype=np.float64)
    fs = np.asarray(data["fragment_steps"], dtype=np.int64)
    if lt.shape != (counters.num_learners,) or ls.shape != (counters.num_learners,):
      raise ValueError("Serialized learner counter shapes do not match num_learners.")
    if ft.shape != (counters.num_learners, counters.num_fragments) or fs.shape != (
        counters.num_learners,
        counters.num_fragments,
    ):
      raise ValueError("Serialized fragment counter shapes do not match (num_learners, num_fragments).")
    if not np.all(np.isfinite(lt)) or not np.all(np.isfinite(ft)):
      raise ValueError("Serialized token counters must be finite.")
    if np.any(lt < 0) or np.any(ls < 0) or np.any(ft < 0) or np.any(fs < 0):
      raise ValueError("Serialized token/step counters must be non-negative.")
    counters._learner_tokens[:] = lt
    counters._learner_steps[:] = ls
    counters._fragment_tokens[:] = ft
    counters._fragment_steps[:] = fs
    return counters
