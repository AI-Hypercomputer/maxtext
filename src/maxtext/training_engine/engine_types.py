# Copyright 2023–2027 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Core data types and structural predicates for the training engine."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
from typing import Any, Protocol

import flax.struct
import jax
import jax.numpy as jnp
import numpy as np

# `id` of the empty `MetricsBuffer` returned by `get_metrics` when no metrics have been
# recorded. Real buffers are identified by their non-negative train step index.
EMPTY_METRICS_BUFFER_ID = -1

# The kernels an optimizer step is made of, in execution order.
KERNEL_NAMES = ("fwd_bwd", "accumulate", "update")

_WEIGHTED_METRIC_FIELDS = ("unreduced_sum", "denominator", "eps", "min_denom")


class WeightedMetricLike(Protocol):
  """Structural read-only contract for an unreduced weighted metric."""

  @property
  def unreduced_sum(self) -> jax.Array:
    ...

  @property
  def denominator(self) -> jax.Array:
    ...

  @property
  def eps(self) -> float | None:
    ...

  @property
  def min_denom(self) -> float | None:
    ...

  def compute(self) -> jax.Array:
    ...


@flax.struct.dataclass
class WeightedMetric:
  """A metric that requires weighted reduction.

  Attributes:
    unreduced_sum: The sum of the metric values. Should be a scalar ().
    denominator: The weight or count of valid tokens/examples. Should be a
      scalar ().
    eps: Optional epsilon added to denominator for numerical stability.
    min_denom: Optional minimum bound for the denominator.
  """

  unreduced_sum: jax.Array
  denominator: jax.Array
  eps: float | None = flax.struct.field(default=None, pytree_node=False)
  min_denom: float | None = flax.struct.field(default=None, pytree_node=False)

  def compute_scale(self) -> Any:
    """Safely computes the scale factor (1 / denominator) with bounds, staying on device or host."""
    denom = self.denominator
    if isinstance(denom, (jax.Array, jax.core.Tracer)) or isinstance(self.unreduced_sum, (jax.Array, jax.core.Tracer)):
      if self.eps is not None:
        denom = denom + self.eps
      if self.min_denom is not None:
        denom = jnp.maximum(denom, self.min_denom)

      # Prevent division-by-zero NaNs from poisoning gradients by replacing 0s before dividing.
      safe_denom = jnp.where(denom == 0, 1.0, denom)
      scale = 1.0 / safe_denom
      return jnp.where(denom == 0, 0.0, scale)

    # Host path (e.g. after `jax.device_get`): stay in NumPy without uploading scalars back to device.
    denom_np = np.asarray(denom)
    if self.eps is not None:
      denom_np = denom_np + self.eps
    if self.min_denom is not None:
      denom_np = np.maximum(denom_np, self.min_denom)
    safe_denom = np.where(denom_np == 0, 1.0, denom_np)
    scale = 1.0 / safe_denom
    return np.where(denom_np == 0, 0.0, scale)

  def compute(self) -> Any:
    """Safely computes total / count with optional bounds."""
    return self.unreduced_sum * self.compute_scale()


@flax.struct.dataclass
class LossOutput:
  """Output of a loss function containing unreduced primary loss and aux metrics.

  Attributes:
    primary_loss: The main loss to be optimized.
    aux_metrics: A mapping of auxiliary metrics.
  """

  primary_loss: WeightedMetric
  aux_metrics: Mapping[str, WeightedMetricLike | jax.Array]


@flax.struct.dataclass
class MetricsBuffer:
  """A buffer for storing and aggregating unreduced metrics on-device.

  Attributes:
    id: Identifier for the buffer (e.g., training iteration or step index).
    weighted_metrics: Dictionary of WeightedMetricLike objects on accelerator
      HBM.
    scalar_metrics: Dictionary of scalar JAX arrays on accelerator HBM.
    aggregation_fns: Host-side reduction/aggregation callbacks (untraced).
    mode: Execution mode string ("train" or "eval").
  """

  id: Any
  weighted_metrics: dict[str, WeightedMetricLike] = flax.struct.field(default_factory=dict)
  scalar_metrics: dict[str, jax.Array] = flax.struct.field(default_factory=dict)
  aggregation_fns: dict[str, Callable[[jax.Array], Any]] = flax.struct.field(default_factory=dict, pytree_node=False)
  mode: str = flax.struct.field(default="train", pytree_node=False)


@flax.struct.dataclass
class StepMetrics:
  """Device-side PyTree of metrics captured for one training update or evaluation pass.

  All numeric leaves remain on-device `jax.Array`s so callers (such as `MetricLogger` or
  `jax.device_get`) can batch-transfer them without per-step host syncs.

  Attributes:
    step: Optimizer step index associated with these metrics.
    loss: Accumulated `WeightedMetric` across micro-batches, or `None` if no loss was recorded.
    grad_norm: Pre-clipping global gradient norm array (`None` for eval passes).
    is_skipped: Float32 scalar array (`0.0`/`1.0`) when `skip_step_on_nan` or
      `skip_step_on_spikes` is enabled, else `None` (and always `None` for eval).
    aux: Flattened mapping of auxiliary `WeightedMetric` or scalar `jax.Array` values.
  """

  step: int = flax.struct.field(pytree_node=False)
  loss: WeightedMetric | None = None
  grad_norm: jax.Array | None = None
  is_skipped: jax.Array | None = None
  aux: Mapping[str, WeightedMetric | jax.Array] = flax.struct.field(default_factory=dict)

  def mean_loss(self) -> Any:
    """Returns the scalar mean loss (`loss.compute()`, staying on device or host), or `None`."""
    return None if self.loss is None else self.loss.compute()

  def total_weights(self) -> jax.Array | None:
    """Returns the accumulated token/weight denominator on device, or `None`."""
    return None if self.loss is None else self.loss.denominator


@dataclasses.dataclass
class TrainingConfig:
  """Configuration for the abstract trainer.

  Defines standard hyperparameters and operational settings for the ML training
  loop.
  """

  eval_every_n_steps: int = 0
  max_steps: int | None = None
  gradient_accumulation_steps: int | None = None
  checkpoint_root_directory: str | None = None
  metrics_prefix: str = ""
  max_inflight_computations: int = 2


def _is_weighted_metric_class(cls: type[Any]) -> bool:
  """Returns True if `cls` is a dataclass compatible with `dataclasses.replace` on WeightedMetric fields."""
  if not dataclasses.is_dataclass(cls):
    return False
  fields = cls.__dataclass_fields__
  return (
      all(field in fields for field in _WEIGHTED_METRIC_FIELDS)
      and fields["unreduced_sum"].init
      and fields["denominator"].init
      and hasattr(cls, "compute")
      and callable(cls.compute)
  )


def is_weighted_metric(value: Any) -> bool:
  """Structurally identifies a dataclass weighted metric instance."""
  return not isinstance(value, type) and _is_weighted_metric_class(type(value))


def is_plain_weighted_metric(value: Any) -> bool:
  """True for exact base WeightedMetric classes (MaxText or Tunix), False for subclasses/custom structs."""
  if not is_weighted_metric(value):
    return False
  cls = type(value)
  if cls is WeightedMetric:
    return True
  return (
      cls.__name__ == "WeightedMetric"
      and set(cls.__dataclass_fields__) == set(_WEIGHTED_METRIC_FIELDS)
      and not any(_is_weighted_metric_class(base) for base in cls.__mro__[1:])
  )


__all__ = [
    "EMPTY_METRICS_BUFFER_ID",
    "KERNEL_NAMES",
    "LossOutput",
    "MetricsBuffer",
    "StepMetrics",
    "TrainingConfig",
    "WeightedMetric",
    "WeightedMetricLike",
    "is_plain_weighted_metric",
    "is_weighted_metric",
]
