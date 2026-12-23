# Copyright 2026 Google LLC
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

"""RL specialization of `BaseTrainingEngine`."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

import jax
from maxtext.integration.vllm import weight_converter
from maxtext.training_engine import base_engine
from maxtext.training_engine import engine_types
from maxtext.training_engine import metrics as metrics_module

_RLEngineT = TypeVar("_RLEngineT", bound="RLTrainingEngine")


class RLTrainingEngine(base_engine.BaseTrainingEngine):
  """RL engine conforming to `tunix.rl.train.AbstractTrainer`.

  Inherits core step compilation and execution (`compile`, `compile_kernels`, `fwd_bwd`,
  `update`, `eval_context`, `eval_step`, `fwd_only`), state/accumulation properties, and
  checkpointing seam from `BaseTrainingEngine`.

  RL-specific additions:
  - Tunix payload/model integration (`TunixMaxTextAdapter`, `with_gen_model_input_fn`) and
    boundary normalization to `tunix.sft.utils.WeightedMetric`.
  - RL profiling, buffered metrics, and dispatch throttling (`MicroStepProfiler`,
    `MetricsRecorder`, `MetricsLogger`, `record_metrics`, `get_metrics`,
    `InflightThrottler`).
  - Rollout weight conversion and synchronization (`set_target_state`,
    `set_target_metadata`, `set_rollout_mesh_shapes`, `prepare_weight_sync`,
    `release_weight_sync`).
  - Raw `"nnx"` checkpoint format compatibility for existing RL workflows.
  """

  # ---------------------------------------------------------------------------
  # Tunix payload adaptation
  # ---------------------------------------------------------------------------

  def with_gen_model_input_fn(
      self: _RLEngineT,
      gen_model_input_fn: Callable[[Any], dict[str, Any]],
  ) -> _RLEngineT:
    """Sets the last-mile adapter mapping a payload to loss-function keyword arguments."""
    raise NotImplementedError

  # ---------------------------------------------------------------------------
  # Tunix-compatible buffered metrics
  # ---------------------------------------------------------------------------

  def record_metrics(
      self,
      name: str,
      metric: engine_types.WeightedMetricLike | jax.Array | float | int | dict[str, Any],
      aggregation_fn: Callable[[jax.Array], Any] | None = None,
      mode: metrics_module.Mode = metrics_module.Mode.TRAIN,
  ) -> None:
    """Records a metric into the step's host-side buffer (concatenated once at flush time)."""
    raise NotImplementedError

  def get_metrics(self, clear_cache: bool = True) -> engine_types.MetricsBuffer:
    """Returns the most recent step's metrics materialized on host as a `MetricsBuffer`."""
    raise NotImplementedError

  # ---------------------------------------------------------------------------
  # Rollout weight conversion & synchronization
  # ---------------------------------------------------------------------------

  def set_target_state(self, target_state: Any) -> None:
    """Stores target state shape/dtype pytree for rollout parameter conversion."""
    raise NotImplementedError

  def set_target_metadata(self, metadata: Any) -> None:
    """Stores rollout target metadata (`state`) for rollout parameter conversion."""
    raise NotImplementedError

  def set_rollout_mesh_shapes(
      self,
      mesh_shapes: Mapping[str, Sequence[int]] | None,
      *,
      replicate_max_bytes: int = weight_converter.DEFAULT_ALIGN_REPLICATE_MAX_BYTES,
  ) -> None:
    """Stores rollout per-axis shard counts for alignment and delta weight synchronization."""
    raise NotImplementedError

  def prepare_weight_sync(
      self,
      *,
      sync_request: Any = None,
      staging_transport: str = "raiden",
  ) -> Any:
    """Stages converted model weights for rollout transfer and returns transfer metadata."""
    raise NotImplementedError

  def release_weight_sync(self, *, sync_request: Any = None) -> Any:
    """Ends the staging hold taken by `prepare_weight_sync` once transfer completes."""
    raise NotImplementedError
