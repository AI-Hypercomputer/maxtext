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

"""Pre-training specialization of `BaseTrainingEngine`."""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

import jax
import jax.numpy as jnp
from maxtext.training_engine import base_engine
from maxtext.training_engine import engine_types
import numpy as np

# Scalar auxiliary keys emitted by MaxText's built-in loss functions that represent totals or
# extrema across micro-batches rather than per-micro-batch averages (default: "mean").
_AUX_REDUCERS: dict[str, str] = {
    "xent_sum": "sum",
    "total_weights": "sum",
    "moe_dropless_fallback_layers": "sum",
    "te_moe_max_total_recv_tokens": "max",
    "moe_max_load_ratio": "max",
    "te_moe_recv_capacity_per_rank": "min",
}

_ALLOWED_SCALAR_TYPES = (jax.Array, np.ndarray, np.number, np.bool_, int, float, bool)


@functools.cache
def _compiled_fold(scalar_modes: tuple[tuple[str, str], ...]):
  """Returns a fixed-arity jitted fold merging one micro-batch into the running accumulator."""
  mode_by_key = dict(scalar_modes)

  @jax.jit
  def _fold(acc_loss, acc_weighted, acc_scalar, step_loss, step_weighted, step_scalar):
    next_loss = (
        _MetricAccumulator._fold_weighted(acc_loss, step_loss)  # pylint: disable=protected-access
        if acc_loss is not None and step_loss is not None
        else acc_loss
    )
    next_weighted = {
        k: _MetricAccumulator._fold_weighted(acc_weighted[k], step_weighted[k])  # pylint: disable=protected-access
        for k in acc_weighted
    }
    next_scalar = {
        k: _MetricAccumulator._fold_scalar(mode_by_key[k], acc_scalar[k], step_scalar[k])  # pylint: disable=protected-access
        for k in acc_scalar
    }
    return next_loss, next_weighted, next_scalar

  return _fold


@functools.cache
def _compiled_mean_finalize(keys: tuple[str, ...]):
  """Returns a cached jitted helper dividing mean-reduced scalar totals by their batch counts."""

  @jax.jit
  def _divide(totals, counts):
    return {k: totals[k] / counts[k] for k in keys}

  return _divide


class _MetricAccumulator:
  """Device-side accumulator folding micro-batch metrics incrementally with fixed-arity `jax.jit`."""

  def __init__(self) -> None:
    self._loss: engine_types.WeightedMetricLike | None = None
    self._weighted_aux: dict[str, engine_types.WeightedMetricLike] = {}
    self._scalar_aux: dict[str, jax.Array] = {}
    self._scalar_counts: dict[str, int] = {}

  @property
  def is_empty(self) -> bool:
    """Returns True when no micro-batch outputs have been recorded."""
    return self._loss is None and not self._weighted_aux and not self._scalar_aux

  def reset(self) -> None:
    """Clears all accumulated micro-batch metrics."""
    self._loss = None
    self._weighted_aux.clear()
    self._scalar_aux.clear()
    self._scalar_counts.clear()

  @staticmethod
  def _is_numeric_scalar(value: Any) -> bool:
    """Returns True for 0-D numeric or boolean scalars (excluding strings, objects, and PRNG keys)."""
    if not isinstance(value, _ALLOWED_SCALAR_TYPES) or jnp.ndim(value) != 0:
      return False
    return not hasattr(value, "dtype") or (
        jnp.issubdtype(value.dtype, jnp.number) or jnp.issubdtype(value.dtype, jnp.bool_)
    )

  @staticmethod
  def _fold_weighted(prev: Any, value: Any) -> Any:
    """Sums `(unreduced_sum, denominator)` on device while preserving metric subclasses."""
    return dataclasses.replace(
        prev,
        unreduced_sum=prev.unreduced_sum + value.unreduced_sum,
        denominator=prev.denominator + value.denominator,
    )

  @staticmethod
  def _fold_scalar(mode: str, prev: jax.Array, value: Any) -> jax.Array:
    """Folds one micro-batch scalar into the running accumulator on device."""
    arr = jnp.asarray(value)
    if prev.dtype == jnp.bool_ and arr.dtype == jnp.bool_:
      return jnp.logical_or(prev, arr)
    if mode == "max":
      return jnp.maximum(prev, arr)
    if mode == "min":
      return jnp.minimum(prev, arr)
    return prev + arr

  def _collect_aux(
      self,
      name: str,
      value: Any,
      step_weighted: dict[str, engine_types.WeightedMetricLike],
      step_scalar: dict[str, Any],
  ) -> None:
    """Recursively extracts weighted and numeric scalar auxiliary metrics from one micro-batch."""
    if value is None or name == "intermediate_outputs" or isinstance(value, (tuple, list)):
      return
    if isinstance(value, dict):
      for sub_k, sub_v in value.items():
        self._collect_aux(f"{name}/{sub_k}" if name else sub_k, sub_v, step_weighted, step_scalar)
      return
    if engine_types.is_weighted_metric(value):
      if name in self._scalar_aux or name in step_scalar:
        raise TypeError(f"Metric {name!r} was previously recorded as a scalar, cannot record as WeightedMetric.")
      existing = self._weighted_aux.get(name)
      if existing is not None and type(value) is not type(existing):  # pylint: disable=unidiomatic-typecheck
        raise TypeError(
            f"Metric {name!r} switched WeightedMetric type across micro-batches: "
            f"{type(existing).__name__} vs {type(value).__name__}."
        )
      step_weighted[name] = value
      return
    if self._is_numeric_scalar(value):
      if name in self._weighted_aux or name in step_weighted:
        raise TypeError(f"Metric {name!r} was previously recorded as a WeightedMetric, cannot record as scalar.")
      step_scalar[name] = value

  def add_step(self, loss: Any, aux: Any) -> None:
    """Folds one `fwd_bwd` or `eval_step` output into the running device-side accumulator."""
    if loss is not None and self._loss is not None and type(loss) is not type(self._loss):  # pylint: disable=unidiomatic-typecheck
      raise TypeError(
          f"Primary loss switched type across micro-batches: {type(self._loss).__name__} vs {type(loss).__name__}."
      )

    step_weighted: dict[str, engine_types.WeightedMetricLike] = {}
    step_scalar: dict[str, Any] = {}
    if isinstance(aux, dict):
      for key, value in aux.items():
        self._collect_aux(key, value, step_weighted, step_scalar)

    fold_loss = loss is not None and self._loss is not None
    fold_w_keys = [k for k in step_weighted if k in self._weighted_aux]
    fold_s_keys = [k for k in step_scalar if k in self._scalar_aux]

    if fold_loss or fold_w_keys or fold_s_keys:
      scalar_modes = tuple(sorted((k, _AUX_REDUCERS.get(k, "mean")) for k in fold_s_keys))
      next_loss, next_weighted, next_scalar = _compiled_fold(scalar_modes)(
          self._loss if fold_loss else None,
          {k: self._weighted_aux[k] for k in fold_w_keys},
          {k: self._scalar_aux[k] for k in fold_s_keys},
          loss if fold_loss else None,
          {k: step_weighted[k] for k in fold_w_keys},
          {k: step_scalar[k] for k in fold_s_keys},
      )
      if fold_loss:
        self._loss = next_loss
      self._weighted_aux.update(next_weighted)
      self._scalar_aux.update(next_scalar)
      for k in fold_s_keys:
        self._scalar_counts[k] += 1

    if loss is not None and not fold_loss:
      self._loss = loss
    for k, val in step_weighted.items():
      if k not in self._weighted_aux:
        self._weighted_aux[k] = val
    for k, val in step_scalar.items():
      if k not in self._scalar_aux:
        self._scalar_aux[k] = val if isinstance(val, jax.Array) else jnp.asarray(val)
        self._scalar_counts[k] = 1

  def finalize(
      self,
      *,
      step: int,
      grad_norm: jax.Array | None = None,
      is_skipped: jax.Array | None = None,
  ) -> engine_types.StepMetrics:
    """Produces an immutable `StepMetrics` PyTree on device."""
    aux: dict[str, engine_types.WeightedMetric | jax.Array] = dict(self._weighted_aux)
    aux.update(self._scalar_aux)
    mean_keys = tuple(
        sorted(
            k
            for k, count in self._scalar_counts.items()
            if count > 1 and k not in _AUX_REDUCERS and self._scalar_aux[k].dtype != jnp.bool_
        )
    )
    if mean_keys:
      totals = {k: self._scalar_aux[k] for k in mean_keys}
      counts = {k: np.asarray(self._scalar_counts[k], dtype=np.int32) for k in mean_keys}
      aux.update(_compiled_mean_finalize(mean_keys)(totals, counts))
    return engine_types.StepMetrics(
        step=step,
        loss=self._loss,
        grad_norm=grad_norm,
        is_skipped=is_skipped,
        aux=aux,
    )


class PreTrainingEngine(base_engine.BaseTrainingEngine):
  """Pre-training engine built on `BaseTrainingEngine`.

  Inherits the compiled step API from `BaseTrainingEngine` (`compile`, `compile_kernels`,
  `fwd_bwd`, `update`, `eval_context`, `eval_step`, `fwd_only`, `save_checkpoint`,
  `restore_checkpoint`, `close`, and state/accumulation properties), derives an 8-axis m3
  mesh upfront in `from_configs`, and records lightweight device-side `StepMetrics` for
  each completed training update (`last_step_metrics`) and evaluation pass
  (`last_eval_metrics`).
  """

  def __init__(self, *args: Any, **kwargs: Any) -> None:
    """Initializes device-side step/eval metric accumulators and the base engine."""
    self._pending_train_metrics = _MetricAccumulator()
    self._pending_eval_metrics = _MetricAccumulator()
    self._last_step_metrics: engine_types.StepMetrics | None = None
    self._last_eval_metrics: engine_types.StepMetrics | None = None
    super().__init__(*args, **kwargs)

  @classmethod
  def _derive_mesh_for_configs(cls, hyperparams: Any) -> jax.sharding.Mesh:
    """Derives the 8-axis m3 mesh upfront before constructing `PreTrainingEngine`."""
    from maxtext.m3.core import sharding as m3_sharding  # pylint: disable=g-import-not-at-top,import-outside-toplevel

    return m3_sharding.mesh_from_config(hyperparams)

  @property
  def last_step_metrics(self) -> engine_types.StepMetrics | None:
    """Returns device-side metrics for the most recent completed `update()`, or None."""
    return self._last_step_metrics

  @property
  def last_eval_metrics(self) -> engine_types.StepMetrics | None:
    """Returns device-side metrics for the most recent completed `eval_context()`, or None."""
    return self._last_eval_metrics

  def reset_accumulation(self) -> None:
    """Discards accumulated gradients and pending per-micro-step training metrics."""
    super().reset_accumulation()
    self._pending_train_metrics.reset()

  def _on_step_result(self, loss: Any, aux: Any, *, is_eval: bool = False) -> None:
    """Accumulates loss and auxiliary outputs on device for train or eval steps."""
    target = self._pending_eval_metrics if is_eval else self._pending_train_metrics
    target.add_step(loss, aux)

  def _on_update_result(self, state: Any, grad_norm: Any, is_skipped: Any) -> None:
    """Publishes the completed training step's device-side `StepMetrics`."""
    del state
    self._last_step_metrics = self._pending_train_metrics.finalize(
        step=self.train_step,
        grad_norm=grad_norm,
        is_skipped=is_skipped,
    )
    self._pending_train_metrics.reset()

  def _on_eval_exit(self) -> None:
    """Publishes the completed evaluation pass's device-side `StepMetrics`."""
    if self._pending_eval_metrics.is_empty:
      self._last_eval_metrics = None
    else:
      self._last_eval_metrics = self._pending_eval_metrics.finalize(step=self.train_step)
      self._pending_eval_metrics.reset()

  def _on_checkpoint_restored(self) -> None:
    """Clears pending and cached step/eval metrics after a checkpoint restore."""
    self._pending_train_metrics.reset()
    self._pending_eval_metrics.reset()
    self._last_step_metrics = None
    self._last_eval_metrics = None
