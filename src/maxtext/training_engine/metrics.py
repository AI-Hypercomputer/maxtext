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

"""RL/Tunix `MetricsBuffer` recording and logging utilities for `RLTrainingEngine`.

Pre-training uses `engine_types.StepMetrics` (accumulated on device by `PreTrainingEngine`)
together with `maxtext.common.metric_logger.MetricLogger`.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import enum
import os
from typing import Any

from absl import logging
import jax
import jax.numpy as jnp
from maxtext.configs import pyconfig
from maxtext.training_engine import engine_types
from maxtext.utils import max_logging
from maxtext.utils import max_utils
import numpy as np


_METRICS_TO_LOG = [
    "learning_rate",
    "loss",
    "perplexity",
    "total_weights",
    "gradient_norm",
    "step_skipped",
    "step_time",
    "tflops",
]

# Completed step buffers to keep resident. Each holds live device arrays and nothing on the
# engine's step path removes one, so unbounded history grows HBM. Maintained as a window of
# prior steps so batched readers can inspect history.
_DEFAULT_MAX_BUFFERED_STEPS = 128

_ALLOWED_SCALAR_ARRAY_TYPES = (
    jax.Array,
    np.ndarray,
    float,
    int,
    bool,
    np.number,
    np.bool_,
)


def _has_numeric_dtype(val: Any) -> bool:
  """Returns whether `val` lacks a `dtype` or has a numeric or boolean dtype."""
  return not hasattr(val, "dtype") or (jnp.issubdtype(val.dtype, jnp.number) or jnp.issubdtype(val.dtype, jnp.bool_))


def _validate_metric(name: str, metric: Any) -> None:
  """Validates that a metric has an allowable numeric type and shape."""
  if engine_types.is_weighted_metric(metric):
    sum_val = metric.unreduced_sum
    denom_val = metric.denominator
    if not isinstance(sum_val, _ALLOWED_SCALAR_ARRAY_TYPES):
      raise TypeError(
          f"WeightedMetric '{name}' unreduced_sum must be a JAX/NumPy array or numeric scalar, "
          f"got {type(sum_val).__name__}"
      )
    if not isinstance(denom_val, _ALLOWED_SCALAR_ARRAY_TYPES):
      raise TypeError(
          f"WeightedMetric '{name}' denominator must be a JAX/NumPy array or numeric scalar, "
          f"got {type(denom_val).__name__}"
      )
    if not _has_numeric_dtype(sum_val):
      raise TypeError(f"WeightedMetric '{name}' unreduced_sum has non-numeric dtype: {sum_val.dtype}")
    if not _has_numeric_dtype(denom_val):
      raise TypeError(f"WeightedMetric '{name}' denominator has non-numeric dtype: {denom_val.dtype}")
    if hasattr(sum_val, "shape") and hasattr(denom_val, "shape"):
      if sum_val.ndim > 0 and denom_val.ndim > 0 and sum_val.shape != denom_val.shape:
        try:
          np.broadcast_shapes(sum_val.shape, denom_val.shape)
        except ValueError as e:
          raise ValueError(
              f"WeightedMetric '{name}' unreduced_sum shape {sum_val.shape} and "
              f"denominator shape {denom_val.shape} are incompatible: {e}"
          ) from e
    return

  if not isinstance(metric, _ALLOWED_SCALAR_ARRAY_TYPES):
    raise TypeError(
        f"Metric '{name}' must be a JAX/NumPy array, numeric scalar, or WeightedMetric; " f"got {type(metric).__name__}"
    )

  if not _has_numeric_dtype(metric):
    raise TypeError(f"Metric '{name}' has non-numeric dtype: {metric.dtype}")


def _concat_1d(items: list[Any]) -> jax.Array:
  """Joins metric items recorded across micro-batches into an aggregated array.

  A single item keeps its shape (wrapped to at least 1D). When all items are scalars,
  they are stacked into a 1D array in a single op. Multiple multi-dimensional items are
  raveled and concatenated into a 1D array.
  """
  if len(items) == 1:
    return jnp.atleast_1d(jnp.asarray(items[0]))
  if all(jnp.ndim(x) == 0 for x in items):
    return jnp.stack(items)
  return jnp.concatenate([jnp.ravel(jnp.asarray(x)) for x in items])


def _stack_microbatches(existing: jax.Array | None, items: list[Any]) -> jax.Array:
  """Stacks structured per-microbatch metric arrays along axis 0.

  Preserves trailing sufficient-statistic dimensions (for example, shape `(3,)`
  for `PearsonMetric` becomes `(M, 3)` across `M` micro-batches) and appends
  along axis 0 across incremental flushes on the same step.

  Args:
    existing: Previously flushed array for the metric on this step, or `None`.
    items: Pending per-microbatch metric arrays to stack along axis 0.

  Returns:
    Stacked array with micro-batches along axis 0.
  """
  stacked = jnp.stack([jnp.asarray(x) for x in items], axis=0)
  if existing is None:
    return stacked
  return jnp.concatenate([existing, stacked], axis=0)


def _validate_joins_recorded(
    name: str,
    metric: engine_types.WeightedMetricLike,
    recorded: engine_types.WeightedMetricLike,
    *,
    recorded_is_flushed: bool,
) -> None:
  """Validates that `metric` can be flushed together with `recorded` under `name`.

  Runs when a metric is recorded, so a conflicting item raises at the offending
  `buffer_metrics` call and never joins the pending items, where it would fail
  every later flush of the step along with the step's valid metrics.

  Args:
    name: The name of the metric.
    metric: The `WeightedMetric` about to be recorded.
    recorded: A `WeightedMetric` already recorded under `name` on this step.
    recorded_is_flushed: Whether `recorded` is the flushed buffer entry, whose
      arrays carry a leading micro-batch axis for `WeightedMetric` subclasses,
      rather than a pending per-micro-batch item.

  Raises:
    TypeError: If `metric` is not exactly the type of `recorded`.
    ValueError: If `metric` is a `WeightedMetric` subclass whose per-micro-batch
      array shapes differ from those of `recorded`.
  """
  # Exact class match: subclasses must not mix with base WeightedMetric.
  if type(metric) is not type(recorded):  # pylint: disable=unidiomatic-typecheck
    recorded_name = type(recorded).__name__
    metric_name = type(metric).__name__
    if recorded_name == metric_name:
      recorded_name = f"{type(recorded).__module__}.{type(recorded).__qualname__}"
      metric_name = f"{type(metric).__module__}.{type(metric).__qualname__}"
    raise TypeError(f"Metric '{name}' was previously recorded as {recorded_name}," f" cannot record as {metric_name}.")
  if engine_types.is_plain_weighted_metric(metric):
    # Flushed through `_concat_1d`, which ravels items of any shape.
    return
  for field, value, recorded_value in (
      ("unreduced_sum", metric.unreduced_sum, recorded.unreduced_sum),
      ("denominator", metric.denominator, recorded.denominator),
  ):
    recorded_shape = np.shape(recorded_value)
    if recorded_is_flushed:
      recorded_shape = recorded_shape[1:]
    if np.shape(value) != recorded_shape:
      raise ValueError(
          f"Metric '{name}' {field} shape {np.shape(value)} does not match the"
          f" per-micro-batch shape {recorded_shape} previously recorded for"
          f" {type(metric).__name__}."
      )


class Mode(str, enum.Enum):
  TRAIN = "train"
  EVAL = "eval"

  def __str__(self):
    return self.value


class MetricsRecorder:
  """Synchronous frontend for buffering and aggregating step metrics on-device.

  Acts as the producer in the metrics pipeline, owned by `MaxTextTrainingEngine`.
  During forward-backward micro-steps (`fwd_bwd`) and weight updates (`update`),
  it buffers uncomputed JAX tensors into an on-device `MetricsBuffer` grouped by step ID.

  Once a step completes, the engine retrieves this buffer and enqueues it with the
  TPU computation via `InflightThrottler`, which later hands it to `MetricsLogger`
  for processing.
  """

  def __init__(self, max_buffered_steps: int = _DEFAULT_MAX_BUFFERED_STEPS, mode: Mode = Mode.TRAIN) -> None:
    """Initializes the recorder.

    Args:
      max_buffered_steps: How many completed step buffers to retain; older ones are evicted
        as new steps start. Zero or less retains everything.
    """
    self._metrics_buffer: list[engine_types.MetricsBuffer] = []
    # Items recorded but not yet materialized, per live buffer. Keyed by the buffer object's
    # identity rather than its step id: `buffer_metrics` only compares against the newest
    # buffer, so the history may hold two buffers with the same id (e.g. if steps repeat or
    # are non-contiguous), and each must retain its own distinct pending items. Every place
    # a buffer leaves `_metrics_buffer` drops its key, so an identity is never reused while
    # an entry exists.
    self._pending_weighted: dict[int, dict[str, list[engine_types.WeightedMetricLike]]] = {}
    self._pending_scalar: dict[int, dict[str, list[Any]]] = {}
    self._mode = mode
    self._max_buffered_steps = max_buffered_steps
    self._dropped_buffer_count = 0

  def buffer_metrics(
      self,
      train_step: int,
      name: str,
      metric: engine_types.WeightedMetricLike | jax.Array | float | int | None = None,
      aggregation_fn: Callable[[jax.Array], Any] | None = None,
  ) -> None:
    """Buffers a metric for the given train step (host-side; no device work until flush).

    Args:
      train_step: The train step for which to buffer metrics.
      name: The name of the metric.
      metric: The metric to buffer. `None` is a no-op (nothing is recorded and no
        buffer is opened for the step).
      aggregation_fn: Optional aggregation function to apply to the metric.
    """
    if metric is None:
      return

    _validate_metric(name, metric)

    if not self._metrics_buffer or self._metrics_buffer[-1].id != train_step:
      new_buffer = engine_types.MetricsBuffer(id=train_step, mode=self._mode)
      self._metrics_buffer.append(new_buffer)
      self._evict_old_buffers()

    # Record the new metric in the buffer for the current step.
    self._record_metric(name, metric, aggregation_fn=aggregation_fn)

  def _evict_old_buffers(self) -> None:
    """Drops the oldest step buffers once the retention window is full.

    Only runs when a *new* step starts, so the current step's buffer is never a candidate.
    """
    if self._max_buffered_steps <= 0 or len(self._metrics_buffer) <= self._max_buffered_steps:
      return
    num_dropped = len(self._metrics_buffer) - self._max_buffered_steps
    oldest_dropped_id = self._metrics_buffer[0].id
    for evicted in self._metrics_buffer[:num_dropped]:
      self._pending_weighted.pop(id(evicted), None)
      self._pending_scalar.pop(id(evicted), None)
    del self._metrics_buffer[:num_dropped]
    self._dropped_buffer_count += num_dropped
    logging.log_every_n(
        logging.WARNING,
        "Metrics history is full at %d step(s); evicting buffers from step %s onwards "
        "(%d dropped so far). Drain it with MetricsRecorder.get_metrics_history() or the "
        "engine's get_metrics() if you need every step.",
        self._max_buffered_steps,
        self._max_buffered_steps,
        oldest_dropped_id,
        self._dropped_buffer_count,
    )

  def _record_metric(
      self,
      name: str,
      metric: engine_types.WeightedMetricLike | jax.Array | float | int,
      aggregation_fn: Callable[[jax.Array], Any] | None = None,
  ) -> None:
    """Records a metric into the step's pending Python list without launching XLA kernels.

    Args:
      name: The name of the metric.
      metric: The metric to record.
      aggregation_fn: The aggregation function to apply to the metric.
    """
    buffer = self._metrics_buffer[-1]
    key = id(buffer)

    # Every conflict is rejected before the buffer or the pending lists change, so a rejected
    # item leaves the step's other metrics flushable.
    is_weighted = engine_types.is_weighted_metric(metric)
    if is_weighted:
      if name in self._pending_scalar.get(key, {}) or name in buffer.scalar_metrics:
        raise TypeError(f"Metric '{name}' was previously recorded as a scalar metric, cannot record as WeightedMetric.")
      pending = self._pending_weighted.get(key, {}).get(name)
      recorded = pending[0] if pending else buffer.weighted_metrics.get(name)
      if recorded is not None:
        _validate_joins_recorded(name, metric, recorded, recorded_is_flushed=not pending)
    elif name in self._pending_weighted.get(key, {}) or name in buffer.weighted_metrics:
      raise TypeError(f"Metric '{name}' was previously recorded as a WeightedMetric, cannot record as a scalar metric.")

    if aggregation_fn is not None:
      buffer.aggregation_fns[name] = aggregation_fn

    if is_weighted:
      self._pending_weighted.setdefault(key, {}).setdefault(name, []).append(metric)
    else:
      self._pending_scalar.setdefault(key, {}).setdefault(name, []).append(metric)

  def _flush_buffer(self, buffer: engine_types.MetricsBuffer) -> None:
    """Materializes pending Python lists into JAX arrays on `buffer`.

    All-or-nothing: every pending item is converted first, and `buffer` and the pending
    dicts are only updated once all conversions succeed. An item that `jnp.asarray` rejects
    therefore raises without dropping the step's other pending metrics, and a retry sees the
    same pending state.

    Args:
      buffer: A live entry of `_metrics_buffer` whose pending items should be materialized.
    """
    key = id(buffer)
    pending_w = self._pending_weighted.get(key)
    pending_s = self._pending_scalar.get(key)
    if not pending_w and not pending_s:
      return

    new_weighted: dict[str, engine_types.WeightedMetricLike] = {}
    for name, items in (pending_w or {}).items():
      existing = buffer.weighted_metrics.get(name)
      # The live items carry the concrete type and eps/min_denom bounds. `_record_metric`
      # only admits items of one exact type per name (and, for subclasses, one
      # per-micro-batch shape), so `existing` and every item match `template`.
      template = items[0]
      if engine_types.is_plain_weighted_metric(template):
        prefix = [existing] if existing is not None else []
        new_weighted[name] = dataclasses.replace(
            template,
            unreduced_sum=_concat_1d([m.unreduced_sum for m in prefix + items]),
            denominator=_concat_1d([m.denominator for m in prefix + items]),
        )
      else:
        new_weighted[name] = dataclasses.replace(
            template,
            unreduced_sum=_stack_microbatches(
                existing.unreduced_sum if existing is not None else None,
                [m.unreduced_sum for m in items],
            ),
            denominator=_stack_microbatches(
                existing.denominator if existing is not None else None,
                [m.denominator for m in items],
            ),
        )

    new_scalar: dict[str, jax.Array] = {}
    for name, items in (pending_s or {}).items():
      prefix = [buffer.scalar_metrics[name]] if name in buffer.scalar_metrics else []
      new_scalar[name] = _concat_1d(prefix + items)

    # Commit point: nothing above mutated `buffer` or the pending dicts.
    buffer.weighted_metrics.update(new_weighted)
    buffer.scalar_metrics.update(new_scalar)
    self._pending_weighted.pop(key, None)
    self._pending_scalar.pop(key, None)

  def get_metrics_history(self, clear_cache: bool = True) -> list[engine_types.MetricsBuffer]:
    """Returns every cached step buffer and optionally clears the metrics cache.

    The engine's own `get_metrics` returns only the most recent buffer, per the trainer
    contract. This is the accessor that keeps the history reachable -- the last
    `max_buffered_steps` of it.

    Args:
      clear_cache: Whether to reset cached metrics after retrieval.

    Returns:
      One on-device MetricsBuffer per retained train step, oldest first.
    """
    for buf in self._metrics_buffer:
      self._flush_buffer(buf)
    metrics_to_return = self._metrics_buffer
    if clear_cache:
      # Clear the metrics buffer.
      self._metrics_buffer = []
      self._pending_weighted.clear()
      self._pending_scalar.clear()
    return metrics_to_return

  def get_step_metrics(self, step: int) -> engine_types.MetricsBuffer | None:
    """Returns the latest flushed metrics buffer if its ID matches `step`.

    Args:
      step: The train step ID to retrieve.

    Returns:
      The flushed `MetricsBuffer` for `step`, or `None` if the latest buffer
      does not match `step`.
    """
    if not self._metrics_buffer:
      return None
    latest = self._metrics_buffer[-1]
    if latest.id == step:
      self._flush_buffer(latest)
      return latest
    return None

  def cleanup(self) -> None:
    """Cleans up the metrics recorder."""
    self._metrics_buffer = []
    self._pending_weighted.clear()
    self._pending_scalar.clear()


class MetricsLogger:
  """Asynchronous backend consumer for processing and logging completed metrics.

  Owned and invoked by `InflightThrottler` when a TPU step finishes executing on device.

  It receives the completed `MetricsBuffer` (produced earlier by `MetricsRecorder`),
  reduces the on-device tensors, converts them to host Python types, and writes the
  results to TensorBoard and console stdout.
  """

  def __init__(self, config: pyconfig.HyperParameters) -> None:
    """Initializes the metrics logger.

    Args:
      config: The training configuration.
    """

    self._tb_writer = None
    if config.enable_tensorboard:
      self._tb_writer = max_utils.initialize_summary_writer(
          config.tensorboard_dir, config.run_name, config.enable_tensorboard
      )
    self._config = config

  def write_setup_info_to_tensorboard(self, params: Any) -> None:
    """Writes setup information like train config params, num model params, and XLA flags to TensorBoard."""
    num_model_parameters = max_utils.calculate_num_params_from_pytree(params)
    max_logging.log(f"number parameters: {num_model_parameters/1e9:.3f} billion")
    if self._tb_writer is None:
      return
    max_utils.add_text_to_summary_writer("num_model_parameters", str(num_model_parameters), self._tb_writer)
    max_utils.add_text_to_summary_writer("libtpu_init_args", os.getenv("LIBTPU_INIT_ARGS", ""), self._tb_writer)
    if jax.process_index() == 0:
      if hasattr(self._config, "get_keys"):
        config_dict = self._config.get_keys()
      elif hasattr(self._config, "model_dump"):
        config_dict = self._config.model_dump()
      else:
        config_dict = dict(self._config)
      for key, value in config_dict.items():
        if key in pyconfig.KEYS_NO_LOGGING:
          continue
        max_utils.add_text_to_summary_writer(key, str(value), self._tb_writer)

  def _log_metrics(self, step: int, metrics: dict[str, Any], mode: Mode) -> None:
    """Logs the metrics to the console.

    Args:
      step: The train step for which to log the metrics.
      metrics: Dictionary mapping metric names to reduced Python floats/numpy
        arrays.
      mode: The mode of the training engine.
    """
    if mode == Mode.TRAIN:
      log_message = [f"Train step: {step}"]
      for k in ["loss", "perplexity"]:
        if k in metrics:
          val = metrics[k]
          log_message.append(f"{k}: {val:.3f}")
      if len(log_message) > 1:
        logging.info(", ".join(log_message))
    elif mode == Mode.EVAL:
      loss = metrics.get("loss")
      if loss is not None:
        logging.info(
            "Eval step %d evaluation loss: %f",
            step,
            loss,
        )

  def write_metrics(self, metrics: engine_types.MetricsBuffer, mode: Mode = Mode.TRAIN) -> None:
    """Write metrics to the console and TensorBoard.

    Args:
      metrics: MetricsBuffer containing the metrics to write.
      mode: The mode of the training engine.
    """
    processed_metrics = self.process_metrics(metrics)
    self._log_metrics(step=metrics.id, metrics=processed_metrics, mode=mode)
    self._write_metrics_to_tensorboard(step=metrics.id, metrics=processed_metrics, mode=mode)

  def _write_metrics_to_tensorboard(self, step: int, metrics: dict[str, Any], mode: Mode = Mode.TRAIN) -> None:
    """Write metrics to TensorBoard.

    Args:
      step: The train step for which to write the metrics.
      metrics: Dictionary mapping metric names to reduced Python floats/numpy
        arrays.
      mode: The mode of the training engine.
    """
    if self._tb_writer is None:
      return

    if jax.process_index() == 0:
      for metric_name, value in metrics.items():
        self._tb_writer.add_scalar(f"{mode}/{metric_name}", value, step)

    if step % self._config.log_period == 0:
      logging.info(
          "Flushing TensorBoard writer at step %d to %s",
          step,
          self._config.tensorboard_dir,
      )
      self._tb_writer.flush()

  def process_metrics(self, metrics: engine_types.MetricsBuffer) -> dict[str, Any]:
    """Reduction and processing pipeline for MetricsBuffer.

    Unpacks on-device weighted metrics by invoking safe compute(), extracts
    scalar metrics, and applies any host-side aggregation callbacks.

    Args:
      metrics: MetricsBuffer retrieved from device.
    Returns:
      A dictionary of metric names to processed metric values.
    """
    processed: dict[str, Any] = {}

    # Process weighted metrics via safe division
    for name, weighted_metric in metrics.weighted_metrics.items():
      if name not in _METRICS_TO_LOG:
        continue
      reduced_val = weighted_metric.compute()
      host_val = np.asarray(reduced_val)
      if name in metrics.aggregation_fns:
        host_val = metrics.aggregation_fns[name](host_val)
      elif host_val.size > 1:
        host_val = np.mean(host_val)
      if isinstance(host_val, (np.ndarray, jax.Array)):
        host_val = host_val.item() if host_val.size == 1 else float(np.mean(host_val))
      processed[name] = host_val

    # Process scalar metrics
    for name, scalar_val in metrics.scalar_metrics.items():
      if name not in _METRICS_TO_LOG:
        continue
      host_val = np.asarray(scalar_val)
      if name in metrics.aggregation_fns:
        host_val = metrics.aggregation_fns[name](host_val)
      elif host_val.size > 1:
        host_val = np.mean(host_val)
      if isinstance(host_val, (np.ndarray, jax.Array)):
        host_val = host_val.item() if host_val.size == 1 else float(np.mean(host_val))
      processed[name] = host_val

    if "loss" in processed:
      processed["perplexity"] = float(np.exp(np.asarray(processed["loss"], dtype=np.float64)))
    return processed

  def cleanup(self) -> None:
    """This is a terminal operation that closes the writer objects.

    Once called, the logger instance should not be used to add or write more
    metrics as the underlying writer objects (e.g., TensorBoard SummaryWriter)
    will be closed.
    """
    if self._tb_writer is not None:
      max_utils.close_summary_writer(self._tb_writer)
