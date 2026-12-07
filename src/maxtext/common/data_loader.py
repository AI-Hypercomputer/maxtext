# Copyright 2023–2025 Google LLC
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

# pytype: disable=unsupported-operands
"""Module to load data for training."""

import contextlib
import time
from typing import NamedTuple

import jax
from jax.experimental import checkify
import jax.numpy as jnp
from maxtext.common.goodput import (
    GoodputEvent,
    maybe_record_goodput,
)
from maxtext.utils import diloco_sharding
from maxtext.utils import elastic_utils
from maxtext.utils import exceptions
from maxtext.utils.sharding import get_input_data_sharding


@contextlib.contextmanager
def loader_exception_guard(config):
  """Context manager that wraps data loading Exception handling.

  On block failure: bubbles up JAX/ScaleUp errors if elastic training is active;
  otherwise raises a StopTraining exception.

  Args:
    config: maxtext configuration object.
  """
  try:
    yield
  except Exception as e:  # pylint: disable=broad-except
    elastic_utils.maybe_bubble_elastic_exception(config, e)
    if isinstance(e, StopIteration):
      raise exceptions.StopTraining(
          f"You may have run out of training data. Received {type(e)}" f" exception: ({e})"
      ) from e
    else:
      raise exceptions.StopTraining(
          f"`next(self.data_iterator)` failed with {type(e)} exception: ({e}).",
      ) from e


class DataLoadTiming(NamedTuple):
  """Host wall-clock time one `load_next_batch` call spent, measured with `time.perf_counter`.

  Both parts are host-blocking time only: no `jax.block_until_ready` is added, so work a call leaves running
  asynchronously on the device is not included.

  Attributes:
    wait_seconds: Time blocked in `next(data_iterator)`: waiting for the input pipeline to produce the batch, plus the
      host-to-device copy when the iterator returns device arrays (`MultiHostDataLoadIterator` does, so for the
      grain / HF / TFDS pipelines the copy is in here). Zero when `reuse_example_batch` reuses the last batch.
    reshard_seconds: The rest of `load_next_batch`: the `jax.device_put` to the input sharding (a reshard of an
      on-device batch, or the host-to-device copy when the iterator returned host arrays), plus the DiLoCo reshape,
      ramp-up slicing and `max_checkify` check when enabled.
  """

  wait_seconds: float
  reshard_seconds: float


class DataLoader:
  """
  Loads preprocessed data for training.
  """

  def __init__(self, config, mesh, data_iterator, goodput_recorder):
    self.config = config
    self.goodput_recorder = goodput_recorder
    if isinstance(data_iterator, list):
      self.data_iterator_list = data_iterator
      self.data_iterator_index = 0
      self.data_iterator = self.data_iterator_list[self.data_iterator_index]
    else:
      self.data_iterator = data_iterator
    self.last_batch = None
    self.input_data_shardings = get_input_data_sharding(config, mesh)
    # Timing of the most recent `load_next_batch` call, for the per-step data-wait metrics.
    self.last_load_timing = DataLoadTiming(wait_seconds=0.0, reshard_seconds=0.0)
    self._iterator_wait_seconds = 0.0

  def update_data_iterator(self):
    """Update to the next data iterator in the list, if applicable."""
    if hasattr(self, "data_iterator_list"):
      self.data_iterator_index = (self.data_iterator_index + 1) % len(self.data_iterator_list)
      self.data_iterator = self.data_iterator_list[self.data_iterator_index]

  def load_next_batch_pre_sharding(self):
    """Loads the next batch w/o sharding. Can keep reusing the same batch for performance reasons."""
    with maybe_record_goodput(self.goodput_recorder, GoodputEvent.DATA_LOADING):
      if self.config.reuse_example_batch and self.last_batch:
        example_batch = self.last_batch
      else:
        with loader_exception_guard(self.config):
          wait_start = time.perf_counter()
          example_batch = next(self.data_iterator)
          self._iterator_wait_seconds += time.perf_counter() - wait_start
        self.update_data_iterator()
      self.last_batch = example_batch
      self.check_example_batch()
    return self.last_batch

  def _start_load_timing(self):
    """Marks the start of a `load_next_batch` call and returns its start time."""
    self._iterator_wait_seconds = 0.0
    return time.perf_counter()

  def _finish_load_timing(self, load_start):
    """Records `last_load_timing` for the `load_next_batch` call that started at `load_start`."""
    total_seconds = time.perf_counter() - load_start
    wait_seconds = self._iterator_wait_seconds
    self.last_load_timing = DataLoadTiming(wait_seconds=wait_seconds, reshard_seconds=total_seconds - wait_seconds)

  def load_next_batch(self, *args, **kwargs):
    """Loads the next batch with sharding hint."""
    load_start = self._start_load_timing()
    example_batch = self.load_next_batch_pre_sharding()
    if self.config.enable_diloco:
      example_batch = diloco_sharding.reshape_first_axis_with_diloco(self.config.num_diloco_replicas, example_batch)
    example_batch = jax.device_put(example_batch, self.input_data_shardings)
    self._finish_load_timing(load_start)
    return example_batch

  def check_example_batch(self):
    if self.config.max_checkify:
      jittable_f = checkify.checkify(lambda x: checkify.check(jnp.any(x > -1), "Batch contains bad synthetic data!"))
      # Check if inputs in batch contains bad synthetic data.
      # pylint: disable=not-callable
      err, _ = jax.jit(jittable_f)(self.last_batch["inputs"][: self.config.global_batch_size_to_train_on, :])
      err.throw()


class RampUpDataLoader(DataLoader):
  """
  A DataLoader that implements batch size ramp-up.

  It dynamically increases the 'global_batch_size_current' in the config
  object based on the training step. The rest of the training pipeline
  (including the parent's `check_example_batch` and the training step itself)
  is assumed to read this config value to determine the logical batch size.
  """

  def __init__(self, config, mesh, data_iterator, goodput_recorder):
    # Call parent constructor
    super().__init__(config, mesh, data_iterator, goodput_recorder)

    self.rampup_active = True
    self.batch_buffer = None
    self.buffer_start = 0

  def load_next_batch(self, *args, rampup_manager=None, **kwargs):
    """
    Updates the batch size based on the schedule and then loads the next
    batch using the parent method.
    """
    # If ramp-up is not active, just behave like the parent
    if not self.rampup_active:
      return super().load_next_batch()

    load_start = self._start_load_timing()
    slice_start, slice_end = self.buffer_start, self.buffer_start + rampup_manager.global_batch_size_current

    # Load new batch if batch_buffer is None
    if self.batch_buffer is None:
      self.batch_buffer = super().load_next_batch_pre_sharding()
      slice_start, slice_end = 0, rampup_manager.global_batch_size_current

    # If the slice end overpast batch end we collect new batch data
    if slice_end > rampup_manager.global_batch_size_end:
      old_buffer, self.batch_buffer = self.batch_buffer, super().load_next_batch_pre_sharding()

      # self.global_batch_size_end is batch_buffer size
      def _slice_and_concat(old_data, new_data):
        sliced_old_data = jax.lax.dynamic_slice_in_dim(
            old_data,
            slice_start,
            rampup_manager.global_batch_size_end - slice_start,
            axis=0,
        )
        sliced_new_data = jax.lax.dynamic_slice_in_dim(
            new_data,
            0,
            slice_end - rampup_manager.global_batch_size_end,
            axis=0,
        )
        return jax.lax.concatenate((sliced_old_data, sliced_new_data), dimension=0)

      self.buffer_start = slice_end - rampup_manager.global_batch_size_end
      output = jax.tree.map(_slice_and_concat, old_buffer, self.batch_buffer)
    else:

      def _slice(data):
        return jax.lax.dynamic_slice_in_dim(
            data,
            slice_start,
            rampup_manager.global_batch_size_current,
            axis=0,
        )

      self.buffer_start = slice_end
      output = jax.tree.map(_slice, self.batch_buffer)
    self.rampup_active = rampup_manager.update()
    if self.config.enable_diloco:
      output = diloco_sharding.reshape_first_axis_with_diloco(self.config.num_diloco_replicas, output)
    output = jax.device_put(output, self.input_data_shardings)
    self._finish_load_timing(load_start)
    return output


def create_dataloader(config, mesh, data_iterator, goodput_recorder, rampup_manager):
  """
  Create the dataloader
  """
  if rampup_manager and rampup_manager.num_accum_samples < config.global_rampup_samples:
    return RampUpDataLoader(config, mesh, data_iterator, goodput_recorder)
  else:
    return DataLoader(config, mesh, data_iterator, goodput_recorder)
