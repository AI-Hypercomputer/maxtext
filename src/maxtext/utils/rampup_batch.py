# Copyright 2025-2026 Google LLC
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
"""Module to save batch size managing classes."""

import math


def _steps_for_stage(samples_per_increment: float, global_batch_size: int) -> int:
  """Exact number of `RampupBatchManager.update()` calls at `global_batch_size` to reach `samples_per_increment`."""
  steps = max(1, math.ceil(samples_per_increment / global_batch_size))
  while steps > 1 and (steps - 1) * global_batch_size >= samples_per_increment:
    steps -= 1
  while steps * global_batch_size < samples_per_increment:
    steps += 1
  return steps


def get_rampup_stage_schedule(config) -> tuple[tuple[int, int], ...]:
  """Computes `(stage_end_step, stage_global_batch_size)` for each active rampup stage.

  Each entry covers 0-indexed training steps in `[prev_stage_end_step, stage_end_step)`
  with the global batch size sliced by `RampUpDataLoader.load_next_batch` before
  `RampupBatchManager.update()` advances state for the following step.

  Args:
    config: MaxText configuration containing batch-size rampup parameters.

  Returns:
    Tuple of `(stage_end_step, stage_global_batch_size)` pairs, or `()` if inactive.
  """
  if not config.enable_rampup_batch_size:
    return ()
  num_devices = int(config.num_target_devices)
  if num_devices <= 0:
    return ()
  diff_batch_size = config.per_device_batch_size - config.per_device_batch_size_start
  num_increments = diff_batch_size // config.per_device_batch_size_increment
  global_batch_size_start = int(round(num_devices * config.per_device_batch_size_start))
  global_batch_size_end = int(round(num_devices * config.per_device_batch_size))
  increment = int(round(num_devices * config.per_device_batch_size_increment))
  if (
      num_increments <= 0
      or global_batch_size_start <= 0
      or increment <= 0
      or global_batch_size_start >= global_batch_size_end
  ):
    return ()

  samples_per_increment = config.global_rampup_samples / num_increments
  stages: list[tuple[int, int]] = []
  cumulative_steps = 0
  current_global_batch_size = global_batch_size_start
  while current_global_batch_size < global_batch_size_end:
    cumulative_steps += _steps_for_stage(samples_per_increment, current_global_batch_size)
    stages.append((cumulative_steps, current_global_batch_size))
    current_global_batch_size = min(current_global_batch_size + increment, global_batch_size_end)
  return tuple(stages)


class RampupBatchManager:
  """
  A stateful class tracking current batch size given train step
  """

  def __init__(self, config, step_num):
    self._verify_inputs(config)
    self._init_values(config)
    self.num_accum_samples = 0

    # Compute the number of samples already used given recovered step num
    self._recover_states(step_num)

  def _verify_inputs(self, config):
    """Verify the rampup batch related inputs."""
    diff_batch_size = config.per_device_batch_size - config.per_device_batch_size_start
    if diff_batch_size <= 0:
      raise ValueError(
          "per_device_batch_size must be greater than per_device_batch_size_start. "
          f"get batch size is {config.per_device_batch_size} and "
          f"batch size start is {config.per_device_batch_size_start}."
      )
    if diff_batch_size % config.per_device_batch_size_increment:
      raise ValueError(
          "Expect rampup batch size change divisible by batch size increment."
          f"Got per_device_batch_size={config.per_device_batch_size} and "
          f"per_device_batch_size_start={config.per_device_batch_size_start}."
      )

  def _init_values(self, config):
    """Initialize rampup batch related parameters"""
    diff_batch_size = config.per_device_batch_size - config.per_device_batch_size_start
    num_increments = diff_batch_size // config.per_device_batch_size_increment
    self.samples_per_increment = config.global_rampup_samples / num_increments
    num_devices = int(config.num_target_devices)
    self.global_batch_size_end = int(round(num_devices * config.per_device_batch_size))
    self.global_batch_size_start = int(round(num_devices * config.per_device_batch_size_start))
    self.increment = int(round(num_devices * config.per_device_batch_size_increment))
    self.global_rampup_samples = config.global_rampup_samples
    self.global_batch_size_current = self.global_batch_size_start
    self.total_rampup_steps = self._compute_total_rampup_steps(config)
    self.total_used_samples = 0

  def _compute_total_rampup_steps(self, config):
    """Compute total number of rampup steps."""
    stages = get_rampup_stage_schedule(config)
    return stages[-1][0] if stages else 0

  def _recover_states(self, step_num):
    """Recover the number of samples already used"""
    if step_num < 0:
      return
    for _ in range(step_num):
      _ = self.update()
    return

  def update(self):
    """Update values when load_batch is called"""
    self.total_used_samples += self.global_batch_size_current
    self.num_accum_samples += self.global_batch_size_current
    # Check if it's time to increment the batch size
    is_time_to_increment = self.num_accum_samples >= self.samples_per_increment
    if is_time_to_increment:
      self.global_batch_size_current = min(self.increment + self.global_batch_size_current, self.global_batch_size_end)
      self.num_accum_samples = 0
    # return whether rampup phase is active or not
    return self.global_batch_size_current < self.global_batch_size_end


def create_rampup_manager(config, completed_steps: int):
  """Creates a RampupBatchManager recovered to `completed_steps`."""
  if not config.enable_rampup_batch_size:
    return None

  return RampupBatchManager(config, int(completed_steps))
