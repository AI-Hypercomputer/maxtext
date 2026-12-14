# Copyright 2023-2026 Google LLC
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

"""Shared CPU MLIR lowering helper for `jax.lax.ragged_all_to_all_p` in unit tests."""

import contextlib
import jax
from jax.interpreters import mlir
import jax.numpy as jnp

_REGISTERED = False


def cpu_ragged_all_to_all(  # pylint: disable=too-many-positional-arguments
    operand,
    output,
    input_offsets,
    send_sizes,
    output_offsets,
    recv_sizes,
    *,
    axis_name,
    axis_index_groups=None,
):
  """CPU collective lowering for `ragged_all_to_all_p` preserving `output` in unwritten slots."""
  del send_sizes
  all_operands = jax.lax.all_gather(operand, axis_name=axis_name, axis_index_groups=axis_index_groups)
  output_offsets_ = jax.lax.all_to_all(
      output_offsets,
      axis_name=axis_name,
      split_axis=0,
      concat_axis=0,
      tiled=True,
      axis_index_groups=axis_index_groups,
  )
  input_offsets_ = jax.lax.all_to_all(
      input_offsets,
      axis_name=axis_name,
      split_axis=0,
      concat_axis=0,
      tiled=True,
      axis_index_groups=axis_index_groups,
  )
  num_slices = int(recv_sizes.shape[0])
  num_devices = int(all_operands.shape[0])
  slices_per_device = num_slices // num_devices
  rows = jnp.arange(output.shape[0], dtype=output_offsets_.dtype)
  max_src_row = max(operand.shape[0] - 1, 0)
  result = output
  for i in range(num_slices):
    src_idx = i // slices_per_device
    out_start = output_offsets_[i]
    size = recv_sizes[i]
    in_start = input_offsets_[i]
    in_slice = (rows >= out_start) & (rows < out_start + size)
    src_rows = jnp.clip(in_start + (rows - out_start), 0, max_src_row)
    gathered = all_operands[src_idx, src_rows]
    mask = jnp.expand_dims(in_slice, tuple(range(1, output.ndim)))
    result = jnp.where(mask, gathered, result)
  return result


def register_cpu_ragged_all_to_all() -> None:
  """Idempotently registers the CPU MLIR lowering for `jax.lax.ragged_all_to_all_p`."""
  global _REGISTERED
  if _REGISTERED:
    return
  mlir.register_lowering(
      jax.lax.ragged_all_to_all_p,
      mlir.lower_fun(cpu_ragged_all_to_all, multiple_results=False),
      platform="cpu",
  )
  _REGISTERED = True


@contextlib.contextmanager
def cpu_ragged_all_to_all_lowering():
  """Context manager ensuring the CPU lowering for `ragged_all_to_all_p` is registered."""
  register_cpu_ragged_all_to_all()
  yield
