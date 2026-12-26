# Copyright 2023–2026 Google LLC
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

"""Initializers."""

import inspect
from typing import Callable, Protocol, cast

import jax
import jax.numpy as jnp

from flax import linen as nn
from flax import nnx
from aqt.jax.v2 import aqt_tensor

from maxtext.common.common_types import Array, DType, Shape, PRNGKey, UntrainableParam, is_quantized_weight_dtype

Initializer = Callable[[PRNGKey, Shape, DType], Array]
InitializerAxis = int | tuple[int, ...]
NdInitializer = Callable[[PRNGKey, Shape, DType, InitializerAxis, InitializerAxis], Array]


class BatchedNdInitializer(Protocol):
  """An N-D initializer that can exclude batch axes from fan calculations."""

  def __call__(
      self,
      key: PRNGKey,
      shape: Shape,
      dtype: DType,
      in_axis: InitializerAxis,
      out_axis: InitializerAxis,
      /,
      *,
      batch_axis: InitializerAxis = (),
  ) -> Array:
    ...


def _default_embed_init(key, shape, dtype=jnp.float32):
  target_dtype = dtype
  sample_dtype = jnp.float32 if is_quantized_weight_dtype(dtype) else dtype
  fn = jax.nn.initializers.variance_scaling(1.0, "fan_in", "normal", out_axis=0)
  return fn(key, shape, sample_dtype).astype(target_dtype)


default_embed_init = _default_embed_init

default_bias_init = jax.nn.initializers.constant(0.0)
default_scalar_init = jax.nn.initializers.constant(0.01)


def nd_dense_init(scale, mode, distribution) -> BatchedNdInitializer:
  """Creates a variance-scaling initializer with dynamic in/out axes.

  This function is a factory that returns an initializer function. The returned
  function is a wrapper around `jax.nn.initializers.variance_scaling` that
  allows `in_axis`, `out_axis`, and `batch_axis` to be specified at call time,
  rather than at creation time.

  Args:
    scale: The scaling factor for the variance.
    mode: The mode for variance scaling ('fan_in', 'fan_out', 'fan_avg').
    distribution: The distribution to sample from ('normal', 'uniform', etc.).

  Returns:
    A function that takes a PRNG key, shape, dtype, in_axis, out_axis, and an
    optional keyword-only batch_axis, and returns an initialized array.
  """

  def init_fn(
      key: PRNGKey,
      shape: Shape,
      dtype: DType,
      in_axis: InitializerAxis,
      out_axis: InitializerAxis,
      *,
      batch_axis: InitializerAxis = (),
  ) -> Array:
    """Initializes an array using variance scaling with specified axes."""
    target_dtype = dtype
    sample_dtype = jnp.float32 if is_quantized_weight_dtype(dtype) else dtype
    fn = jax.nn.initializers.variance_scaling(scale, mode, distribution, in_axis, out_axis, batch_axis=batch_axis)
    return fn(key, shape, sample_dtype).astype(target_dtype)

  return init_fn


_BATCH_AXIS_PARAM_KINDS = (
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
    inspect.Parameter.KEYWORD_ONLY,
)


def _accepts_batch_axis(init_fn: NdInitializer | BatchedNdInitializer) -> bool:
  """Returns whether `init_fn` accepts a `batch_axis` keyword argument."""
  for param in inspect.signature(init_fn).parameters.values():
    is_batch_axis = param.name == "batch_axis" and param.kind in _BATCH_AXIS_PARAM_KINDS
    if param.kind == inspect.Parameter.VAR_KEYWORD or is_batch_axis:
      return True
  return False


def call_nd_initializer(
    init_fn: NdInitializer | BatchedNdInitializer,
    key: PRNGKey,
    shape: Shape,
    dtype: DType,
    in_axis: InitializerAxis,
    out_axis: InitializerAxis,
    *,
    batch_axis: InitializerAxis = (),
) -> Array:
  """Calls an N-D initializer, forwarding ``batch_axis`` only when accepted."""
  if _accepts_batch_axis(init_fn):
    return cast(BatchedNdInitializer, init_fn)(key, shape, dtype, in_axis, out_axis, batch_axis=batch_axis)
  return cast(NdInitializer, init_fn)(key, shape, dtype, in_axis, out_axis)


def variable_to_logically_partitioned(variable: nnx.Variable):
  """Wraps an NNX variable's value in `nn.LogicallyPartitioned`.

  This function inspects the metadata of an `nnx.Variable` object. If
  sharding information ('out_sharding', 'sharding' or 'sharding_names') is
  present, it wraps the variable's value in `nn.LogicallyPartitioned` to apply
  the specified sharding constraints.

  It handles special cases for `aqt_tensor.QTensor` and variables of type
  `_overwrite_with_gradient` by returning their values directly without
  wrapping.

  Args:
    variable: The `nnx.Variable` object to process.

  Returns:
    The variable's value, potentially wrapped in `nn.LogicallyPartitioned`.
  """
  val = variable.get_value()
  if isinstance(val, aqt_tensor.QTensor):
    return val

  if variable.type.__name__ == "_overwrite_with_gradient":
    return val

  metadata = variable.get_metadata()
  out_sharding = None
  if "out_sharding" in metadata:
    out_sharding = metadata["out_sharding"]
  elif "sharding_names" in metadata:
    out_sharding = metadata["sharding_names"]
  elif "sharding" in metadata:
    out_sharding = metadata["sharding"]

  if out_sharding is not None:
    if nnx.PARTITION_NAME in metadata:
      partition_name = metadata[nnx.PARTITION_NAME]
      scan_axis = metadata.get("param_scan_axis", 0) if variable.type in (nnx.Param, UntrainableParam) else 0

      sharding_list = [out_sharding] if isinstance(out_sharding, str) else list(out_sharding)
      if partition_name not in sharding_list:
        sharding_list.insert(scan_axis, partition_name)

      out_sharding = tuple(sharding_list)

    return nn.LogicallyPartitioned(  # type: ignore[wrong-keyword-args]
        val,
        out_sharding,  # type: ignore[arg-type]
        mesh=metadata.get("mesh"),
        rules=metadata.get("rules"),
    )
  else:
    return val
