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

"""Parameter merging and learner interpolation utilities for Decoupled DiLoCo."""

from collections.abc import Sequence
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np

PyTree = Any
OptStateT = TypeVar("OptStateT")


def _validate_merge_inputs(
    params: Sequence[PyTree],
    weights: Sequence[float] | jax.Array | np.ndarray,
    fn_name: str,
) -> jax.Array:
  """Validates `params` and `weights` for merging and returns `weights` as a 1-D JAX array."""
  if not params:
    raise ValueError(f"{fn_name} requires at least one parameter tree.")
  if not isinstance(weights, jax.Array):
    w_host = np.asarray(weights)
    if w_host.ndim != 1:
      raise ValueError(f"{fn_name} expects 1-D weights, got shape {w_host.shape}.")
    if w_host.shape[0] != len(params):
      raise ValueError(
          f"{fn_name} received {w_host.shape[0]} weights for {len(params)} parameter trees; lengths must match."
      )
    total_weight = float(np.sum(w_host, dtype=np.float64))
    if not np.isfinite(total_weight) or total_weight <= 0.0:
      raise ValueError(f"{fn_name} requires a finite positive sum of weights, got {total_weight}.")
    return jnp.asarray(w_host)
  w = weights
  if w.ndim != 1:
    raise ValueError(f"{fn_name} expects 1-D weights, got shape {w.shape}.")
  if w.shape[0] != len(params):
    raise ValueError(f"{fn_name} received {w.shape[0]} weights for {len(params)} parameter trees; lengths must match.")
  # Validate positive total weight eagerly when weights are concrete; skip inside jax.jit.
  if not isinstance(w, jax.core.Tracer):
    total_weight = float(np.sum(np.asarray(w, dtype=np.float64)))
    if not np.isfinite(total_weight) or total_weight <= 0.0:
      raise ValueError(f"{fn_name} requires a finite positive sum of weights, got {total_weight}.")
  return w


def lerp(
    params: Sequence[PyTree],
    weights: Sequence[float] | jax.Array | np.ndarray,
) -> PyTree:
  """Computes a weighted linear interpolation across replica parameter PyTrees.

  For each leaf tensor `x_m` across replicas `m = 0, ..., M - 1` and weights `w_m`,
  computes `(sum_m w_m * x_m) / (sum_m w_m)` in at least float32 precision and casts
  the result back to the input leaf dtype.

  Args:
    params: Non-empty sequence of replica parameter PyTrees with identical structure
      and leaf shapes.
    weights: 1-D sequence or array of replica weights with length `len(params)`.

  Returns:
    A PyTree with the same structure and dtypes as `params[0]`, holding the weighted
    average of each leaf.

  Raises:
    ValueError: If `params` is empty, `weights` is not 1-D, `len(weights) != len(params)`,
      or (outside `jax.jit`) `sum(weights) <= 0` or is non-finite.
  """
  w = _validate_merge_inputs(params, weights, "lerp")

  def _lerp_leaf(*leaves: jax.Array) -> jax.Array:
    out_dtype = leaves[0].dtype
    acc_dtype = jnp.result_type(out_dtype, jnp.float32)
    stacked = jnp.stack([jnp.asarray(x, dtype=acc_dtype) for x in leaves], axis=0)
    w_cast = w.astype(acc_dtype)
    w_bcast = jnp.reshape(w_cast, (w_cast.shape[0],) + (1,) * (stacked.ndim - 1))
    total_w = jnp.sum(w_bcast, axis=0)
    merged = jnp.sum(stacked * w_bcast, axis=0) / total_w
    return merged.astype(out_dtype)

  return jax.tree.map(_lerp_leaf, *params)


def decoupled_lerp(
    params: Sequence[PyTree],
    weights: Sequence[float] | jax.Array | np.ndarray,
    eps: float = 1e-8,
) -> PyTree:
  """Computes a parameter-wise decoupled magnitude-and-direction weighted merge.

  For each leaf tensor `x_m` across replicas `m = 0, ..., M - 1`:
    1. Computes clamped L2 norms `n_m = max(||x_m||_2, eps)` and unit directions
       `u_m = x_m / n_m`.
    2. Averages magnitudes `avg_mag = (sum_m w_m * n_m) / (sum_m w_m)` and directions
       `avg_dir = (sum_m w_m * u_m) / (sum_m w_m)` separately.
    3. Rescales the normalized average direction by the average magnitude:
       `avg_mag * (avg_dir / max(||avg_dir||_2, eps))`.

  For positive colinear replica tensors whose L2 norms are at least `eps` (with
  `eps <= 1`), this reduces to `lerp(params, weights)`.

  Args:
    params: Non-empty sequence of replica parameter PyTrees with identical structure
      and leaf shapes.
    weights: 1-D sequence or array of replica weights with length `len(params)`.
    eps: Positive lower clamp for L2 norms to prevent division by zero.

  Returns:
    A PyTree with the same structure and dtypes as `params[0]`.

  Raises:
    ValueError: If `params` is empty, `weights` is not 1-D, `len(weights) != len(params)`,
      `eps <= 0` (outside `jax.jit`), or (outside `jax.jit`) `sum(weights) <= 0` or
      is non-finite.
  """
  w = _validate_merge_inputs(params, weights, "decoupled_lerp")
  if not isinstance(eps, jax.core.Tracer) and (not np.isfinite(eps) or eps <= 0.0):
    raise ValueError(f"decoupled_lerp requires finite positive eps, got {eps}.")

  def _decoupled_lerp_leaf(*leaves: jax.Array) -> jax.Array:
    out_dtype = leaves[0].dtype
    acc_dtype = jnp.result_type(out_dtype, jnp.float32)
    eps_arr = jnp.asarray(eps, dtype=acc_dtype)
    stacked = jnp.stack([jnp.asarray(x, dtype=acc_dtype) for x in leaves], axis=0)
    w_cast = w.astype(acc_dtype)
    total_w = jnp.sum(w_cast)
    w_bcast = jnp.reshape(w_cast, (w_cast.shape[0],) + (1,) * (stacked.ndim - 1))

    leaf_axes = tuple(range(1, stacked.ndim))
    norms = jnp.sqrt(jnp.sum(stacked * stacked, axis=leaf_axes, keepdims=True))
    clamped_norms = jnp.maximum(norms, eps_arr)
    dirs = stacked / clamped_norms

    avg_mag = jnp.sum(w_bcast * clamped_norms, axis=0) / total_w
    avg_dir = jnp.sum(w_bcast * dirs, axis=0) / total_w
    avg_dir_norm = jnp.maximum(jnp.sqrt(jnp.sum(avg_dir * avg_dir)), eps_arr)
    merged = avg_mag * (avg_dir / avg_dir_norm)
    return merged.astype(out_dtype)

  return jax.tree.map(_decoupled_lerp_leaf, *params)


def interpolate_to_learner(
    inner_params: PyTree,
    inner_opt_state: OptStateT,
    synced_params: PyTree,
    alpha: float | jax.Array,
) -> tuple[PyTree, OptStateT]:
  """Interpolates synced outer parameters back into a learner without touching optimizer state.

  Computes `alpha * inner_params + (1 - alpha) * synced_params` per leaf in at least
  float32 precision and returns `(interpolated_params, inner_opt_state)` with
  `inner_opt_state` passed through untouched.

  Args:
    inner_params: The learner's current inner parameter PyTree.
    inner_opt_state: The learner's inner optimizer state PyTree (returned unchanged).
    synced_params: Synchronized outer parameter PyTree with the same structure as
      `inner_params`.
    alpha: Interpolation weight on `inner_params` (`0.0` replaces with `synced_params`,
      `1.0` keeps `inner_params`).

  Returns:
    Tuple `(interpolated_params, inner_opt_state)`.
  """

  def _interp_leaf(inner: jax.Array, synced: jax.Array) -> jax.Array:
    out_dtype = inner.dtype
    acc_dtype = jnp.result_type(out_dtype, synced.dtype, jnp.float32)
    alpha_arr = jnp.asarray(alpha, dtype=acc_dtype)
    one = jnp.asarray(1.0, dtype=acc_dtype)
    blended = alpha_arr * inner.astype(acc_dtype) + (one - alpha_arr) * synced.astype(acc_dtype)
    return blended.astype(out_dtype)

  interpolated_params = jax.tree.map(_interp_leaf, inner_params, synced_params)
  return interpolated_params, inner_opt_state
