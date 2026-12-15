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

"""Weighted outer Nesterov step of Decoupled DiLoCo (arXiv:2604.21428, App. D.2).

The outer syncer merges the pseudo-gradients `delta_i = outer - learner_i` of the learners in a quorum with
per-learner weights `w_i`, then applies the Nesterov update of `fragment_transfer.nesterov_outer_step`. With
`w_hat_i = w_i / sum_j w_j` over the learners with `w_i > 0`:

* `ARITHMETIC_MEAN`: `sum_i w_hat_i delta_i`.
* `RADIAL_DIRECTION_AVERAGE` (RDA): `(sum_i w_hat_i |delta_i|) * phi(sum_i w_hat_i phi(delta_i))` with
  `phi(x) = x / |x|`. The magnitude term uses the norms `|delta_i|` (the paper prints the weighted form with
  `delta_i`, a typo). `|.|` is one L2 norm per learner over every leaf of the fragment, not per tensor or per row.
  If every learner moved by the same norm, the merged pseudo-gradient has that norm too, however many nearly
  orthogonal learners are merged, so the outer learning rate does not depend on the quorum size. A learner whose
  delta is zero has no direction: it adds nothing to the direction sum but still counts (with norm 0) in the
  magnitude term.

Learner inputs come in two layouts:

* `weighted_nesterov_outer_step`: a tuple of K transfer fragments on the syncer's devices (single-slice syncer).
* `stacked_weighted_nesterov_outer_step`: one transfer fragment whose leaves have a leading learner axis of size K,
  normally sharded over the "diloco" mesh axis (one syncer cell per learner). Merging over that axis compiles to a
  cross-device reduction.

The arity K is static and `weights` is a traced `(K,)` argument: a learner missing from a quorum keeps its slot with
weight 0, so quorum changes never recompile. A slot with a non-positive weight contributes nothing whatever it holds,
even NaN or Inf, so missing slots can be filled with `outer` (or anything else already on the right devices).
With no positive weight the pseudo-gradient is zero: the trace decays by `momentum` and `outer` moves only by the
Nesterov momentum term.
"""

import enum
import functools
from typing import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from maxtext.configs import pyconfig
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.diloco.utils.fragment_transfer import TransferFragment

# Per-learner pseudo-gradients: a list of K fragments (tuple layout) or one fragment with a leading K axis (stacked).
_Deltas = list[TransferFragment] | TransferFragment
# Learner-axis reductions of one layout: `weighted_sum(coeffs, deltas)` contracts the K learners with coefficients of
# shape (K,) into one fragment; `sq_norms(deltas)` returns each learner's squared L2 norm over all leaves, shape (K,).
_WeightedSum = Callable[[jax.Array, _Deltas], TransferFragment]
_SqNorms = Callable[[_Deltas], jax.Array]


class OuterMergeMethod(enum.Enum):
  """How the learners' pseudo-gradients of a fragment are merged; values match `diloco_outer_merge_method`."""

  ARITHMETIC_MEAN = "arithmetic_mean"
  RADIAL_DIRECTION_AVERAGE = "radial_direction_average"


def resolve_merge_method(config: pyconfig.HyperParameters, fragment_idx: int) -> OuterMergeMethod:
  """Merge method of fragment `fragment_idx`.

  Fragment 0 (the non-scanned parameters, e.g. the embeddings) uses the arithmetic mean when
  `diloco_outer_merge_embeddings_arithmetic` is set: embedding pseudo-gradients are not nearly orthogonal across
  learners, which is what RDA assumes.
  """
  if fragment_idx == 0 and config.diloco_outer_merge_embeddings_arithmetic:
    return OuterMergeMethod.ARITHMETIC_MEAN
  return OuterMergeMethod(config.diloco_outer_merge_method)


def weighted_nesterov_outer_step(
    outer: TransferFragment,
    trace: TransferFragment,
    learner_fragments: Sequence[TransferFragment],
    weights: jax.Array | np.ndarray,
    *,
    learning_rate: float,
    momentum: float,
    method: OuterMergeMethod,
) -> tuple[TransferFragment, TransferFragment]:
  """One weighted outer Nesterov step on K learner fragments held by a single-slice syncer.

  Args:
    outer: Outer parameters of the fragment.
    trace: Momentum trace of the fragment. It is donated: use the returned trace afterwards.
    learner_fragments: The K learners' values of the fragment, on the same devices as `outer`. Slots with a
      non-positive weight are ignored whatever they hold.
    weights: Float32 merge weights of shape (K,), normalized inside the step. A host array is copied with the call;
      a `jax.Array` must be on the devices of `outer`.
    learning_rate: Outer learning rate.
    momentum: Outer Nesterov momentum.
    method: How the weighted pseudo-gradients are merged.

  Returns:
    `(new_outer, new_trace)`, with the shardings of `outer` and `trace`. `outer` and the learner fragments are not
    donated.

  Raises:
    ValueError: If `learner_fragments` is empty, `weights` does not have shape (K,), or a learner fragment's keys or
      leaf shapes differ from `outer`'s.
  """
  learner_fragments = tuple(learner_fragments)  # A list and a tuple would be separate jit cache entries.
  if not learner_fragments:
    raise ValueError("weighted_nesterov_outer_step needs at least one learner fragment.")
  if weights.shape != (len(learner_fragments),):
    raise ValueError(f"weights must have shape ({len(learner_fragments)},), one per learner; got {weights.shape}.")
  for i, fragment in enumerate(learner_fragments):
    _check_learner_leaves(outer, fragment, (), f"learner_fragments[{i}]")
  fn = _jit_step(_tuple_step, fragment_transfer.outer_step_shardings(outer, trace), learning_rate, momentum, method)
  return fn(outer, trace, learner_fragments, weights)


def stacked_weighted_nesterov_outer_step(
    outer: TransferFragment,
    trace: TransferFragment,
    stacked_learners: TransferFragment,
    weights: jax.Array | np.ndarray,
    *,
    learning_rate: float,
    momentum: float,
    method: OuterMergeMethod,
) -> tuple[TransferFragment, TransferFragment]:
  """One weighted outer Nesterov step on K learner fragments stacked along a leading learner axis.

  Args:
    outer: Outer parameters of the fragment, normally replicated over "diloco" so every syncer cell holds them.
    trace: Momentum trace of the fragment. It is donated: use the returned trace afterwards.
    stacked_learners: The learners' values of the fragment; each leaf has shape `(K, *outer leaf shape)`, with the
      learner axis normally sharded over "diloco". Slots with a non-positive weight are ignored whatever they hold.
    weights: Float32 merge weights of shape (K,), normalized inside the step. A host array is copied with the call;
      a `jax.Array` must be on the devices of `outer`.
    learning_rate: Outer learning rate.
    momentum: Outer Nesterov momentum.
    method: How the weighted pseudo-gradients are merged.

  Returns:
    `(new_outer, new_trace)`, with the shardings of `outer` and `trace`. `outer` and `stacked_learners` are not
    donated.

  Raises:
    ValueError: If `weights` is not of shape (K,) with K >= 1, or `stacked_learners`' keys or leaf shapes differ from
      `(K, *outer leaf shape)`.
  """
  if weights.ndim != 1 or not weights.shape[0]:
    raise ValueError(f"stacked_weighted_nesterov_outer_step needs weights of shape (K,), K >= 1; got {weights.shape}.")
  _check_learner_leaves(outer, stacked_learners, weights.shape, "stacked_learners")
  fn = _jit_step(_stacked_step, fragment_transfer.outer_step_shardings(outer, trace), learning_rate, momentum, method)
  return fn(outer, trace, stacked_learners, weights)


def _check_learner_leaves(
    outer: TransferFragment, learners: TransferFragment, leading_shape: tuple[int, ...], name: str
) -> None:
  """Rejects learner leaves that `outer - learners` would broadcast instead of matching."""
  if set(learners) != set(outer):
    raise ValueError(f"{name} has keys {sorted(learners)}; expected the keys of outer, {sorted(outer)}.")
  for key, value in outer.items():
    expected = tuple(leading_shape) + value.shape
    if learners[key].shape != expected:
      raise ValueError(f"{name}[{key!r}] has shape {learners[key].shape}; expected {expected}.")


@functools.lru_cache(maxsize=None)
def _jit_step(
    step: Callable[..., tuple[TransferFragment, TransferFragment]],
    shardings: fragment_transfer.OuterStepShardings,
    learning_rate: float,
    momentum: float,
    method: OuterMergeMethod,
):
  """Jits a weighted step body once per layout, output shardings, hyperparameters and merge method.

  `weights` stays a traced argument rather than a static one, so every quorum of the same arity (different weights,
  zeros for missing learners) reuses one executable.
  """
  return fragment_transfer.jit_outer_step(
      functools.partial(step, learning_rate=learning_rate, momentum=momentum, method=method), shardings
  )


def _tuple_step(
    outer: TransferFragment,
    trace: TransferFragment,
    learner_fragments: tuple[TransferFragment, ...],
    weights: jax.Array,
    *,
    learning_rate: float,
    momentum: float,
    method: OuterMergeMethod,
) -> tuple[TransferFragment, TransferFragment]:
  """Traced body of `weighted_nesterov_outer_step`."""
  weights = weights.astype(jnp.float32)
  active = weights > 0.0
  # `where`, not a multiplication by the zero weight: 0 * NaN is NaN, and a missing learner's slot may hold anything.
  deltas = [
      {
          key: jnp.where(active[i], value.astype(jnp.float32) - fragment[key].astype(jnp.float32), 0.0)
          for key, value in outer.items()
      }
      for i, fragment in enumerate(learner_fragments)
  ]
  pseudo_grad = _merge(deltas, weights, method, _tuple_weighted_sum, _tuple_sq_norms)
  return fragment_transfer.nesterov_update(outer, trace, pseudo_grad, learning_rate=learning_rate, momentum=momentum)


def _stacked_step(
    outer: TransferFragment,
    trace: TransferFragment,
    stacked_learners: TransferFragment,
    weights: jax.Array,
    *,
    learning_rate: float,
    momentum: float,
    method: OuterMergeMethod,
) -> tuple[TransferFragment, TransferFragment]:
  """Traced body of `stacked_weighted_nesterov_outer_step`."""
  weights = weights.astype(jnp.float32)
  active = weights > 0.0
  deltas = {}
  for key, value in outer.items():
    # As in `_tuple_step`, mask rather than multiply so a missing learner's slot cannot leak NaN or Inf.
    deltas[key] = jnp.where(
        _along_learner_axis(active, value.ndim + 1),
        value.astype(jnp.float32)[None] - stacked_learners[key].astype(jnp.float32),
        0.0,
    )
  pseudo_grad = _merge(deltas, weights, method, _stacked_weighted_sum, _stacked_sq_norms)
  return fragment_transfer.nesterov_update(outer, trace, pseudo_grad, learning_rate=learning_rate, momentum=momentum)


def _merge(
    deltas: _Deltas,
    weights: jax.Array,
    method: OuterMergeMethod,
    weighted_sum: _WeightedSum,
    sq_norms: _SqNorms,
) -> TransferFragment:
  """Float32 merged pseudo-gradient of per-learner `deltas` that are already zero in slots with `weights <= 0`."""
  weights = jnp.where(weights > 0.0, weights, 0.0)
  total = jnp.sum(weights)
  # With no positive weight every delta is zero; dividing by 1 keeps the merge exactly zero instead of 0 / 0.
  safe_total = jnp.where(total > 0.0, total, 1.0)
  if method is OuterMergeMethod.ARITHMETIC_MEAN:
    # Sum first and divide once: with uniform weights these are the operations of `nesterov_outer_step`.
    return {key: value / safe_total for key, value in weighted_sum(weights, deltas).items()}
  if method is OuterMergeMethod.RADIAL_DIRECTION_AVERAGE:
    normalized = weights / safe_total
    norms = jnp.sqrt(sq_norms(deltas))
    mean_norm = jnp.sum(normalized * norms)
    has_direction = norms > 0.0
    direction = weighted_sum(jnp.where(has_direction, normalized / jnp.where(has_direction, norms, 1.0), 0.0), deltas)
    direction_norm = jnp.sqrt(sum(jnp.sum(jnp.square(value)) for value in direction.values()))
    scale = jnp.where(direction_norm > 0.0, mean_norm / jnp.where(direction_norm > 0.0, direction_norm, 1.0), 0.0)
    return {key: scale * value for key, value in direction.items()}
  raise ValueError(f"Unsupported outer merge method: {method}.")


def _tuple_weighted_sum(coeffs: jax.Array, deltas: list[TransferFragment]) -> TransferFragment:
  return {key: sum(coeffs[i] * delta[key] for i, delta in enumerate(deltas)) for key in deltas[0]}


def _tuple_sq_norms(deltas: list[TransferFragment]) -> jax.Array:
  return jnp.stack([sum(jnp.sum(jnp.square(value)) for value in delta.values()) for delta in deltas])


def _along_learner_axis(x: jax.Array, ndim: int) -> jax.Array:
  """Reshapes a (K,) array to broadcast against `ndim`-dimensional stacked leaves."""
  return jnp.reshape(x, (-1,) + (1,) * (ndim - 1))


def _stacked_weighted_sum(coeffs: jax.Array, deltas: TransferFragment) -> TransferFragment:
  # An elementwise product and sum rather than a dot: a dot over the learner axis could run at reduced precision.
  return {key: jnp.sum(_along_learner_axis(coeffs, delta.ndim) * delta, axis=0) for key, delta in deltas.items()}


def _stacked_sq_norms(deltas: TransferFragment) -> jax.Array:
  return sum(jnp.sum(jnp.square(delta), axis=tuple(range(1, delta.ndim))) for delta in deltas.values())
