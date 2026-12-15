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
`w_hat_i = w_i / sum_j w_j` over the learners with `w_i > 0`, each entry (key) of a fragment is merged by:

* `ARITHMETIC_MEAN`: `sum_i w_hat_i delta_i`.
* `RADIAL_DIRECTION_AVERAGE` (RDA): `(sum_i w_hat_i |delta_i|) * phi(sum_i w_hat_i phi(delta_i))` with
  `phi(x) = x / |x|`. The magnitude term uses the norms `|delta_i|` (the paper prints the weighted form with
  `delta_i`, a typo). `|.|` is one L2 norm per learner over all the RDA-merged entries of the fragment together, not
  per tensor or per row. If every learner moved by the same norm, the merged pseudo-gradient has that norm too,
  however many nearly orthogonal learners are merged, so the outer learning rate does not depend on the quorum size.
  A learner whose delta is zero has no direction: it adds nothing to the direction sum but still counts (with norm
  0) in the magnitude term.

A `MergePlan` picks the method per fragment and the entries that use the arithmetic mean whatever the method is
(the non-scanned parameters such as the embeddings, see `resolve_merge_plan`); RDA runs over the other entries only.

Learner inputs come in two layouts:

* `weighted_nesterov_outer_step`: a tuple of K transfer fragments on the syncer's devices (single-slice syncer).
* `stacked_weighted_nesterov_outer_step`: one transfer fragment whose leaves have a leading learner axis of size K,
  normally sharded over the "diloco" mesh axis (one syncer cell per learner). Merging over that axis compiles to a
  cross-device reduction.

The arity K is static and `weights` is a traced `(K,)` argument: a learner missing from a quorum keeps its slot with
weight 0, so quorum changes never recompile. A slot with a non-positive weight contributes nothing whatever it holds,
even NaN or Inf, so missing slots can be filled with `outer` (or anything else already on the right devices). With
no positive weight at all the step is a no-op: `outer` and `trace` are returned unchanged.
"""

import functools
from typing import Callable, Iterable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

from maxtext.configs import pyconfig
from maxtext.configs.types import OuterMergeMethod
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.diloco.utils.fragment_transfer import TransferFragment
from maxtext.trainers.diloco.utils.fragmenter import FragmentedTreeManipulator

# Per-learner pseudo-gradients: a list of K fragments (tuple layout) or one fragment with a leading K axis (stacked).
_Deltas = list[TransferFragment] | TransferFragment
# Learner-axis reductions of one layout over the entries `keys`: `weighted_sum(coeffs, deltas, keys)` contracts the K
# learners with coefficients of shape (K,); `sq_norms(deltas, keys)` returns each learner's squared L2 norm, (K,).
_WeightedSum = Callable[[jax.Array, _Deltas, Sequence[str]], TransferFragment]
_SqNorms = Callable[[_Deltas, Sequence[str]], jax.Array]


class MergePlan(NamedTuple):
  """How one fragment is merged: `method`, except for `arithmetic_keys`, which always use the arithmetic mean.

  Hashable: it is a static argument of the jitted step.
  """

  method: OuterMergeMethod
  arithmetic_keys: frozenset[str] = frozenset()


def resolve_merge_plan(
    config: pyconfig.HyperParameters, manipulator: FragmentedTreeManipulator, fragment_keys: Iterable[str]
) -> MergePlan:
  """Merge plan of the fragment whose transfer-fragment keys are `fragment_keys`.

  With `diloco_outer_merge_embeddings_arithmetic`, the keys that hold non-scanned parameters (every key of fragment 0,
  and the bucketized slices of e.g. the embedding table in the layer fragments) use the arithmetic mean: their
  pseudo-gradients are not nearly orthogonal across learners, which RDA assumes. Plans are canonical, so fragments
  merged the same way share one executable: a fragment with no RDA key gets a plain arithmetic-mean plan.
  """
  method = config.diloco_outer_merge_method
  if method is OuterMergeMethod.ARITHMETIC_MEAN or not config.diloco_outer_merge_embeddings_arithmetic:
    return MergePlan(method)
  keys = frozenset(fragment_keys)
  arithmetic_keys = frozenset(key for key in keys if manipulator.is_non_scanned_key(key))
  if arithmetic_keys == keys:
    return MergePlan(OuterMergeMethod.ARITHMETIC_MEAN)
  return MergePlan(method, arithmetic_keys)


def weighted_nesterov_outer_step(
    outer: TransferFragment,
    trace: TransferFragment,
    learner_fragments: Sequence[TransferFragment],
    weights: ArrayLike,
    *,
    learning_rate: float,
    momentum: float,
    plan: MergePlan,
) -> tuple[TransferFragment, TransferFragment]:
  """One weighted outer Nesterov step on K learner fragments held by a single-slice syncer.

  Args:
    outer: Outer parameters of the fragment.
    trace: Momentum trace of the fragment. It is donated: use the returned trace afterwards.
    learner_fragments: The K learners' values of the fragment, on the same devices as `outer`. Slots with a
      non-positive weight are ignored whatever they hold.
    weights: Merge weights of shape (K,), normalized inside the step. Copied to the host as float32.
    learning_rate: Outer learning rate.
    momentum: Outer Nesterov momentum.
    plan: How the weighted pseudo-gradients are merged (see `resolve_merge_plan`).

  Returns:
    `(new_outer, new_trace)`, with the shardings of `outer` and `trace`. `outer` and the learner fragments are not
    donated.

  Raises:
    ValueError: If `learner_fragments` is empty, `weights` does not have shape (K,), a learner fragment's keys or
      leaf shapes differ from `outer`'s, or `plan` names keys that `outer` does not have.
  """
  learner_fragments = tuple(learner_fragments)  # A list and a tuple would be separate jit cache entries.
  weights = _host_weights(weights)
  if not learner_fragments:
    raise ValueError("weighted_nesterov_outer_step needs at least one learner fragment.")
  if weights.shape != (len(learner_fragments),):
    raise ValueError(f"weights must have shape ({len(learner_fragments)},), one per learner; got {weights.shape}.")
  for i, fragment in enumerate(learner_fragments):
    _check_learner_leaves(outer, fragment, (), f"learner_fragments[{i}]")
  _check_plan(outer, plan)
  shardings = fragment_transfer.outer_step_shardings(outer, trace)
  fn = _jit_step(_tuple_step, shardings, float(learning_rate), float(momentum), plan)
  return fn(outer, trace, learner_fragments, weights)


def stacked_weighted_nesterov_outer_step(
    outer: TransferFragment,
    trace: TransferFragment,
    stacked_learners: TransferFragment,
    weights: ArrayLike,
    *,
    learning_rate: float,
    momentum: float,
    plan: MergePlan,
) -> tuple[TransferFragment, TransferFragment]:
  """One weighted outer Nesterov step on K learner fragments stacked along a leading learner axis.

  Args:
    outer: Outer parameters of the fragment, normally replicated over "diloco" so every syncer cell holds them.
    trace: Momentum trace of the fragment. It is donated: use the returned trace afterwards.
    stacked_learners: The learners' values of the fragment; each leaf has shape `(K, *outer leaf shape)`, with the
      learner axis normally sharded over "diloco". Slots with a non-positive weight are ignored whatever they hold.
    weights: Merge weights of shape (K,), normalized inside the step. Copied to the host as float32.
    learning_rate: Outer learning rate.
    momentum: Outer Nesterov momentum.
    plan: How the weighted pseudo-gradients are merged (see `resolve_merge_plan`).

  Returns:
    `(new_outer, new_trace)`, with the shardings of `outer` and `trace`. `outer` and `stacked_learners` are not
    donated.

  Raises:
    ValueError: If `weights` is not of shape (K,) with K >= 1, `stacked_learners`' keys or leaf shapes differ from
      `(K, *outer leaf shape)`, or `plan` names keys that `outer` does not have.
  """
  weights = _host_weights(weights)
  if weights.ndim != 1 or not weights.shape[0]:
    raise ValueError(f"stacked_weighted_nesterov_outer_step needs weights of shape (K,), K >= 1; got {weights.shape}.")
  _check_learner_leaves(outer, stacked_learners, weights.shape, "stacked_learners")
  _check_plan(outer, plan)
  shardings = fragment_transfer.outer_step_shardings(outer, trace)
  fn = _jit_step(_stacked_step, shardings, float(learning_rate), float(momentum), plan)
  return fn(outer, trace, stacked_learners, weights)


def _host_weights(weights: ArrayLike) -> np.ndarray:
  # One input signature whatever the caller passes (ints, float64, a device array): weights are small host-side
  # policy outputs, so the copy is negligible and a new quorum never recompiles.
  return np.asarray(weights, dtype=np.float32)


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


def _check_plan(outer: TransferFragment, plan: MergePlan) -> None:
  unknown = plan.arithmetic_keys - set(outer)
  if unknown:
    raise ValueError(f"The merge plan names keys {sorted(unknown)} that are not in this fragment.")


@functools.lru_cache(maxsize=None)
def _jit_step(
    step: Callable[..., tuple[TransferFragment, TransferFragment]],
    shardings: fragment_transfer.OuterStepShardings,
    learning_rate: float,
    momentum: float,
    plan: MergePlan,
):
  """Jits a weighted step body once per layout, output shardings, hyperparameters and merge plan.

  `weights` stays a traced argument rather than a static one, so every quorum of the same arity (different weights,
  zeros for missing learners) reuses one executable.
  """
  return fragment_transfer.jit_outer_step(
      functools.partial(step, learning_rate=learning_rate, momentum=momentum, plan=plan), shardings
  )


def _tuple_step(
    outer: TransferFragment,
    trace: TransferFragment,
    learner_fragments: tuple[TransferFragment, ...],
    weights: jax.Array,
    *,
    learning_rate: float,
    momentum: float,
    plan: MergePlan,
) -> tuple[TransferFragment, TransferFragment]:
  """Traced body of `weighted_nesterov_outer_step`."""
  active = weights > 0.0
  # `where`, not a multiplication by the zero weight: 0 * NaN is NaN, and a missing learner's slot may hold anything.
  deltas = [
      {
          key: jnp.where(active[i], value.astype(jnp.float32) - fragment[key].astype(jnp.float32), 0.0)
          for key, value in outer.items()
      }
      for i, fragment in enumerate(learner_fragments)
  ]
  pseudo_grad, total = _merge(deltas, list(outer), weights, plan, _tuple_weighted_sum, _tuple_sq_norms)
  return _update(outer, trace, pseudo_grad, total > 0.0, learning_rate=learning_rate, momentum=momentum)


def _stacked_step(
    outer: TransferFragment,
    trace: TransferFragment,
    stacked_learners: TransferFragment,
    weights: jax.Array,
    *,
    learning_rate: float,
    momentum: float,
    plan: MergePlan,
) -> tuple[TransferFragment, TransferFragment]:
  """Traced body of `stacked_weighted_nesterov_outer_step`."""
  active = weights > 0.0
  deltas = {}
  for key, value in outer.items():
    # As in `_tuple_step`, mask rather than multiply so a missing learner's slot cannot leak NaN or Inf.
    deltas[key] = jnp.where(
        _along_learner_axis(active, value.ndim + 1),
        value.astype(jnp.float32)[None] - stacked_learners[key].astype(jnp.float32),
        0.0,
    )
  pseudo_grad, total = _merge(deltas, list(outer), weights, plan, _stacked_weighted_sum, _stacked_sq_norms)
  return _update(outer, trace, pseudo_grad, total > 0.0, learning_rate=learning_rate, momentum=momentum)


def _merge(
    deltas: _Deltas,
    keys: list[str],
    weights: jax.Array,
    plan: MergePlan,
    weighted_sum: _WeightedSum,
    sq_norms: _SqNorms,
) -> tuple[TransferFragment, jax.Array]:
  """Float32 merged pseudo-gradient of per-learner `deltas` that are already zero in slots with `weights <= 0`.

  Also returns the total positive weight. The step tests `total > 0` for "some learner takes part" rather than
  `jnp.any(weights > 0)`: XLA reduces this sum in the same cross-cell all-reduce as the merged shards, whereas an OR
  reduction cannot share it and would add a second all-reduce (a second round trip) to every stacked step.
  """
  weights = jnp.where(weights > 0.0, weights, 0.0)
  total = jnp.sum(weights)
  # With no positive weight every delta is zero; dividing by 1 keeps the merge finite (the step then keeps its input).
  safe_total = jnp.where(total > 0.0, total, 1.0)
  if plan.method is OuterMergeMethod.ARITHMETIC_MEAN:
    mean_keys, rda_keys = keys, []
  else:
    mean_keys = [key for key in keys if key in plan.arithmetic_keys]
    rda_keys = [key for key in keys if key not in plan.arithmetic_keys]
  # Sum first and divide once, entry by entry: with uniform weights these are the operations of `nesterov_outer_step`
  # (equal bit for bit when K is a power of two; otherwise XLA may turn its `/ K` into a multiplication).
  merged = {key: value / safe_total for key, value in weighted_sum(weights, deltas, mean_keys).items()}
  if rda_keys:
    norms = jnp.sqrt(sq_norms(deltas, rda_keys))
    mean_norm = jnp.sum(weights * norms) / safe_total
    has_direction = norms > 0.0
    # Unnormalized weights: the direction is rescaled to `mean_norm` below, so it does not depend on `total`, and
    # XLA reduces it, `total` and the magnitude sum in one cross-cell all-reduce instead of waiting for `total` first.
    coeffs = jnp.where(has_direction, weights / jnp.where(has_direction, norms, 1.0), 0.0)
    direction = weighted_sum(coeffs, deltas, rda_keys)
    direction_norm = jnp.sqrt(sum(jnp.sum(jnp.square(value)) for value in direction.values()))
    scale = jnp.where(direction_norm > 0.0, mean_norm / jnp.where(direction_norm > 0.0, direction_norm, 1.0), 0.0)
    merged.update({key: scale * value for key, value in direction.items()})
  return merged, total


def _update(
    outer: TransferFragment,
    trace: TransferFragment,
    pseudo_grad: TransferFragment,
    has_learner: jax.Array,
    *,
    learning_rate: float,
    momentum: float,
) -> tuple[TransferFragment, TransferFragment]:
  """Nesterov update of `(outer, trace)`, or both unchanged when no learner has a positive weight."""
  new_outer, new_trace = fragment_transfer.nesterov_update(
      outer, trace, pseudo_grad, learning_rate=learning_rate, momentum=momentum
  )

  # A traced select rather than a Python branch, so an empty quorum reuses the executable; it keeps the inputs bit
  # for bit instead of letting the trace decay.
  def select(new: TransferFragment, old: TransferFragment) -> TransferFragment:
    return {key: jnp.where(has_learner, new[key], old[key]) for key in old}

  return select(new_outer, outer), select(new_trace, trace)


def _tuple_weighted_sum(coeffs: jax.Array, deltas: list[TransferFragment], keys: Sequence[str]) -> TransferFragment:
  return {key: sum(coeffs[i] * delta[key] for i, delta in enumerate(deltas)) for key in keys}


def _tuple_sq_norms(deltas: list[TransferFragment], keys: Sequence[str]) -> jax.Array:
  return jnp.stack([sum(jnp.sum(jnp.square(delta[key])) for key in keys) for delta in deltas])


def _along_learner_axis(x: jax.Array, ndim: int) -> jax.Array:
  """Reshapes a (K,) array to broadcast against `ndim`-dimensional stacked leaves."""
  return jnp.reshape(x, (-1,) + (1,) * (ndim - 1))


def _stacked_weighted_sum(coeffs: jax.Array, deltas: TransferFragment, keys: Sequence[str]) -> TransferFragment:
  # An elementwise product and sum rather than a dot: a dot over the learner axis could run at reduced precision.
  return {key: jnp.sum(_along_learner_axis(coeffs, deltas[key].ndim) * deltas[key], axis=0) for key in keys}


def _stacked_sq_norms(deltas: TransferFragment, keys: Sequence[str]) -> jax.Array:
  return sum(jnp.sum(jnp.square(deltas[key]), axis=tuple(range(1, deltas[key].ndim))) for key in keys)
