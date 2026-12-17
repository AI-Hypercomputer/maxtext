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

"""Slice-down classification and thread-local elasticity of one Decoupled DiLoCo learner (arXiv:2604.21428 §3.3).

Threaded DiLoCo runs every learner in one controller process, so neither MaxText's `elastic_utils.elastic_retry` nor
pathwaysutils' `elastic.manager.Manager` fits: on one learner's slice-down they restart the whole run, set the
process-wide `jax_default_device`, stop the profiler trace and close every learner's data iterator
(`elastic_utils.cleanup_iterators`). A `LearnerElasticManager` tracks the slices of one learner only, with the health
probes of `pathwaysutils.elastic.elastic`, and changes nothing outside that learner: its default device applies to the
calling thread alone (`device_scope`), and it never touches the profiler, any iterator or another learner.

A learner's slices are laid out along one axis of its mesh (normally its DCN data-parallel axis). When some go down it
keeps training on others (downsize): its mesh keeps the indices of that axis on the slices it keeps, so the axis and the
learner's batch shrink, which `token_fraction` reports for the token weights. When they return, it grows back (upsize).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
import contextlib
import math
import threading
import time

import jax
from jax.sharding import Mesh, NamedSharding
from jaxtyping import PyTree
import numpy as np
from pathwaysutils.elastic import elastic as pw_elastic

from maxtext.trainers.diloco.decoupled.mailbox import ClockFn, MailboxAborted
from maxtext.trainers.diloco.decoupled.syncer_mesh import reshard_tree_explicit
from maxtext.utils import elastic_utils
from maxtext.utils import max_logging

# Longest a learner waiting for its slices goes without checking whether the run was aborted.
_POLL_SECONDS = 0.1


class RecoveryTimeoutError(TimeoutError):
  """A learner could not recover in time (its slices or a donor did not come back): fatal for the run."""


def is_recoverable_slice_down_error(error: BaseException) -> bool:
  """Whether `error` was raised because a slice went down, so that only the learner that raised it must recover.

  `error` or an error it was raised from (`elastic_utils.exception_chain`: libraries re-raise a slice-down as their own
  type) must be a `JaxRuntimeError` that pathwaysutils attributes to a slice going down, as for `elastic_retry`. Never
  recoverable: a `BaseException` that is not an `Exception` (e.g. `KeyboardInterrupt`), and a chain holding a
  `MailboxAborted` (the whole run is stopping, perhaps because of a slice-down elsewhere, e.g. under the syncer) or a
  `RecoveryTimeoutError` (the learner already failed to recover).

  Errors raised while handling a slice-down without `from` count as raised from it: run a learner's recovery outside
  the `except` clause that caught the slice-down, so that the recovery's own failures are not mistaken for it.
  """
  if not isinstance(error, Exception):
    return False
  if any(isinstance(e, (MailboxAborted, RecoveryTimeoutError)) for e in elastic_utils.exception_chain(error)):
    return False
  return elastic_utils.is_or_has_slice_down_cause(error)


def shardings_on_mesh(tree: PyTree, mesh: Mesh) -> PyTree:
  """The NamedShardings of `tree` (arrays or NamedShardings) with the same specs and memory kinds on `mesh`.

  E.g. a learner's train state shardings on its mesh after a resize, whose axes keep their names: the target of a
  peer recovery or of moving the learner's own state onto the resized mesh.

  Raises:
    ValueError: If a leaf has no NamedSharding.
  """

  def on_mesh(leaf) -> NamedSharding:
    sharding = leaf if isinstance(leaf, NamedSharding) else leaf.sharding
    if not isinstance(sharding, NamedSharding):
      raise ValueError(f"Only NamedShardings can be moved to another mesh, got {sharding!r}.")
    return NamedSharding(mesh, sharding.spec, memory_kind=sharding.memory_kind)

  return jax.tree.map(on_mesh, tree)


def move_to_resized_mesh(tree: PyTree, mesh: Mesh, *, use_pathways: bool) -> PyTree | None:
  """`tree` (arrays with NamedShardings on one mesh) with the same specs on `mesh`, a resize of their mesh, if it can.

  Onto a mesh holding every device of the tree's (an upsize), the leaves are resharded. Onto a submesh (a downsize),
  the devices left out may be lost, so they are never read: each leaf is assembled, without a copy, from the shards its
  kept devices already hold. That needs every kept device to hold the shard it holds on `mesh` (true of leaves
  replicated over the shrunk axis, not of leaves sharded over it) and those shards to be live: else None.

  Args:
    tree: E.g. a learner's train state at a step boundary, or its parameter snapshots on its host devices.
    mesh: The resized mesh, with the axis names of the tree's.
    use_pathways: Reshard with Cloud Pathways (see `syncer_mesh.reshard_tree_explicit`).

  Raises:
    ValueError: If a leaf has no NamedSharding.
  """
  leaves, treedef = jax.tree.flatten(tree)
  targets = jax.tree.leaves(shardings_on_mesh(leaves, mesh))
  kept = set(mesh.devices.flat)
  if all(leaf.sharding.device_set <= kept for leaf in leaves):
    return reshard_tree_explicit(tree, jax.tree.unflatten(treedef, targets), use_pathways=use_pathways)
  moved = []
  for leaf, target in zip(leaves, targets):
    if leaf.is_deleted():  # E.g. donated to a step that failed.
      return None
    held = leaf.sharding.addressable_devices_indices_map(leaf.shape)
    needed = target.addressable_devices_indices_map(leaf.shape)
    if any(held.get(device) != index for device, index in needed.items()):
      return None
    shards = {shard.device: shard.data for shard in leaf.addressable_shards}
    moved.append(jax.make_array_from_single_device_arrays(leaf.shape, target, [shards[d] for d in needed]))
  try:
    jax.block_until_ready(moved)
  except jax.errors.JaxRuntimeError as e:  # The shards came out of a computation that failed with the lost devices.
    if not is_recoverable_slice_down_error(e):
      raise
    return None
  return jax.tree.unflatten(treedef, moved)


class LearnerElasticManager:
  """The slices one learner trains on, and its mesh over them, for that learner's thread.

  Thread-safe: the learner's thread resizes it (`wait_for_slices`) and admits recoveries, and any thread may probe for
  returned slices (`probe_inactive_slices`, e.g. a background task checked at step boundaries) or read the mesh.

  Args:
    learner_id: The learner, for messages.
    mesh: The learner's mesh over all of its slices.
    slice_to_devices: The learner's devices by slice index, e.g. `pathwaysutils.elastic.elastic.get_slice_to_devices`
      of `mesh`'s devices on TPU (CPU devices have no slice index). They must be exactly `mesh`'s devices.
    slice_axis: The mesh axis the slices are laid out along: every index of it must be on one slice.
    allowed_slice_counts: How many slices the learner may train on, e.g. the counts whose share of `slice_axis` divides
      its batch and every state dimension sharded over that axis. The smallest is the fewest it waits for.
    max_recoveries: Most recoveries `admit_recovery` admits, e.g. `elastic_max_retries`.
    poll_interval_seconds: Time between two health checks while waiting for slices, per `clock_fn`.
    clock_fn: Measures waits.

  Raises:
    ValueError: If the arguments are inconsistent, e.g. a device is in two slices or none, a slice has no device, an
      index of `slice_axis` spans two slices, or an allowed count is not in [1, number of slices].
  """

  def __init__(
      self,
      learner_id: int,
      mesh: Mesh,
      slice_to_devices: Mapping[int, Sequence[jax.Device]],
      slice_axis: str,
      *,
      allowed_slice_counts: Collection[int],
      max_recoveries: int,
      poll_interval_seconds: float,
      clock_fn: ClockFn = time.monotonic,
  ):
    if slice_axis not in mesh.axis_names:
      raise ValueError(f"slice_axis {slice_axis!r} is not an axis of learner {learner_id}'s mesh {mesh.axis_names}.")
    if not allowed_slice_counts or not all(1 <= n <= len(slice_to_devices) for n in allowed_slice_counts):
      raise ValueError(
          f"allowed_slice_counts must be counts in [1, {len(slice_to_devices)}] (the learner's slices), got"
          f" {sorted(allowed_slice_counts)}."
      )
    if max_recoveries < 0:
      raise ValueError(f"max_recoveries must be >= 0, got {max_recoveries}.")
    if not (math.isfinite(poll_interval_seconds) and poll_interval_seconds >= 0):
      raise ValueError(f"poll_interval_seconds must be finite and >= 0, got {poll_interval_seconds}.")
    owner = {}
    for slice_index, devices in slice_to_devices.items():
      if not devices:
        raise ValueError(f"Slice {slice_index} of learner {learner_id} has no devices.")
      for device in devices:
        if device in owner:
          raise ValueError(f"{device} is in slices {owner[device]} and {slice_index}.")
        owner[device] = slice_index
    if set(owner) != set(mesh.devices.flat):
      raise ValueError(f"slice_to_devices must hold exactly learner {learner_id}'s mesh devices.")
    self._axis_index = mesh.axis_names.index(slice_axis)
    slice_of_index = []
    for index in range(mesh.shape[slice_axis]):
      slices = {owner[d] for d in np.take(mesh.devices, index, axis=self._axis_index).flat}
      if len(slices) != 1:
        raise ValueError(f"Index {index} of axis {slice_axis!r} spans slices {sorted(slices)}; it must be on one slice.")
      slice_of_index.append(slices.pop())
    self._learner_id = learner_id
    self._full_mesh = mesh
    self._slice_to_devices = dict(slice_to_devices)
    self._slice_of_index = tuple(slice_of_index)
    self._allowed_slice_counts = frozenset(allowed_slice_counts)
    self._max_recoveries = max_recoveries
    self._poll_interval_seconds = poll_interval_seconds
    self._clock_fn = clock_fn
    self._lock = threading.Lock()  # Guards the fields below; `_active`, `_mesh` and `_token_fraction` change together.
    self._active = frozenset(slice_to_devices)
    self._mesh = mesh
    self._token_fraction = 1.0
    self._recoveries = 0

  @property
  def total_slices(self) -> int:
    return len(self._slice_to_devices)

  @property
  def allowed_slice_counts(self) -> frozenset[int]:
    return self._allowed_slice_counts

  @property
  def active_slices(self) -> frozenset[int]:
    """The slices the learner trains on."""
    with self._lock:
      return self._active

  @property
  def token_fraction(self) -> float:
    """The share of `slice_axis` the learner trains on, hence of its full batch per step."""
    with self._lock:
      return self._token_fraction

  @property
  def mesh(self) -> Mesh:
    """The learner's mesh over its active slices: `slice_axis` shrunk to their indices, the other axes unchanged."""
    with self._lock:
      return self._mesh

  @property
  def default_device(self) -> jax.Device:
    return self.mesh.devices.flat[0]

  @contextlib.contextmanager
  def device_scope(self) -> Iterator[None]:
    """Makes a device of an active slice the default device of the calling thread only, for eager ops.

    `jax.default_device` is thread-local: the process-wide `jax_default_device`, which the other learners and
    background threads (e.g. Orbax, logging) fall back on, is never changed, and threads this one starts do not
    inherit the scope. The default device is part of the jit cache key, so jit and call the learner's functions inside
    the scope (enter it around the whole train loop, and again after each resize): calls outside it compile again.
    """
    with jax.default_device(self.default_device):
      yield

  def admit_recovery(self, error: BaseException) -> bool:
    """Whether the learner recovers from `error` rather than stopping the run; counts the recoveries it admits.

    True only for a recoverable slice-down (`is_recoverable_slice_down_error`) within the first `max_recoveries`, so
    that an error that comes back every time (e.g. a deterministic INTERNAL error, which pathwaysutils counts as a
    slice-down) eventually stops the run instead of looping through recoveries.
    """
    if not is_recoverable_slice_down_error(error):
      return False
    with self._lock:
      admitted = self._recoveries < self._max_recoveries
      if admitted:
        self._recoveries += 1
    if not admitted:
      max_logging.log(
          f"Learner {self._learner_id} used up its {self._max_recoveries} recoveries; {type(error).__name__} stops the"
          " run."
      )
    return admitted

  def probe_inactive_slices(self) -> frozenset[int]:
    """Health-checks the learner's inactive slices only and returns those that are back; the mesh is unchanged.

    Blocks the calling thread for the check. `wait_for_slices` upsizes once they make a larger allowed count.
    """
    with self._lock:
      inactive = {s: self._slice_to_devices[s] for s in self._slice_to_devices if s not in self._active}
    if not inactive:
      return frozenset()
    return frozenset(pw_elastic.get_active_slice_indices(inactive))

  def wait_for_slices(
      self,
      *,
      timeout: float | None,
      raise_if_aborted: Callable[[], None],
      slice_counts: Collection[int] | None = None,
  ) -> frozenset[int]:
    """Blocks until the smallest allowed count of the learner's slices is healthy, then trains on the most it may.

    Call it after a slice-down error of this learner (downsize), or once `probe_inactive_slices` found returned slices
    (upsize). Only this learner's slices are checked, and only the calling thread waits. Of the healthy slices it keeps
    the largest allowed count, preferring those it already trains on (on an upsize they hold its state), then mesh
    order.

    Args:
      timeout: Longest wait in seconds, per `clock_fn`; None waits however long it takes.
      raise_if_aborted: Raises once the run stops (e.g. the channel's `raise_if_aborted`); called at least every
        `_POLL_SECONDS` while waiting.
      slice_counts: The counts of slices it may train on this time, in place of `allowed_slice_counts` (None).

    Returns:
      The new active slices; `mesh` and `token_fraction` follow them.

    Raises:
      RecoveryTimeoutError: If too few slices were healthy at the last check before the timeout.
    """
    if timeout is not None and not (math.isfinite(timeout) and timeout >= 0):
      raise ValueError(f"timeout must be None (wait forever) or a finite number >= 0, got {timeout!r}.")
    counts = self._allowed_slice_counts if slice_counts is None else frozenset(slice_counts)
    if not counts or not all(1 <= n <= len(self._slice_to_devices) for n in counts):
      raise ValueError(f"slice_counts must be counts in [1, {len(self._slice_to_devices)}], got {sorted(counts)}.")
    deadline = None if timeout is None else self._clock_fn() + timeout
    while True:
      raise_if_aborted()
      check_started = self._clock_fn()
      healthy = frozenset(pw_elastic.get_active_slice_indices(self._slice_to_devices))
      fitting = [n for n in counts if n <= len(healthy)]
      if fitting:
        with self._lock:
          active = self._active
        ranked = sorted(healthy, key=lambda s: (s not in active, self._slice_of_index.index(s)))
        return self._adopt(frozenset(ranked[: max(fitting)]))
      if deadline is not None and self._clock_fn() >= deadline:
        raise RecoveryTimeoutError(
            f"Learner {self._learner_id} has {len(healthy)} healthy slices {sorted(healthy)} after {timeout} s; it"
            f" needs {min(counts)}."
        )
      wake_at = check_started + self._poll_interval_seconds
      if deadline is not None:
        wake_at = min(wake_at, deadline)
      while (remaining := wake_at - self._clock_fn()) > 0:
        time.sleep(min(remaining, _POLL_SECONDS))
        raise_if_aborted()

  def _adopt(self, active: frozenset[int]) -> frozenset[int]:
    keep = [index for index, s in enumerate(self._slice_of_index) if s in active]
    devices = np.take(self._full_mesh.devices, keep, axis=self._axis_index)
    mesh = Mesh(devices, self._full_mesh.axis_names, axis_types=self._full_mesh.axis_types)
    with self._lock:
      self._active, self._mesh, self._token_fraction = active, mesh, len(keep) / len(self._slice_of_index)
    return active
