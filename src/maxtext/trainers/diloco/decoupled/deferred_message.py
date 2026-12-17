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

"""Push- and pull-based fragment messages from Decoupled DiLoCo learners to the outer syncer.

A lockstep (streaming DiLoCo) learner knows which fragment the syncer merges at each sync step, so it extracts that
fragment after its train step and moves it to the syncer eagerly (`EndpointMode.PUSH`, payload `MaterializedMessage`).
A decoupled learner cannot know which fragment the syncer will merge when it next consumes the learner's update, and
pushing all P fragments would multiply transfer bytes and syncer memory by P. In `EndpointMode.PULL` the learner
instead copies its whole parameter tree to host memory after every sync-eligible step and posts a `DeferredMessage`
handle; the syncer later extracts and transfers only the one fragment it merges (1/P of the bytes), and mailbox
eviction (`Releasable.release`) frees snapshots that were never pulled.

The copy is what makes pulling possible at all: the train step donates the parameter buffers, so the arrays a learner
holds after step t are deleted (and overwritten in place) by step t + 1. A snapshot must therefore be a separate buffer,
dispatched before the next donating step, which then starts only once the copy has read the buffers.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import enum
import threading
from typing import Any, Callable, NamedTuple, Protocol

import jax
from jax.sharding import Mesh, NamedSharding

from maxtext.trainers.diloco.utils.fragment_transfer import FragmentTransfer, TransferFragment, TransferLayout
from maxtext.trainers.diloco.utils.fragment_transfer import move_fragment
from maxtext.trainers.diloco.utils.fragmenter import FragmentedTreeManipulator

# A learner's parameter PyTree (e.g. an `nnx.State` of `nnx.Param`s) whose leaves carry NamedShardings.
ParamsTree = Any
# Scalar metrics of the step a message was sent after (e.g. {"learning/loss": ...}), as the train step returned them.
StepMetrics = Mapping[str, jax.Array]


class EndpointMode(enum.Enum):
  """How a learner hands its parameters to the outer syncer."""

  PUSH = "push"  # Extract the scheduled fragment after the train step and move it eagerly (lockstep schedules).
  PULL = "pull"  # Stage the whole tree to host memory; the syncer pulls only the fragment it merges.


class SnapshotReleasedError(RuntimeError):
  """Raised when pulling from a message that was already released (evicted, superseded or reset)."""


class FragmentMessage(Protocol):
  """Payload of a learner -> syncer envelope, in either endpoint mode. Also a mailbox `Releasable`.

  `materialize` returns buffers that stay valid after the message is released. By default (`owned=True`) they are new
  buffers the caller owns and may donate; with `owned=False` they may be the message's own buffers when those already
  are on `target_mesh`, which saves a copy, and the caller must not donate the result. It raises
  `SnapshotReleasedError` once the message was released.

  `metrics` are the sender's metrics of that step (None: none reported), still on its devices, so that sending never
  waits for the step to finish; a reader waits for them off the critical path (e.g. the syncer's telemetry thread).
  """

  metrics: StepMetrics | None

  def materialize(self, fragment_id: int, target_mesh: Mesh, owned: bool = True) -> TransferFragment:
    ...

  def release(self) -> None:
    ...


class HostSnapshotStore:
  """A PULL learner's bounded set of parameter snapshots on host devices, and the extraction that pulls from them.

  The learner thread calls `stage` after each sync-eligible train step and posts the returned `DeferredMessage` in its
  `to_syncer` mailbox. The syncer thread calls `DeferredMessage.materialize`; mailbox eviction calls
  `DeferredMessage.release`, from the syncer thread or a learner thread. All methods are thread-safe.

  Snapshots are copied with the learner's PartitionSpecs onto `host_mesh`, which has the learner mesh's axis names and
  shape, and fragments are extracted there with a `FragmentTransfer` pinned to the host layout (one executable for
  fragment 0 and one for the layer fragments, compiled once). Their 1-D order is therefore the learner's wire order, so
  the syncer can combine them with other learners' fragments, and the learner can `apply` the result.

  Args:
    transfer: The learner's `FragmentTransfer`; its fragmenter and wire layout are reused.
    params: The learner's parameters (concrete, or abstract with concrete NamedShardings); only their structure,
      shapes, dtypes and shardings are read.
    host_mesh: CPU devices to stage on, normally `colocated_python.colocated_cpu_devices(learner_mesh)`. If they
      overlap the learner's devices (e.g. on a CPU-only backend, where `colocated_cpu_devices` returns its input),
      snapshots are still separate buffers.
    max_snapshots: Most snapshots that may be live (staged, and not yet released by their mailbox) at once; each
      holds a full copy of the parameters in host memory. The caller's overlap throttle and syncer eviction must keep
      the live count within this bound: `stage` raises rather than exceed it.

  Raises:
    ValueError: If `max_snapshots < 1`, `host_mesh` has a non-CPU device or not the axis names and shape of the learner
      mesh (so fragments extracted on it would not match the learner's layout), or a leaf of `params` has no
      NamedSharding.
  """

  def __init__(self, transfer: FragmentTransfer, params: ParamsTree, host_mesh: Mesh, max_snapshots: int):
    if max_snapshots < 1:
      raise ValueError(f"max_snapshots must be >= 1, got {max_snapshots}.")
    self._treedef = jax.tree.structure(params)
    self._layout = _host_layout(transfer.manipulator, transfer.wire_layout, params, host_mesh)
    self._max_snapshots = max_snapshots
    self._lock = threading.Lock()  # Guards the fields below and `_layout`'s changes with them.
    # Live snapshots on the host mesh, keyed by their message (compared by identity).
    self._snapshots: dict[DeferredMessage, ParamsTree] = {}
    self._num_copying = 0  # Slots reserved by `stage` calls whose copy is being dispatched.

  @property
  def _host_mesh(self) -> Mesh:
    return self._layout.mesh

  def relocate(self, params: ParamsTree, host_mesh: Mesh, move: Callable[[ParamsTree, Mesh], ParamsTree | None]) -> bool:
    """Stages on `host_mesh` from now on, for a learner resized onto `params`' mesh; moves its live snapshots there.

    Called by the learner thread between two of its train steps (never during `stage`). `move` copies a tree onto a
    mesh. Messages staged before keep materializing, from their snapshots on `host_mesh`, in the learner's unchanged
    wire layout. Snapshots released meanwhile stay released.

    Returns:
      False, with nothing moved, if `move` returns None for a snapshot (e.g. one that only a lost host held).

    Raises:
      ValueError: As for the constructor.
    """
    layout = _host_layout(self._layout.transfer.manipulator, self._layout.transfer.wire_layout, params, host_mesh)
    with self._lock:
      live = dict(self._snapshots)
    moved = {message: move(snapshot, host_mesh) for message, snapshot in live.items()}
    if any(snapshot is None for snapshot in moved.values()):
      return False
    with self._lock:
      self._snapshots = {message: moved[message] for message in self._snapshots if message in moved}
      self._layout = layout
    return True

  @property
  def size(self) -> int:
    """Number of live (staged and not yet released) snapshots."""
    with self._lock:
      return len(self._snapshots)

  def stage(self, local_step: int, params: ParamsTree, metrics: StepMetrics | None = None) -> DeferredMessage:
    """Copies `params` to the host devices and returns the handle to post for `local_step`, carrying `metrics`.

    Call it after the train step that completed `local_step` and before the next train step, which donates (and
    overwrites in place) the buffers of `params`. The copy is dispatched asynchronously, so `stage` itself returns
    without waiting; but the runtime orders the copy's reads of `params` before any later computation that donates
    them, so the next donating train step starts only once the copy has read its inputs and is delayed by the copy.

    Raises:
      ValueError: If `params` does not have the tree structure the store was built for.
      RuntimeError: If `max_snapshots` snapshots are already live. The caller's overlap throttle then let the learner
        run too far ahead of the syncer, or evicted messages were not released. Dropping an older snapshot instead
        would make the syncer fail later, when it pulls from a message still in the mailbox.
    """
    leaves, treedef = jax.tree.flatten(params)
    if treedef != self._treedef:
      raise ValueError(f"params has tree structure {treedef}; this HostSnapshotStore was built for {self._treedef}.")
    with self._lock:  # Reserve the slot first, so a full store does not pay for (and pin) one more full copy.
      host_shardings = self._layout.shardings
      if len(self._snapshots) + self._num_copying >= self._max_snapshots:
        live_steps = sorted(m.local_step for m in self._snapshots)
        raise RuntimeError(
            f"Cannot stage local step {local_step}: max_snapshots={self._max_snapshots} snapshots are already live"
            f" (local steps {live_steps}). The learner ran past its overlap bound, or evicted messages were not"
            " released."
        )
      self._num_copying += 1
    try:
      # `may_alias=False` forces a copy: with host devices equal to the learner's (and the same sharding), `device_put`
      # would otherwise return `params` itself, and the next train step's donation would delete the "snapshot".
      host_leaves = jax.device_put(leaves, host_shardings, may_alias=False)
    except BaseException:
      with self._lock:
        self._num_copying -= 1
      raise
    message = DeferredMessage(local_step, self, metrics)
    with self._lock:
      self._num_copying -= 1
      self._snapshots[message] = jax.tree.unflatten(treedef, host_leaves)
    return message

  def materialize(self, message: DeferredMessage, fragment_id: int, target_mesh: Mesh) -> TransferFragment:
    """Extracts fragment `fragment_id` of a live snapshot on the host devices and copies only it onto `target_mesh`.

    The result is new buffers that do not depend on the snapshot: it stays valid after the snapshot is released (e.g.
    for logging an in-flight update), and donating it does not affect the snapshot. A call that finds the snapshot
    live completes even if the snapshot is released meanwhile. Works under any `jax.set_mesh` context of the caller.

    Raises:
      SnapshotReleasedError: If the snapshot was already released.
      ValueError: If `fragment_id` is out of range.
    """
    with self._lock:
      host_params, layout = self._snapshots.get(message), self._layout
    if host_params is None:
      raise SnapshotReleasedError(
          f"Cannot materialize fragment {fragment_id} of local step {message.local_step}: its snapshot was released"
          " (evicted below the mailbox watermark, superseded, or dropped by a participant reset) before it was pulled."
      )
    # The extraction jit runs on the host mesh, and jit rejects a different context mesh (e.g. a learner thread's
    # `on_mesh()` or the syncer's mesh): enter the host mesh for it alone. The cross-mesh move needs no context.
    with jax.set_mesh(layout.mesh):
      fragment = layout.transfer.extract(host_params, fragment_id)
    return move_fragment(fragment, target_mesh)

  def release(self, message: DeferredMessage) -> None:
    """Drops a snapshot so its host memory is freed once no `materialize` call still uses it.

    Never raises for an already-released snapshot: the mailbox releases evicted payloads in bulk, and a participant
    reset may race the syncer's own eviction.
    """
    with self._lock:
      self._snapshots.pop(message, None)


class _HostLayout(NamedTuple):
  """Where a `HostSnapshotStore` stages snapshots, with what shardings, and the transfer it extracts them with."""

  mesh: Mesh
  shardings: list[NamedSharding]
  transfer: FragmentTransfer


def _host_layout(
    manipulator: FragmentedTreeManipulator, wire: TransferLayout, params: ParamsTree, host_mesh: Mesh
) -> _HostLayout:
  """The layout of a learner's `params` on `host_mesh`, with a transfer there that extracts in the `wire` order."""
  # `device_kind`, as `colocated_cpu_devices` uses: `Device.platform` names the client's platform, which for CPU
  # devices of a single-controller accelerator client (e.g. Pathways) is the accelerator's.
  accelerators = sorted({d.device_kind for d in host_mesh.devices.flat} - {"cpu"})
  if accelerators:
    raise ValueError(f"host_mesh must hold only CPU devices, so snapshots stay out of HBM; found {accelerators}.")
  keyed, treedef = jax.tree_util.tree_flatten_with_path(params)
  for path, leaf in keyed:
    if not isinstance(leaf.sharding, NamedSharding):
      raise ValueError(f"Every parameter needs a NamedSharding; {jax.tree_util.keystr(path)} has {leaf.sharding!r}.")
  learner_mesh = keyed[0][1].sharding.mesh
  if host_mesh.shape != learner_mesh.shape:
    raise ValueError(
        f"host_mesh must have the learner mesh's axis names and shape {dict(learner_mesh.shape)}, got"
        f" {dict(host_mesh.shape)}."
    )
  shardings = [NamedSharding(host_mesh, leaf.sharding.spec) for _, leaf in keyed]
  abstract = [jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s) for (_, x), s in zip(keyed, shardings)]
  host_transfer = FragmentTransfer(manipulator, jax.tree.unflatten(treedef, abstract), wire=wire)
  return _HostLayout(host_mesh, shardings, host_transfer)


@dataclasses.dataclass(frozen=True, eq=False)  # eq=False: hashed by identity, so it can key its store's snapshots.
class DeferredMessage:
  """`EndpointMode.PULL` payload: a handle to one staged snapshot, carrying no tensor bytes until it is pulled.

  Post each message in exactly one envelope: whichever mailbox drops an envelope releases its snapshot.
  """

  local_step: int
  store: HostSnapshotStore = dataclasses.field(repr=False)
  metrics: StepMetrics | None = dataclasses.field(default=None, repr=False)  # See `FragmentMessage`.

  def materialize(self, fragment_id: int, target_mesh: Mesh, owned: bool = True) -> TransferFragment:
    """Pulls only fragment `fragment_id` of the snapshot onto `target_mesh` (see `HostSnapshotStore.materialize`).

    `owned` is accepted for the `FragmentMessage` surface: the extracted fragment is always new buffers.
    """
    del owned
    return self.store.materialize(self, fragment_id, target_mesh)

  def release(self) -> None:
    """Frees the snapshot; called by the mailbox when it drops this message. Idempotent."""
    self.store.release(self)


class MaterializedMessage:
  """A fragment that already left its learner: `EndpointMode.PUSH` payloads and replayed in-flight updates.

  Gives the syncer the same `materialize`/`release` surface as `DeferredMessage`, so it consumes envelopes the same way
  in both endpoint modes and after a restore re-injects logged fragments.
  """

  def __init__(self, fragment_id: int, fragment: TransferFragment, metrics: StepMetrics | None = None):
    self.fragment_id = fragment_id
    self.metrics = metrics  # See `FragmentMessage`; None for a replayed update.
    self._fragment: TransferFragment | None = fragment

  def materialize(self, fragment_id: int, target_mesh: Mesh, owned: bool = True) -> TransferFragment:
    """The fragment on `target_mesh` (see `FragmentMessage`).

    Args:
      fragment_id: The fragment the caller expects this message to carry.
      target_mesh: Where the result lives.
      owned: True: new buffers the caller owns. False: the message's own buffers if they already are on
        `target_mesh` (a copy otherwise); the caller must not donate the result.

    Raises:
      ValueError: If `fragment_id` is not the fragment this message carries.
      SnapshotReleasedError: If the message was already released.
    """
    if fragment_id != self.fragment_id:
      raise ValueError(f"This message carries fragment {self.fragment_id}, not fragment {fragment_id}.")
    fragment = self._fragment  # Read once: `release` may run concurrently on another thread.
    if fragment is None:
      raise SnapshotReleasedError(
          f"Cannot materialize fragment {fragment_id}: the message was released before it was pulled."
      )
    # Owned results never alias: a caller donating the message's buffers (e.g. `concatenate_by_mesh_axis`) would leave
    # this message unable to materialize again.
    shardings = {key: NamedSharding(target_mesh, value.sharding.spec) for key, value in fragment.items()}
    return jax.device_put(fragment, shardings, may_alias=not owned)

  def release(self) -> None:
    """Drops this message's reference to the fragment. Idempotent."""
    self._fragment = None
