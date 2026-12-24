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

"""Unit tests for the DecoupledTransport protocol and custom transport conformance."""

from collections.abc import Collection
import inspect
import threading
import time
import types
from typing import Any

from absl.testing import absltest
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.threaded_transport import (
    ThreadedTransport,
    TransportAborted,
    UnavailableError,
)
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.diloco.utils import transport_protocol
from maxtext.trainers.diloco.utils.minimum_ready_policy import (
    MinimumReadyPolicy,
    QuorumConfig,
)
from maxtext.trainers.diloco.utils.transport_protocol import (
    DecoupledTransport,
    LearnerMailbox,
    MessageKey,
)

pytestmark = [pytest.mark.tpu_only]


class _RpcStyleMailbox:
  """Lightweight standalone mailbox simulating an RPC endpoint channel (does not inherit Mailbox)."""

  def __init__(self, transport: "FakeDistributedTransport", learner_id: int):
    self._transport = transport
    self._learner_id = learner_id
    self._lock = threading.Lock()
    self._messages: dict[MessageKey, Any] = {}
    self._order: list[MessageKey] = []

  def put(self, key: MessageKey, payload: Any, *, fault_tolerant: bool = False) -> None:
    if fault_tolerant and not self._transport.is_learner_available(self._learner_id):
      raise UnavailableError(f"Learner {self._learner_id} unavailable.", learner_id=self._learner_id)
    with self._lock:
      if key not in self._messages:
        self._order.append(key)
      self._messages[key] = payload
    self._transport.notify()

  def try_get(self, key: MessageKey, *, evict_older: bool = False) -> tuple[bool, Any]:
    """Non-blocking lookup for `key`, optionally evicting older keys for the same fragment."""
    with self._lock:
      if evict_older:
        stale = [k for k in self._messages if k[1] == key[1] and k[0] < key[0]]
        for k in stale:
          self._messages.pop(k, None)
          if k in self._order:
            self._order.remove(k)
      if key in self._messages:
        if key in self._order:
          self._order.remove(key)
        return True, self._messages.pop(key)
      return False, None

  def get_next(self, *, fault_tolerant: bool = False) -> tuple[MessageKey, Any]:
    while True:
      self._transport.raise_if_aborted("in get_next")
      if fault_tolerant and not self._transport.is_learner_available(self._learner_id):
        raise UnavailableError(f"Learner {self._learner_id} unavailable.", learner_id=self._learner_id)
      with self._lock:
        if self._order:
          key = self._order.pop(0)
          return key, self._messages.pop(key)
      self._transport.wait(timeout=0.05)

  def get(self, key: MessageKey, *, fault_tolerant: bool = False) -> Any:
    while True:
      self._transport.raise_if_aborted("in get")
      if fault_tolerant and not self._transport.is_learner_available(self._learner_id):
        raise UnavailableError(f"Learner {self._learner_id} unavailable.", learner_id=self._learner_id)
      found, payload = self.try_get(key)
      if found:
        return payload
      self._transport.wait(timeout=0.05)


class FakeDistributedTransport:
  """Standalone RPC-style transport implementing `DecoupledTransport` without inheriting `ThreadedTransport`."""

  def __init__(self, num_learners: int, timeout_seconds: float = 10.0):
    self._num_learners = num_learners
    self._timeout_seconds = timeout_seconds
    self._cond = threading.Condition()
    self._aborted = False
    self._cause: BaseException | None = None
    self._unavailable: dict[int, BaseException | None] = {}
    self._to_syncer = [_RpcStyleMailbox(self, i) for i in range(num_learners)]
    self._to_learner = [_RpcStyleMailbox(self, i) for i in range(num_learners)]
    self.broadcast_history: list[tuple[MessageKey, list[int]]] = []

  def notify(self) -> None:
    with self._cond:
      self._cond.notify_all()

  def wait(self, timeout: float) -> None:
    with self._cond:
      self._cond.wait(timeout=timeout)

  @property
  def num_learners(self) -> int:
    return self._num_learners

  @property
  def is_aborted(self) -> bool:
    return self._aborted

  @property
  def to_syncer(self) -> list[_RpcStyleMailbox]:
    return self._to_syncer

  @property
  def to_learner(self) -> list[_RpcStyleMailbox]:
    return self._to_learner

  def mark_learner_unavailable(self, learner_id: int, error: BaseException | None = None) -> None:
    with self._cond:
      self._unavailable.setdefault(learner_id, error)
      self._cond.notify_all()

  def mark_learner_available(self, learner_id: int) -> None:
    with self._cond:
      self._unavailable.pop(learner_id, None)
      self._cond.notify_all()

  def is_learner_available(self, learner_id: int) -> bool:
    with self._cond:
      return learner_id not in self._unavailable

  def available_learner_ids(self) -> list[int]:
    with self._cond:
      return [lid for lid in range(self._num_learners) if lid not in self._unavailable]

  def unavailable_learner_ids(self) -> list[int]:
    with self._cond:
      return sorted(self._unavailable)

  def mark_learner_ready(self) -> None:
    return None

  def abort(self, cause: BaseException | None = None) -> None:
    with self._cond:
      if not self._aborted:
        self._aborted = True
        self._cause = cause
        self._cond.notify_all()

  def raise_if_aborted(self, context: str) -> None:
    if self._aborted:
      raise TransportAborted(f"FakeDistributedTransport aborted {context}.") from self._cause

  def receive_quorum(
      self,
      key: MessageKey,
      min_ready: int,
      *,
      learner_ids: Collection[int] | None = None,
      timeout_seconds: float | None = None,
  ) -> dict[int, Any]:
    """Collects `key` from at least `min_ready` available fake learners."""
    candidates = set(range(self._num_learners)) if learner_ids is None else set(learner_ids)
    collected: dict[int, Any] = {}
    remaining = set(candidates)
    deadline = time.monotonic() + (self._timeout_seconds if timeout_seconds is None else timeout_seconds)
    while True:
      self.raise_if_aborted("while waiting for quorum")
      for lid in list(remaining):
        if not self.is_learner_available(lid):
          remaining.remove(lid)
          continue
        found, payload = self._to_syncer[lid].try_get(key, evict_older=True)
        if found:
          collected[lid] = payload
          remaining.remove(lid)
      if len(collected) >= min_ready:
        return {lid: collected[lid] for lid in sorted(collected)}
      if len(collected) + len(remaining) < min_ready:
        raise UnavailableError(f"Quorum {min_ready} unreachable for {key}.")
      if time.monotonic() >= deadline:
        raise TimeoutError(f"Timed out waiting for quorum {min_ready} on {key}.")
      self.wait(timeout=0.05)

  def broadcast_to_learners(
      self,
      key: MessageKey,
      payload: Any,
      learner_ids: Collection[int] | None = None,
      *,
      skip_unavailable: bool = True,
  ) -> list[int]:
    """Broadcasts `(key, payload)` to target fake learners, skipping unavailable ones if requested."""
    targets = list(range(self._num_learners)) if learner_ids is None else sorted(set(learner_ids))
    delivered: list[int] = []
    for lid in targets:
      if not self.is_learner_available(lid):
        if skip_unavailable:
          continue
        raise UnavailableError(f"Learner {lid} unavailable during broadcast.", learner_id=lid)
      self._to_learner[lid].put(key, payload)
      delivered.append(lid)
    self.broadcast_history.append((key, delivered))
    return delivered


class DecoupledTransportProtocolTest(absltest.TestCase):

  def _make_mesh(self) -> Mesh:
    devices = np.array(jax.devices()[:1])
    return Mesh(devices, axis_names=("fsdp",))

  def _make_fragment(self, mesh: Mesh, val_a: float, val_b: float) -> fragment_transfer.TransferFragment:
    sharding = NamedSharding(mesh, P("fsdp"))
    return {
        "a": jax.device_put(jnp.full((4,), val_a, dtype=jnp.float32), sharding),
        "b": jax.device_put(jnp.full((4,), val_b, dtype=jnp.float32), sharding),
    }

  def test_transport_protocol_module_has_zero_jax_imports(self):
    source = inspect.getsource(transport_protocol)
    self.assertNotIn("import jax", source)
    self.assertNotIn("from jax", source)

  def test_threaded_transport_conforms_to_protocol(self):
    transport = ThreadedTransport(num_learners=3, timeout_seconds=5.0)
    self.assertIsInstance(transport, DecoupledTransport)
    self.assertIsInstance(transport.to_syncer[0], LearnerMailbox)
    self.assertIsInstance(transport.to_learner[0], LearnerMailbox)
    self.assertEqual(transport.num_learners, 3)
    self.assertFalse(transport.is_aborted)
    transport.abort(RuntimeError("stop"))
    self.assertTrue(transport.is_aborted)
    self.assertTrue(transport.aborted)

  def test_fake_distributed_transport_conforms_without_inheritance(self):
    fake = FakeDistributedTransport(num_learners=3)
    self.assertFalse(isinstance(fake, ThreadedTransport))
    self.assertIsInstance(fake, DecoupledTransport)
    self.assertIsInstance(fake.to_syncer[0], LearnerMailbox)
    self.assertIsInstance(fake.to_learner[0], LearnerMailbox)

  def test_outer_syncer_with_fake_distributed_transport_and_quorum_fault_isolation(self):
    """Runs OuterSyncer with FakeDistributedTransport + MinimumReadyPolicy (2-of-3 quorum, 1 failed learner)."""
    mesh = self._make_mesh()
    config = types.SimpleNamespace(
        num_diloco_replicas=3,
        num_diloco_fragments=1,
        diloco_sync_period=2,
        steps=4,
        diloco_outer_lr=0.5,
        diloco_outer_momentum=0.0,
        threaded_diloco_replicate_outer_step=False,
    )
    fake_transport = FakeDistributedTransport(num_learners=3, timeout_seconds=10.0)
    self.assertIsInstance(fake_transport, DecoupledTransport)

    policy = MinimumReadyPolicy(
        QuorumConfig(num_learners=3, min_ready=2),
        learner_weights={0: 1.0, 1: 3.0, 2: 2.0},
    )
    syncer = threaded_diloco.OuterSyncer(
        config,
        cpu_meshes=[mesh, mesh, mesh],
        transport=fake_transport,
        minimum_ready_policy=policy,
    )

    # Isolate learner 2 (fault_isolation_liveness: 2 >= min_ready=2 alive learners still reach quorum).
    fake_transport.mark_learner_unavailable(2, RuntimeError("simulated RPC host failure"))
    self.assertEqual(fake_transport.available_learner_ids(), [0, 1])
    self.assertEqual(fake_transport.unavailable_learner_ids(), [2])

    syncer_thread = threading.Thread(target=syncer.run)
    syncer_thread.start()

    # Seed initial outer state from learner 0.
    fake_transport.to_syncer[0].put((-1, 0), self._make_fragment(mesh, 10.0, 20.0))

    # Sync round 1 (step 2): learners 0 (weight 1) and 1 (weight 3) participate.
    # Weighted merge: (1 * [6, 12] + 3 * [14, 28]) / 4 = [12.0, 24.0].
    # Nesterov outer step (lr=0.5, momentum=0.0): outer1 = 10 - 0.5*(10 - 12) = 11.0, b = 22.0.
    fake_transport.to_syncer[0].put((2, 0), self._make_fragment(mesh, 6.0, 12.0))
    fake_transport.to_syncer[1].put((2, 0), self._make_fragment(mesh, 14.0, 28.0))

    out0_r1 = fake_transport.to_learner[0].get((2, 0))
    out1_r1 = fake_transport.to_learner[1].get((2, 0))
    for out in (out0_r1, out1_r1):
      np.testing.assert_allclose(np.asarray(out["a"]), 11.0, rtol=1e-5)
      np.testing.assert_allclose(np.asarray(out["b"]), 22.0, rtol=1e-5)

    # Sync round 2 (step 4): learners 0 (weight 1) and 1 (weight 3) participate.
    # Weighted merge: (1 * [11, 22] + 3 * [15, 30]) / 4 = [14.0, 28.0].
    # Nesterov outer step (lr=0.5, momentum=0.0): outer2 = 11 - 0.5*(11 - 14) = 12.5, b = 25.0.
    fake_transport.to_syncer[0].put((4, 0), self._make_fragment(mesh, 11.0, 22.0))
    fake_transport.to_syncer[1].put((4, 0), self._make_fragment(mesh, 15.0, 30.0))

    out0_r2 = fake_transport.to_learner[0].get((4, 0))
    out1_r2 = fake_transport.to_learner[1].get((4, 0))
    syncer_thread.join(timeout=10.0)
    self.assertFalse(syncer_thread.is_alive())

    for out in (out0_r2, out1_r2):
      np.testing.assert_allclose(np.asarray(out["a"]), 12.5, rtol=1e-5)
      np.testing.assert_allclose(np.asarray(out["b"]), 25.0, rtol=1e-5)

    # Verify broadcast_to_learners skipped unavailable learner 2 on both rounds.
    self.assertEqual(fake_transport.broadcast_history, [((2, 0), [0, 1]), ((4, 0), [0, 1])])
    self.assertEqual(fake_transport.to_learner[2].try_get((2, 0)), (False, None))
    self.assertEqual(fake_transport.to_learner[2].try_get((4, 0)), (False, None))

    assert syncer.policy_state is not None
    self.assertEqual(syncer.policy_state.timestamp.syncer_step, 1)
    self.assertEqual(syncer.policy_state.active_learner_ids, {0, 1})
    self.assertEqual(policy.get_unacked_learner_ids(syncer.policy_state), [])
    self.assertFalse(fake_transport.is_aborted)


if __name__ == "__main__":
  absltest.main()
