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

"""Unit tests for MinimumReadyPolicy quorum contracts and ThreadedTransport fault isolation."""

import inspect
import json
import threading
import time

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.trainers.diloco.threaded_transport import (
    ThreadedTransport,
    TransportAborted,
    UnavailableError,
)
from maxtext.trainers.diloco.utils import merging
from maxtext.trainers.diloco.utils import minimum_ready_policy
from maxtext.trainers.diloco.utils.minimum_ready_policy import (
    MinimumReadyPolicy,
    QuorumConfig,
)
from maxtext.trainers.diloco.utils.policy import SyncerPolicyState

pytestmark = [pytest.mark.tpu_only]


class QuorumConfigContractTest(parameterized.TestCase):
  """Verifies QuorumConfig bounds: 1 <= min_ready <= num_learners."""

  @parameterized.parameters(
      (1, 1),
      (2, 1),
      (2, 2),
      (4, 3),
      (8, 5),
  )
  def test_valid_bounds(self, num_learners: int, min_ready: int):
    cfg = QuorumConfig(num_learners=num_learners, min_ready=min_ready)
    self.assertEqual(cfg.num_learners, num_learners)
    self.assertEqual(cfg.min_ready, min_ready)
    self.assertEqual(cfg.max_tolerated_failures, num_learners - min_ready)

  @parameterized.parameters(
      (0, 0),
      (0, 1),
      (-1, 1),
      (4, 0),
      (4, -2),
      (4, 5),
  )
  def test_invalid_bounds_raise(self, num_learners: int, min_ready: int):
    with self.assertRaises(ValueError):
      QuorumConfig(num_learners=num_learners, min_ready=min_ready)

  def test_rejects_bool_and_jax_array_inputs(self):
    with self.assertRaises(TypeError):
      QuorumConfig(num_learners=True, min_ready=1)
    with self.assertRaises(TypeError):
      QuorumConfig(num_learners=4, min_ready=jnp.array(2))


class MinimumReadyPolicyContractTest(parameterized.TestCase):
  """Verifies quorum_implies_nonempty, fault_isolation_liveness, and quorum_weight_sum_pos."""

  def test_module_has_zero_jax_imports(self):
    source = inspect.getsource(minimum_ready_policy)
    self.assertNotIn("import jax", source)
    self.assertNotIn("from jax", source)

  def test_quorum_implies_nonempty(self):
    cfg = QuorumConfig(num_learners=4, min_ready=2)
    policy = MinimumReadyPolicy(cfg)
    state = SyncerPolicyState.initial(num_learners=4)

    self.assertFalse(policy.quorum_reached(state.active_learner_ids, []))
    self.assertEqual(policy.select_ready_learners(state, []), [])

    self.assertFalse(policy.quorum_reached(state.active_learner_ids, [1]))
    self.assertEqual(policy.select_ready_learners(state, [1]), [])

    self.assertTrue(policy.quorum_reached(state.active_learner_ids, [3, 1]))
    selected = policy.select_ready_learners(state, [3, 1])
    self.assertEqual(selected, [1, 3])
    self.assertGreater(len(selected), 0)

  @parameterized.parameters(
      (4, 3, [0]),
      (4, 2, [0, 3]),
      (5, 3, [1, 4]),
      (3, 1, [0, 2]),
  )
  def test_fault_isolation_liveness(self, num_learners: int, min_ready: int, failed_ids: list[int]):
    """With up to num_learners - min_ready failures, remaining alive learners still reach quorum."""
    cfg = QuorumConfig(num_learners=num_learners, min_ready=min_ready)
    policy = MinimumReadyPolicy(cfg)
    state = SyncerPolicyState.initial(num_learners=num_learners)

    for fid in failed_ids:
      policy.mark_learner_failed(state, fid)

    alive = policy.alive_learner_ids(state)
    self.assertTrue(policy.can_reach_quorum(alive))

    # Even if a failed learner appears in ready_learner_ids, it is ignored; alive ready learners reach quorum.
    for lid in alive:
      policy.mark_learner_ready(state, lid)

    self.assertTrue(policy.quorum_reached(alive, alive))
    selected = policy.select_ready_learners(state)
    self.assertEqual(selected, alive)
    self.assertGreaterEqual(len(selected), min_ready)

    # State remains pure JSON-serializable host metadata.
    serialized = json.dumps(state.to_dict())
    restored = SyncerPolicyState.from_dict(json.loads(serialized))
    self.assertEqual(policy.select_ready_learners(restored), alive)

    # Recovering a failed learner restores it to active_learner_ids.
    policy.mark_learner_alive(state, failed_ids[0])
    self.assertIn(failed_ids[0], state.active_learner_ids)

  def test_exceeding_max_tolerated_failures_prevents_quorum(self):
    cfg = QuorumConfig(num_learners=4, min_ready=3)
    policy = MinimumReadyPolicy(cfg)
    state = SyncerPolicyState.initial(num_learners=4)

    policy.mark_learner_failed(state, 0)
    policy.mark_learner_failed(state, 2)
    self.assertFalse(policy.can_reach_quorum(state.active_learner_ids))
    self.assertFalse(policy.quorum_reached(state.active_learner_ids, [0, 1, 2, 3]))
    self.assertEqual(policy.select_ready_learners(state, [0, 1, 2, 3]), [])

  def test_quorum_weight_sum_pos_and_lerp_integration(self):
    cfg = QuorumConfig(num_learners=4, min_ready=2)
    weights_by_learner = {0: 1.5, 1: 2.5, 2: 0.5, 3: 3.0}
    policy = MinimumReadyPolicy(cfg, learner_weights=weights_by_learner)
    state = SyncerPolicyState.initial(num_learners=4)
    policy.mark_learner_failed(state, 2)

    selected = policy.select_ready_learners(state, [0, 1, 2])
    self.assertEqual(selected, [0, 1])

    merge_weights = policy.compute_merge_weights(state, selected)
    self.assertEqual(set(merge_weights.keys()), {0, 1})
    for lid, w in merge_weights.items():
      self.assertIsInstance(w, float)
      self.assertGreater(w, 0.0)
      self.assertEqual(w, weights_by_learner[lid])
    self.assertGreater(sum(merge_weights.values()), 0.0)

    # Integrate directly with merging.lerp.
    replica_params = {
        0: {"w": jnp.array([2.0, 4.0], dtype=jnp.float32)},
        1: {"w": jnp.array([6.0, 8.0], dtype=jnp.float32)},
    }
    ordered_params = [replica_params[lid] for lid in selected]
    ordered_weights = [merge_weights[lid] for lid in selected]
    merged = merging.lerp(ordered_params, ordered_weights)
    expected = (1.5 * np.array([2.0, 4.0]) + 2.5 * np.array([6.0, 8.0])) / (1.5 + 2.5)
    np.testing.assert_allclose(merged["w"], expected, rtol=1e-6)

  def test_uniform_merge_weights_are_strictly_positive(self):
    cfg = QuorumConfig(num_learners=3, min_ready=2)
    policy = MinimumReadyPolicy(cfg)
    state = SyncerPolicyState.initial(num_learners=3)

    weights = policy.compute_merge_weights(state, [0, 2])
    self.assertEqual(weights, {0: 0.5, 2: 0.5})
    self.assertGreater(sum(weights.values()), 0.0)
    self.assertEqual(policy.compute_merge_weights(state, []), {})

  def test_invalid_learner_weights_rejected(self):
    cfg = QuorumConfig(num_learners=2, min_ready=1)
    with self.assertRaises(ValueError):
      MinimumReadyPolicy(cfg, learner_weights={0: 0.0, 1: 1.0})
    with self.assertRaises(ValueError):
      MinimumReadyPolicy(cfg, learner_weights={0: -1.0, 1: 1.0})
    with self.assertRaises(ValueError):
      MinimumReadyPolicy(cfg, learner_weights={0: 1.0})  # Missing learner 1.
    with self.assertRaises(TypeError):
      MinimumReadyPolicy(cfg, learner_weights={0: jnp.array(1.0), 1: 1.0})


class ThreadedTransportFaultIsolationTest(absltest.TestCase):
  """Verifies per-learner UnavailableError isolation and quorum sync rounds."""

  def test_per_learner_unavailability_does_not_abort_healthy_learners(self):
    transport = ThreadedTransport(num_learners=3, timeout_seconds=5.0)
    cause = ConnectionError("learner 1 lost connection")
    transport.mark_learner_unavailable(1, error=cause)

    self.assertFalse(transport.aborted)
    self.assertFalse(transport.is_learner_available(1))
    self.assertTrue(transport.is_learner_available(0))
    self.assertTrue(transport.is_learner_available(2))
    self.assertEqual(transport.available_learner_ids(), [0, 2])
    self.assertEqual(transport.unavailable_learner_ids(), [1])
    self.assertIs(transport.learner_error(1), cause)

    # Fault-tolerant operations on learner 1 raise UnavailableError chained to cause.
    with self.assertRaisesRegex(UnavailableError, "Learner 1 is unavailable") as ctx:
      transport.to_syncer[1].get((1, 0), fault_tolerant=True)
    self.assertEqual(ctx.exception.learner_id, 1)
    self.assertIs(ctx.exception.__cause__, cause)

    # Healthy learners 0 and 2 continue exchanging messages normally.
    transport.to_syncer[0].put((1, 0), "from_0")
    transport.to_syncer[2].put((1, 0), "from_2")
    self.assertEqual(transport.to_syncer[0].get((1, 0), fault_tolerant=True), "from_0")
    self.assertEqual(transport.to_syncer[2].get((1, 0), fault_tolerant=True), "from_2")

    # Marking learner 1 available again restores its status.
    transport.mark_learner_available(1)
    self.assertTrue(transport.is_learner_available(1))
    self.assertIsNone(transport.learner_error(1))

  def test_quorum_sync_round_completes_with_one_failed_learner(self):
    """End-to-end quorum receive + merge + broadcast succeeds when 1 of 3 learners fails."""
    cfg = QuorumConfig(num_learners=3, min_ready=2)
    policy = MinimumReadyPolicy(cfg)
    state = SyncerPolicyState.initial(num_learners=3)
    transport = ThreadedTransport(num_learners=3, timeout_seconds=5.0)

    key = (1, 0)

    def healthy_learner(lid: int, val: float) -> None:
      time.sleep(0.02 * lid)
      transport.to_syncer[lid].put(key, {"w": jnp.full((4,), val, dtype=jnp.float32)})

    def failing_learner(lid: int) -> None:
      time.sleep(0.01)
      transport.mark_learner_unavailable(lid, error=RuntimeError("worker crashed"))

    threads = [
        threading.Thread(target=healthy_learner, args=(0, 1.0)),
        threading.Thread(target=failing_learner, args=(1,)),
        threading.Thread(target=healthy_learner, args=(2, 3.0)),
    ]
    for t in threads:
      t.start()

    received = transport.receive_quorum(key, min_ready=cfg.min_ready)
    for t in threads:
      t.join(timeout=5.0)

    for failed_lid in transport.unavailable_learner_ids():
      policy.mark_learner_failed(state, failed_lid)

    selected = policy.select_ready_learners(state, received.keys())
    self.assertEqual(selected, [0, 2])
    weights = policy.compute_merge_weights(state, selected)
    merged = merging.lerp([received[lid] for lid in selected], [weights[lid] for lid in selected])
    np.testing.assert_allclose(merged["w"], np.full((4,), 2.0, dtype=np.float32), rtol=1e-6)

    delivered = transport.broadcast_to_learners(key, merged)
    self.assertEqual(delivered, [0, 2])
    for lid in delivered:
      np.testing.assert_allclose(transport.to_learner[lid].get(key)["w"], merged["w"], rtol=1e-6)

  def test_receive_quorum_raises_unavailable_when_too_many_fail(self):
    transport = ThreadedTransport(num_learners=3, timeout_seconds=5.0)

    def fail_two() -> None:
      time.sleep(0.02)
      transport.mark_learner_unavailable(0, error=RuntimeError("crash 0"))
      transport.mark_learner_unavailable(2, error=RuntimeError("crash 2"))

    t = threading.Thread(target=fail_two)
    t.start()
    with self.assertRaisesRegex(UnavailableError, "Cannot reach quorum of 2"):
      transport.receive_quorum((1, 0), min_ready=2)
    t.join(timeout=5.0)

  def test_broadcast_strict_mode_raises_for_unavailable_learner(self):
    transport = ThreadedTransport(num_learners=2, timeout_seconds=5.0)
    transport.mark_learner_unavailable(1, error=RuntimeError("down"))
    with self.assertRaisesRegex(UnavailableError, "Learner 1 is unavailable"):
      transport.broadcast_to_learners((1, 0), "payload", skip_unavailable=False)

  def test_abort_still_wakes_receive_quorum(self):
    transport = ThreadedTransport(num_learners=2, timeout_seconds=60.0)
    root = ValueError("fatal syncer error")

    def trigger_abort() -> None:
      time.sleep(0.02)
      transport.abort(cause=root)

    t = threading.Thread(target=trigger_abort)
    t.start()
    with self.assertRaisesRegex(TransportAborted, "ValueError: fatal syncer error") as ctx:
      transport.receive_quorum((1, 0), min_ready=2)
    self.assertIs(ctx.exception.__cause__, root)
    t.join(timeout=5.0)


if __name__ == "__main__":
  absltest.main()
