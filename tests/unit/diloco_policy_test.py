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

"""Unit tests for decoupled DiLoCo timestamps and policy contracts."""

import json

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.trainers.diloco.utils.policy import (
    LearnerPolicy,
    SyncerPolicyState,
    SynchronizerPolicy,
)
from maxtext.trainers.diloco.utils.timestamps import (
    CompositeTimestamp,
    INITIAL_STEP,
    UNINITIALIZED_STEP,
    VectorTimestamp,
)

pytestmark = [pytest.mark.tpu_only]


class _DummyLearnerPolicy(LearnerPolicy):
  """Minimal concrete LearnerPolicy for testing abstract contract enforcement."""

  def __init__(self, sync_period: int = 4):
    self.sync_period = sync_period
    self.started_steps: list[int] = []
    self.completed_steps: list[int] = []

  def should_sync(self, step: int, fragment_idx: int | None = None) -> bool:
    return step > 0 and step % self.sync_period == 0

  def on_sync_start(
      self,
      step: int,
      timestamp: CompositeTimestamp,
      fragment_idx: int | None = None,
  ) -> CompositeTimestamp:
    self.started_steps.append(step)
    return timestamp

  def on_sync_complete(
      self,
      step: int,
      synced_timestamp: CompositeTimestamp,
      fragment_idx: int | None = None,
  ) -> CompositeTimestamp:
    self.completed_steps.append(step)
    return synced_timestamp


class _UniformSynchronizerPolicy(SynchronizerPolicy):
  """Minimal concrete SynchronizerPolicy for testing ack/broadcast/quorum helpers."""

  def select_ready_learners(self, state: SyncerPolicyState, ready_learner_ids) -> list[int]:
    return sorted(lid for lid in ready_learner_ids if lid in state.active_learner_ids)

  def compute_merge_weights(self, state: SyncerPolicyState, selected_learner_ids) -> dict[int, float]:
    if not selected_learner_ids:
      return {}
    weight = 1.0 / len(selected_learner_ids)
    return {lid: weight for lid in selected_learner_ids}


class TimestampContractsTest(parameterized.TestCase):

  @parameterized.parameters(0, 1, 10, 100_000)
  def test_training_step_dominates_sentinels(self, step: int):
    self.assertEqual(UNINITIALIZED_STEP, -2)
    self.assertEqual(INITIAL_STEP, -1)
    self.assertLess(UNINITIALIZED_STEP, INITIAL_STEP)
    self.assertLess(INITIAL_STEP, step)

  @parameterized.parameters(1, 2, 4, 8)
  def test_vector_timestamp_length_and_properties(self, num_learners: int):
    vt_init = VectorTimestamp.initial(num_learners)
    self.assertEqual(len(vt_init), num_learners + 1)
    self.assertEqual(vt_init.num_learners, num_learners)
    self.assertEqual(vt_init.learner_steps, (INITIAL_STEP,) * num_learners)
    self.assertEqual(vt_init.syncer_step, INITIAL_STEP)

    vt_uninit = VectorTimestamp.uninitialized(num_learners)
    self.assertEqual(len(vt_uninit), num_learners + 1)
    self.assertEqual(vt_uninit.syncer_step, UNINITIALIZED_STEP)

    updated = vt_init.with_learner_step(0, 5).with_syncer_step(2)
    self.assertEqual(updated[0], 5)
    self.assertEqual(updated[-1], 2)
    self.assertEqual(updated.syncer_step, 2)
    np.testing.assert_array_equal(updated.to_numpy(), np.array([5] + [INITIAL_STEP] * (num_learners - 1) + [2]))

  def test_vector_timestamp_serialization_roundtrip(self):
    vt = VectorTimestamp.from_parts([3, 7, 11], syncer_step=2)
    serialized = json.dumps(vt.to_dict())
    restored = VectorTimestamp.from_dict(json.loads(serialized))
    self.assertEqual(restored, vt)
    self.assertEqual(restored.to_tuple(), (3, 7, 11, 2))

  def test_syncer_watermark_strict_mono(self):
    ts = CompositeTimestamp.initial(num_learners=3)
    prev = ts.syncer_step
    for _ in range(5):
      ts = ts.advance_syncer_step()
      self.assertGreater(ts.syncer_step, prev)
      self.assertEqual(ts.syncer_step, prev + 1)
      prev = ts.syncer_step

    with self.assertRaisesRegex(ValueError, "delta must be >= 1"):
      ts.advance_syncer_step(delta=0)
    with self.assertRaisesRegex(ValueError, "delta must be >= 1"):
      ts.advance_syncer_step(delta=-1)

  @parameterized.parameters(
      (-2, -2, -2),
      (-1, -1, 0),
      (0, 3, 5),
      (2, 2, 10),
  )
  def test_ack_monotone(self, target_s: int, acked_s_prime: int, actual_syncer_step: int):
    self.assertLessEqual(target_s, acked_s_prime)
    ts = CompositeTimestamp.initial(num_learners=2).with_syncer_step(actual_syncer_step)
    self.assertTrue(ts.has_acked(acked_s_prime))
    self.assertTrue(ts.has_acked(target_s))
    self.assertFalse(ts.has_acked(actual_syncer_step + 1))

  def test_composite_timestamp_enforces_token_counter_length(self):
    vt = VectorTimestamp.initial(num_learners=3)
    ts = CompositeTimestamp(vector_timestamp=vt, token_counters=(100, 200, 300))
    self.assertEqual(ts.num_learners, 3)
    self.assertEqual(ts.total_tokens, 600)

    # Accepts 1D NumPy integer array and normalizes to pure Python ints.
    ts_np = CompositeTimestamp(vector_timestamp=vt, token_counters=np.array([10, 20, 30], dtype=np.int64))
    self.assertEqual(ts_np.token_counters, (10, 20, 30))

    with self.assertRaisesRegex(ValueError, "token_counters length"):
      CompositeTimestamp(vector_timestamp=vt, token_counters=(100, 200))
    with self.assertRaisesRegex(ValueError, "token_counters length"):
      CompositeTimestamp(vector_timestamp=vt, token_counters=(100, 200, 300, 400))
    with self.assertRaisesRegex(ValueError, "must be non-negative"):
      CompositeTimestamp(vector_timestamp=vt, token_counters=(100, -1, 300))

  def test_timestamps_reject_jax_arrays(self):
    jax_scalar = jnp.array(1, dtype=jnp.int32)
    jax_vec = jnp.array([1, 2, 3], dtype=jnp.int32)
    with self.assertRaisesRegex(TypeError, "Python or NumPy integer"):
      VectorTimestamp((jax_scalar, 0, 0))
    with self.assertRaisesRegex(TypeError, "1D sequence or NumPy integer array"):
      VectorTimestamp(jax_vec)
    vt = VectorTimestamp.initial(num_learners=2)
    with self.assertRaisesRegex(TypeError, "Python or NumPy integer"):
      CompositeTimestamp(vector_timestamp=vt, token_counters=(jax_scalar, 0))


class PolicyContractsTest(absltest.TestCase):

  def test_broadcast_clears_unacked(self):
    policy = _UniformSynchronizerPolicy()
    state = SyncerPolicyState.initial(num_learners=4, active_learner_ids={0, 1, 2})

    # Initially all active learners are at UNINITIALIZED_STEP (-2) < INITIAL_STEP (-1).
    self.assertEqual(policy.get_unacked_learner_ids(state), [0, 1, 2])

    # Advance syncer watermark to step 0 and broadcast to active learners.
    state.timestamp = state.timestamp.advance_syncer_step()
    self.assertEqual(state.timestamp.syncer_step, 0)
    self.assertEqual(policy.get_unacked_learner_ids(state), [0, 1, 2])

    policy.record_broadcast(state, state.active_learner_ids, syncer_step=0)
    self.assertEqual(policy.get_unacked_learner_ids(state), [])
    self.assertEqual(policy.get_unacked_learner_ids(state, target_syncer_step=0), [])
    # Learner 3 is inactive, so it is excluded from unacked active learners.
    self.assertFalse(state.learner_timestamps[3].has_acked(0))

    # Advancing watermark to step 1 makes all active learners unacked again until acked.
    state.timestamp = state.timestamp.advance_syncer_step()
    self.assertEqual(policy.get_unacked_learner_ids(state), [0, 1, 2])

    # Partial ack clears only that learner.
    policy.record_learner_ack(state, 1, state.learner_timestamps[1].with_syncer_step(1))
    self.assertEqual(policy.get_unacked_learner_ids(state), [0, 2])

  def test_syncer_policy_state_contains_zero_jax_arrays_and_roundtrips(self):
    state = SyncerPolicyState.initial(
        num_learners=3,
        active_learner_ids={0, 2},
        metadata={"round": 4, "weights": [0.5, 0.5], "tag": "sync"},
    )
    state.timestamp = state.timestamp.advance_syncer_step().with_learner_step(0, 12, tokens=4096)

    # Verify zero JAX arrays anywhere in the serialized or live state tree.
    for leaf in jax.tree_util.tree_leaves(state.to_dict()):
      self.assertNotIsInstance(leaf, jax.Array)
    for field_val in (state.timestamp, state.learner_timestamps, state.active_learner_ids, state.metadata):
      for leaf in jax.tree_util.tree_leaves(field_val):
        self.assertNotIsInstance(leaf, jax.Array)

    # Round-trip serialization through JSON.
    restored = SyncerPolicyState.from_dict(json.loads(json.dumps(state.to_dict())))
    self.assertEqual(restored, state)

    # Explicitly reject JAX arrays inside metadata.
    with self.assertRaisesRegex(TypeError, "pure Python/NumPy metadata"):
      SyncerPolicyState.initial(num_learners=2, metadata={"bad": jnp.zeros((2,))})

  def test_abstract_policies_cannot_be_instantiated(self):
    with self.assertRaises(TypeError):
      LearnerPolicy()  # pylint: disable=abstract-class-instantiated
    with self.assertRaises(TypeError):
      SynchronizerPolicy()  # pylint: disable=abstract-class-instantiated

  def test_concrete_learner_and_synchronizer_policies(self):
    learner_policy = _DummyLearnerPolicy(sync_period=4)
    ts = CompositeTimestamp.initial(num_learners=2)
    self.assertFalse(learner_policy.should_sync(step=0))
    self.assertFalse(learner_policy.should_sync(step=3))
    self.assertTrue(learner_policy.should_sync(step=4))
    self.assertEqual(learner_policy.on_sync_start(4, ts), ts)
    self.assertEqual(learner_policy.on_sync_complete(4, ts), ts)
    self.assertEqual(learner_policy.started_steps, [4])
    self.assertEqual(learner_policy.completed_steps, [4])

    sync_policy = _UniformSynchronizerPolicy()
    state = SyncerPolicyState.initial(num_learners=3, active_learner_ids={0, 2})
    selected = sync_policy.select_ready_learners(state, ready_learner_ids=[2, 1, 0])
    self.assertEqual(selected, [0, 2])
    weights = sync_policy.compute_merge_weights(state, selected)
    self.assertEqual(weights, {0: 0.5, 2: 0.5})


if __name__ == "__main__":
  absltest.main()
