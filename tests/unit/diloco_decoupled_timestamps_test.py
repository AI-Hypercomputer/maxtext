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

"""Unit tests for the Decoupled DiLoCo causal vector clocks."""

import copy
import json
import math
import pickle

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from maxtext.trainers.diloco.decoupled.timestamps import (
    CompositeTimestamp,
    INITIAL_STEP,
    UNINITIALIZED_STEP,
    VectorTimestamp,
)


_FULL_TS = CompositeTimestamp(
    vector_ts=VectorTimestamp((4, 2, 1)),
    fragment_id=3,
    fragment_tokens=(1536.5, 0.0, 7.0),
    fragment_steps=(12, 0, 1),
    total_tokens=(1e9, 2.5e8),
    metrics={"loss": 2.25, "grad_norm": 0.5},
)


def _json_round_trip(data):
  return json.loads(json.dumps(data))


class VectorTimestampTest(parameterized.TestCase):

  def test_initial_vectors(self):
    learner = VectorTimestamp.initial_for_learner(num_learners=3, learner_id=1)
    self.assertEqual(learner.vector, (UNINITIALIZED_STEP, INITIAL_STEP, UNINITIALIZED_STEP, UNINITIALIZED_STEP))
    self.assertEqual(learner.vector, (-2, -1, -2, -2))
    self.assertEqual(learner.num_learners, 3)
    self.assertEqual(learner.learner_step(1), INITIAL_STEP)
    self.assertEqual(learner.syncer_step, UNINITIALIZED_STEP)

    syncer = VectorTimestamp.initial_for_syncer(num_learners=3)
    self.assertEqual(syncer.vector, (-2, -2, -2, -1))
    self.assertEqual(syncer.syncer_step, INITIAL_STEP)

  @parameterized.named_parameters(
      ("learner_id_too_large", lambda: VectorTimestamp.initial_for_learner(3, 3), "learner_id=3"),
      ("negative_learner_id", lambda: VectorTimestamp.initial_for_learner(3, -1), "learner_id=-1"),
      ("zero_learners", lambda: VectorTimestamp.initial_for_syncer(0), "num_learners must be >= 1"),
      ("syncer_entry_only", lambda: VectorTimestamp((0,)), "K >= 1 learner entries"),
      ("negative_learner_step_index", lambda: VectorTimestamp((0, 1, 2)).learner_step(-1), "learner_id=-1"),
  )
  def test_invalid_construction_and_indexing_raise(self, fn, regex):
    with self.assertRaisesRegex(ValueError, regex):
      fn()

  def test_increment_from_uninitialized_and_initial(self):
    ts = VectorTimestamp.initial_for_learner(num_learners=2, learner_id=0)  # (-1, -2, -2)
    # Both INITIAL_STEP (own entry) and UNINITIALIZED_STEP (peer and syncer entries) advance to 0 on the first step.
    self.assertEqual(ts.increment(0).vector, (0, -2, -2))
    self.assertEqual(ts.increment(1).vector, (-1, 0, -2))
    self.assertEqual(ts.increment(2).vector, (-1, -2, 0))
    self.assertEqual(ts.increment(1, delta=3).vector, (-1, 2, -2))
    self.assertEqual(ts.increment(0).increment(0, delta=4).vector, (4, -2, -2))
    self.assertEqual(ts.vector, (-1, -2, -2), "increment must return a new clock")

  @parameterized.named_parameters(
      ("negative_participant", -1, 1, "participant_id=-1"),
      ("participant_past_syncer", 3, 1, "participant_id=3"),
      ("zero_delta", 0, 0, "delta must be >= 1"),
      ("negative_delta", 0, -2, "delta must be >= 1"),
  )
  def test_increment_rejects_invalid_arguments(self, participant_id, delta, regex):
    ts = VectorTimestamp.initial_for_syncer(num_learners=2)
    with self.assertRaisesRegex(ValueError, regex):
      ts.increment(participant_id, delta=delta)

  def test_elementwise_max(self):
    a = VectorTimestamp((3, -2, 7, 1))
    b = VectorTimestamp((1, 4, 7, -1))
    self.assertEqual(a.elementwise_max(b).vector, (3, 4, 7, 1))
    self.assertEqual(b.elementwise_max(a).vector, (3, 4, 7, 1))

  @parameterized.named_parameters(
      ("strictly_less_in_one_entry", (0, 1, 2), (0, 1, 3), True, False),
      ("strictly_less_in_all_entries", (-2, -1, 0), (0, 1, 2), True, False),
      ("equal", (1, 2, 3), (1, 2, 3), False, False),
      ("concurrent", (2, 0, 1), (0, 2, 1), False, False),
  )
  def test_happens_before(self, a, b, a_before_b, b_before_a):
    self.assertEqual(VectorTimestamp(a).happens_before(VectorTimestamp(b)), a_before_b)
    self.assertEqual(VectorTimestamp(b).happens_before(VectorTimestamp(a)), b_before_a)

  def test_increment_and_merge_establish_causality(self):
    learner = VectorTimestamp.initial_for_learner(num_learners=2, learner_id=0).increment(0)
    syncer = VectorTimestamp.initial_for_syncer(num_learners=2)
    received = syncer.elementwise_max(learner).increment(2)
    self.assertTrue(learner.happens_before(received))
    self.assertTrue(syncer.happens_before(received))
    self.assertFalse(learner.happens_before(syncer))
    self.assertFalse(syncer.happens_before(learner))

  @parameterized.named_parameters(
      ("elementwise_max", lambda a, b: a.elementwise_max(b)),
      ("happens_before", lambda a, b: a.happens_before(b)),
  )
  def test_length_mismatch_raises(self, op):
    with self.assertRaisesRegex(ValueError, "length mismatch: 3 vs 4"):
      op(VectorTimestamp((0, 0, 0)), VectorTimestamp((0, 0, 0, 0)))

  def test_json_round_trip(self):
    ts = VectorTimestamp((5, -2, 0, 3))
    restored = VectorTimestamp.from_dict(_json_round_trip(ts.to_dict()))
    self.assertEqual(restored, ts)
    self.assertEqual(hash(restored), hash(ts))

  def test_entries_are_normalized_to_python_ints(self):
    for raw in ([1, 2, 3], (np.int64(1), np.int32(2), 3), np.array([1, 2, 3])):
      with self.subTest(raw=repr(raw)):
        ts = VectorTimestamp(raw)
        self.assertEqual(ts.vector, (1, 2, 3))
        for v in ts.vector:
          self.assertIs(type(v), int)
        self.assertEqual(hash(ts), hash(VectorTimestamp((1, 2, 3))))
        self.assertEqual(json.dumps(ts.to_dict()), '{"vector": [1, 2, 3]}')
    incremented = VectorTimestamp((0, 0)).increment(0, delta=np.int64(2))
    self.assertEqual(incremented.vector, (2, 0))
    self.assertIs(type(incremented.vector[0]), int)

  @parameterized.named_parameters(
      ("fractional_float", lambda: VectorTimestamp((1.5, 2, 3))),
      ("integral_float", lambda: VectorTimestamp((1.0, 2, 3))),
      ("string", lambda: VectorTimestamp(("1", 2, 3))),
      ("float_from_json", lambda: VectorTimestamp.from_dict({"vector": [1.7, 2]})),
  )
  def test_non_integer_entries_raise(self, fn):
    with self.assertRaisesRegex(TypeError, "entries must be integers"):
      fn()


class CompositeTimestampTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("defaults", CompositeTimestamp(VectorTimestamp.initial_for_learner(2, 1))),
      ("all_fields", _FULL_TS),
  )
  def test_json_round_trip(self, ts):
    restored = CompositeTimestamp.from_dict(_json_round_trip(ts.to_dict()))
    self.assertEqual(restored, ts)

  def test_numpy_scalars_serialize_as_python_numbers(self):
    ts = CompositeTimestamp(
        vector_ts=VectorTimestamp((np.int64(3), np.int64(-2), np.int64(1))),
        fragment_id=np.int64(2),
        fragment_tokens=np.array([64.0, 0.0], np.float32),
        fragment_steps=(np.int32(4), np.int64(0)),
        total_tokens=[np.float64(128.0), np.float32(0.5)],
        metrics={"loss": np.float32(1.5)},
    )
    restored = CompositeTimestamp.from_dict(json.loads(json.dumps(ts.to_dict())))
    self.assertEqual(restored, ts)
    self.assertEqual(restored.vector_ts.vector, (3, -2, 1))
    self.assertEqual(restored.fragment_tokens, (64.0, 0.0))
    self.assertEqual(restored.fragment_steps, (4, 0))
    for value in restored.fragment_tokens + restored.total_tokens:
      self.assertIs(type(value), float)
    for value in restored.fragment_steps:
      self.assertIs(type(value), int)
    self.assertIsInstance(restored.metrics["loss"], float)

  def test_cumulative_syncer_tokens_sums_the_learner_totals(self):
    self.assertEqual(_FULL_TS.cumulative_syncer_tokens, 1.25e9)
    self.assertEqual(CompositeTimestamp(VectorTimestamp((0, 0))).cumulative_syncer_tokens, 0.0)

  @parameterized.named_parameters(
      ("counter_lengths_differ", {"fragment_tokens": (1.0, 2.0), "fragment_steps": (1,)}, ValueError, "one entry"),
      ("tokens_over_zero_steps", {"fragment_tokens": (1.0,), "fragment_steps": (0,)}, ValueError, "over 0 steps"),
      ("negative_fragment_tokens", {"fragment_tokens": (-1.0,), "fragment_steps": (1,)}, ValueError, "finite"),
      ("infinite_fragment_tokens", {"fragment_tokens": (math.inf,), "fragment_steps": (1,)}, ValueError, "finite"),
      ("negative_fragment_steps", {"fragment_tokens": (0.0,), "fragment_steps": (-1,)}, ValueError, ">= 0"),
      ("fractional_fragment_steps", {"fragment_tokens": (1.0,), "fragment_steps": (1.5,)}, TypeError, "integers"),
      ("nan_total_tokens", {"total_tokens": (math.nan, 0.0)}, ValueError, "finite"),
      ("total_tokens_per_learner", {"total_tokens": (1.0, 2.0, 3.0)}, ValueError, "one entry per learner"),
  )
  def test_invalid_token_counters_raise(self, kwargs, error, regex):
    with self.assertRaisesRegex(error, regex):
      CompositeTimestamp(VectorTimestamp((0, 0, 0)), **kwargs)

  def test_metrics_are_a_read_only_snapshot_and_hashable(self):
    vector_ts = VectorTimestamp((0, 0))
    source = {"loss": 2.0}
    ts = CompositeTimestamp(vector_ts, metrics=source)
    source["loss"] = 99.0
    self.assertEqual(ts.metrics["loss"], 2.0)
    with self.assertRaisesRegex(TypeError, "does not support item assignment"):
      ts.metrics["loss"] = 3.0

    same = CompositeTimestamp(vector_ts, metrics={"loss": 2.0})
    self.assertEqual(ts, same)
    self.assertEqual(hash(ts), hash(same))
    self.assertLen({ts, same}, 1)
    # Metrics are excluded from the hash but still compared.
    self.assertNotEqual(ts, CompositeTimestamp(vector_ts, metrics={"loss": 2.5}))
    self.assertNotEqual(ts, CompositeTimestamp(vector_ts))

  @parameterized.named_parameters(
      ("copy", copy.copy),
      ("deepcopy", copy.deepcopy),
      ("pickle", lambda ts: pickle.loads(pickle.dumps(ts))),
  )
  def test_copies_preserve_every_field(self, copy_fn):
    copied = copy_fn(_FULL_TS)
    self.assertEqual(copied, _FULL_TS)
    self.assertEqual(copied.to_dict(), _FULL_TS.to_dict())
    with self.assertRaisesRegex(TypeError, "does not support item assignment"):
      copied.metrics["loss"] = 0.0

  @parameterized.parameters("vector_ts", "fragment_id", "fragment_tokens", "fragment_steps", "total_tokens", "metrics")
  def test_from_dict_requires_every_key(self, missing_key):
    data = CompositeTimestamp(VectorTimestamp((0, 0, 0)), fragment_id=1).to_dict()
    del data[missing_key]
    with self.assertRaisesRegex(KeyError, missing_key):
      CompositeTimestamp.from_dict(data)


if __name__ == "__main__":
  absltest.main()
