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

"""Unit tests for streaming DiLoCo scheduling, weighted metrics, and threaded integration."""

import inspect
import threading
import types

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.threaded_transport import ThreadedTransport
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.diloco.utils import streaming_policy
from maxtext.trainers.diloco.utils import weighted_metrics
from maxtext.trainers.diloco.utils.fragmenter import FragmentedTreeManipulator
from maxtext.trainers.diloco.utils.policy import LearnerPolicy
from maxtext.trainers.diloco.utils.streaming_policy import (
    StreamingConfig,
    StreamingLearnerPolicy,
    apply_step,
    should_sync_fragment,
)
from maxtext.trainers.diloco.utils.timestamps import CompositeTimestamp
from maxtext.trainers.diloco.utils.weighted_metrics import (
    TokenCounters,
    WeightStrategy,
    effective_tokens,
)

pytestmark = [pytest.mark.tpu_only]


class WeightedMetricsTest(parameterized.TestCase):

  def test_module_has_zero_jax_imports(self):
    source = inspect.getsource(weighted_metrics)
    self.assertNotIn("import jax", source)
    self.assertNotIn("from jax", source)

  @parameterized.named_parameters(
      ("unit", 1.0, 1.0, 1.0),
      ("two_steps", 100.0, 2.0, 5000.0),
      ("fractional", 0.5, 0.25, 1.0),
      ("large_batch", 4096.0, 4.0, 4194304.0),
  )
  def test_effective_tokens_pos_and_value(self, tokens: float, steps: float, expected: float):
    result = effective_tokens(tokens, steps)
    self.assertGreater(result, 0.0)
    self.assertAlmostEqual(result, expected, places=9)

  @parameterized.named_parameters(
      ("small_delta", 10.0, 10.5, 5.0),
      ("doubled", 100.0, 200.0, 10.0),
      ("fractional_steps", 1.0, 2.0, 0.5),
  )
  def test_effective_tokens_strict_mono_tokens(self, t1: float, t2: float, steps: float):
    self.assertLess(effective_tokens(t1, steps), effective_tokens(t2, steps))

  @parameterized.named_parameters(
      ("zero_tokens", 0.0, 1.0),
      ("neg_tokens", -5.0, 1.0),
      ("zero_steps", 10.0, 0.0),
      ("neg_steps", 10.0, -2.0),
      ("nan_tokens", float("nan"), 1.0),
      ("inf_steps", 10.0, float("inf")),
  )
  def test_effective_tokens_rejects_non_positive_or_non_finite(self, tokens: float, steps: float):
    with self.assertRaises(ValueError):
      effective_tokens(tokens, steps)

  def test_effective_tokens_rejects_bool_and_jax_array(self):
    with self.assertRaises(TypeError):
      effective_tokens(True, 1.0)
    with self.assertRaises(TypeError):
      effective_tokens(jnp.array(10.0), 1.0)

  def test_token_counters_tracking_and_strategies(self):
    counters = TokenCounters(num_learners=3, num_fragments=2)
    counters.record_step(0, tokens=100, steps=2)
    counters.record_step(1, tokens=300, steps=2)
    # Learner 2 has zero recorded tokens -> should use fallback_weight > 0.

    self.assertEqual(counters.get_learner_counts(0), (100.0, 2))
    self.assertEqual(counters.get_fragment_counts(1, 0), (300.0, 2))
    self.assertEqual(counters.get_fragment_counts(1, 1), (300.0, 2))

    uniform = counters.compute_weights([0, 1, 2], strategy=WeightStrategy.UNIFORM)
    self.assertEqual(uniform, {0: 1.0, 1: 1.0, 2: 1.0})

    tok_weights = counters.compute_weights([0, 1, 2], strategy=WeightStrategy.TOKENS, fallback_weight=0.5)
    self.assertEqual(tok_weights, {0: 100.0, 1: 300.0, 2: 0.5})

    eff_weights = counters.compute_weights(
        [0, 1, 2],
        strategy=WeightStrategy.FRAGMENT_EFFECTIVE_TOKENS,
        fragment_idx=0,
        fallback_weight=0.25,
    )
    self.assertAlmostEqual(eff_weights[0], effective_tokens(100.0, 2.0))
    self.assertAlmostEqual(eff_weights[1], effective_tokens(300.0, 2.0))
    self.assertAlmostEqual(eff_weights[2], 0.25)
    self.assertTrue(all(w > 0.0 for w in eff_weights.values()))

    # Fragment-scoped reset only resets that fragment.
    counters.reset_fragment(0, 0)
    self.assertEqual(counters.get_fragment_counts(0, 0), (0.0, 0))
    self.assertEqual(counters.get_fragment_counts(0, 1), (100.0, 2))

  def test_token_counters_serialization_roundtrip(self):
    counters = TokenCounters(num_learners=2, num_fragments=3)
    counters.record_step(0, tokens=128, steps=1)
    counters.record_step(1, tokens=256, steps=2, fragment_idx=1)

    restored = TokenCounters.from_dict(counters.to_dict())
    self.assertEqual(restored.get_learner_counts(0), (128.0, 1))
    self.assertEqual(restored.get_fragment_counts(1, 1), (256.0, 2))
    self.assertEqual(restored.get_fragment_counts(1, 0), (0.0, 0))


class StreamingPolicyTest(parameterized.TestCase):

  def test_module_has_zero_jax_imports(self):
    source = inspect.getsource(streaming_policy)
    self.assertNotIn("import jax", source)
    self.assertNotIn("from jax", source)

  @parameterized.named_parameters(
      ("zero_overlap", 6, 0, 1),
      ("neg_overlap", 6, -1, 1),
      ("overlap_gt_cycle", 6, 7, 1),
      ("zero_cycle", 0, 1, 1),
      ("zero_fragments", 6, 2, 0),
  )
  def test_streaming_config_bounds_validation(self, cycle: int, overlap: int, num_frags: int):
    with self.assertRaises(ValueError):
      StreamingConfig(sync_cycle_length=cycle, num_overlap_steps=overlap, num_fragments=num_frags)

  @parameterized.named_parameters(
      ("min_overlap", 6, 1, 0),
      ("mid_overlap", 6, 3, 12),
      ("max_overlap_boundary", 6, 6, 18),
  )
  def test_streaming_window_non_overlapping(self, cycle: int, overlap: int, extract: int):
    cfg = StreamingConfig(sync_cycle_length=cycle, num_overlap_steps=overlap, num_fragments=2)
    applied = apply_step(cfg, extract)
    self.assertEqual(applied, extract + overlap)
    self.assertGreater(applied, extract)
    self.assertLessEqual(applied, extract + cfg.sync_cycle_length)

  def test_fixed_schedule_no_underflow_witness(self):
    # Explicit Lean witness from DiLoCoContracts.uint32_underflow_bug_witness:
    # step=1, delay=2, sync_period=3 must be False (both Python int and np.uint32).
    self.assertFalse(should_sync_fragment(1, 2, 3))
    self.assertFalse(should_sync_fragment(np.uint32(1), np.uint32(2), np.uint32(3)))
    self.assertFalse(should_sync_fragment(np.uint32(2), np.uint32(2), np.uint32(3)))
    self.assertFalse(should_sync_fragment(np.uint32(0), np.uint32(5), np.uint32(3)))

    # Valid multiples: step = delay + k * sync_period for k >= 1.
    self.assertTrue(should_sync_fragment(np.uint32(5), np.uint32(2), np.uint32(3)))
    self.assertTrue(should_sync_fragment(np.uint32(8), np.uint32(2), np.uint32(3)))
    self.assertFalse(should_sync_fragment(np.uint32(6), np.uint32(2), np.uint32(3)))

    # Zero delay: step = k * sync_period for k >= 1.
    self.assertFalse(should_sync_fragment(0, 0, 4))
    self.assertTrue(should_sync_fragment(4, 0, 4))
    self.assertTrue(should_sync_fragment(8, 0, 4))

  def test_streaming_learner_policy_lifecycle_and_concurrency_guard(self):
    cfg = StreamingConfig(sync_cycle_length=6, num_overlap_steps=2, num_fragments=2)
    counters = TokenCounters(num_learners=2, num_fragments=2)
    policy = StreamingLearnerPolicy(cfg, learner_id=0, token_counters=counters)
    self.assertIsInstance(policy, LearnerPolicy)

    ts = CompositeTimestamp.initial(num_learners=2)
    # Default delays for cycle=6, num_fragments=2: (0, 3).
    self.assertEqual(policy.fragment_delays, (0, 3))

    # Before first sync (step=1,2,3): fragment 0 has delay=0, period=6 -> first sync at 6.
    # Fragment 1 has delay=3, period=6 -> first sync at 9.
    for s in range(1, 6):
      policy.record_step_tokens(100, steps=1)
      self.assertFalse(policy.should_sync(s))

    # Step 6: fragment 0 extracts.
    policy.record_step_tokens(100, steps=1)
    self.assertTrue(policy.should_sync(6, fragment_idx=0))
    self.assertEqual(policy.fragments_to_extract(6), [0])
    ts = policy.on_sync_start(6, ts, fragment_idx=0)
    self.assertEqual(ts.learner_steps[0], 6)
    self.assertEqual(ts.token_counters[0], 600)
    self.assertTrue(policy.is_fragment_in_flight(0))
    self.assertEqual(policy.scheduled_apply_step(0), 8)

    # Concurrent outer step on the same fragment is prevented.
    self.assertFalse(policy.should_sync(6, fragment_idx=0))
    with self.assertRaisesRegex(RuntimeError, "already has an in-flight outer step"):
      policy.on_sync_start(7, ts, fragment_idx=0)

    # Step 7: not yet ready to apply.
    self.assertFalse(policy.should_apply(7, 0))
    self.assertEqual(policy.fragments_to_apply(7), [])

    # Step 8: apply fragment 0 -> resets fragment 0 counters and clears in-flight state.
    self.assertTrue(policy.should_apply(8, 0))
    self.assertEqual(policy.fragments_to_apply(8), [0])
    ts = policy.on_sync_complete(8, ts.with_syncer_step(1), fragment_idx=0)
    self.assertEqual(ts.learner_steps[0], 8)
    self.assertEqual(ts.syncer_step, 1)
    self.assertFalse(policy.is_fragment_in_flight(0))
    self.assertEqual(counters.get_fragment_counts(0, 0), (0.0, 0))
    # Fragment 1 counters were not reset.
    self.assertEqual(counters.get_fragment_counts(0, 1), (600.0, 6))

  def test_streaming_policy_boundary_overlap_equals_cycle(self):
    cfg = StreamingConfig(sync_cycle_length=4, num_overlap_steps=4, num_fragments=1)
    policy = StreamingLearnerPolicy(cfg, learner_id=0)
    ts = CompositeTimestamp.initial(num_learners=1)

    self.assertTrue(policy.should_sync(4, fragment_idx=0))
    ts = policy.on_sync_start(4, ts, fragment_idx=0)
    self.assertEqual(policy.scheduled_apply_step(0), 8)

    # At step 8, apply completes first, then next cycle extracts cleanly.
    self.assertTrue(policy.should_apply(8, 0))
    self.assertFalse(policy.should_sync(8, fragment_idx=0))  # Blocked while in flight.
    ts = policy.on_sync_complete(8, ts, fragment_idx=0)
    self.assertTrue(policy.should_sync(8, fragment_idx=0))
    ts = policy.on_sync_start(8, ts, fragment_idx=0)
    self.assertEqual(policy.scheduled_apply_step(0), 12)


class ThreadedDiLoCoWeightedIntegrationTest(parameterized.TestCase):

  def _make_mesh(self) -> Mesh:
    devices = np.array(jax.devices()[:2])
    return Mesh(devices, axis_names=("fsdp",))

  def _make_fragment(self, mesh: Mesh, val_a: float, val_b: float) -> fragment_transfer.TransferFragment:
    sharding = NamedSharding(mesh, P("fsdp"))
    return {
        "a": jax.device_put(jnp.full((4,), val_a, dtype=jnp.float32), sharding),
        "b": jax.device_put(jnp.full((4,), val_b, dtype=jnp.float32), sharding),
    }

  def test_weighted_nesterov_outer_step_lerp_and_decoupled_lerp(self):
    mesh = self._make_mesh()
    outer = self._make_fragment(mesh, 10.0, 20.0)
    trace = self._make_fragment(mesh, 0.0, 0.0)
    f0 = self._make_fragment(mesh, 6.0, 12.0)
    f1 = self._make_fragment(mesh, 14.0, 28.0)
    weights = [1.0, 3.0]
    lr, momentum = 0.5, 0.9

    new_outer, new_trace = threaded_diloco.weighted_nesterov_outer_step(
        outer, trace, [f0, f1], weights, learning_rate=lr, momentum=momentum, use_decoupled_lerp=False
    )
    # Weighted mean: (1*6 + 3*14)/4 = 12.0; (1*12 + 3*28)/4 = 24.0.
    # pseudo_grad = outer - merged = [-2.0, -4.0].
    # trace = pseudo_grad; update = lr * (1 + momentum) * pseudo_grad.
    expected_a = 10.0 - lr * (1.0 + momentum) * (-2.0)
    expected_b = 20.0 - lr * (1.0 + momentum) * (-4.0)
    np.testing.assert_allclose(np.asarray(new_outer["a"]), expected_a, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(new_outer["b"]), expected_b, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(new_trace["a"]), -2.0, rtol=1e-5)

    # Colinear positive replicas: decoupled_lerp coincides with lerp.
    trace2 = self._make_fragment(mesh, 0.0, 0.0)
    dec_outer, dec_trace = threaded_diloco.weighted_nesterov_outer_step(
        outer, trace2, [f0, f1], weights, learning_rate=lr, momentum=momentum, use_decoupled_lerp=True
    )
    np.testing.assert_allclose(np.asarray(dec_outer["a"]), np.asarray(new_outer["a"]), rtol=1e-5)
    np.testing.assert_allclose(np.asarray(dec_outer["b"]), np.asarray(new_outer["b"]), rtol=1e-5)
    np.testing.assert_allclose(np.asarray(dec_trace["a"]), np.asarray(new_trace["a"]), rtol=1e-5)

  def test_apply_interpolated_fragment_preserves_opt_state(self):
    mesh = self._make_mesh()
    sharding = NamedSharding(mesh, P("fsdp"))
    params = {
        "embed": jax.device_put(jnp.full((4, 2), 2.0, dtype=jnp.float32), NamedSharding(mesh, P("fsdp", None))),
        "layers": jax.device_put(jnp.full((2, 4), 4.0, dtype=jnp.float32), NamedSharding(mesh, P(None, "fsdp"))),
    }
    config = types.SimpleNamespace(
        num_decoder_layers=2,
        num_diloco_fragments=2,
        use_sequential_layers=True,
        diloco_bucketize_non_scanned=False,
        param_scan_axis=0,
    )
    manipulator = FragmentedTreeManipulator.create(params, config)
    transfer = fragment_transfer.FragmentTransfer(manipulator, params, alpha=0.0)

    synced_params = jax.tree.map(lambda x: x * 3.0, params)
    synced_frag0 = transfer.extract(synced_params, 0)
    opt_state = {"mu": jax.device_put(jnp.ones((4,), dtype=jnp.float32), sharding)}

    alpha = 0.25
    updated_params, returned_opt_state = threaded_diloco.apply_interpolated_fragment(
        transfer, params, opt_state, 0, synced_frag0, alpha=alpha
    )
    # Fragment 0 is "embed": 0.25 * 2.0 + 0.75 * 6.0 = 5.0; "layers" untouched (4.0).
    np.testing.assert_allclose(np.asarray(updated_params["embed"]), 5.0, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(updated_params["layers"]), 4.0, rtol=1e-5)
    self.assertIs(returned_opt_state, opt_state)
    np.testing.assert_allclose(np.asarray(returned_opt_state["mu"]), 1.0, rtol=1e-5)

  @parameterized.named_parameters(
      ("lerp_effective_tokens", False),
      ("decoupled_lerp_effective_tokens", True),
  )
  def test_outer_syncer_end_to_end_weighted_merge(self, use_decoupled_lerp: bool):
    mesh = self._make_mesh()
    config = types.SimpleNamespace(
        num_diloco_replicas=2,
        num_diloco_fragments=1,
        diloco_sync_period=2,
        steps=2,
        diloco_outer_lr=0.5,
        diloco_outer_momentum=0.0,
        threaded_diloco_replicate_outer_step=False,
    )
    transport = ThreadedTransport(num_learners=2, timeout_seconds=10.0)
    counters = TokenCounters(num_learners=2, num_fragments=1)
    # Learner 0: 100 tokens over 2 steps -> eff = 5000.
    # Learner 1: 200 tokens over 2 steps -> eff = 20000 (4x learner 0's weight!).
    counters.record_step(0, tokens=100, steps=2)
    counters.record_step(1, tokens=200, steps=2)

    syncer = threaded_diloco.OuterSyncer(
        config,
        cpu_meshes=[mesh, mesh],
        transport=transport,
        weight_strategy=WeightStrategy.FRAGMENT_EFFECTIVE_TOKENS,
        use_decoupled_lerp=use_decoupled_lerp,
        token_counters=counters,
    )

    syncer_thread = threading.Thread(target=syncer.run)
    syncer_thread.start()

    init_frag = self._make_fragment(mesh, 10.0, 20.0)
    transport.to_syncer[0].put((-1, 0), init_frag)

    # Positive colinear learner updates so both lerp and decoupled_lerp match the analytical value.
    l0_frag = self._make_fragment(mesh, 5.0, 10.0)
    l1_frag = self._make_fragment(mesh, 15.0, 30.0)
    transport.to_syncer[0].put((2, 0), l0_frag)
    transport.to_syncer[1].put((2, 0), l1_frag)

    out0 = transport.to_learner[0].get((2, 0))
    out1 = transport.to_learner[1].get((2, 0))
    syncer_thread.join(timeout=10.0)
    self.assertFalse(syncer_thread.is_alive())

    # Weights: [5000, 20000] -> normalized [0.2, 0.8].
    # Merged: a = 0.2*5 + 0.8*15 = 13.0, b = 0.2*10 + 0.8*30 = 26.0.
    # With lr=0.5, momentum=0.0: new_outer = outer - 0.5*(outer - merged) = 0.5*(outer + merged).
    expected_a = 0.5 * (10.0 + 13.0)
    expected_b = 0.5 * (20.0 + 26.0)
    for out in (out0, out1):
      np.testing.assert_allclose(np.asarray(out["a"]), expected_a, rtol=1e-5)
      np.testing.assert_allclose(np.asarray(out["b"]), expected_b, rtol=1e-5)

    # Counters for fragment 0 must be reset after the sync completes.
    self.assertEqual(counters.get_fragment_counts(0, 0), (0.0, 0))
    self.assertEqual(counters.get_fragment_counts(1, 0), (0.0, 0))


if __name__ == "__main__":
  absltest.main()
