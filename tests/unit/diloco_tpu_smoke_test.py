# Copyright 2026 Google LLC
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

"""TPU / multi-device smoke tests for Decoupled Threaded DiLoCo."""

import os
import tempfile
import threading
import types

from absl.testing import absltest
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest
import yaml

from maxtext.configs import types as config_types
from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.threaded_transport import ThreadedTransport
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.diloco.utils.outer_checkpointing import OuterCheckpointer
from maxtext.trainers.diloco.utils.weighted_metrics import (
    TokenCounters,
    WeightStrategy,
)

pytestmark = [pytest.mark.tpu_only]

_DECOUPLED_DILOCO_FIELDS = (
    "diloco_min_ready_learners",
    "diloco_weight_strategy",
    "diloco_use_decoupled_lerp",
    "diloco_decoupled_lerp_eps",
    "diloco_outer_checkpoint_dir",
    "diloco_outer_checkpoint_period",
)


class DilocoTpuSmokeTest(absltest.TestCase):

  def test_base_yml_matches_diloco_params_defaults(self):
    base_yml_path = os.path.join(os.path.dirname(config_types.__file__), "base.yml")
    with open(base_yml_path, "r", encoding="utf-8") as f:
      base_cfg = yaml.safe_load(f)

    params = config_types.DilocoParams()
    for field_name in _DECOUPLED_DILOCO_FIELDS:
      self.assertIn(field_name, base_cfg, f"Missing '{field_name}' in base.yml")
      expected = getattr(params, field_name)
      actual = base_cfg[field_name]
      if isinstance(expected, float):
        self.assertAlmostEqual(actual, expected, msg=f"Default mismatch for '{field_name}'")
      else:
        self.assertEqual(actual, expected, msg=f"Default mismatch for '{field_name}'")

  def test_live_multi_replica_quorum_convergence_fault_isolation_and_restore(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest(f"Requires at least 4 JAX devices, found {len(devices)}.")

    # Four disjoint 1-device learner meshes across all 4 devices.
    num_learners = 4
    meshes = [Mesh(np.array([devices[i]]), axis_names=("fsdp",)) for i in range(num_learners)]
    target = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    init_weights = np.array([10.0, -8.0, 6.0, -4.0], dtype=np.float32)
    inner_lr = 0.25
    inner_steps = 2

    def make_fragment(mesh: Mesh, vec: np.ndarray) -> fragment_transfer.TransferFragment:
      sharding = NamedSharding(mesh, P("fsdp"))
      return {"w": jax.device_put(jnp.asarray(vec, dtype=jnp.float32), sharding)}

    def run_inner_quadratic_steps(
        start_vec: np.ndarray,
        learner_idx: int,
    ) -> np.ndarray:
      # Slight per-learner target perturbation keeps replicas heterogeneous while
      # preserving a well-conditioned shared convex optimum near `target`.
      local_target = target + 0.05 * (learner_idx - 1.5)
      w = start_vec.copy()
      for _ in range(inner_steps):
        grad = w - local_target
        w = w - inner_lr * grad
      return w

    def l2_dist(vec: np.ndarray) -> float:
      return float(np.linalg.norm(vec - target))

    config = types.SimpleNamespace(
        num_diloco_replicas=num_learners,
        num_diloco_fragments=1,
        diloco_sync_period=inner_steps,
        steps=inner_steps * 3,
        diloco_outer_lr=0.6,
        diloco_outer_momentum=0.5,
        threaded_diloco_replicate_outer_step=False,
    )

    initial_dist = l2_dist(init_weights)

    with tempfile.TemporaryDirectory() as ckpt_dir:
      # --- Phase 1: 3 outer sync rounds with mid-run failure of learner 3. ---
      transport1 = ThreadedTransport(num_learners=num_learners, timeout_seconds=15.0)
      counters1 = TokenCounters(num_learners=num_learners, num_fragments=1)
      with OuterCheckpointer(ckpt_dir) as ckpt1:
        syncer1 = threaded_diloco.OuterSyncer(
            config,
            cpu_meshes=meshes,
            transport=transport1,
            weight_strategy=WeightStrategy.FRAGMENT_EFFECTIVE_TOKENS,
            use_decoupled_lerp=True,
            token_counters=counters1,
            decoupled_lerp_eps=1e-7,
            min_ready_learners=2,
            outer_checkpointer=ckpt1,
            outer_checkpoint_period=1,
        )
        t1 = threading.Thread(target=syncer1.run)
        t1.start()

        # Seed initial outer state from learner 0.
        transport1.to_syncer[0].put((-1, 0), make_fragment(meshes[0], init_weights))

        learner_weights = [init_weights.copy() for _ in range(num_learners)]
        phase1_dists: list[float] = []
        active_learners = [0, 1, 2, 3]

        for round_idx in range(3):
          sync_step = (round_idx + 1) * inner_steps
          if round_idx == 1:
            # Isolate learner 3 mid-run; remaining 3 learners still satisfy quorum=2.
            transport1.mark_learner_unavailable(3, RuntimeError("simulated replica 3 failure"))
            active_learners = [0, 1, 2]

          for lid in active_learners:
            learner_weights[lid] = run_inner_quadratic_steps(learner_weights[lid], lid)
            counters1.record_step(lid, tokens=128 * (lid + 1), steps=inner_steps)
            transport1.to_syncer[lid].put((sync_step, 0), make_fragment(meshes[lid], learner_weights[lid]))

          synced_vals = [np.asarray(transport1.to_learner[lid].get((sync_step, 0))["w"]) for lid in active_learners]
          for lid, val in zip(active_learners, synced_vals):
            np.testing.assert_allclose(val, synced_vals[0], rtol=1e-5, atol=1e-5)
            learner_weights[lid] = val.copy()
          phase1_dists.append(l2_dist(synced_vals[0]))

        t1.join(timeout=15.0)
        self.assertFalse(t1.is_alive())
        # Learner 3 received no broadcasts after being marked unavailable.
        self.assertEqual(transport1.to_learner[3].try_get((4, 0)), (False, None))
        self.assertEqual(transport1.to_learner[3].try_get((6, 0)), (False, None))
        assert syncer1.policy_state is not None
        watermark_after_phase1 = syncer1.policy_state.timestamp.syncer_step
        self.assertEqual(watermark_after_phase1, 2)
        self.assertEqual(ckpt1.all_steps(), (0, 1, 2))
        self.assertLess(phase1_dists[-1], initial_dist)
        dist_after_phase1 = phase1_dists[-1]
        weights_after_phase1 = learner_weights[0].copy()

      # --- Phase 2: fresh OuterSyncer restores checkpoint & runs 3 more rounds. ---
      transport2 = ThreadedTransport(num_learners=num_learners, timeout_seconds=15.0)
      with OuterCheckpointer(ckpt_dir) as ckpt2:
        syncer2 = threaded_diloco.OuterSyncer(
            config,
            cpu_meshes=meshes,
            transport=transport2,
            weight_strategy=WeightStrategy.FRAGMENT_EFFECTIVE_TOKENS,
            use_decoupled_lerp=True,
            decoupled_lerp_eps=1e-7,
            min_ready_learners=2,
            outer_checkpointer=ckpt2,
            outer_checkpoint_period=1,
        )
        assert syncer2.policy_state is not None
        self.assertEqual(syncer2.policy_state.timestamp.syncer_step, watermark_after_phase1)
        assert syncer2.token_counters is not None

        # Learner 3 remains unavailable; learner 2 also fails mid-phase-2 leaving exact quorum (2/4).
        transport2.mark_learner_unavailable(3, RuntimeError("replica 3 still offline"))

        t2 = threading.Thread(target=syncer2.run)
        t2.start()

        # Send a bogus init fragment from learner 0 to verify restored state is preserved.
        bogus_init = np.full_like(init_weights, 999.0)
        transport2.to_syncer[0].put((-1, 0), make_fragment(meshes[0], bogus_init))

        restored_weights = [weights_after_phase1.copy() for _ in range(num_learners)]
        active_phase2 = [0, 1, 2]
        prev_watermark = watermark_after_phase1

        for round_idx in range(3):
          sync_step = (round_idx + 1) * inner_steps
          if round_idx == 1:
            transport2.mark_learner_unavailable(2, RuntimeError("simulated replica 2 failure"))
            active_phase2 = [0, 1]

          for lid in active_phase2:
            restored_weights[lid] = run_inner_quadratic_steps(restored_weights[lid], lid)
            syncer2.token_counters.record_step(lid, tokens=128 * (lid + 1), steps=inner_steps)
            transport2.to_syncer[lid].put((sync_step, 0), make_fragment(meshes[lid], restored_weights[lid]))

          synced_vals = [np.asarray(transport2.to_learner[lid].get((sync_step, 0))["w"]) for lid in active_phase2]
          for lid, val in zip(active_phase2, synced_vals):
            np.testing.assert_allclose(val, synced_vals[0], rtol=1e-5, atol=1e-5)
            restored_weights[lid] = val.copy()

          # Watermark must advance strictly monotonically across restored sync rounds.
          cur_watermark = syncer2.policy_state.timestamp.syncer_step
          self.assertGreater(cur_watermark, prev_watermark)
          prev_watermark = cur_watermark

        t2.join(timeout=15.0)
        self.assertFalse(t2.is_alive())

        final_dist = l2_dist(restored_weights[0])
        self.assertLess(final_dist, dist_after_phase1)
        self.assertLess(final_dist, 1.0)
        self.assertEqual(syncer2.policy_state.timestamp.syncer_step, 5)
        self.assertEqual(syncer2.policy_state.active_learner_ids, {0, 1})
        self.assertEqual(ckpt2.all_steps(), (0, 1, 2, 3, 4, 5))


if __name__ == "__main__":
  absltest.main()
