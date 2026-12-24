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

"""End-to-end unit tests for Decoupled DiLoCo config, quorum, checkpointing, and overlap wiring."""

import contextlib
import tempfile
import threading
import types

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pydantic
import pytest

from maxtext.configs.types import DilocoParams
from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.threaded_transport import (
    ThreadedTransport,
    UnavailableError,
)
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.diloco.utils.fragmenter import FragmentedTreeManipulator
from maxtext.trainers.diloco.utils.outer_checkpointing import OuterCheckpointer
from maxtext.trainers.diloco.utils.streaming_policy import (
    StreamingConfig,
    StreamingLearnerPolicy,
)
from maxtext.trainers.diloco.utils.weighted_metrics import (
    TokenCounters,
    WeightStrategy,
)

pytestmark = [pytest.mark.tpu_only]


class DilocoParamsConfigTest(parameterized.TestCase):

  def test_defaults_are_backward_compatible(self):
    params = DilocoParams()
    self.assertEqual(params.diloco_min_ready_learners, 0)
    self.assertEqual(params.diloco_weight_strategy, "uniform")
    self.assertFalse(params.diloco_use_decoupled_lerp)
    self.assertAlmostEqual(params.diloco_decoupled_lerp_eps, 1e-8)
    self.assertEqual(params.diloco_outer_checkpoint_dir, "")
    self.assertEqual(params.diloco_outer_checkpoint_period, 0)

  @parameterized.named_parameters(
      ("uniform", "uniform"),
      ("tokens", "tokens"),
      ("fragment_effective_tokens", "fragment_effective_tokens"),
  )
  def test_valid_decoupled_values(self, strategy: str):
    params = DilocoParams(
        diloco_min_ready_learners=2,
        diloco_weight_strategy=strategy,
        diloco_use_decoupled_lerp=True,
        diloco_decoupled_lerp_eps=1e-6,
        diloco_outer_checkpoint_dir="/tmp/diloco_outer_ckpt",
        diloco_outer_checkpoint_period=4,
    )
    self.assertEqual(params.diloco_min_ready_learners, 2)
    self.assertEqual(params.diloco_weight_strategy, strategy)
    self.assertTrue(params.diloco_use_decoupled_lerp)
    self.assertAlmostEqual(params.diloco_decoupled_lerp_eps, 1e-6)
    self.assertEqual(params.diloco_outer_checkpoint_dir, "/tmp/diloco_outer_ckpt")
    self.assertEqual(params.diloco_outer_checkpoint_period, 4)

  def test_invalid_weight_strategy_raises(self):
    with self.assertRaises(pydantic.ValidationError):
      DilocoParams(diloco_weight_strategy="invalid_strategy")

  @parameterized.named_parameters(
      ("zero_eps", 0.0),
      ("negative_eps", -1e-5),
  )
  def test_non_positive_decoupled_lerp_eps_raises(self, eps: float):
    with self.assertRaises(pydantic.ValidationError):
      DilocoParams(diloco_decoupled_lerp_eps=eps)

  def test_negative_min_ready_or_checkpoint_period_raises(self):
    with self.assertRaises(pydantic.ValidationError):
      DilocoParams(diloco_min_ready_learners=-1)
    with self.assertRaises(pydantic.ValidationError):
      DilocoParams(diloco_outer_checkpoint_period=-1)


class OuterSyncerDecoupledE2ETest(parameterized.TestCase):

  def _make_mesh(self) -> Mesh:
    devices = np.array(jax.devices()[:1])
    return Mesh(devices, axis_names=("fsdp",))

  def _make_fragment(self, mesh: Mesh, val_a: float, val_b: float) -> fragment_transfer.TransferFragment:
    sharding = NamedSharding(mesh, P("fsdp"))
    return {
        "a": jax.device_put(jnp.full((4,), val_a, dtype=jnp.float32), sharding),
        "b": jax.device_put(jnp.full((4,), val_b, dtype=jnp.float32), sharding),
    }

  def test_quorum_sync_with_fault_isolation_and_decoupled_lerp(self):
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
    transport = ThreadedTransport(num_learners=3, timeout_seconds=10.0)
    counters = TokenCounters(num_learners=3, num_fragments=1)
    # Learner 0: 100 tokens over 2 steps -> eff = 5000.
    # Learner 1: 200 tokens over 2 steps -> eff = 20000 (4x learner 0).
    # Learner 2 fails and is isolated; quorum of 2/3 still succeeds (fault_isolation_liveness).
    counters.record_step(0, tokens=100, steps=2)
    counters.record_step(1, tokens=200, steps=2)
    counters.record_step(2, tokens=500, steps=2)

    syncer = threaded_diloco.OuterSyncer(
        config,
        cpu_meshes=[mesh, mesh, mesh],
        transport=transport,
        weight_strategy=WeightStrategy.FRAGMENT_EFFECTIVE_TOKENS,
        use_decoupled_lerp=True,
        token_counters=counters,
        decoupled_lerp_eps=1e-7,
        min_ready_learners=2,
    )

    transport.mark_learner_unavailable(2, RuntimeError("simulated host failure"))

    syncer_thread = threading.Thread(target=syncer.run)
    syncer_thread.start()

    # Seed initial outer state from learner 0.
    transport.to_syncer[0].put((-1, 0), self._make_fragment(mesh, 10.0, 20.0))

    # Sync round 1 (step 2): learners 0 and 1 participate; learner 2 is unavailable.
    transport.to_syncer[0].put((2, 0), self._make_fragment(mesh, 5.0, 10.0))
    transport.to_syncer[1].put((2, 0), self._make_fragment(mesh, 15.0, 30.0))

    out0_r1 = transport.to_learner[0].get((2, 0))
    out1_r1 = transport.to_learner[1].get((2, 0))
    # Weights [5000, 20000] -> [0.2, 0.8]; colinear positive vectors -> merged = [13.0, 26.0].
    # With lr=0.5, momentum=0.0: outer1 = 0.5 * (10 + 13) = 11.5, b = 0.5 * (20 + 26) = 23.0.
    for out in (out0_r1, out1_r1):
      np.testing.assert_allclose(np.asarray(out["a"]), 11.5, rtol=1e-5)
      np.testing.assert_allclose(np.asarray(out["b"]), 23.0, rtol=1e-5)

    # Sync round 2 (step 4): equal tokens for learners 0 and 1 -> equal weights.
    counters.record_step(0, tokens=100, steps=2)
    counters.record_step(1, tokens=100, steps=2)
    transport.to_syncer[0].put((4, 0), self._make_fragment(mesh, 11.5, 23.0))
    transport.to_syncer[1].put((4, 0), self._make_fragment(mesh, 15.5, 31.0))

    out0_r2 = transport.to_learner[0].get((4, 0))
    out1_r2 = transport.to_learner[1].get((4, 0))
    syncer_thread.join(timeout=10.0)
    self.assertFalse(syncer_thread.is_alive())

    # Merged = [13.5, 27.0]; outer2 = 0.5 * (11.5 + 13.5) = 12.5, b = 0.5 * (23.0 + 27.0) = 25.0.
    for out in (out0_r2, out1_r2):
      np.testing.assert_allclose(np.asarray(out["a"]), 12.5, rtol=1e-5)
      np.testing.assert_allclose(np.asarray(out["b"]), 25.0, rtol=1e-5)

    # Learner 2 was skipped during broadcasts, watermark advanced monotonically (-1 -> 0 -> 1).
    self.assertEqual(transport.to_learner[2].try_get((2, 0)), (False, None))
    self.assertEqual(transport.to_learner[2].try_get((4, 0)), (False, None))
    assert syncer.policy_state is not None
    assert syncer.minimum_ready_policy is not None
    self.assertEqual(syncer.policy_state.timestamp.syncer_step, 1)
    self.assertEqual(syncer.policy_state.active_learner_ids, {0, 1})
    self.assertEqual(syncer.minimum_ready_policy.get_unacked_learner_ids(syncer.policy_state), [])

  def test_quorum_lost_raises_unavailable_error(self):
    mesh = self._make_mesh()
    config = types.SimpleNamespace(
        num_diloco_replicas=3,
        num_diloco_fragments=1,
        diloco_sync_period=2,
        steps=2,
        diloco_outer_lr=0.5,
        diloco_outer_momentum=0.0,
        threaded_diloco_replicate_outer_step=False,
    )
    transport = ThreadedTransport(num_learners=3, timeout_seconds=5.0)
    syncer = threaded_diloco.OuterSyncer(
        config,
        cpu_meshes=[mesh, mesh, mesh],
        transport=transport,
        min_ready_learners=2,
    )
    transport.to_syncer[0].put((-1, 0), self._make_fragment(mesh, 1.0, 2.0))
    transport.mark_learner_unavailable(1, RuntimeError("failure 1"))
    transport.mark_learner_unavailable(2, RuntimeError("failure 2"))

    with self.assertRaises(UnavailableError):
      syncer.run()

  def test_outer_checkpointer_save_and_restore_across_restart(self):
    mesh = self._make_mesh()
    config = types.SimpleNamespace(
        num_diloco_replicas=2,
        num_diloco_fragments=1,
        diloco_sync_period=2,
        steps=4,
        diloco_outer_lr=0.5,
        diloco_outer_momentum=0.9,
        threaded_diloco_replicate_outer_step=False,
    )

    with tempfile.TemporaryDirectory() as ckpt_dir:
      # --- Run 1: execute 2 sync rounds, saving at syncer steps 0 and 1. ---
      transport1 = ThreadedTransport(num_learners=2, timeout_seconds=10.0)
      with OuterCheckpointer(ckpt_dir) as ckpt1:
        syncer1 = threaded_diloco.OuterSyncer(
            config,
            cpu_meshes=[mesh, mesh],
            transport=transport1,
            min_ready_learners=2,
            outer_checkpointer=ckpt1,
            outer_checkpoint_period=1,
        )
        t1 = threading.Thread(target=syncer1.run)
        t1.start()

        transport1.to_syncer[0].put((-1, 0), self._make_fragment(mesh, 10.0, 20.0))
        transport1.to_syncer[0].put((2, 0), self._make_fragment(mesh, 8.0, 16.0))
        transport1.to_syncer[1].put((2, 0), self._make_fragment(mesh, 12.0, 24.0))
        transport1.to_learner[0].get((2, 0))
        transport1.to_learner[1].get((2, 0))

        transport1.to_syncer[0].put((4, 0), self._make_fragment(mesh, 6.0, 12.0))
        transport1.to_syncer[1].put((4, 0), self._make_fragment(mesh, 10.0, 20.0))
        out_r2 = transport1.to_learner[0].get((4, 0))
        transport1.to_learner[1].get((4, 0))
        t1.join(timeout=10.0)
        self.assertFalse(t1.is_alive())
        self.assertEqual(ckpt1.all_steps(), (0, 1))
        saved_a_r2 = float(np.asarray(out_r2["a"])[0])

      # --- Run 2 (restart): restore from syncer step 1 and run 2 more syncs (steps 2 and 3). ---
      transport2 = ThreadedTransport(num_learners=2, timeout_seconds=10.0)
      with OuterCheckpointer(ckpt_dir) as ckpt2:
        syncer2 = threaded_diloco.OuterSyncer(
            config,
            cpu_meshes=[mesh, mesh],
            transport=transport2,
            min_ready_learners=2,
            outer_checkpointer=ckpt2,
            outer_checkpoint_period=1,
        )
        assert syncer2.policy_state is not None
        self.assertEqual(syncer2.policy_state.timestamp.syncer_step, 1)

        t2 = threading.Thread(target=syncer2.run)
        t2.start()

        # Learner 0 sends a fresh init fragment (999.0); restored checkpoint state must NOT be overwritten.
        transport2.to_syncer[0].put((-1, 0), self._make_fragment(mesh, 999.0, 999.0))
        transport2.to_syncer[0].put((2, 0), self._make_fragment(mesh, saved_a_r2, saved_a_r2 * 2.0))
        transport2.to_syncer[1].put((2, 0), self._make_fragment(mesh, saved_a_r2, saved_a_r2 * 2.0))
        out_r3 = transport2.to_learner[0].get((2, 0))
        transport2.to_learner[1].get((2, 0))

        transport2.to_syncer[0].put((4, 0), self._make_fragment(mesh, saved_a_r2, saved_a_r2 * 2.0))
        transport2.to_syncer[1].put((4, 0), self._make_fragment(mesh, saved_a_r2, saved_a_r2 * 2.0))
        transport2.to_learner[0].get((4, 0))
        transport2.to_learner[1].get((4, 0))
        t2.join(timeout=10.0)
        self.assertFalse(t2.is_alive())

        # Restored state was used (not 999.0), and Nesterov momentum trace carried over from Run 1.
        np.testing.assert_allclose(np.asarray(out_r3["a"]), 7.29, rtol=1e-5)
        self.assertEqual(syncer2.policy_state.timestamp.syncer_step, 3)
        self.assertEqual(ckpt2.all_steps(), (0, 1, 2, 3))


class _TinyModel(nnx.Module):

  def __init__(self, embed: jax.Array, layers: jax.Array):
    self.embed = nnx.Param(embed)
    self.layers = nnx.Param(layers)


class _DummyProfiler:

  def maybe_activate_profiler(self, step, state):
    del step, state

  def maybe_deactivate_profiler(self, step, state):
    del step, state

  def deactivate(self):
    pass


class _DummyDataLoader:

  def load_next_batch(self, rampup_manager=None):
    del rampup_manager
    return {"inputs": np.zeros((1, 4), dtype=np.int32)}


class _DummyMetricLogger:

  def buffer_and_write_metrics(self, metrics, step, step_time_delta=None, is_training=True):
    del metrics, step, step_time_delta, is_training

  def flush_metrics_and_cleanup(self):
    pass


class TrainLoopStreamingBoundaryTest(absltest.TestCase):

  def test_apply_runs_before_extract_when_overlap_equals_sync_cycle_length(self):
    mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("fsdp",))
    embed = jax.device_put(jnp.full((4, 2), 1.0, dtype=jnp.float32), NamedSharding(mesh, P("fsdp", None)))
    layers = jax.device_put(jnp.full((2, 4), 2.0, dtype=jnp.float32), NamedSharding(mesh, P(None, "fsdp")))
    model = _TinyModel(embed, layers)
    _, model_state = nnx.split(model)
    state = types.SimpleNamespace(model=model_state, opt_state={})

    # 2 fragments, sync_period=2 -> steps_between_syncs=1, sync_cycle_length=2.
    # Setting tau=2 hits the exact boundary num_overlap_steps == sync_cycle_length:
    #   step 1: extract frag 1; step 2: extract frag 0;
    #   step 3: apply frag 1 (from step 1) BEFORE extract frag 1;
    #   step 4: apply frag 0 (from step 2) BEFORE extract frag 0.
    global_config = types.SimpleNamespace(
        num_diloco_replicas=1,
        num_diloco_fragments=2,
        diloco_sync_period=2,
        steps=4,
        num_communication_overlapping_steps=2,
        use_sequential_layers=True,
        diloco_bucketize_non_scanned=False,
        num_decoder_layers=2,
        param_scan_axis=0,
    )
    learner_config = types.SimpleNamespace(
        steps=4,
        eval_interval=0,
        eval_start_step=0,
        global_batch_size_to_train_on=1,
        max_target_length=4,
    )

    params = nnx.state(state.model, nnx.Param)
    manipulator = FragmentedTreeManipulator.create(params, global_config)
    transfer = fragment_transfer.FragmentTransfer(manipulator, params, alpha=0.0)

    transport = ThreadedTransport(num_learners=1, timeout_seconds=10.0)
    streaming_cfg = StreamingConfig(sync_cycle_length=2, num_overlap_steps=2, num_fragments=2)
    policy = StreamingLearnerPolicy(streaming_cfg, learner_id=0)

    call_order: list[tuple[str, int, int | None]] = []
    orig_start = policy.on_sync_start
    orig_complete = policy.on_sync_complete

    def tracked_start(step, ts, fragment_idx=None):
      call_order.append(("start", step, fragment_idx))
      return orig_start(step, ts, fragment_idx=fragment_idx)

    def tracked_complete(step, ts, fragment_idx=None):
      call_order.append(("complete", step, fragment_idx))
      return orig_complete(step, ts, fragment_idx=fragment_idx)

    policy.on_sync_start = tracked_start
    policy.on_sync_complete = tracked_complete

    learner = types.SimpleNamespace(
        learner_idx=0,
        global_config=global_config,
        config=learner_config,
        mesh=mesh,
        cpu_mesh=mesh,
        transport=transport,
        recorder=None,
        tau=2,
        mailbox=transport.to_syncer[0],
        alpha_interpolation=None,
        token_counters=None,
        streaming_policy=policy,
        fault_tolerant=False,
        on_mesh=lambda rules=None: contextlib.nullcontext(),
        apply_steps=lambda: [1, 2],
        _handle_failure=lambda e: transport.abort(cause=e),
    )

    def fake_train_step(cur_state, batch):
      del batch
      return cur_state, {"scalar": {"learning/loss": jnp.array(0.0)}}

    # Pre-populate synced fragments for steps 1 (frag 1 -> 9.0) and 2 (frag 0 -> 7.0).
    synced_frag1 = jax.tree.map(lambda x: jnp.full_like(x, 9.0), transfer.extract(params, 1))
    synced_frag0 = jax.tree.map(lambda x: jnp.full_like(x, 7.0), transfer.extract(params, 0))
    transport.to_learner[0].put((1, 1), synced_frag1)
    transport.to_learner[0].put((2, 0), synced_frag0)

    loop = threaded_diloco._TrainLoop(  # pylint: disable=protected-access
        learner,
        state,
        fake_train_step,
        None,
        transfer,
        _DummyDataLoader(),
        None,
        None,
        _DummyMetricLogger(),
    )
    loop.run(_DummyProfiler())

    # On steps 3 and 4, each fragment MUST complete its prior window BEFORE starting the next.
    self.assertEqual(
        call_order,
        [
            ("start", 1, 1),
            ("start", 2, 0),
            ("complete", 3, 1),
            ("start", 3, 1),
            ("complete", 4, 0),
            ("start", 4, 0),
        ],
    )

    # Verify extracted fragments at steps 3 and 4 reflect the applied synced values (9.0 and 7.0).
    frag_at_1 = transport.to_syncer[0].get((1, 1))
    frag_at_2 = transport.to_syncer[0].get((2, 0))
    frag_at_3 = transport.to_syncer[0].get((3, 1))
    frag_at_4 = transport.to_syncer[0].get((4, 0))
    np.testing.assert_allclose(np.asarray(next(iter(frag_at_1.values()))), 2.0)
    np.testing.assert_allclose(np.asarray(next(iter(frag_at_2.values()))), 1.0)
    np.testing.assert_allclose(np.asarray(next(iter(frag_at_3.values()))), 9.0)
    np.testing.assert_allclose(np.asarray(next(iter(frag_at_4.values()))), 7.0)


if __name__ == "__main__":
  absltest.main()
