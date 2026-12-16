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

"""Tests for coordinated Decoupled DiLoCo checkpoints, with real Orbax saves on CPU.

Covers the per-participant step directories, consistent-step discovery and restart cleanup, the exact restore of the
syncer and learner state with the replay schedule, Grain iterator isolation, asynchronous saves, and reading
`outer/<S>` with MaxText's parameter loader. CPU devices stand in for the learners' slices and the syncer's CPUs.
"""

import asyncio
import concurrent.futures
import os
import shutil
import threading
import time
from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from flax import nnx
import grain
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import optax

from maxtext.common import checkpointing
from maxtext.common import train_state_nnx
from maxtext.configs import pyconfig
from maxtext.configs.components import DatasetType
from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.decoupled import coordinated_checkpointing as cc
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel
from maxtext.trainers.diloco.decoupled.snapshot import CausalSnapshotManager
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, UNINITIALIZED_STEP, VectorTimestamp
from maxtext.trainers.diloco.utils.fragment_transfer import FragmentTransfer, move_fragment
from maxtext.trainers.diloco.utils.fragmenter import FragmentedTreeManipulator
from maxtext.utils.globals import MAXTEXT_PKG_DIR
from tests.utils.test_helpers import get_test_config_path

_NUM_LEARNERS = 2
_NUM_LAYERS = 4
_NUM_FRAGMENTS = 3  # Fragment 0 (non-scanned leaves and bucket remainders) and two layer fragments.
_PERIOD = 4  # Checkpointable syncer steps: 4, 8, 12, ...


def _fragmenter_config(num_fragments=_NUM_FRAGMENTS):
  return SimpleNamespace(
      num_decoder_layers=_NUM_LAYERS,
      num_diloco_fragments=num_fragments,
      use_sequential_layers=False,
      param_scan_axis=0,
      diloco_bucketize_non_scanned=True,
  )


_THREADED_ARGS = {
    "enable_diloco": True,
    "enable_streaming_diloco": True,
    "enable_threaded_diloco": True,
    "ici_diloco_parallelism": _NUM_LEARNERS,
    "num_diloco_fragments": _NUM_FRAGMENTS,
    "diloco_sync_period": 3,
    "enable_checkpointing": False,  # The run's own checkpointer; the coordinated checkpointers enable their own.
}
# Learner slices and the syncer's CPU devices, as indices into jax.devices(). A restart uses other syncer devices.
_LEARNER_DEVICES = ((0, 1), (2, 3))
_SYNCER_DEVICES = (2, 3)
_RESTART_SYNCER_DEVICES = (1, 0)
_GATE_TIMEOUT_S = 20.0  # How long a gated checkpoint write waits; a synchronous save would block this long.
_BARRIER_TIMEOUT_S = 60.0  # A saver thread that fails breaks the barrier instead of hanging the others.


def _mesh(device_ids):
  return Mesh(np.array([jax.devices()[i] for i in device_ids]), ("fsdp",))


def _leaf(key, shape, mesh, spec):
  return jax.device_put(jax.random.normal(key, shape), NamedSharding(mesh, spec))


class _Layers(nnx.Module):

  def __init__(self, keys, mesh):
    self.kernel = nnx.Param(_leaf(next(keys), (_NUM_LAYERS, 4, 8), mesh, P(None, None, "fsdp")))
    self.scale = nnx.Param(_leaf(next(keys), (_NUM_LAYERS, 8), mesh, P()))


class _Decoder(nnx.Module):

  def __init__(self, keys, mesh):
    self.layers = _Layers(keys, mesh)
    self.decoder_norm = nnx.Param(_leaf(next(keys), (8,), mesh, P("fsdp")))


class _Embedder(nnx.Module):

  def __init__(self, keys, mesh):
    # 11 rows over 2 layer fragments: a 5-row bucket per layer fragment and a 1-row remainder in fragment 0.
    self.embedding = nnx.Param(_leaf(next(keys), (11, 8), mesh, P(None, "fsdp")))


class _Model(nnx.Module):
  """A tiny decoder: a scanned layer stack, a sharded vector and a bucketized embedding table."""

  def __init__(self, seed, mesh):
    keys = iter(jax.random.split(jax.random.PRNGKey(seed), 4))
    self.decoder = _Decoder(keys, mesh)
    self.token_embedder = _Embedder(keys, mesh)


def _train_state(seed, mesh):
  """A learner's train state as threaded DiLoCo holds it (the `nnx.split` state of a `TrainStateNNX`).

  Every leaf is offset by the seed, so the optimizer moments and step count differ from their initial values.
  """
  model = _Model(seed, mesh)
  _, state = nnx.split(train_state_nnx.TrainStateNNX(model, nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)))
  return jax.tree.map(lambda x: x + (seed + 1), state)


def _params(state):
  return nnx.state(state.model, nnx.Param)


def _abstract(tree):
  return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), tree)


def _assert_trees_equal(actual, expected):
  jax.tree.map(np.testing.assert_array_equal, actual, expected)


def _learner_ts(learner_id, order_key, stamp):
  """Learner `learner_id`'s timestamp after its step `order_key`, having applied the syncer steps through `stamp`."""
  vector = [UNINITIALIZED_STEP] * _NUM_LEARNERS + [stamp]
  vector[learner_id] = order_key
  totals = tuple(order_key * 1e6 / 3 if i == learner_id else 0.0 for i in range(_NUM_LEARNERS))
  return CompositeTimestamp(
      VectorTimestamp(tuple(vector)),
      fragment_tokens=(order_key * 1e6 / 7,) * _NUM_FRAGMENTS,
      fragment_steps=(order_key,) * _NUM_FRAGMENTS,
      total_tokens=totals,
  )


def _envelope(learner_id, order_key, stamp):
  return Envelope(learner_id, order_key, _learner_ts(learner_id, order_key, stamp))


def _meta(learner_id, s_ckpt):
  """Learner 0 checkpoints after sending key 10 (logged by `_snapshot`), learner 1 after sending key 7."""
  last_sent = (10, 7)[learner_id]
  return cc.LearnerCheckpointMeta(
      timestamp=_learner_ts(learner_id, last_sent, s_ckpt),
      syncer_seen_learner_step=last_sent - 2,
      last_sent_order_key=last_sent,
      local_step=last_sent + 1,
  )


class _GatedIterator:
  """A Grain-style iterator whose checkpoint write waits for `gate`, which holds an asynchronous save open."""

  def __init__(self):
    self.gate = threading.Event()

  async def save(self, directory):
    async def write():
      await asyncio.to_thread(self.gate.wait, _GATE_TIMEOUT_S)
      path = await directory.await_creation()
      await asyncio.to_thread((path / "position.json").write_text, "{}")

    return write()


class CoordinatedCheckpointingTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    """Builds the run and learner configs, the learners' train states and transfers, and the syncer's outer state."""
    super().setUpClass()
    cls.config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        **_THREADED_ARGS,
    )
    cls.learner_configs = [threaded_diloco.make_learner_config(cls.config, i) for i in range(_NUM_LEARNERS)]
    cls.learner_meshes = [_mesh(ids) for ids in _LEARNER_DEVICES]
    cls.states = [_train_state(i, mesh) for i, mesh in enumerate(cls.learner_meshes)]
    cls.transfers = [
        FragmentTransfer(FragmentedTreeManipulator.create(_params(state), _fragmenter_config()), _params(state))
        for state in cls.states
    ]
    cls.syncer_mesh = _mesh(_SYNCER_DEVICES)
    # Outer parameters and trace on the syncer's devices, and each learner's fragments on its own devices.
    cls.outer = cls._fragments(_params(cls.states[0]), cls.syncer_mesh)
    cls.trace = cls._fragments(_params(_train_state(7, cls.learner_meshes[0])), cls.syncer_mesh)
    cls.payloads = {
        (i, f): fragment
        for i, mesh in enumerate(cls.learner_meshes)
        for f, fragment in cls._fragments(_params(cls.states[i]), mesh, learner=i).items()
    }

  @classmethod
  def _fragments(cls, params, mesh, learner=0):
    return {f: move_fragment(cls.transfers[learner].extract(params, f), mesh) for f in range(_NUM_FRAGMENTS)}

  def setUp(self):
    super().setUp()
    self.root = self.create_tempdir().full_path

  def _outer_checkpointer(self, mesh=None, transfer=None, params=None, **config_updates):
    return cc.OuterSyncerCheckpointer(
        self.root,
        _NUM_LEARNERS,
        self.config.replace(**config_updates),
        transfer or self.transfers[0],
        _params(self.states[0]) if params is None else params,
        mesh or self.syncer_mesh,
    )

  def _learner_checkpointer(self, learner_id, **config_updates):
    config = self.learner_configs[learner_id].replace(**config_updates)
    return cc.LearnerCheckpointer(self.root, learner_id, config)

  def _snapshot(self, s_ckpt, omitted=(), with_log=False, flush=False, outer=None, trace=None):
    """A finalized snapshot at `s_ckpt`, from the real `CausalSnapshotManager`.

    With `with_log`, learner 0 sent keys 9 and 10 before checkpointing `s_ckpt` and the syncer consumed them after it,
    in quorums `s_ckpt + 1` (fragment 2) and `s_ckpt + 2` (fragment 0), so both are logged with copies of their
    fragments; learner 0 acks with key 11, learner 1 with key 8. With `flush` as well, training ends after quorum
    `s_ckpt + 1`, with learner 0 still pending. Otherwise every learner not omitted acks right away.
    """
    manager = CausalSnapshotManager(_NUM_LEARNERS, _PERIOD)
    for learner_id in omitted:
      manager.mark_learner_failed(learner_id)
    syncer_ts = CompositeTimestamp(
        VectorTimestamp((7, 6, s_ckpt)), fragment_id=2, total_tokens=(7e6 / 3, 6.5e6 / 3), metrics={"loss": 2.375}
    )
    self.assertEqual(manager.start_snapshot(syncer_ts, outer or self.outer, trace or self.trace), [])
    if with_log:
      arrivals = {0: _envelope(0, 9, s_ckpt - 1), 1: _envelope(1, 8, s_ckpt)}
      self.assertEqual(manager.record_quorum(s_ckpt + 1, 2, arrivals, {0: self.payloads[(0, 2)]}), [])
      if flush:
        completed = manager.flush_at_end_of_training()
        self.assertLen(completed, 1)
        return completed[0]
      self.assertEqual(
          manager.record_quorum(s_ckpt + 2, 0, {0: _envelope(0, 10, s_ckpt - 1)}, {0: self.payloads[(0, 0)]}), []
      )
      completed = manager.record_quorum(s_ckpt + 3, 1, {0: _envelope(0, 11, s_ckpt)}, {})
    else:
      acks = {i: _envelope(i, s_ckpt + 4, s_ckpt) for i in range(_NUM_LEARNERS) if i not in omitted}
      completed = manager.record_quorum(s_ckpt + 1, 1, acks, {})
    self.assertLen(completed, 1)
    return completed[0]

  def _populate(self, outer_steps, learner_steps):
    """Saves outer steps (step -> omitted learners) and each learner's steps, waiting until all are finalized."""
    for learner_id, steps in enumerate(learner_steps):
      with self._learner_checkpointer(learner_id) as learner:
        for step in steps:
          learner.save(step, self.states[learner_id], None, _meta(learner_id, step))
    with self._outer_checkpointer() as outer:
      for step, omitted in outer_steps.items():
        outer.save(self._snapshot(step, omitted))

  def _unfinalized(self, participant, step):
    """Leaves a step directory the way a save interrupted before Orbax finalized it does."""
    path = os.path.join(self.root, participant, f"{step}.orbax-checkpoint-tmp")
    os.makedirs(os.path.join(path, "items"))
    return path

  def _steps(self, participant):
    """The step directories of a participant (unfinalized ones have non-numeric names)."""
    return sorted(int(name) for name in os.listdir(os.path.join(self.root, participant)) if name.isdigit())

  def test_round_trip_restores_every_participant_exactly_and_rebuilds_the_replay_schedule(self):
    self.assertIsNone(cc.prepare_restart(self.root, _NUM_LEARNERS, self.config))
    snap = self._snapshot(4, with_log=True)
    metas = [_meta(i, 4) for i in range(_NUM_LEARNERS)]
    learners = [self._learner_checkpointer(i) for i in range(_NUM_LEARNERS)]
    try:
      # Each learner thread saves with its own checkpointer, concurrently with the others.
      with concurrent.futures.ThreadPoolExecutor(_NUM_LEARNERS) as pool:
        list(pool.map(lambda i: learners[i].save(4, self.states[i], None, metas[i]), range(_NUM_LEARNERS)))
      with self._outer_checkpointer() as outer:
        outer.save(snap)
    finally:
      for learner in learners:
        learner.close()

    # A restarted run, whose outer state lives on other devices.
    self.assertEqual(cc.prepare_restart(self.root, _NUM_LEARNERS, self.config), 4)
    restart_mesh = _mesh(_RESTART_SYNCER_DEVICES)
    with self._outer_checkpointer(mesh=restart_mesh) as outer:
      restored = outer.restore(4)
    self.assertEqual(restored.s_ckpt, 4)
    for actual, expected in ((restored.outer_params, self.outer), (restored.outer_trace, self.trace)):
      self.assertCountEqual(actual, range(_NUM_FRAGMENTS))
      for f in range(_NUM_FRAGMENTS):
        _assert_trees_equal(actual[f], expected[f])
        for value in actual[f].values():
          self.assertEqual(value.sharding.mesh, restart_mesh)
    self.assertEqual(restored.syncer_ts, snap.syncer_ts)  # Every counter and metric, exactly.
    self.assertEqual(dict(restored.ack_order_keys), {0: 11, 1: 8})
    self.assertEqual(restored.failed_learners, frozenset())
    self.assertEqual(restored.unacked_at_flush, frozenset())
    self.assertEqual([u.to_dict() for u in restored.inflight_log[0]], [u.to_dict() for u in snap.inflight_log[0]])
    self.assertEqual(restored.inflight_log[1], ())

    schedule = restored.replay_schedule(0, metas[0].last_sent_order_key)
    self.assertEqual(
        [(item.consumed_at_syncer_step, item.fragment_id, item.envelope.order_key) for item in schedule],
        [(5, 2, 9), (6, 0, 10)],
    )
    for item in schedule:
      payload = item.envelope.payload.materialize(item.fragment_id, restart_mesh)
      _assert_trees_equal(payload, self.payloads[(0, item.fragment_id)])
    self.assertEqual(restored.replay_schedule(1, metas[1].last_sent_order_key), [])
    with self.assertRaisesRegex(ValueError, "at or after its ack key 8"):  # Its ack is never sent before checkpointing.
      restored.replay_schedule(1, 8)
    InterThreadChannel(_NUM_LEARNERS).inject_replay_messages(0, [item.envelope for item in schedule])

    for i in range(_NUM_LEARNERS):
      with self._learner_checkpointer(i) as learner:
        state, meta = learner.restore(4, _abstract(self.states[i]), None)
      self.assertEqual(meta, metas[i])
      _assert_trees_equal(state, self.states[i])

  def test_warm_start_from_a_single_slice_checkpoint_and_outer_step_is_a_standard_params_checkpoint(self):
    # A single-slice MaxText checkpoint, saved by the trainer's checkpoint path.
    single_slice = os.path.join(self.root, "single_slice")
    manager = checkpointing.create_orbax_checkpoint_manager(single_slice, True, False, 1)
    checkpointing.save_checkpoint(manager, 10, self.states[1], config=self.learner_configs[1], force=True)
    manager.close()
    # A warm start: each learner loads it through `load_parameters_path`, as `setup_train_loop` does...
    _, warm = checkpointing.load_state_if_possible(
        None, None, f"{single_slice}/10/items", "", 1, _abstract(self.states[0]), maxtext_config=self.learner_configs[0]
    )
    _assert_trees_equal(warm, _params(self.states[1]))
    # ... and learner 0's startup handshake seeds the outer state with its fragments and a zero trace.
    outer = self._fragments(warm, self.syncer_mesh)
    zeros = {f: {k: jnp.zeros(v.shape, v.dtype, device=v.sharding) for k, v in frag.items()} for f, frag in outer.items()}
    with self._outer_checkpointer() as checkpointer:
      checkpointer.save(self._snapshot(4, outer=outer, trace=zeros))

    # Eval and decode read `outer/4` with the standard parameter loader, as an NNX state and as a Linen collection.
    loaded = checkpointing.load_params_from_path(f"{self.root}/outer/4", _abstract(_params(self.states[0])), 1)
    _assert_trees_equal(loaded, _params(self.states[1]))
    linen_abstract = {"params": nnx.to_pure_dict(_abstract(_params(self.states[0])))}
    loaded = checkpointing.load_params_from_path(f"{self.root}/outer/4/items", linen_abstract, 1)
    _assert_trees_equal(loaded, {"params": nnx.to_pure_dict(_params(self.states[1]))})

    with self._outer_checkpointer() as checkpointer:
      restored = checkpointer.restore(4)
    for f in range(_NUM_FRAGMENTS):
      _assert_trees_equal(restored.outer_params[f], outer[f])
      _assert_trees_equal(restored.outer_trace[f], zeros[f])
    # The saved tree does not depend on the fragmentation, but a coordinated restore keeps it: the replay log and the
    # learners' timestamps are per fragment.
    params = _params(self.states[0])
    other = FragmentTransfer(FragmentedTreeManipulator.create(params, _fragmenter_config(num_fragments=5)), params)
    with self._outer_checkpointer(transfer=other) as checkpointer:
      with self.assertRaisesRegex(ValueError, "has 3 fragments, not 5"):
        checkpointer.restore(4)

  def test_consistent_step_needs_every_learner_the_snapshot_did_not_omit(self):
    # Learner 1 failed before acking snapshot 12: it is omitted there and has no step 12 of its own.
    self._populate({4: (), 8: (), 12: (1,)}, [[4, 8, 12], [4, 8]])
    self.assertEqual(cc.discover_consistent_step(self.root, _NUM_LEARNERS), 12)
    self.assertEqual(cc.omitted_learners(self.root, 12), frozenset({1}))
    self.assertEqual(cc.omitted_learners(self.root, 8), frozenset())
    with self.assertRaisesRegex(ValueError, "has 2 learners, expected 3"):
      cc.discover_consistent_step(self.root, 3)

    # Had learner 1 acked snapshot 12, its interrupted (unfinalized) save of step 12 would not count.
    shutil.rmtree(self.root)
    self._populate({4: (), 8: (), 12: ()}, [[4, 8, 12], [4, 8]])
    self._unfinalized("learner_1", 12)
    self.assertEqual(cc.discover_consistent_step(self.root, _NUM_LEARNERS), 8)

    # No step is consistent while a learner that was not omitted has no checkpoint at all.
    shutil.rmtree(self.root)
    self._populate({4: ()}, [[4], []])
    self.assertIsNone(cc.discover_consistent_step(self.root, _NUM_LEARNERS))

  def test_cleanup_deletes_only_unfinalized_steps(self):
    self._populate({4: ()}, [[4], [4]])
    unfinalized = [self._unfinalized("outer", 8), self._unfinalized("learner_0", 8)]
    self.assertCountEqual([str(path) for path in cc.clean_up_incomplete_steps(self.root, _NUM_LEARNERS)], unfinalized)
    for participant in ("outer", "learner_0", "learner_1"):
      self.assertEqual(os.listdir(os.path.join(self.root, participant)), ["4"])
    with self._outer_checkpointer() as outer:
      _assert_trees_equal(outer.restore(4).outer_params[1], self.outer[1])
    with self._learner_checkpointer(1) as learner:
      _assert_trees_equal(learner.restore(4, _abstract(self.states[1]), None)[0], self.states[1])

  def test_restart_resumes_from_the_consistent_step_and_drops_the_abandoned_ones(self):
    # The previous run saved learner 0's step 12 but crashed before learner 1's and the syncer's were finalized.
    self._populate({4: (), 8: ()}, [[4, 8, 12], [4, 8]])
    self._unfinalized("outer", 12)
    self._unfinalized("learner_1", 12)
    with self._learner_checkpointer(0) as learner:
      with self.assertRaisesRegex(FileExistsError, "learner_0/12 already exists"):  # Orbax never overwrites a step.
        learner.save(12, self.states[0], None, _meta(0, 12))

    self.assertEqual(cc.prepare_restart(self.root, _NUM_LEARNERS, self.config), 8)
    for participant in ("outer", "learner_0", "learner_1"):
      self.assertCountEqual(os.listdir(os.path.join(self.root, participant)), ["4", "8"])
    # The resumed run saves step 12 again.
    with self._learner_checkpointer(0) as learner:
      learner.save(12, self.states[1], None, _meta(0, 12))
      learner.wait_until_finished()
      _assert_trees_equal(learner.restore(12, _abstract(self.states[1]), None)[0], self.states[1])

  def test_learners_grain_iterators_share_a_file_name_but_not_a_directory(self):
    iterators = [iter(grain.MapDataset.range(100).to_iter_dataset()) for _ in range(_NUM_LEARNERS)]
    for iterator, position in zip(iterators, (3, 7)):
      for _ in range(position):
        next(iterator)
    for i in range(_NUM_LEARNERS):
      with self._learner_checkpointer(i, dataset_type=DatasetType.GRAIN) as learner:
        learner.save(4, self.states[i], iterators[i], _meta(i, 4))
    # One controller: every learner's iterator writes the same file name, so a shared directory would lose one.
    for i in range(_NUM_LEARNERS):
      state_files = [
          name for name in os.listdir(os.path.join(self.root, f"learner_{i}/4/iter")) if name.endswith(".json")
      ]
      self.assertEqual(state_files, ["process_0-of-1.json"])

    fresh = [iter(grain.MapDataset.range(100).to_iter_dataset()) for _ in range(_NUM_LEARNERS)]
    for i in range(_NUM_LEARNERS):
      with self._learner_checkpointer(i, dataset_type=DatasetType.GRAIN) as learner:
        learner.restore(4, _abstract(self.states[i]), fresh[i])
    self.assertEqual([next(iterator) for iterator in fresh], [3, 7])

  def test_a_learner_restores_its_data_position_alone(self):
    iterator = iter(grain.MapDataset.range(100).to_iter_dataset())
    for _ in range(5):
      next(iterator)
    with self._learner_checkpointer(1, dataset_type=DatasetType.GRAIN) as learner:
      learner.save(4, self.states[1], iterator, _meta(1, 4))
    self.assertEqual((cc.finalized_learner_steps(self.root, 1), cc.finalized_learner_steps(self.root, 0)), ([4], []))
    # E.g. a learner that resumes from a peer's state, but reads its own shard on.
    fresh = iter(grain.MapDataset.range(100).to_iter_dataset())
    with self._learner_checkpointer(1, dataset_type=DatasetType.GRAIN) as learner:
      self.assertTrue(learner.restore_data_iterator(4, fresh))
    self.assertEqual(next(fresh), 5)
    with self._learner_checkpointer(1) as learner:  # Synthetic data has no saved position.
      self.assertFalse(learner.restore_data_iterator(4, fresh))
    self.assertEqual(next(fresh), 6)

  def test_syncer_and_learner_threads_save_concurrently(self):
    steps = tuple(range(_PERIOD, 9 * _PERIOD, _PERIOD))
    learners = [self._learner_checkpointer(i) for i in range(_NUM_LEARNERS)]
    outer = self._outer_checkpointer()
    barrier = threading.Barrier(_NUM_LEARNERS + 1, timeout=_BARRIER_TIMEOUT_S)  # Every round's saves start together.

    def save_learner(i):
      for step in steps:
        barrier.wait()
        learners[i].save(step, self.states[i], None, _meta(i, step))

    def save_outer():
      for step in steps:
        barrier.wait()
        outer.save(self._snapshot(step))

    try:
      with concurrent.futures.ThreadPoolExecutor(_NUM_LEARNERS + 1) as pool:
        futures = [pool.submit(save_learner, i) for i in range(_NUM_LEARNERS)] + [pool.submit(save_outer)]
        for future in futures:
          future.result()
    finally:
      for checkpointer in learners + [outer]:
        checkpointer.close()

    self.assertEqual(cc.discover_consistent_step(self.root, _NUM_LEARNERS), steps[-1])
    with self._outer_checkpointer() as outer:
      for step in steps:
        _assert_trees_equal(outer.restore(step).outer_params, self.outer)
    for i in range(_NUM_LEARNERS):
      with self._learner_checkpointer(i) as learner:
        for step in steps:
          state, meta = learner.restore(step, _abstract(self.states[i]), None)
          _assert_trees_equal(state, self.states[i])
          self.assertEqual(meta, _meta(i, step))

  def test_old_steps_are_deleted_in_every_directory_once_newer_steps_are_consistent(self):
    # Learners save a step before its snapshot completes: under a keep-1 policy of their own, they would delete step 4
    # before the syncer saves it, and no step would ever be consistent.
    for i in range(_NUM_LEARNERS):
      with self._learner_checkpointer(i, max_num_checkpoints_to_keep=1) as learner:
        for step in (4, 8, 12):
          learner.save(step, self.states[i], None, _meta(i, step))
    with self._outer_checkpointer(max_num_checkpoints_to_keep=1) as outer:
      outer.save(self._snapshot(4))
      outer.wait_until_finished()
      self.assertEqual(cc.discover_consistent_step(self.root, _NUM_LEARNERS), 4)
      outer.save(self._snapshot(8))  # Step 4 is still the only consistent step when this save starts.
      self.assertEqual(self._steps("learner_0"), [4, 8, 12])
    # Once step 8 is finalized (here, on close), the steps older than it go, in every directory.
    self.assertEqual(self._steps("outer"), [8])
    for i in range(_NUM_LEARNERS):
      self.assertEqual(self._steps(f"learner_{i}"), [8, 12])
    self.assertEqual(cc.prepare_restart(self.root, _NUM_LEARNERS, self.config), 8)
    for i in range(_NUM_LEARNERS):
      self.assertEqual(self._steps(f"learner_{i}"), [8])

  def test_restart_deletes_no_finalized_outer_step(self):
    # Learner 1's checkpoint at step 8 was never finalized, although the snapshot at step 8 was saved.
    self._populate({4: (), 8: ()}, [[4, 8], [4]])
    with self.assertRaisesRegex(RuntimeError, r"Outer steps \[8\] .* newest consistent step is 4\. Nothing was deleted"):
      cc.prepare_restart(self.root, _NUM_LEARNERS, self.config)
    self.assertEqual([self._steps(p) for p in ("outer", "learner_0", "learner_1")], [[4, 8], [4, 8], [4]])

    shutil.rmtree(self.root)
    self._populate({4: ()}, [[4], []])
    with self.assertRaisesRegex(RuntimeError, r"no step is consistent\. Nothing was deleted: .* resume from scratch"):
      cc.prepare_restart(self.root, _NUM_LEARNERS, self.config)
    self.assertEqual([self._steps(p) for p in ("outer", "learner_0")], [[4], [4]])

  def test_a_finalized_step_without_readable_metadata_is_reported(self):
    # An interrupted deletion on a local file system can leave a step directory without its metadata files, or empty.
    self._populate({4: (), 8: ()}, [[4, 8], [4, 8]])
    step_directory = os.path.join(self.root, "outer", "8")
    for name in os.listdir(step_directory):
      if os.path.isfile(os.path.join(step_directory, name)):
        os.remove(os.path.join(step_directory, name))
    for _ in range(2):
      with self.assertRaisesRegex(ValueError, "outer/8 is a finalized checkpoint step without readable Decoupled"):
        cc.prepare_restart(self.root, _NUM_LEARNERS, self.config)
      shutil.rmtree(step_directory)
      os.makedirs(step_directory)

  def test_replay_log_restores_on_a_mesh_of_another_shape(self):
    with self._outer_checkpointer() as outer:
      outer.save(self._snapshot(4, with_log=True))
    # A restart whose learners and syncer have 4 devices: another 1-D transfer order for the same fragments.
    mesh = _mesh((0, 1, 2, 3))
    params = _params(_train_state(0, mesh))  # Learner 0's parameters, on 4 devices.
    transfer = FragmentTransfer(FragmentedTreeManipulator.create(params, _fragmenter_config()), params)
    self.assertFalse(transfer.same_layout_as(self.transfers[0]))
    with self._outer_checkpointer(mesh=mesh, transfer=transfer, params=params) as outer:
      restored = outer.restore(4)
    for f in range(_NUM_FRAGMENTS):
      _assert_trees_equal(restored.outer_params[f], transfer.extract(params, f))
    schedule = restored.replay_schedule(0, 10)
    self.assertEqual([item.fragment_id for item in schedule], [2, 0])
    for item in schedule:  # Learner 0's logged fragments, in the new layout.
      _assert_trees_equal(
          item.envelope.payload.materialize(item.fragment_id, mesh), transfer.extract(params, item.fragment_id)
      )

  def test_a_flushed_snapshot_omits_pending_learners_without_a_finalized_checkpoint(self):
    # Training ended while learner 0 was pending in the snapshot at step 4; it checkpointed step 4 as it stopped.
    self._populate({}, [[4], [4]])
    with self._outer_checkpointer() as outer:
      outer.save(self._snapshot(4, with_log=True, flush=True))
    with self._outer_checkpointer() as outer:
      restored = outer.restore(4)
    self.assertEqual((restored.unacked_at_flush, restored.failed_learners), (frozenset({0}), frozenset()))
    schedule = restored.replay_schedule(0, 9)  # Checked without an ack key.
    self.assertEqual([(item.consumed_at_syncer_step, item.envelope.order_key) for item in schedule], [(5, 9)])
    self.assertEqual(cc.discover_consistent_step(self.root, _NUM_LEARNERS), 4)

    # Had learner 0 never checkpointed step 4, the snapshot omits it: the same cut as learner 0 failing at step 4.
    shutil.rmtree(self.root)
    self._populate({}, [[], [4]])
    with self._outer_checkpointer() as outer:
      outer.save(self._snapshot(4, with_log=True, flush=True))
    self.assertEqual(cc.omitted_learners(self.root, 4), frozenset({0}))
    self.assertEqual(cc.discover_consistent_step(self.root, _NUM_LEARNERS), 4)
    with self._outer_checkpointer() as outer:
      restored = outer.restore(4)
    self.assertEqual((restored.unacked_at_flush, restored.inflight_log[0]), (frozenset(), ()))

  def test_emergency_checkpointing_is_rejected(self):
    for flag in ("enable_emergency_checkpoint", "enable_multi_tier_checkpointing"):
      with self.assertRaisesRegex(ValueError, "not emergency checkpointing"):
        self._learner_checkpointer(0, **{flag: True})
    # MaxText's emergency managers would not store a learner's metadata.
    manager = mock.create_autospec(checkpointing.EmergencyCheckpointManager, instance=True)
    with self.assertRaisesRegex(ValueError, "custom_metadata needs the Orbax v1 Checkpointer"):
      checkpointing.save_checkpoint(manager, 4, {}, custom_metadata={cc.METADATA_KEY: {}})

  def test_locked_loads_run_alongside_concurrent_saves(self):
    self._populate({4: ()}, [[], []])
    abstract = _abstract(_params(self.states[0]))
    steps = tuple(range(2 * _PERIOD, 10 * _PERIOD, _PERIOD))
    learners = [self._learner_checkpointer(i) for i in range(_NUM_LEARNERS)]
    stop = threading.Event()

    def load():  # E.g. a learner's `load_parameters_path` warm start in `setup_train_loop`.
      loads = 0
      while not stop.is_set():
        with cc.orbax_process_lock():
          loaded = checkpointing.load_params_from_path(f"{self.root}/outer/4", abstract, 1)
        _assert_trees_equal(loaded, _params(self.states[0]))
        loads += 1
      return loads

    def save(i):
      for step in steps:
        learners[i].save(step, self.states[i], None, _meta(i, step))

    try:
      with concurrent.futures.ThreadPoolExecutor(_NUM_LEARNERS + 1) as pool:
        loader = pool.submit(load)
        try:
          for future in [pool.submit(save, i) for i in range(_NUM_LEARNERS)]:
            future.result()
        finally:
          stop.set()
        self.assertGreater(loader.result(), 0)
    finally:
      for learner in learners:
        learner.close()
    for i in range(_NUM_LEARNERS):
      with self._learner_checkpointer(i) as learner:
        for step in steps:
          _assert_trees_equal(learner.restore(step, _abstract(self.states[i]), None)[0], self.states[i])

  def test_a_pending_background_write_does_not_block_other_saves(self):
    iterator = _GatedIterator()
    with self._learner_checkpointer(0, dataset_type=DatasetType.GRAIN) as slow, self._learner_checkpointer(1) as fast:
      slow.save(4, self.states[0], iterator, _meta(0, 4))  # Its background write waits for the gate.
      # Learner 0's next save waits for that write, without holding the Orbax lock meanwhile...
      second = threading.Thread(target=slow.save, args=(8, self.states[0], iterator, _meta(0, 8)))
      second.start()
      try:
        time.sleep(1.0)  # Lets it reach that wait.
        start = time.monotonic()
        fast.save(4, self.states[1], None, _meta(1, 4))  # ... so learner 1 saves and finalizes its step.
        fast.wait_until_finished()
        elapsed = time.monotonic() - start
        self.assertFalse(iterator.gate.is_set())
      finally:
        iterator.gate.set()
        second.join()
    self.assertLess(elapsed, _GATE_TIMEOUT_S / 2)
    self.assertEqual(self._steps("learner_0"), [4, 8])

  def test_save_returns_before_the_step_is_finalized(self):
    iterator = _GatedIterator()
    with self._learner_checkpointer(0, dataset_type=DatasetType.GRAIN) as learner:
      learner.save(4, self.states[0], iterator, _meta(0, 4))
      # The iterator's write is still waiting, so Orbax has not finalized (renamed) the step directory.
      self.assertFalse(os.path.exists(os.path.join(self.root, "learner_0", "4")))
      iterator.gate.set()
      learner.wait_until_finished()
    self.assertTrue(os.path.exists(os.path.join(self.root, "learner_0", "4", "iter", "position.json")))


if __name__ == "__main__":
  absltest.main()
