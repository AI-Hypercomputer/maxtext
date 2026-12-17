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

"""Unit tests for the coordinated checkpoints and restarts of threaded DiLoCo (`enable_checkpointing`).

Runs train.py on the CPU devices with real Orbax saves, and checks what every participant saved against what it held.
"""

import asyncio
import collections
import concurrent.futures
import contextlib
import os
import shutil
import tempfile
import threading
import types
from unittest import mock

from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from orbax.checkpoint._src.path import atomicity

from maxtext.common import checkpointing
from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.decoupled import coordinated_checkpointing
from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled import syncer_mesh
from maxtext.trainers.diloco.decoupled.deferred_message import MaterializedMessage
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig, MinimumReadyLearnerPolicy
from maxtext.trainers.diloco.decoupled.peer_recovery import PeerRecoveryCoordinator
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, INITIAL_STEP, UNINITIALIZED_STEP
from maxtext.trainers.diloco.decoupled.timestamps import VectorTimestamp
from maxtext.trainers.pre_train.train import main as train_main
from tests.unit.threaded_diloco_recovery_test import _argv as _recovery_argv
from tests.unit.threaded_diloco_syncer_test import _fake_tpu_slices, _syncer_argv, _syncer_overrides
from tests.unit.threaded_diloco_test import _config, _train_argv

_TIMEOUT_SECONDS = 60  # Transport timeout and test gates: a broken run fails the test instead of hanging it.
_NUM_FRAGMENTS = 3
_LOCKSTEP = (
    f"num_diloco_fragments={_NUM_FRAGMENTS}",
    "diloco_sync_period=3",  # One step between sends.
    "checkpoint_period=2",
    f"threaded_diloco_transport_timeout_seconds={_TIMEOUT_SECONDS}",
)
_MINIMUM_READY = (
    *_LOCKSTEP,
    "diloco_policy=minimum_ready",
    "diloco_endpoint_mode=pull",
    "diloco_min_ready_learners=1",
    "num_communication_overlapping_steps=1",
    "diloco_grace_window_max_seconds=0.01",
)


def _host_leaves(tree):
  """Host copies of the leaves of `tree`; PRNG keys (e.g. a train state's dropout key) as their key data."""
  leaves = jax.tree.leaves(tree)
  keys = [jax.random.key_data(x) if jnp.issubdtype(x.dtype, jax.dtypes.prng_key) else x for x in leaves]
  return [np.asarray(jax.device_get(x)) for x in keys]


def _same_leaves(a, b):
  return len(a) == len(b) and all(x.dtype == y.dtype and x.tobytes() == y.tobytes() for x, y in zip(a, b))


def _abstract(tree):
  return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), tree)


def _learner_of(checkpointer):
  return int(checkpointer.directory.name.rsplit("_", 1)[1])


def _steps(directory):
  """The finalized steps of a participant's directory (unfinalized ones have non-numeric names)."""
  return sorted(int(name) for name in os.listdir(directory) if name.isdigit())


class _Crash(Exception):
  """Stands for the failure of a whole run (e.g. a preemption), after which it restarts."""


class _Run:
  """Runs train.py with threaded DiLoCo and coordinated checkpoints, and records what the participants did.

  `gated_learner` (if any) starts each step after its first only once the syncer has decided P + 1 more outer steps
  (or completed its budget), so it falls more than a sync cycle behind and catches up every time. `held_learner` =
  (learner, call, decisions) holds that learner's train step call until the syncer has decided that many outer steps.
  `late_sender` (if any) sends its first update only once the syncer has decided outer steps 0 to 3, which then waits
  for it to catch up
  before deciding outer step 4: its first update is in flight at snapshot 2, which it saves before its catch-up, and
  its next one acks snapshot 2 but not snapshot 4 (outer step 5 waits for it). With `crash`, the syncer fails right
  after a decision that
  completes a snapshot, once its save is finalized. `peer_recovery_at` = (learner, call) makes that learner need a peer
  recovery at that train step call, and with `crash_in_recovery` its recovery fails the run once the syncer has saved
  a snapshot that omits it. `hold_for` (if any) is a learner the others wait for, at their step boundaries (applying
  updates and serving recoveries as when blocked), until it has rejoined from a peer and sent an update. With
  `slow_finalize` = (learner, step), that learner's checkpoint of that step is finalized only once the syncer waits for
  it to save the snapshot, or has saved it without.

  Attributes:
    decisions: Every quorum decision, in order.
    events: Learner -> in order, ("step",) per train step, ("send", key) per send, ("apply", key) per applied update
      and ("save", step, meta) per learner checkpoint.
    saves: (learner, step) -> (abstract train state, host leaves of it, learner config) at its save.
    setups: (Orbax lock held, setup lock held) per `setup_train_loop` call.
    delivered: Outer step -> (its fragment, host copy of the result learner 0 got).
    initial, final: Learner -> host leaves of its parameters at its first train step, at the end.
    transfer, abstract_params: Learner 0's transfer and the layout of its parameters.
    ends: In order, ("learner", i) once learner i's thread is done (its saves finalized), ("save_flushed",) once the
      syncer saves its flushed snapshots.
    metrics: (learner, step) -> host leaves of the step's metrics.
    outer_state: (fragment, target) -> host leaves of the syncer's final outer parameters and trace.
    outer_saves: (step, omitted learners) per finalized outer step.
    stranded: Outer steps finalized before the checkpoint of their step of a learner they keep.
    data_restores: (learner, step) per data iterator restored alone.
    restored_ts, replays: What the syncer policy was restored with.
    recoveries: (learner, donor) per peer recovery.
    resumes: (learner, whether it overwrote its parameters with the restored outer ones) per restored learner.
    resumed_params: Learner -> host leaves of its parameters once restored.
  """

  def __init__(
      self,
      test,
      output_dir=None,
      gated_learner=None,
      held_learner=None,
      late_sender=None,
      crash=False,
      peer_recovery_at=None,
      crash_in_recovery=False,
      hold_for=None,
      slow_finalize=None,
  ):
    self._test = test
    self.output_dir = output_dir or test.output_dir
    self._gated_learner = gated_learner
    self._held_learner = held_learner
    self._late_sender = late_sender
    self._crash = crash
    self._peer_recovery_at = peer_recovery_at
    self._crash_in_recovery = crash_in_recovery
    self._hold_for = hold_for
    self._slow_finalize = slow_finalize
    self._snapshot_waiting = False  # The syncer waits for the slow learner's checkpoint.
    self._rejoined, self._sent_since_rejoining = set(), set()
    self._cv = threading.Condition()
    self._budget_done = False
    self._init_lock = None  # The learners' setup lock.
    self.decisions, self.events, self.saves, self.setups = [], collections.defaultdict(list), {}, []
    self.ends = []
    self.delivered, self.initial, self.final, self.transfer, self.abstract_params = {}, {}, {}, None, None
    self.metrics, self.outer_state, self.outer_saves, self.recoveries = {}, {}, [], []
    self.restored_ts, self.replays, self.resumes, self.resumed_params = None, None, [], {}
    self.stranded, self.data_restores = [], []

  def _wait_for_decisions(self, num_more):
    with self._cv:
      target = len(self.decisions) + num_more
      self._cv.wait_for(lambda: len(self.decisions) >= target or self._budget_done, timeout=_TIMEOUT_SECONDS)

  def _wait_for_outer_save(self, predicate):
    """Waits until a finalized outer step (step, omitted learners) satisfies `predicate`; raises if none does."""
    with self._cv:
      if not self._cv.wait_for(lambda: any(predicate(*save) for save in self.outer_saves), timeout=_TIMEOUT_SECONDS):
        raise TimeoutError(f"No saved outer step satisfies the predicate: {self.outer_saves}.")

  def _patches(self):
    """Yields (target, name, replacement) of every patch of the run."""
    real_jit, real_setup = (
        threaded_diloco.train_utils.jit_train_and_eval_step,
        threaded_diloco.train_utils.setup_train_loop,
    )
    real_apply, real_send = threaded_diloco._TrainLoop._apply, threaded_diloco._TrainLoop._send  # pylint: disable=protected-access
    real_select, real_save = (
        policy_lib.SyncerPolicyBase.select_next_quorum,
        coordinated_checkpointing.LearnerCheckpointer.save,
    )
    real_deliver, real_train = threaded_diloco.OuterSyncer._deliver, threaded_diloco._TrainLoop._train  # pylint: disable=protected-access
    real_learner_run, real_save_flushed = threaded_diloco.Learner.run, threaded_diloco.SyncerSnapshots.save_flushed
    real_write, real_syncer_run = threaded_diloco._TrainLoop._write_metrics, threaded_diloco.OuterSyncer.run  # pylint: disable=protected-access
    real_outer_save = coordinated_checkpointing.OuterSyncerCheckpointer.save
    real_save_completed = threaded_diloco.SyncerSnapshots._save  # pylint: disable=protected-access
    real_restore, real_recover = policy_lib.SyncerPolicyBase.restore, PeerRecoveryCoordinator.recover
    real_restored_state, real_resume = policy_lib.restored_learner_state, threaded_diloco.Learner._resume  # pylint: disable=protected-access
    real_receive, real_rejoin = threaded_diloco._TrainLoop._receive, threaded_diloco.Learner._rejoin  # pylint: disable=protected-access
    real_wait = threaded_diloco.SyncerSnapshots._wait_for_learner_checkpoints  # pylint: disable=protected-access
    real_finalize, real_restore_data = (
        atomicity.AtomicRenameTemporaryPath.finalize,
        coordinated_checkpointing.LearnerCheckpointer.restore_data_iterator,
    )

    def setup_train_loop(config, *args, **kwargs):
      orbax_lock = coordinated_checkpointing._ORBAX_LOCK._is_owned()  # pylint: disable=protected-access
      self.setups.append((orbax_lock, self._init_lock.locked()))  # Only the calling thread can hold it here.
      return real_setup(config, *args, **kwargs)

    def jit_train_and_eval_step(config, *args, **kwargs):
      p_train, p_eval = real_jit(config, *args, **kwargs)
      idx = config.data_replica_index

      def train_step(state, batch):
        events = self.events[idx]
        if idx not in self.initial:
          self.initial[idx] = _host_leaves(nnx.state(state.model, nnx.Param))
        if idx == self._gated_learner and any(event[0] == "step" for event in events):
          self._wait_for_decisions(_NUM_FRAGMENTS + 1)
        if self._held_learner is not None and self._held_learner[:2] == (idx, sum(e[0] == "step" for e in events)):
          with self._cv:
            target = self._held_learner[2]
            self._cv.wait_for(lambda: len(self.decisions) >= target or self._budget_done, timeout=_TIMEOUT_SECONDS)
        if self._peer_recovery_at == (idx, sum(event[0] == "step" for event in events)):
          raise threaded_diloco._PeerRecoveryNeeded(f"Learner {idx} needs a peer recovery (injected).")  # pylint: disable=protected-access
        events.append(("step",))
        return p_train(state, batch)

      return train_step, p_eval

    def apply(loop, envelope, prefetch_future):
      with self._cv:
        self.events[loop.learner.learner_idx].append(("apply", envelope.order_key))
        self._cv.notify_all()
      return real_apply(loop, envelope, prefetch_future)

    def send(loop, step_metrics):
      idx = loop.learner.learner_idx
      if idx == self._late_sender and not any(event[0] == "send" for event in self.events[idx]):
        with self._cv:
          self._cv.wait_for(lambda: len(self.decisions) >= 4, timeout=_TIMEOUT_SECONDS)
      key = loop.ts.vector_ts.learner_step(idx)
      real_send(loop, step_metrics)
      with self._cv:
        self.events[idx].append(("send", key))  # Once in the syncer's mailbox.
        if idx in self._rejoined:
          self._sent_since_rejoining.add(idx)
        self._cv.notify_all()

    def select(policy, syncer_ts, timeout=None):
      late = self._late_sender
      if late is not None and len(self.decisions) == 4:  # Outer step 4 waits for the late sender's catch-up.
        with self._cv:
          self._cv.wait_for(lambda: any(e[0] == "apply" for e in self.events[late]), timeout=_TIMEOUT_SECONDS)
      if late is not None and len(self.decisions) == 5:  # Outer step 5 waits for its next update, its ack.
        with self._cv:
          self._cv.wait_for(lambda: sum(e[0] == "send" for e in self.events[late]) >= 2, timeout=_TIMEOUT_SECONDS)
      decision = real_select(policy, syncer_ts, timeout=timeout)
      with self._cv:
        self.decisions.append(decision)
        self._budget_done = policy.is_complete(decision.syncer_ts)
        self._cv.notify_all()
      return decision

    def save(checkpointer, step, state, data_iterator, meta):
      idx = _learner_of(checkpointer)
      self.events[idx].append(("save", step, meta))
      self.saves[(idx, step)] = (_abstract(state), _host_leaves(state), checkpointer._config)  # pylint: disable=protected-access
      return real_save(checkpointer, step, state, data_iterator, meta)

    def learner_run(learner):
      try:
        real_learner_run(learner)
      finally:
        with self._cv:
          self.ends.append(("learner", learner.learner_idx))

    def save_flushed(snapshots):
      with self._cv:
        self.ends.append(("save_flushed",))
      return real_save_flushed(snapshots)

    def deliver(syncer, learner_idx, envelope):
      if learner_idx == 0:
        self.delivered[envelope.order_key] = (envelope.timestamp.fragment_id, _host_leaves(envelope.payload))
      return real_deliver(syncer, learner_idx, envelope)

    def train(loop, prefetch_future):
      real_train(loop, prefetch_future)
      idx = loop.learner.learner_idx
      self.final[idx] = _host_leaves(loop._params())  # pylint: disable=protected-access
      if idx == 0:
        self.transfer, self.abstract_params = loop.transfer, _abstract(loop._params())  # pylint: disable=protected-access

    def write_metrics(loop, metrics, step, is_training, run_step=None):
      if is_training:
        self.metrics[(loop.learner.learner_idx, step)] = _host_leaves(metrics)
      return real_write(loop, metrics, step, is_training, run_step)

    def syncer_run(syncer):
      real_syncer_run(syncer)
      for key, outer in syncer._outer.items():  # pylint: disable=protected-access
        self.outer_state[key] = (_host_leaves(outer), _host_leaves(syncer._trace[key]))  # pylint: disable=protected-access

    def outer_save(checkpointer, snap):
      step = snap.s_ckpt
      real_outer_save(checkpointer, snap)
      checkpointer.wait_until_finished()
      omitted = coordinated_checkpointing.omitted_learners(self.checkpoint_dir, step)
      kept = [i for i in range(len(snap.inflight_log)) if i not in omitted]
      if any(step not in coordinated_checkpointing.finalized_learner_steps(self.checkpoint_dir, i) for i in kept):
        self.stranded.append(step)
      with self._cv:
        self.outer_saves.append((step, coordinated_checkpointing.omitted_learners(self.checkpoint_dir, step)))
        self._cv.notify_all()

    def save_completed(snapshots, completed):
      real_save_completed(snapshots, completed)
      if self._crash and completed:  # On the syncer's decision thread.
        self._wait_for_outer_save(lambda step, _: step == completed[-1].s_ckpt)
        raise _Crash(f"The run fails after saving outer step {completed[-1].s_ckpt}.")

    def restore(policy, syncer_ts, replays):
      self.restored_ts, self.replays = syncer_ts, {i: list(items) for i, items in replays.items()}
      return real_restore(policy, syncer_ts, replays)

    def recover(coordinator, policy, *args, **kwargs):
      if self._crash_in_recovery:
        self._wait_for_outer_save(lambda _, omitted: policy.learner_id in omitted)
        raise _Crash(f"The run fails while learner {policy.learner_id} recovers.")
      result = real_recover(coordinator, policy, *args, **kwargs)
      self.recoveries.append((policy.learner_id, result.snapshot.donor_id))
      return result

    def receive(loop, prefetch_future):
      result = real_receive(loop, prefetch_future)
      held = self._hold_for not in (None, loop.learner.learner_idx)
      while held and result.may_start_next_step and loop.learner.channel.abort_cause is None:
        with self._cv:
          if self._hold_for in self._sent_since_rejoining:
            break
          self._cv.wait(0.05)
        result = real_receive(loop, prefetch_future)  # Applies new updates and serves, as when blocked.
      return result

    def wait_for_learner_checkpoints(snapshots, snap):
      if self._slow_finalize is not None and snap.s_ckpt == self._slow_finalize[1]:
        with self._cv:
          self._snapshot_waiting = True
          self._cv.notify_all()
      return real_wait(snapshots, snap)

    def saved_or_waited_for(step):
      with self._cv:
        self._cv.wait_for(
            lambda: self._snapshot_waiting or any(s == step for s, _ in self.outer_saves), timeout=_TIMEOUT_SECONDS
        )

    async def finalize(path):
      if self._slow_finalize is not None and str(path.get_final()).endswith(
          f"learner_{self._slow_finalize[0]}/{self._slow_finalize[1]}"
      ):
        await asyncio.to_thread(saved_or_waited_for, self._slow_finalize[1])
      return await real_finalize(path)

    def restore_data_iterator(checkpointer, step, data_iterator):
      self.data_restores.append((_learner_of(checkpointer), step))
      return real_restore_data(checkpointer, step, data_iterator)

    def rejoin(learner):
      real_rejoin(learner)
      with self._cv:
        self._rejoined.add(learner.learner_idx)
        self._cv.notify_all()

    def restored_learner_state(saved, learner_id, syncer_ts):
      state, overwrite = real_restored_state(saved, learner_id, syncer_ts)
      self.resumes.append((learner_id, overwrite))
      return state, overwrite

    def resume(learner, meta, state, manipulator):
      start = real_resume(learner, meta, state, manipulator)
      self.resumed_params[learner.learner_idx] = _host_leaves(nnx.state(state.model, nnx.Param))
      return start

    yield from (
        (threaded_diloco._TrainLoop, "_write_metrics", write_metrics),  # pylint: disable=protected-access
        (threaded_diloco.OuterSyncer, "run", syncer_run),
        (coordinated_checkpointing.OuterSyncerCheckpointer, "save", outer_save),
        (threaded_diloco.SyncerSnapshots, "_save", save_completed),
        (policy_lib.SyncerPolicyBase, "restore", restore),
        (PeerRecoveryCoordinator, "recover", recover),
        (policy_lib, "restored_learner_state", restored_learner_state),
        (threaded_diloco._TrainLoop, "_receive", receive),  # pylint: disable=protected-access
        (threaded_diloco.Learner, "_rejoin", rejoin),  # pylint: disable=protected-access
        (threaded_diloco.SyncerSnapshots, "_wait_for_learner_checkpoints", wait_for_learner_checkpoints),
        (atomicity.AtomicRenameTemporaryPath, "finalize", finalize),
        (coordinated_checkpointing.LearnerCheckpointer, "restore_data_iterator", restore_data_iterator),
        (threaded_diloco.Learner, "_resume", resume),
        (threaded_diloco.Learner, "run", learner_run),
        (threaded_diloco.SyncerSnapshots, "save_flushed", save_flushed),
        (threaded_diloco.OuterSyncer, "_deliver", deliver),
        (threaded_diloco._TrainLoop, "_train", train),  # pylint: disable=protected-access
        (threaded_diloco.train_utils, "setup_train_loop", setup_train_loop),
        (threaded_diloco.train_utils, "jit_train_and_eval_step", jit_train_and_eval_step),
        (threaded_diloco._TrainLoop, "_apply", apply),  # pylint: disable=protected-access
        (threaded_diloco._TrainLoop, "_send", send),  # pylint: disable=protected-access
        (policy_lib.SyncerPolicyBase, "select_next_quorum", select),
        (coordinated_checkpointing.LearnerCheckpointer, "save", save),
    )

  def run(self, *extra, argv=None, enable_checkpointing=True):
    """Trains with `argv` (by default the test argv) plus `extra`; returns self."""
    real_learner_init = threaded_diloco.Learner.__init__

    def learner_init(learner, *args):
      real_learner_init(learner, *args)
      self._init_lock = learner.init_lock

    with contextlib.ExitStack() as stack:
      stack.enter_context(mock.patch.object(threaded_diloco.Learner, "__init__", learner_init))
      for target, name, replacement in self._patches():
        stack.enter_context(mock.patch.object(target, name, replacement))
      argv = argv or _train_argv(self.output_dir)
      train_main((*argv, f"enable_checkpointing={str(enable_checkpointing).lower()}", *extra))
    return self

  @property
  def checkpoint_dir(self):
    return f"{self.output_dir}/threaded_diloco_unit/checkpoints"


def _skip_unless_four_devices(test):
  if jax.device_count() < 4:  # Two learners of >= 2 devices each (CI runs on 4 CPU devices).
    test.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")


class ConfigTest(parameterized.TestCase):

  def test_learners_create_no_saver_of_their_own(self):
    _skip_unless_four_devices(self)
    config = _config(enable_checkpointing=True, checkpoint_period=2)
    learner_config = threaded_diloco.make_learner_config(config, 1)
    self.assertFalse(learner_config.enable_checkpointing)  # setup_train_loop creates no checkpointer of its own.
    self.assertEqual(learner_config.checkpoint_dir, config.checkpoint_dir)

  def test_dedicated_syncer_slices_need_the_learner_mesh_shape(self):
    _skip_unless_four_devices(self)
    # Stacked cells of one device each, like the one-device learners.
    _config(enable_checkpointing=True, **_syncer_overrides("stacked"))
    # A two-device slice for one-device learners: its transfer layout is not theirs.
    with self.assertRaisesRegex(ValueError, r"enable_checkpointing needs dedicated syncer slices with the learner mesh"):
      _config(enable_checkpointing=True, **_syncer_overrides("single"))
    _config(enable_checkpointing=False, **_syncer_overrides("single"))


class LearnerSaveTest(parameterized.TestCase):
  """Every learner saves each snapshot step it crosses, as of that step, and the save restores exactly."""

  def setUp(self):
    super().setUp()
    _skip_unless_four_devices(self)
    self.output_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.output_dir, ignore_errors=True)

  def _check_saves(self, run, learner):
    """Checks learner's saves against what it applied and sent before each; returns (step, state step) per save."""
    events = run.events[learner]
    saves = []
    for position, event in enumerate(events):
      if event[0] != "save":
        continue
      _, step, meta = event
      before, after = events[:position], events[position + 1 :]
      applied = [e[1] for e in before if e[0] == "apply"]
      sent = [e[1] for e in before if e[0] == "send"]
      last_applied = applied[-1] if applied else INITIAL_STEP
      self.assertLessEqual(max(applied, default=INITIAL_STEP), step)  # No later update before its save.
      self.assertEqual(meta.timestamp.vector_ts.syncer_step, last_applied)
      self.assertEqual(meta.last_sent_order_key, sent[-1] if sent else UNINITIALIZED_STEP)
      self.assertEqual(meta.local_step, sum(e[0] == "step" for e in before))
      if last_applied < step:  # Saved before a catch-up that skips the step, or as the learner stops without it.
        next_applied = [e[1] for e in after if e[0] == "apply"][:1]
        self.assertTrue(not next_applied or next_applied[0] > last_applied + 1, (learner, step, events))
      saves.append((step, last_applied))
      # The checkpoint restores the state and meta the learner saved, bitwise.
      abstract, leaves, config = run.saves[(learner, step)]
      with coordinated_checkpointing.LearnerCheckpointer(run.checkpoint_dir, learner, config) as checkpointer:
        state, restored_meta = checkpointer.restore(step, abstract, None)
      self.assertTrue(_same_leaves(_host_leaves(state), leaves), (learner, step))
      self.assertEqual(restored_meta, meta)
    return saves

  def test_lockstep_learners_save_every_snapshot_step(self):
    # tau = 2: the results of outer steps 6 and 7 come after the last step, so learners stop as of outer step 5.
    run = _Run(self).run(*_LOCKSTEP, "steps=8", "num_communication_overlapping_steps=2")
    self.assertTrue(run.setups and all(locks == (True, True) for locks in run.setups), run.setups)
    for learner in range(2):
      self.assertEqual(self._check_saves(run, learner), [(2, 2), (4, 4), (6, 5)])

  def test_steps_skipped_for_a_held_learner_have_no_checkpoints_and_restarts_use_taken_ones(self):
    # Learner 1 holds its first step, so it sends nothing, until outer step 11 is decided: the snapshot of outer step 2
    # waits for it past P + 1 = 4 outer steps, so the checkpointable steps 8 and 10 are skipped.
    run = _Run(self, held_learner=(1, 0, 2 + 2 * (_NUM_FRAGMENTS + 1) + 2)).run(*_MINIMUM_READY, "steps=12")
    taken = sorted(step for step, _ in run.outer_saves)
    skipped = sorted(set(range(2, run.decisions[-1].syncer_step + 1, 2)) - set(taken))
    self.assertTrue({8, 10} <= set(skipped), (taken, skipped))
    for learner in range(_K):  # Every snapshot step taken, once, and no skipped one: it would stay an orphan.
      self.assertEqual([event[1] for event in run.events[learner] if event[0] == "save"], taken, learner)
      self.assertFalse(set(skipped) & set(_steps(f"{run.checkpoint_dir}/learner_{learner}")), learner)
    config = run.saves[(0, taken[0])][2]  # The learners' checkpoint storage options.
    self.assertIn(coordinated_checkpointing.prepare_restart(run.checkpoint_dir, _K, config), taken)

  def test_straggler_saves_the_steps_its_catch_ups_skip_with_its_state_before_them(self):
    run = _Run(self, gated_learner=1).run(*_MINIMUM_READY, "steps=6")
    saves = {learner: self._check_saves(run, learner) for learner in range(2)}
    taken = sorted(step for step, _ in run.outer_saves)  # Snapshot steps, but those its overdue acks made skip.
    self.assertEqual(taken[0], 2)
    self.assertTrue(set(taken) <= set(range(2, run.decisions[-1].syncer_step + 1, 2)), taken)
    for learner, learner_saves in saves.items():  # Every snapshot step taken, once.
      self.assertEqual([step for step, _ in learner_saves], taken, learner)
    self.assertTrue(any(state_step < step for step, state_step in saves[1]), saves[1])  # Catch-up saves.


_K = 2


def _envelope(learner, key, stamp):
  """Learner `learner`'s envelope after its step `key`, having applied the outer steps through `stamp`."""
  vector = [UNINITIALIZED_STEP] * _K + [stamp]
  vector[learner] = key
  timestamp = CompositeTimestamp(
      VectorTimestamp(tuple(vector)),
      fragment_tokens=(0.0,) * _NUM_FRAGMENTS,
      fragment_steps=(0,) * _NUM_FRAGMENTS,
      total_tokens=(0.0,) * _K,
  )
  return Envelope(learner, key, timestamp)


def _decision(syncer_step, envelopes, epochs):
  fragment_id = policy_lib.fragment_for_syncer_step(syncer_step, _NUM_FRAGMENTS)
  return policy_lib.QuorumDecision(
      syncer_step=syncer_step,
      fragment_id=fragment_id,
      participating_envelopes={envelope.sender_id: envelope for envelope in envelopes},
      weights=np.ones(_K, np.float32),
      merged_tokens=0.0,
      syncer_ts=CompositeTimestamp(
          VectorTimestamp((0, 0, syncer_step)), fragment_id=fragment_id, total_tokens=(0.0,) * _K
      ),
      grace_wait_seconds=0.0,
      membership_epochs=epochs,
  )


class SyncerSnapshotsTest(parameterized.TestCase):
  """Every peer recovery reaches the snapshot manager before the recovered learner's messages, seen or not; at most one
  snapshot (holding a copy of the outer state) is in progress."""

  def setUp(self):
    super().setUp()
    self.snapshots = threaded_diloco.SyncerSnapshots(
        _K, _NUM_FRAGMENTS, 2, self.create_tempdir().full_path, InterThreadChannel(_K)
    )
    self.addCleanup(self.snapshots.close)
    self.completed = []
    self.enter_context(mock.patch.object(self.snapshots, "_save", self.completed.extend))
    self.fragments = {i: f"fragment of learner {i}" for i in range(_K)}  # Logged in place of pulled fragments.
    self.copied = []  # The outer steps whose outer state was copied for a snapshot.

  def _decide(self, syncer_step, envelopes, epochs=(0, 0)):
    def take_copies():
      self.copied.append(syncer_step)
      return object(), object()

    self.snapshots.on_decision(_decision(syncer_step, envelopes, epochs), self.fragments, take_copies)

  def test_a_snapshot_overdue_for_a_silent_learner_holds_off_the_next_ones(self):
    manager = self.snapshots._manager  # pylint: disable=protected-access
    self._decide(2, [_envelope(0, 1, 0), _envelope(1, 1, 0)])  # Snapshot 2 waits for both.
    for step in (4, 6, 8, 10):  # Learner 0 acks every snapshot; learner 1 is silent.
      self._decide(step, [_envelope(0, step - 1, step - 2)])
    # Snapshot 2 is overdue from outer step 7 on (P + 1 = 4 outer steps): without a cap, every checkpointable step would
    # hold one more copy of the outer state until learner 1 acks or fails.
    self.assertEqual((self.copied, manager.in_progress_steps), ([2, 4, 6], (2, 4, 6)))
    self.assertEqual([step for step in range(2, 11, 2) if self.snapshots.skipped(step)], [8, 10])
    self.snapshots.learner_failed(1)  # Completes snapshots 2 to 6, omitting learner 1.
    self.snapshots.learner_rejoined(1, epoch=1)  # Right after skipped step 10: nothing for it to be pending in.
    self._decide(12, [_envelope(0, 11, 10), _envelope(1, 0, 10)], epochs=(0, 1))
    self.assertEqual([(snap.s_ckpt, snap.failed_learners) for snap in self.completed], [(2, {1}), (4, {1}), (6, {1})])
    self.assertEqual((self.copied, manager.in_progress_steps), ([2, 4, 6, 12], (12,)))
    self.assertFalse(self.snapshots.skipped(12))

  def test_a_recovery_no_seam_reported_is_caught_from_the_membership_epochs(self):
    self._decide(2, [_envelope(0, 1, 0), _envelope(1, 1, 0)])  # Snapshot 2 waits for both.
    # Learner 1 recovered from a peer that applied outer step 2: its new incarnation's keys restart.
    self._decide(3, [_envelope(0, 3, 2), _envelope(1, 0, 2)], epochs=(0, 1))
    self.assertLen(self.completed, 1)
    snap = self.completed[0]
    self.assertEqual((snap.s_ckpt, snap.failed_learners, dict(snap.ack_order_keys)), (2, {1}, {0: 3}))

  def test_seams_report_recoveries_and_messages_of_failed_incarnations_are_left_out(self):
    self._decide(2, [_envelope(0, 1, 0), _envelope(1, 1, 0)])
    self.snapshots.learner_failed(1)  # Quarantined: omitted from snapshot 2.
    # Learner 1's last message before its quarantine, merged after it: neither logged nor an ack.
    self._decide(3, [_envelope(0, 2, 1), _envelope(1, 2, 1)], epochs=(0, 1))
    self.snapshots.learner_rejoined(1, epoch=1)
    self._decide(4, [_envelope(0, 3, 2), _envelope(1, 0, 2)], epochs=(0, 1))  # Learner 0's ack of snapshot 2.
    self.assertLen(self.completed, 1)
    snap = self.completed[0]
    self.assertEqual((snap.s_ckpt, snap.failed_learners, dict(snap.ack_order_keys)), (2, {1}, {0: 3}))
    self.assertEqual([(u.order_key, u.consumed_at_syncer_step) for u in snap.inflight_log[0]], [(2, 3)])
    self.assertEqual(snap.inflight_log[0][0].payload, self.fragments[0])
    # A message decided under an epoch older than learner 1's current one is a failed incarnation's too.
    self._decide(5, [_envelope(1, 1, 4)], epochs=(0, 0))
    self.assertEqual(self.snapshots._manager.pending_acks(4), {0, 1})  # pylint: disable=protected-access
    self.snapshots.flush()
    self.snapshots.learner_failed(0)  # The manager takes no more events; the seams leave it alone.
    self.snapshots.learner_rejoined(1, epoch=2)

  def test_a_log_lost_with_its_host_omits_its_learner_when_saved(self):
    lost_host = jax.errors.JaxRuntimeError("DATA_LOSS: slice 1 went down (injected)")
    self.fragments = {0: {"w": jnp.zeros(2)}, 1: {"w": mock.Mock(**{"block_until_ready.side_effect": lost_host})}}
    self._decide(2, [_envelope(0, 1, 0), _envelope(1, 1, 0)])
    self._decide(3, [_envelope(0, 2, 1), _envelope(1, 2, 1)])  # Logged in snapshot 2, for both learners.
    self._decide(4, [_envelope(0, 3, 2), _envelope(1, 3, 2)])  # Both ack it; learner 1's fragment is lost later.
    self.assertLen(self.completed, 1)
    kept = self.snapshots._without_lost_logs(self.completed[0])  # pylint: disable=protected-access
    self.assertEqual((kept.failed_learners, dict(kept.ack_order_keys)), ({1}, {0: 3}))
    self.assertEqual(([u.order_key for u in kept.inflight_log[0]], kept.inflight_log[1]), ([2], ()))


class SyncerSaveTest(parameterized.TestCase):
  """The syncer saves every snapshot as its outer state at the snapshot step, and keeps the newest consistent ones."""

  def setUp(self):
    super().setUp()
    _skip_unless_four_devices(self)
    self.output_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.output_dir, ignore_errors=True)

  @parameterized.named_parameters(("colocated", False), ("stacked", True))
  def test_outer_steps_hold_the_outer_state_and_the_newest_two_are_kept(self, stacked):
    placement = ()
    if stacked:  # One one-device learner on CPU:0 and CPU:1 each, and syncer cells on CPU:2 and CPU:3.
      _fake_tpu_slices(self, "stacked")
      placement = _syncer_argv("stacked")
    # tau = 2: learners never ack snapshot 6, which the end of the budget (outer step 7) flushes.
    run = _Run(self).run(
        *_LOCKSTEP, "steps=8", "num_communication_overlapping_steps=2", "max_num_checkpoints_to_keep=2", *placement
    )
    directory = run.checkpoint_dir
    self.assertEqual(coordinated_checkpointing.discover_consistent_step(directory, _K), 6)
    # Saved once the learners' last saves were finalized, so it keeps their checkpoints rather than omitting them.
    self.assertEqual(sorted(run.ends[:-1]), [("learner", 0), ("learner", 1)])
    self.assertEqual(run.ends[-1], ("save_flushed",))
    self.assertEqual(coordinated_checkpointing.omitted_learners(directory, 6), frozenset())
    for participant in ("outer", "learner_0", "learner_1"):
      self.assertEqual(_steps(f"{directory}/{participant}"), [4, 6], participant)
    for step in (4, 6):  # A standard parameter checkpoint of the outer parameters after the step.
      params = checkpointing.load_params_from_path(f"{directory}/outer/{step}", run.abstract_params, 1)
      for f in range(_NUM_FRAGMENTS):
        last = max(n for n, (fragment_id, _) in run.delivered.items() if fragment_id == f and n <= step)
        with jax.set_mesh(run.transfer.mesh):
          saved = _host_leaves(run.transfer.extract(params, f))
        self.assertTrue(_same_leaves(saved, run.delivered[last][1]), (step, f))


def _replay_view(replays):
  return {i: [(item.consumed_at_syncer_step, item.envelope.order_key) for item in items] for i, items in replays.items()}


class _RestartTestCase(parameterized.TestCase):
  """Runs that restart from the coordinated checkpoints of an earlier run in the same output directory."""

  def setUp(self):
    super().setUp()
    _skip_unless_four_devices(self)
    self.output_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.output_dir, ignore_errors=True)

  def _other_dir(self):
    directory = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
    return directory

  def _assert_replayed_at_their_quorums(self, run):
    """Each replayed update is merged, as logged, by the quorum that consumed it, which syncs its fragment."""
    decisions = {decision.syncer_step: decision for decision in run.decisions}
    self.assertEqual(sorted(decisions), list(range(run.restored_ts.vector_ts.syncer_step + 1, max(decisions) + 1)))
    for learner, items in run.replays.items():
      for item in items:
        decision = decisions[item.consumed_at_syncer_step]
        self.assertIs(decision.participating_envelopes[learner], item.envelope)
        self.assertEqual(decision.fragment_id, item.fragment_id)
        self.assertIsInstance(item.envelope.payload, MaterializedMessage)  # Loaded from the checkpoint.


class LockstepRestartTest(_RestartTestCase):
  """A lockstep run that fails and restarts from its newest consistent checkpoint ends as if it had not failed."""

  @parameterized.named_parameters(("colocated", False), ("stacked", True))
  def test_restarted_run_matches_the_uninterrupted_one_bitwise(self, stacked):
    placement = ()
    if stacked:
      _fake_tpu_slices(self, "stacked")
      placement = _syncer_argv("stacked")
    argv = (*_LOCKSTEP, "steps=12", "num_communication_overlapping_steps=1", *placement)
    reference = _Run(self, output_dir=self._other_dir()).run(*argv)
    # tau = 1: learners send their first update stamped with outer step 2 after their step 4, and outer step 4 merges
    # them, completing snapshot 2. The run fails once it is saved, with learners some steps further.
    with self.assertRaises(_Crash):
      _Run(self, crash=True).run(*argv)
    restarted = _Run(self).run(*argv)
    self.assertEqual(restarted.restored_ts.vector_ts.syncer_step, 2)
    # The updates learners sent after their step 3, merged by outer step 3 after snapshot 2, are replayed.
    self.assertEqual(_replay_view(restarted.replays), {0: [(3, 3)], 1: [(3, 3)]})
    self._assert_replayed_at_their_quorums(restarted)
    self.assertEqual(sorted(restarted.resumes), [(0, False), (1, False)])
    for learner in range(_K):
      self.assertTrue(_same_leaves(restarted.final[learner], reference.final[learner]), learner)
    self.assertEqual(sorted(restarted.outer_state), sorted(reference.outer_state))
    for key, (outer, trace) in reference.outer_state.items():
      self.assertTrue(_same_leaves(restarted.outer_state[key][0], outer), key)
      self.assertTrue(_same_leaves(restarted.outer_state[key][1], trace), key)
    # Learners saved snapshot 2 after their step 3 and log from step 4 on, as the reference did.
    self.assertEqual(sorted(restarted.metrics), sorted(key for key in reference.metrics if key[1] >= 4))
    for key, leaves in restarted.metrics.items():
      self.assertTrue(_same_leaves(leaves, reference.metrics[key]), key)


class QuorumRestartTest(_RestartTestCase):
  """A `minimum_ready` run restarts from its checkpoint: replays land at their quorums, the budget carries on."""

  def test_restarted_run_replays_at_the_recorded_quorums_and_continues_the_budget(self):
    argv = (*_MINIMUM_READY, "steps=6")
    with self.assertRaises(_Crash):
      _Run(self, late_sender=1, crash=True).run(*argv)
    run = _Run(self).run(*argv)
    self.assertEqual(run.restored_ts.vector_ts.syncer_step, 2)
    # Learner 1's first update (key 0), merged by outer step 4, was in flight at snapshot 2.
    self.assertEqual(_replay_view(run.replays)[1], [(4, 0)])
    self._assert_replayed_at_their_quorums(run)
    self.assertEqual(run.recoveries, [])  # Every learner resumes from its own checkpoint.
    # Learner 1 saved snapshot 2 before its catch-up, so it starts from the restored outer parameters.
    self.assertEqual(sorted(run.resumes), [(0, False), (1, True)])
    outer = checkpointing.load_params_from_path(f"{run.checkpoint_dir}/outer/2", run.abstract_params, 1)
    self.assertTrue(_same_leaves(run.resumed_params[1], _host_leaves(outer)))
    # The budget (K * steps merged learner steps) counts the steps merged before the snapshot.
    budget = policy_lib.ContinuationBudget(policy_lib.CompletionMode.LEARNER_STEPS, _K * 6)

    def merged(ts):
      return sum(policy_lib.completed_steps(entry) for entry in ts.vector_ts.vector[:-1])

    self.assertFalse(budget.is_complete(run.restored_ts))
    self.assertTrue(budget.is_complete(run.decisions[-1].syncer_ts))
    self.assertFalse(budget.is_complete(run.decisions[-2].syncer_ts))
    self.assertLess(merged(run.decisions[-1].syncer_ts) - merged(run.restored_ts), _K * 6)


class StrandedOuterStepTest(_RestartTestCase):

  def test_outer_step_is_saved_only_after_the_learners_checkpoints_of_its_step(self):
    argv = (*_LOCKSTEP, "steps=12", "num_communication_overlapping_steps=1")
    # Learner 1's checkpoint of snapshot 2 is finalized late; the run fails right after outer step 2 is saved. Saved
    # before it, outer step 2 would be stranded by a crash in between: no restart could resume from it.
    crashed = _Run(self, crash=True, slow_finalize=(1, 2))
    with self.assertRaises(_Crash):
      crashed.run(*argv)
    self.assertEqual([step for step, _ in crashed.outer_saves], [2])
    self.assertEqual(crashed.stranded, [])
    restarted = _Run(self).run(*argv)
    self.assertEqual(restarted.restored_ts.vector_ts.syncer_step, 2)
    self.assertTrue(
        policy_lib.ContinuationBudget(policy_lib.CompletionMode.SYNCER_STEPS, 12).is_complete(
            restarted.decisions[-1].syncer_ts
        )
    )


class RecoveredLearnerSaveTest(parameterized.TestCase):
  """A learner that recovered from a peer behind it crosses snapshot steps it saved before: it saves them once."""

  def test_steps_saved_before_a_recovery_are_not_saved_again(self):
    num_fragments, learner = _NUM_FRAGMENTS, 0
    cfg = MinimumReadyConfig(
        num_learners=_K,
        min_ready_learners=1,
        num_fragments=num_fragments,
        steps_between_syncs=1,
        overlap_steps=1,
        weighting_mode=policy_lib.WeightingMode.UNIFORM,
        budget=policy_lib.ContinuationBudget(policy_lib.CompletionMode.LEARNER_STEPS, 1000),
        min_grace_window_seconds=0.0,
        max_grace_window_seconds=0.0,
        grace_slack_fraction=0.5,
        ema_alpha=0.5,
    )
    channel = InterThreadChannel(_K)
    for syncer_step in range(2, 7):  # Outer steps 2 to 6, which merged the learner's steps 1 to 5.
      fragment_id = policy_lib.fragment_for_syncer_step(syncer_step, num_fragments)
      syncer_ts = CompositeTimestamp(
          VectorTimestamp((syncer_step - 1, UNINITIALIZED_STEP, syncer_step)),
          fragment_id=fragment_id,
          total_tokens=(0.0,) * _K,
      )
      channel.to_learner[learner].put(Envelope(_K, syncer_step, syncer_ts))
    # It saved snapshots 2 and 4 before it failed, then copied the state of a peer that had applied outer step 1 only.
    donor_ts = _envelope(1, 3, 1).timestamp
    start_ts, start_seen = policy_lib.rejoin_from_peer(donor_ts, learner, donor_ts)
    saved, existing = [], {2, 4}

    def save(step, state, data_iterator, meta):
      del state, data_iterator, meta
      if step in existing:  # As Orbax refuses an existing step.
        raise FileExistsError(f"learner_{learner}/{step} already exists.")
      saved.append(step)

    applied = []
    learner_ns = types.SimpleNamespace(
        channel=channel,
        policy=MinimumReadyLearnerPolicy(learner, cfg, channel),
        timeout_seconds=5.0,
        learner_idx=learner,
        coordinator=None,
        replay=False,
        checkpointer=types.SimpleNamespace(save=save),
        saved_through=4,
        syncer=types.SimpleNamespace(snapshots=types.SimpleNamespace(skipped=lambda step: False)),
    )
    loop = threaded_diloco._TrainLoop.__new__(threaded_diloco._TrainLoop)  # pylint: disable=protected-access
    loop.learner, loop.schedule, loop.state, loop.data_iterator = (
        learner_ns,
        policy_lib.LearnerCheckpointSchedule(2),
        None,
        None,
    )
    loop.ts, loop.seen, loop.steps_run = start_ts, start_seen, 6
    loop._apply = lambda envelope, prefetch_future: applied.append(envelope.order_key)  # pylint: disable=protected-access
    result = loop._receive(concurrent.futures.Future())  # pylint: disable=protected-access
    self.assertEqual(applied, [2, 3, 4, 5, 6])
    self.assertEqual((saved, learner_ns.saved_through), ([6], 6))
    self.assertTrue(result.may_start_next_step)


class CompletedRunTest(_RestartTestCase):

  def test_restarting_a_completed_run_stops_at_once(self):
    argv = (*_LOCKSTEP, "steps=7", "num_communication_overlapping_steps=1")
    run = _Run(self).run(*argv)
    # The budget ends with outer step 6, a snapshot step: its snapshot is flushed and saved.
    self.assertEqual(coordinated_checkpointing.discover_consistent_step(run.checkpoint_dir, _K), 6)
    no_setup = mock.Mock(side_effect=AssertionError("A restart of a completed run set up a learner."))
    with mock.patch.object(threaded_diloco.train_utils, "setup_train_loop", no_setup):
      train_main((*_train_argv(self.output_dir), "enable_checkpointing=true", *argv))
    self.assertEqual(_steps(f"{run.checkpoint_dir}/outer"), [2, 4, 6])


class OmittedLearnerTest(_RestartTestCase):
  """A learner the checkpoint omits resumes from a peer's state, which only a quorum policy with a donor allows."""

  def setUp(self):
    super().setUp()
    devices = jax.devices()
    self.enter_context(
        mock.patch.object(syncer_mesh, "tpu_devices_by_slice", lambda: {i: [d] for i, d in enumerate(devices)})
    )
    # On CPU every one-device mesh's "colocated CPUs" would be CPU:0, learner 0's device: give each learner its own.
    self.enter_context(mock.patch.object(threaded_diloco.colocated_python, "colocated_cpu_devices", lambda mesh: mesh))

  def test_omitted_learner_resumes_from_a_peer(self):
    # Three one-device learners under minimum_ready (M_min = 2) and a dedicated syncer on CPU:3.
    # A budget long enough for snapshots omitting learner 1 to complete without it while it recovers.
    argv = _recovery_argv(self.output_dir, "steps=16", "checkpoint_period=2")
    # Learner 1 needs a peer recovery at its seventh step, once it saved snapshot 2; the run fails while it recovers,
    # once a snapshot omits it.
    with self.assertRaises(_Crash):
      _Run(self, peer_recovery_at=(1, 6), crash_in_recovery=True).run(argv=argv)
    directory = f"{self.output_dir}/threaded_diloco_unit/checkpoints"
    step = coordinated_checkpointing.discover_consistent_step(directory, 3)
    self.assertEqual(coordinated_checkpointing.omitted_learners(directory, step), {1})
    saved = [s for s in _steps(f"{directory}/learner_1") if s <= step]
    self.assertTrue(saved)
    lockstep = [a for a in argv if not (a or "").startswith(("diloco_policy=", "diloco_min_ready_learners="))]
    with self.assertRaisesRegex(RuntimeError, r"omits learners \[1\].*diloco_policy='streaming'"):
      train_main((*lockstep, "diloco_policy=streaming", "enable_checkpointing=true"))
    run = _Run(self, hold_for=1).run(argv=argv)  # The others wait for learner 1, so that the run needs it.
    self.assertEqual(run.restored_ts.vector_ts.syncer_step, step)
    self.assertEqual(sorted(learner for learner, _ in run.resumes), [0, 2])  # From their own checkpoints.
    self.assertEqual([learner for learner, _ in run.recoveries], [1])
    self.assertIn(run.recoveries[0][1], (0, 2))
    self.assertNotIn(1, run.replays)
    self.assertTrue(any(event[0] == "send" for event in run.events[1]))  # It trains on from its donor's state.
    self.assertEqual(run.data_restores, [(1, saved[-1])])  # It reads its data on from its newest saved position.

  @parameterized.named_parameters(
      ("lockstep", "streaming", {1}, "streaming"), ("every_learner", "minimum_ready", {0, 1}, "no learner is left")
  )
  def test_restart_refuses_learners_without_a_donor(self, policy, omitted, message):
    overrides = {"diloco_endpoint_mode": "pull"} if policy == "minimum_ready" else {}
    config = _config(enable_checkpointing=True, diloco_policy=policy, **overrides)
    self.enter_context(mock.patch.object(coordinated_checkpointing, "prepare_restart", return_value=4))
    self.enter_context(mock.patch.object(coordinated_checkpointing, "omitted_learners", return_value=frozenset(omitted)))
    with self.assertRaisesRegex(RuntimeError, message):
      threaded_diloco.prepare_restart(config, threaded_diloco.select_policy(config))


class WarmStartTest(_RestartTestCase):

  def test_warm_start_is_unchanged_when_nothing_was_saved_before(self):
    argv = (*_LOCKSTEP, "steps=4", "num_communication_overlapping_steps=1")
    source = _Run(self, output_dir=self._other_dir()).run(*argv)
    # `outer/2` is a standard parameter checkpoint: every learner of a new run warm starts from it.
    warm = f"load_parameters_path={source.checkpoint_dir}/outer/2/items"
    plain = _Run(self, output_dir=self._other_dir()).run(*argv, warm, enable_checkpointing=False)
    checkpointed = _Run(self).run(*argv, warm)
    outer = _host_leaves(
        checkpointing.load_params_from_path(f"{source.checkpoint_dir}/outer/2", source.abstract_params, 1)
    )
    for learner in range(_K):
      self.assertTrue(_same_leaves(checkpointed.initial[learner], outer), learner)
      self.assertTrue(_same_leaves(checkpointed.final[learner], plain.final[learner]), learner)
    self.assertEqual(checkpointed.replays, None)  # Nothing to resume: a new run.
    self.assertTrue(all(locks == (True, True) for locks in checkpointed.setups + plain.setups))


if __name__ == "__main__":
  parameterized.absltest.main()
