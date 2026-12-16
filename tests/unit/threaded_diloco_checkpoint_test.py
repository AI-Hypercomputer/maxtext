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

"""Unit tests for the coordinated checkpoints of threaded DiLoCo (`enable_checkpointing`).

Runs train.py on the CPU devices with real Orbax saves, and checks what every participant saved against what it held.
"""

import collections
import contextlib
import shutil
import tempfile
import threading
from unittest import mock

from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.decoupled import coordinated_checkpointing
from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled.timestamps import INITIAL_STEP, UNINITIALIZED_STEP
from maxtext.trainers.pre_train.train import main as train_main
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


class _Run:
  """Runs train.py with threaded DiLoCo and coordinated checkpoints, and records what the participants did.

  `gated_learner` (if any) starts each step after its first only once the syncer has decided P + 1 more outer steps
  (or completed its budget), so it falls more than a sync cycle behind and catches up every time.

  Attributes:
    decisions: Every quorum decision, in order.
    events: Learner -> in order, ("step",) per train step, ("send", key) per send, ("apply", key) per applied update
      and ("save", step, meta) per learner checkpoint.
    saves: (learner, step) -> (abstract train state, host leaves of it, learner config) at its save.
    setups: (Orbax lock held, setup lock held) per `setup_train_loop` call.
  """

  def __init__(self, test, gated_learner=None):
    self._test = test
    self._gated_learner = gated_learner
    self._cv = threading.Condition()
    self._budget_done = False
    self._init_lock = None  # The learners' setup lock.
    self.decisions, self.events, self.saves, self.setups = [], collections.defaultdict(list), {}, []

  def _wait_for_decisions(self, num_more):
    with self._cv:
      target = len(self.decisions) + num_more
      self._cv.wait_for(lambda: len(self.decisions) >= target or self._budget_done, timeout=_TIMEOUT_SECONDS)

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

    def setup_train_loop(config, *args, **kwargs):
      orbax_lock = coordinated_checkpointing._ORBAX_LOCK._is_owned()  # pylint: disable=protected-access
      self.setups.append((orbax_lock, self._init_lock.locked()))  # Only the calling thread can hold it here.
      return real_setup(config, *args, **kwargs)

    def jit_train_and_eval_step(config, *args, **kwargs):
      p_train, p_eval = real_jit(config, *args, **kwargs)
      idx = config.data_replica_index

      def train_step(state, batch):
        events = self.events[idx]
        if idx == self._gated_learner and any(event[0] == "step" for event in events):
          self._wait_for_decisions(_NUM_FRAGMENTS + 1)
        events.append(("step",))
        return p_train(state, batch)

      return train_step, p_eval

    def apply(loop, envelope, prefetch_future):
      self.events[loop.learner.learner_idx].append(("apply", envelope.order_key))
      return real_apply(loop, envelope, prefetch_future)

    def send(loop):
      idx = loop.learner.learner_idx
      self.events[idx].append(("send", loop.ts.vector_ts.learner_step(idx)))
      return real_send(loop)

    def select(policy, syncer_ts, timeout=None):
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

    yield from (
        (threaded_diloco.train_utils, "setup_train_loop", setup_train_loop),
        (threaded_diloco.train_utils, "jit_train_and_eval_step", jit_train_and_eval_step),
        (threaded_diloco._TrainLoop, "_apply", apply),  # pylint: disable=protected-access
        (threaded_diloco._TrainLoop, "_send", send),  # pylint: disable=protected-access
        (policy_lib.SyncerPolicyBase, "select_next_quorum", select),
        (coordinated_checkpointing.LearnerCheckpointer, "save", save),
    )

  def run(self, *extra):
    """Trains with the test argv plus `extra`; returns self."""
    real_learner_init = threaded_diloco.Learner.__init__

    def learner_init(learner, learner_idx, config, link, channel, recorder, train_step, eval_step, init_lock, *args):
      self._init_lock = init_lock
      real_learner_init(learner, learner_idx, config, link, channel, recorder, train_step, eval_step, init_lock, *args)

    with contextlib.ExitStack() as stack:
      stack.enter_context(mock.patch.object(threaded_diloco.Learner, "__init__", learner_init))
      for target, name, replacement in self._patches():
        stack.enter_context(mock.patch.object(target, name, replacement))
      train_main(_train_argv(self._test.output_dir, "enable_checkpointing=true", *extra))
    return self

  @property
  def checkpoint_dir(self):
    return f"{self._test.output_dir}/threaded_diloco_unit/checkpoints"


def _skip_unless_four_devices(test):
  if jax.device_count() < 4:  # Two learners of >= 2 devices each (CI runs on 4 CPU devices).
    test.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")


class ConfigTest(parameterized.TestCase):

  def test_learners_leave_saving_to_the_coordinated_checkpointers(self):
    _skip_unless_four_devices(self)
    config = _config(enable_checkpointing=True, checkpoint_period=2)
    learner_config = threaded_diloco.make_learner_config(config, 1)
    self.assertFalse(learner_config.enable_checkpointing)  # setup_train_loop creates no checkpointer of its own.
    self.assertEqual(learner_config.checkpoint_dir, config.checkpoint_dir)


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

  def test_straggler_saves_the_steps_its_catch_ups_skip_with_its_state_before_them(self):
    run = _Run(self, gated_learner=1).run(*_MINIMUM_READY, "steps=6")
    saves = {learner: self._check_saves(run, learner) for learner in range(2)}
    budget_end = run.decisions[-1].syncer_step
    for learner, learner_saves in saves.items():  # Every snapshot step, once.
      self.assertEqual([step for step, _ in learner_saves], list(range(2, budget_end + 1, 2)), learner)
    self.assertTrue(any(state_step < step for step, state_step in saves[1]), saves[1])  # Catch-up saves.


if __name__ == "__main__":
  parameterized.absltest.main()
