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

"""Unit tests for the per-learner recovery of threaded DiLoCo: quarantine, peer recovery and single-writer failover.

On CI's 4 CPU devices, three learners train on one device each (CPU:0-2) next to a dedicated syncer slice (CPU:3).
Every device is a fake slice of its own: pathwaysutils' slice discovery, health checks and Cloud Pathways reshard are
replaced, and slice-downs are injected into the learners' train steps.
"""

import collections
import concurrent.futures
import contextlib
import dataclasses
import functools
import json
import os
import shutil
import tempfile
import threading
import time
import types
from unittest import mock

from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
from pathwaysutils.elastic import elastic as pw_elastic

from maxtext.common import metric_logger
from maxtext.common import profiler
from maxtext.configs import pyconfig
from maxtext.configs.types import OuterMergeMethod
from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.decoupled import coordinated_checkpointing
from maxtext.trainers.diloco.decoupled import outer_step
from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled import syncer_mesh
from maxtext.trainers.diloco.decoupled.deferred_message import HostSnapshotStore, MaterializedMessage
from maxtext.trainers.diloco.decoupled.deferred_message import SnapshotReleasedError
from maxtext.trainers.diloco.decoupled.elastic_learner import LearnerElasticManager, RecoveryTimeoutError
from maxtext.trainers.diloco.decoupled.mailbox import InterThreadChannel
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig, MinimumReadyLearnerPolicy
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadySyncerPolicy
from maxtext.trainers.diloco.decoupled.peer_recovery import PeerRecoveryCoordinator
from maxtext.trainers.diloco.decoupled.timestamps import INITIAL_STEP, VectorTimestamp
from maxtext.trainers.pre_train import train
from maxtext.utils import elastic_utils
from maxtext.utils import exceptions
from maxtext.utils import train_utils
from tests.unit.threaded_diloco_test import _bare_train_loop, _colocated_syncer, _config, _train_argv

_NUM_LEARNERS = 3
_SYNCER_SLICE = 3
_TIMEOUT_SECONDS = 60  # Transport and slice-wait timeouts: a broken recovery fails the test instead of hanging it.


def _slice_down(learner):
  return jax.errors.JaxRuntimeError(f"DATA_LOSS: slice {learner} went down (injected)")


def _host_leaves(tree):
  """Host copies of the leaves of `tree`; PRNG keys (e.g. a train state's dropout key) as their key data."""
  leaves = jax.tree.leaves(tree)
  keys = [jax.random.key_data(x) if jnp.issubdtype(x.dtype, jax.dtypes.prng_key) else x for x in leaves]
  return [np.asarray(jax.device_get(x)) for x in keys]


def _same_leaves(a, b):
  return len(a) == len(b) and all(x.dtype == y.dtype and x.tobytes() == y.tobytes() for x, y in zip(a, b))


@functools.cache
def _num_learner_axes():
  return sum(axis != "diloco" for axis in _config().mesh_axes)


def _argv(output_dir, *extra):
  """train.py argv: 3 one-device learners under `minimum_ready` (M_min = 2) next to a dedicated syncer on CPU:3."""
  base = [arg for arg in _train_argv(output_dir) if not (arg or "").startswith("ici_diloco_parallelism=")]
  return (
      *base,
      f"ici_diloco_parallelism={_NUM_LEARNERS}",
      "diloco_policy=minimum_ready",
      "diloco_endpoint_mode=pull",
      "diloco_min_ready_learners=2",
      "num_diloco_fragments=3",
      "diloco_sync_period=3",  # One step between sends.
      "num_communication_overlapping_steps=1",
      "diloco_grace_window_max_seconds=0.01",
      f"threaded_diloco_transport_timeout_seconds={_TIMEOUT_SECONDS}",
      "diloco_syncer_device_type=tpu",
      f"diloco_syncer_slice_indices=[{_SYNCER_SLICE}]",
      f"diloco_syncer_mesh_shape=[{','.join(['1'] * _num_learner_axes())}]",
      "threaded_diloco_replicate_outer_step=false",
      "num_slices=2",  # The learners' slice and the syncer's, as num_slices counts the job's slices.
      *extra,
  )


_ELASTIC = (
    "elastic_enabled=true",
    "enable_single_controller=true",  # Elastic training needs Pathways.
    f"elastic_timeout_seconds={_TIMEOUT_SECONDS}",
    "diloco_learner_slice_poll_seconds=0.01",
)


class _FiniteIterator:
  """The first `num_batches` batches of `iterator`, then `StopIteration`, as a finite dataset ends."""

  def __init__(self, iterator, num_batches):
    self._iterator, self._left = iterator, num_batches

  def __iter__(self):
    return self

  def __next__(self):
    if not self._left:
      raise StopIteration
    self._left -= 1
    return next(self._iterator)


class _Run:
  """Runs train.py with injected learner failures and records what the run did.

  Every learner starts its first train step once all have set up (but those in `setup_failures`). `failures` maps a
  learner to {index of its train step call: error}, and `setup_failures` to the error of its first setup; a slice-down
  error also takes the learner's fake slice down, until the syncer has decided `outage` outer steps with the learner
  offline (and `_may_return` allows it). `data_ends` maps a learner to the number of batches its training data holds;
  `log_failures` maps a learner to {train step: error its logging thread raises when it writes that step}. With
  `resetup_decisions`, a learner's second setup waits until the syncer has decided that many more outer steps. While a
  learner recovers (its slices are back, or it needs no slices), and until its first send once it rejoined, the other
  learners hold at their step boundaries, applying updates and serving recoveries as when blocked, so that the run
  cannot complete its budget without it (unless not `hold`). `stall` = (learner, call) holds that learner's call until
  the syncer has decided P + 1 more outer steps, then clears its mailbox (right before its next receive), as a reset
  would.

  Attributes:
    decisions: (decision, learners offline from when the syncer started deciding it until it decided) per outer step.
    quarantines: (learner, error, outer steps decided by then) per quarantine.
    rejoins: (learner, outer steps decided by then) per rejoin.
    recoveries: (learner, PeerRecoveryResult, host leaves of the copied train state) per recovery.
    served: (donor, timestamp, step, host leaves of its train state) per boundary at which a donor served a request.
    sends: Learner -> its own clock entry at each send.
    loops: Learner -> its train loops.
    logged: Learner -> train steps it handed to its logger.
    written: Learner -> train steps its own logger wrote (one step late: the logger holds the latest back).
    calls, batches, setups: Learner -> train step calls (including failed ones), batches loaded and setups begun.
    resetup_progress: Learner -> outer steps the syncer decided while its second setup waited for them.
    setup_recorders: Learner -> the goodput recorder it passed to each of its setups.
    events: (event, learner) per withdrawal, offline mark, mailbox reset, recovery and online mark, in order.
    slice_waits: Learner -> how many times it waited for its slices.
    start_keys: Learner -> the outer step each of its prefetch threads read past.
    published_before_pull: Per outer step, whether the syncer published its timestamp before pulling.
  """

  def __init__(
      self,
      test,
      failures=None,
      outage=3,
      stall=None,
      hold=True,
      setup_failures=None,
      data_ends=None,
      log_failures=None,
      resetup_decisions=0,
  ):
    self._test = test
    self._resetup_decisions = resetup_decisions
    self._failures = failures or {}
    self._data_ends = data_ends or {}
    self._log_failures = log_failures or {}
    self._setup_failures = dict(setup_failures or {})
    self._late = frozenset(self._setup_failures)
    self._outage = outage
    self._stall = stall
    self._hold = hold
    self._cv = threading.Condition()
    self._down = {}  # Fake slice -> outer steps decided when its learner went offline (None: not offline yet).
    self._recovering = set()  # Learners recovering, with their slices back if they lost them.
    self._awaiting_send = set()  # Learners that rejoined and have not sent yet.
    self._budget_done = False
    self._clear_before_receive = None
    self._started = threading.Barrier(_NUM_LEARNERS - len(self._late))
    self.decisions, self.quarantines, self.rejoins, self.recoveries, self.served = [], [], [], [], []
    self.sends, self.loops, self.logged, self.written, self.start_keys = (collections.defaultdict(list) for _ in range(5))
    self.calls, self.batches, self.slice_waits = collections.Counter(), collections.Counter(), collections.Counter()
    self.setups, self.resetup_progress, self.setup_recorders = collections.Counter(), {}, collections.defaultdict(list)
    self.events, self.published_before_pull = [], []

  def _wait_for_decisions(self, num_more):
    with self._cv:
      target = len(self.decisions) + num_more
      self._cv.wait_for(lambda: len(self.decisions) >= target or self._budget_done, timeout=_TIMEOUT_SECONDS)

  def _may_return(self, idx):
    """Whether learner `idx`'s slices may come back once its outage is over (subclasses gate it on other events)."""
    del idx
    return True

  def _holds(self, idx):
    """Whether learner `idx` holds at its step boundary: another learner recovers or has not sent since it rejoined."""
    with self._cv:
      waiting_for = self._recovering | self._awaiting_send
      return self._hold and idx not in waiting_for and bool(waiting_for - {idx})

  def _patches(self):
    """Yields (target, name, replacement) of every patch of the run."""
    real_jit, real_run = train_utils.jit_train_and_eval_step, threaded_diloco._TrainLoop.run  # pylint: disable=protected-access
    real_setup = train_utils.setup_train_loop
    real_receive, real_send = threaded_diloco._TrainLoop._receive, threaded_diloco._TrainLoop._send  # pylint: disable=protected-access
    real_write = threaded_diloco._TrainLoop._write_metrics  # pylint: disable=protected-access
    real_select, real_quarantine = MinimumReadySyncerPolicy.select_next_quorum, threaded_diloco.Learner.quarantine
    real_rejoin = threaded_diloco.Learner._rejoin  # pylint: disable=protected-access
    real_serve, real_recover = PeerRecoveryCoordinator.serve, PeerRecoveryCoordinator.recover
    real_wait, real_logger_write = LearnerElasticManager.wait_for_slices, metric_logger.MetricLogger.write_metrics
    real_withdraw, real_reset = PeerRecoveryCoordinator.withdraw, InterThreadChannel.reset_participant
    real_offline, real_online = (
        policy_lib.SyncerPolicyBase.mark_learner_offline,
        policy_lib.SyncerPolicyBase.mark_learner_online,
    )
    real_pull, real_prefetcher_init = threaded_diloco.OuterSyncer._pull, threaded_diloco._UpdatePrefetcher.__init__  # pylint: disable=protected-access
    d = jax.devices()

    def logged(event, real):
      def call(obj, learner_id, *args, **kwargs):
        self.events.append((event, learner_id))
        return real(obj, learner_id, *args, **kwargs)

      return call

    def setup_train_loop(config, recorder, *args, **kwargs):
      idx = config.data_replica_index
      self.setups[idx] += 1
      self.setup_recorders[idx].append(recorder)
      error = self._setup_failures.pop(idx, None)
      if error is not None:
        if isinstance(error, jax.errors.JaxRuntimeError):
          with self._cv:
            self._down[idx] = None
        raise error
      if self.setups[idx] == 2 and self._resetup_decisions:
        with self._cv:
          start = len(self.decisions)
          target = start + self._resetup_decisions
          self._cv.wait_for(lambda: len(self.decisions) >= target or self._budget_done, timeout=_TIMEOUT_SECONDS)
          self.resetup_progress[idx] = len(self.decisions) - start
      return real_setup(config, recorder, *args, **kwargs)

    def jit_train_and_eval_step(config, *args, **kwargs):
      p_train, p_eval = real_jit(config, *args, **kwargs)
      idx = config.data_replica_index

      def train_step(state, batch):
        call = self.calls[idx]
        self.calls[idx] += 1
        # Learners set up one after another, in no fixed order: none may run ahead of a late one.
        if not call and idx not in self._late:
          self._started.wait(timeout=_TIMEOUT_SECONDS)
        if self._stall == (idx, call):
          self._wait_for_decisions(self.loops[idx][-1].learner.policy_config.num_fragments + 1)
          self._clear_before_receive = idx
        error = self._failures.get(idx, {}).get(call)
        if error is not None:
          if isinstance(error, jax.errors.JaxRuntimeError):
            with self._cv:
              self._down[idx] = None
          raise error
        return p_train(state, batch)

      return train_step, p_eval

    def run_loop(loop):
      idx = loop.learner.learner_idx
      self.loops[idx].append(loop)
      if len(self.loops[idx]) == 1:  # Its data loader lives on through recoveries.
        if idx in self._data_ends:  # Read through `loader_exception_guard`, which turns its end into OutOfTrainingData.
          loop.data_loader.data_iterator = _FiniteIterator(loop.data_loader.data_iterator, self._data_ends[idx])
        real_load = loop.data_loader.load_next_batch

        def load_next_batch(*args, **kwargs):
          self.batches[idx] += 1
          return real_load(*args, **kwargs)

        loop.data_loader.load_next_batch = load_next_batch
      return real_run(loop)

    def receive(loop, prefetch_future):
      idx = loop.learner.learner_idx
      if self._clear_before_receive == idx:
        self._clear_before_receive = None
        loop.learner.channel.to_learner[idx].clear()
      result = real_receive(loop, prefetch_future)
      while result.may_start_next_step and loop.learner.channel.abort_cause is None and self._holds(idx):
        with self._cv:
          self._cv.wait(0.05)
        result = real_receive(loop, prefetch_future)  # Applies new updates and serves, as when blocked.
      return result

    def send(loop, step_metrics):
      idx = loop.learner.learner_idx
      self.sends[idx].append(loop.ts.vector_ts.learner_step(idx))
      real_send(loop, step_metrics)
      with self._cv:
        if idx in self._awaiting_send:  # Its first send since it rejoined: the others may go on.
          self._awaiting_send.discard(idx)
          self._cv.notify_all()

    def write_metrics(loop, metrics, step, is_training, run_step=None):
      idx = loop.learner.learner_idx
      if is_training:
        self.logged[idx].append(step)
      real_write(loop, metrics, step, is_training, run_step)
      error = self._log_failures.get(idx, {}).get(step) if is_training else None
      if error is not None:  # On the logging thread, as the logger's own StopTraining for target_eval_loss.
        raise error

    def logger_write(logger, metrics, step, metric_type="train"):
      if metric_type == "train" and not isinstance(logger, threaded_diloco._RunMetricLogger):  # pylint: disable=protected-access
        self.written[int(logger.config.run_name.rsplit("_", 1)[1])].append(step)
      return real_logger_write(logger, metrics, step, metric_type)

    def select(policy, syncer_ts, timeout=None):
      offline_before = policy.offline_learners
      decision = real_select(policy, syncer_ts, timeout=timeout)
      if decision is None:  # The syncer times out; its TimeoutError ends the run.
        return decision
      offline = offline_before & policy.offline_learners  # Offline while the syncer decided it.
      with self._cv:
        self.decisions.append((decision, offline))
        self._budget_done = policy.is_complete(decision.syncer_ts)
        for idx, since in list(self._down.items()):
          outage_over = since is not None and sum(idx in off for _, off in self.decisions[since:]) >= self._outage
          if outage_over and self._may_return(idx):
            del self._down[idx]  # Its slice is back.
            self._recovering.add(idx)
        self._cv.notify_all()
      return decision

    def pull(syncer, decision, offline_counts):
      self.published_before_pull.append(syncer.latest_syncer_ts() == decision.syncer_ts)
      return real_pull(syncer, decision, offline_counts)

    def prefetcher_init(prefetcher, channel, learner_idx, *args, start_key, **kwargs):
      self.start_keys[learner_idx].append(start_key)
      real_prefetcher_init(prefetcher, channel, learner_idx, *args, start_key=start_key, **kwargs)

    def quarantine(learner, cause):
      with self._cv:
        self.quarantines.append((learner.learner_idx, cause, len(self.decisions)))
        self._awaiting_send.discard(learner.learner_idx)  # It failed again before it sent.
        if learner.learner_idx in self._down and self._outage:
          self._down[learner.learner_idx] = len(self.decisions)
        else:  # It needs no slices, or they are back at once.
          self._down.pop(learner.learner_idx, None)
          self._recovering.add(learner.learner_idx)
      real_quarantine(learner, cause)

    def rejoin(learner):
      real_rejoin(learner)
      with self._cv:
        self.rejoins.append((learner.learner_idx, len(self.decisions)))
        self._recovering.discard(learner.learner_idx)
        self._awaiting_send.add(learner.learner_idx)
        self._cv.notify_all()

    def serve(coordinator, learner_id, timestamp, step, train_state, host_mesh, data_cursor_fn=None):
      served = real_serve(coordinator, learner_id, timestamp, step, train_state, host_mesh, data_cursor_fn)
      if served:
        self.served.append((learner_id, timestamp, step, _host_leaves(train_state)))
      return served

    def recover(coordinator, policy, *args, **kwargs):
      result = real_recover(coordinator, policy, *args, **kwargs)
      self.events.append(("recovered", policy.learner_id))
      self.recoveries.append((policy.learner_id, result, _host_leaves(result.snapshot.train_state)))
      return result

    def wait_for_slices(manager, **kwargs):
      self.slice_waits[manager._learner_id] += 1  # pylint: disable=protected-access
      return real_wait(manager, **kwargs)

    def get_active_slice_indices(slice_to_devices, checker=None):
      del checker
      with self._cv:
        return frozenset(s for s in slice_to_devices if s not in self._down)

    def reshard(sources, destinations, donate, cache_resharding_plans):
      del donate, cache_resharding_plans
      return jax.device_put(sources, destinations)

    yield from (
        (threaded_diloco.train_utils, "setup_train_loop", setup_train_loop),
        (threaded_diloco.train_utils, "jit_train_and_eval_step", jit_train_and_eval_step),
        (threaded_diloco._TrainLoop, "run", run_loop),  # pylint: disable=protected-access
        (threaded_diloco._TrainLoop, "_receive", receive),  # pylint: disable=protected-access
        (threaded_diloco._TrainLoop, "_send", send),  # pylint: disable=protected-access
        (threaded_diloco._TrainLoop, "_write_metrics", write_metrics),  # pylint: disable=protected-access
        (metric_logger.MetricLogger, "write_metrics", logger_write),
        (MinimumReadySyncerPolicy, "select_next_quorum", select),
        (threaded_diloco.OuterSyncer, "_pull", pull),
        (threaded_diloco._UpdatePrefetcher, "__init__", prefetcher_init),  # pylint: disable=protected-access
        (threaded_diloco.Learner, "quarantine", quarantine),
        (threaded_diloco.Learner, "_rejoin", rejoin),
        (PeerRecoveryCoordinator, "serve", serve),
        (PeerRecoveryCoordinator, "recover", recover),
        (PeerRecoveryCoordinator, "withdraw", logged("withdraw", real_withdraw)),
        (InterThreadChannel, "reset_participant", logged("reset", real_reset)),
        (policy_lib.SyncerPolicyBase, "mark_learner_offline", logged("offline", real_offline)),
        (policy_lib.SyncerPolicyBase, "mark_learner_online", logged("online", real_online)),
        (LearnerElasticManager, "wait_for_slices", wait_for_slices),
        (syncer_mesh, "tpu_devices_by_slice", lambda: {i: [device] for i, device in enumerate(d)}),
        (pw_elastic, "get_slice_to_devices", lambda devices: {d.index(x): [x] for x in devices}),
        (pw_elastic, "get_active_slice_indices", get_active_slice_indices),
        (syncer_mesh.pw_reshard, "reshard", reshard),
        # On CPU every one-device mesh's "colocated CPUs" would be CPU:0, learner 0's device: give each learner its own.
        (threaded_diloco.colocated_python, "colocated_cpu_devices", lambda mesh: mesh),
    )

  def run(self, *extra):
    """Trains with the test argv plus `extra`; returns self."""
    with contextlib.ExitStack() as stack:
      for target, name, replacement in self._patches():
        stack.enter_context(mock.patch.object(target, name, replacement))
      train.main(_argv(self._test.output_dir, *extra))
    return self

  def offline_decisions(self, learner):
    """The outer steps the syncer decided while `learner` was offline."""
    return [decision for decision, offline in self.decisions if learner in offline]


class _FakeTrace:
  """Stands in for the process-wide `jax.profiler` trace, which only one caller may run at a time."""

  def __init__(self):
    self.lock = threading.Lock()
    self.owner = None
    self.events = []  # ("start" or "stop", thread name).

  def start_trace(self, *args, **kwargs):
    del args, kwargs
    with self.lock:
      self.events.append(("start", threading.current_thread().name))
      if self.owner is not None:
        raise RuntimeError(f"Profile has already been started (by {self.owner}).")
      self.owner = threading.current_thread().name

  def stop_trace(self):
    with self.lock:
      self.events.append(("stop", threading.current_thread().name))
      if self.owner is None:
        raise RuntimeError("No profile started.")
      self.owner = None


class _FailoverRun(_Run):
  """A `_Run` that also records who writes the run's outputs (`RunOutputs`), by phase of learner 0's outage.

  Phases: "before" learner 0 went offline, "outage" until it rejoined, "after". The role moves strictly within the
  outage: `quarantines` grows before learner 0 is marked unhealthy, `rejoins` after it is marked healthy again. Events,
  not timing, order the handovers: learners 1 and 2 hold from learner 0's quarantine until it released the role (so
  that learner 1 takes it over well before the end of the budget), learner 0's slices come back only once learner 1 has
  held the role for a few run steps, and learner 2 holds until learner 0 has taken the role back.

  Attributes:
    claims: (learner, run step, phase) per step a learner started holding the role, in order.
    run_writes: Run steps written to the run-level outputs, in order.
    goodput: Learner -> (phase, whether its step recorded goodput, whether its data loader did) per train step.
    trace: The fake profiler trace.
  """

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.claims, self.run_writes, self.goodput = [], [], collections.defaultdict(list)
    self.holder_threads = {}  # Thread name -> the learner that claimed the role on it.
    self.trace = _FakeTrace()
    self._local = threading.local()
    self._handed_over = False  # Learner 0 released the role during its outage.

  def _may_return(self, idx):
    # Learner 0's slices come back only once learner 1 held the role through a profile window (run steps 4 and 5).
    with self._cv:
      return idx != 0 or any(learner == 1 and run_step >= 5 for learner, run_step, _ in self.claims)

  def _holds(self, idx):
    # Learner 2 also waits for learner 0 to take the role back, so that the run cannot end before it does.
    with self._cv:
      back = any(i == 0 for i, _ in self.rejoins)
      reclaimed = any(learner == 0 and phase == "after" for learner, _, phase in self.claims)
      handing_over = any(i == 0 for i, _, _ in self.quarantines) and not self._handed_over
    if self._hold and idx != 0 and handing_over:
      return True
    return super()._holds(idx) or (self._hold and idx == 2 and back and not reclaimed)

  def phase(self):
    with self._cv:
      if not any(i == 0 for i, _, _ in self.quarantines):
        return "before"
      return "after" if any(i == 0 for i, _ in self.rejoins) else "outage"

  def _patches(self):
    yield from super()._patches()  # Applied as they are yielded: `real_jit` below is the base run's spy.
    real_claim, real_write = threaded_diloco.RunOutputs.claim, threaded_diloco.RunOutputs.write
    real_release = threaded_diloco.RunOutputs.release
    real_jit = threaded_diloco.train_utils.jit_train_and_eval_step

    def claim(outputs, learner_idx):
      run_step = real_claim(outputs, learner_idx)
      if run_step is not None:
        with self._cv:
          self.claims.append((learner_idx, run_step, self.phase()))
          self.holder_threads[threading.current_thread().name] = learner_idx
          self._cv.notify_all()
      return run_step

    def release(outputs, learner_idx):
      real_release(outputs, learner_idx)
      with self._cv:
        if learner_idx == 0 and any(i == 0 for i, _, _ in self.quarantines):
          self._handed_over = True
          self._cv.notify_all()

    def write(outputs, metrics, run_step):
      self.run_writes.append(run_step)
      return real_write(outputs, metrics, run_step)

    @contextlib.contextmanager
    def record_goodput(recorder, *args):
      del args
      self._local.recorder = recorder  # Read by the train step it wraps, on the same thread.
      yield

    def jit_train_and_eval_step(config, *args, **kwargs):
      p_train, p_eval = real_jit(config, *args, **kwargs)
      idx = config.data_replica_index

      def train_step(state, batch):
        loader = self.loops[idx][-1].data_loader
        self.goodput[idx].append((self.phase(), self._local.recorder is not None, loader.goodput_recorder is not None))
        return p_train(state, batch)

      return train_step, p_eval

    yield from (
        (threaded_diloco.RunOutputs, "claim", claim),
        (threaded_diloco.RunOutputs, "release", release),
        (threaded_diloco.RunOutputs, "write", write),
        (threaded_diloco, "maybe_record_goodput", record_goodput),
        (threaded_diloco.train_utils, "jit_train_and_eval_step", jit_train_and_eval_step),
        (train, "create_goodput_recorder", lambda config: mock.Mock(name="recorder")),
        (jax.profiler, "start_trace", self.trace.start_trace),
        (jax.profiler, "stop_trace", self.trace.stop_trace),
    )


def _skip_unless_four_devices(test):
  if jax.device_count() < 4:
    test.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")


class RecoveryEndToEndTest(parameterized.TestCase):
  """Runs train.py with three learners and a dedicated syncer, and injects learner failures."""

  def setUp(self):
    super().setUp()
    _skip_unless_four_devices(self)
    self.output_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.output_dir, ignore_errors=True)

  def _assert_monotonic_syncer_clock(self, run):
    for (a, _), (b, _) in zip(run.decisions, run.decisions[1:]):
      self.assertEqual(b.syncer_step, a.syncer_step + 1)
      for i in range(_NUM_LEARNERS):
        self.assertGreaterEqual(b.syncer_ts.vector_ts.learner_step(i), a.syncer_ts.vector_ts.learner_step(i))
        self.assertGreaterEqual(b.syncer_ts.total_tokens[i], a.syncer_ts.total_tokens[i])

  def test_slice_down_quarantines_the_learner_and_it_rejoins_from_a_peer(self):
    fail_call, outage = 2, 3
    run = _Run(self, failures={1: {fail_call: _slice_down(1)}}, outage=outage).run("steps=12", *_ELASTIC)

    # Learner 1 alone went offline, once, and came back; the others and the syncer kept going with M = 2.
    self.assertEqual([(i, type(e)) for i, e, _ in run.quarantines], [(1, jax.errors.JaxRuntimeError)])
    # In the order the peers and the syncer rely on (withdrawals repeat: on the fault, on leaving the loop, by recover).
    learner_1 = [event for event, learner in run.events if learner == 1]
    first = {event: learner_1.index(event) for event in ("withdraw", "offline", "reset", "recovered", "online")}
    self.assertEqual(sorted(first, key=first.get), ["withdraw", "offline", "reset", "recovered", "online"])
    self.assertEqual([learner_1.count(event) for event in ("offline", "reset", "online")], [1, 1, 1])
    self.assertEqual([i for i, _ in run.rejoins], [1])
    self.assertEqual(run.slice_waits, {1: 1})
    during = run.offline_decisions(1)
    self.assertGreaterEqual(len(during), outage)
    for decision in during:
      self.assertEqual(sorted(decision.participating_envelopes), [0, 2])
      np.testing.assert_array_equal(decision.weights, [1.0, 0.0, 1.0])
    rejoined_at = run.rejoins[0][1]
    self.assertTrue(any(1 in d.participating_envelopes for d, _ in run.decisions[:rejoined_at]))  # Before it failed.
    self.assertTrue(any(1 in d.participating_envelopes for d, _ in run.decisions[rejoined_at:]))  # After it rejoined.
    budget = policy_lib.ContinuationBudget(policy_lib.CompletionMode.LEARNER_STEPS, _NUM_LEARNERS * 12)
    self.assertTrue(budget.is_complete(run.decisions[-1][0].syncer_ts))

    # It copied a healthy peer's whole train state (parameters, optimizer state and step) at that peer's boundary.
    self.assertLen(run.recoveries, 1)
    learner, result, recovered = run.recoveries[0]
    donor = result.snapshot.donor_id
    self.assertEqual(learner, 1)
    self.assertIn(donor, (0, 2))
    [handoff] = [s for s in run.served if s[0] == donor and s[2] == result.snapshot.step]
    self.assertEqual(handoff[1], result.snapshot.donor_ts)
    self.assertTrue(_same_leaves(recovered, handoff[3]), "The recovered state differs from the donor's.")
    # The donor had applied every update learner 1's mailbox reset dropped: at least those decided before it failed.
    quarantined_at = run.quarantines[0][2]
    self.assertGreaterEqual(result.snapshot.donor_ts.vector_ts.syncer_step, quarantined_at - 1)
    self.assertEqual(result.timestamp.vector_ts.syncer_step, result.snapshot.donor_ts.vector_ts.syncer_step)

    # Monotonic clocks: the syncer's never moves back, and learner 1's sends after rejoining are fresh to it.
    self._assert_monotonic_syncer_clock(run)
    merged_before = max(d.syncer_ts.vector_ts.learner_step(1) for d, _ in run.decisions[:rejoined_at])
    self.assertEqual(result.timestamp.vector_ts.learner_step(1), merged_before)
    self.assertEqual(result.syncer_seen_learner_step, merged_before)
    sends_after = run.sends[1][fail_call:]
    self.assertTrue(sends_after)
    self.assertGreater(sends_after[0], merged_before)
    self.assertEqual(sends_after, sorted(set(sends_after)))

    # Its train steps continue from the donor's count, and it kept its own data iterator: one batch per step call.
    self.assertEqual(run.logged[1][:fail_call], list(range(fail_call)))
    after = run.logged[1][fail_call:]
    self.assertEqual(after, list(range(result.snapshot.step, result.snapshot.step + len(after))))
    self.assertLen(run.loops[1], 2)
    self.assertIs(run.loops[1][0].data_loader, run.loops[1][1].data_loader)
    self.assertEqual(run.loops[1][0].snapshots.size, 0)  # Its unmerged sends were dropped with their snapshots.
    self.assertEqual(run.batches, run.calls)
    # Its logger dropped the metrics it held back (on its lost devices), and wrote on after rejoining.
    self.assertEqual(run.written[1][: fail_call - 1], list(range(fail_call - 1)))
    self.assertNotIn(fail_call - 1, run.written[1])
    self.assertIn(result.snapshot.step, run.written[1])
    # The rejoined prefetch thread reads past the updates the donor's state holds.
    self.assertEqual(run.start_keys[1], [INITIAL_STEP, result.timestamp.vector_ts.syncer_step])
    # A learner recovering meanwhile rejoins above what the syncer merged, so it publishes each decision before pulling.
    self.assertTrue(run.published_before_pull)
    self.assertTrue(all(run.published_before_pull))

  @parameterized.named_parameters(("train_step", False), ("prefetch_thread", True))
  def test_slice_down_in_a_helper_thread_is_handed_to_the_learner(self, in_prefetch):
    """A slice-down raised by the prefetch thread is recovered from like one in the train step."""
    # Its slices are back at once (outage 0): the others hold from its quarantine on, so the run cannot end first.
    if not in_prefetch:
      run = _Run(self, failures={1: {2: _slice_down(1)}}, outage=0).run("steps=12", *_ELASTIC)
    else:
      real_to_learner, moves = threaded_diloco.SyncerLink.to_learner, collections.Counter()

      def to_learner(link, fragment):
        if link.mesh.devices.flat[0] == jax.devices()[1]:
          moves[1] += 1
          if moves[1] == 1:  # Its first syncer update.
            raise _slice_down(1)
        return real_to_learner(link, fragment)

      self.enter_context(mock.patch.object(threaded_diloco.SyncerLink, "to_learner", to_learner))
      run = _Run(self, outage=0).run("steps=12", *_ELASTIC)
    self.assertEqual([i for i, _, _ in run.quarantines], [1])
    self.assertEqual([i for i, _ in run.rejoins], [1])
    self.assertLen(run.recoveries, 1)

  def test_learners_blocked_at_their_overlap_bound_serve_the_recovery(self):
    """With M_min = K the syncer waits for learner 1, so the others block at their overlap bound; they still serve."""
    run = _Run(self, failures={1: {2: _slice_down(1)}}, outage=0, hold=False)
    run.run("steps=8", *_ELASTIC, "diloco_min_ready_learners=3", "threaded_diloco_transport_timeout_seconds=20")
    self.assertEqual([i for i, _ in run.rejoins], [1])
    self.assertEqual(run.offline_decisions(1), [])  # No quorum without it.
    self.assertLen(run.recoveries, 1)
    self.assertTrue(all(len(d.participating_envelopes) == _NUM_LEARNERS for d, _ in run.decisions))

  def test_a_logging_failure_during_a_recovery_still_aborts_the_run(self):
    """A failure of learner 1's logging thread that its slice-down does not explain is not swallowed by its recovery."""
    error, real_write = ValueError("metrics writer failed"), threaded_diloco._TrainLoop._write_metrics  # pylint: disable=protected-access

    def write_metrics(loop, metrics, step, is_training, run_step=None):
      if loop.learner.learner_idx == 1 and is_training and step == 1:
        time.sleep(0.5)  # Lands after its next step raised the slice-down.
        raise error
      return real_write(loop, metrics, step, is_training, run_step)

    self.enter_context(mock.patch.object(threaded_diloco._TrainLoop, "_write_metrics", write_metrics))  # pylint: disable=protected-access
    with self.assertRaises(ValueError) as ctx:
      _Run(self, failures={1: {2: _slice_down(1)}}, outage=0).run("steps=12", *_ELASTIC)
    self.assertIs(ctx.exception, error)

  def test_fatal_error_in_a_learner_aborts_the_run_with_it(self):
    error = ValueError("learner 1 failed")
    start = time.monotonic()
    with self.assertRaises(ValueError) as ctx:
      _Run(self, failures={1: {2: error}}).run("steps=12", *_ELASTIC)
    self.assertIs(ctx.exception, error)
    self.assertLess(time.monotonic() - start, _TIMEOUT_SECONDS)

  def test_recoveries_beyond_elastic_max_retries_stop_the_run(self):
    first, second = _slice_down(1), _slice_down(1)
    run = _Run(self, failures={1: {2: first, 4: second}}, outage=2)
    with self.assertRaises(jax.errors.JaxRuntimeError) as ctx:
      run.run("steps=12", *_ELASTIC, "elastic_max_retries=1")
    self.assertIs(ctx.exception, second)
    self.assertEqual([(i, e) for i, e, _ in run.quarantines], [(1, first)])
    self.assertEqual([i for i, _ in run.rejoins], [1])

  def test_learner_that_needs_peer_recovery_recovers_without_waiting_for_slices(self):
    """Learner 1's mailbox is cleared while it stalls: it recovers from a peer instead of raising, elasticity off."""
    run = _Run(self, stall=(1, 2)).run("steps=12")
    self.assertEqual([(i, type(e)) for i, e, _ in run.quarantines], [(1, threaded_diloco._PeerRecoveryNeeded)])  # pylint: disable=protected-access
    self.assertEqual([i for i, _ in run.rejoins], [1])
    self.assertEqual(run.slice_waits, {})
    self.assertIsNone(run.loops[1][0].learner.elastic)
    self.assertLen(run.recoveries, 1)
    learner, result, recovered = run.recoveries[0]
    self.assertEqual(learner, 1)
    [handoff] = [s for s in run.served if s[0] == result.snapshot.donor_id and s[2] == result.snapshot.step]
    self.assertTrue(_same_leaves(recovered, handoff[3]))
    self.assertTrue(any(1 in d.participating_envelopes for d, _ in run.decisions[run.rejoins[0][1] :]))
    self._assert_monotonic_syncer_clock(run)
    # Its devices are healthy: its logger kept the metrics it held back (of its stalled step) and wrote them.
    self.assertIn(2, run.written[1])

  def test_learner_0_failure_hands_the_run_outputs_over_and_back(self):
    """Learner 0 goes down in a profile window: learner 1 takes the run's outputs over, and hands them back."""
    metrics_file = f"{self.output_dir}/metrics.txt"
    run = _FailoverRun(self, failures={0: {2: _slice_down(0)}}, outage=3)
    run.run(
        "steps=12",
        *_ELASTIC,
        f"metrics_file={metrics_file}",
        "profiler=xplane",
        "skip_first_n_steps_for_profiler=1",
        "profiler_steps=2",
        "profile_periodically_period=3",  # Windows: run steps 1-2, 4-5, 7-8 and 10-11; learner 0 fails in step 2.
    )
    self.assertEqual([i for i, _, _ in run.quarantines], [0])
    self.assertEqual([i for i, _ in run.rejoins], [0])  # The run completed: the dedicated syncer outlived learner 0.
    # One holder at a time: learner 0, then learner 1 while learner 0 is down, then learner 0 again; run steps count
    # on across the handovers (learner 0's step 2 was lost).
    holders = [learner for learner, _, _ in run.claims]
    self.assertEqual([learner for i, learner in enumerate(holders) if not i or learner != holders[i - 1]], [0, 1, 0])
    self.assertEqual({phase for learner, _, phase in run.claims if learner == 1}, {"outage"})
    self.assertEqual({phase for learner, _, phase in run.claims if learner == 0}, {"before", "after"})
    run_steps = [run_step for _, run_step, _ in run.claims]
    self.assertEqual(run_steps, list(range(len(run_steps))))
    # The run-level metrics: in run-step order, without duplicates, as the metrics file has them.
    self.assertEqual(run.run_writes, sorted(set(run.run_writes)))
    self.assertEqual(set(run.run_writes), set(run_steps) - {2})
    with open(metrics_file, encoding="utf8") as f:
      self.assertEqual([json.loads(line)["step"] for line in f], [float(step) for step in run.run_writes])
    # Learner 0's trace, open when it went down, was stopped before learner 1 started one (a second start raises).
    events = [(event, run.holder_threads.get(thread)) for event, thread in run.trace.events]  # None: the main thread.
    first_start_by_1 = events.index(("start", 1))
    self.assertEqual(events[:first_start_by_1], [("start", 0), ("stop", 0)])
    self.assertIsNone(run.trace.owner)
    # Goodput (of steps and of data loading) is recorded by the holder only.
    for learner, phases in ((0, {"before", "after"}), (1, {"outage"}), (2, set())):
      self.assertEqual({phase for phase, step, _ in run.goodput[learner] if step}, phases, f"learner {learner}")
      self.assertEqual({phase for phase, _, loader in run.goodput[learner] if loader}, phases, f"learner {learner}")

  @parameterized.named_parameters(("learner_0", 0), ("learner_1", 1))
  def test_slice_down_during_setup_takes_the_learner_offline_until_it_sets_up_again(self, failed):
    self.enter_context(mock.patch.object(train, "create_goodput_recorder", lambda config: mock.Mock(name="recorder")))
    run = _Run(self, setup_failures={failed: _slice_down(failed)}).run("steps=12", *_ELASTIC)
    # It went offline while it set up, waited for all of its slices, then came back and set up again.
    self.assertEqual((run.quarantines[0][0], type(run.quarantines[0][1])), (failed, jax.errors.JaxRuntimeError))
    self.assertEqual(run.setups, {i: 1 + (i == failed) for i in range(_NUM_LEARNERS)})
    self.assertEqual((run.slice_waits, run.rejoins[0][0]), ({failed: 1}, failed))
    # Learner 0 records the goodput of its setup once, not again when it sets up a second time.
    self.assertEqual([recorder is not None for recorder in run.setup_recorders[failed]], [failed == 0, False])
    # Set up late, it caught up, or recovered from a peer if its mailbox reset had dropped updates.
    for learner, cause, _ in run.quarantines[1:]:
      self.assertEqual((learner, type(cause)), (failed, threaded_diloco._PeerRecoveryNeeded))  # pylint: disable=protected-access
    self.assertLen(run.quarantines, len(run.rejoins))
    # The others and the syncer kept going without it (M = 2), and merged it once it was back.
    during = run.offline_decisions(failed)
    self.assertGreaterEqual(len(during), 3)  # Its outage.
    others = [i for i in range(_NUM_LEARNERS) if i != failed]
    for decision in during:
      self.assertEqual(sorted(decision.participating_envelopes), others)
    self.assertTrue(any(failed in d.participating_envelopes for d, _ in run.decisions[run.rejoins[-1][1] :]))
    budget = policy_lib.ContinuationBudget(policy_lib.CompletionMode.LEARNER_STEPS, _NUM_LEARNERS * 12)
    self.assertTrue(budget.is_complete(run.decisions[-1][0].syncer_ts))
    self._assert_monotonic_syncer_clock(run)

  def test_the_others_keep_deciding_while_a_learner_sets_up_again(self):
    """With diloco_min_ready_learners=0 every online learner is in each quorum: one that sets up again is offline."""
    run = _Run(self, setup_failures={1: _slice_down(1)}, hold=False, resetup_decisions=3)
    run.run("steps=12", "diloco_min_ready_learners=0", *_ELASTIC)
    self.assertEqual((run.setups[1], run.slice_waits), (2, {1: 1}))
    self.assertGreaterEqual(run.resetup_progress[1], 3)  # Online during its setup, it would have held up every quorum.
    self.assertEqual(run.rejoins[0][0], 1)
    budget = policy_lib.ContinuationBudget(policy_lib.CompletionMode.LEARNER_STEPS, _NUM_LEARNERS * 12)
    self.assertTrue(budget.is_complete(run.decisions[-1][0].syncer_ts))

  def test_fatal_error_during_setup_still_aborts_the_run(self):
    with self.assertRaisesRegex(RuntimeError, "injected setup failure"):
      _Run(self, setup_failures={1: RuntimeError("injected setup failure")}).run("steps=12", *_ELASTIC)

  def test_a_learner_out_of_data_goes_offline_and_the_others_complete_the_budget(self):
    run = _Run(self, data_ends={1: 3}).run("steps=12")
    # Learner 1 went offline for good once its 3 batches were trained on, dropping its unmerged sends, and never rejoined.
    learner_1 = [event for event, learner in run.events if learner == 1]
    self.assertEqual([learner_1.count(event) for event in ("offline", "reset", "online")], [1, 1, 0])
    self.assertEqual((run.quarantines, run.rejoins, run.calls[1]), ([], [], 3))
    retired_at = next(i for i, (_, offline) in enumerate(run.decisions) if 1 in offline)
    self.assertTrue(any(1 in d.participating_envelopes for d, _ in run.decisions[:retired_at]))
    for decision, offline in run.decisions[retired_at:]:
      self.assertEqual((offline, sorted(decision.participating_envelopes)), ({1}, [0, 2]))
    # The others completed the budget without it: K * steps merged learner steps.
    budget = policy_lib.ContinuationBudget(policy_lib.CompletionMode.LEARNER_STEPS, _NUM_LEARNERS * 12)
    self.assertTrue(budget.is_complete(run.decisions[-1][0].syncer_ts))
    self._assert_monotonic_syncer_clock(run)

  def test_too_few_learners_left_with_data_end_the_run_gracefully(self):
    run = _Run(self, data_ends={1: 3, 2: 3}).run("steps=12")  # Does not raise, as in train_loop.
    # With M = 2 the first of them to run out goes offline; the second cannot, and ends the run before its budget.
    self.assertLen([learner for event, learner in run.events if event == "offline"], 1)
    budget = policy_lib.ContinuationBudget(policy_lib.CompletionMode.LEARNER_STEPS, _NUM_LEARNERS * 12)
    self.assertFalse(budget.is_complete(run.decisions[-1][0].syncer_ts))

  def test_any_other_stop_training_still_ends_the_run(self):
    """E.g. the logger's for target_eval_loss: the first learner to reach the target ends the run, as in train_loop."""
    reached = exceptions.StopTraining("Target loss reached (injected).")
    run = _Run(self, log_failures={1: {3: reached}}).run("steps=12")  # Does not raise, as in train_loop.
    self.assertEqual([learner for event, learner in run.events if event == "offline"], [])  # Nobody retired.
    budget = policy_lib.ContinuationBudget(policy_lib.CompletionMode.LEARNER_STEPS, _NUM_LEARNERS * 12)
    self.assertFalse(budget.is_complete(run.decisions[-1][0].syncer_ts))

  def test_a_run_completes_while_a_learner_waits_for_its_slices(self):
    run = _Run(self, failures={1: {2: _slice_down(1)}}, outage=1000, hold=False)
    start = time.monotonic()
    run.run("steps=12", *_ELASTIC)
    self.assertEqual([i for i, _, _ in run.quarantines], [1])
    self.assertEqual((run.rejoins, run.slice_waits), ([], {1: 1}))  # Its slices never came back.
    self.assertLess(time.monotonic() - start, _TIMEOUT_SECONDS)  # It stopped waiting once the run completed.

  def test_every_learner_down_at_once_ends_the_run(self):
    together = threading.Barrier(_NUM_LEARNERS)
    real_quarantine = threaded_diloco.Learner.quarantine

    def quarantine(learner, cause):
      together.wait(timeout=_TIMEOUT_SECONDS)  # None recovers before all are down.
      real_quarantine(learner, cause)

    self.enter_context(mock.patch.object(threaded_diloco.Learner, "quarantine", quarantine))
    failures = {i: {1: _slice_down(i)} for i in range(_NUM_LEARNERS)}  # Step 1 needs no merge (max_lead_steps = 2).
    start = time.monotonic()
    with self.assertRaisesRegex(RecoveryTimeoutError, "every learner is down"):
      _Run(self, failures=failures, outage=0, hold=False).run("steps=12", *_ELASTIC)
    self.assertLess(time.monotonic() - start, _TIMEOUT_SECONDS)

  def test_a_participant_whose_fragment_cannot_be_read_is_dropped_and_recovers(self):
    """The syncer cannot read learner 1's snapshot (its host is lost): it merges without it and takes it offline."""
    real_materialize, merged, failed = HostSnapshotStore.materialize, [], []
    real_merging_only = threaded_diloco._merging_only  # pylint: disable=protected-access

    def materialize(store, message, fragment_id, target_mesh):
      if store._host_mesh.devices.flat[0] == jax.devices()[1] and message.local_step >= 2 and not failed:  # pylint: disable=protected-access
        failed.append(message.local_step)
        raise _slice_down(1)
      return real_materialize(store, message, fragment_id, target_mesh)

    def merging_only(decision, participants):
      merged.append((sorted(decision.participating_envelopes), sorted(participants)))
      return real_merging_only(decision, participants)

    self.enter_context(mock.patch.object(HostSnapshotStore, "materialize", materialize))
    self.enter_context(mock.patch.object(threaded_diloco, "_merging_only", merging_only))
    run = _Run(self, outage=0).run("steps=12", *_ELASTIC)
    self.assertLen(failed, 1)
    self.assertTrue(any(1 in before and 1 not in after for before, after in merged))
    # Learner 1 learned it was taken offline and recovered from a peer, without waiting for slices.
    self.assertLen(run.quarantines, 1)
    learner, cause, _ = run.quarantines[0]
    self.assertEqual((learner, type(cause)), (1, threaded_diloco._PeerRecoveryNeeded))  # pylint: disable=protected-access
    self.assertIn("took learner 1 offline", str(cause))
    self.assertEqual([i for i, _ in run.rejoins], [1])
    self.assertEqual(run.slice_waits, {})
    self._assert_monotonic_syncer_clock(run)

  def test_a_fragment_lost_after_a_snapshot_logged_it_leaves_every_saved_step_restorable(self):
    """With checkpointing: learner 1's host is lost once a decision logged its fragment in a snapshot in progress.

    Events, not timing, make such a decision: learner 1 holds a send until a snapshot it has not acked is in progress
    past the outer step the send is stamped with. The send then is in flight for that snapshot (stamped before it),
    and the next decision merges it while learners 0 and 2 keep the quorums going. Once the syncer has lost its
    fragment, they hold until learner 1 has recovered, so that the run cannot complete first.
    """
    # pylint: disable=protected-access
    real_pull, real_send = threaded_diloco.OuterSyncer._pull, threaded_diloco._TrainLoop._send
    lost, pending = [], []

    def in_flight(snapshots, stamp):
      """Whether a snapshot past `stamp` waits for learner 1's ack, so that a send stamped `stamp` would be logged."""
      with snapshots._lock:  # pylint: disable=protected-access
        manager = snapshots._manager  # pylint: disable=protected-access
        return any(1 in manager.pending_acks(s) and stamp < s for s in manager.in_progress_steps)

    def send(loop, step_metrics):  # Until a decision logged one of its sends (maybe an earlier one) for a snapshot.
      learner = loop.learner
      if learner.learner_idx == 1:
        stamp, deadline = loop.ts.vector_ts.syncer_step, time.monotonic() + _TIMEOUT_SECONDS
        while not (lost or in_flight(learner.syncer.snapshots, stamp)) and time.monotonic() < deadline:
          learner.channel.raise_if_aborted()
          time.sleep(0.01)
      real_send(loop, step_metrics)

    def pull(syncer, decision, offline_counts):
      decision, pulled = real_pull(syncer, decision, offline_counts)
      envelope = decision.participating_envelopes.get(1)
      snapshots = syncer.snapshots
      with snapshots._lock:  # pylint: disable=protected-access
        manager = snapshots._manager  # pylint: disable=protected-access
        logged = not lost and envelope is not None and 1 in manager.copies_needed({1: envelope})
        if logged:
          stamp = envelope.timestamp.vector_ts.syncer_step  # Snapshots it is not the ack of log it.
          pending.extend(s for s in manager.in_progress_steps if 1 in manager.pending_acks(s) and stamp < s)
      if logged:  # Its pull fails once waited for, off the decision thread, after `_report` logged it.
        lost.append(decision.syncer_step)
        broken = {key: mock.Mock(**{"block_until_ready.side_effect": _slice_down(1)}) for key in pulled[0][1]}
        pulled = [{**fragments, 1: broken} for fragments in pulled]
        with run._cv:  # pylint: disable=protected-access
          run._recovering.add(1)  # pylint: disable=protected-access
      return decision, pulled

    self.enter_context(mock.patch.object(threaded_diloco.OuterSyncer, "_pull", pull))
    self.enter_context(mock.patch.object(threaded_diloco._TrainLoop, "_send", send))  # pylint: disable=protected-access
    run = _Run(self, outage=0)
    run.run("steps=12", "enable_checkpointing=true", "checkpoint_period=2", *_ELASTIC)
    self.assertLen(lost, 1)
    self.assertEqual([i for i, _ in run.rejoins], [1])  # Taken offline, it recovered from a peer.
    directory = f"{self.output_dir}/threaded_diloco_unit/checkpoints"
    outer_steps = sorted(int(name) for name in os.listdir(f"{directory}/outer") if name.isdigit())
    self.assertTrue(pending and set(pending) <= set(outer_steps), (pending, outer_steps))
    for step in pending:  # Saved without the lost fragment: learner 1 restores from a peer.
      self.assertIn(1, coordinated_checkpointing.omitted_learners(directory, step))
    for step in outer_steps:  # Every outer step is consistent, so a restart may resume from any.
      kept = set(range(_NUM_LEARNERS)) - coordinated_checkpointing.omitted_learners(directory, step)
      for i in kept:
        self.assertIn(step, coordinated_checkpointing.finalized_learner_steps(directory, i), (step, i))

  def test_telemetry_reports_each_outer_step_as_merged_without_a_fragment_lost_with_its_host(self):
    """Learner 1's host is lost once a decision merged its fragment; the outer step, off the decision thread, drops it."""
    syncer_cls = threaded_diloco.OuterSyncer
    real_pull, real_outer_step = syncer_cls._pull, syncer_cls._outer_step  # pylint: disable=protected-access
    real_write = threaded_diloco.RunOutputs.write_outer_step
    lost, merged, written = {}, {}, {}

    def summary(decision_or_telemetry):
      if isinstance(decision_or_telemetry, policy_lib.QuorumDecision):
        participants = decision_or_telemetry.participating_envelopes
        return sorted(participants), len(participants) / _NUM_LEARNERS, decision_or_telemetry.merged_tokens
      t = decision_or_telemetry
      return sorted(t.fragment_staleness_steps), t.realized_quorum_ratio, t.merged_tokens

    def pull(syncer, decision, offline_counts):
      decision, pulled = real_pull(syncer, decision, offline_counts)
      if not lost and decision.syncer_step >= 3 and 1 in decision.participating_envelopes:
        lost[decision.syncer_step] = summary(decision)  # As decided: the loss shows once its fragment is waited for.
        broken = {key: mock.Mock(**{"block_until_ready.side_effect": _slice_down(1)}) for key in pulled[0][1]}
        pulled = [{**fragments, 1: broken} for fragments in pulled]
      return decision, pulled

    def run_outer_step(syncer, decision, pulled):
      merged[decision.syncer_step] = summary(decision)
      return real_outer_step(syncer, decision, pulled)

    def write(outputs, telemetry, learner_merged_tokens=None):
      written[telemetry.syncer_step] = summary(telemetry)
      return real_write(outputs, telemetry, learner_merged_tokens)

    self.enter_context(mock.patch.object(threaded_diloco.OuterSyncer, "_pull", pull))
    self.enter_context(mock.patch.object(threaded_diloco.OuterSyncer, "_outer_step", run_outer_step))
    self.enter_context(mock.patch.object(threaded_diloco.RunOutputs, "write_outer_step", write))
    run = _Run(self, outage=0).run("steps=12", *_ELASTIC)
    self.assertEqual([i for i, _ in run.rejoins], [1])  # Taken offline, it recovered from a peer.
    self.assertLen(lost, 1)
    step, decided = next(iter(lost.items()))
    self.assertIn(1, decided[0])
    self.assertNotIn(1, merged[step][0])  # Its outer step merged without it...
    self.assertEqual(written, merged)  # ... and so did every outer step's telemetry, once per outer step.
    self.assertEqual(sorted(written), list(range(len(run.decisions))))

  def test_streaming_learner_slice_down_still_stops_the_run(self):
    """Under the lockstep policy a learner cannot rejoin: a slice-down aborts the run, elasticity or not."""
    config = pyconfig.initialize(
        [
            *_train_argv(self.output_dir),
            "num_diloco_fragments=3",
            "diloco_sync_period=3",
            "num_communication_overlapping_steps=1",
            "steps=6",
            f"threaded_diloco_transport_timeout_seconds={_TIMEOUT_SECONDS}",
        ],
        elastic_enabled=True,
        enable_single_controller=True,
        elastic_backup_kind="checkpoint",
    )
    self.assertFalse(elastic_utils.per_learner_elastic(config))
    error, real_jit = _slice_down(1), train_utils.jit_train_and_eval_step
    offline = []

    def jit_train_and_eval_step(learner_config, *args, **kwargs):
      p_train, p_eval = real_jit(learner_config, *args, **kwargs)
      if learner_config.data_replica_index != 1:
        return p_train, p_eval
      return mock.Mock(side_effect=error), p_eval

    self.enter_context(mock.patch.object(threaded_diloco.train_utils, "jit_train_and_eval_step", jit_train_and_eval_step))
    self.enter_context(mock.patch.object(policy_lib.SyncerPolicyBase, "mark_learner_offline", offline.append))
    serve = self.enter_context(mock.patch.object(PeerRecoveryCoordinator, "serve"))
    with self.assertRaises(jax.errors.JaxRuntimeError) as ctx:
      threaded_diloco.run_threaded_diloco(config, None, train.train_step, train.eval_step)
    self.assertIs(ctx.exception, error)
    self.assertEqual(offline, [])
    serve.assert_not_called()  # No learner offers its state: none could rejoin.


class TrainLoopFailureTest(parameterized.TestCase):
  """How a learner's train loop notices failures of its helper threads."""

  def test_a_blocked_learner_notices_a_failure_of_its_prefetch_thread(self):
    channel = InterThreadChannel(1)
    ts = policy_lib.after_learner_step(policy_lib.startup_learner_timestamp(1, 0, 3), 0, 1.0)
    blocked = policy_lib.LearnerRecvResult(
        ts,
        0,
        (),
        start_state=policy_lib.LearnerState(ts, 0),
        states_after_updates=(),
        latest_syncer_key=INITIAL_STEP,
        may_start_next_step=False,
    )
    learner = types.SimpleNamespace(
        channel=channel,
        policy=mock.Mock(**{"recv_syncer_updates.return_value": blocked, "wait_for_overlap_bound.return_value": blocked}),
        timeout_seconds=30.0,
        learner_idx=0,
        coordinator=None,
        replay=False,
    )
    loop = _bare_train_loop(learner=learner, ts=ts, seen=0)
    loop._check_logging = lambda wait=False: None  # pylint: disable=protected-access
    failed = concurrent.futures.Future()
    failed.set_exception(_slice_down(0))  # E.g. its devices went down while it moved an update.
    start = time.monotonic()
    with self.assertRaises(jax.errors.JaxRuntimeError):
      loop._receive(failed)  # pylint: disable=protected-access
    self.assertLess(time.monotonic() - start, 10.0)  # Within a wait, not after the transport timeout.

  def test_a_send_below_the_mailbox_watermark_fails_loudly(self):
    channel = InterThreadChannel(1)
    channel.to_syncer[0].advance_watermark(5)  # As if the learner's clock had moved back below what it sent.
    learner = types.SimpleNamespace(channel=channel, learner_idx=0)
    ts = policy_lib.after_learner_step(policy_lib.startup_learner_timestamp(1, 0, 3), 0, 1.0)  # Its step 0.
    loop = _bare_train_loop(learner=learner, ts=ts, num_sent=0, snapshots=mock.Mock(), state=None)
    loop._params = lambda: None  # pylint: disable=protected-access
    with self.assertRaisesRegex(RuntimeError, "send for its step 0 is below its mailbox's watermark"):
      loop._send({})  # pylint: disable=protected-access


class SyncerWithOfflineLearnersTest(parameterized.TestCase):
  """A decision that merges a learner which then went offline and released its envelope."""

  def setUp(self):
    """A colocated syncer of three one-device learners under `minimum_ready`."""
    super().setUp()
    _skip_unless_four_devices(self)
    self.meshes = [Mesh(np.array(jax.devices()[i : i + 1]), ("fsdp",)) for i in range(_NUM_LEARNERS)]
    config = _config(
        ici_diloco_parallelism=_NUM_LEARNERS,
        diloco_policy="minimum_ready",
        diloco_endpoint_mode="pull",
        diloco_min_ready_learners=1,
        threaded_diloco_replicate_outer_step=False,
    )
    self.channel = InterThreadChannel(_NUM_LEARNERS)
    self.syncer = _colocated_syncer(config, self.meshes, self.channel, threaded_diloco.TransferLayoutCheck())

  def _decision(self, participants, values):
    """Outer step 0 (fragment 1) merging `participants` with weight 1, each with a fragment of its value."""
    envelopes, ts = {}, policy_lib.initial_syncer_timestamp(_NUM_LEARNERS)
    for i in participants:
      learner_ts = policy_lib.after_learner_step(policy_lib.initial_learner_timestamp(_NUM_LEARNERS, i, 3), i, 10.0)
      fragment = {"w": jax.device_put(jnp.full((4,), values[i], jnp.float32), NamedSharding(self.meshes[i], P()))}
      envelopes[i] = policy_lib.learner_envelope(i, learner_ts, MaterializedMessage(1, fragment))
    weights = np.array([float(i in participants) for i in range(_NUM_LEARNERS)], np.float32)
    syncer_ts = dataclasses.replace(ts, vector_ts=VectorTimestamp(ts.vector_ts.vector[:-1] + (0,)), fragment_id=1)
    return policy_lib.QuorumDecision(
        0, 1, envelopes, weights, 10.0 * len(participants), syncer_ts, 0.0, membership_epochs=(0,) * _NUM_LEARNERS
    )

  def test_merges_without_an_offline_learner_whose_envelope_was_released(self):
    decision = self._decision([0, 1], {0: 1.0, 1: 3.0})
    decision.participating_envelopes[1].payload.release()
    with self.assertRaises(SnapshotReleasedError):  # Online: a released envelope is a bug.
      self.syncer._pull(decision, (0, 0, 0))  # pylint: disable=protected-access
    self.syncer.policy.mark_learner_offline(1)
    merged, pulled = self.syncer._pull(decision, (0, 0, 0))  # pylint: disable=protected-access
    self.assertEqual(sorted(merged.participating_envelopes), [0])
    np.testing.assert_array_equal(merged.weights, [1.0, 0.0, 0.0])
    self.assertEqual(merged.merged_tokens, 10.0)
    self.assertEqual([sorted(p) for p in pulled], [[0]])
    self.assertEqual((merged.syncer_ts, merged.fragment_id), (decision.syncer_ts, decision.fragment_id))

  def test_outer_fragment_stays_when_every_participant_went_offline(self):
    decision = self._decision([1], {1: 3.0})
    decision.participating_envelopes[1].payload.release()
    self.syncer.policy.mark_learner_offline(1)
    outer = {"w": jax.device_put(jnp.ones((4,), jnp.float32), NamedSharding(self.meshes[0], P()))}
    self.syncer._outer[(1, 0)], self.syncer._trace[(1, 0)] = outer, {"w": jnp.zeros((4,))}  # pylint: disable=protected-access
    self.syncer._merge_plans = (outer_step.MergePlan(OuterMergeMethod.ARITHMETIC_MEAN),) * 3  # pylint: disable=protected-access
    merged, pulled = self.syncer._pull(decision, (0, 0, 0))  # pylint: disable=protected-access
    self.syncer._outer_step(merged, pulled)  # pylint: disable=protected-access
    for mailbox in self.channel.to_learner:  # Every learner still gets outer step 0: the unchanged outer fragment.
      [envelope] = mailbox.peek_all_since(-1)
      np.testing.assert_array_equal(np.asarray(envelope.payload["w"]), np.ones(4))

  def test_merges_without_a_learner_that_went_offline_and_back_since_the_decision(self):
    decision = self._decision([0, 1], {0: 1.0, 1: 3.0})
    self.syncer.take_offline(1)  # It quarantines, which releases its envelope, and rejoins before the pull.
    decision.participating_envelopes[1].payload.release()
    self.syncer.policy.mark_learner_online(1)
    merged, _ = self.syncer._pull(decision, (0, 0, 0))  # pylint: disable=protected-access
    self.assertEqual(sorted(merged.participating_envelopes), [0])

  @parameterized.named_parameters(
      ("slice_down", _slice_down(1), True), ("fatal", jax.errors.JaxRuntimeError("bad"), False)
  )
  def test_a_fragment_lost_with_its_host_is_dropped_with_per_learner_elasticity(self, error, dropped):
    """A pulled fragment shows its host's loss once waited for, off the decision thread."""
    config = _config(
        ici_diloco_parallelism=_NUM_LEARNERS,
        diloco_policy="minimum_ready",
        diloco_endpoint_mode="pull",
        diloco_min_ready_learners=1,
        threaded_diloco_replicate_outer_step=False,
        elastic_enabled=True,
        enable_single_controller=True,
    )
    syncer = _colocated_syncer(config, self.meshes, self.channel, threaded_diloco.TransferLayoutCheck())
    decision = self._decision([0, 1], {0: 1.0, 1: 3.0})
    lost = mock.Mock(**{"block_until_ready.side_effect": error})  # Fails when waited for, as a lost transfer does.
    pulled = [{0: decision.participating_envelopes[0].payload.materialize(1, self.meshes[0]), 1: {"w": lost}}]
    if not dropped:
      with self.assertRaises(jax.errors.JaxRuntimeError):
        syncer._without_lost_fragments(decision, pulled)  # pylint: disable=protected-access
      self.assertEqual(syncer.policy.offline_learners, frozenset())
      return
    merged, kept = syncer._without_lost_fragments(decision, pulled)  # pylint: disable=protected-access
    self.assertEqual(sorted(merged.participating_envelopes), [0])
    np.testing.assert_array_equal(merged.weights, [1.0, 0.0, 0.0])
    self.assertEqual([sorted(fragments) for fragments in kept], [[0]])
    self.assertEqual(syncer.policy.offline_learners, {1})  # Taken offline: it recovers from a peer.


class RunOutputsTest(parameterized.TestCase):
  """The run's outputs are handed over between learners, never shared."""

  def test_role_is_handed_over_once_released(self):
    outputs = threaded_diloco.RunOutputs(_config(ici_diloco_parallelism=3), 3)
    self.assertEqual([outputs.claim(i) for i in (1, 0, 0)], [None, 0, 1])  # Learner 0, the lowest healthy, holds it.
    outputs.set_healthy(0, False)
    self.assertIsNone(outputs.claim(1))  # Not before learner 0 released it ...
    outputs.release(0)
    self.assertEqual([outputs.claim(1), outputs.claim(2), outputs.claim(1)], [2, None, 3])  # ... then learner 1.
    outputs.set_healthy(0, True)
    self.assertTrue(outputs.must_release(1))
    self.assertEqual([outputs.claim(0), outputs.claim(1)], [None, 4])  # Learner 1 holds it until it releases it.
    outputs.release(1)
    self.assertFalse(outputs.must_release(1))
    self.assertEqual([outputs.claim(1), outputs.claim(0)], [None, 5])
    outputs.release(2)  # Not its role: no effect.
    self.assertEqual(outputs.claim(0), 6)

  def test_a_holder_hands_over_only_once_its_pending_writes_landed(self):
    outputs = threaded_diloco.RunOutputs(_config(ici_diloco_parallelism=3), 3)
    outputs.set_healthy(0, False)
    self.assertEqual(outputs.claim(1), 0)
    outputs.set_healthy(0, True)  # Learner 0 is back: learner 1 hands over at its next step boundary.
    order, pending = [], concurrent.futures.Future()
    landed = threading.Timer(0.2, lambda: (order.append("write of run step 0"), pending.set_result(None)))
    landed.start()
    self.addCleanup(landed.cancel)
    real_release = outputs.release
    outputs.release = lambda learner_idx: (order.append("release"), real_release(learner_idx))
    loop = _bare_train_loop(learner=types.SimpleNamespace(learner_idx=1, run_outputs=outputs, goodput_recorder=None))
    loop.log_futures.append(pending)  # Its log thread still writes run step 0.
    loop.data_loader = mock.Mock()
    self.assertIsNone(loop._claim_run_outputs())  # pylint: disable=protected-access
    self.assertEqual(order, ["write of run step 0", "release"])
    self.assertEqual(outputs.claim(0), 1)

  @parameterized.named_parameters(("jax_profiler", False), ("managed_xprof", True))
  def test_release_ends_the_holders_trace(self, managed):
    trace = _FakeTrace()
    self.enter_context(mock.patch.object(jax.profiler, "start_trace", trace.start_trace))
    self.enter_context(mock.patch.object(jax.profiler, "stop_trace", trace.stop_trace))
    collector = mock.Mock(**{"start.side_effect": trace.start_trace, "stop.side_effect": trace.stop_trace})
    self.enter_context(mock.patch.object(profiler.mldiag, "xprof", return_value=collector))
    config = _config(ici_diloco_parallelism=3, profiler="xplane", skip_first_n_steps_for_profiler=0)
    outputs = threaded_diloco.RunOutputs(config, 3)
    # As with managed_mldiagnostics=True, whose ML Diagnostics run this test does not create.
    outputs.profiler.managed_mldiagnostics = managed
    outputs.profiler.maybe_activate_profiler(outputs.claim(0), None)  # Run step 0 starts the initial profile.
    self.assertIsNotNone(trace.owner)
    outputs.set_healthy(0, False)
    outputs.release(0)
    self.assertIsNone(trace.owner)
    outputs.profiler.deactivate()  # Stops nothing more: the trace already ended (a second stop raises).
    self.assertEqual([event for event, _ in trace.events], ["start", "stop"])


class SendScheduleTest(parameterized.TestCase):
  """A rejoined learner sends on its own clock entry, not on its step count, which came from its donor."""

  def test_sends_follow_the_clock_entry_and_step_times_count_from_the_start_step(self):
    cfg = MinimumReadyConfig(
        num_learners=1,
        min_ready_learners=1,
        num_fragments=3,
        steps_between_syncs=2,  # Sends after clock entries 1, 3, 5, ...
        overlap_steps=3,  # Steps 1 to 5 may run before any update (max_lead_steps = 5).
        weighting_mode=policy_lib.WeightingMode.UNIFORM,
        budget=policy_lib.ContinuationBudget(policy_lib.CompletionMode.LEARNER_STEPS, 1000),
        min_grace_window_seconds=0.0,
        max_grace_window_seconds=0.0,
        grace_slack_fraction=0.5,
        ema_alpha=0.5,
    )
    channel = InterThreadChannel(1)
    learner = types.SimpleNamespace(
        channel=channel,
        policy_config=cfg,
        policy=MinimumReadyLearnerPolicy(0, cfg, channel),
        tokens_per_step=1.0,
        timeout_seconds=0.1,
        learner_idx=0,
        goodput_recorder=None,
        on_mesh=contextlib.nullcontext,
        coordinator=None,
        replay=False,
        run_outputs=mock.Mock(**{"claim.return_value": None, "must_release.return_value": False}),
    )
    rejoined = policy_lib.after_learner_step(policy_lib.startup_learner_timestamp(1, 0, 3), 0, 1.0)  # Clock entry 0.
    loop = _bare_train_loop(
        learner=learner,
        config=types.SimpleNamespace(eval_interval=-1, eval_start_step=0),
        data_loader=mock.Mock(),
        rampup_manager=None,
        state=None,
        start_ts=rejoined,
        start_step=4,  # The donor's step count: odd distance to its clock entry.
        start_seen=0,
    )
    loop.p_train_step = lambda state, batch: (state, {"scalar": {"learning/loss": 1.0}})
    sends, logs = [], []
    loop._send = lambda step_metrics: sends.append(loop.ts.vector_ts.learner_step(0))  # pylint: disable=protected-access
    loop._log = lambda fn, *args: logs.append((fn, args))  # pylint: disable=protected-access
    loop._check_logging = lambda wait=False: None  # pylint: disable=protected-access
    with self.assertRaisesRegex(TimeoutError, "no syncer update"):  # After step 5, it waits for an update.
      loop._train(concurrent.futures.Future())  # pylint: disable=protected-access
    self.assertEqual(sends, [1, 3, 5])
    self.assertEqual(logs[0], (loop._reset_step_timer, (True, 3)))  # pylint: disable=protected-access
    self.assertEqual([args[1] for fn, args in logs[1:] if fn == loop._write_metrics], [4, 5, 6, 7, 8])  # pylint: disable=protected-access


class TrainFuncTest(parameterized.TestCase):
  """`train.get_train_func` leaves per-learner elasticity to the threaded DiLoCo learners."""

  @parameterized.named_parameters(
      ("per_learner", True, "minimum_ready", False),
      ("lockstep_threaded", True, "streaming", True),
      ("spmd", False, "streaming", True),
  )
  def test_elastic_retry_only_for_process_wide_elasticity(self, threaded, policy, wraps):
    config = types.SimpleNamespace(elastic_enabled=True, enable_threaded_diloco=threaded, diloco_policy=policy)
    retry = self.enter_context(mock.patch.object(train.elastic_utils, "elastic_retry", return_value=lambda fn: fn))
    run = self.enter_context(mock.patch.object(train, "run"))
    self.enter_context(mock.patch.object(train.snapshotting, "create_snapshotter", return_value=None))
    self.enter_context(mock.patch.object(train, "initialize", return_value=(config, mock.sentinel.recorder)))
    train.get_train_func(config, mock.sentinel.recorder, ["train.py"])()
    self.assertEqual(retry.called, wraps)
    run.assert_called_once()
    self.assertIs(run.call_args.args[0], config)


def _called_with_a_config(live_devices):
  """Whether a spy of `elastic_utils.live_devices` was asked for a config's live devices (not for every device)."""
  return any(arg is not None for c in live_devices.call_args_list for arg in (*c.args, *c.kwargs.values()))


class ConfigTest(parameterized.TestCase):
  """Per-learner elasticity in the config: nothing process-wide reacts to slice health."""

  _PER_LEARNER = {
      "elastic_enabled": True,
      "enable_single_controller": True,
      "diloco_policy": "minimum_ready",
      "diloco_endpoint_mode": "pull",
  }

  def test_per_learner_elasticity_skips_the_process_wide_manager_and_live_devices(self):
    init = self.enter_context(mock.patch.object(elastic_utils, "ensure_elastic_manager_initialized"))
    live = self.enter_context(mock.patch.object(elastic_utils, "live_devices", wraps=elastic_utils.live_devices))
    config = _config(**self._PER_LEARNER)  # elastic_backup_kind keeps its default ("snapshot"): it does not apply.
    self.assertTrue(elastic_utils.per_learner_elastic(config))
    init.assert_not_called()
    self.assertFalse(_called_with_a_config(live))
    self.assertEqual(config.num_target_devices, jax.device_count())
    self.assertFalse(threaded_diloco.make_learner_config(config, 1).elastic_enabled)
    self.assertEqual((config.diloco_learner_slice_axis, config.diloco_learner_slice_poll_seconds), ("data", 10.0))

  @parameterized.parameters("constant_padded", "constant_grad_accum")
  def test_constant_global_batch_modes_are_rejected_before_any_manager(self, mode):
    init = self.enter_context(mock.patch.object(elastic_utils, "ensure_elastic_manager_initialized"))
    live = self.enter_context(mock.patch.object(elastic_utils, "live_devices", wraps=elastic_utils.live_devices))
    with self.assertRaisesRegex(ValueError, f"elastic_global_batch_size_mode='{mode}' does not apply"):
      _config(**self._PER_LEARNER, elastic_global_batch_size_mode=mode)
    init.assert_not_called()
    self.assertFalse(_called_with_a_config(live))

  def test_process_wide_elasticity_is_unchanged(self):
    init = self.enter_context(mock.patch.object(elastic_utils, "ensure_elastic_manager_initialized"))
    self.enter_context(mock.patch.object(elastic_utils, "live_devices", return_value=jax.devices()))
    with self.assertRaisesRegex(ValueError, "not supported with DiLoCo"):
      _config(elastic_enabled=True, enable_single_controller=True)  # Streaming: the snapshot backup is rejected.
    config = _config(elastic_enabled=True, enable_single_controller=True, elastic_backup_kind="checkpoint")
    self.assertFalse(elastic_utils.per_learner_elastic(config))
    init.assert_called()
    self.assertTrue(threaded_diloco.make_learner_config(config, 1).elastic_enabled)

  @parameterized.named_parameters(
      ("diloco_axis", {"diloco_learner_slice_axis": "diloco"}, "must be a learner mesh axis"),
      ("unknown_axis", {"diloco_learner_slice_axis": "slices"}, "must be a learner mesh axis"),
      ("infinite_poll", {"diloco_learner_slice_poll_seconds": float("inf")}, "must be finite"),
      ("zero_poll", {"diloco_learner_slice_poll_seconds": 0.0}, "greater than 0"),
      ("min_slice_count", {"elastic_min_slice_count": 2}, "elastic_min_slice_count=2 does not apply"),
  )
  def test_invalid_per_learner_keys(self, overrides, message):
    with self.assertRaisesRegex(ValueError, message):
      _config(**self._PER_LEARNER, **overrides)

  def test_learner_meshes_leave_the_dedicated_syncer_out(self):
    """An elastic mesh would take every live device, the dedicated syncer's included."""
    _skip_unless_four_devices(self)
    d = jax.devices()
    self.enter_context(
        mock.patch.object(syncer_mesh, "tpu_devices_by_slice", return_value={i: [x] for i, x in enumerate(d)})
    )
    live = self.enter_context(mock.patch.object(elastic_utils, "live_devices", wraps=elastic_utils.live_devices))
    config = _config(
        **self._PER_LEARNER,
        ici_diloco_parallelism=_NUM_LEARNERS,
        diloco_syncer_device_type="tpu",
        diloco_syncer_slice_indices=[_SYNCER_SLICE],
        diloco_syncer_mesh_shape=[1] * _num_learner_axes(),
        threaded_diloco_replicate_outer_step=False,
        num_slices=2,
    )
    links, placement = threaded_diloco.build_placement(config)
    self.assertEqual([link.mesh.devices.flatten().tolist() for link in links], [[d[0]], [d[1]], [d[2]]])
    self.assertEqual(placement.per_learner_syncer_meshes[0].devices.flatten().tolist(), [d[_SYNCER_SLICE]])
    self.assertFalse(_called_with_a_config(live))
    # Each learner follows its own slices only: here one, on its device.
    self.enter_context(
        mock.patch.object(pw_elastic, "get_slice_to_devices", lambda devices: {d.index(x): [x] for x in devices})
    )
    managers = [threaded_diloco.learner_elastic_manager(config, i, link.mesh) for i, link in enumerate(links)]
    self.assertEqual(
        [(m.total_slices, m.active_slices, m.mesh) for m in managers], [(1, {i}, links[i].mesh) for i in range(3)]
    )
    self.assertIsNone(threaded_diloco.learner_elastic_manager(_config(), 0, links[0].mesh))
