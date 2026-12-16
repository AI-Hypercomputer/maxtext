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

"""Threaded (non-SPMD) streaming DiLoCo.

One Python thread per learner drives that learner's slice of the `diloco` mesh axis with the regular MaxText train
step, and a syncer runs the outer optimizer on the learners' colocated CPU devices. Every `steps_between_syncs`
steps each learner extracts one parameter fragment and hands it to the syncer; tau
(`num_communication_overlapping_steps`) steps later it applies the synced fragment. Transfers and the outer step run
off the accelerators' critical path, so the train step only pays for the extract and apply kernels.

Learners and syncer coordinate only through the Decoupled DiLoCo policy layer, over the watermarked mailboxes of an
`InterThreadChannel`: `StreamingSyncerPolicy` decides each outer step (every learner, uniform weights) and
`StreamingLearnerPolicy` when a learner sends, applies an update, may run its next step and stops. A learner stops
once the syncer has completed its budget, never on its own step count.

The outer state starts from learner 0's initial parameters, as in SPMD DiLoCo. With
`threaded_diloco_replicate_outer_step`, every learner's CPU devices run the same deterministic outer step, so each
learner receives its result without a cross-host copy.

A failure in any thread aborts the shared channel, which stops every other thread within about a second; the
failure that caused the abort is the one re-raised. A run does not checkpoint or export the outer parameters.

All learners and the syncer live in one process, i.e. this needs a single controller such as Pathways.
"""

import collections
import concurrent.futures
import contextlib
import datetime
import itertools
import queue
import threading
import traceback
from typing import Any, Callable

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax.experimental import colocated_python
import jax.numpy as jnp

from maxtext.common import metric_logger
from maxtext.common import profiler
from maxtext.common.goodput import GoodputEvent, RECORD_JOB_END_TIME, maybe_record_goodput, record_goodput
from maxtext.configs.types import ProfilerType
from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled.deferred_message import MaterializedMessage
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel, MailboxAborted
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingConfig, StreamingLearnerPolicy
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingSyncerPolicy
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, INITIAL_STEP, UNINITIALIZED_STEP
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.diloco.utils.fragmenter import FragmentedTreeManipulator, get_streaming_schedule
from maxtext.utils import diloco_sharding
from maxtext.utils import exceptions
from maxtext.utils import max_logging
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from maxtext.utils import train_utils

# Config fields that scale with the number of devices and must be divided among the learners.
_PER_LEARNER_FIELDS = (
    "global_batch_size_to_train_on",
    "global_batch_size_to_load",
    "micro_batch_size_to_train_on",
    "global_batch_size_to_eval_on",
    "global_batch_size_to_load_eval",
    "micro_batch_size_to_eval_on",
    "num_target_devices",
)
# Syncer threads running outer steps. Different fragments can be in flight at once (a fragment's outer step can
# still be running when the next sync's fragments arrive); outer steps of one fragment never overlap.
_OUTER_STEP_WORKERS = 4
# Logging tasks a learner may queue before it waits for the logging thread to catch up.
_MAX_PENDING_LOG_TASKS = 64


def make_learner_config(config, learner_idx: int):
  """Returns the config a learner uses to train on its own slice, without the `diloco` mesh axis.

  `config.replace` does not re-run validation, so every field derived from the stripped `diloco` axis is updated
  here. The DiLoCo fragmentation fields (`num_diloco_fragments`, `diloco_bucketize_non_scanned`) are kept although
  `enable_streaming_diloco` is False: the learner builds its fragmenter from them.

  Raises:
    ValueError: A per-learner field is not divisible by the number of learners.
  """
  num_learners = config.num_diloco_replicas
  updates = {}
  for field in _PER_LEARNER_FIELDS:
    value = getattr(config, field)
    if not value:
      continue
    if value % num_learners:
      raise ValueError(f"Threaded DiLoCo splits {field}={value} among {num_learners} learners; it must be divisible.")
    updates[field] = value // num_learners
  keep = [axis != "diloco" for axis in config.mesh_axes]
  updates.update(
      mesh_axes=[axis for axis, k in zip(config.mesh_axes, keep) if k],
      ici_parallelism=[p for p, k in zip(config.ici_parallelism, keep) if k],
      dcn_parallelism=[p for p, k in zip(config.dcn_parallelism, keep) if k],
      logical_axis_rules=diloco_sharding.remove_mesh_axis_from_rules(config.logical_axis_rules),
      logical_axis_rules_for_eval=diloco_sharding.remove_mesh_axis_from_rules(config.logical_axis_rules_for_eval),
      enable_diloco=False,
      enable_streaming_diloco=False,
      num_data_replicas_per_process=num_learners,
      data_replica_index=learner_idx,
      run_name=f"{config.run_name}_learner_{learner_idx}",
  )
  if learner_idx != 0:
    # Outputs with fixed file names or process-wide state are written by learner 0 only; every learner still writes
    # its own TensorBoard run (named after `run_name`). ManagedMLDiagnostics is a process-wide singleton.
    updates.update(
        profiler=ProfilerType.NONE, gcs_metrics=False, metrics_file="", enable_wandb=False, managed_mldiagnostics=False
    )
  return config.replace(**updates)


def outer_step_targets(config) -> list[int]:
  """Learners whose colocated CPU devices run the outer step."""
  return list(range(config.num_diloco_replicas)) if config.threaded_diloco_replicate_outer_step else [0]


def streaming_config(config) -> StreamingConfig:
  """The lockstep policy's settings: the SPMD streaming DiLoCo schedule (`get_streaming_schedule`) for `steps` steps."""
  steps_between_syncs, _ = get_streaming_schedule(config)
  return StreamingConfig(
      num_learners=config.num_diloco_replicas,
      num_fragments=config.num_diloco_fragments,
      steps_between_syncs=steps_between_syncs,
      overlap_steps=config.num_communication_overlapping_steps,
      num_inner_steps=config.steps,
  )


def num_updates_applied(cfg: StreamingConfig) -> int:
  """Outer steps whose result a learner applies within the run: those due no later than its last step."""
  return next(n for n in itertools.count() if cfg.apply_learner_step(n) >= cfg.num_inner_steps)


def wait_timeout(config) -> float | None:
  """`threaded_diloco_transport_timeout_seconds` as a wait timeout: None (no deadline) beyond what a wait can take.

  A thread wait accepts at most `threading.TIMEOUT_MAX` seconds, so e.g. `inf` means waiting without a deadline.
  """
  timeout = config.threaded_diloco_transport_timeout_seconds
  return None if timeout > threading.TIMEOUT_MAX else timeout


def _zeros_like(fragment: fragment_transfer.TransferFragment) -> fragment_transfer.TransferFragment:
  # Not jitted: a jitted `zeros_like` has no data dependency and lands on a single default device.
  return {k: jnp.zeros(v.shape, v.dtype, device=v.sharding) for k, v in fragment.items()}


def _abort(channel: InterThreadChannel, cause: BaseException) -> None:
  """Stops every thread of the run. Only the first cause is kept and logged: every later failure follows from it."""
  if channel.abort(cause):
    details = "".join(traceback.format_exception(cause)).rstrip()
    max_logging.log(f"Threaded DiLoCo: stopping every thread because of {type(cause).__name__}: {cause}\n{details}")


class OuterSyncer:
  """Runs the outer steps `StreamingSyncerPolicy` decides: the Nesterov outer step on colocated CPU devices.

  Learner 0 first posts its initial fragments as a startup handshake (key `INITIAL_STEP`); they seed the outer state of
  every target. The policy then decides each outer step once every learner has sent its fragment for it. The syncer
  pulls those fragments onto every target's CPU mesh, releases their envelopes and hands the outer step to a worker,
  which updates the fragment's outer state on every target and sends each learner its result. Outer steps of one
  fragment run in order while those of different fragments may overlap, and each learner receives the results in
  outer-step order, as its policy reads them.
  """

  def __init__(self, config, cpu_meshes: list[jax.sharding.Mesh], channel: InterThreadChannel):
    self.config = config
    self.cpu_meshes = cpu_meshes
    self.channel = channel
    self.num_learners = len(cpu_meshes)
    self.targets = outer_step_targets(config)
    self.policy = StreamingSyncerPolicy(streaming_config(config), channel)
    self.timeout_seconds = wait_timeout(config)
    self._outer = {}  # (fragment_idx, target) -> TransferFragment on cpu_meshes[target].
    self._trace = {}
    # fragment_idx -> (decision, per-target learner fragments) of the outer steps waiting for that fragment's lock.
    self._ready = collections.defaultdict(collections.deque)
    self._undelivered = [{} for _ in cpu_meshes]  # learner -> {syncer_step: envelope} waiting for an earlier result.
    self._next_delivery = [0] * self.num_learners
    self._lock = threading.Lock()
    self._fragment_locks = {f: threading.Lock() for f in range(config.num_diloco_fragments)}
    self._error: BaseException | None = None
    self._workers = concurrent.futures.ThreadPoolExecutor(_OUTER_STEP_WORKERS, thread_name_prefix="diloco_syncer")

  def run(self) -> None:
    """Blocks until every outer step of the policy's budget has been delivered; re-raises the first failure.

    Raises:
      TimeoutError: The learners' messages for the next outer step did not all arrive within the transport timeout.
    """
    with self._workers:
      try:
        self._seed()
        syncer_ts = policy_lib.initial_syncer_timestamp(self.num_learners)
        while not self.policy.is_complete(syncer_ts):
          decision = self.policy.select_next_quorum(syncer_ts, timeout=self.timeout_seconds)
          if decision is None:
            raise TimeoutError(
                f"The syncer got no fragment for outer step {syncer_ts.vector_ts.syncer_step + 1} from learners"
                f" {self._silent_learners(syncer_ts)} within {self.timeout_seconds} s."
            )
          # Pulled before the next decision, which evicts (and so releases) this decision's envelopes.
          pulled = [self._pull(decision, self.cpu_meshes[target]) for target in self.targets]
          self.policy.release_consumed(decision)
          with self._lock:
            self._ready[decision.fragment_id].append((decision, pulled))
          self._workers.submit(self._drain, decision.fragment_id)
          syncer_ts = decision.syncer_ts
      except BaseException as e:  # pylint: disable=broad-exception-caught
        self._fail(e)
    if self._error is not None:
      raise self._error

  def _fail(self, error: BaseException) -> None:
    with self._lock:
      if self._error is None:
        self._error = error
    _abort(self.channel, error)

  def _silent_learners(self, syncer_ts: CompositeTimestamp) -> list[int]:
    """Learners that have no message the syncer has not merged yet."""
    merged = [max(syncer_ts.vector_ts.learner_step(i), INITIAL_STEP) for i in range(self.num_learners)]
    return [i for i in range(self.num_learners) if not self.channel.to_syncer[i].peek_all_since(merged[i])]

  def _seed(self) -> None:
    """Seeds every target's outer state with learner 0's initial fragments, as SPMD DiLoCo broadcasts one outer state."""
    mailbox = self.channel.to_syncer[0]
    # Learner 0 sends its handshake once set up, before any step. Learners set up one at a time, so this wait also
    # notices a learner stuck in setup ahead of learner 0.
    if not mailbox.wait_for_key(UNINITIALIZED_STEP, timeout=self.timeout_seconds):
      raise TimeoutError(f"The syncer got no initial fragments from learner 0 within {self.timeout_seconds} s.")
    handshake = mailbox.peek_all_since(UNINITIALIZED_STEP)[0]
    if handshake.order_key != INITIAL_STEP:
      raise RuntimeError(f"Learner 0 sent step {handshake.order_key} before its initial fragments.")
    for fragment_idx, fragment in enumerate(handshake.payload):
      for target in self.targets:
        mesh = self.cpu_meshes[target]
        outer = fragment if target == 0 else fragment_transfer.move_fragment(fragment, mesh)
        self._outer[(fragment_idx, target)] = outer
        self._trace[(fragment_idx, target)] = _zeros_like(outer)

  def _pull(
      self, decision: policy_lib.QuorumDecision, mesh: jax.sharding.Mesh
  ) -> list[fragment_transfer.TransferFragment]:
    """Every learner's fragment of `decision` on `mesh` (in lockstep every learner participates).

    Not owned: a fragment already on `mesh` is the learner's own buffer, so nothing here may donate it (the outer step
    donates only its momentum trace).
    """
    envelopes = decision.participating_envelopes
    return [envelopes[i].payload.materialize(decision.fragment_id, mesh, owned=False) for i in range(self.num_learners)]

  def _drain(self, fragment_idx: int) -> None:
    """Runs fragment `fragment_idx`'s oldest pending outer step; its lock keeps the fragment's outer steps in order."""
    try:
      with self._fragment_locks[fragment_idx]:
        with self._lock:
          decision, pulled = self._ready[fragment_idx].popleft()
        self.channel.raise_if_aborted()  # Skip the queued outer steps once the run has stopped.
        self._outer_step(decision, pulled)
    except BaseException as e:  # pylint: disable=broad-exception-caught
      self._fail(e)

  def _outer_step(
      self, decision: policy_lib.QuorumDecision, pulled: list[list[fragment_transfer.TransferFragment]]
  ) -> None:
    """Updates the decision's fragment on every target and sends the result to the learners."""
    fragment_idx = decision.fragment_id
    for target, learner_fragments in zip(self.targets, pulled):
      key = (fragment_idx, target)
      self._outer[key], self._trace[key] = fragment_transfer.nesterov_outer_step(
          self._outer[key],
          self._trace[key],
          learner_fragments,
          learning_rate=self.config.diloco_outer_lr,
          momentum=self.config.diloco_outer_momentum,
      )
      receivers = [target] if self.config.threaded_diloco_replicate_outer_step else range(self.num_learners)
      for learner in receivers:  # A plain fragment, not a mailbox `Releasable`: several mailboxes may hold it.
        self._deliver(learner, decision.envelope_for(learner, self._outer[key]))

  def _deliver(self, learner_idx: int, envelope: Envelope) -> None:
    """Puts `envelope` in the learner's mailbox once every earlier outer step's result is there.

    Outer steps of different fragments can finish out of order, but a learner policy reads its updates in order.
    """
    with self._lock:
      undelivered = self._undelivered[learner_idx]
      undelivered[envelope.order_key] = envelope
      while (syncer_step := self._next_delivery[learner_idx]) in undelivered:
        if not self.channel.to_learner[learner_idx].put(undelivered.pop(syncer_step)):
          raise RuntimeError(f"Learner {learner_idx}'s mailbox evicted outer step {syncer_step} before its delivery.")
        self._next_delivery[learner_idx] += 1


class TransferLayoutCheck:
  """Checks that every learner's `FragmentTransfer` flattens fragments in the same 1-D order.

  The syncer averages the learners' transfer fragments element by element and sends every learner the result, so a
  learner with another layout would silently average and apply permuted values: `FragmentTransfer.apply` can only
  check a fragment's sharding, not the layout it was flattened under. Learners build their transfers concurrently;
  the first one checked becomes the reference and every later one is compared with it.
  """

  def __init__(self):
    self._lock = threading.Lock()
    self._reference: tuple[int, fragment_transfer.FragmentTransfer] | None = None

  def check(self, learner_idx: int, transfer: fragment_transfer.FragmentTransfer) -> None:
    """Raises ValueError if `transfer` does not have the reference learner's layout."""
    with self._lock:
      if self._reference is None:
        self._reference = (learner_idx, transfer)
        return
      reference_idx, reference = self._reference
    if not transfer.same_layout_as(reference):
      raise ValueError(
          f"Learner {learner_idx}'s fragment transfer layout (mesh {dict(transfer.mesh.shape)}) differs from learner"
          f" {reference_idx}'s (mesh {dict(reference.mesh.shape)}); their fragments cannot be averaged."
      )


class Learner:
  """Trains one DiLoCo replica on its slice; its policy decides when it sends, applies syncer updates and stops."""

  def __init__(
      self,
      learner_idx: int,
      config,
      mesh: jax.sharding.Mesh,
      cpu_mesh: jax.sharding.Mesh,
      channel: InterThreadChannel,
      recorder: Any,
      train_step: Callable[..., Any],
      eval_step: Callable[..., Any],
      init_lock: threading.Lock,
      layout_check: TransferLayoutCheck,
  ):
    self.learner_idx = learner_idx
    self.config = make_learner_config(config, learner_idx)
    self.mesh = mesh
    self.cpu_mesh = cpu_mesh
    self.channel = channel
    self.policy_config = streaming_config(config)
    self.policy = StreamingLearnerPolicy(learner_idx, self.policy_config, channel)
    # The prefetch thread moves exactly these updates onto the learner's devices.
    self.num_updates_to_apply = num_updates_applied(self.policy_config)
    # A step's tokens: this learner's share of the global batch, padding included; with batch rampup (which threaded
    # DiLoCo rejects) it would overcount the early steps. The lockstep policy merges with uniform weights, but the
    # timestamps carry token counts for token-weighted policies.
    self.tokens_per_step = self.config.global_batch_size_to_train_on * self.config.max_target_length
    self.timeout_seconds = wait_timeout(config)
    # Goodput is recorded once per job, by learner 0.
    self.recorder = recorder if learner_idx == 0 else None
    self.train_step = train_step
    self.eval_step = eval_step
    self.init_lock = init_lock
    self.layout_check = layout_check

  @contextlib.contextmanager
  def on_mesh(self, rules=None):
    """Mesh and logical-axis-rule context for dispatching work on this learner's slice."""
    with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(rules or self.config.logical_axis_rules):
      yield

  def run(self) -> None:
    """Initializes the learner, then trains until the syncer completes its budget; any failure aborts the channel."""
    try:
      self._run()
    except BaseException as e:
      _abort(self.channel, e)
      raise

  def _run(self) -> None:
    """Body of `run`: sets up this learner's state, transfers and logger, then runs its train loop."""
    config = self.config
    prof = profiler.Profiler(config)  # Validates the profiler options before the expensive setup.
    with self.on_mesh():
      with self.init_lock:  # setup_train_loop is not safe to run concurrently.
        setup = train_utils.setup_train_loop(config, self.recorder, mesh=self.mesh)
      _, _, state_mesh_shardings, _, _, lr_schedule, _, data_loader, rampup_manager, eval_iterator, state = setup
      params_shardings, state_mesh_shardings = sharding.maybe_update_params_sharding_with_opt(
          config, state_mesh_shardings
      )
      graphdef, state = nnx.split(state)
      p_train_step, p_eval_step = train_utils.jit_train_and_eval_step(
          config,
          graphdef,
          self.mesh,
          state,
          state_mesh_shardings,
          self.train_step,
          self.eval_step,
          eval_iterator,
          params_shardings,
      )
      if config.shard_optimizer_over_data:
        # Zero-1: move the state to the layout the train step was compiled for, as train_loop does. This must come
        # before FragmentTransfer is built, because it pins its apply outputs to the params' layout at build time.
        state = jax.device_put(state, state_mesh_shardings)
      params = nnx.state(state.model, nnx.Param)
      manipulator = FragmentedTreeManipulator.create(params, config)
      transfer = fragment_transfer.FragmentTransfer(manipulator, params, alpha=config.communication_overlapping_alpha)
      self.layout_check.check(self.learner_idx, transfer)  # Before any fragment is sent.
      if self.learner_idx == 0:  # Seed the outer state with the initial parameters, in a startup handshake.
        num_fragments = self.policy_config.num_fragments
        initial = tuple(
            fragment_transfer.move_fragment(transfer.extract(params, f), self.cpu_mesh) for f in range(num_fragments)
        )
        timestamp = policy_lib.initial_learner_timestamp(self.policy_config.num_learners, 0, num_fragments)
        self.channel.to_syncer[0].put(Envelope(0, INITIAL_STEP, timestamp, initial))
      logger = metric_logger.MetricLogger(config=config, learning_rate_schedule=lr_schedule)
      logger.write_setup_info_to_tensorboard(params)
      del params

    loop = _TrainLoop(
        self, state, p_train_step, p_eval_step, transfer, data_loader, rampup_manager, eval_iterator, logger
    )
    loop.run(prof)


class _TrainLoop:
  """One learner's training loop, with a prefetch thread for syncer updates and a metrics-logging thread."""

  def __init__(
      self,
      learner: Learner,
      state,
      p_train_step,
      p_eval_step,
      transfer: fragment_transfer.FragmentTransfer,
      data_loader,
      rampup_manager,
      eval_iterator,
      logger: metric_logger.MetricLogger,
  ):
    self.learner = learner
    self.config = learner.config
    self.state = state
    self.p_train_step = p_train_step
    self.p_eval_step = p_eval_step
    self.transfer = transfer
    self.data_loader = data_loader
    self.rampup_manager = rampup_manager
    self.eval_iterator = eval_iterator
    self.logger = logger
    # Holds up to tau syncer updates, already on the learner's devices, until their apply step.
    self.prefetched = queue.Queue(maxsize=max(1, learner.policy_config.overlap_steps))
    self.log_futures = collections.deque()
    # is_training -> (completion time, step) of the last logged step; only touched on the logging thread.
    self._last_completion: dict[bool, tuple[datetime.datetime, int]] = {}
    # Each pool starts its thread on the first submit.
    name = f"diloco_learner_{learner.learner_idx}"
    self.log_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix=f"{name}_log")
    self.prefetch_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix=f"{name}_prefetch")

  def run(self, prof: profiler.Profiler) -> None:
    """Trains until the syncer completes its budget; any failure aborts the channel so that the other threads stop."""
    with self.log_pool, self.prefetch_pool:
      prefetch_future = self.prefetch_pool.submit(self._prefetch)
      try:
        self._train(prof, prefetch_future)
      except BaseException as e:
        _abort(self.learner.channel, e)
        raise
      finally:
        self._log(self.logger.flush_metrics_and_cleanup)
      self._check_logging(wait=True)

  def _prefetch(self) -> None:
    """Moves the syncer's updates onto the learner's devices as they arrive, ahead of their apply step.

    The learner policy decides when each update is applied; this thread only starts the copies early, for the updates
    applied within the run. The transport timeout bounds the wait for each update.
    """
    learner = self.learner
    mailbox = learner.channel.to_learner[learner.learner_idx]
    try:
      for syncer_step in range(learner.num_updates_to_apply):
        if not mailbox.wait_for_key(syncer_step - 1, timeout=learner.timeout_seconds):
          raise TimeoutError(f"No result of outer step {syncer_step} within {learner.timeout_seconds} s.")
        envelope = mailbox.peek_all_since(syncer_step - 1)[0]  # Delivered in order, and kept until applied.
        item = (envelope.order_key, fragment_transfer.move_fragment(envelope.payload, learner.mesh))
        while True:
          try:
            self.prefetched.put(item, timeout=1.0)
            break
          except queue.Full:
            learner.channel.raise_if_aborted()
    except BaseException as e:
      _abort(learner.channel, e)
      raise

  def _next_prefetched(
      self, prefetch_future: concurrent.futures.Future
  ) -> tuple[int, fragment_transfer.TransferFragment]:
    """Waits for the next prefetched `(syncer_step, fragment)`, surfacing a prefetch failure or a channel abort."""
    while True:
      try:
        return self.prefetched.get(timeout=1.0)
      except queue.Empty:
        if prefetch_future.done():
          try:  # The prefetch thread may have queued its last fragment after the timeout and then finished.
            return self.prefetched.get_nowait()
          except queue.Empty:
            pass
          raise prefetch_future.exception() or RuntimeError("Prefetch ended early.")  # pylint: disable=raise-missing-from
        self.learner.channel.raise_if_aborted()

  def _params(self):
    return nnx.state(self.state.model, nnx.Param)

  def _train(self, prof: profiler.Profiler, prefetch_future: concurrent.futures.Future) -> None:
    """Train steps, each followed by its send and the syncer updates due after it, as the learner policy schedules.

    The policy decides whether another step may run and when training ends: once the syncer has completed its budget,
    never on a local step count. Steps are counted by this loop rather than read from the optimizer's step count
    (which SPMD DiLoCo uses); the two agree because every train step advances the optimizer by one.
    """
    config, learner = self.config, self.learner
    # Coordination state of this thread: the learner's timestamp, the latest of its steps the syncer merged, and how
    # many fragments it sent and syncer updates it applied.
    cfg = learner.policy_config
    self.ts = policy_lib.initial_learner_timestamp(cfg.num_learners, learner.learner_idx, cfg.num_fragments)
    self.seen, self.num_sent, self.num_applied = INITIAL_STEP, 0, 0
    self._log(self._reset_step_timer, True)
    with learner.on_mesh():
      result = self._receive(prefetch_future)
    step = 0
    while result.may_start_next_step:
      learner.channel.raise_if_aborted()
      prof.maybe_activate_profiler(step, self.state)
      with jax.profiler.StepTraceAnnotation(f"train_learner_{learner.learner_idx}", step_num=step):
        batch = self.data_loader.load_next_batch(rampup_manager=self.rampup_manager)
        with maybe_record_goodput(learner.recorder, GoodputEvent.STEP, step), learner.on_mesh():
          self.state, metrics = self.p_train_step(self.state, batch)
      self.ts = policy_lib.after_learner_step(self.ts, learner.learner_idx, learner.tokens_per_step)

      with learner.on_mesh():
        if learner.policy.should_send_after_step(step):
          self._send()
        result = self._receive(prefetch_future)

      # Every step, as in train_loop: the logger applies `log_period` itself and checks every loss for NaN/Inf.
      self._log(self._write_metrics, metrics, step, True)
      self._check_logging()
      # The same eval cadence as train_loop.
      if config.eval_interval > 0 and step >= config.eval_start_step:
        if (step - config.eval_start_step) % config.eval_interval == 0:
          self._eval()
      prof.maybe_deactivate_profiler(step, self.state)
      step += 1
    with learner.on_mesh():
      self._receive(prefetch_future, until_complete=True)

  def _send(self) -> None:
    """Pushes the fragment the next outer step merges, stamped with the learner's timestamp after this step.

    In lockstep every learner's k-th send is merged by outer step k, so the learner knows which fragment that is.
    """
    learner = self.learner
    f = policy_lib.fragment_for_syncer_step(self.num_sent, learner.policy_config.num_fragments)
    fragment = fragment_transfer.move_fragment(self.transfer.extract(self._params(), f), learner.cpu_mesh)
    envelope = policy_lib.learner_envelope(learner.learner_idx, self.ts, MaterializedMessage(f, fragment))
    learner.channel.to_syncer[learner.learner_idx].put(envelope)
    self.num_sent += 1

  def _receive(
      self, prefetch_future: concurrent.futures.Future, until_complete: bool = False
  ) -> policy_lib.LearnerRecvResult:
    """Applies the syncer updates the learner policy hands out, in order, until it lets the next step run.

    Blocks while a due update has not arrived. Also returns once every update of the run is applied and no step may
    follow, so that the last step is logged before the learner waits for the syncer to complete its budget, which
    `until_complete` waits for.

    Raises:
      TimeoutError: No syncer update arrived within the transport timeout while waiting.
    """
    learner = self.learner
    result = learner.policy.recv_syncer_updates(self.ts, self.seen)
    while True:
      if result.needs_peer_recovery:  # Only after missed updates were dropped, which the lockstep schedule never does.
        raise RuntimeError(f"Learner {learner.learner_idx} needs peer recovery, which threaded DiLoCo does not support.")
      for envelope in result.updates_to_apply:
        self._apply(envelope, prefetch_future)
      self.ts, self.seen = result.updated_ts, result.syncer_seen_learner_step
      if result.training_complete:
        return result
      if not until_complete and (result.may_start_next_step or self.num_applied == learner.num_updates_to_apply):
        return result
      result = learner.policy.wait_for_overlap_bound(self.ts, self.seen, timeout=learner.timeout_seconds)
      idle = not (result.updates_to_apply or result.may_start_next_step or result.training_complete)
      if idle and not result.needs_peer_recovery:  # The wait timed out.
        raise TimeoutError(f"Learner {learner.learner_idx} got no syncer update within {learner.timeout_seconds} s.")

  def _apply(self, envelope: Envelope, prefetch_future: concurrent.futures.Future) -> None:
    """Applies a syncer update to its fragment from the copy the prefetch thread moved onto the learner's devices."""
    syncer_step, fragment = self._next_prefetched(prefetch_future)
    if syncer_step != envelope.order_key:
      raise RuntimeError(f"Expected the result of outer step {envelope.order_key}, got {syncer_step}.")
    nnx.update(self.state.model, self.transfer.apply(self._params(), envelope.timestamp.fragment_id, fragment))
    self.num_applied += 1

  def _log(self, fn, *args) -> None:
    """Runs `fn` on the logging thread; its failures surface in the training loop."""
    self.log_futures.append(self.log_pool.submit(fn, *args))
    while len(self.log_futures) > _MAX_PENDING_LOG_TASKS:
      self.log_futures.popleft().result()

  def _check_logging(self, wait: bool = False) -> None:
    while self.log_futures and (wait or self.log_futures[0].done()):
      self.log_futures.popleft().result()

  def _reset_step_timer(self, is_training: bool) -> None:
    self._last_completion[is_training] = (datetime.datetime.now(), -1)

  def _write_metrics(self, metrics, step: int, is_training: bool) -> None:
    """Writes one step's metrics, timing the step by when its results are ready.

    Steps are dispatched asynchronously and metrics are synced on this thread rather than in the train loop, so the
    time between dispatches says nothing about step time; the time between completions does.
    """
    jax.block_until_ready(metrics)
    now = datetime.datetime.now()
    last_time, last_step = self._last_completion[is_training]
    self._last_completion[is_training] = (now, step)
    step_time = (now - last_time) / (step - last_step)  # Averaged over the steps since the last logged one.
    # The logger evaluates the LR schedule eagerly; keep that op on this learner's own devices.
    with jax.default_device(self.learner.mesh.devices.flat[0]), jax.set_mesh(self.learner.mesh):
      self.logger.buffer_and_write_metrics(metrics, step, step_time_delta=step_time, is_training=is_training)

  def _eval(self) -> None:
    """Evaluates this learner's current (inner) parameters on its share of the eval data."""
    config = self.config
    if hasattr(self.eval_iterator, "reset"):
      self.eval_iterator.reset()
    self._log(self.logger.reset_eval_metrics)
    self._log(self._reset_step_timer, False)
    data_sharding = sharding.get_input_data_sharding(config, self.learner.mesh, rules=config.logical_axis_rules_for_eval)
    for eval_step, batch in enumerate(self.eval_iterator):
      if 0 < config.eval_steps <= eval_step:
        break
      with self.learner.on_mesh(config.logical_axis_rules_for_eval):
        metrics = self.p_eval_step(self.state, jax.device_put(batch, data_sharding))
      self._log(self._write_metrics, metrics, eval_step, False)


def _root_cause(channel: InterThreadChannel, errors: list[tuple[str, BaseException]]) -> BaseException:
  """The failure that started the abort; every `MailboxAborted` is a consequence of it."""
  if channel.abort_cause is not None:
    return channel.abort_cause
  return next((e for _, e in errors if not isinstance(e, MailboxAborted)), errors[0][1])


def run_threaded_diloco(config, recorder: Any, train_step: Callable[..., Any], eval_step: Callable[..., Any]) -> None:
  """Runs threaded streaming DiLoCo: one learner thread per `diloco` slice plus the outer syncer.

  Raises:
    BaseException: The failure that stopped the run (the root cause, not another thread's `MailboxAborted`).
      `exceptions.StopTraining` is not raised: as in train_loop, it ends the run gracefully.
  """
  if jax.process_count() != 1:
    raise ValueError(f"Threaded DiLoCo needs a single controller (e.g. Pathways), got {jax.process_count()} processes.")
  tpu_meshes = diloco_sharding.split_mesh_along_axis(maxtext_utils.get_mesh_from_config(config), "diloco")
  cpu_meshes = [colocated_python.colocated_cpu_devices(mesh) for mesh in tpu_meshes]
  # Learner -> syncer payloads: learner 0's initial fragments (its startup handshake), then a `MaterializedMessage` per
  # send. Syncer -> learner payloads: outer fragments.
  channel = InterThreadChannel(len(tpu_meshes))
  syncer = OuterSyncer(config, cpu_meshes, channel)
  init_lock = threading.Lock()
  layout_check = TransferLayoutCheck()
  # Built before any thread starts, so that an invalid learner config fails without starting the others.
  learners = [
      Learner(i, config, mesh, cpu_meshes[i], channel, recorder, train_step, eval_step, init_lock, layout_check)
      for i, mesh in enumerate(tpu_meshes)
  ]
  max_logging.log(f"Threaded DiLoCo: {len(tpu_meshes)} learners, outer step on learners {syncer.targets}.")

  errors: list[tuple[str, BaseException]] = []
  train_utils.maybe_apply_dcn_throttling(config)
  try:
    with concurrent.futures.ThreadPoolExecutor(len(tpu_meshes), thread_name_prefix="diloco_learner") as pool:
      try:
        futures = [pool.submit(learner.run) for learner in learners]
        try:
          syncer.run()
        except BaseException as e:  # pylint: disable=broad-exception-caught
          _abort(channel, e)  # A no-op after a syncer failure; needed if e.g. the wait was interrupted.
          errors.append(("syncer", e))
        concurrent.futures.wait(futures)
        for i, f in enumerate(futures):
          if (error := f.exception()) is not None:
            errors.append((f"learner {i}", error))
      except BaseException as e:
        _abort(channel, e)  # E.g. a KeyboardInterrupt in this thread: stop the learners before joining them.
        raise
  finally:
    train_utils.maybe_cleanup_dcn_throttling(config)

  if not errors:
    record_goodput(recorder, RECORD_JOB_END_TIME)
    max_logging.log("Threaded DiLoCo: finished.")
    return
  root = _root_cause(channel, errors)
  per_thread = [(name, type(error).__name__) for name, error in errors]
  max_logging.log(f"Threaded DiLoCo: stopped by {type(root).__name__}; per thread: {per_thread}.")
  for name, error in errors:
    if error is not root and not isinstance(error, MailboxAborted):
      details = "".join(traceback.format_exception(error)).rstrip()
      max_logging.log(f"Threaded DiLoCo: {name} also failed:\n{details}")
  if isinstance(root, exceptions.StopTraining):
    max_logging.log(f"Training stopped: {root}")
    record_goodput(recorder, RECORD_JOB_END_TIME)
    return
  raise root
