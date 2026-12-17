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

"""Unit tests for threaded (non-SPMD) streaming DiLoCo."""

import collections
import concurrent.futures
import contextlib
import dataclasses
import datetime
import functools
import os
import random
import shutil
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.configs import pyconfig
from maxtext.configs.types import OuterMergeMethod
from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled.deferred_message import HostSnapshotStore, MaterializedMessage
from maxtext.trainers.diloco.decoupled.deferred_message import SnapshotReleasedError
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel, MailboxAborted, Releasable
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig, MinimumReadyLearnerPolicy
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadySyncerPolicy
from maxtext.trainers.diloco.decoupled.outer_step import MergePlan
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingConfig, StreamingLearnerPolicy
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingSyncerPolicy
from maxtext.trainers.diloco.decoupled.timestamps import INITIAL_STEP, UNINITIALIZED_STEP
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.pre_train.train import main as train_main
from maxtext.utils import exceptions
from maxtext.utils import train_utils
from maxtext.utils.diloco_sharding import split_mesh_along_axis
from maxtext.utils.globals import MAXTEXT_PKG_DIR
from tests.utils import diloco_policy_test_utils as harness
from tests.utils.test_helpers import get_test_config_path

_THREADED_ARGS = {
    "enable_diloco": True,
    "enable_streaming_diloco": True,
    "enable_threaded_diloco": True,
    "ici_diloco_parallelism": 2,
    "num_diloco_fragments": 3,
    "diloco_sync_period": 3,
    "enable_checkpointing": False,
    "base_num_decoder_layers": 2,
}


def _config(**overrides):
  return pyconfig.initialize(
      [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
      skip_jax_distributed_system=True,
      **{**_THREADED_ARGS, **overrides},
  )


class AbortTest(unittest.TestCase):

  def test_abort_wakes_every_waiter_with_the_first_cause(self):
    cfg = StreamingConfig(num_learners=2, num_fragments=2, steps_between_syncs=1, overlap_steps=0, num_inner_steps=4)
    channel = InterThreadChannel(2)
    after_step_0 = policy_lib.after_learner_step(policy_lib.initial_learner_timestamp(2, 0, 2), 0, 1.0)
    waits = {
        "syncer": lambda: StreamingSyncerPolicy(cfg, channel).select_next_quorum(policy_lib.initial_syncer_timestamp(2)),
        # Outer step 0 is due right after step 0.
        "learner": lambda: StreamingLearnerPolicy(0, cfg, channel).wait_for_overlap_bound(after_step_0, INITIAL_STEP),
        "prefetch": lambda: channel.to_learner[1].wait_for_key(-1),
    }
    errors = {}

    def wait(name):
      try:
        waits[name]()
      except MailboxAborted as e:
        errors[name] = e

    threads = [threading.Thread(target=wait, args=(name,), daemon=True) for name in waits]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join(0.1)
      self.assertTrue(thread.is_alive())
    root = ValueError("root")
    with mock.patch.object(threaded_diloco.max_logging, "log") as log:
      threaded_diloco._abort(channel, root)  # pylint: disable=protected-access
      threaded_diloco._abort(channel, RuntimeError("later"))  # pylint: disable=protected-access
    for thread in threads:
      thread.join(10)
      self.assertFalse(thread.is_alive())
    self.assertCountEqual(errors, waits)
    for error in errors.values():
      self.assertIs(error.__cause__, root)
    self.assertIs(channel.abort_cause, root)
    self.assertEqual(log.call_count, 1)  # Only the root cause is logged.
    self.assertIn("ValueError: root", log.call_args.args[0])


def _skip_unless_two_devices(test):
  # Two learners split every per-learner field, including num_target_devices, so these need >= 2 devices.
  if jax.device_count() < 2:
    test.skipTest("Needs 2 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=2).")


class ScheduleAndConfigTest(parameterized.TestCase):

  def test_policy_follows_the_streaming_diloco_schedule(self):
    config = _config(steps=10, num_diloco_fragments=3, diloco_sync_period=6, num_communication_overlapping_steps=1)
    policy = threaded_diloco.select_policy(config)
    self.assertTrue(policy.lockstep)
    self.assertEqual((policy.syncer_cls, policy.learner_cls), (StreamingSyncerPolicy, StreamingLearnerPolicy))
    cfg = policy.cfg
    self.assertEqual(cfg, StreamingConfig(2, 3, steps_between_syncs=2, overlap_steps=1, num_inner_steps=10))
    # Outer steps sync after completed steps 2, 4, 6, 8 and 10, fragments 1, 2, 0, 1 and 2, as SPMD streaming DiLoCo.
    self.assertEqual([cfg.send_learner_step(n) + 1 for n in range(int(cfg.budget.target))], [2, 4, 6, 8, 10])
    self.assertEqual([policy_lib.fragment_for_syncer_step(n, 3) for n in range(5)], [1, 2, 0, 1, 2])

  def test_minimum_ready_policy_is_selected_for_syncer_and_learners(self):
    config = _config(
        steps=10,
        num_diloco_fragments=3,
        diloco_sync_period=6,
        diloco_policy="minimum_ready",
        diloco_endpoint_mode="pull",
        diloco_min_ready_learners=1,
    )
    policy = threaded_diloco.select_policy(config)
    self.assertFalse(policy.lockstep)
    self.assertEqual(policy.cfg, MinimumReadyConfig.from_config(config, steps_between_syncs=2))
    channel = InterThreadChannel(2)
    self.assertIsInstance(policy.syncer(channel), MinimumReadySyncerPolicy)
    self.assertIsInstance(policy.learner(1, channel), MinimumReadyLearnerPolicy)

  @parameterized.named_parameters(
      ("finite", 5.0, 5.0),
      ("infinite", float("inf"), None),
      ("longer_than_a_thread_wait_can_take", 1e12, None),
  )
  def test_wait_timeout(self, seconds, expected):
    config = _config(threaded_diloco_transport_timeout_seconds=seconds)
    self.assertEqual(threaded_diloco.wait_timeout(config), expected)

  def test_colocated_syncer_runs_on_the_learners_cpus_and_leaves_them_every_device(self):
    _skip_unless_two_devices(self)
    links, placement = threaded_diloco.build_placement(_config())
    self.assertIsNone(placement)
    self.assertCountEqual([d for link in links for d in link.mesh.devices.flat], jax.devices())
    self.assertEqual([link.collapsed_axes for link in links], [(), ()])

  def test_learner_config(self):
    _skip_unless_two_devices(self)
    config = _config(
        per_device_batch_size=2,
        profiler="xplane",
        gcs_metrics=True,
        metrics_file="/tmp/metrics.txt",
        managed_mldiagnostics=True,
        managed_mldiagnostics_dir="/tmp/mldiag",
    )
    learner = threaded_diloco.make_learner_config(config, learner_idx=1)
    self.assertEqual(learner.global_batch_size_to_train_on, config.global_batch_size_to_train_on // 2)
    self.assertEqual(learner.global_batch_size_to_load, config.global_batch_size_to_load // 2)
    self.assertNotIn("diloco", learner.mesh_axes)
    self.assertEqual(len(learner.ici_parallelism), len(learner.mesh_axes))
    self.assertEqual(len(learner.dcn_parallelism), len(learner.mesh_axes))
    for rules in (learner.logical_axis_rules, learner.logical_axis_rules_for_eval):
      for _, physical in rules:
        self.assertNotIn("diloco", (physical,) if isinstance(physical, str) else (physical or ()))
    self.assertFalse(learner.enable_diloco)
    self.assertEqual((learner.num_data_replicas_per_process, learner.data_replica_index), (2, 1))
    self.assertEqual(learner.run_name, f"{config.run_name}_learner_1")
    # Every learner, learner 0 included, leaves the outputs with fixed file names or process-wide state to `RunOutputs`.
    for learner in (learner, threaded_diloco.make_learner_config(config, learner_idx=0)):
      self.assertEqual((learner.profiler, learner.gcs_metrics, learner.metrics_file), ("", False, ""))
      self.assertFalse(learner.managed_mldiagnostics)

  def test_learner_config_rejects_uneven_split(self):
    _skip_unless_two_devices(self)
    config = _config()
    uneven = config.replace(global_batch_size_to_train_on=config.global_batch_size_to_train_on + 1)
    with self.assertRaisesRegex(ValueError, "global_batch_size_to_train_on"):
      threaded_diloco.make_learner_config(uneven, learner_idx=0)

  @parameterized.named_parameters(
      ("needs_streaming", {"enable_streaming_diloco": False}, "enable_streaming_diloco"),
      ("needs_two_replicas", {"ici_diloco_parallelism": 1}, "at least 2"),
      # The ids must not contain "checkpoint": the stack's CPU suite runs with -k "not checkpoint".
      (
          "emergency_saves",
          {
              "enable_checkpointing": True,
              "enable_emergency_checkpoint": True,
              "local_checkpoint_directory": "/local",
              "local_checkpoint_period": 1,
          },
          "not emergency or multi-tier",
      ),
      ("saving_period", {"enable_checkpointing": True, "checkpoint_period": 0}, "checkpoint_period >= 1"),
      ("dataset", {"dataset_type": "c4_mlperf"}, "dataset_type"),
      (
          "colocated_input",
          {"colocated_python_data_input": True, "enable_single_controller": True},
          "colocated_python_data_input",
      ),
      ("overlap_of_a_whole_period", {"num_communication_overlapping_steps": 3}, "num_communication_overlapping_steps"),
      ("mllog", {"enable_mllog": True}, "enable_mllog"),
      # Step replay lives in train_loop; the general MoE validation already rejects it with DiLoCo.
      ("dropless_step_replay", {"moe_dropless_fallback": "step"}, "moe_dropless_fallback"),
      (
          "no_diloco_mesh_axis",
          {"mesh_axes": ["data", "stage", "fsdp", "fsdp_transpose", "context", "tensor", "expert", "autoregressive"]},
          "'diloco' axis",
      ),
  )
  def test_invalid_configs(self, overrides, message):
    with self.assertRaisesRegex(ValueError, message):
      _config(**overrides)

  def test_overlap_shorter_than_a_period_is_accepted(self):
    config = _config(num_communication_overlapping_steps=2)  # Period 3.
    self.assertEqual(config.num_communication_overlapping_steps, 2)

  def test_tokamax_gmm_is_allowed(self):
    # Learners run the plain train step (no drjax vmap), so the SPMD DiLoCo restriction does not apply.
    self.assertTrue(_config(use_tokamax_gmm=True).use_tokamax_gmm)


class _RecordingMailbox:
  """Delegates to a mailbox and records every envelope put into it, in order (`puts`)."""

  def __init__(self, inner):
    self._inner = inner
    self.puts = []

  def __getattr__(self, name):
    return getattr(self._inner, name)

  def put(self, envelope):
    self.puts.append(envelope)
    return self._inner.put(envelope)


def _recording_channel(num_learners):
  """An `InterThreadChannel` whose learner mailboxes record what the syncer delivers."""
  channel = InterThreadChannel(num_learners)
  channel.to_learner = tuple(_RecordingMailbox(mailbox) for mailbox in channel.to_learner)
  return channel


class _Learners:
  """Puts envelopes in a channel's learner -> syncer mailboxes as the learners of a streaming run would."""

  def __init__(self, channel, config):
    self.cfg = threaded_diloco.select_policy(config).cfg
    self.channel = channel
    num_learners, num_fragments = self.cfg.num_learners, self.cfg.num_fragments
    self.ts = [policy_lib.initial_learner_timestamp(num_learners, i, num_fragments) for i in range(num_learners)]
    self.messages = []
    self.handshakes = []

  def handshake(self, learner, fragments):
    """Learner `learner`'s startup handshake: its initial fragments, which seed the outer state if it is the seed."""
    self.handshakes.append(_handshake(fragments))
    self.channel.to_syncer[learner].put(Envelope(learner, INITIAL_STEP, self.ts[learner], self.handshakes[-1]))

  def wait_for_due_results(self, learner, syncer_step):
    """Blocks, as the learner would before its send for `syncer_step`, until it has the results due before it."""
    send_step = self.cfg.send_learner_step(syncer_step)
    due = [n for n in range(syncer_step) if self.cfg.apply_learner_step(n) < send_step]
    if due and not self.channel.to_learner[learner].wait_for_key(due[-1] - 1, timeout=30):
      raise TimeoutError(f"Learner {learner} did not get the result of outer step {due[-1]}.")

  def send(self, learner, syncer_step, fragment, fragment_id=None):
    """Learner `learner`'s fragment for outer step `syncer_step`, by default the fragment that step merges."""
    while self.ts[learner].vector_ts.learner_step(learner) < self.cfg.send_learner_step(syncer_step):
      self.ts[learner] = policy_lib.after_learner_step(self.ts[learner], learner, 1.0)
    if fragment_id is None:
      fragment_id = policy_lib.fragment_for_syncer_step(syncer_step, self.cfg.num_fragments)
    message = MaterializedMessage(fragment_id, fragment)
    self.messages.append(message)
    self.channel.to_syncer[learner].put(policy_lib.learner_envelope(learner, self.ts[learner], message))


def _handshake(fragments):
  """A handshake whose "parameters" are the fragments themselves, extracted by a stand-in transfer."""
  transfer = types.SimpleNamespace(mesh=fragments[0]["w"].sharding.mesh, extract=lambda params, f: params[f])
  return threaded_diloco.Handshake(transfer, (MergePlan(OuterMergeMethod.ARITHMETIC_MEAN),) * len(fragments), fragments)


def _assert_released(test, handshakes, mesh):
  for handshake in handshakes:
    with test.assertRaises(SnapshotReleasedError):
      handshake.materialize(0, mesh)


def _colocated_syncer(config, meshes, channel, layout_check, telemetry=None):
  """The colocated syncer of learners on `meshes`, which on CPU are also their colocated CPU meshes."""
  links = [threaded_diloco.SyncerLink(mesh, mesh, mesh, use_pathways=False) for mesh in meshes]
  policy = threaded_diloco.select_policy(config)
  return threaded_diloco.OuterSyncer(config, policy, links, None, channel, layout_check, telemetry=telemetry)


def _in_thread(fn, channel):
  """Starts `fn` on a thread that aborts `channel` if `fn` fails; returns the thread."""

  def target():
    try:
      fn()
    except BaseException as e:  # pylint: disable=broad-exception-caught
      channel.abort(cause=e)

  thread = threading.Thread(target=target, daemon=True)
  thread.start()
  return thread


class OuterSyncerTest(parameterized.TestCase):
  """Drives the syncer with hand-made learner envelopes and checks it against the reference outer step."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    devices = np.array(jax.devices()[:4])  # Two learners of 2 devices each, as on CI's 4 CPU devices.
    self.meshes = [Mesh(devices[:2], ("fsdp",)), Mesh(devices[2:], ("fsdp",))]

  def _fragment(self, learner, value):
    return {"w": jax.device_put(jnp.full((8,), value, jnp.float32), NamedSharding(self.meshes[learner], P("fsdp")))}

  def _syncer(self, **overrides):
    config = _config(**{"threaded_diloco_transport_timeout_seconds": 30, **overrides})  # Bounds the syncer's waits.
    channel = _recording_channel(2)
    syncer = _colocated_syncer(config, self.meshes, channel, threaded_diloco.TransferLayoutCheck())
    return config, channel, syncer, _Learners(channel, config)

  def _handshakes(self, learners, values=(1.0, 1.0)):
    """Every learner's startup handshake, with fragments of `values[learner]`."""
    for learner, value in enumerate(values):
      learners.handshake(learner, [self._fragment(learner, value) for _ in range(2)])

  def _assert_results(self, config, channel, values, initial=1.0):
    """Every learner received each outer step's result, in order, equal to the reference outer step's."""
    outer = {f: {"w": jnp.full((8,), initial)} for f in range(2)}
    trace = {f: {"w": jnp.zeros(8)} for f in range(2)}
    for n, learner_values in values.items():
      f = policy_lib.fragment_for_syncer_step(n, 2)
      outer[f], trace[f] = fragment_transfer.nesterov_outer_step(
          outer[f],
          trace[f],
          [{"w": jnp.full((8,), v)} for v in learner_values],
          learning_rate=config.diloco_outer_lr,
          momentum=config.diloco_outer_momentum,
      )
      for learner in range(2):
        envelope = channel.to_learner[learner].puts[n]
        self.assertEqual((envelope.order_key, envelope.timestamp.fragment_id), (n, f))
        np.testing.assert_allclose(envelope.payload["w"], outer[f]["w"], rtol=1e-6)
    for mailbox in channel.to_learner:
      self.assertEqual([e.order_key for e in mailbox.puts], list(values))

  def _assert_payload_ownership(self, channel, learners):
    """Learner messages are released once pulled (handshakes once seeded); no `Releasable` result is shared by
    mailboxes (each releases it)."""
    self.assertLen(learners.handshakes, 2)
    _assert_released(self, learners.handshakes, self.meshes[0])
    for message in learners.messages:
      with self.assertRaises(SnapshotReleasedError):
        message.materialize(message.fragment_id, self.meshes[0])
    payloads = [envelope.payload for mailbox in channel.to_learner for envelope in mailbox.puts]
    self.assertFalse([p for p in payloads if isinstance(p, Releasable) and sum(q is p for q in payloads) > 1])

  @parameterized.parameters(True, False)
  def test_outer_steps(self, replicate):
    config, channel, syncer, learners = self._syncer(
        steps=2, num_diloco_fragments=2, diloco_sync_period=2, threaded_diloco_replicate_outer_step=replicate
    )
    self._handshakes(learners, values=(1.0, 5.0))  # Learner 0 seeds every target, as the reference expects.
    values = {0: (0.5, 0.7), 1: (0.2, 0.6)}  # outer step -> per-learner fragment value
    sent = []
    for n, learner_values in values.items():
      for learner, value in enumerate(learner_values):
        sent.append(self._fragment(learner, value))
        learners.send(learner, n, sent[-1])
    real_outer_step, inputs = fragment_transfer.nesterov_outer_step, []

    def outer_step(outer, trace, learner_fragments, **kwargs):
      inputs.append((outer["w"].sharding.mesh, learner_fragments))
      return real_outer_step(outer, trace, learner_fragments, **kwargs)

    with mock.patch.object(threaded_diloco.fragment_transfer, "nesterov_outer_step", outer_step):
      syncer.run()
    for (_, target), trace_fragment in syncer._trace.items():  # pylint: disable=protected-access
      self.assertEqual(trace_fragment["w"].sharding, NamedSharding(self.meshes[target], P("fsdp")))
    self._assert_results(config, channel, values)
    self.assertEqual(syncer.layout_check._seed, (0, learners.handshakes[0].transfer))  # pylint: disable=protected-access
    self.assertLen(inputs, 2 * len(syncer.target_meshes))
    for mesh, learner_fragments in inputs:  # A fragment already on the target's mesh is used without a copy.
      for learner, fragment in enumerate(learner_fragments):
        self.assertEqual(any(fragment["w"] is f["w"] for f in sent), self.meshes[learner] == mesh)
    for learner, mailbox in enumerate(channel.to_learner):
      expected_mesh = self.meshes[learner] if replicate else self.meshes[0]
      for envelope in mailbox.puts:
        self.assertEqual(envelope.payload["w"].sharding, NamedSharding(expected_mesh, P("fsdp")))
    self._assert_payload_ownership(channel, learners)

  def test_seeding_frees_every_handshake_before_any_outer_step(self):
    """Once seeded, the learners may start, and no handshake is kept for its learner's first merge."""
    _, channel, syncer, learners = self._syncer(steps=2, num_diloco_fragments=2, diloco_sync_period=2)
    self._handshakes(learners)
    runner = _in_thread(syncer.run, channel)
    syncer.layout_check.wait_for_seed(0, None, channel, timeout=30)  # Learner 0 seeds, so nothing is compared.
    _assert_released(self, learners.handshakes, self.meshes[0])
    self.assertEqual([mailbox.peek_all_since(INITIAL_STEP - 1) for mailbox in channel.to_syncer], [[], []])
    channel.abort(RuntimeError("done"))
    runner.join(30)
    self.assertFalse(runner.is_alive())

  def test_interleaved_arrivals_and_repeated_syncs(self):
    """Each fragment syncs four times (trace carry-over); learners send concurrently with random delays."""
    config, channel, syncer, learners = self._syncer(steps=8, num_diloco_fragments=2, diloco_sync_period=2)
    values = {n: (0.9 - 0.05 * n, 1.0 - 0.05 * n) for n in range(8)}  # One step between syncs.

    def send(learner):
      rng = random.Random(learner)
      time.sleep(rng.uniform(0, 0.02))
      learners.handshake(learner, [self._fragment(learner, 1.0) for _ in range(2)])
      for n in range(8):
        time.sleep(rng.uniform(0, 0.02))
        learners.wait_for_due_results(learner, n)
        learners.send(learner, n, self._fragment(learner, values[n][learner]))

    senders = [_in_thread(functools.partial(send, i), channel) for i in range(2)]
    syncer.run()
    for sender in senders:
      sender.join()
    self._assert_results(config, channel, values)
    self._assert_payload_ownership(channel, learners)

  def test_results_arrive_in_order_when_outer_steps_finish_out_of_order(self):
    """Outer step 0 is slow, so outer step 1 (of the other fragment) finishes first; learners still get 0 first."""
    config, channel, syncer, learners = self._syncer(
        steps=4, num_diloco_fragments=2, diloco_sync_period=2, num_communication_overlapping_steps=1
    )
    values = {0: (0.8, 0.8), 1: (0.7, 0.7), 2: (0.4, 0.4), 3: (0.3, 0.3)}
    real_outer_step, slowed = fragment_transfer.nesterov_outer_step, threading.Event()

    def outer_step(outer, trace, learner_fragments, **kwargs):
      if not slowed.is_set() and np.asarray(learner_fragments[0]["w"])[0] == np.float32(0.8):
        slowed.set()
        time.sleep(0.5)
      return real_outer_step(outer, trace, learner_fragments, **kwargs)

    def send(learner):
      learners.handshake(learner, [self._fragment(learner, 1.0) for _ in range(2)])
      for n in range(4):  # With tau = 1, a learner sends for outer step 1 before it has the result of step 0.
        learners.wait_for_due_results(learner, n)
        learners.send(learner, n, self._fragment(learner, values[n][learner]))

    with mock.patch.object(threaded_diloco.fragment_transfer, "nesterov_outer_step", outer_step):
      senders = [_in_thread(functools.partial(send, i), channel) for i in range(2)]
      syncer.run()
    for sender in senders:
      sender.join()
    self.assertTrue(slowed.is_set())
    self._assert_results(config, channel, values)

  def test_outer_step_waits_for_every_learner(self):
    _, channel, syncer, learners = self._syncer(steps=1, num_diloco_fragments=2, diloco_sync_period=2)  # 1 outer step.
    self._handshakes(learners)
    learners.send(0, 0, self._fragment(0, 0.5))
    runner = _in_thread(syncer.run, channel)
    self.assertFalse(channel.to_learner[0].wait_for_key(-1, timeout=0.5))  # Learner 1 has not sent yet.
    learners.send(1, 0, self._fragment(1, 0.7))
    runner.join(30)
    self.assertFalse(runner.is_alive())
    self.assertIsNone(channel.abort_cause)
    self.assertEqual([[e.order_key for e in mailbox.puts] for mailbox in channel.to_learner], [[0], [0]])

  def test_fragment_off_the_schedule_fails(self):
    _, channel, syncer, learners = self._syncer(steps=2, num_diloco_fragments=2, diloco_sync_period=2)
    self._handshakes(learners)
    for learner in range(2):  # Outer step 0 merges fragment 1, not 0.
      learners.send(learner, 0, self._fragment(learner, 0.0), fragment_id=0)
    with self.assertRaisesRegex(ValueError, "carries fragment 0, not fragment 1"):
      syncer.run()
    self.assertEqual([mailbox.puts for mailbox in channel.to_learner], [[], []])

  def test_failure_aborts_the_channel(self):
    _, channel, syncer, learners = self._syncer(steps=1, num_diloco_fragments=2, diloco_sync_period=2)
    self._handshakes(learners)
    error = RuntimeError("outer step failed")

    def outer_step(*args, **kwargs):  # Fails on a worker thread, as an outer step on bad inputs would.
      del args, kwargs
      raise error

    for learner in range(2):
      learners.send(learner, 0, self._fragment(learner, 0.0))
    with mock.patch.object(threaded_diloco.fragment_transfer, "nesterov_outer_step", outer_step):
      with self.assertRaises(RuntimeError) as ctx:
        syncer.run()
    self.assertIs(ctx.exception, error)
    self.assertIs(channel.abort_cause, error)
    with self.assertRaises(MailboxAborted):
      channel.raise_if_aborted()

  @parameterized.named_parameters(
      ("no_handshake", (), False, r"no startup handshake from learners \[0, 1\] within 0.5 s"),
      ("no_handshake_from_learner_0", (1,), False, r"no startup handshake from learners \[0\] within 0.5 s"),
      ("a_learner_never_sends", (0, 1), True, r"no fragment for outer step 0 from learners \[1\] within 0.5 s"),
  )
  def test_times_out_naming_the_silent_learners(self, handshakes, send, message):
    _, channel, syncer, learners = self._syncer(
        steps=2, num_diloco_fragments=2, diloco_sync_period=2, threaded_diloco_transport_timeout_seconds=0.5
    )
    for learner in handshakes:  # Lockstep seeds only once every learner's handshake arrived.
      learners.handshake(learner, [self._fragment(learner, 1.0) for _ in range(2)])
    if send:
      learners.send(0, 0, self._fragment(0, 0.5))
    start = time.monotonic()
    with self.assertRaisesRegex(TimeoutError, message):
      syncer.run()
    self.assertLess(time.monotonic() - start, 5)
    self.assertIsInstance(channel.abort_cause, TimeoutError)  # So that every other thread stops too.

  def test_queued_outer_steps_are_skipped_once_the_run_stops(self):
    """With its only worker busy on outer step 0, outer step 1 waits in the queue; an abort then skips it."""
    with mock.patch.object(threaded_diloco, "_OUTER_STEP_WORKERS", 1):
      _, channel, syncer, learners = self._syncer(
          steps=2, num_diloco_fragments=2, diloco_sync_period=2, num_communication_overlapping_steps=1
      )
    self._handshakes(learners)
    for n in range(2):  # With tau = 1, learners send for outer step 1 before the result of step 0.
      for learner in range(2):
        learners.send(learner, n, self._fragment(learner, 0.5))
    real_outer_step, running, release, calls = (
        fragment_transfer.nesterov_outer_step,
        threading.Event(),
        threading.Event(),
        [],
    )

    def outer_step(*args, **kwargs):
      calls.append(args)
      running.set()
      release.wait(30)
      return real_outer_step(*args, **kwargs)

    errors = []

    def run():
      try:
        syncer.run()
      except BaseException as e:  # pylint: disable=broad-exception-caught
        errors.append(e)

    with mock.patch.object(threaded_diloco.fragment_transfer, "nesterov_outer_step", outer_step):
      runner = threading.Thread(target=run, daemon=True)
      runner.start()
      self.assertTrue(running.wait(30))
      deadline = time.monotonic() + 30
      while not syncer._ready[0] and time.monotonic() < deadline:  # pylint: disable=protected-access
        time.sleep(0.01)  # Outer step 1 (fragment 0) is decided, pulled and queued.
      channel.abort(RuntimeError("stopped elsewhere"))
      release.set()
      runner.join(30)
    self.assertFalse(runner.is_alive())
    self.assertEqual([type(e) for e in errors], [MailboxAborted])
    self.assertEqual(len(calls), 2)  # Outer step 0 on both targets; outer step 1 never ran,
    self.assertEqual([[e.order_key for e in mailbox.puts] for mailbox in channel.to_learner], [[0], [0]])  # nor arrived.


class TransferLayoutCheckTest(unittest.TestCase):
  """The learners' transfer layouts must match, or the syncer would average permuted fragments."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    self.devices = np.array(jax.devices()[:4])

  def _transfer(self, mesh):
    """A FragmentTransfer of a small two-layer tree sharded over `mesh`'s fsdp axis."""

    def leaf(shape):
      return jax.device_put(jnp.zeros(shape), NamedSharding(mesh, P(None, "fsdp")))

    params = {"decoder": {"layers": {"kernel": leaf((2, 8))}}, "token_embedder": {"embedding": leaf((8, 8))}}
    config = types.SimpleNamespace(
        num_decoder_layers=2,
        num_diloco_fragments=3,
        use_sequential_layers=False,
        param_scan_axis=0,
        diloco_bucketize_non_scanned=False,
    )
    manipulator = threaded_diloco.FragmentedTreeManipulator.create(params, config)
    return fragment_transfer.FragmentTransfer(manipulator, params)

  def test_learners_on_split_meshes_have_the_seed_learners_layout(self):
    meshes = split_mesh_along_axis(Mesh(self.devices.reshape(2, 2), ("diloco", "fsdp")), "diloco")
    check, channel = threaded_diloco.TransferLayoutCheck(), InterThreadChannel(2)
    check.set_seed(1, self._transfer(meshes[1]))
    for i, mesh in enumerate(meshes):
      check.wait_for_seed(i, self._transfer(mesh), channel, timeout=5)

  def test_learner_with_another_mesh_shape_than_the_seed_is_rejected(self):
    check = threaded_diloco.TransferLayoutCheck()
    check.set_seed(1, self._transfer(Mesh(self.devices[:2], ("fsdp",))))
    # One fsdp shard instead of two: same keys and sizes, but a different 1-D order.
    with self.assertRaisesRegex(ValueError, r"Learner 0's fragment transfer layout .* differs from that of learner 1,"):
      check.wait_for_seed(0, self._transfer(Mesh(self.devices[2:3], ("fsdp",))), InterThreadChannel(2), timeout=5)

  def test_waits_for_the_syncer_to_seed(self):
    check, channel = threaded_diloco.TransferLayoutCheck(), InterThreadChannel(2)
    transfer = self._transfer(Mesh(self.devices[:2], ("fsdp",)))
    waiter = _in_thread(functools.partial(check.wait_for_seed, 1, transfer, channel, None), channel)
    waiter.join(0.3)
    self.assertTrue(waiter.is_alive())
    check.set_seed(0, transfer)
    waiter.join(5)
    self.assertFalse(waiter.is_alive())
    self.assertIsNone(channel.abort_cause)

  def _error_of_wait(self, channel, timeout):
    """The error `wait_for_seed` raises for learner 1 without a seed; fails rather than hangs if it does not return."""
    errors = []

    def wait():
      try:
        threaded_diloco.TransferLayoutCheck().wait_for_seed(1, None, channel, timeout)
      except BaseException as e:  # pylint: disable=broad-exception-caught
        errors.append(e)

    thread = threading.Thread(target=wait, daemon=True)
    thread.start()
    thread.join(10)
    self.assertFalse(thread.is_alive(), "wait_for_seed did not return.")
    self.assertEqual(len(errors), 1)
    return errors[0]

  def test_wait_for_the_seed_times_out_on_the_channel_clock_or_stops_with_the_run(self):
    clock = harness.SteppingClock(step=100.0)  # 1000 s pass in about ten polls.
    error = self._error_of_wait(InterThreadChannel(2, clock_fn=clock), timeout=1000.0)
    self.assertIsInstance(error, TimeoutError)
    self.assertIn("Learner 1 waited 1000.0 s for the syncer to seed", str(error))
    channel = InterThreadChannel(2)
    abort = threading.Timer(0.2, channel.abort, args=(RuntimeError("elsewhere"),))
    abort.start()
    self.addCleanup(abort.cancel)
    error = self._error_of_wait(channel, timeout=None)
    self.assertIsInstance(error, MailboxAborted)
    self.assertIn("elsewhere", str(error))


def _bare_train_loop(**attrs):
  loop = threaded_diloco._TrainLoop.__new__(threaded_diloco._TrainLoop)  # pylint: disable=protected-access
  loop._last_completion = {}  # pylint: disable=protected-access
  loop.log_futures = collections.deque()
  loop.schedule, loop.start_last_sent = None, UNINITIALIZED_STEP  # Without coordinated checkpoints.
  loop._upsize_due = lambda: False  # pylint: disable=protected-access  # Without per-learner elasticity.
  for name, value in attrs.items():
    setattr(loop, name, value)
  return loop


class TrainLoopTest(parameterized.TestCase):
  # pylint: disable=protected-access

  def test_step_time_is_averaged_over_steps_since_the_last_logged_one(self):
    loop = _bare_train_loop(learner=types.SimpleNamespace(mesh=Mesh(np.array(jax.devices()[:1]), ("x",))))
    loop.logger = mock.Mock()
    t0 = datetime.datetime(2026, 1, 1)
    with mock.patch.object(threaded_diloco.datetime, "datetime") as fake_datetime:
      fake_datetime.now.side_effect = [t0, t0 + datetime.timedelta(seconds=5), t0 + datetime.timedelta(seconds=11)]
      loop._reset_step_timer(True)
      loop._write_metrics({}, 0, True)
      loop._write_metrics({}, 3, True)  # Steps 1 and 2 were not logged.
    step_times = [c.kwargs["step_time_delta"] for c in loop.logger.buffer_and_write_metrics.call_args_list]
    self.assertEqual(step_times, [datetime.timedelta(seconds=5), datetime.timedelta(seconds=2)])

  def _loop_for_train(
      self, steps=5, eval_interval=-1, eval_start_step=0, policy_config=None, timeout_seconds=5.0, start_ts=None
  ):
    """The train loop of the only learner of a streaming policy, with a fake train step, transfer and copies.

    Without `policy_config`, no sync falls within the run; without `start_ts`, the learner starts acknowledged.
    `events` records in order: ("write", step) per logged step, ("eval", None) per eval and
    ("apply", step, fragment, fragment_id) per update applied after learner step `step`.
    """
    cfg = policy_config or StreamingConfig(1, 3, steps_between_syncs=steps + 1, overlap_steps=0, num_inner_steps=steps)
    channel = InterThreadChannel(1)
    learner = types.SimpleNamespace(
        channel=channel,
        policy_config=cfg,
        policy=StreamingLearnerPolicy(0, cfg, channel),
        tokens_per_step=64.0,
        timeout_seconds=timeout_seconds,
        learner_idx=0,
        goodput_recorder=None,
        on_mesh=contextlib.nullcontext,
        mesh=None,
        link=types.SimpleNamespace(cpu_mesh=None),
        coordinator=None,
        replay=False,
        run_outputs=mock.Mock(**{"claim.return_value": None, "must_release.return_value": False}),  # Not its role.
    )
    config = types.SimpleNamespace(steps=steps, eval_interval=eval_interval, eval_start_step=eval_start_step)
    loop = _bare_train_loop(
        learner=learner,
        config=config,
        data_loader=mock.Mock(),
        rampup_manager=None,
        state=types.SimpleNamespace(model=None),
        snapshots=None,
        schedule=None,
        prefetcher=threaded_diloco._UpdatePrefetcher(
            channel, 0, lambda x: x, max(1, cfg.overlap_steps), start_key=INITIAL_STEP, may_recover=lambda e: False
        ),
        start_ts=start_ts or policy_lib.startup_learner_timestamp(1, 0, cfg.num_fragments),
        start_step=0,
        start_seen=INITIAL_STEP,
        start_last_sent=UNINITIALIZED_STEP,
    )
    loop.p_train_step = mock.Mock(side_effect=lambda state, batch: (state, {"scalar": {"learning/loss": 1.0}}))
    events = []
    loop.transfer = types.SimpleNamespace(
        extract=lambda params, f: {"fragment": f},
        apply=lambda params, f, fragment: events.append(("apply", loop.p_train_step.call_count - 1, fragment, f)),
    )
    loop._params = lambda: None
    self.enter_context(mock.patch.object(threaded_diloco.fragment_transfer, "move_fragment", lambda x, mesh: x))
    self.enter_context(mock.patch.object(threaded_diloco.nnx, "update", lambda node, state: None))
    loop._write_metrics = mock.Mock()
    loop._reset_step_timer = mock.Mock()

    def log(fn, *args):
      events.append(("write", args[1]) if fn is loop._write_metrics else ("other", None))

    loop._log = log
    loop._check_logging = lambda wait=False: None
    loop._eval = lambda: events.append(("eval", None))
    return loop, events

  def test_metrics_are_written_every_step(self):
    loop, events = self._loop_for_train(steps=5)
    loop._train(prefetch_future=concurrent.futures.Future())
    self.assertEqual([step for name, step in events if name == "write"], [0, 1, 2, 3, 4])

  @parameterized.named_parameters(
      ("from_step_0", 2, 0, [0, 2, 4]),
      ("delayed_start", 2, 3, [3]),
  )
  def test_eval_cadence_matches_train_loop(self, eval_interval, eval_start_step, expected_steps):
    loop, events = self._loop_for_train(steps=5, eval_interval=eval_interval, eval_start_step=eval_start_step)
    loop._train(prefetch_future=concurrent.futures.Future())
    eval_after = []
    for i, (name, _) in enumerate(events):
      if name == "eval":
        eval_after.append(next(step for n, step in reversed(events[:i]) if n == "write"))
    self.assertEqual(eval_after, expected_steps)

  def test_stops_at_the_next_step_after_an_abort(self):
    loop, _ = self._loop_for_train(steps=5)
    loop.learner.channel.abort(cause=RuntimeError("elsewhere"))
    with self.assertRaisesRegex(MailboxAborted, "elsewhere"):
      loop._train(prefetch_future=concurrent.futures.Future())
    loop.p_train_step.assert_not_called()

  def test_times_out_waiting_for_a_due_update(self):
    cfg = StreamingConfig(1, 3, steps_between_syncs=1, overlap_steps=0, num_inner_steps=4)  # Due after step 0.
    loop, _ = self._loop_for_train(steps=4, policy_config=cfg, timeout_seconds=0.1)
    start = time.monotonic()
    with self.assertRaisesRegex(TimeoutError, "no syncer update within 0.1 s"):
      loop._train(prefetch_future=concurrent.futures.Future())
    self.assertLess(time.monotonic() - start, 0.6)  # Not rounded up to a polling interval.
    self.assertEqual(loop.p_train_step.call_count, 1)

  @parameterized.named_parameters(
      ("last_result_applied_after_the_last_step", 0),
      ("last_result_never_applied", 1),
      ("overlap_beyond_the_next_sync", 3),
  )
  def test_follows_the_policy_schedule_and_stops_on_the_syncer_budget(self, tau):
    """Against a syncer served by the streaming policy: when the learner sends and applies, and when it stops."""
    steps, steps_between_syncs = 10, 2  # Fragments 1, 2, 0, 1, 2 sync after (0-based) steps 1, 3, 5, 7 and 9.
    cfg = StreamingConfig(1, 3, steps_between_syncs, tau, steps)
    loop, events = self._loop_for_train(steps=steps, policy_config=cfg, timeout_seconds=30.0)
    channel = loop.learner.channel
    sends, fragments, applies = harness.threaded_schedule(steps, steps_between_syncs, 3 * steps_between_syncs, tau)
    last = len(sends) - 1
    last_applied = applies[-1][1] == last
    logged_last_step, log = threading.Event(), loop._log

    def log_and_signal(fn, *args):
      log(fn, *args)
      if events[-1] == ("write", steps - 1):
        logged_last_step.set()

    loop._log = log_and_signal
    received = []

    def serve():
      policy = StreamingSyncerPolicy(cfg, channel)
      syncer_ts = policy_lib.initial_syncer_timestamp(1)
      while not policy.is_complete(syncer_ts):
        decision = policy.select_next_quorum(syncer_ts)
        envelope = decision.participating_envelopes[0]
        received.append((envelope.order_key, envelope.payload.fragment_id))
        policy.release_consumed(decision)
        if decision.syncer_step == last and not last_applied:
          logged_last_step.wait(timeout=2)  # Holds back a learner that stops on its step count or logs late.
        events.append(("delivered", decision.syncer_step))
        channel.to_learner[0].put(decision.envelope_for(0, ("outer", decision.syncer_step)))
        syncer_ts = decision.syncer_ts

    syncer = _in_thread(serve, channel)
    watchdog = threading.Timer(30, channel.abort, args=(TimeoutError("The learner did not finish."),))
    watchdog.start()
    self.addCleanup(watchdog.cancel)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
      try:
        loop._train(pool.submit(loop.prefetcher.run))
      except BaseException as e:
        channel.abort(cause=e)  # Stops the prefetch thread.
        raise
      finally:
        loop.prefetcher.stop()
      events.append(("return",))
    syncer.join(10)
    self.assertFalse(syncer.is_alive())

    self.assertEqual(loop.p_train_step.call_count, steps)
    self.assertEqual(received, list(zip(sends, fragments)))
    self.assertEqual([(e[1], e[2][1], e[3]) for e in events if e[0] == "apply"], applies)
    # The learner stops only once the syncer completed its budget, but logs its last step before waiting for that.
    self.assertLess(events.index(("delivered", last)), events.index(("return",)))
    if not last_applied:
      self.assertLess(events.index(("write", steps - 1)), events.index(("delivered", last)))

  @parameterized.named_parameters(
      ("acknowledged_at_startup", policy_lib.startup_learner_timestamp, None),
      ("never_heard_from_the_syncer", policy_lib.initial_learner_timestamp, "needs peer recovery"),
  )
  def test_learner_starting_after_evictions_starts_from_the_timestamp_it_is_given(self, make_ts, error):
    """Its mailbox lost outer steps 0 and 1 before it started: acknowledged at startup, it applies the newest P = 3,
    every fragment once; restarted with lost state (M4), it needs peer recovery."""
    cfg = StreamingConfig(1, 3, steps_between_syncs=1, overlap_steps=0, num_inner_steps=10)
    loop, events = self._loop_for_train(steps=10, policy_config=cfg, timeout_seconds=30.0, start_ts=make_ts(1, 0, 3))
    first_step = RuntimeError("first step")  # Ends the run once the learner starts stepping.
    loop.p_train_step.side_effect = first_step
    channel = loop.learner.channel
    for n in range(5):
      ts = policy_lib.initial_syncer_timestamp(1)
      ts = dataclasses.replace(ts, vector_ts=dataclasses.replace(ts.vector_ts, vector=(INITIAL_STEP, n)))
      channel.to_learner[0].put(Envelope(1, n, dataclasses.replace(ts, fragment_id=(n + 1) % 3), ("outer", n)))
    channel.to_learner[0].advance_watermark(2)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
      try:
        with self.assertRaises(RuntimeError) as ctx:
          loop._train(pool.submit(loop.prefetcher.run))
      finally:
        loop.prefetcher.stop()
    applied = [(e[2], e[3]) for e in events if e[0] == "apply"]
    if error is None:
      self.assertIs(ctx.exception, first_step)
      self.assertEqual(applied, [(("outer", n), (n + 1) % 3) for n in (2, 3, 4)])
    else:
      self.assertIn(error, str(ctx.exception))
      self.assertEqual((applied, loop.p_train_step.call_count), ([], 0))

  def test_pending_logging_is_bounded(self):
    done = concurrent.futures.Future()
    done.set_result(None)
    loop = _bare_train_loop(log_pool=mock.Mock(submit=mock.Mock(return_value=done)))
    for _ in range(3 * threaded_diloco._MAX_PENDING_LOG_TASKS):
      loop._log(print)
    self.assertLessEqual(len(loop.log_futures), threaded_diloco._MAX_PENDING_LOG_TASKS)


class UpdatePrefetcherTest(unittest.TestCase):
  """The prefetch thread follows the learner's mailbox; updates evicted before it read them are skipped."""

  def setUp(self):
    super().setUp()
    self.channel = InterThreadChannel(1)
    self.mailbox = self.channel.to_learner[0]
    self.moved = []  # Payloads the prefetch thread moved, in order.

    def move(payload, mesh):
      del mesh
      prefetched = threading.current_thread() is not threading.main_thread()
      if prefetched:
        self.moved.append(payload)
      return (payload, "prefetched" if prefetched else "copied by take")

    patcher = mock.patch.object(threaded_diloco.fragment_transfer, "move_fragment", move)
    patcher.start()
    self.addCleanup(patcher.stop)

  def _deliver(self, *syncer_steps):
    for n in syncer_steps:
      self.mailbox.put(Envelope(1, n, policy_lib.initial_syncer_timestamp(1), n))

  def _envelope(self, syncer_step):
    return next(e for e in self.mailbox.peek_all_since(INITIAL_STEP - 1) if e.order_key == syncer_step)

  def _start(self, capacity):
    """Starts a prefetch thread holding at most `capacity` updates; returns it and its future."""

    def move(payload):  # `move_fragment` is patched by the test.
      return threaded_diloco.fragment_transfer.move_fragment(payload, None)

    prefetcher = threaded_diloco._UpdatePrefetcher(  # pylint: disable=protected-access
        self.channel, 0, move, capacity, start_key=INITIAL_STEP, may_recover=lambda e: False
    )
    pool = concurrent.futures.ThreadPoolExecutor(1)
    future = pool.submit(prefetcher.run)
    self.addCleanup(pool.shutdown)
    self.addCleanup(prefetcher.stop)
    return prefetcher, future

  def _wait_until(self, predicate):
    deadline = time.monotonic() + 10
    while not predicate():
      self.assertLess(time.monotonic(), deadline)
      time.sleep(0.01)

  def test_takes_the_prefetched_updates_in_order(self):
    self._deliver(0, 1, 2)
    prefetcher, future = self._start(capacity=2)
    self.assertEqual(
        [prefetcher.take(self._envelope(n), future) for n in range(3)], [(n, "prefetched") for n in range(3)]
    )

  def test_skips_updates_evicted_before_they_were_read(self):
    self._deliver(0, 1, 2, 3)
    prefetcher, future = self._start(capacity=1)
    self._wait_until(lambda: self.moved == [0])  # Full: the prefetch thread waits for the learner.
    envelopes = {n: self._envelope(n) for n in (2, 3)}
    self.mailbox.advance_watermark(2)  # The learner fell behind: 0 and 1 are evicted, it catches up from 2 and 3.
    self.assertEqual(prefetcher.take(envelopes[2], future), (2, "prefetched"))  # Drops the held 0 on the way.
    self.assertEqual(prefetcher.take(envelopes[3], future), (3, "prefetched"))
    self.assertEqual(self.moved, [0, 2, 3])  # 1 was never read.

  def test_copies_an_update_the_prefetch_thread_read_past(self):
    self._deliver(0, 1, 2)
    handed_out = self._envelope(1)  # The learner policy hands out 1, then the mailbox evicts it before it is read.
    self.mailbox.advance_watermark(2)
    prefetcher, future = self._start(capacity=2)
    self.assertEqual(prefetcher.take(handed_out, future), (1, "copied by take"))
    self.assertEqual(prefetcher.take(self._envelope(2), future), (2, "prefetched"))

  def test_take_surfaces_a_prefetch_failure(self):
    self._deliver(0)
    with mock.patch.object(threaded_diloco.fragment_transfer, "move_fragment", side_effect=ValueError("copy failed")):
      prefetcher, future = self._start(capacity=1)
      concurrent.futures.wait([future], timeout=10)
    self.assertIsInstance(self.channel.abort_cause, ValueError)  # So that every other thread stops too.
    with self.assertRaisesRegex(ValueError, "copy failed"):
      prefetcher.take(self._envelope(0), future)

  def test_stop_ends_the_prefetch_thread(self):
    self._deliver(0, 1)
    prefetcher, future = self._start(capacity=1)  # Blocked on a full buffer...
    self._wait_until(lambda: self.moved == [0])
    prefetcher.stop()
    self.assertIsNone(future.result(timeout=2))
    prefetcher, future = self._start(capacity=2)  # ... or waiting for an update.
    self._wait_until(lambda: self.moved == [0, 0, 1])
    prefetcher.stop()
    self.assertIsNone(future.result(timeout=2))


def _train_argv(output_dir, *extra):
  return (
      None,
      get_test_config_path(),
      f"base_output_directory={output_dir}",
      "run_name=threaded_diloco_unit",
      "enable_diloco=true",
      "enable_streaming_diloco=true",
      "enable_threaded_diloco=true",
      "ici_diloco_parallelism=2",
      "dataset_type=synthetic",
      "per_device_batch_size=1",
      "max_target_length=64",
      "base_emb_dim=32",
      "base_num_decoder_layers=2",
      "base_mlp_dim=64",
      "base_num_query_heads=2",
      "base_num_kv_heads=2",
      "head_dim=16",
      "vocab_size=256",
      "enable_checkpointing=false",
      "enable_goodput_recording=false",
      "monitor_goodput=false",
      "skip_jax_distributed_system=true",
      *extra,
  )


# Transport timeout of the failure tests. Without the abort paths under test, a failing run waits this long for a
# message and then ends with TimeoutError/MailboxAborted, which fails the test instead of hanging it.
_FAILURE_TIMEOUT_SECONDS = 60
_PROMPT_SECONDS = 30  # A healthy abort ends the whole run, setup and compilation included, well within this.
# Transport timeout of the tests that time out; it must exceed a learner's setup and compilation.
_SHORT_TIMEOUT_SECONDS = 5.0


class EndToEndTest(parameterized.TestCase):
  """Runs train.py with threaded DiLoCo on the CPU devices and checks how failures end the run."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:  # Two learners of >= 2 devices each (CI runs on 4 CPU devices).
      self.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    self.output_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.output_dir, ignore_errors=True)
    self.wall_seconds = None

  def _train(self, *extra, timeout=_FAILURE_TIMEOUT_SECONDS):
    """Runs train.py with the test argv plus `extra`, recording the wall time in `self.wall_seconds`."""
    argv = _train_argv(
        self.output_dir,
        "num_diloco_fragments=3",
        "diloco_sync_period=3",
        "num_communication_overlapping_steps=1",
        "steps=6",
        f"threaded_diloco_transport_timeout_seconds={timeout}",
        *extra,
    )
    start = time.monotonic()
    try:
      train_main(argv)
    finally:
      self.wall_seconds = time.monotonic() - start

  def _patch_train_for_learner(self, learner_idx, error):
    original = threaded_diloco._TrainLoop._train  # pylint: disable=protected-access

    def train(loop, prefetch_future):
      if loop.learner.learner_idx == learner_idx:
        raise error
      return original(loop, prefetch_future)

    return mock.patch.object(threaded_diloco._TrainLoop, "_train", train)  # pylint: disable=protected-access

  def test_telemetry_failing_after_every_thread_finished_fails_the_run(self):
    """The telemetry of the last outer step fails once the learners and the syncer are done: the run still fails."""
    real_run = threaded_diloco._TrainLoop.run  # pylint: disable=protected-access
    real_write = threaded_diloco.RunOutputs.write_outer_step
    finished, finished_cv = [], threading.Condition()
    last_outer_step = 5  # `steps=6` lockstep steps with a sync after each: outer steps 0 to 5.

    def run_loop(loop):
      try:
        return real_run(loop)
      finally:
        with finished_cv:
          finished.append(loop.learner.learner_idx)
          finished_cv.notify_all()

    def write(outputs, telemetry, learner_merged_tokens=None):
      if telemetry.syncer_step == last_outer_step:
        with finished_cv:
          self.assertTrue(finished_cv.wait_for(lambda: len(finished) == 2, timeout=_FAILURE_TIMEOUT_SECONDS))
        raise OSError("injected telemetry write failure")
      return real_write(outputs, telemetry, learner_merged_tokens)

    self.enter_context(mock.patch.object(threaded_diloco._TrainLoop, "run", run_loop))  # pylint: disable=protected-access
    self.enter_context(mock.patch.object(threaded_diloco.RunOutputs, "write_outer_step", write))
    with self.assertRaisesRegex(OSError, "injected telemetry write failure"):
      self._train()
    self.assertEqual(sorted(finished), [0, 1])

  def test_learner_failing_during_setup_stops_the_run(self):
    original = threaded_diloco.FragmentedTreeManipulator.create
    error = RuntimeError("injected setup failure")

    def create(params, config, *args, **kwargs):
      if config.data_replica_index == 1:
        raise error
      return original(params, config, *args, **kwargs)

    with mock.patch.object(threaded_diloco.FragmentedTreeManipulator, "create", create):
      with self.assertRaises(RuntimeError) as ctx:
        self._train()
    self.assertIs(ctx.exception, error)
    self.assertLess(self.wall_seconds, _PROMPT_SECONDS)

  def test_mismatched_transfer_layouts_stop_the_run(self):
    with mock.patch.object(fragment_transfer.FragmentTransfer, "same_layout_as", lambda self, other: False):
      with self.assertRaisesRegex(ValueError, "cannot be averaged"):
        self._train()
    self.assertLess(self.wall_seconds, _PROMPT_SECONDS)

  def test_invalid_profiler_options_stop_the_run(self):
    with self.assertRaisesRegex(ValueError, "Profiling requested"):
      self._train("profiler=xplane", "skip_first_n_steps_for_profiler=6")
    self.assertLess(self.wall_seconds, _PROMPT_SECONDS)

  def test_learner_failure_in_the_loop_is_the_raised_error(self):
    error = RuntimeError("learner 1 failed")
    with self._patch_train_for_learner(1, error):
      with self.assertRaises(RuntimeError) as ctx:
        self._train()
    self.assertIs(ctx.exception, error)  # Not learner 0's MailboxAborted.
    self.assertLess(self.wall_seconds, _PROMPT_SECONDS)

  def test_syncer_failure_is_the_raised_error(self):
    error = RuntimeError("outer step failed")

    def outer_step(*args, **kwargs):
      raise error

    with mock.patch.object(threaded_diloco.fragment_transfer, "nesterov_outer_step", outer_step):
      with self.assertRaises(RuntimeError) as ctx:
        self._train()
    self.assertIs(ctx.exception, error)  # Not a learner's MailboxAborted.
    self.assertLess(self.wall_seconds, _PROMPT_SECONDS)

  def test_stop_training_ends_the_run_gracefully(self):
    with self._patch_train_for_learner(1, exceptions.StopTraining("target reached")):
      self._train()  # Does not raise, as in train_loop.
    self.assertLess(self.wall_seconds, _PROMPT_SECONDS)

  def test_infinite_timeout_means_no_deadline(self):
    self._train(timeout="inf")  # Every wait, prefetch included, accepts it.

  @parameterized.named_parameters(("never_sends", "_send"), ("leaves_its_loop_silently", "_train"))
  def test_silent_learner_ends_the_run_with_a_timeout(self, method):
    original = getattr(threaded_diloco._TrainLoop, method)  # pylint: disable=protected-access

    def silent(loop, *args):
      if loop.learner.learner_idx == 0:
        return original(loop, *args)
      if method == "_send":
        loop.num_sent += 1  # As if it had sent.
      return None

    with mock.patch.object(threaded_diloco._TrainLoop, method, silent):  # pylint: disable=protected-access
      with self.assertRaisesRegex(TimeoutError, f"within {_SHORT_TIMEOUT_SECONDS} s"):
        self._train(timeout=_SHORT_TIMEOUT_SECONDS)
    self.assertLess(self.wall_seconds, _PROMPT_SECONDS)

  def test_learner_stuck_in_setup_times_out_the_syncer(self):
    """Learner 0 hangs in setup holding the setup lock, so no learner reaches its loop; the syncer reports it."""
    real_fail, gave_up = threaded_diloco.OuterSyncer._fail, threading.Event()  # pylint: disable=protected-access

    def fail(syncer, error):
      real_fail(syncer, error)
      gave_up.set()

    def setup(config, *args, **kwargs):
      if config.data_replica_index == 0:
        gave_up.wait(_PROMPT_SECONDS)
      raise RuntimeError("setup interrupted")

    with mock.patch.object(threaded_diloco.OuterSyncer, "_fail", fail):
      with mock.patch.object(threaded_diloco.train_utils, "setup_train_loop", setup):
        with self.assertRaisesRegex(
            TimeoutError, rf"no startup handshake from learners \[0, 1\] within {_SHORT_TIMEOUT_SECONDS}"
        ):
          self._train(timeout=_SHORT_TIMEOUT_SECONDS)
    self.assertLess(self.wall_seconds, _PROMPT_SECONDS)


class StartupAndEndpointParityTest(parameterized.TestCase):
  """A streaming run that pulls and is seeded by learner 1 ends with the default run's parameters, bitwise."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:  # Two learners of >= 2 devices each (CI runs on 4 CPU devices).
      self.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    self.output_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.output_dir, ignore_errors=True)

  def _train(self, *extra, seed_learner=None):
    """Trains with the test argv plus `extra`; `seed_learner` overrides the seed the policy picks.

    Returns:
      Per-learner final params, the learners the syncer seeded from, the number of fragments pulled from staged
      snapshots, and per fragment read from a handshake, the learner whose handshake it was.
    """
    final, seeds, pulls, reads, transfers = {}, [], [], [], {}
    real_train, real_select = threaded_diloco._TrainLoop._train, StreamingSyncerPolicy.try_select_init_learner  # pylint: disable=protected-access
    real_set_seed, real_materialize = threaded_diloco.TransferLayoutCheck.set_seed, HostSnapshotStore.materialize
    real_read = threaded_diloco.Handshake.materialize

    def train_loop(loop, prefetch_future):
      transfers[loop.learner.learner_idx] = loop.transfer
      real_train(loop, prefetch_future)
      final[loop.learner.learner_idx] = _host_leaves(loop._params())  # pylint: disable=protected-access

    def select(policy, now):
      decision = real_select(policy, now)
      if seed_learner is not None and isinstance(decision, policy_lib.InitDecision):
        decision = dataclasses.replace(decision, seed_learner=seed_learner)
      return decision

    def set_seed(check, learner_idx, transfer):
      seeds.append(learner_idx)
      return real_set_seed(check, learner_idx, transfer)

    def materialize(store, message, fragment_id, target_mesh):
      pulls.append(fragment_id)
      return real_materialize(store, message, fragment_id, target_mesh)

    def read(handshake, fragment_id, target_mesh):
      reads.append(handshake.transfer)
      return real_read(handshake, fragment_id, target_mesh)

    with contextlib.ExitStack() as stack:
      for target, name, replacement in (
          (threaded_diloco._TrainLoop, "_train", train_loop),  # pylint: disable=protected-access
          (StreamingSyncerPolicy, "try_select_init_learner", select),
          (threaded_diloco.TransferLayoutCheck, "set_seed", set_seed),
          (HostSnapshotStore, "materialize", materialize),
          (threaded_diloco.Handshake, "materialize", read),
      ):
        stack.enter_context(mock.patch.object(target, name, replacement))
      train_main(
          _train_argv(
              self.output_dir,
              "steps=6",
              "num_diloco_fragments=3",
              "diloco_sync_period=3",
              "num_communication_overlapping_steps=1",
              "threaded_diloco_transport_timeout_seconds=60",
              *extra,
          )
      )
    by_transfer = {id(transfer): i for i, transfer in transfers.items()}
    return final, seeds, len(pulls), [by_transfer[id(transfer)] for transfer in reads]

  def test_pulling_and_seeding_from_learner_1_match_the_default_bitwise(self):
    reference, seeds, num_pulls, reads = self._train()
    # Lockstep waits for every learner's handshake, so learner 0 seeds; only its 3 fragments are read.
    self.assertEqual((seeds, num_pulls, reads), ([0], 0, [0] * 3))
    final, seeds, num_pulls, reads = self._train("diloco_endpoint_mode=pull", seed_learner=1)
    # Pull: 2 learners' fragments per outer step, one outer step per step; nothing staged for a handshake.
    self.assertEqual((seeds, num_pulls, reads), ([1], 2 * 6, [1] * 3))
    for i in range(2):  # The learners initialize alike, so the seed learner does not matter.
      self.assertEqual([k for k, _ in final[i]], [k for k, _ in reference[i]])
      for (key, got), (_, want) in zip(final[i], reference[i]):
        self.assertEqual(got.tobytes(), want.tobytes(), f"learner {i}'s {key}")


_DECAY = 0.9


def _shift(learner_idx):
  return 0.01 * (learner_idx + 1)


def _decay_and_shift(params, shift):
  """The oracle's replacement parameter update."""
  return jax.tree.map(lambda x: x * _DECAY + shift, params)


def _shardings(tree):
  return jax.tree.map(lambda x: x.sharding, tree)


def _host_leaves(tree):
  """`[(keystr, numpy array)]` of a parameter tree, in flattening order."""
  leaves = jax.tree_util.tree_flatten_with_path(tree)[0]
  return [(jax.tree_util.keystr(path), np.asarray(jax.device_get(leaf))) for path, leaf in leaves]


def _run_with_replaced_update(output_dir, extra, learner_1_offset=0.0):
  """Trains with the oracle's parameter update; returns per-learner initial/final params, fragment layouts and configs.

  `learner_1_offset` is added to learner 1's parameters before anything reads them, so that the learners start
  from different points.
  """
  initial, final, layouts, configs = {}, {}, {}, {}
  real_jit = train_utils.jit_train_and_eval_step

  def jit_train_and_eval_step(config, graphdef, mesh, state, *args, **kwargs):
    p_train, p_eval = real_jit(config, graphdef, mesh, state, *args, **kwargs)
    idx = config.data_replica_index
    configs[idx] = config
    shift = _shift(idx)
    update = {}
    if idx == 1 and learner_1_offset:
      params = nnx.state(state.model, nnx.Param)
      offset = jax.jit(lambda p: jax.tree.map(lambda x: x + learner_1_offset, p), out_shardings=_shardings(params))
      nnx.update(state.model, offset(params))  # The learner's own `state`: seen by the outer seed and training.

    def train(state, batch):
      params = nnx.state(state.model, nnx.Param)
      if not update:  # First step: the params after any re-layout, before any update.
        initial[idx] = _host_leaves(params)
        layouts[idx] = (threaded_diloco.FragmentedTreeManipulator.create(params, config), jax.tree.structure(params))
        update["fn"] = jax.jit(functools.partial(_decay_and_shift, shift=shift), out_shardings=_shardings(params))
      new_params = jax.block_until_ready(update["fn"](params))
      state, metrics = p_train(state, batch)
      nnx.update(state.model, new_params)
      return state, metrics

    return train, p_eval

  original_train = threaded_diloco._TrainLoop._train  # pylint: disable=protected-access

  def train_loop(loop, prefetch_future):
    original_train(loop, prefetch_future)
    final[loop.learner.learner_idx] = _host_leaves(loop._params())  # pylint: disable=protected-access

  with mock.patch.object(threaded_diloco.train_utils, "jit_train_and_eval_step", jit_train_and_eval_step):
    with mock.patch.object(threaded_diloco._TrainLoop, "_train", train_loop):  # pylint: disable=protected-access
      train_main(_train_argv(output_dir, "threaded_diloco_transport_timeout_seconds=60", *extra))
  return initial, final, layouts, configs


def _assert_matches_streaming_reference(
    test, run, *, steps, num_fragments, steps_between_syncs, tau, alpha, learner_1_offset=0.0
):
  """Checks a run of `_run_with_replaced_update` against a host reference of streaming DiLoCo.

  The reference follows the SPMD streaming schedule (diloco.py `build_streaming_diloco_train_step`), with each
  fragment's parameter elements taken from `FragmentedTreeManipulator.get_flat_fragment`.
  """
  initial, final, layouts, configs = run
  period = num_fragments * steps_between_syncs
  test.assertEqual(sorted(final), [0, 1])
  keys = [k for k, _ in initial[0]]
  for (key, value0), (_, value1) in zip(initial[0], initial[1]):
    np.testing.assert_allclose(value1, value0 + learner_1_offset, rtol=1e-6, atol=1e-6, err_msg=f"start of {key}")

  # Element ids of each fragment, as indices into the flattened parameter vector.
  manipulator, treedef = layouts[0]
  sizes = [v.size for _, v in initial[0]]
  offsets = np.cumsum([0] + sizes[:-1])
  ids = [np.arange(o, o + v.size, dtype=np.int32).reshape(v.shape) for o, (_, v) in zip(offsets, initial[0])]
  id_tree = jax.tree.unflatten(treedef, ids)
  fragment_ids = {}
  for f in range(num_fragments):
    flat = manipulator.get_flat_fragment(id_tree, f)
    fragment_ids[f] = np.concatenate([np.asarray(v).reshape(-1) for v in flat.values()])
  covered = np.sort(np.concatenate(list(fragment_ids.values())))
  np.testing.assert_array_equal(covered, np.arange(sum(sizes)), err_msg="The fragments must partition the params.")

  lr, momentum = np.float32(configs[0].diloco_outer_lr), np.float32(configs[0].diloco_outer_momentum)
  theta = {i: np.concatenate([v.reshape(-1).astype(np.float32) for _, v in initial[i]]) for i in range(2)}
  outer = {f: theta[0][i].copy() for f, i in fragment_ids.items()}
  trace = {f: np.zeros_like(o) for f, o in outer.items()}
  synced, applies = {}, 0
  for completed in range(1, steps + 1):
    for i in range(2):
      theta[i] = theta[i] * np.float32(_DECAY) + np.float32(_shift(i))
    if completed % steps_between_syncs == 0:
      f = (completed % period) // steps_between_syncs
      mean = (theta[0][fragment_ids[f]] + theta[1][fragment_ids[f]]) / np.float32(2)
      pseudo_grad = outer[f] - mean
      trace[f] = momentum * trace[f] + pseudo_grad
      outer[f] = outer[f] - lr * (pseudo_grad + momentum * trace[f])
      synced[completed] = (f, outer[f].copy())
    if completed - tau > 0 and (completed - tau) % steps_between_syncs == 0:
      f, value = synced[completed - tau]
      for i in range(2):
        current = theta[i][fragment_ids[f]]
        theta[i][fragment_ids[f]] = np.float32(alpha) * current + np.float32(1 - alpha) * value
      applies += 1
  test.assertGreaterEqual(applies, 3)

  for i in range(2):
    test.assertEqual([k for k, _ in final[i]], keys)
    got = np.concatenate([v.reshape(-1).astype(np.float32) for _, v in final[i]])
    np.testing.assert_allclose(got, theta[i], rtol=1e-5, atol=1e-5, err_msg=f"learner {i}")


class OracleTest(parameterized.TestCase):
  """Checks what threaded DiLoCo computes against a host-side reference of streaming DiLoCo.

  The real train step runs, but its parameter update is replaced by `params * _DECAY + _shift(learner)`, which is
  distinct per learner and easy to reproduce on the host. Everything else (when fragments are extracted, the outer
  state's seed, the outer step, routing, when and how synced fragments are applied) is the threaded trainer's own.
  """

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:  # Two learners of >= 2 devices each (CI runs on 4 CPU devices).
      self.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    self.output_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.output_dir, ignore_errors=True)

  @parameterized.named_parameters(
      ("overlap_1_replicated_outer_step", 1, 0.0, True, False, (), 0.0),
      ("overlap_0_alpha_outer_step_on_learner_0", 0, 0.5, False, False, (), 0.0),
      ("overlap_2_alpha_bucketized", 2, 0.25, True, True, (), 0.0),
      (
          "zero1",
          1,
          0.0,
          True,
          False,
          ("shard_optimizer_over_data=true", "ici_fsdp_parallelism=1", "ici_data_parallelism=-1"),
          0.0,
      ),
      # The outer state starts from learner 0's parameters, as SPMD DiLoCo broadcasts one copy.
      ("learners_start_apart", 1, 0.0, True, False, (), 0.05),
  )
  def test_matches_host_reference(self, tau, alpha, replicate, bucketize, extra, learner_1_offset):
    steps, num_fragments, steps_between_syncs = 8, 3, 2  # Period 6: fragment 1 syncs at steps 2 and 8.
    run = _run_with_replaced_update(
        self.output_dir,
        (
            f"steps={steps}",
            f"num_diloco_fragments={num_fragments}",
            f"diloco_sync_period={num_fragments * steps_between_syncs}",
            f"num_communication_overlapping_steps={tau}",
            f"communication_overlapping_alpha={alpha}",
            f"threaded_diloco_replicate_outer_step={str(replicate).lower()}",
            f"diloco_bucketize_non_scanned={str(bucketize).lower()}",
            *extra,
        ),
        learner_1_offset=learner_1_offset,
    )
    _assert_matches_streaming_reference(
        self,
        run,
        steps=steps,
        num_fragments=num_fragments,
        steps_between_syncs=steps_between_syncs,
        tau=tau,
        alpha=alpha,
        learner_1_offset=learner_1_offset,
    )


if __name__ == "__main__":
  unittest.main()
