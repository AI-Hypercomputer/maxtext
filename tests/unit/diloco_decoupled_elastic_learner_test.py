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

"""Unit tests for the Decoupled DiLoCo slice-down classification and thread-local elasticity of a learner."""

import threading
import time
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
import jax.numpy as jnp
import numpy as np
from pathwaysutils.elastic import elastic as pw_elastic
from pathwaysutils.elastic import manager as pw_manager

from maxtext.input_pipeline import multihost_dataloading
from maxtext.trainers.diloco.decoupled import elastic_learner
from maxtext.trainers.diloco.decoupled.elastic_learner import LearnerElasticManager, RecoveryTimeoutError
from maxtext.trainers.diloco.decoupled.mailbox import MailboxAborted
from maxtext.utils import elastic_utils

_NUM_DEVICES = 4
_EXPLICIT = (AxisType.Explicit, AxisType.Explicit)
_REAL_GET_ACTIVE_SLICE_INDICES = pw_elastic.get_active_slice_indices


def _slice_down(message="DATA_LOSS: slice 3 went down"):
  return jax.errors.JaxRuntimeError(message)


def _raised_while_handling_slice_down(error):
  """`error` raised (without `from`) in an `except` clause that caught a slice-down."""
  try:
    raise _slice_down()
  except jax.errors.JaxRuntimeError as slice_down:
    error.__context__ = slice_down  # What `raise error` in this clause sets.
  return error


class IsRecoverableSliceDownErrorTest(parameterized.TestCase):

  def test_slice_down_error_is_recoverable(self):
    self.assertTrue(elastic_learner.is_recoverable_slice_down_error(_slice_down()))

  @parameterized.named_parameters(
      ("value_error", ValueError("DATA_LOSS in a message is not enough")),
      ("other_runtime_error", jax.errors.JaxRuntimeError("INVALID_ARGUMENT: shapes do not match")),
      ("keyboard_interrupt", KeyboardInterrupt()),
  )
  def test_fatal_errors_are_not_recoverable(self, error):
    self.assertFalse(elastic_learner.is_recoverable_slice_down_error(error))

  @parameterized.named_parameters(
      ("keyboard_interrupt", KeyboardInterrupt(), False),
      ("system_exit", SystemExit(1), False),
      ("recovery_timeout", RecoveryTimeoutError("Learner 0 has 1 healthy slices"), False),
      # Any other error raised without `from` counts as raised from the slice-down, as for `elastic_retry`.
      ("plain_timeout", TimeoutError("e.g. a checkpoint wait"), True),
  )
  def test_errors_raised_while_handling_a_slice_down(self, error, recoverable):
    raised = _raised_while_handling_slice_down(error)
    self.assertIsInstance(raised.__context__, jax.errors.JaxRuntimeError)
    self.assertEqual(elastic_learner.is_recoverable_slice_down_error(raised), recoverable)

  def test_slice_down_deep_in_the_chain_is_recoverable(self):
    # A ValueError from (cause) a RuntimeError raised while handling (context) a TypeError from the slice-down.
    error = ValueError("wrapped")
    error.__cause__ = RuntimeError("load failed")
    error.__cause__.__context__ = TypeError("while handling")
    error.__cause__.__context__.__cause__ = _slice_down()
    self.assertTrue(elastic_learner.is_recoverable_slice_down_error(error))

  def test_slice_down_hidden_with_from_none_is_recoverable(self):
    with self.assertRaises(RuntimeError) as raised:
      try:
        raise _slice_down()
      except jax.errors.JaxRuntimeError:
        raise RuntimeError("save failed") from None
    self.assertTrue(raised.exception.__suppress_context__)
    self.assertTrue(elastic_learner.is_recoverable_slice_down_error(raised.exception))

  @parameterized.named_parameters(("slice_down_cause", True), ("slice_down_context_only", False))
  def test_context_is_followed_only_without_a_cause(self, slice_down_is_cause):
    # `raise ValueError(...) from TypeError(...)` while handling a slice-down: raised from the TypeError, not from it.
    error = ValueError("both links set")
    error.__cause__ = _slice_down() if slice_down_is_cause else TypeError("the explicit cause")
    error.__context__ = TypeError("being handled") if slice_down_is_cause else _slice_down()
    self.assertEqual(elastic_learner.is_recoverable_slice_down_error(error), slice_down_is_cause)

  @parameterized.named_parameters(("without_slice_down", False), ("with_slice_down", True))
  def test_cyclic_chain_terminates(self, with_slice_down):
    a, b, c = ValueError("a"), RuntimeError("b"), _slice_down() if with_slice_down else KeyError("c")
    a.__cause__, b.__context__, c.__cause__ = b, c, a
    self.assertEqual(elastic_learner.is_recoverable_slice_down_error(a), with_slice_down)

  @parameterized.named_parameters(("direct", 1), ("wrapped", 2))
  def test_abort_of_the_run_is_never_recoverable(self, depth):
    aborted = MailboxAborted("the run stopped")
    aborted.__cause__ = RuntimeError("syncer failed")
    aborted.__cause__.__cause__ = _slice_down()
    error = aborted
    if depth == 2:
      error = RuntimeError("prefetch failed")
      error.__context__ = aborted
    self.assertFalse(elastic_learner.is_recoverable_slice_down_error(error))

  def test_the_pathways_primitive_decides(self):
    with mock.patch.object(pw_elastic, "is_error_due_to_slice_down", return_value=True) as fake:
      self.assertTrue(elastic_learner.is_recoverable_slice_down_error(jax.errors.JaxRuntimeError("CUSTOM")))
      fake.assert_called_once()
      # Only JaxRuntimeErrors are asked about.
      self.assertFalse(elastic_learner.is_recoverable_slice_down_error(RuntimeError("CUSTOM")))
    with mock.patch.object(pw_elastic, "is_error_due_to_slice_down", return_value=False):
      self.assertFalse(elastic_learner.is_recoverable_slice_down_error(_slice_down()))


class _FakeSlices:
  """Stands in for the pathwaysutils health check: every slice not in `down` is healthy; records each check."""

  def __init__(self, max_checks=1000):
    self.down: set[int] = set()
    self.probed: list[frozenset[int]] = []
    self._max_checks = max_checks
    self._lock = threading.Lock()

  def get_active_slice_indices(self, slice_to_devices, checker=None):
    del checker
    with self._lock:
      self.probed.append(frozenset(slice_to_devices))
      if len(self.probed) > self._max_checks:  # Fails a wait that never stops instead of hanging the test.
        raise AssertionError(f"More than {self._max_checks} health checks.")
      return frozenset(s for s in slice_to_devices if s not in self.down)


class LearnerElasticManagerTest(parameterized.TestCase):

  def setUp(self):
    """Two learners on Explicit-axis meshes, with a fake health check of their slices."""
    super().setUp()
    if jax.device_count() < _NUM_DEVICES:
      self.skipTest(f"Needs {_NUM_DEVICES} devices (XLA_FLAGS=--xla_force_host_platform_device_count={_NUM_DEVICES}).")
    d = jax.devices()
    # Two learners of two one-device slices each, laid out along "data" ("fsdp" stays size 1). Their first devices
    # differ from JAX's default device d[0], so a default device leaking out of a learner's scope is visible.
    self.meshes = [
        Mesh(np.asarray(devices).reshape(2, 1), ("data", "fsdp"), axis_types=_EXPLICIT)
        for devices in ([d[1], d[0]], [d[3], d[2]])
    ]
    self.slices = [{10: [d[1]], 11: [d[0]]}, {20: [d[3]], 21: [d[2]]}]
    self.fake = _FakeSlices()
    self.enter_context(mock.patch.object(pw_elastic, "get_active_slice_indices", self.fake.get_active_slice_indices))

  def _manager(self, learner_id, allowed=(1, 2), **kwargs):
    kwargs = {"max_recoveries": 2, "poll_interval_seconds": 0.0, **kwargs}
    return LearnerElasticManager(
        learner_id, self.meshes[learner_id], self.slices[learner_id], "data", allowed_slice_counts=allowed, **kwargs
    )

  def _wait(self, manager, **kwargs):
    return manager.wait_for_slices(timeout=None, raise_if_aborted=lambda: None, **kwargs)

  def test_downsize_then_upsize_rebuilds_mesh_and_token_fraction(self):
    manager, d = self._manager(0), jax.devices()
    self.assertEqual(manager.token_fraction, 1.0)
    self.assertIs(manager.mesh, self.meshes[0])

    self.fake.down = {11}
    self.assertEqual(self._wait(manager), {10})
    self.assertEqual(manager.active_slices, {10})
    self.assertEqual(manager.token_fraction, 0.5)
    self.assertEqual(dict(manager.mesh.shape), {"data": 1, "fsdp": 1})  # Only the slice axis shrinks.
    self.assertEqual(manager.mesh.devices.tolist(), [[d[1]]])
    self.assertEqual(manager.mesh.axis_types, _EXPLICIT)
    self.assertEqual(manager.default_device, d[1])

    self.assertEqual(manager.probe_inactive_slices(), frozenset())
    self.assertEqual(self.fake.probed[-1], {11})  # Only the inactive slice is checked.

    self.fake.down = set()
    self.assertEqual(manager.probe_inactive_slices(), {11})
    self.assertEqual(manager.token_fraction, 0.5)  # Probing does not resize.
    self.assertEqual(self._wait(manager), {10, 11})
    self.assertEqual(manager.token_fraction, 1.0)
    self.assertEqual(manager.mesh.devices.tolist(), self.meshes[0].devices.tolist())
    self.assertEqual(manager.probe_inactive_slices(), frozenset())

  def test_downsize_keeps_the_healthy_slice_whichever_it_is(self):
    manager, d = self._manager(1), jax.devices()
    self.fake.down = {20}
    self._wait(manager)
    self.assertEqual(manager.mesh.devices.tolist(), [[d[2]]])
    self.assertEqual(self.fake.probed, [{20, 21}])  # Only this learner's slices.

  def test_keeps_the_largest_allowed_count_of_healthy_slices(self):
    d = jax.devices()
    full = Mesh(np.asarray(d).reshape(4, 1), ("data", "fsdp"), axis_types=_EXPLICIT)
    slices = {10 + i: [d[i]] for i in range(4)}
    # Two slices of four keep the full batch and an (8, ...) state sharded over "data" divisible; three would not.
    manager = LearnerElasticManager(
        0, full, slices, "data", allowed_slice_counts=(1, 2, 4), max_recoveries=0, poll_interval_seconds=0.0
    )
    state = jax.device_put(jnp.arange(32.0).reshape(8, 4), NamedSharding(full, P("data")))

    self.fake.down = {12}  # 3 healthy: train on 2, the first in mesh order.
    self.assertEqual(self._wait(manager), {10, 11})
    self.assertEqual((manager.mesh.devices.tolist(), manager.token_fraction), ([[d[0]], [d[1]]], 0.5))
    moved = jax.device_put(state, elastic_learner.shardings_on_mesh(state, manager.mesh))
    np.testing.assert_array_equal(np.asarray(moved), np.asarray(state))

    self.fake.down = {10, 11}
    self.assertEqual(self._wait(manager), {12, 13})
    self.fake.down = {13}  # 3 healthy again: keep 12, which holds the state, then 10 first in mesh order.
    self.assertEqual(self._wait(manager), {10, 12})
    self.assertEqual(manager.mesh.devices.tolist(), [[d[0]], [d[2]]])

    self.fake.down = set()
    self.assertEqual(self._wait(manager), {10, 11, 12, 13})
    self.assertEqual(manager.token_fraction, 1.0)

  def test_token_fraction_counts_the_kept_share_of_the_slice_axis(self):
    d = jax.devices()
    full = Mesh(np.asarray(d).reshape(4, 1), ("data", "fsdp"), axis_types=_EXPLICIT)
    slices = {10: [d[0], d[1]], 11: [d[2]], 12: [d[3]]}  # Slice 10 holds two indices of "data".
    manager = LearnerElasticManager(
        0, full, slices, "data", allowed_slice_counts=(1, 2, 3), max_recoveries=0, poll_interval_seconds=0.0
    )
    self.fake.down = {10}
    self.assertEqual(self._wait(manager), {11, 12})
    self.assertEqual(manager.token_fraction, 0.5)  # 2 of 4 indices, though 2 of 3 slices.

  def test_a_wait_for_given_slice_counts_overrides_the_allowed_ones(self):
    now = [0.0]
    manager = self._manager(0, clock_fn=lambda: now[0])  # It may train on 1 or 2 slices.
    self.fake.down = {11}
    with self.assertRaisesRegex(RecoveryTimeoutError, "it needs 2"):  # E.g. to set up on all of them.
      manager.wait_for_slices(timeout=0.0, raise_if_aborted=lambda: None, slice_counts=(2,))
    self.assertEqual(manager.active_slices, {10, 11})
    self.fake.down = set()
    self.assertEqual(self._wait(manager, slice_counts=(2,)), {10, 11})
    with self.assertRaisesRegex(ValueError, "slice_counts must be counts in"):
      self._wait(manager, slice_counts=(3,))

  def test_wait_times_out_per_injected_clock(self):
    now = [0.0]

    def probe(slice_to_devices, checker=None):
      now[0] += 5.0  # Each health check takes 5 s of the fake clock.
      return self.fake.get_active_slice_indices(slice_to_devices, checker)

    manager = self._manager(0, allowed=(2,), clock_fn=lambda: now[0])
    self.fake.down = {11}
    with mock.patch.object(pw_elastic, "get_active_slice_indices", probe):
      with self.assertRaisesRegex(
          RecoveryTimeoutError, r"Learner 0 has 1 healthy slices \[10\] after 12.0 s; it needs 2"
      ):
        manager.wait_for_slices(timeout=12.0, raise_if_aborted=lambda: None)
    self.assertLen(self.fake.probed, 3)  # At 5, 10 and 15 s.
    self.assertEqual(manager.active_slices, {10, 11})  # A failed wait changes nothing.

  def test_wait_checks_for_an_abort_before_every_health_check(self):
    self.fake = _FakeSlices(max_checks=5)
    manager = self._manager(0, allowed=(2,))
    self.fake.down = {11}
    checks = []

    def raise_if_aborted():
      checks.append(None)
      if len(checks) > 2:
        raise MailboxAborted("stopped")

    with mock.patch.object(pw_elastic, "get_active_slice_indices", self.fake.get_active_slice_indices):
      with self.assertRaises(MailboxAborted):
        manager.wait_for_slices(timeout=None, raise_if_aborted=raise_if_aborted)
    self.assertLen(self.fake.probed, 2)

  def test_an_abort_ends_the_wait_between_health_checks(self):
    manager = self._manager(0, allowed=(2,), poll_interval_seconds=10.0)
    self.fake.down = {11}
    aborted = threading.Event()
    threading.Timer(0.2, aborted.set).start()

    def raise_if_aborted():
      if aborted.is_set():
        raise MailboxAborted("stopped")

    start = time.monotonic()
    with self.assertRaises(MailboxAborted):
      manager.wait_for_slices(timeout=None, raise_if_aborted=raise_if_aborted)
    self.assertLess(time.monotonic() - start, 2.0)  # Not the 10 s poll interval.
    self.assertLen(self.fake.probed, 1)

  def test_real_health_check_runs_on_the_learners_devices_only(self):
    probed = []

    def spy(slice_to_devices, checker=None):
      probed.append(dict(slice_to_devices))
      return _REAL_GET_ACTIVE_SLICE_INDICES(slice_to_devices, checker)

    manager = self._manager(1, allowed=(2,))
    with mock.patch.object(pw_elastic, "get_active_slice_indices", spy):
      self.assertEqual(manager.wait_for_slices(timeout=60.0, raise_if_aborted=lambda: None), {20, 21})
    d = jax.devices()
    self.assertEqual(probed, [{20: [d[3]], 21: [d[2]]}])

  def test_admits_recoverable_errors_up_to_the_limit(self):
    manager = self._manager(0, max_recoveries=2)
    self.assertFalse(manager.admit_recovery(ValueError("a bug")))  # Never admitted, and not counted.
    self.assertTrue(manager.admit_recovery(_slice_down()))
    self.assertTrue(manager.admit_recovery(_slice_down()))
    self.assertFalse(manager.admit_recovery(_slice_down()))  # A third slice-down stops the run.
    self.assertFalse(self._manager(1, max_recoveries=0).admit_recovery(_slice_down()))

  def test_two_learners_on_two_threads_have_no_process_wide_side_effects(self):
    d = jax.devices()
    spies = {
        "stop_trace": self.enter_context(mock.patch.object(jax.profiler, "stop_trace")),
        "cleanup_iterators": self.enter_context(mock.patch.object(elastic_utils, "cleanup_iterators")),
        "cleanup_all_iterators": self.enter_context(mock.patch.object(multihost_dataloading, "cleanup_all_iterators")),
        "manager_retry": self.enter_context(mock.patch.object(pw_manager.Manager, "elastic_retry")),
    }
    config_update = self.enter_context(mock.patch.object(jax.config, "update", wraps=jax.config.update))
    managers = [self._manager(0), self._manager(1)]
    in_scope, checked = threading.Barrier(3), threading.Barrier(3)
    seen = {}

    def run(learner_id):
      manager = managers[learner_id]
      with manager.device_scope():
        seen[(learner_id, "scope")] = jnp.zeros(()).devices()
        in_scope.wait(timeout=30)
        checked.wait(timeout=30)
        if learner_id == 0:
          self.fake.down = {10}  # The slice of learner 0's default device.
          self._wait(manager)
        seen[(learner_id, "fraction")] = manager.token_fraction
      with manager.device_scope():  # A new scope follows the resized mesh.
        seen[(learner_id, "new_scope")] = jnp.zeros(()).devices()

    threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for t in threads:
      t.start()
    in_scope.wait(timeout=30)
    # While both learners are in their scopes, this thread still sees JAX's process-wide default.
    seen["main"] = (jax.config.jax_default_device, jnp.zeros(()).devices())
    checked.wait(timeout=30)
    for t in threads:
      t.join(timeout=60)
    self.assertEqual(seen[(0, "scope")], {d[1]})
    self.assertEqual(seen[(1, "scope")], {d[3]})
    self.assertEqual(seen["main"], (None, {d[0]}))
    self.assertEqual(seen[(0, "fraction")], 0.5)
    self.assertEqual(seen[(1, "fraction")], 1.0)  # Learner 0's resize leaves learner 1 alone.
    self.assertEqual(seen[(0, "new_scope")], {d[0]})
    self.assertEqual(seen[(1, "new_scope")], {d[3]})
    self.assertIsNone(jax.config.jax_default_device)
    for name, spy in spies.items():
      self.assertFalse(spy.called, name)
    self.assertNotIn("jax_default_device", [c.args[0] for c in config_update.call_args_list])

  @parameterized.named_parameters(
      ("unknown_axis", {"slice_axis": "stage"}, "not an axis"),
      ("allowed_count_too_high", {"allowed_slice_counts": (1, 3)}, r"counts in \[1, 2\]"),
      ("allowed_count_zero", {"allowed_slice_counts": (0, 2)}, r"counts in \[1, 2\]"),
      ("no_allowed_count", {"allowed_slice_counts": ()}, r"counts in \[1, 2\]"),
      ("negative_max_recoveries", {"max_recoveries": -1}, "max_recoveries must be >= 0"),
      ("device_in_two_slices", {"slices": lambda d: {10: [d[1]], 11: [d[1], d[0]]}}, "is in slices 10 and 11"),
      ("slice_without_devices", {"slices": lambda d: {10: [d[1]], 11: [d[0]], 12: []}}, "Slice 12 of learner 0 has no"),
      (
          "missing_device",
          {"slices": lambda d: {10: [d[1]]}, "allowed_slice_counts": (1,)},
          "exactly learner 0's mesh devices",
      ),
      ("index_spans_slices", {"slice_axis": "fsdp"}, r"Index 0 of axis 'fsdp' spans slices \[10, 11\]"),
  )
  def test_rejects_inconsistent_arguments(self, overrides, regex):
    overrides = dict(overrides)
    slices = overrides.pop("slices", lambda d: self.slices[0])(jax.devices())
    kwargs = {"slice_axis": "data", "allowed_slice_counts": (1, 2), "max_recoveries": 1, **overrides}
    with self.assertRaisesRegex(ValueError, regex):
      LearnerElasticManager(0, self.meshes[0], slices, poll_interval_seconds=0.0, **kwargs)


class ShardingsOnMeshTest(absltest.TestCase):

  def test_keeps_specs_and_memory_kinds_on_the_new_mesh(self):
    if jax.device_count() < 3:
      self.skipTest("Needs 3 devices.")
    d = jax.devices()
    source, target = Mesh(np.asarray(d[:2]), ("data",)), Mesh(np.asarray(d[2:3]), ("data",))
    tree = {
        "array": jax.device_put(jnp.zeros((4,)), NamedSharding(source, P("data"))),
        "sharding": NamedSharding(source, P(None, "data"), memory_kind="pinned_host"),
    }
    out = elastic_learner.shardings_on_mesh(tree, target)
    self.assertEqual(out["array"], NamedSharding(target, P("data"), memory_kind="device"))
    self.assertEqual(out["sharding"], NamedSharding(target, P(None, "data"), memory_kind="pinned_host"))

  def test_rejects_other_shardings(self):
    with self.assertRaisesRegex(ValueError, "Only NamedShardings"):
      elastic_learner.shardings_on_mesh([jax.device_put(jnp.zeros(()), jax.devices()[0])], jax.make_mesh((1,), ("a",)))


if __name__ == "__main__":
  absltest.main()
