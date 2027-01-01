# Copyright 2023–2027 Google LLC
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

"""Unit tests for sharding.device_put_batch (on-device batch reshard on one host)."""

import contextlib
import os
import re
import socket
import subprocess
import sys
from unittest import mock

from absl.testing import absltest
import jax
import jax.numpy as jnp
from jax.sharding import AxisType
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.utils import sharding
import numpy as np

# Every mesh below uses 4 devices. Run on CPU with XLA_FLAGS=--xla_force_host_platform_device_count=4 (the CPU
# unit-test CI sets the same flag).
_NUM_DEVICES = 4

# Collective instructions in compiled HLO text, in their plain and asynchronous (-start) forms.
_COLLECTIVE = re.compile(r"\b(all-gather|all-reduce|all-to-all|collective-permute|reduce-scatter)(?:-start)?\(")


def _skip_unless_devices(test, num_devices=_NUM_DEVICES):
  if jax.device_count() < num_devices:
    test.skipTest(f"Needs {num_devices} devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count={num_devices}).")


def _mesh(devices=None):
  devices = jax.devices()[:_NUM_DEVICES] if devices is None else devices
  return Mesh(np.array(devices).reshape(2, 2), ("fsdp", "context"))


def _host_batch():
  return {
      "inputs": np.arange(8 * 16, dtype=np.int32).reshape(8, 16),
      "images": np.arange(8 * 16 * 4, dtype=np.float32).reshape(8, 16, 4) / 7,
  }


@contextlib.contextmanager
def _no_host_copy(array):
  """Fails if any jax.Array is copied to host (`jax.Array._value`), as `jax.device_put`'s host path does.

  `jax.transfer_guard_device_to_host("disallow")` catches the same copy on TPU but not on CPU with every JAX version.
  """
  with mock.patch.object(
      type(array), "_value", new_callable=mock.PropertyMock, side_effect=AssertionError("copied to host")
  ):
    yield


class DevicePutBatchTest(absltest.TestCase):
  """Tests for sharding.device_put_batch."""

  def setUp(self):
    super().setUp()
    _skip_unless_devices(self)
    self.mesh = _mesh()
    # Batch dim split over every mesh axis, as MultiHostDataLoadIterator loads it.
    self.loaded = NamedSharding(self.mesh, P(self.mesh.axis_names))
    # Batch over fsdp and sequence over context, as the input data sharding with context parallelism.
    self.target = NamedSharding(self.mesh, P("fsdp", "context"))

  def assert_placed(self, out, host, target):
    self.assertEqual(jax.tree.structure(out), jax.tree.structure(host))
    for out_leaf, host_leaf in zip(jax.tree.leaves(out), jax.tree.leaves(host), strict=True):
      self.assertEqual(out_leaf.dtype, host_leaf.dtype)
      np.testing.assert_array_equal(np.asarray(out_leaf), host_leaf)
      self.assertTrue(out_leaf.sharding.is_equivalent_to(target, out_leaf.ndim))

  def test_device_put_would_go_through_host(self):
    x = jax.device_put(_host_batch()["inputs"], self.loaded)
    self.assertTrue(sharding._reshards_through_host(x, self.target))  # pylint: disable=protected-access
    self.assertFalse(sharding._reshards_through_host(x, self.loaded))  # pylint: disable=protected-access
    # Positive control for `_no_host_copy`: it fires on the `jax.device_put` host path that `device_put_batch`
    # replaces. If this fails, JAX no longer copies through `jax.Array._value` there, and the tests below that rely
    # on `_no_host_copy` alone no longer tell the two paths apart.
    with _no_host_copy(x), self.assertRaisesRegex(AssertionError, "copied to host"):
      jax.device_put(x, self.target)

  def test_reshards_device_batch_without_device_put(self):
    host = _host_batch()
    batch = jax.device_put(host, self.loaded)
    with (
        mock.patch.object(jax, "device_put", autospec=True, side_effect=AssertionError("device_put must not be called")),
        _no_host_copy(batch["inputs"]),
        jax.transfer_guard_device_to_host("disallow"),
    ):
      out = sharding.device_put_batch(batch, self.target)
      jax.block_until_ready(out)
    self.assert_placed(out, host, self.target)
    self.assertEqual(out["inputs"].addressable_shards[0].data.shape, (4, 8))

  def test_replicating_over_a_batch_axis_reshards_on_device(self):
    # Like tensor parallelism: the input sharding replicates the batch over a mesh axis the loader split it over.
    host = _host_batch()
    batch = jax.device_put(host, self.loaded)
    target = NamedSharding(self.mesh, P("fsdp"))
    with (
        mock.patch.object(jax, "device_put", autospec=True, side_effect=AssertionError("device_put must not be called")),
        _no_host_copy(batch["inputs"]),
    ):
      out = sharding.device_put_batch(batch, target)
      jax.block_until_ready(out)
    self.assert_placed(out, host, target)

  def test_per_key_shardings_reshard_each_leaf_on_device(self):
    # One sharding per batch key, as `jax.device_put` accepts: here the images are not split over context.
    host = _host_batch()
    batch = jax.device_put(host, self.loaded)
    targets = {"inputs": self.target, "images": NamedSharding(self.mesh, P("fsdp"))}
    with (
        mock.patch.object(jax, "device_put", autospec=True, side_effect=AssertionError("device_put must not be called")),
        _no_host_copy(batch["inputs"]),
        jax.transfer_guard_device_to_host("disallow"),
    ):
      out = sharding.device_put_batch(batch, targets)
      jax.block_until_ready(out)
    ref = jax.device_put(jax.device_put(host, self.loaded), targets)
    self.assertEqual(set(out), set(host))
    for key, value in host.items():
      np.testing.assert_array_equal(np.asarray(out[key]), value)
      self.assertTrue(out[key].sharding.is_equivalent_to(targets[key], value.ndim))
      self.assertTrue(out[key].sharding.is_equivalent_to(ref[key].sharding, value.ndim))
    self.assertEqual(out["inputs"].addressable_shards[0].data.shape, (4, 8))
    self.assertEqual(out["images"].addressable_shards[0].data.shape, (4, 16, 4))

  def test_per_key_shardings_with_a_host_leaf(self):
    host = _host_batch()
    batch = {"inputs": jax.device_put(host["inputs"], self.loaded), "images": host["images"]}
    targets = {"inputs": self.target, "images": NamedSharding(self.mesh, P("fsdp"))}
    with _no_host_copy(batch["inputs"]):
      out = sharding.device_put_batch(batch, targets)
      jax.block_until_ready(out)
    for key, value in host.items():
      np.testing.assert_array_equal(np.asarray(out[key]), value)
      self.assertTrue(out[key].sharding.is_equivalent_to(targets[key], value.ndim))

  def test_none_target_leaves_the_batch_in_place_like_device_put(self):
    # `jax.device_put(batch, None)` keeps device arrays where they are. The eval loop tests pass None.
    host = _host_batch()
    batch = jax.device_put(host, self.loaded)
    with mock.patch.object(jax, "device_put", autospec=True, wraps=jax.device_put) as dp:
      out = sharding.device_put_batch(batch, None)
    dp.assert_called_once_with(batch, None)
    self.assert_placed(out, host, self.loaded)

  def test_per_key_shardings_with_a_none_target(self):
    host = _host_batch()
    batch = jax.device_put(host, self.loaded)
    with _no_host_copy(batch["inputs"]):
      out = sharding.device_put_batch(batch, {"inputs": self.target, "images": None})
      jax.block_until_ready(out)
    np.testing.assert_array_equal(np.asarray(out["inputs"]), host["inputs"])
    self.assertTrue(out["inputs"].sharding.is_equivalent_to(self.target, 2))
    np.testing.assert_array_equal(np.asarray(out["images"]), host["images"])
    self.assertTrue(out["images"].sharding.is_equivalent_to(self.loaded, 3))

  def test_per_key_shardings_with_a_none_batch_value(self):
    # A None batch value is an empty subtree, as for `jax.device_put`: its target is unused and it stays None.
    host = _host_batch()
    batch = {"inputs": jax.device_put(host["inputs"], self.loaded), "images": None}
    targets = {"inputs": self.target, "images": NamedSharding(self.mesh, P("fsdp"))}
    with (
        mock.patch.object(jax, "device_put", autospec=True, side_effect=AssertionError("device_put must not be called")),
        _no_host_copy(batch["inputs"]),
    ):
      out = sharding.device_put_batch(batch, targets)
      jax.block_until_ready(out)
    self.assertEqual(set(out), {"inputs", "images"})
    self.assertIsNone(out["images"])
    np.testing.assert_array_equal(np.asarray(out["inputs"]), host["inputs"])
    self.assertTrue(out["inputs"].sharding.is_equivalent_to(self.target, 2))

  def test_reshards_on_a_mesh_with_explicit_axes(self):
    # `shard_mode=explicit` builds the mesh with AxisType.Explicit axes.
    mesh = Mesh(self.mesh.devices, self.mesh.axis_names, axis_types=(AxisType.Explicit,) * 2)
    loaded = NamedSharding(mesh, P(mesh.axis_names))
    target = NamedSharding(mesh, P("fsdp", "context"))
    host = _host_batch()
    for targets in (target, {"inputs": target, "images": NamedSharding(mesh, P("fsdp"))}):
      with self.subTest(per_key=isinstance(targets, dict)):
        batch = jax.device_put(host, loaded)
        with (
            mock.patch.object(
                jax, "device_put", autospec=True, side_effect=AssertionError("device_put must not be called")
            ),
            _no_host_copy(batch["inputs"]),
        ):
          out = sharding.device_put_batch(batch, targets)
          jax.block_until_ready(out)
        for key, value in host.items():
          expected = targets[key] if isinstance(targets, dict) else targets
          np.testing.assert_array_equal(np.asarray(out[key]), value)
          self.assertTrue(out[key].sharding.is_equivalent_to(expected, value.ndim))
        self.assertEqual(out["inputs"].addressable_shards[0].data.shape, (4, 8))

  def test_reshards_from_another_mesh_over_the_same_device_order(self):
    # The batch can be on another Mesh (here other axis names) that holds the same devices in the same order.
    other = Mesh(self.mesh.devices, ("data", "sequence"))
    self.assertNotEqual(other, self.mesh)
    host = _host_batch()
    batch = jax.device_put(host, NamedSharding(other, P(other.axis_names)))
    self.assertTrue(sharding._reshards_through_host(batch["inputs"], self.target))  # pylint: disable=protected-access
    with (
        mock.patch.object(jax, "device_put", autospec=True, side_effect=AssertionError("device_put must not be called")),
        _no_host_copy(batch["inputs"]),
    ):
      out = sharding.device_put_batch(batch, self.target)
      jax.block_until_ready(out)
    self.assert_placed(out, host, self.target)
    self.assertEqual(out["inputs"].addressable_shards[0].data.shape, (4, 8))

  def test_sharding_tree_that_is_not_a_prefix_of_the_batch_raises(self):
    # No silent fallback to `jax.device_put`: that would hide a return to the host path.
    batch = jax.device_put(_host_batch(), self.loaded)
    with self.assertRaisesRegex(ValueError, "prefix of `batch`"):
      sharding.device_put_batch(batch, {"inputs": self.target})

  def test_context_parallel_reshard_compiles_to_one_all_to_all(self):
    x = jax.ShapeDtypeStruct((8, 16), jnp.int32, sharding=self.loaded)
    reshard = sharding._on_device_reshard_fn((self.target,))  # pylint: disable=protected-access
    hlo = reshard.lower((x,)).compile().as_text()
    self.assertEqual(_COLLECTIVE.findall(hlo), ["all-to-all"])

  def test_replicating_reshard_compiles_to_one_collective(self):
    x = jax.ShapeDtypeStruct((8, 16), jnp.int32, sharding=self.loaded)
    reshard = sharding._on_device_reshard_fn((NamedSharding(self.mesh, P("fsdp")),))  # pylint: disable=protected-access
    hlo = reshard.lower((x,)).compile().as_text()
    self.assertEqual(_COLLECTIVE.findall(hlo), ["all-gather"])

  def test_matches_device_put(self):
    host = _host_batch()
    batch = jax.device_put(host, self.loaded)
    out = sharding.device_put_batch(batch, self.target)
    ref = jax.device_put(jax.device_put(host, self.loaded), self.target)
    for out_leaf, ref_leaf in zip(jax.tree.leaves(out), jax.tree.leaves(ref), strict=True):
      np.testing.assert_array_equal(np.asarray(out_leaf), np.asarray(ref_leaf))
      self.assertTrue(out_leaf.sharding.is_equivalent_to(ref_leaf.sharding, out_leaf.ndim))

  def test_mixed_leaves(self):
    host = _host_batch()
    host["targets"] = host["inputs"] + 1
    host["positions"] = host["inputs"] + 2
    batch = {
        "inputs": jax.device_put(host["inputs"], self.loaded),  # needs a reshard
        "images": host["images"],  # host array
        "targets": jax.device_put(host["targets"], self.target),  # already placed
        "positions": jax.device_put(host["positions"], self.loaded),  # needs a reshard
    }
    placed_ptr = batch["targets"].addressable_shards[0].data.unsafe_buffer_pointer()
    with mock.patch.object(jax, "device_put", autospec=True, wraps=jax.device_put) as dp:
      out = sharding.device_put_batch(batch, self.target)
    dp.assert_called_once()  # One call for the host array and the placed leaf.
    self.assertLen(dp.call_args.args[0], 2)
    self.assert_placed(out, host, self.target)
    self.assertEqual(out["targets"].addressable_shards[0].data.unsafe_buffer_pointer(), placed_ptr)

  def test_no_reshard_needed_is_one_device_put(self):
    host = _host_batch()
    batch = {"inputs": host["inputs"], "images": jax.device_put(host["images"], self.target)}
    with (
        mock.patch.object(jax, "device_put", autospec=True, wraps=jax.device_put) as dp,
        mock.patch.object(sharding, "_on_device_reshard_fn", side_effect=AssertionError("jit path must not be used")),
    ):
      out = sharding.device_put_batch(batch, self.target)
    dp.assert_called_once_with(batch, self.target)
    self.assert_placed(out, host, self.target)

  def test_device_put_handles_other_device_orders_and_single_device_arrays(self):
    reordered = NamedSharding(_mesh(jax.devices()[:_NUM_DEVICES][::-1]), P(("fsdp", "context")))
    x = jax.device_put(_host_batch()["inputs"], reordered)
    self.assertFalse(sharding._reshards_through_host(x, self.target))  # pylint: disable=protected-access
    y = jnp.ones((8, 16))  # Single-device array.
    self.assertFalse(sharding._reshards_through_host(y, self.target))  # pylint: disable=protected-access
    out = sharding.device_put_batch({"x": x, "y": y}, self.target)
    self.assertTrue(out["x"].sharding.is_equivalent_to(self.target, 2))
    self.assertTrue(out["y"].sharding.is_equivalent_to(self.target, 2))
    np.testing.assert_array_equal(np.asarray(out["x"]), _host_batch()["inputs"])

  def test_reshards_under_disable_jit(self):
    host = _host_batch()
    batch = jax.device_put(host, self.loaded)
    with jax.disable_jit(), _no_host_copy(batch["inputs"]), jax.transfer_guard_device_to_host("disallow"):
      out = sharding.device_put_batch(batch, self.target)
      jax.block_until_ready(out)
    self.assert_placed(out, host, self.target)
    self.assertEqual(out["inputs"].addressable_shards[0].data.shape, (4, 8))

  def test_invalid_target_is_reported_by_device_put(self):
    x = jax.device_put(np.arange(8, dtype=np.int32), NamedSharding(self.mesh, P(self.mesh.axis_names)))
    self.assertFalse(sharding._reshards_through_host(x, self.target))  # pylint: disable=protected-access
    with self.assertRaisesRegex(ValueError, "rank"):
      sharding.device_put_batch({"x": x}, self.target)  # 2-entry spec on a rank-1 array


def _run_two_process_worker():
  """Runs in each of the two JAX processes started by DevicePutBatchTwoProcessTest."""
  jax.distributed.initialize(
      coordinator_address=os.environ["COORDINATOR_ADDRESS"],
      num_processes=2,
      process_id=int(os.environ["PROCESS_ID"]),
      initialization_timeout=60,
  )
  try:
    # 4 global devices, 2 per process: fsdp spans the two processes, context stays inside one.
    mesh = Mesh(np.array(jax.devices()).reshape(2, 2), ("fsdp", "context"))
    loaded = NamedSharding(mesh, P(mesh.axis_names))
    target = NamedSharding(mesh, P("fsdp", "context"))
    host = _host_batch()
    for targets in (target, {"inputs": target, "images": NamedSharding(mesh, P("fsdp"))}):
      batch = {
          key: jax.make_array_from_callback(value.shape, loaded, lambda index, value=value: value[index])
          for key, value in host.items()
      }
      assert not any(x.is_fully_addressable for x in batch.values())
      with (
          mock.patch.object(sharding, "_on_device_reshard_fn", side_effect=AssertionError("jit path must not be used")),
          mock.patch.object(jax, "device_put", autospec=True, wraps=jax.device_put) as dp,
      ):
        out = sharding.device_put_batch(batch, targets)
      dp.assert_called_once_with(batch, targets)  # The call the loaders made before device_put_batch.
      jax.block_until_ready(out)
      for key, value in host.items():
        expected = targets[key] if isinstance(targets, dict) else targets
        assert out[key].sharding.is_equivalent_to(expected, value.ndim), (key, out[key].sharding)
        for shard in out[key].addressable_shards:
          np.testing.assert_array_equal(np.asarray(shard.data), value[shard.index])
    print("DEVICE_PUT_BATCH_OK", flush=True)
  finally:
    jax.distributed.shutdown()


class DevicePutBatchTwoProcessTest(absltest.TestCase):
  """device_put_batch across two real JAX CPU processes (2 devices each), as on a 2-host slice.

  A batch that spans processes is not fully addressable, so it must be placed by the same single `jax.device_put`
  call as before `device_put_batch`, not by the jitted reshard.
  """

  def test_batch_across_processes_is_placed_by_device_put(self):
    if "PROCESS_ID" in os.environ and "COORDINATOR_ADDRESS" in os.environ:
      _run_two_process_worker()
      return
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("JAX_", "TPU_", "LIBTPU_", "XML_OUTPUT_FILE", "GTEST_")) and not k.lower().endswith("_proxy")
    }
    env.update(
        {
            "JAX_PLATFORMS": "cpu",
            "JAX_CPU_COLLECTIVES_IMPLEMENTATION": "gloo",
            "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
            "PYTHONPATH": os.pathsep.join(sys.path),
        }
    )
    with socket.socket() as listener:
      listener.bind(("127.0.0.1", 0))
      env["COORDINATOR_ADDRESS"] = f"127.0.0.1:{listener.getsockname()[1]}"
    worker_cmd = [sys.executable, __file__] if sys.executable else [sys.argv[0]]
    workers = [
        subprocess.Popen(  # pylint: disable=consider-using-with
            worker_cmd,
            env={**env, "PROCESS_ID": str(process_id)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for process_id in range(2)
    ]
    try:
      outputs = [worker.communicate(timeout=300)[0] for worker in workers]
    finally:
      for worker in workers:
        if worker.poll() is None:
          worker.kill()
          worker.wait()
    for process_id, (worker, output) in enumerate(zip(workers, outputs)):
      self.assertEqual(worker.returncode, 0, f"process {process_id} failed:\n{output}")
      self.assertIn("DEVICE_PUT_BATCH_OK", output, f"process {process_id}:\n{output}")


if __name__ == "__main__":
  if "PROCESS_ID" in os.environ and "COORDINATOR_ADDRESS" in os.environ:
    absltest.main(defaultTest="DevicePutBatchTwoProcessTest")
  else:
    absltest.main()
