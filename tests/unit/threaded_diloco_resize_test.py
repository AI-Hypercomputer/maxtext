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

"""Unit tests for the elastic resize of a threaded DiLoCo learner: its wire layout, downsize and upsize."""

import types

from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.decoupled.deferred_message import HostSnapshotStore
from maxtext.trainers.diloco.decoupled.mailbox import InterThreadChannel
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.diloco.utils.fragmenter import FragmentedTreeManipulator

_FRAGMENTS = 3
_CONFIG = types.SimpleNamespace(
    num_decoder_layers=4,
    num_diloco_fragments=_FRAGMENTS,
    use_sequential_layers=False,
    param_scan_axis=0,
    diloco_bucketize_non_scanned=True,
)
# Entry -> (shape, spec). A learner's two slices lie along "data", over which some entries are sharded too; a downsize
# keeps one of them.
_LEAVES = {
    # Inner dimensions over two axes: a block-major order that no transposition of two runs gives.
    ("decoder", "layers", "kernel"): ((4, 8, 4), P(None, "fsdp", "data")),
    ("decoder", "layers", "bias"): ((4, 8), P(None, ("data", "fsdp"))),
    # Its fragments' 2 layers do not split 4 ways: a global (row-major) reshape on the full mesh only.
    ("decoder", "layers", "scale"): ((4, 8), P(("data", "fsdp"), None)),
    ("token_embedder", "embedding"): ((11, 8), P(None, ("data", "fsdp"))),  # Bucketized over the layer fragments.
    ("logits", "kernel"): ((8, 4), P(("data", "fsdp"), None)),  # The leading dimension: the same order on every mesh.
}


def _skip_unless_four_devices(test):
  if jax.device_count() < 4:
    test.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")


def _params(mesh, offset=0.0):
  """The test tree on `mesh`, every element distinct."""
  params = {}
  for path, (shape, spec) in _LEAVES.items():
    value = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape) + offset
    node = params
    for name in path[:-1]:
      node = node.setdefault(name, {})
    node[path[-1]] = jax.device_put(value, NamedSharding(mesh, spec))
  return params


def _host(fragment):
  return {key: np.array(value) for key, value in fragment.items()}


def _host_leaves(tree):
  return [np.array(leaf) for leaf in jax.tree.leaves(tree)]


class WireLayoutTest(parameterized.TestCase):
  """A learner on half of its slices keeps the full-size 1-D order of its fragments on the wire."""

  def setUp(self):
    """Transfers of the test tree on a learner's full mesh (two slices of two devices) and on its second slice."""
    super().setUp()
    _skip_unless_four_devices(self)
    devices = np.array(jax.devices()[:4])
    self.full_mesh = Mesh(devices.reshape(2, 2), ("data", "fsdp"))
    self.small_mesh = Mesh(devices[2:].reshape(1, 2), ("data", "fsdp"))
    full_params = _params(self.full_mesh)
    self.manipulator = FragmentedTreeManipulator.create(full_params, _CONFIG)
    self.full = fragment_transfer.FragmentTransfer(self.manipulator, full_params)
    self.small = fragment_transfer.FragmentTransfer(self.manipulator, _params(self.small_mesh))
    self.resized = self._resized()

  def _resized(self, alpha=0.0):
    return fragment_transfer.FragmentTransfer(
        self.manipulator, _params(self.small_mesh), alpha=alpha, wire=self.full.wire_layout
    )

  def test_a_downsized_learners_fragments_have_the_full_size_order_bit_for_bit(self):
    own_order_differs = False
    for f in range(_FRAGMENTS):
      expected = self.full.extract(_params(self.full_mesh), f)
      got = self.resized.extract(_params(self.small_mesh), f)
      self.assertEqual(sorted(got), sorted(expected))
      for key, value in got.items():
        self.assertEqual(value.sharding.mesh, self.small_mesh)
        self.assertEqual(value.sharding.spec, expected[key].sharding.spec, key)  # The wire layout's specs.
        self.assertEqual(np.array(value).tobytes(), np.array(expected[key]).tobytes(), f"fragment {f} {key}")
      own = _host(self.small.extract(_params(self.small_mesh), f))
      own_order_differs |= any(not np.array_equal(own[k], np.array(v)) for k, v in expected.items())
    self.assertTrue(own_order_differs, "Without the wire layout the orders should differ, or the test is vacuous.")

  @parameterized.parameters(0.0, 0.25)
  def test_applying_a_full_size_update_on_a_downsized_learner_matches_a_full_size_learner(self, alpha):
    full = fragment_transfer.FragmentTransfer(self.manipulator, _params(self.full_mesh), alpha=alpha)
    resized = self._resized(alpha)
    for f in range(_FRAGMENTS):
      update = self.full.extract(_params(self.full_mesh, offset=1000.0), f)
      expected = _host_leaves(full.apply(_params(self.full_mesh), f, update))
      got = resized.apply(_params(self.small_mesh), f, fragment_transfer.move_fragment(update, self.small_mesh))
      self.assertEqual({leaf.sharding.mesh for leaf in jax.tree.leaves(got)}, {self.small_mesh})
      for x, y in zip(_host_leaves(got), expected):
        self.assertEqual(x.tobytes(), y.tobytes(), f"fragment {f}")

  def test_flat_fragments_convert_from_and_to_the_wire_order(self):
    for f in range(_FRAGMENTS):
      update = self.full.extract(_params(self.full_mesh, offset=1000.0), f)
      expected = _host(self.full.to_flat_fragment(f, update))
      flat = self.resized.to_flat_fragment(f, fragment_transfer.move_fragment(update, self.small_mesh))
      self.assertEqual({k: v.tobytes() for k, v in _host(flat).items()}, {k: v.tobytes() for k, v in expected.items()})
      back = _host(self.resized.from_flat_fragment(f, flat))
      self.assertEqual({k: v.tobytes() for k, v in back.items()}, {k: v.tobytes() for k, v in _host(update).items()})

  def test_host_snapshots_are_pulled_in_the_wire_order(self):
    params = _params(self.small_mesh)
    store = HostSnapshotStore(self.resized, params, self.small_mesh, max_snapshots=1)
    message = store.stage(0, params)
    for f in range(_FRAGMENTS):
      got = _host(message.materialize(f, self.full_mesh))
      expected = _host(self.full.extract(_params(self.full_mesh), f))
      self.assertEqual({k: v.tobytes() for k, v in got.items()}, {k: v.tobytes() for k, v in expected.items()})

  def test_only_entries_whose_order_differs_are_reordered(self):
    # pylint: disable=protected-access
    self.assertEqual(self.full._wire_orders, {0: {}, 1: {}})
    reordered = {key for orders in self.resized._wire_orders.values() for key in orders}
    self.assertIn("['decoder']['layers']['kernel']", reordered)
    self.assertNotIn("['logits']['kernel']", reordered)  # Sharded along its leading dimension.
    self.assertNotIn("['decoder']['layers']['scale']", reordered)  # Row-major in either layout.

  def test_layout_check_compares_wire_layouts(self):
    check, channel = threaded_diloco.TransferLayoutCheck(), InterThreadChannel(2)
    check.set_seed(0, self.full)
    check.wait_for_seed(1, self.resized, channel, timeout=5)
    self.assertTrue(self.resized.same_layout_as(self.full))
    with self.assertRaisesRegex(ValueError, r"Learner 1's fragment transfer layout \(mesh \{'data': 1, 'fsdp': 2\}\)"):
      check.wait_for_seed(1, self.small, channel, timeout=5)

  def test_a_wire_layout_with_other_entries_is_rejected(self):
    params = {"decoder": {"layers": {"kernel": _params(self.small_mesh)["decoder"]["layers"]["kernel"]}}}
    manipulator = FragmentedTreeManipulator.create(params, _CONFIG)
    with self.assertRaisesRegex(ValueError, "wire layout's fragment entries differ"):
      fragment_transfer.FragmentTransfer(manipulator, params, wire=self.full.wire_layout)
