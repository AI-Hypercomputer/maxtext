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

"""Unit tests for the weighted outer Nesterov step of Decoupled DiLoCo."""

import re
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.configs import pyconfig
from maxtext.configs.types import OuterMergeMethod
from maxtext.trainers.diloco.decoupled import outer_step
from maxtext.trainers.diloco.decoupled.outer_step import MergePlan
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.diloco.utils.fragmenter import FragmentedTreeManipulator
from tests.utils.test_helpers import get_test_config_path

_AM = OuterMergeMethod.ARITHMETIC_MEAN
_RDA = OuterMergeMethod.RADIAL_DIRECTION_AVERAGE
_METHODS = (_AM, _RDA)
_BACKENDS = ("tuple", "stacked")
_LR, _MOMENTUM = 0.7, 0.9
# GitHub CI runs the unit tests on 4 CPU devices; the stacked layout puts one learner slot on each.
_NUM_DEVICES = 4
_K = 4
_SHAPES = {"a": (8,), "b": (4,)}
_UNIFORM = (1.0, 1.0, 1.0, 1.0)
_NON_UNIFORM = (0.7, 0.2, 0.1, 0.5)  # Sums to 1.5: the step must normalize.
_MISSING = (0.6, 0.0, 0.4, 0.0)
_ALL_GATHER = re.compile(r"\ball-gather(?:-start)?\(")
_ALL_REDUCE = re.compile(r"\ball-reduce(?:-start)?\(")  # A combined (tuple-shaped) all-reduce counts once.
# The result shape (a tuple for combined collectives) of each all-reduce in compiled HLO.
_ALL_REDUCE_RESULT = re.compile(r"=\s*(\([^)]*\)|\S+)\s+all-reduce(?:-start)?\(")


def _devices():
  return np.array(jax.devices()[:_NUM_DEVICES])


def _skip_unless_devices(test):
  if jax.device_count() < _NUM_DEVICES:
    test.skipTest(f"Needs {_NUM_DEVICES} devices (XLA_FLAGS=--xla_force_host_platform_device_count={_NUM_DEVICES}).")


def _fragment(rng, scale=1.0, shapes=None):
  shapes = _SHAPES if shapes is None else shapes
  return {key: (scale * rng.normal(size=shape)).astype(np.float32) for key, shape in shapes.items()}


def _moved(rng, fragment, scale=0.1):
  return {key: (value + scale * rng.normal(size=value.shape)).astype(np.float32) for key, value in fragment.items()}


def _zeros_like(fragment):
  return {key: np.zeros_like(value) for key, value in fragment.items()}


def _reference_step(outer, trace, learners, weights, method, arithmetic_keys=frozenset()):
  """One weighted Nesterov step in float64 NumPy, written from the definitions; only positive weights take part.

  With RDA, `arithmetic_keys` use the weighted mean and the RDA norms cover only the other keys.
  """
  active = [i for i, w in enumerate(weights) if w > 0]
  if not active:  # No learner: the step keeps its input.
    return {k: np.float64(v) for k, v in outer.items()}, {k: np.float64(v) for k, v in trace.items()}
  w = np.array([weights[i] for i in active], np.float64)
  w /= w.sum()
  deltas = [{key: np.float64(outer[key]) - np.float64(learners[i][key]) for key in outer} for i in active]
  mean_keys = list(outer) if method is _AM else [key for key in outer if key in arithmetic_keys]
  rda_keys = [key for key in outer if key not in mean_keys]
  pseudo_grad = {key: sum(w_i * delta[key] for w_i, delta in zip(w, deltas)) for key in mean_keys}
  if rda_keys:
    norms = [np.sqrt(sum(np.sum(np.square(delta[key])) for key in rda_keys)) for delta in deltas]
    mean_norm = sum(w_i * norm for w_i, norm in zip(w, norms))
    direction = {key: np.zeros(outer[key].shape) for key in rda_keys}
    for w_i, delta, norm in zip(w, deltas, norms):
      if norm > 0:
        for key in rda_keys:
          direction[key] += w_i * delta[key] / norm
    direction_norm = np.sqrt(sum(np.sum(np.square(v)) for v in direction.values()))
    for key in rda_keys:
      pseudo_grad[key] = mean_norm * direction[key] / direction_norm if direction_norm > 0 else 0 * direction[key]
  new_trace = {key: _MOMENTUM * np.float64(trace[key]) + pseudo_grad[key] for key in outer}
  new_outer = {key: np.float64(outer[key]) - _LR * (pseudo_grad[key] + _MOMENTUM * new_trace[key]) for key in outer}
  return new_outer, new_trace


def _mesh(backend):
  # Tuple: a single-slice syncer whose state and learner fragments are sharded over its 4 devices.
  # Stacked: one syncer cell (device) per learner slot along "diloco", each holding a replica of the state.
  return Mesh(_devices(), ("x",) if backend == "tuple" else ("diloco",))


def _put(fragment, sharding, dtype):
  return {key: jax.device_put(np.asarray(value, dtype), sharding) for key, value in fragment.items()}


def _put_state(backend, mesh, outer, trace, dtype=np.float32):
  sharding = NamedSharding(mesh, P("x") if backend == "tuple" else P())
  return _put(outer, sharding, dtype), _put(trace, sharding, dtype)


def _put_learners(backend, mesh, learners, dtype=np.float32):
  if backend == "tuple":
    return tuple(_put(learner, NamedSharding(mesh, P("x")), dtype) for learner in learners)
  stacked = {key: np.stack([learner[key] for learner in learners]) for key in learners[0]}
  return _put(stacked, NamedSharding(mesh, P("diloco")), dtype)


def _step(backend, outer, trace, learners, weights, plan, learning_rate=_LR):
  fn = outer_step.weighted_nesterov_outer_step if backend == "tuple" else outer_step.stacked_weighted_nesterov_outer_step
  return fn(outer, trace, learners, weights, learning_rate=learning_rate, momentum=_MOMENTUM, plan=plan)


def _to_host(fragment):
  return {key: np.asarray(value, np.float32) for key, value in fragment.items()}


def _run(backend, outer, trace, learners, weights, plan, dtype=np.float32):
  """One step from host fragments; returns the new outer state and trace as float32 host arrays."""
  mesh = _mesh(backend)
  device_outer, device_trace = _put_state(backend, mesh, outer, trace, dtype)
  new_outer, new_trace = _step(
      backend, device_outer, device_trace, _put_learners(backend, mesh, learners, dtype), weights, plan
  )
  return _to_host(new_outer), _to_host(new_trace)


def _assert_close(actual, expected, rtol=1e-5, atol=1e-6):
  for key in expected:
    np.testing.assert_allclose(actual[key], expected[key], rtol=rtol, atol=atol, err_msg=key)


def _assert_equal(actual, expected):
  for key in expected:
    np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)


def _norm(fragment):
  return np.sqrt(sum(np.sum(np.square(np.float64(v))) for v in fragment.values()))


def _all_reduced_shapes(hlo):
  """Shapes (e.g. "f32[4]") of the results of every all-reduce in compiled HLO, tuple elements included."""
  return [shape for result in _ALL_REDUCE_RESULT.findall(hlo) for shape in re.findall(r"\w+\[[\d,]*\]", result)]


class WeightedOuterStepTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    _skip_unless_devices(self)
    self.rng = np.random.default_rng(0)
    self.outer = _fragment(self.rng)
    self.trace = _fragment(self.rng, scale=0.1)
    self.learners = [_moved(self.rng, self.outer) for _ in range(_K)]

  @parameterized.product(backend=_BACKENDS, method=_METHODS, weights=[_UNIFORM, _NON_UNIFORM, _MISSING])
  def test_matches_numpy_reference(self, backend, method, weights):
    actual = _run(backend, self.outer, self.trace, self.learners, weights, MergePlan(method))
    for a, e in zip(actual, _reference_step(self.outer, self.trace, self.learners, weights, method)):
      _assert_close(a, e)

  @parameterized.product(backend=_BACKENDS, method=_METHODS)
  def test_missing_slots_contribute_nothing_whatever_they_hold(self, backend, method):
    large = {key: np.full(shape, 1e30, np.float32) for key, shape in _SHAPES.items()}
    non_finite = {"a": np.full(_SHAPES["a"], np.nan, np.float32), "b": np.full(_SHAPES["b"], np.inf, np.float32)}
    results = []
    for filler_1, filler_3 in [(self.outer, self.outer), (large, non_finite)]:
      learners = [self.learners[0], filler_1, self.learners[2], filler_3]
      results.append(_run(backend, self.outer, self.trace, learners, _MISSING, MergePlan(method)))
    # Bit for bit: the fillers never reach the arithmetic.
    for a, b in zip(*results):
      _assert_equal(a, b)
    # The same step as merging only the active learners with their weights.
    expected = _reference_step(self.outer, self.trace, [self.learners[0], self.learners[2]], (0.6, 0.4), method)
    for a, e in zip(results[1], expected):
      _assert_close(a, e)

  @parameterized.product(backend=_BACKENDS, method=_METHODS)
  def test_learners_equal_to_outer_leave_it_unchanged(self, backend, method):
    zeros = _zeros_like(self.outer)
    new_outer, new_trace = _run(backend, self.outer, zeros, [self.outer] * _K, _NON_UNIFORM, MergePlan(method))
    _assert_equal(new_outer, self.outer)
    _assert_equal(new_trace, zeros)

  @parameterized.product(backend=_BACKENDS, method=_METHODS)
  def test_all_zero_weights_leave_outer_and_trace_unchanged(self, backend, method):
    learners = list(self.learners)
    learners[1] = {key: np.full(shape, np.nan, np.float32) for key, shape in _SHAPES.items()}
    new_outer, new_trace = _run(backend, self.outer, self.trace, learners, (0.0,) * _K, MergePlan(method))
    # A no-op, bit for bit: the non-zero trace does not decay and the outer state does not move.
    _assert_equal(new_outer, self.outer)
    _assert_equal(new_trace, self.trace)

  @parameterized.product(backend=_BACKENDS, method=_METHODS)
  def test_multi_step_trajectory_matches_numpy_reference(self, backend, method):
    mesh = _mesh(backend)
    zeros = _zeros_like(self.outer)
    outer, trace = _put_state(backend, mesh, self.outer, zeros)
    ref_outer, ref_trace = self.outer, zeros
    for weights in (_UNIFORM, _NON_UNIFORM, _MISSING):
      learners = [_moved(self.rng, ref_outer) for _ in range(_K)]
      outer, trace = _step(backend, outer, trace, _put_learners(backend, mesh, learners), weights, MergePlan(method))
      ref_outer, ref_trace = _reference_step(ref_outer, ref_trace, learners, weights, method)
      _assert_close(_to_host(outer), ref_outer)
      _assert_close(_to_host(trace), ref_trace)
      ref_outer = {key: value.astype(np.float32) for key, value in ref_outer.items()}

  # XLA turns `nesterov_outer_step`'s division by a constant K into a multiplication unless K is a power of two, so
  # only then do the two paths agree bit for bit.
  @parameterized.named_parameters(("power_of_two_learners_bitwise", 4, True), ("three_learners_close", 3, False))
  def test_uniform_arithmetic_mean_matches_nesterov_outer_step(self, num_learners, bitwise):
    mesh = _mesh("tuple")
    outer, trace = _put_state("tuple", mesh, self.outer, self.trace)
    _, trace_copy = _put_state("tuple", mesh, self.outer, self.trace)
    learners = _put_learners("tuple", mesh, self.learners[:num_learners])
    expected = fragment_transfer.nesterov_outer_step(outer, trace, learners, learning_rate=_LR, momentum=_MOMENTUM)
    actual = _step("tuple", outer, trace_copy, learners, np.ones(num_learners), MergePlan(_AM))
    for a, e in zip(actual, expected):
      if bitwise:
        _assert_equal(_to_host(a), _to_host(e))
      else:
        _assert_close(_to_host(a), _to_host(e), rtol=1e-6, atol=1e-7)

  @parameterized.product(backend=_BACKENDS, method=_METHODS)
  def test_bfloat16_state_is_updated_in_float32_and_keeps_its_dtype(self, backend, method):
    def bf16(fragment):
      return {key: np.asarray(value, jnp.bfloat16).astype(np.float32) for key, value in fragment.items()}

    outer, trace, learners = bf16(self.outer), bf16(self.trace), [bf16(learner) for learner in self.learners]
    mesh = _mesh(backend)
    device_outer, device_trace = _put_state(backend, mesh, outer, trace, jnp.bfloat16)
    device_learners = _put_learners(backend, mesh, learners, jnp.bfloat16)
    new_outer, new_trace = _step(backend, device_outer, device_trace, device_learners, _NON_UNIFORM, MergePlan(method))
    for value in (*new_outer.values(), *new_trace.values()):
      self.assertEqual(value.dtype, jnp.bfloat16)
    # The float32 reference, rounded once to bfloat16, is at most one bfloat16 ulp (< 2**-7 relative) away.
    for a, e in zip((new_outer, new_trace), _reference_step(outer, trace, learners, _NON_UNIFORM, method)):
      _assert_close(_to_host(a), e, rtol=2**-7, atol=1e-6)

  @parameterized.product(backend=_BACKENDS, method=_METHODS)
  def test_new_weights_reuse_one_executable(self, backend, method):
    learning_rate = 0.123  # Not used by any other test, so this is a fresh jit.
    mesh = _mesh(backend)
    outer, trace = _put_state(backend, mesh, self.outer, self.trace)
    learners = _put_learners(backend, mesh, self.learners)
    shardings = fragment_transfer.outer_step_shardings(outer, trace)
    plan = MergePlan(method)
    for weights in (_UNIFORM, _MISSING, (0.0,) * _K):
      outer, trace = _step(backend, outer, trace, learners, weights, plan, learning_rate=learning_rate)
    body = outer_step._tuple_step if backend == "tuple" else outer_step._stacked_step  # pylint: disable=protected-access
    jitted = outer_step._jit_step(body, shardings, learning_rate, _MOMENTUM, plan)  # pylint: disable=protected-access
    self.assertEqual(jitted._cache_size(), 1)  # pylint: disable=protected-access

  @parameterized.parameters(*_BACKENDS)
  def test_weight_and_learning_rate_types_reuse_one_executable(self, backend):
    mesh = _mesh(backend)
    outer, trace = _put_state(backend, mesh, self.outer, self.trace)
    learners = _put_learners(backend, mesh, self.learners)
    learning_rate = 0.375  # Exact in float32, so all three types below hold the same value.
    calls = [
        (np.ones(_K, np.float32), learning_rate),
        (jnp.asarray(_MISSING), np.float32(learning_rate)),  # A device array, and a NumPy scalar learning rate.
        (np.array([1, 0, 2, 0]), jnp.float32(learning_rate)),  # Integer weights, and a JAX scalar learning rate.
    ]
    jit_step = outer_step._jit_step  # pylint: disable=protected-access
    with mock.patch.object(outer_step, "_jit_step", wraps=jit_step) as spy:
      for weights, lr in calls:
        outer, trace = _step(backend, outer, trace, learners, weights, MergePlan(_RDA), learning_rate=lr)
    # Every call keys the jit cache with Python floats, so all three share one jit and one executable.
    cache_key = spy.call_args_list[0].args
    for call in spy.call_args_list:
      self.assertEqual(call.args, cache_key)
      self.assertIs(type(call.args[2]), float)
      self.assertIs(type(call.args[3]), float)
    self.assertEqual(jit_step(*cache_key)._cache_size(), 1)  # pylint: disable=protected-access

  @parameterized.parameters(*_BACKENDS)
  def test_outputs_keep_input_shardings_and_only_trace_is_donated(self, backend):
    # Outer and trace have different layouts, and the learner inputs a third one; the outputs follow outer and trace.
    weights = (0.3, 0.9)
    learners_host = self.learners[:2]
    if backend == "tuple":
      mesh = Mesh(_devices(), ("x",))
      outer_sharding, trace_sharding = NamedSharding(mesh, P("x")), NamedSharding(mesh, P())
      learners = tuple(_put(learner, NamedSharding(mesh, P()), np.float32) for learner in learners_host)
    else:
      mesh = Mesh(_devices().reshape((2, 2)), ("diloco", "fsdp"))
      outer_sharding, trace_sharding = NamedSharding(mesh, P("fsdp")), NamedSharding(mesh, P())
      stacked = {key: np.stack([learner[key] for learner in learners_host]) for key in _SHAPES}
      learners = _put(stacked, NamedSharding(mesh, P("diloco", "fsdp")), np.float32)
    outer, trace = _put(self.outer, outer_sharding, np.float32), _put(self.trace, trace_sharding, np.float32)
    new_outer, new_trace = _step(backend, outer, trace, learners, weights, MergePlan(_RDA))
    for key in _SHAPES:
      self.assertEqual(new_outer[key].sharding, outer_sharding)
      self.assertEqual(new_trace[key].sharding, trace_sharding)
      self.assertTrue(trace[key].is_deleted())
      self.assertFalse(outer[key].is_deleted())
    self.assertFalse(any(v.is_deleted() for v in jax.tree.leaves(learners)))
    for a, e in zip((new_outer, new_trace), _reference_step(self.outer, self.trace, learners_host, weights, _RDA)):
      _assert_close(_to_host(a), e)

  # Between diloco cells (the WAN) the step must only all-reduce the merged shards, never all-gather the stacked
  # learner tensors. The arithmetic mean needs exactly one all-reduce, which also carries the weight total; RDA adds
  # two inside each cell (over fsdp), for the per-learner norms and the direction norm.
  @parameterized.named_parameters(("arithmetic_mean", _AM, 1), ("radial_direction_average", _RDA, 3))
  def test_stacked_merge_all_reduces_leaf_shards_across_diloco(self, method, max_all_reduces):
    # Leaf "a" has 12 entries, so its shard over fsdp=2 is f32[6]: no other array in the step has that shape.
    shapes = {"a": (12,), "b": (4,)}
    mesh = Mesh(_devices().reshape((2, 2)), ("diloco", "fsdp"))
    state_sharding = NamedSharding(mesh, P("fsdp"))
    rng = np.random.default_rng(3)
    outer = _put(_fragment(rng, shapes=shapes), state_sharding, np.float32)
    trace = _put(_fragment(rng, scale=0.1, shapes=shapes), state_sharding, np.float32)
    stacked = {key: rng.normal(size=(2,) + shape).astype(np.float32) for key, shape in shapes.items()}
    jitted = outer_step._jit_step(  # pylint: disable=protected-access
        outer_step._stacked_step,  # pylint: disable=protected-access
        fragment_transfer.outer_step_shardings(outer, trace),
        _LR,
        _MOMENTUM,
        MergePlan(method),
    )

    def hlo(learner_spec):
      learners = _put(stacked, NamedSharding(mesh, learner_spec), np.float32)
      return jitted.lower(outer, trace, learners, np.ones(2, np.float32)).compile().as_text()

    learner_axis_sharded = hlo(P("diloco", "fsdp"))
    self.assertNotRegex(learner_axis_sharded, _ALL_GATHER)
    reduced = _all_reduced_shapes(learner_axis_sharded)
    self.assertIn("f32[6]", reduced)
    # The "some learner takes part" test must reuse the reduced weight total: a boolean any() would need its own
    # all-reduce, one more round trip per step.
    self.assertNotIn("pred[]", reduced)
    self.assertLessEqual(len(_ALL_REDUCE.findall(learner_axis_sharded)), max_all_reduces)
    # Control: with every learner slot on every diloco cell, no leaf shard needs to cross cells.
    learner_axis_replicated = hlo(P(None, "fsdp"))
    self.assertNotRegex(learner_axis_replicated, _ALL_GATHER)
    self.assertNotIn("f32[6]", _all_reduced_shapes(learner_axis_replicated))

  def test_rejects_malformed_inputs(self):
    mesh = _mesh("tuple")
    outer, trace = _put_state("tuple", mesh, self.outer, self.trace)
    learners = _put_learners("tuple", mesh, self.learners)
    plan = MergePlan(_AM)
    with self.assertRaisesRegex(ValueError, "at least one learner fragment"):
      _step("tuple", outer, trace, (), np.zeros(0), plan)
    with self.assertRaisesRegex(ValueError, r"weights must have shape \(4,\)"):
      _step("tuple", outer, trace, learners, _UNIFORM[:3], plan)
    with self.assertRaisesRegex(ValueError, r"learner_fragments\[1\]\['b'\] has shape \(1,\)"):
      _step("tuple", outer, trace, (learners[0], dict(learners[1], b=jnp.zeros(1)), *learners[2:]), _UNIFORM, plan)
    with self.assertRaisesRegex(ValueError, "expected the keys of outer"):
      _step("tuple", outer, trace, ({"a": learners[0]["a"]}, *learners[1:]), _UNIFORM, plan)
    with self.assertRaisesRegex(ValueError, r"names keys \['c'\] that are not in this fragment"):
      _step("tuple", outer, trace, learners, _UNIFORM, MergePlan(_RDA, frozenset({"a", "c"})))

    mesh = _mesh("stacked")
    outer, trace = _put_state("stacked", mesh, self.outer, self.trace)
    stacked = _put_learners("stacked", mesh, self.learners)
    with self.assertRaisesRegex(ValueError, r"needs weights of shape \(K,\), K >= 1"):
      _step("stacked", outer, trace, stacked, np.zeros(0), plan)
    with self.assertRaisesRegex(ValueError, r"stacked_learners\['a'\] has shape \(4, 8\); expected \(2, 8\)"):
      _step("stacked", outer, trace, stacked, (1.0, 1.0), plan)


class RadialDirectionAverageTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    _skip_unless_devices(self)
    self.rng = np.random.default_rng(1)
    self.outer = _fragment(self.rng)
    self.zeros = _zeros_like(self.outer)

  @parameterized.parameters(*_BACKENDS)
  def test_deltas_of_equal_norm_merge_to_that_norm(self, backend):
    radius = 0.5
    learners = []
    for _ in range(_K):
      direction = _fragment(self.rng)
      scale = radius / _norm(direction)  # One norm over the whole fragment, all leaves.
      learners.append({key: (self.outer[key] - scale * direction[key]).astype(np.float32) for key in _SHAPES})
    # With a zero trace, the new trace is the merged pseudo-gradient.
    _, rda = _run(backend, self.outer, self.zeros, learners, _NON_UNIFORM, MergePlan(_RDA))
    np.testing.assert_allclose(_norm(rda), radius, rtol=1e-5)
    # Control: the arithmetic mean of nearly orthogonal deltas is shorter.
    _, mean = _run(backend, self.outer, self.zeros, learners, _NON_UNIFORM, MergePlan(_AM))
    self.assertLess(_norm(mean), 0.9 * radius)

  @parameterized.parameters(*_BACKENDS)
  def test_identical_deltas_with_uniform_weights_match_arithmetic_mean(self, backend):
    learners = [_moved(self.rng, self.outer)] * _K
    rda = _run(backend, self.outer, self.zeros, learners, _UNIFORM, MergePlan(_RDA))
    mean = _run(backend, self.outer, self.zeros, learners, _UNIFORM, MergePlan(_AM))
    for a, e in zip(rda, mean):
      _assert_close(a, e)


def _config(**overrides):
  return pyconfig.initialize([None, get_test_config_path()], skip_jax_distributed_system=True, **overrides)


class MergePlanTest(parameterized.TestCase):
  """Per-key merge plans on bucketized streaming fragments: the embedding slices stay on the arithmetic mean."""

  _EMBEDDING = "['token_embedder']['embedding']"
  _MLP = "['decoder']['layers']['mlp']"

  def setUp(self):
    super().setUp()
    _skip_unless_devices(self)
    self.rng = np.random.default_rng(2)
    # Two scanned layers on base.yml's param_scan_axis=1, and an 11-row embedding: each of the 2 layer fragments
    # carries 5 rows and fragment 0 keeps the last one.
    self.params = {
        "decoder": {"layers": {"mlp": np.zeros((3, 2, 4), np.float32)}, "final_norm": np.zeros(4, np.float32)},
        "token_embedder": {"embedding": np.zeros((11, 4), np.float32)},
    }

  def _streaming_config(self, method, embeddings_arithmetic):
    # The merge method is read only by the quorum policy's outer step (threaded DiLoCo).
    return _config(
        enable_diloco=True,
        enable_streaming_diloco=True,
        enable_threaded_diloco=True,
        diloco_policy="minimum_ready",
        diloco_endpoint_mode="pull",
        ici_diloco_parallelism=2,
        enable_checkpointing=False,
        num_diloco_fragments=3,
        diloco_bucketize_non_scanned=True,
        base_num_decoder_layers=2,
        diloco_outer_merge_method=method.value,
        diloco_outer_merge_embeddings_arithmetic=embeddings_arithmetic,
    )

  def _plan(self, config, fragment_idx):
    manipulator = FragmentedTreeManipulator.create(self.params, config)
    return outer_step.resolve_merge_plan(config, manipulator, manipulator.get_flat_fragment(self.params, fragment_idx))

  def _fragment_shapes(self, fragment_idx):
    manipulator = FragmentedTreeManipulator.create(self.params, self._streaming_config(_AM, True))
    return {key: (value.size,) for key, value in manipulator.get_flat_fragment(self.params, fragment_idx).items()}

  @parameterized.product(method=_METHODS, embeddings_arithmetic=[True, False])
  def test_resolve_merge_plan(self, method, embeddings_arithmetic):
    config = self._streaming_config(method, embeddings_arithmetic)
    rda_with_mean_embeddings = method is _RDA and embeddings_arithmetic
    # Fragment 0 holds only non-scanned keys, so it reduces to a plain arithmetic-mean plan.
    self.assertEqual(self._plan(config, 0), MergePlan(_AM if rda_with_mean_embeddings else method))
    for fragment_idx in (1, 2):
      expected_keys = frozenset({self._EMBEDDING + "#bucket"}) if rda_with_mean_embeddings else frozenset()
      self.assertEqual(self._plan(config, fragment_idx), MergePlan(method, expected_keys))

  @parameterized.product(backend=_BACKENDS, embeddings_arithmetic=[True, False])
  def test_bucketized_layer_fragment_matches_reference_with_per_group_norms(self, backend, embeddings_arithmetic):
    plan = self._plan(self._streaming_config(_RDA, embeddings_arithmetic), 1)
    shapes = self._fragment_shapes(1)
    outer, trace = _fragment(self.rng, shapes=shapes), _fragment(self.rng, scale=0.1, shapes=shapes)
    learners = [_moved(self.rng, outer) for _ in range(_K)]
    actual = _run(backend, outer, trace, learners, _NON_UNIFORM, plan)
    expected = _reference_step(outer, trace, learners, _NON_UNIFORM, _RDA, plan.arithmetic_keys)
    for a, e in zip(actual, expected):
      _assert_close(a, e)
    # Control: the two plans give different steps, so the reference check above tells them apart.
    other = _reference_step(
        outer, trace, learners, _NON_UNIFORM, _RDA, plan.arithmetic_keys ^ {self._EMBEDDING + "#bucket"}
    )
    self.assertFalse(np.allclose(expected[1][self._MLP], other[1][self._MLP], rtol=1e-3))

  @parameterized.parameters(*_BACKENDS)
  def test_fragment_zero_is_merged_by_the_arithmetic_mean_bit_for_bit(self, backend):
    shapes = self._fragment_shapes(0)
    outer, trace = _fragment(self.rng, shapes=shapes), _fragment(self.rng, scale=0.1, shapes=shapes)
    learners = [_moved(self.rng, outer) for _ in range(_K)]
    mean = _run(backend, outer, trace, learners, _NON_UNIFORM, MergePlan(_AM))
    resolved = _run(backend, outer, trace, learners, _NON_UNIFORM, self._plan(self._streaming_config(_RDA, True), 0))
    # An RDA plan whose keys are all arithmetic reduces exactly to the arithmetic mean, even without canonicalization.
    all_arithmetic = _run(backend, outer, trace, learners, _NON_UNIFORM, MergePlan(_RDA, frozenset(shapes)))
    for a, b, c in zip(mean, resolved, all_arithmetic):
      _assert_equal(b, a)
      _assert_equal(c, a)


class OuterMergeConfigTest(parameterized.TestCase):

  def test_defaults(self):
    config = _config()
    self.assertIs(config.diloco_outer_merge_method, _AM)
    self.assertTrue(config.diloco_outer_merge_embeddings_arithmetic)

  @parameterized.parameters(*_METHODS)
  def test_parses_each_merge_method_string(self, method):
    self.assertIs(_config(diloco_outer_merge_method=method.value).diloco_outer_merge_method, method)

  def test_rejects_an_unknown_merge_method(self):
    with self.assertRaisesRegex(ValueError, "diloco_outer_merge_method"):
      _config(diloco_outer_merge_method="geometric_mean")


if __name__ == "__main__":
  absltest.main()
