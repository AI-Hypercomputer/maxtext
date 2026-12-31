# Copyright 2026 Google LLC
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

"""Tests for the MPMD-vs-SPMD parity check's comparison and gating (no MPMD run, no Shardy)."""

# pylint: disable=protected-access

import dataclasses
import math
import re
import sys
import types
import unittest
from unittest import mock
import warnings

from absl import app
from absl import flags

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import AxisType
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np
import optax
import pytest

from maxtext.common.common_types import DecoderBlockType
from maxtext.experimental.mpmd.partir import config as config_lib
from maxtext.experimental.mpmd.partir import hparams as hp
from maxtext.experimental.mpmd.partir import parity
from maxtext.experimental.mpmd.partir import train_step

# One CI worker runs this file's tests back to back (pytest-xdist --dist loadgroup): a worker that enters another
# test module clears jax's caches and collects garbage (tests/conftest.py), about a second of CI time a switch.
pytestmark = pytest.mark.xdist_group(name="mpmd_partir_parity_test")

TOLERANCES = (1e-4, 1e-2, 1e-2)  # loss, param, grad: parity's flag defaults


def tree_diff(errors, norm_floor=1e-6):
  """A TreeDiff over tensors 'router' and 'dense' that differ by the given relative amounts."""
  reference = {"router": np.ones((4, 4)), "dense": np.arange(1.0, 17.0).reshape(4, 4)}
  run = {name: value * (1 + errors.get(name, 0.0)) for name, value in reference.items()}
  return parity._compare_params(run, reference, norm_floor=norm_floor)


def comparison(losses, reference, grads=None, params=None):
  return parity.Comparison(
      losses=tuple(losses),
      reference_losses=tuple(reference),
      grads=tree_diff(grads or {}),
      params=tree_diff(params or {}, norm_floor=1.0),
  )


def result(mpmd, floor=None):
  return parity.ParityResult(mpmd=mpmd, floor=floor, floor_microbatches=4 if floor else 0, num_params=2)


def cpu_devices(count):
  """The first `count` CPU devices, or a skip when there are fewer."""
  devices = jax.devices("cpu")
  if len(devices) < count:
    raise unittest.SkipTest(f"needs {count} CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count={count})")
  return devices[:count]


class GateTest(unittest.TestCase):

  def test_floor_microbatches(self):
    self.assertEqual([parity.noise_floor_microbatches(n, -1) for n in (1, 2, 4, 5, 8, 9)], [0, 1, 2, 1, 4, 3])
    self.assertEqual(parity.noise_floor_microbatches(8, 0), 0)
    self.assertEqual(parity.noise_floor_microbatches(8, 2), 2)

  def test_fixed_tolerances_without_a_floor(self):
    self.assertTrue(
        result(comparison([2.0, 1.0], [2.0, 1.00005], {"dense": 1e-3}, {"dense": 1e-3})).passed(*TOLERANCES, 4.0)
    )
    bad = result(comparison([2.0, 1.0], [2.0, 1.001], {"dense": 1e-3}, {"dense": 1e-3}))
    self.assertFalse(bad.passed(*TOLERANCES, 4.0))
    self.assertIn("bound 1.000e-04 = the tolerance", bad.report(*TOLERANCES, 4.0))

  def test_floor_widens_each_bound_and_only_its_own(self):
    """MoE on TPU: MPMD as far from the reference as the floor run is passes on the floor."""
    floor = comparison(
        [12.36, 10.985], [12.36, 10.99], {"router": 0.035, "dense": 0.005}, {"router": 0.015, "dense": 0.001}
    )
    mpmd = comparison([12.36, 10.98], [12.36, 10.99], {"router": 0.04, "dense": 0.006}, {"router": 0.017, "dense": 0.002})
    self.assertTrue(result(mpmd, floor).passed(*TOLERANCES, 4.0))
    self.assertFalse(result(mpmd).passed(*TOLERANCES, 4.0))
    self.assertIn("4 x floor", result(mpmd, floor).report(*TOLERANCES, 4.0))

  def test_grad_gate_on_its_own(self):
    """Loss and parameters sit at their floor; only the gradients exceed theirs at factor 1."""
    floor = comparison([12.36, 10.985], [12.36, 10.99], {"router": 0.035}, {"router": 0.015})
    mpmd = comparison([12.36, 10.985], [12.36, 10.99], {"router": 0.04}, {"router": 0.015})
    loss, grads, params = result(mpmd, floor).gates(*TOLERANCES, 1.0)
    self.assertEqual((loss.passed, grads.passed, params.passed), (True, False, True))
    self.assertEqual(grads.where, "['router']")
    # Parameter differences far above the parameter floor fail even when the gradient floor is wide.
    lopsided = comparison([12.36, 10.985], [12.36, 10.99], {"router": 0.04}, {"router": 0.05})
    self.assertFalse(result(lopsided, floor).passed(*TOLERANCES, 3.0))

  def test_each_tensor_against_its_own_floor(self):
    """A noisy router floor (3.5%) must not license a 12% error on another tensor (floor 0.5%)."""
    floor = comparison([1.0], [1.0], {"router": 0.035, "dense": 0.005})
    mpmd = comparison([1.0], [1.0], {"router": 0.03, "dense": 0.12})
    _, grads, _ = result(mpmd, floor).gates(*TOLERANCES, 4.0)
    self.assertFalse(grads.passed)
    self.assertEqual((grads.where, round(grads.bound, 6)), ("['dense']", 0.02))

  def test_step1_loss_against_the_floor_up_to_step1(self):
    """A chaotic late step of the floor (2e-4) must not loosen step 1 (floor 1e-6)."""
    floor = comparison([1.000001, 1.00001, 1.0002], [1.0, 1.0, 1.0])
    mpmd = parity.Comparison(
        losses=(1.0005, 1.0, 1.0), reference_losses=(1.0, 1.0, 1.0), grads=floor.grads, params=floor.params
    )
    loss, _, _ = result(mpmd, floor).gates(*TOLERANCES, 4.0)
    self.assertFalse(loss.passed)
    self.assertEqual(loss.where, "step 1")
    late = parity.Comparison(
        losses=(1.0, 1.0, 1.0005), reference_losses=(1.0, 1.0, 1.0), grads=floor.grads, params=floor.params
    )
    self.assertTrue(result(late, floor).passed(*TOLERANCES, 4.0))  # 5e-4 <= 4 x 2e-4

  def test_running_maximum_of_the_floor(self):
    """Step 2 is bounded by the floor's largest difference up to step 2, not by its own smaller one."""
    floor = comparison([1.0003, 1.00001], [1.0, 1.0])  # floor 3e-4 at step 1, 1e-5 at step 2
    mpmd = comparison([1.0, 1.001], [1.0, 1.0])  # 1e-3 at step 2 <= 4 x 3e-4
    loss, _, _ = result(mpmd, floor).gates(*TOLERANCES, 4.0)
    self.assertTrue(loss.passed)
    self.assertAlmostEqual(loss.floor, 3e-4, places=9)

  def test_losses_below_1_compared_absolutely(self):
    """A 1.3e-5 difference at a memorized loss of 0.031 once read 4.3e-4 and failed (deepseek2-16b cut to 2 layers)."""
    reference = [10.868768692, 2.304498196, 0.030810289]
    floor = comparison([10.868770600, 2.304684, 0.030811244], reference)
    mpmd = comparison([10.868772507, 2.304545879, 0.030823506], reference)
    self.assertAlmostEqual(mpmd.loss_diffs[2], 1.3217e-05, places=8)
    self.assertTrue(result(mpmd, floor).passed(*TOLERANCES, 4.0))
    report = result(mpmd, floor).report(*TOLERANCES, 4.0)  # its columns once read 'rel diff'
    self.assertIn("|MPMD - SPMD| / max(|SPMD|, 1)", report)
    self.assertNotIn("rel diff", report)
    self.assertAlmostEqual(parity.relative_difference(10.001, 10.0), 1e-4, places=12)  # relative above 1
    self.assertFalse(result(comparison([2.0, 0.5], [2.0, 0.4998])).passed(*TOLERANCES, 4.0))  # 2e-4

  def test_non_finite_values_fail_and_a_non_finite_floor_is_ignored(self):
    good = comparison([2.0, 1.0], [2.0, 1.0])
    for mpmd in (
        comparison([2.0, math.nan], [2.0, 1.0]),  # MPMD loss NaN
        comparison([2.0, 1.0], [2.0, math.inf]),  # reference loss inf
        comparison([2.0, 1.0], [2.0, 1.0], {"dense": math.nan}),  # NaN gradients
        comparison([2.0, 1.0], [2.0, 1.0], params={"router": math.inf}),
    ):
      self.assertFalse(result(mpmd, good).passed(*TOLERANCES, 4.0))
      self.assertFalse(result(mpmd).passed(*TOLERANCES, 4.0))
    diverged_floor = comparison([2.0, math.inf], [2.0, 1.0], {"dense": math.nan})
    five_percent = comparison([2.0, 1.05], [2.0, 1.0], {"dense": 0.5}, {"dense": 0.5})
    self.assertIsNone(result(five_percent, diverged_floor).usable_floor)
    self.assertFalse(result(five_percent, diverged_floor).passed(*TOLERANCES, 4.0))
    self.assertIn("ignored", result(five_percent, diverged_floor).report(*TOLERANCES, 4.0))
    self.assertEqual(tree_diff({"dense": math.nan}).rel_l2, math.inf)

  def test_a_non_finite_leaf_is_not_differenced(self):
    """inf on both sides, or -inf against inf, still went through |a - b| and its relative (two float64 temporaries
    the tensor's size), warning 'invalid value encountered'; the leaf records inf all the same."""
    reference = {"w": np.array([np.inf, 1.0])}
    with warnings.catch_warnings():
      warnings.simplefilter("error", RuntimeWarning)
      for run in (reference, {"w": np.array([-np.inf, 1.0])}):
        diff = parity._compare_params(run, reference)
        self.assertEqual((diff.rel_l2, diff.max_abs, diff.max_rel), (math.inf, math.inf, math.inf))
        self.assertEqual(
            (diff.worst_path, diff.worst_l2_path, diff.leaves[0][:2]), ("['w']", "['w']", (math.inf, "['w']"))
        )
        self.assertTrue(math.isnan(diff.leaves[0][2]))

  def test_a_failing_gate_never_ranks_below_a_passing_one(self):
    """A difference of 0 fails a negative bound, so its excess is inf, not 0: else _worst preferred a passing step
    (here 5e-5 within 4 x a floor of 1e-4) and passed() said True. The floor ran one step, so step 2 has the
    tolerance alone."""
    mpmd = comparison([2.0001, 1.0], [2.0, 1.0])  # 5e-5, then 0
    floor = comparison([2.0002], [2.0])
    loss, _, _ = result(mpmd, floor).gates(-1e-6, 1e-2, 1e-2, 4.0)
    self.assertEqual((loss.where, loss.passed, loss.excess), ("step 2", False, math.inf))
    self.assertFalse(result(mpmd, floor).passed(-1e-6, 1e-2, 1e-2, 4.0))
    self.assertEqual(parity.Gate("loss", 0.0, 0.0, None, "step 1").excess, 0.0)  # within a bound of 0, and passes

  def test_losses_and_reference_losses_pair_up(self):
    """zip would compare the first steps of runs of different lengths and drop the rest unseen."""
    with self.assertRaises(ValueError):
      _ = comparison([2.0, 1.0], [2.0]).loss_diffs

  def test_assemble_result_from_the_three_runs(self):
    """The comparison of the three runs on host trees (CheckParityTest runs check_parity itself)."""
    reference = {"router": np.ones((4, 4)), "dense": np.arange(1.0, 17.0).reshape(4, 4)}
    nudged = {name: value * 1.001 for name, value in reference.items()}
    outcome = parity.assemble_result(
        reference=([2.0, 1.0], reference, reference),
        mpmd_run=([2.0, 1.00005], nudged, nudged),
        floor=([2.0, 1.00004], reference, reference),
        floor_microbatches=4,
        notes=["a note"],
    )
    self.assertEqual((outcome.num_params, outcome.floor_microbatches, outcome.notes), (2, 4, ("a note",)))
    self.assertAlmostEqual(outcome.mpmd.grads.rel_l2, 1e-3, places=6)
    self.assertTrue(outcome.passed(*TOLERANCES, 4.0))
    self.assertIn("notes:", outcome.report(*TOLERANCES, 4.0))
    alone = parity.assemble_result(reference=([2.0], reference, reference), mpmd_run=([2.0], nudged, nudged))
    self.assertIsNone(alone.floor)

  def test_gradients_far_below_1_against_their_own_norm(self):
    """Step-1 gradient norms are far below 1 (deepseek3-tiny's router about 2e-3 on CPU): assemble_result floors the
    gradients' denominator at 1e-5, not at the parameters' 1.0, under which a 50% error on such a tensor read 3.2e-4."""
    params = {"w": np.ones((4, 4))}
    reference = {"router": np.full((64, 64), 1e-5), "tiny": np.full((4, 4), 1e-7)}  # norms 6.4e-4 and 4e-7
    off = {name: grad * 1.5 for name, grad in reference.items()}
    outcome = parity.assemble_result(reference=([2.0], reference, params), mpmd_run=([2.0], off, params))
    loss, grads, params_gate = outcome.gates(*TOLERANCES, 4.0)
    self.assertEqual((loss.passed, grads.passed, params_gate.passed), (True, False, True))
    self.assertFalse(outcome.passed(*TOLERANCES, 4.0))
    rel = {path: value for value, path, _ in outcome.mpmd.grads.leaves}
    self.assertAlmostEqual(rel["['router']"], 0.5, places=9)
    self.assertAlmostEqual(rel["['tiny']"], 2e-7 / 1e-5, places=9)  # a norm below the floor: divided by 1e-5

  def test_trees_compared_path_by_path(self):
    """Two trees with as many leaves under other paths are refused, naming the first pair that differs: zipped by
    position, their leaves would compare unrelated tensors."""
    reference = {"router": np.ones((4, 4)), "dense": np.ones((4, 4))}
    renamed = {"router": np.ones((4, 4)), "mlp": np.ones((4, 4))}
    with self.assertRaisesRegex(ValueError, r"paths differ: \['dense'\] \(MPMD\) vs \['mlp'\] \(SPMD\)"):
      parity._compare_params(reference, renamed)

  def test_notes(self):
    def config(**kw):
      return types.SimpleNamespace(
          **{
              "dtype": "bfloat16",
              "num_experts": 1,
              "num_experts_per_tok": 1,
              "matmul_precision": "default",
              "decoder_block": DecoderBlockType.DEEPSEEK,
              **kw,
          }
      )

    self.assertEqual(parity.parity_notes(config(dtype="float32"), 2), [])
    notes = parity.parity_notes(config(), 2)
    self.assertEqual(len(notes), 1)
    bf16 = notes[0]
    self.assertIn("bfloat16", bf16)
    self.assertEqual(parity.parity_notes(config(), 1), [])  # no data parallelism
    notes = parity.parity_notes(config(dtype="float32", num_experts=16, num_experts_per_tok=8), 1)
    self.assertEqual(len(notes), 1)
    moe = notes[0]
    self.assertIn("--maxtext_overrides=num_experts_per_tok=16", moe)
    self.assertEqual(parity.parity_notes(config(dtype="float32", num_experts=16, num_experts_per_tok=16), 2), [])
    # On TPU a float32 matmul at the default precision runs in bfloat16 passes.
    notes = parity.parity_notes(config(dtype="float32"), 2, platform="tpu")
    self.assertEqual(len(notes), 1)
    self.assertIn("--maxtext_overrides=matmul_precision=highest", notes[0])
    self.assertEqual(parity.parity_notes(config(dtype="float32", matmul_precision="highest"), 2, platform="tpu"), [])
    # matmul_precision reaches only the simple model's output head; its layers take JAX's default precision.
    simple = config(dtype="float32", matmul_precision="highest", decoder_block=DecoderBlockType.SIMPLE_MLP)
    notes = parity.parity_notes(simple, 2, platform="tpu")
    self.assertEqual(len(notes), 1)
    self.assertIn("add JAX_DEFAULT_MATMUL_PRECISION=highest", notes[0])
    self.assertNotIn("matmul_precision=highest and", notes[0])
    with jax.default_matmul_precision("highest"):
      self.assertEqual(parity.parity_notes(simple, 2, platform="tpu"), [])
      self.assertIn("matmul_precision=highest.", parity.parity_notes(config(dtype="float32"), 2, platform="tpu")[0])

  def test_step1_gradients_from_the_first_moment(self):
    params = {"w": np.ones((2,), np.float32)}
    tx = optax.adamw(1e-3)
    _, state = tx.update({"w": np.full((2,), 3.0, np.float32)}, tx.init(params), params)
    np.testing.assert_allclose(parity._first_moment(state)["w"], [0.3, 0.3], rtol=1e-6)
    np.testing.assert_allclose(parity._step1_gradients(state)["w"], [3.0, 3.0], rtol=1e-6)


class CheckParityTest(unittest.TestCase):

  def test_check_parity_end_to_end_on_cpu(self):
    """check_parity's whole path on CPU, with the Pathways-only MPMD compile swapped for the SPMD step.

    Both arms then run the same program, so they agree exactly; what this checks is the code around
    them (a renamed variable there once crashed every parity run after its compute).
    """
    if len(jax.devices("cpu")) < 4:
      self.skipTest("needs 4 CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    real_build = parity.runner_lib.build

    def build(hparams, *, mode, **kw):
      del mode  # the "MPMD" arm runs the SPMD step too
      return real_build(hparams, mode=train_step.ExecutionMode.SPMD, **kw)

    class Lowered:

      def __init__(self, fn):
        self.fn, self.function_named_shardings = fn, types.SimpleNamespace(input_specs=None)

      def compile(self):
        return jax.jit(self.fn)

    hparams = hp.Hparams(
        model_name="simple",
        num_layers=2,
        num_stages=2,
        emb_dim=64,
        mlp_dim=128,
        vocab_size=256,
        max_target_length=16,
        per_device_batch_size=2,
        num_microbatches=2,
        steps=2,
    )
    with (
        mock.patch.object(parity.runner_lib, "build", build),
        mock.patch.object(parity.runner_lib.Runnable, "lower", lambda runnable: Lowered(runnable.train_step)),
        mock.patch.object(parity.runner_lib, "place_on_stage_meshes", lambda inputs, specs: inputs),
    ):
      outcome = parity.check_parity(hparams, floor_microbatches=1)
    self.assertEqual(outcome.mpmd.max_rel_loss_diff, 0.0)
    self.assertEqual((outcome.floor_microbatches, len(outcome.mpmd.losses)), (1, 2))
    self.assertTrue(outcome.passed(*TOLERANCES, 4.0))
    with self.assertRaisesRegex(ValueError, "at least 1"):
      parity.check_parity(dataclasses.replace(hparams, steps=0))

  def test_the_reference_compiles_once(self):
    """Pinned to its device: DeepSeek's layers once returned step 1's state committed to another sharding, and the
    step compiled again for step 2 (3.5 min for deepseek3-tiny with mHC on TPU7x)."""
    if len(jax.devices("cpu")) < 2:
      self.skipTest("needs 2 CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=2)")
    hparams = hp.Hparams(
        model_name="deepseek3-tiny",
        num_layers=2,
        first_num_dense_layers=1,
        num_stages=2,
        emb_dim=64,
        mlp_dim=128,
        vocab_size=128,
        max_target_length=16,
        per_device_batch_size=2,
        num_microbatches=1,
    )
    runnable = parity.runner_lib.build(hparams, mode=train_step.ExecutionMode.SPMD)
    real_jit, steps = jax.jit, []

    def jit(fun, *args, **kwargs):
      jitted = real_jit(fun, *args, **kwargs)
      if fun is runnable.train_step:
        steps.append(jitted)
      return jitted

    with mock.patch.object(parity.jax, "jit", jit):
      losses, _, _ = parity._run_reference(runnable, 2)  # step 2 is the one that compiled again
    self.assertEqual(len(losses), 2)
    self.assertEqual([step._cache_size() for step in steps], [1])

  def test_a_negative_floor_is_refused_before_the_build(self):
    """-1 passed `batch % -1 == 0` and skipped the floor silently (main maps the flag's -1 to a count first)."""
    hparams = hp.Hparams(model_name="simple", num_layers=2, num_stages=2)
    with (
        mock.patch.object(parity.runner_lib, "build", side_effect=AssertionError("built")),
        self.assertRaisesRegex(ValueError, "at least 0"),
    ):
      parity.check_parity(hparams, floor_microbatches=-1)


class ParityMainTest(unittest.TestCase):

  def run_main(self, *argv):
    """parity.main on `argv` with check_parity's runs replaced by their outcome: 5e-5 off at step 2, no floor.

    Returns:
      (check_parity's call, what main raised or None, what it logged).
    """
    flag_values = flags.FlagValues()
    parity.define_flags(flag_values)
    flag_values(["parity", "--model_name=simple", "--num_layers=2", "--num_stages=2", "--num_microbatches=8", *argv])
    tree = {"dense": np.arange(1.0, 17.0).reshape(4, 4)}
    outcome = parity.assemble_result(reference=([2.0, 1.0], tree, tree), mpmd_run=([2.0, 1.00005], tree, tree))
    raised = None
    with (
        mock.patch.object(parity, "check_parity", return_value=outcome) as check,
        mock.patch.object(parity.pathwaysutils, "initialize"),
        self.assertLogs("absl", level="INFO") as logs,
    ):
      try:
        parity.main(["parity"], flag_values=flag_values)
      except SystemExit as error:
        raised = error
    return check.call_args, raised, "\n".join(logs.output)

  def test_the_flags_reach_the_check_and_its_gates(self):
    call, raised, logged = self.run_main("--steps=2")
    self.assertIsNone(raised)
    self.assertEqual((call.args[0].steps, call.kwargs["floor_microbatches"]), (2, 4))  # -1: 8 over its smallest prime
    self.assertIn("PARITY PASSED", logged)
    call, raised, logged = self.run_main("--loss_tolerance=1e-5", "--noise_floor_microbatches=0")
    self.assertEqual(call.kwargs["floor_microbatches"], 0)
    self.assertIn("PARITY FAILED", str(raised))
    self.assertIn("bound 1.000e-05 = the tolerance", logged)
    with self.assertRaises(app.UsageError):
      parity.main(["parity", "extra"], flag_values=flags.FlagValues())


class BatchSplitReferenceTest(unittest.TestCase):
  """Under --batch_split the SPMD reference runs over stage 0's devices, laid out as a stage is.

  MaxText's batch-split layer does not run on one device (``batch_split.SINGLE_DEVICE_LIMITATION``), nor on CPU (its
  Splash attention is a TPU kernel): these build the reference and run it with a stand-in for the step, or stop
  check_parity before it compiles anything.
  """

  def hparams(self, *overrides, **kw):
    """deepseek3-tiny at PP=2 with 2 devices a stage, EP=2 unless `kw` says otherwise: a dense layer, then a MoE layer.

    A stage's 8 rows in 2 microbatches leave each of its devices 2 rows, which the batch-split layer halves. `overrides`
    are further maxtext_overrides.
    """
    kw = {"fsdp": 1, "expert": 2, "batch_split": True, **kw}
    return hp.Hparams(
        model_name="deepseek3-tiny",
        num_layers=2,
        first_num_dense_layers=1,
        num_stages=2,
        emb_dim=64,
        mlp_dim=128,
        vocab_size=128,
        max_target_length=16,
        per_device_batch_size=4,
        num_microbatches=2,
        # The node-limited routing the batch-split layer computes, which deepseek3-tiny's config leaves off.
        maxtext_overrides=("n_routing_groups=4", "topk_routing_group=2", *overrides),
        **kw,
    )

  def build(self, **kw):
    """The SPMD reference of hparams(**kw), on 4 CPU devices."""
    return parity.runner_lib.build(self.hparams(**kw), devices=cpu_devices(4), mode=train_step.ExecutionMode.SPMD)

  def test_reference_model_built_on_stage_0(self):
    """runner.build builds the batch-split reference on stage 0's mesh (2 of the 4 devices), and the unsplit one on its
    first device."""
    split = self.build()
    self.assertEqual(split.graphdef.mesh, split.plan.layer_mesh)
    self.assertEqual(dict(split.graphdef.mesh.shape), {"data": 1, "fsdp": 1, "expert": 2})
    unsplit = self.build(batch_split=False)
    self.assertEqual(unsplit.graphdef.mesh.axis_names, unsplit.plan.layer_mesh.axis_names)
    self.assertEqual(list(unsplit.graphdef.mesh.devices.flat), [unsplit.plan.layer_mesh.devices.flat[0]])

  def test_reference_runs_on_stage_0(self):
    """_run_reference runs the batch-split step over stage 0's devices, its state pinned in the stage's layout.

    The stand-in returns the state replicated, as sharding constraints inside a model can leave it (DeepSeek's layers
    once returned it committed to another sharding, see test_the_reference_compiles_once): the state (its parameters
    and optimizer moments) still comes back laid out as the MPMD step takes it (runner.build's in_shardings), and the
    step compiles once. Once with stages of EP=2 (routed experts split over expert, the batch-split layer's other weights
    replicated over it and the dense layer's not) and once with stages of FSDP=2 (embedding dimensions split over fsdp).
    """
    for fsdp, expert in ((1, 2), (2, 1)):
      with self.subTest(fsdp=fsdp, expert=expert):
        self.check_reference_runs_on_stage_0(fsdp, expert)

  def check_reference_runs_on_stage_0(self, fsdp, expert):
    """test_reference_runs_on_stage_0 with stages of `fsdp` x `expert` devices."""
    runnable = self.build(fsdp=fsdp, expert=expert)
    mesh = runnable.plan.layer_mesh
    self.assertEqual(dict(mesh.shape), {"data": 1, "fsdp": fsdp, "expert": expert})

    def stand_in(state, batch):
      loss = jnp.mean(batch["inputs"].astype(jnp.float32))
      new_state = state.apply_gradients(grads=jax.tree.map(lambda param: jnp.full_like(param, loss), state.params))
      return jax.lax.with_sharding_constraint(new_state, NamedSharding(mesh, P())), loss

    real_jit, steps = jax.jit, []

    def jit(fun, *args, **kwargs):
      jitted = real_jit(fun, *args, **kwargs)
      if fun is stand_in:
        steps.append(jitted)
      return jitted

    real_step1_gradients, opt_states = parity._step1_gradients, []

    def step1_gradients(opt_state):  # step 1's optimizer state, which _run_reference does not return
      opt_states.append(opt_state)
      return real_step1_gradients(opt_state)

    with (
        mock.patch.object(parity.jax, "jit", jit),
        mock.patch.object(parity, "_step1_gradients", step1_gradients),
    ):
      losses, _, params = parity._run_reference(dataclasses.replace(runnable, train_step=stand_in), 3)
    self.assertEqual(len(losses), 3)
    self.assertEqual([step._cache_size() for step in steps], [1])
    # On stage 0's devices, in the layout of the MPMD step's in_shardings (on stage 0's abstract mesh).
    in_shardings = runnable.in_shardings[0]
    for tree, shardings in ((params, in_shardings.params), (opt_states[0], in_shardings.opt_state)):
      self.assertEqual(
          [(leaf.sharding.mesh, leaf.sharding.spec) for leaf in jax.tree.leaves(tree)],
          [(mesh, sharding.spec) for sharding in jax.tree.leaves(shardings)],
      )
    # Up to the stage's size-1 axes: the layout the batch-split layer takes (batch_split.WEIGHT_SPECS), routed experts
    # over expert x fsdp and its other weights over fsdp alone, replicated over expert; the dense layer's weights over
    # fsdp x expert, as without --batch_split.
    moe = nnx.to_pure_dict(params["layer1"])["DeepSeekMoeBlock_0"]
    dense = nnx.to_pure_dict(params["layer0"])["mlp"]
    for weight, spec in (
        (moe["MoeBlock_0"]["wi_0"], P("expert", "fsdp", None)),
        (moe["shared_experts"]["wi_0"]["kernel"], P("fsdp", None)),
        (dense["wi_0"]["kernel"], P(("fsdp", "expert"), None)),
    ):
      self.assertTrue(weight.sharding.is_equivalent_to(NamedSharding(mesh, spec), weight.ndim), weight.sharding)

  def test_explicit_reference_runs_under_stage_0s_mesh(self):
    """Under --shard_mode=explicit as well, the batch-split reference runs over stage 0's devices, its state laid out
    as the MPMD step takes it; and it traces its step under stage 0's mesh (jax.set_mesh), whose Explicit axes MaxText's
    layers resolve their shardings against. The stand-in returns the state replicated, resharded (under Explicit axes
    a sharding constraint only asserts)."""
    runnable = self.build(shard_mode="explicit")
    mesh = runnable.plan.layer_mesh
    self.assertEqual(runnable.graphdef.mesh, mesh)
    self.assertEqual(mesh.axis_types, (AxisType.Explicit,) * 3)
    traced_under = []

    def stand_in(state, batch):
      traced_under.append(jax.sharding.get_abstract_mesh())
      loss = jnp.mean(batch["inputs"].astype(jnp.float32))
      new_state = state.apply_gradients(grads=jax.tree.map(lambda param: jnp.full_like(param, loss), state.params))
      return jax.reshard(new_state, NamedSharding(mesh, P())), loss

    losses, _, params = parity._run_reference(dataclasses.replace(runnable, train_step=stand_in), 2)
    self.assertEqual(len(losses), 2)
    self.assertEqual(traced_under, [mesh.abstract_mesh])
    self.assertEqual(
        [(leaf.sharding.mesh, leaf.sharding.spec) for leaf in jax.tree.leaves(params)],
        [(mesh, sharding.spec) for sharding in jax.tree.leaves(runnable.in_shardings[0].params)],
    )

  def test_a_floor_the_layer_cannot_halve_fails_before_anything_compiles(self):
    """The batch-split layer halves each device's rows of a microbatch, the noise-floor run's too. 4 floor microbatches
    of a stage's 8 rows leave each of its 2 devices 1 row: check_parity refuses them before it compiles or runs
    anything, where the floor run would fail inside the layer after the MPMD run and the reference. With 2 floor
    microbatches it goes on to compile the MPMD step."""
    devices, compiled, ran = cpu_devices(4), [], []
    real_build = parity.runner_lib.build

    class Compiling(Exception):
      """Raised where check_parity compiles the MPMD step: the test stops there."""

    def build(hparams, *, mode, **kw):
      del mode  # an MPMD runnable needs Shardy MPMD; the SPMD one has the same plan and batch
      return real_build(hparams, devices=devices, mode=train_step.ExecutionMode.SPMD, **kw)

    def lower(runnable):
      compiled.append(runnable)
      raise Compiling()

    def run_reference(runnable, steps):
      ran.append((runnable, steps))
      raise AssertionError("check_parity ran the SPMD reference")

    hparams = self.hparams()
    with (
        mock.patch.object(parity.runner_lib, "build", build),
        mock.patch.object(parity.runner_lib.Runnable, "lower", lower),
        mock.patch.object(parity, "_run_reference", run_reference),
    ):
      with self.assertRaisesRegex(
          ValueError,
          re.escape(
              "--batch_split halves each device's rows of a microbatch, and 2 sequences over 2 devices leave 1 a device:"
              " raise --per_device_batch_size or lower --noise_floor_microbatches."
          ),
      ):
        parity.check_parity(hparams, floor_microbatches=4)
      self.assertEqual((compiled, ran), ([], []))  # neither the MPMD step nor any SPMD run, the floor's included
      with self.assertRaises(Compiling):
        parity.check_parity(hparams, floor_microbatches=2)
      self.assertEqual(len(compiled), 1)

  def test_notes_do_not_call_the_reference_unsharded(self):
    """The note on bfloat16 gradient reduce-scatters calls the batch-split reference "the reference": it is sharded
    over stage 0's devices, not unsharded."""
    for batch_split, reference in ((True, "the reference"), (False, "the unsharded reference")):
      with self.subTest(batch_split=batch_split):
        maxtext_config = config_lib.build_maxtext_config(self.hparams(batch_split=batch_split))
        self.assertEqual(jnp.dtype(maxtext_config.dtype), jnp.bfloat16)  # else there is no such note
        (note,) = [note for note in parity.parity_notes(maxtext_config, 2) if "reduce-scatters" in note]
        self.assertIn(f"in bfloat16, {reference} accumulates them in float32", note)

  def test_notes_hint_at_the_batch_split_layers_precision_and_routing(self):
    """matmul_precision does not reach the batch-split layers: on TPU in float32 the precision note also asks for
    JAX_DEFAULT_MATMUL_PRECISION=highest, until JAX's default precision is highest or float32. The batch-split layer
    routes only to the experts of the selected groups: the MoE near-tie note's rerun also selects every group, which
    batch_split.check_config needs to route every token to all 16 experts. Without --batch_split neither note changes.
    """
    hint = "JAX_DEFAULT_MATMUL_PRECISION=highest (the batch-split layers take JAX's default precision)"
    configs = {
        (batch_split, precision): config_lib.build_maxtext_config(
            self.hparams("dtype=float32", f"matmul_precision={precision}", batch_split=batch_split)
        )
        for batch_split, precision in ((True, "highest"), (True, "default"), (False, "highest"))
    }

    def tpu_notes(key, platform="tpu"):
      return [note for note in parity.parity_notes(configs[key], 2, platform=platform) if note.startswith("On TPU")]

    (precise,) = tpu_notes((True, "highest"))
    self.assertTrue(precise.endswith(f" add {hint}."), precise)
    (both,) = tpu_notes((True, "default"))
    self.assertTrue(both.endswith(f" add --maxtext_overrides=matmul_precision=highest and {hint}."), both)
    self.assertEqual(tpu_notes((False, "highest")), [])  # matmul_precision is enough for MaxText's own layers
    self.assertEqual(tpu_notes((True, "highest"), platform="cpu"), [])
    for precision in ("highest", "float32"):
      with jax.default_matmul_precision(precision):
        self.assertEqual(tpu_notes((True, "highest")), [], precision)
        (only_maxtexts,) = tpu_notes((True, "default"))
        self.assertTrue(only_maxtexts.endswith(" add --maxtext_overrides=matmul_precision=highest."), only_maxtexts)

    def rerun(batch_split):
      (moe_note,) = [
          note
          for note in parity.parity_notes(configs[(batch_split, "highest")], 2)
          if note.startswith("Each token goes to 8 of 16 experts.")
      ]
      return re.fullmatch(r".* rerunning with (.*)\.", moe_note).group(1).split()

    self.assertEqual(rerun(False), ["--maxtext_overrides=num_experts_per_tok=16"])
    rerun_flags = rerun(True)
    self.assertEqual(
        rerun_flags, ["--maxtext_overrides=num_experts_per_tok=16", "--maxtext_overrides=topk_routing_group=4"]
    )
    overrides = [flag.removeprefix("--maxtext_overrides=") for flag in rerun_flags]
    with self.assertRaisesRegex(ValueError, re.escape("would not compute topk_routing_group=2 (needs in [1,")):
      config_lib.build_maxtext_config(self.hparams(overrides[0]))
    rerun_config = config_lib.build_maxtext_config(self.hparams(*overrides))
    self.assertEqual((rerun_config.num_experts_per_tok, rerun_config.topk_routing_group), (16, 4))
    self.assertEqual([note for note in parity.parity_notes(rerun_config, 2) if note.startswith("Each token")], [])


class ExplicitReferenceTest(unittest.TestCase):
  """Under --shard_mode=explicit the SPMD reference runs on its one-device mesh, its arrays typed on it."""

  def setUp(self):
    super().setUp()
    # maxtext.integration.tunix.tunix_adapter, which models_test.py's imports bring into the pytest processes that
    # collect it, replaces jax.lax.with_sharding_constraint process-wide with one that reshards wherever the constraint
    # fails: under Explicit axes, where a constraint only asserts, that would hide one that must be a reshard. The
    # reference runs with JAX's own, as under parity.py, which never imports the adapter.
    adapter = sys.modules.get("maxtext.integration.tunix.tunix_adapter")
    jax_own = getattr(adapter, "_orig_wsc", jax.lax.with_sharding_constraint)  # what the adapter replaced
    self.enterContext(mock.patch.object(jax.lax, "with_sharding_constraint", jax_own))

  def run_reference(self, model_name, shard_mode, **kw):
    """2 steps of the SPMD reference of `model_name` at PP=2 on 4 CPU devices.

    Returns:
      (_run_reference's losses, step-1 gradients and parameters, the runnable, the abstract mesh in effect each time
      the step was traced).
    """
    hparams = hp.Hparams(
        model_name=model_name,
        shard_mode=shard_mode,
        num_layers=2,
        num_stages=2,
        emb_dim=64,
        mlp_dim=128,
        vocab_size=128,
        max_target_length=16,
        per_device_batch_size=2,
        num_microbatches=2,
        **kw,
    )
    runnable = parity.runner_lib.build(hparams, devices=cpu_devices(4), mode=train_step.ExecutionMode.SPMD)
    traced_under = []

    def step(state, batch):
      traced_under.append(jax.sharding.get_abstract_mesh())
      return runnable.train_step(state, batch)

    return parity._run_reference(dataclasses.replace(runnable, train_step=step), 2), runnable, traced_under

  def check_same_as_under_auto(self, model_name, **kw):
    """runner.build gives the reference a one-device mesh with the layer mesh's axes, Explicit; _run_reference places
    the state and the batch on it (a NamedSharding, where --shard_mode=auto takes the bare device) and traces the step
    once, under it (jax.set_mesh), the mesh MaxText's layers resolve their shardings against. The arithmetic does not
    change: the losses, step-1 gradients and parameters of 2 steps are those under auto, bit for bit."""
    (auto, _, auto_traced_under), (explicit, runnable, traced_under) = (
        self.run_reference(model_name, shard_mode, **kw) for shard_mode in ("auto", "explicit")
    )
    mesh, layer_mesh = runnable.graphdef.mesh, runnable.plan.layer_mesh
    self.assertEqual(mesh.axis_types, (AxisType.Explicit,) * len(layer_mesh.axis_names))
    self.assertEqual(mesh.axis_names, layer_mesh.axis_names)
    self.assertEqual(list(mesh.devices.flat), [layer_mesh.devices.flat[0]])
    self.assertEqual(traced_under, [mesh.abstract_mesh])
    self.assertEqual([abstract_mesh.empty for abstract_mesh in auto_traced_under], [True])
    losses, grads, params = explicit
    self.assertEqual({leaf.sharding for leaf in jax.tree.leaves(params)}, {NamedSharding(mesh, P())})
    self.assertEqual(losses, auto[0])
    for name, tree, auto_tree in (("gradients", grads, auto[1]), ("parameters", params, auto[2])):
      auto_leaves = dict(jax.tree_util.tree_flatten_with_path(auto_tree)[0])
      for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
        np.testing.assert_array_equal(leaf, auto_leaves[path], f"{name}{jax.tree_util.keystr(path)}")

  def test_simple_same_as_under_auto(self):
    self.check_same_as_under_auto("simple")

  def test_llama_same_as_under_auto(self):
    self.check_same_as_under_auto("llama3.1-8b")

  def test_deepseek_same_as_under_auto(self):
    self.check_same_as_under_auto("deepseek3-tiny", first_num_dense_layers=1)


if __name__ == "__main__":
  unittest.main()
