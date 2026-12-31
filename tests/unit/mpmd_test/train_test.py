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

"""Tests for the trainer's main loop and its NaN stop, end to end on CPU (no Shardy), and for its run record.

train.main runs with the Pathways-only pieces swapped for the SPMD step: Shardy MPMD's program compiles only on
Pathways.
"""

import json
import logging
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

from absl import app
from absl import flags
import jax
import jax.numpy as jnp
import pytest

from maxtext.experimental.mpmd.partir import benchmark
from maxtext.experimental.mpmd.partir import hparams as hp
from maxtext.experimental.mpmd.partir import train
from maxtext.experimental.mpmd.partir import train_step

# One CI worker runs this file's tests back to back (pytest-xdist --dist loadgroup): a worker that enters another
# test module clears jax's caches and collects garbage (tests/conftest.py), about a second of CI time a switch.
pytestmark = pytest.mark.xdist_group(name="mpmd_partir_train_test")

ARGV = [
    "train",
    "--model_name=simple",
    "--num_layers=2",
    "--num_stages=2",
    "--emb_dim=64",
    "--mlp_dim=128",
    "--vocab_size=256",
    "--max_target_length=16",
    "--per_device_batch_size=2",
    "--num_microbatches=2",
    "--warmup_steps=1",
    "--steps=3",
    "--run_name=nan-test",
]


def run_main(argv, nan_at=0):
  """Runs train.main on `argv` with the compiled step's call `nan_at` (1-based; 0: none) returning a NaN loss.

  Returns:
    (what main raised or None, what it logged).
  """
  flag_values = flags.FlagValues()
  train.define_flags(flag_values)
  flag_values(argv)
  calls = [0]
  real_build = train.runner_lib.build

  def build(hparams, *, mode, **kw):
    del mode  # the MPMD program compiles only on Pathways: run the SPMD step instead
    return real_build(hparams, mode=train_step.ExecutionMode.SPMD, **kw)

  class Lowered:
    """Stands in for the lowered MPMD program: compiles the SPMD step instead."""

    function_named_shardings = types.SimpleNamespace(input_specs=None)

    def __init__(self, fn):
      self.fn = fn

    def compile(self):
      jitted = jax.jit(self.fn)

      def step(state, batch):
        calls[0] += 1
        state, loss = jitted(state, batch)
        return state, (jnp.float32(float("nan")) if calls[0] == nan_at else loss)

      return step

  logged = _Collect()
  absl_logger = logging.getLogger("absl")
  level = absl_logger.level
  absl_logger.addHandler(logged)
  absl_logger.setLevel(logging.INFO)
  raised = None
  with (
      mock.patch.object(train.runner_lib, "build", build),
      mock.patch.object(train.runner_lib.Runnable, "lower", lambda runnable: Lowered(runnable.train_step)),
      mock.patch.object(train.runner_lib, "place_on_stage_meshes", lambda inputs, specs: inputs),
  ):
    try:
      train.main(["train"], flag_values=flag_values)
    except SystemExit as error:
      raised = error
    finally:
      absl_logger.removeHandler(logged)
      absl_logger.setLevel(level)
  return raised, "\n".join(logged.messages)


class _Collect(logging.Handler):
  """Keeps the messages logged through absl (max_logging)."""

  def __init__(self):
    super().__init__(level=logging.INFO)
    self.messages = []

  def emit(self, record):
    self.messages.append(record.getMessage())


class TrainMainTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    if len(jax.devices("cpu")) < 4:
      self.skipTest("needs 4 CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")

  def test_a_finished_run_prints_its_record(self):
    with tempfile.TemporaryDirectory() as tmp:
      out_path = os.path.join(tmp, "run.json")
      raised, logged = run_main([*ARGV, f"--result_json={out_path}"])
      self.assertIsNone(raised)
      with open(out_path, encoding="utf-8") as f:
        record = json.load(f)
    self.assertEqual((record["run"], record["stages"], record["microbatches"]), ("nan-test", 2, 2))
    self.assertLess(record["loss"], record["loss_first"])
    self.assertIn("Results for nan-test", logged)
    self.assertIn("Execution finished successfully.", logged)
    self.assertNotIn("No trace was captured", logged)  # none was asked for (no --enable_profile)

  def test_a_nan_in_a_profiled_step_is_numbered_among_all_steps(self):
    """1 warm-up and 3 timed steps, then a NaN in the second profiled step: the error record calls it step 6, lists
    the losses from step 5, exits with an error, and writes --result_json."""
    with tempfile.TemporaryDirectory() as tmp:
      out_path = os.path.join(tmp, "run.json")
      argv = [
          *ARGV,
          "--enable_profile",
          "--profile_steps=2",
          f"--profile_dir={os.path.join(tmp, 'xprof')}",
          f"--result_json={out_path}",
      ]
      raised, logged = run_main(argv, nan_at=6)
      self.assertIsInstance(raised, SystemExit)
      self.assertIn("MPMD training failed", str(raised))
      with open(out_path, encoding="utf-8") as f:
        record = json.load(f)
    self.assertRegex(
        record["error"], r"^non-finite loss: step 6 returned a loss of nan \(losses from step 5: [0-9.e+-]+, nan\)$"
    )
    self.assertEqual(record["run"], "nan-test")
    self.assertIn("MPMD_RESULT ", logged)


# 1 warm-up and 3 timed steps.
HPARAMS = {"model_name": "simple", "num_layers": 2, "num_stages": 2, "warmup_steps": 1, "steps": 3}


class RunTrainingTest(unittest.TestCase):
  """run_training around a stand-in for the build whose step is a host function: nothing builds or compiles."""

  def run_training(self, hparams, *, on_pathways=False, start_trace=None, **kwargs):
    """Runs train.run_training with `start_trace` as jax's tracer; returns (its result, how many steps ran)."""
    states = []

    def step(state, batch):
      del batch
      states.append(state)
      return state + 1, 10.0 / (state + 1)  # a falling loss

    lowered = types.SimpleNamespace(
        function_named_shardings=types.SimpleNamespace(input_specs=None), compile=lambda: step
    )
    runnable = types.SimpleNamespace(
        state=0,
        batch=None,
        maxtext_config=None,
        plan=types.SimpleNamespace(num_devices=4, topology=types.SimpleNamespace(devices_per_stage=2)),
        describe=lambda: "stand-in",
        lower=lambda: lowered,
    )
    pathwaysutils = types.SimpleNamespace(is_pathways_backend_used=lambda: on_pathways)
    with (
        mock.patch.object(train.runner_lib, "build", return_value=runnable),
        mock.patch.object(train.runner_lib, "place_on_stage_meshes", lambda inputs, specs: inputs),
        mock.patch.object(train.benchmark, "compute_throughput", return_value=None),
        mock.patch.dict(sys.modules, {"pathwaysutils": pathwaysutils}),
        mock.patch("jax.profiler.start_trace", side_effect=start_trace),
        mock.patch("jax.profiler.stop_trace"),
    ):
      result = train.run_training(hparams, **kwargs)
    return result, len(states)

  def test_the_profiled_steps_run_only_under_a_trace(self):
    """Off Pathways the trace starts and 2 profiled steps follow the 1 + 3; under Pathways without a gs://
    --profile_dir the trace is skipped, and so are they: nothing would trace them."""
    hparams = hp.Hparams(**HPARAMS)
    profiled = {"enable_profile": True, "profile_steps": 2, "profile_tag": "t"}
    result, steps = self.run_training(hparams, profile_dir="/tmp/xprof_test", **profiled)
    self.assertEqual((steps, result.xprof_urls), (6, ("/tmp/xprof_test/t",)))
    result, steps = self.run_training(hparams, on_pathways=True, **profiled)
    self.assertEqual((steps, result.stats.num_steps, result.xprof_urls), (4, 3, ()))

  def test_a_trace_that_cannot_start_keeps_the_timed_steps(self):
    """Both starts refused (say, no write access to the gs:// directory) raised out of run_training once its timed
    steps had run, discarding their results."""
    result, steps = self.run_training(
        hp.Hparams(**HPARAMS),
        start_trace=RuntimeError("PERMISSION_DENIED"),
        enable_profile=True,
        profile_dir="/tmp/xprof_test",
    )
    self.assertEqual((steps, result.stats.num_steps, result.xprof_urls), (4, 3, ()))
    self.assertLess(result.stats.loss, result.stats.first_loss)

  def test_step_counts_checked_before_the_build(self):
    """No timed step (NaN losses, no step time), a negative warm-up (steps numbered from -1, no first loss) or no
    profiled step (an empty trace)."""
    for hparams, kwargs in (
        (hp.Hparams(**{**HPARAMS, "steps": 0}), {}),
        (hp.Hparams(**{**HPARAMS, "warmup_steps": -1}), {}),
        (hp.Hparams(**HPARAMS), {"enable_profile": True, "profile_steps": 0}),
    ):
      with (
          self.subTest(steps=hparams.steps, warmup_steps=hparams.warmup_steps, **kwargs),
          mock.patch.object(train.runner_lib, "build", side_effect=AssertionError("built")),
          self.assertRaisesRegex(ValueError, "must be at least"),
      ):
        train.run_training(hparams, **kwargs)
    _, steps = self.run_training(hp.Hparams(**HPARAMS), profile_steps=0)  # profile_steps counts with enable_profile
    self.assertEqual(steps, 4)


class ResultJsonTest(unittest.TestCase):

  def test_into_a_new_directory(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "new", "run.json")
      train._write_result('MPMD_RESULT {"run": "x"}', path)  # pylint: disable=protected-access
      with open(path, encoding="utf-8") as f:
        self.assertEqual(json.load(f), {"run": "x"})

  def test_a_gs_path_is_refused_before_the_run(self):
    """Creating its directory would make a local one named gs: and write the record there."""
    flag_values = flags.FlagValues()
    train.define_flags(flag_values)
    flag_values([*ARGV, "--result_json=gs://bucket/run.json"])
    with (
        mock.patch.object(train, "run_training", side_effect=AssertionError("ran")),
        self.assertRaisesRegex(app.UsageError, "local path"),
    ):
      train.main(["train"], flag_values=flag_values)


class ResultLineTest(unittest.TestCase):

  def test_records_the_shard_mode_of_an_explicit_run_only(self):
    """--shard_mode=explicit puts shard_mode in the run's MPMD_RESULT record; under auto, the default, the record has
    no such key, so that the records of runs from before the flag keep their keys. Nothing else differs."""
    result = train.TrainingResult(
        stats=benchmark.StepStats(step_times_ms=(10.0, 12.0), loss=2.5, first_loss=5.0),
        throughput=benchmark.Throughput(
            step_time_s=0.011, tokens_per_step=64, num_devices=4, tflops_per_step_per_device=1.0
        ),
        xprof_urls=(),
        description="",
        num_devices=4,
        devices_per_stage=2,
        num_stages=2,
        num_microbatches=2,
    )

    def record(**kw):
      line = train.result_line(hp.Hparams(model_name="simple", num_layers=2, num_stages=2, **kw), result, "a-run")
      self.assertTrue(line.startswith("MPMD_RESULT "), line)
      return json.loads(line.removeprefix("MPMD_RESULT "))

    explicit, auto = record(shard_mode="explicit"), record()
    self.assertEqual(explicit.pop("shard_mode"), "explicit")
    self.assertNotIn("shard_mode", auto)
    self.assertEqual(explicit, auto)


if __name__ == "__main__":
  unittest.main()
