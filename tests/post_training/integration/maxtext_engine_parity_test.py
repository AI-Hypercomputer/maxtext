# Copyright 2023–2027 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end CPU tests of `MaxTextTrainingEngine`, driven the way its callers drive it.

Each suite trains a tiny real MaxText model end to end, through the callers' own code
wherever it can be imported:

- `TrainScriptTest` runs the standalone script `maxtext.experimental.maxtext_engine.train`
  through its own `main()`, with gradient accumulation and no logical-axis rules bound
  outside the engine.
- `TrainHelpersTest` tests `count_chips`. `maxtext_engine_train_test.py` covers the script's
  micro-batch split and `log_peak_memory` on its own.
- `TunixPathTest` builds the engine with Tunix's `build_maxtext_config`, `create_maxtext_mesh`
  and `create_maxtext_engine`, hosts it in Tunix's `TrainerWorker`, attaches Tunix's GRPO loss
  the way `DistributedRLEngine` does, trains on payloads from Tunix's `payload_builder` and
  `PaddedBatchAssembler`, and scores log-probs through `TrainerWorker.per_token_logps`, which
  calls the engine's `fwd_only`.
- `TrainPyParityTest` trains one tiny dense model on the same data twice, through
  `pre_train/train.py`'s jitted `train_step` and through the engine, and compares the loss at
  every step and the final parameters.
- `MoeLoadBalanceTest` verifies how the two paths weight the MoE load-balancing loss under
  gradient accumulation.

The suites other than `TrainHelpersTest` need four CPU devices. The CPU backend reads
`--xla_force_host_platform_device_count` only when it initializes, which has already happened by
the time pytest imports this module, so pytest collects `TrainSubprocessTest`, which re-runs this
file once per suite in a child process with the flag set.
"""

import asyncio
import collections
import contextlib
import dataclasses
import inspect
import math
import os
import re
import subprocess
import sys
import threading
import unittest
from typing import Any
from unittest import mock

from absl import app
from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.core import spmd as flax_spmd
import jax
import jax.numpy as jnp
import numpy as np
import pytest

# training_engine imports tunix, so these tests need the post-training dependency bundle.
pytestmark = [pytest.mark.post_training, pytest.mark.integration_test, pytest.mark.cpu_only]

_REQUIRED_DEVICES = 4
_SENTINEL = "MAXTEXT_ENGINE_TRAIN_TESTS_PASSED"
_RAN = re.compile(rf"{_SENTINEL} ran=(\d+)")
# Measurements the suites print for a human to read; the parent echoes them.
_MEASURE = "ENGINE_TRAIN_MEASURE"
_CHILD_ENV = "_MAXTEXT_TRAIN_CHILD"
_IN_CHILD = os.environ.get(_CHILD_ENV) == "1"
if _IN_CHILD:
  os.environ["XLA_FLAGS"] = (
      f"{os.environ.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count={_REQUIRED_DEVICES}"
  ).strip()
  os.environ["JAX_PLATFORMS"] = "cpu"
# Imported after `_IN_CHILD` sets `XLA_FLAGS` and before `app.run`/`absltest.main` loads C++ flags.
if _IN_CHILD:
  # pylint: disable-next=g-import-not-at-top
  from maxtext.experimental.maxtext_engine import train as engine_train_script
else:
  engine_train_script = None
_MULTI_DEVICE_BASE = absltest.TestCase if _IN_CHILD else object

_SUITES = ("TunixPathTest", "TrainPyParityTest", "MoeLoadBalanceTest", "TrainScriptTest")


class TrainSubprocessTest(parameterized.TestCase):
  """Runs each four-device training suite in its own child process."""

  # One test case per suite, so pytest-xdist or a sharded runner can run the suites in parallel.
  @parameterized.named_parameters((name, name) for name in _SUITES)
  def test_suite_in_subprocess(self, suite: str):
    """Runs `suite` in a child process with four CPU devices."""
    env = os.environ.copy()
    env[_CHILD_ENV] = "1"
    env["XLA_FLAGS"] = (f"{env.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count={_REQUIRED_DEVICES}").strip()
    env["JAX_PLATFORMS"] = "cpu"
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    env["PYTHONPATH"] = os.pathsep.join([repo_root, env["PYTHONPATH"]]) if env.get("PYTHONPATH") else repo_root

    cmd = ([sys.executable, __file__] if sys.executable else [sys.argv[0]]) + [suite]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)

    for line in result.stdout.splitlines():
      if line.startswith(_MEASURE):
        print(line)
    report = f"stdout:\n{result.stdout[-20000:]}\nstderr:\n{result.stderr[-20000:]}"
    self.assertEqual(result.returncode, 0, report)
    ran = _RAN.search(result.stdout)
    self.assertIsNotNone(ran, f"the child did not report a completed run\n{report}")
    self.assertGreater(int(ran.group(1)), 0, "every test in the child skipped")


# ---------------------------------------------------------------------------------------
# Shared helpers. MaxText and Tunix modules are imported inside the functions that use
# them, so collecting this file in the parent pytest process imports neither.
# ---------------------------------------------------------------------------------------


def _measure(**fields: Any) -> None:
  """Prints one measurement line the parent echoes, `key=value` separated by spaces."""
  print(_MEASURE, " ".join(f"{k}={v}" for k, v in fields.items()), flush=True)


class UnboundRulesTracker:
  """Records every read of flax's ambient logical-axis rules that finds none bound.

  MaxText layers resolve logical axis names through the rules bound by
  `flax.core.spmd.logical_axis_rules`. With none bound, `maybe_shard_with_logical` silently
  becomes a no-op and XLA picks the partitioning, and a layer that validates the rules (such as
  Tokamax ring attention at model init) raises. The first is invisible on CPU, so this
  instruments flax's rule store and records the MaxText call site of each unbound read.

  Two reads are not lookups and are skipped: `logical_axis_rules` saving the previous rules on
  entry, and flax's `apply_rules`, which composes the ambient rules with explicit
  `sharding_rules` from its caller and so is correct with none bound.
  """

  _SKIPPED_READERS = ("logical_axis_rules", "apply_rules")

  def __init__(self):
    self.sites: collections.Counter = collections.Counter()
    self._quiet = threading.local()

  def ambient_rules(self) -> tuple:
    """The rules bound right now, read without counting the read itself as an unbound lookup."""
    self._quiet.on = True
    try:
      return flax_spmd.get_logical_axis_rules()
    finally:
      self._quiet.on = False

  def _record(self) -> None:
    """Counts one unbound read against the MaxText frame that made it."""
    if getattr(self._quiet, "on", False):
      return
    frame = sys._getframe(2)  # pylint: disable=protected-access
    reader = frame.f_code.co_name
    if reader == "get_logical_axis_rules":
      caller = frame.f_back
      if caller is not None and caller.f_code.co_name in self._SKIPPED_READERS:
        return
    elif reader in self._SKIPPED_READERS:
      return
    site = None
    while frame is not None:
      path = frame.f_code.co_filename.replace(os.sep, "/")
      # `site-packages` is excluded by name: a virtualenv under a `maxtext/` directory puts
      # flax itself on a path containing "/maxtext/".
      if (
          "/maxtext/" in path
          and "site-packages" not in path
          and "/tests/" not in path
          and not path.endswith("maxtext/utils/sharding.py")
      ):
        site = f"{path.split('/maxtext/', 1)[1]}:{frame.f_lineno}:{frame.f_code.co_name}"
        break
      frame = frame.f_back
    self.sites[site or f"<non-maxtext:{reader}>"] += 1

  @contextlib.contextmanager
  def watching(self):
    """Swaps the rule store for one that reports unbound reads, for the `with` body."""
    original = flax_spmd._axis_rules  # pylint: disable=protected-access
    tracker = self
    initial = original.rules

    class _ObservedRules(threading.local):
      """flax's thread-local rule store, reporting reads that find it empty."""

      def __init__(self):
        super().__init__()
        self._rules = initial

      @property
      def rules(self):
        if not self._rules:
          tracker._record()  # pylint: disable=protected-access
        return self._rules

      @rules.setter
      def rules(self, value):
        self._rules = value

    flax_spmd._axis_rules = _ObservedRules()  # pylint: disable=protected-access
    try:
      yield self
    finally:
      flax_spmd._axis_rules = original  # pylint: disable=protected-access

  def total(self) -> int:
    """The number of unbound reads recorded."""
    return sum(self.sites.values())

  def top(self, n: int = 8) -> str:
    """The `n` call sites with the most unbound reads, as `site x count` joined by `;`."""
    return ";".join(f"{site}x{count}" for site, count in self.sites.most_common(n)) or "none"


def _dense_overrides(**overrides) -> dict[str, Any]:
  """A tiny real dense decoder: two layers, 32 wide, 16 tokens. Fast to compile on CPU."""
  base = {
      "model_name": "default",
      "vocab_size": 32,
      "base_emb_dim": 32,
      "base_mlp_dim": 64,
      "base_num_decoder_layers": 2,
      "base_num_query_heads": 2,
      "base_num_kv_heads": 2,
      "head_dim": 16,
      "max_target_length": 16,
      "per_device_batch_size": 1,
      "attention": "dot_product",
      "dtype": "float32",
      "weight_dtype": "float32",
      "enable_dropout": False,
      "enable_checkpointing": False,
      "enable_tensorboard": False,
      "record_internal_nn_metrics": False,
      "skip_jax_distributed_system": True,
      "profiler_steps": 0,
      "log_config": False,
      "init_weights_seed": 0,
  }
  base.update(overrides)
  return base


def _argv(run_name: str, output_dir: str, overrides: dict[str, Any]) -> list[str]:
  """A MaxText command line over the test `base.yml` with `overrides` as `key=value` arguments."""
  from tests.utils.test_helpers import get_test_config_path  # pylint: disable=import-outside-toplevel

  return [
      sys.argv[0],
      get_test_config_path("base.yml"),
      f"run_name={run_name}",
      f"base_output_directory={output_dir}",
  ] + [f"{k}={v}" for k, v in overrides.items()]


def _lm_batch(rows: int, seq: int, vocab: int, seed: int) -> dict[str, np.ndarray]:
  """A `train.py` loss batch with ragged sequence lengths, as host arrays.

  With every position real, a micro-batch's `total_weights` is a power of two and dividing by
  it is exact in any float format, so a gradient cast to bf16 before the division could not be
  told apart from one cast after it.
  """
  rng = np.random.default_rng(seed)
  lengths = seq - (np.arange(rows) * 3 + seed) % 7
  real = (np.arange(seq)[None, :] < lengths[:, None]).astype(np.int32)
  tokens = rng.integers(1, vocab, size=(rows, seq)).astype(np.int32) * real
  return {
      "inputs": tokens,
      "targets": np.roll(tokens, -1, axis=-1) * np.roll(real, -1, axis=-1),
      "inputs_position": np.tile(np.arange(seq, dtype=np.int32), (rows, 1)),
      "inputs_segmentation": real,
      "targets_segmentation": real * np.roll(real, -1, axis=-1),
  }


def _memory_kinds(tree) -> set[str]:
  """The memory kinds (`device`, `pinned_host`, ...) the arrays of a tree live in."""
  return {leaf.sharding.memory_kind for leaf in jax.tree.leaves(tree) if hasattr(leaf, "sharding")}


def _flat_params(model) -> dict[str, np.ndarray]:
  """`{path: float64 array}` over a model's `nnx.Param` leaves."""
  flat = {}
  for path, leaf in jax.tree_util.tree_leaves_with_path(nnx.to_pure_dict(nnx.state(model, nnx.Param))):
    flat[jax.tree_util.keystr(path)] = np.asarray(leaf, dtype=np.float64)
  return flat


def _update_rel(p0: dict, pa: dict, pb: dict) -> float:
  """`||(pa - p0) - (pb - p0)|| / ||pb - p0||` over the whole tree: how far apart two updates are."""
  num = sum(float(np.sum((pa[k] - pb[k]) ** 2)) for k in pb)
  den = sum(float(np.sum((pb[k] - p0[k]) ** 2)) for k in pb)
  if not den:
    raise AssertionError("The reference update left every parameter unchanged, so there is nothing to compare.")
  return math.sqrt(num / den)


def _max_diff(pa: dict, pb: dict) -> tuple[float, float]:
  """Largest absolute and largest relative elementwise difference between two param trees."""
  max_abs = max(float(np.max(np.abs(pa[k] - pb[k]))) for k in pb)
  max_rel = max(float(np.max(np.abs(pa[k] - pb[k]) / np.maximum(np.abs(pb[k]), 1e-12))) for k in pb)
  return max_abs, max_rel


def _copy_arrays(tree):
  """`tree` with every `jax.Array` leaf copied into a fresh buffer."""
  return jax.tree.map(lambda x: x.copy() if isinstance(x, jax.Array) else x, tree)


def _state_shardings(state, mesh):
  """Each leaf's own sharding if it is a `NamedSharding` on `mesh`, else replicated over `mesh`."""
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

  def home(leaf):
    leaf_sharding = getattr(leaf, "sharding", None)
    if isinstance(leaf_sharding, jax.sharding.NamedSharding) and leaf_sharding.mesh == mesh:
      return leaf_sharding
    return replicated

  return jax.tree.map(home, state)


def _jit_train_py_step(cfg, mesh, graphdef, state, state_mesh_shardings):
  """`pre_train/train.py`'s `train_step`, jitted the way train.py jits it; returns it and the data sharding."""
  # pylint: disable=import-outside-toplevel
  from maxtext.trainers.pre_train import train as pre_train
  from maxtext.utils import sharding
  from maxtext.utils import train_utils

  params_shardings, state_mesh_shardings = sharding.maybe_update_params_sharding_with_opt(cfg, state_mesh_shardings)
  data_sharding = sharding.get_input_data_sharding(cfg, mesh)
  train_step = train_utils.jit_train_step(
      cfg, graphdef, state, state_mesh_shardings, data_sharding, pre_train.train_step, params_shardings, mesh
  )
  return train_step, data_sharding


@dataclasses.dataclass
class _FakeChipDevice:
  """The two attributes `count_chips` reads off a device; CPU and GPU devices have no `coords`."""

  coords: Any = None
  slice_index: int = 0


class _FakeMemoryStatsDevice:
  """A device whose `memory_stats()` returns or raises what it was built with."""

  def __init__(self, stats: dict[str, int] | None | Exception):
    self._stats = stats

  def memory_stats(self):
    if isinstance(self._stats, Exception):
      raise self._stats
    return self._stats

  def __str__(self):
    return "TPU_0"


# ---------------------------------------------------------------------------------------
# 1. The standalone script, through its own main().
# ---------------------------------------------------------------------------------------


_SCRIPT_STEPS = 3
_SCRIPT_MICRO_STEPS = 2
# How many devices `count_chips` is told share a chip in the script runs; see `_run_main`.
_SCRIPT_DEVICES_PER_CHIP = 2


@dataclasses.dataclass
class _ScriptRun:
  """What one `main()` run did, as the spies in `TrainScriptTest._run_main` recorded it."""

  # Every `max_logging.log` message, in order.
  lines: list[str] = dataclasses.field(default_factory=list)
  # The same messages, interleaved with "<fwd_bwd>", "<update>" and "<wait_for_all>" markers.
  events: list[str] = dataclasses.field(default_factory=list)
  losses: list[float] = dataclasses.field(default_factory=list)
  # Each global batch as the data loader returned it, and each micro-batch as `fwd_bwd` got it.
  loaded: list[dict[str, np.ndarray]] = dataclasses.field(default_factory=list)
  fed: list[dict[str, np.ndarray]] = dataclasses.field(default_factory=list)
  # The devices each `count_chips` call was given.
  chip_counts: list[list[Any]] = dataclasses.field(default_factory=list)
  # Engine entry points checked for rules its caller bound, and the ones that found some.
  engine_entries: collections.Counter = dataclasses.field(default_factory=collections.Counter)
  caller_rules: list[str] = dataclasses.field(default_factory=list)
  engines: list[Any] = dataclasses.field(default_factory=list)
  # How many step buffers the engine's metrics recorder holds as each `update` starts.
  buffered_steps: list[int] = dataclasses.field(default_factory=list)
  tracker: UnboundRulesTracker = dataclasses.field(default_factory=UnboundRulesTracker)


def _measure_script_run(case: str, run: _ScriptRun) -> None:
  """Prints one script run's losses and rule-check counts."""
  _measure(
      suite="script",
      case=case,
      losses=",".join(f"{l:.6f}" for l in run.losses),
      unbound_reads=run.tracker.total(),
      caller_rules=len(run.caller_rules),
      engine_entries_checked=sum(run.engine_entries.values()),
  )


class TrainScriptTest(_MULTI_DEVICE_BASE):
  """`maxtext.experimental.maxtext_engine.train.main()`, end to end, with no outer rules.

  Neither this test nor `main()` binds logical-axis rules or a mesh. Spies around the run
  record what the script did -- log lines, the batches loaded and fed, the engine calls and the
  rules bound when the engine is entered -- and `_assert_script_run` checks them. The
  `UnboundRulesTracker` catches rules that are missing; the entry spy catches rules bound
  outside the engine.
  """

  def _run_main(self, run_name: str, output_dir: str | None = None, **overrides) -> _ScriptRun:
    """Runs `main()` for `_SCRIPT_STEPS` steps of `_SCRIPT_MICRO_STEPS` micro-batches under spies.

    Every spy passes through to the function it wraps and returns its result. Two of them pass
    stand-in devices, because CPU devices cannot show what is checked: `log_peak_memory` reads a
    device that keeps a peak counter (CPU keeps none), and `count_chips` gets as many devices as
    the run has, two to a chip (CPU devices are one to a chip, so a rate divided by the device
    count could not be told apart from one divided by the chip count).
    """
    # pylint: disable=import-outside-toplevel
    from maxtext.training_engine import inflight_throttler
    from maxtext.training_engine import maxtext_engine
    from maxtext.training_engine import metrics as metrics_module

    self.assertEqual(flax_spmd.get_logical_axis_rules(), (), "the test itself must not bind rules")
    run = _ScriptRun()
    engine_cls = maxtext_engine.MaxTextTrainingEngine
    real_log = engine_train_script.max_logging.log
    real_process = metrics_module.MetricsLogger.process_metrics
    real_log_peak_memory = engine_train_script.log_peak_memory
    real_count_chips = engine_train_script.count_chips
    real_load = engine_train_script.DataLoader.load_next_batch
    real_init = engine_cls.__init__
    real_sharding_ctx = engine_cls._sharding_ctx  # pylint: disable=protected-access
    real_fwd_bwd = engine_cls.fwd_bwd
    real_update = engine_cls.update
    real_wait_for_all = inflight_throttler.InflightThrottler.wait_for_all

    def log(message, *args, **kwargs):
      run.lines.append(str(message))
      run.events.append(str(message))
      return real_log(message, *args, **kwargs)

    def process(self_, buffer):
      processed = real_process(self_, buffer)
      if "loss" in processed:
        run.losses.append(float(processed["loss"]))
      return processed

    def log_peak_memory():
      with mock.patch.object(jax, "local_devices", return_value=[_FakeMemoryStatsDevice({"peak_bytes_in_use": 2**30})]):
        return real_log_peak_memory()

    def count_chips(devices):
      run.chip_counts.append(list(devices))
      return real_count_chips(
          [_FakeChipDevice(coords=(i // _SCRIPT_DEVICES_PER_CHIP, 0, 0)) for i in range(len(devices))]
      )

    def load_next_batch(self_, *args, **kwargs):
      batch = real_load(self_, *args, **kwargs)
      run.loaded.append({name: np.asarray(value) for name, value in batch.items()})
      return batch

    def check_rules(entry: str) -> None:
      run.engine_entries[entry] += 1
      bound = run.tracker.ambient_rules()
      if bound:
        run.caller_rules.append(f"{entry} entered with {len(bound)} rules its caller bound")

    def init(self_, *args, **kwargs):
      run.engines.append(self_)
      check_rules("__init__")
      return real_init(self_, *args, **kwargs)

    ctx_depth = 0

    @contextlib.contextmanager
    def sharding_ctx(self_):
      nonlocal ctx_depth
      # Only the outermost entry: a nested one sees the engine's own rules, as it should.
      if not ctx_depth:
        check_rules("_sharding_ctx")
      ctx_depth += 1
      try:
        with real_sharding_ctx(self_):
          yield
      finally:
        ctx_depth -= 1

    def fwd_bwd(self_, payload):
      run.fed.append({name: np.asarray(value) for name, value in payload.items()})
      run.events.append("<fwd_bwd>")
      return real_fwd_bwd(self_, payload)

    def update(self_):
      run.events.append("<update>")
      run.buffered_steps.append(len(self_._metrics_recorder._metrics_buffer))  # pylint: disable=protected-access
      return real_update(self_)

    def wait_for_all(self_):
      run.events.append("<wait_for_all>")
      return real_wait_for_all(self_)

    argv = _argv(
        run_name,
        output_dir or self.create_tempdir().full_path,
        _dense_overrides(
            dataset_type="synthetic",
            steps=_SCRIPT_STEPS,
            gradient_accumulation_steps=_SCRIPT_MICRO_STEPS,
            learning_rate=1e-3,
            warmup_steps_fraction=0.0,
            **overrides,
        ),
    )
    with contextlib.ExitStack() as stack:
      for patch in (
          mock.patch.object(engine_train_script.max_logging, "log", side_effect=log),
          mock.patch.object(metrics_module.MetricsLogger, "process_metrics", autospec=True, side_effect=process),
          mock.patch.object(engine_train_script, "log_peak_memory", side_effect=log_peak_memory),
          mock.patch.object(engine_train_script, "count_chips", side_effect=count_chips),
          mock.patch.object(engine_train_script.DataLoader, "load_next_batch", new=load_next_batch),
          mock.patch.object(engine_cls, "__init__", new=init),
          mock.patch.object(engine_cls, "_sharding_ctx", new=sharding_ctx),
          mock.patch.object(engine_cls, "fwd_bwd", new=fwd_bwd),
          mock.patch.object(engine_cls, "update", new=update),
          mock.patch.object(inflight_throttler.InflightThrottler, "wait_for_all", new=wait_for_all),
          run.tracker.watching(),
      ):
        stack.enter_context(patch)
      engine_train_script.main(argv)
    return run

  def _assert_peak_memory_logged(self, lines):
    """One peak line right after the first step's memstats, and one after the last step.

    The first means a run that fails in a later step has still reported its peak.
    """
    peaks = [i for i, line in enumerate(lines) if line.startswith("Peak live arrays on")]
    self.assertLen(peaks, 2, "\n".join(lines))
    first_memstats = next(i for i, line in enumerate(lines) if "Memstats: After first optimizer step" in line)
    second_step = next(i for i, line in enumerate(lines) if line.startswith("completed step: 1,"))
    last_step = next(i for i, line in enumerate(lines) if line.startswith(f"completed step: {_SCRIPT_STEPS - 1},"))
    self.assertTrue(first_memstats < peaks[0] < second_step, f"first peak at {peaks[0]}\n" + "\n".join(lines))
    self.assertGreater(peaks[1], last_step, "\n".join(lines))

  def _assert_micro_batch_split(self, run: _ScriptRun):
    """Step s trains on the s-th global batch loaded, micro-batch k being rows k::G of it."""
    num_micro = _SCRIPT_MICRO_STEPS
    self.assertEqual(len(run.loaded), _SCRIPT_STEPS, "one global batch loaded per optimizer step")
    self.assertEqual(len(run.fed), _SCRIPT_STEPS * num_micro, "G micro-batches fed per optimizer step")
    for step, global_batch in enumerate(run.loaded):
      # Precondition: a step's micro-batches differ, so feeding the wrong one would show.
      self.assertFalse(np.array_equal(global_batch["inputs"][0::num_micro], global_batch["inputs"][1::num_micro]))
      for k in range(num_micro):
        fed = run.fed[step * num_micro + k]
        self.assertEqual(set(fed), set(global_batch))
        for name, value in global_batch.items():
          np.testing.assert_array_equal(fed[name], value[k::num_micro], err_msg=f"step {step}, micro-batch {k}, {name}")

  def _assert_throughput(self, run: _ScriptRun):
    """tokens/step is what one step was fed, and both rates divide it by the right count."""
    starting = [line for line in run.lines if line.startswith("Starting training engine loop")]
    self.assertLen(starting, 1, "\n".join(run.lines))
    tokens_per_step, devices, chips = map(
        int, re.search(r"(\d+) tokens/step across (\d+) devices on (\d+) chips", starting[0]).groups()
    )
    fed_tokens = sum(micro_batch["inputs"].size for micro_batch in run.fed[:_SCRIPT_MICRO_STEPS])
    self.assertEqual(tokens_per_step, fed_tokens, starting[0])
    self.assertEqual(devices, jax.device_count(), starting[0])
    self.assertEqual(run.chip_counts, [jax.devices()], "chips are counted once, over every device of the run")
    self.assertEqual(chips, jax.device_count() // _SCRIPT_DEVICES_PER_CHIP, starting[0])
    steps = [line for line in run.lines if line.startswith("completed step:")]
    self.assertLen(steps, _SCRIPT_STEPS, "\n".join(run.lines))
    for i, line in enumerate(steps):
      self.assertTrue(line.startswith(f"completed step: {i},"), line)
      self.assertNotIn("tokens/s/chip", line, "the per-device rate must not be labelled per chip")
      step_ms, per_device, per_chip = (
          float(re.search(rf"{label}: ([\d.]+)", line).group(1))
          for label in ("train_step_time_ms", "Tokens/s/device", "Tokens/s/chip")
      )
      # The bounds are exactly the printed roundings: 2 decimals of ms, 3 of each rate.
      low = (per_device - 5e-4) * devices * (step_ms - 5e-3) / 1e3
      high = (per_device + 5e-4) * devices * (step_ms + 5e-3) / 1e3
      self.assertTrue(low <= tokens_per_step <= high, f"{tokens_per_step} tokens/step outside [{low}, {high}]: {line}")
      self.assertAlmostEqual(
          per_chip, per_device * _SCRIPT_DEVICES_PER_CHIP, delta=5e-4 * (1 + _SCRIPT_DEVICES_PER_CHIP), msg=line
      )

  def _assert_step_timed_after_drain(self, run: _ScriptRun):
    """`wait_for_all` runs between a step's `update` and its step line, which reads the clock."""
    for i in range(_SCRIPT_STEPS):
      line_at = next(j for j, event in enumerate(run.events) if event.startswith(f"completed step: {i},"))
      update_at = max(j for j in range(line_at) if run.events[j] == "<update>")
      self.assertIn("<wait_for_all>", run.events[update_at:line_at], f"step {i} was timed before its update drained")

  def _assert_script_run(self, run: _ScriptRun):
    """What the script owes every run, read off the spies of `_run_main`."""
    self.assertLen(run.losses, _SCRIPT_STEPS, f"one logged loss per optimizer step, got {run.losses}")
    self.assertTrue(all(math.isfinite(l) for l in run.losses), run.losses)
    # No rules missing: nothing read the ambient rules while none were bound (`TunixPathTest`
    # checks that the tracker detects such reads). No rules extra: nothing outside the engine
    # bound any around it, which would hide a call path that forgets to bind them.
    self.assertEqual(run.tracker.total(), 0, f"traced without rules: {run.tracker.top()}")
    self.assertGreater(run.engine_entries["__init__"], 0, "the entry spy never saw the engine built")
    self.assertGreater(run.engine_entries["_sharding_ctx"], 0, "the entry spy never saw the engine bind its rules")
    self.assertEqual(run.caller_rules, [])
    self._assert_micro_batch_split(run)
    self._assert_throughput(run)
    self._assert_step_timed_after_drain(run)
    # Each step's metrics are drained once logged: an update finds only its own step's buffer.
    self.assertEqual(run.buffered_steps, [1] * _SCRIPT_STEPS)
    # Memory is reported once after compile and once after the first step, never per step.
    for label in ("Memstats: After engine compile", "Memstats: After first optimizer step"):
      self.assertLen([line for line in run.lines if label in line], 1, label)
    self._assert_peak_memory_logged(run.lines)

  def test_final_state_is_checkpointed_and_resumed(self):
    """Grad accumulation trains cleanly with optimizer offload, checkpoints its final state, and resumes."""
    output_dir = self.create_tempdir().full_path
    overrides = {
        "enable_checkpointing": True,
        "async_checkpointing": False,
        "checkpoint_period": 1000,
        "optimizer_memory_host_offload": True,
    }
    run = self._run_main("engine_train_script_checkpoint", output_dir=output_dir, **overrides)
    _measure_script_run("G2", run)
    self._assert_script_run(run)
    # With optimizer offload enabled, every optimizer array (the step count included) lives in pinned host memory.
    self.assertEqual(self._optimizer_memory_kinds(run), {"pinned_host"})
    checkpoint_dir = run.engines[0]._config.checkpoint_dir  # pylint: disable=protected-access
    # Orbax saves the first step of a run with no checkpoint; the final one comes from `close()`.
    saved_steps = sorted(int(name) for name in os.listdir(checkpoint_dir) if name.isdigit())
    self.assertEqual(saved_steps, [1, _SCRIPT_STEPS])

    # The rerun restores step `_SCRIPT_STEPS` and has nothing left to train.
    with self.assertRaisesRegex(RuntimeError, rf"checkpoint already exists at step {_SCRIPT_STEPS - 1}"):
      self._run_main("engine_train_script_checkpoint", output_dir=output_dir, **overrides)

  def _optimizer_memory_kinds(self, run: _ScriptRun) -> set[str]:
    """The memory kinds of the run's optimizer arrays once it is over; params must be on the device."""
    self.assertLen(run.engines, 1)
    state = run.engines[0].state
    self.assertEqual(_memory_kinds(nnx.state(state.model, nnx.Param)), {"device"})
    return _memory_kinds(nnx.state(state.optimizer))


class TrainHelpersTest(absltest.TestCase):
  """Pure-Python helpers in `maxtext.experimental.maxtext_engine.train`.

  They need no particular device count, so this suite runs in the test process itself.
  """

  def test_count_chips(self):
    """`count_chips` counts distinct `(slice_index, coords)`, and warns once when devices carry no coords."""
    # pylint: disable-next=g-import-not-at-top,import-outside-toplevel
    from maxtext.experimental.maxtext_engine import train as train_script

    count_chips = train_script.count_chips
    logged = []
    with mock.patch.object(train_script.max_logging, "log", side_effect=logged.append):
      v7x = [_FakeChipDevice(coords=(x, y, 0)) for x in range(2) for y in range(2) for _ in range(2)]
      self.assertEqual(count_chips(v7x), 4, "two TensorCores per v7x chip are one chip")
      multislice = [_FakeChipDevice(coords=(0, 0, 0), slice_index=s) for s in range(3)]
      self.assertEqual(count_chips(multislice), 3, "the same coords on different slices are different chips")
      self.assertEqual(logged, [], "devices with coords are counted without a warning")

      # The fallback is right on CPU and GPU but blind to shared chips, so it says so, once.
      self.assertEqual(count_chips([_FakeChipDevice(), _FakeChipDevice(), _FakeChipDevice()]), 3)
      self.assertLen(logged, 1, "one warning per fallback, not one per device")
      self.assertIn("WARNING", logged[0])
      self.assertIn("counted as one chip", logged[0])
      self.assertEqual(count_chips(jax.devices()), jax.device_count())
      self.assertLen(logged, 2, "CPU devices carry no coords")


# ---------------------------------------------------------------------------------------
# 2. Tunix's own construction, worker, GRPO loss, batch assembly and log-prob scoring.
# ---------------------------------------------------------------------------------------

# Token ids. The random draws below start above both, so neither appears by accident.
_PAD_ID = 0
_EOS_ID = 1
_PROMPT_LEN = 12
_RESPONSE_LEN = 16
_NUM_GENERATIONS = 4
_MINI_BATCH = 2  # prompt groups per optimizer update
_MICRO_BATCH = 4  # sequences per fwd_bwd: 8 trajectories = 2 micro-batches per update

# Every dimension of qwen3-0.6b overridden down to a toy. A real HF_MODEL_CONFIGS key is
# required: `TunixMaxTextAdapter` looks the model up there. Passed the way a Tunix run passes
# extra MaxText flags (`extra_flags` on current Tunix, or `MAXTEXT_EXTRA_FLAGS` on older builds).
_TUNIX_EXTRA_FLAGS = " ".join(
    [
        "override_model_config=true",
        "base_emb_dim=32",
        "base_num_query_heads=2",
        "base_num_kv_heads=2",
        "head_dim=16",
        "base_mlp_dim=64",
        "base_num_decoder_layers=1",
        "vocab_size=32",
        "enable_dropout=false",
        "log_config=false",
    ]
)


class TunixPathTest(_MULTI_DEVICE_BASE):
  """The engine as Tunix's maxtext trainer path builds and drives it.

  Mirrors, with Tunix's own functions wherever they import:
  `run_trainer_node.py::_create_maxtext_trainer_factory` (config, mesh, engine factory),
  `run_trainer_node.py` (`TrainerWorker(..., execution_context=mesh)`),
  `distributed_rl_engine.py::configure` (`with_loss_fn(algo.loss_fn(), has_aux=True)` and
  `with_gen_model_input_fn(algo.build_gen_model_input_fn(pad_id, eos_id))`), and the
  orchestrator's `payload_builder.create_trainer_payloads` -> `PaddedBatchAssembler.feed`.
  """

  def _worker(
      self,
      *,
      base_output_directory: str | None = None,
      checkpoint_save_interval_steps: int | None = None,
      extra_flags: tuple[str, ...] = (),
  ):
    """A `TrainerWorker` around the engine, built exactly as `run_trainer_node.py` builds it."""
    # pylint: disable=import-outside-toplevel
    from tunix.rl.infra.worker import trainer_worker
    from tunix.utils import maxtext_utils as tunix_maxtext_utils

    sig_params = inspect.signature(tunix_maxtext_utils.build_maxtext_config).parameters
    all_extra_flags = list(_TUNIX_EXTRA_FLAGS.split()) + list(extra_flags)
    build_kwargs: dict[str, Any] = {}
    if checkpoint_save_interval_steps is not None:
      if "checkpoint_save_interval_steps" in sig_params:
        build_kwargs["checkpoint_save_interval_steps"] = checkpoint_save_interval_steps
      elif checkpoint_save_interval_steps > 0:
        all_extra_flags.extend(["enable_checkpointing=True", f"checkpoint_period={checkpoint_save_interval_steps}"])
      else:
        all_extra_flags.append("enable_checkpointing=False")
    if "extra_flags" in sig_params:
      build_kwargs["extra_flags"] = tuple(all_extra_flags)
      env_patch = {}
    else:
      env_patch = {"MAXTEXT_EXTRA_FLAGS": " ".join(all_extra_flags)}
    with mock.patch.dict(os.environ, env_patch):
      config = tunix_maxtext_utils.build_maxtext_config(
          model_name="qwen3-0.6b",
          worker_id="engine_tunix",
          train_micro_batch_size=_MICRO_BATCH,
          mesh_fsdp=_REQUIRED_DEVICES,
          num_devices=jax.device_count(),
          max_prompt_length=_PROMPT_LEN,
          max_response_length=_RESPONSE_LEN,
          # Large enough to move bf16 weights, which the live-weights check below relies on: at
          # Tunix's 1e-5 default an Adam step on bf16 weights mostly rounds back to the same value.
          learning_rate=1e-2,
          base_output_directory=base_output_directory or self.create_tempdir().full_path,
          gradient_accumulation_steps=_MINI_BATCH * _NUM_GENERATIONS // _MICRO_BATCH,
          **build_kwargs,
      )
    self.assertEqual(config.vocab_size, 32, "Tunix extra-flag overrides did not apply to build_maxtext_config")
    mesh = tunix_maxtext_utils.create_maxtext_mesh(config)

    def factory():
      return tunix_maxtext_utils.create_maxtext_engine(
          config, mesh=mesh, tokenizer_pad_id=_PAD_ID, wrap_with_tunix_adapter=True
      )

    return trainer_worker.TrainerWorker(trainer_factory=factory, execution_context=mesh), config

  def _grpo_config(self):
    """Tunix's `GRPOConfig` for this suite's group size."""
    # pylint: disable=import-outside-toplevel
    from tunix.rl.algo import algorithm_config

    grpo_config = algorithm_config.GRPOConfig(num_generations=_NUM_GENERATIONS, beta=0.0)
    # Not a constructor argument: Tunix's RL program sets it from its generation arguments.
    grpo_config.temperature = 1.0
    return grpo_config

  def _assembled_batches(self, algo_config, vocab: int):
    """Two prompt groups of rollouts, through `payload_builder` and the padded assembler."""
    # pylint: disable=import-outside-toplevel
    from tunix.rl.common import datatypes
    from tunix.rl.infra.orchestrator import batch_assembly
    from tunix.rl.infra.orchestrator import payload_builder

    rng = np.random.default_rng(0)
    assembler = batch_assembly.PaddedBatchAssembler(
        batch_size=_MICRO_BATCH,
        max_prompt_length=_PROMPT_LEN,
        max_response_length=_RESPONSE_LEN,
        pad_id=_PAD_ID,
        num_generations=_NUM_GENERATIONS,
        mini_batch_size=_MINI_BATCH,
    )
    batches = []
    for group in range(_MINI_BATCH):
      prompt = rng.integers(2, vocab, size=10 + group).astype(np.int32)
      items = []
      for g in range(_NUM_GENERATIONS):
        length = 9 + 2 * g
        completion = rng.integers(2, vocab, size=length).astype(np.int32)
        # Agentic-style mask: assistant tokens scored, an environment turn in the middle not.
        mask = np.ones(length, np.float32)
        mask[3:5] = 0.0
        items.append(
            datatypes.TrajectoryItem(
                prompt_id=f"p{group}",
                group_index=g,
                traj={
                    "prompt_tokens": prompt,
                    "conversation_tokens": completion,
                    "conversation_masks": mask,
                    "old_logprobs": np.full(length, -math.log(vocab), np.float32),
                },
            )
        )
      # Mixed rewards, so the GRPO advantages are non-zero and the gradient is live.
      payloads = payload_builder.create_trainer_payloads(items, rewards=[1.0, 0.0, 1.0, 0.0], algo_config=algo_config)
      batches.extend(list(assembler.feed(payloads)))
    return batches

  def _logps(self, worker, payload):
    """Scores `payload`'s tokens through `TrainerWorker.per_token_logps`, as the orchestrator does."""
    # pylint: disable-next=g-import-not-at-top,import-outside-toplevel
    from tunix.rl.common import datatypes

    response = worker.per_token_logps(
        datatypes.LogprobsRequest(
            prompt_tokens=np.asarray(payload.prompt_ids),
            completion_tokens=np.asarray(payload.completion_ids),
            temperature=1.0,
            model_role="actor",
            pad_id=_PAD_ID,
            eos_id=_EOS_ID,
        )
    )
    return np.asarray(response.per_token_logps)

  def _configured_worker(
      self,
      *,
      base_output_directory: str | None = None,
      checkpoint_save_interval_steps: int | None = None,
      extra_flags: tuple[str, ...] = (),
  ):
    """A worker configured as `DistributedRLEngine.configure_worker` leaves it, plus its batches."""
    # pylint: disable=import-outside-toplevel
    from tunix.rl.algo import algo_core
    from tunix.rl.algo import function_registry

    self.assertEqual(flax_spmd.get_logical_axis_rules(), (), "the test itself must not bind rules")
    worker, config = self._worker(
        base_output_directory=base_output_directory,
        checkpoint_save_interval_steps=checkpoint_save_interval_steps,
        extra_flags=extra_flags,
    )
    self.addCleanup(worker.stop)
    # `initialize` is what runs the trainer factory.
    worker.initialize()
    engine = worker._trainer  # pylint: disable=protected-access
    self.assertEqual(type(engine.model).__name__, "TunixMaxTextAdapter")
    self.assertEqual(config.gradient_accumulation_steps, 2)
    algo_config = self._grpo_config()
    worker.with_loss_fn(function_registry.get_policy_loss_fn(algo_config.policy_loss_fn), has_aux=True)
    worker.with_gen_model_input_fn(algo_core.build_gen_model_input_fn(algo_config, pad_id=_PAD_ID, eos_id=_EOS_ID))
    # Tunix's worker lifecycle compiles with no dummy data; the engine defers to the first batch.
    worker.compile()

    batches = self._assembled_batches(algo_config, config.vocab_size)
    self.assertLen(batches, 2)
    self.assertEqual([b.is_final_batch for b in batches], [False, True])
    payload = batches[0].payload
    self.assertEqual(np.asarray(payload.prompt_ids).shape, (_MICRO_BATCH, _PROMPT_LEN))
    self.assertEqual(np.asarray(payload.completion_ids).shape, (_MICRO_BATCH, _RESPONSE_LEN))
    return worker, engine, batches

  def _check_tracker(self, engine, payload) -> tuple[int, int]:
    """Checks the unbound-read tracker on one traced forward, with and without the engine's rules.

    With nothing bound the forward must register unbound reads; inside the engine's own
    `_sharding_ctx` it must register none. Returns both counts.
    """
    tokens = jnp.concatenate([jnp.asarray(payload.prompt_ids), jnp.asarray(payload.completion_ids)], axis=-1)
    positions = jnp.broadcast_to(jnp.arange(tokens.shape[-1], dtype=jnp.int32), tokens.shape)
    unbound, bound = UnboundRulesTracker(), UnboundRulesTracker()

    # Tracing resolves the logical axes, so an abstract evaluation reads the rules without running the forward.
    def forward(model):
      return model(tokens, positions, None, None)

    with unbound.watching():
      nnx.eval_shape(forward, engine.model)
    with bound.watching(), engine._sharding_ctx():  # pylint: disable=protected-access
      nnx.eval_shape(forward, engine.model)
    self.assertGreater(unbound.total(), 0, "a forward with no rules bound must register unbound reads")
    self.assertEqual(bound.total(), 0, f"a forward inside _sharding_ctx found no rules: {bound.top()}")
    return unbound.total(), bound.total()

  def test_grpo_train_and_score_logps(self):
    # pylint: disable-next=g-import-not-at-top,import-outside-toplevel
    from tunix.rl.common import datatypes

    worker, engine, batches = self._configured_worker()
    payload = batches[0].payload
    unbound_reads_without_rules, unbound_reads_with_rules = self._check_tracker(engine, payload)

    train_tracker, score_tracker, eval_tracker = UnboundRulesTracker(), UnboundRulesTracker(), UnboundRulesTracker()
    with score_tracker.watching():
      before = self._logps(worker, payload)
    with eval_tracker.watching():
      worker.run_eval([payload])
    with train_tracker.watching():
      for batch in batches:
        worker.fwd_bwd(datatypes.TrainRequest(payload=batch.payload))
      update_out = worker.update()
      if isinstance(update_out, tuple):
        train_step, metrics = update_out
      else:
        train_step = update_out
        metrics = engine.get_metrics()
    with score_tracker.watching():
      after = self._logps(worker, payload)

    # Nothing but the engine binds rules here, so a read that finds none is a call path that
    # does not bind them.
    self.assertEqual(eval_tracker.total(), 0, f"eval_step traced without rules: {eval_tracker.top()}")
    self.assertEqual(train_tracker.total(), 0, f"fwd_bwd/update traced without rules: {train_tracker.top()}")
    self.assertEqual(score_tracker.total(), 0, f"per_token_logps traced without rules: {score_tracker.top()}")
    self.assertEqual(train_step, 1)
    loss = metrics.weighted_metrics["loss"]
    loss_value = float(np.sum(loss.unreduced_sum) / np.sum(loss.denominator))
    grad_norm = float(np.asarray(metrics.scalar_metrics["gradient_norm"])[-1])
    self.assertTrue(math.isfinite(loss_value), loss_value)
    self.assertTrue(math.isfinite(grad_norm) and grad_norm > 0.0, f"a live GRPO gradient, got {grad_norm}")

    completion_mask = np.asarray(payload.completion_mask) > 0
    for name, logps in (("before", before), ("after", after)):
      self.assertEqual(logps.shape, (_MICRO_BATCH, _RESPONSE_LEN), name)
      self.assertTrue(np.all(np.isfinite(logps)), name)
      self.assertTrue(np.all(logps[completion_mask] <= 1e-6), f"{name}: log-probs must be <= 0")
    # Scored with the trainer's *live* weights: one update later the same tokens score differently.
    moved = float(np.max(np.abs(after - before)[completion_mask]))
    self.assertGreater(moved, 0.0, "per_token_logps did not see the update")

    _measure(
        suite="tunix",
        loss=f"{loss_value:.6f}",
        grad_norm=f"{grad_norm:.6f}",
        logps_mean_before=f"{float(np.mean(before[completion_mask])):.6f}",
        logps_max_move=f"{moved:.3e}",
        unbound_reads_eval=eval_tracker.total(),
        unbound_reads_train=train_tracker.total(),
        unbound_reads_scoring=score_tracker.total(),
        unbound_reads_without_rules=unbound_reads_without_rules,
        unbound_reads_with_rules=unbound_reads_with_rules,
    )

  def _run_train_step(self, worker, engine, batches):
    """Runs one gradient-accumulated update step on `worker` and returns `(train_step, metrics)`."""
    # pylint: disable-next=g-import-not-at-top,import-outside-toplevel
    from tunix.rl.common import datatypes

    for batch in batches:
      worker.fwd_bwd(datatypes.TrainRequest(payload=batch.payload))
    update_out = worker.update()
    if isinstance(update_out, tuple):
      return update_out
    return update_out, engine.get_metrics()

  def _assert_dispatch_window_restores(self, metadata, *, expected_committed, expected_skipped, next_batch):
    """Verifies `DispatchWindow.restore_checkpoint_metadata` when available in installed Tunix."""
    try:
      # pylint: disable-next=g-import-not-at-top,import-outside-toplevel
      from tunix.rl.common import dispatch_window
    except ImportError:
      return
    window = dispatch_window.DispatchWindow(
        max_staleness=1,
        next_batch_fn=lambda: next_batch,
        full_batch_size=_MINI_BATCH,
        out_of_order_resume=True,
    )
    self.assertTrue(window.restore_checkpoint_metadata(metadata))
    self.assertEqual(window.committed_prompt_ids, expected_committed)
    self.assertEqual(window.skipped_prompt_ids, expected_skipped)

  def _resume_latest_on_worker(self, worker_c, expected_meta):
    """Restores the latest checkpoint via `DistributedRLEngine`, or directly on older Tunix pins."""
    try:
      # pylint: disable=g-import-not-at-top,import-outside-toplevel
      from tunix.rl.common import datatypes
      from tunix.rl.infra.orchestrator import distributed_rl_engine
      from tunix.rl.infra.orchestrator import worker_registry
      from tunix.rl.infra.worker import remote_execution
      # pylint: enable=g-import-not-at-top,import-outside-toplevel
    except ImportError:
      datatypes = None

    if datatypes is None:
      restored_meta = worker_c.restore_checkpoint()
      self.assertEqual(restored_meta, expected_meta)
      return

    registry = worker_registry.WorkerRegistry()
    handle = remote_execution.InProcessActorHandle(remote_execution.InProcessRemoteExecutionServer(worker_c))
    registry.register_handle("trainer-c", [datatypes.Role.ACTOR], handle)
    self.assertTrue(
        registry.set_status(
            "trainer-c",
            worker_registry.AdmissionStatus.ACTIVE,
            expected_handle=handle,
            expected_status=worker_registry.AdmissionStatus.REGISTERED,
        )
    )

    async def _run_resume():
      rl_engine = distributed_rl_engine.DistributedRLEngine(registry=registry)
      try:
        restored_step = await rl_engine.resume_from_checkpoint(role=datatypes.Role.ACTOR)
        return restored_step, rl_engine._policy_version, rl_engine.restored_checkpoint_metadata  # pylint: disable=protected-access
      finally:
        await rl_engine.close()
        await handle.close()

    restored_step, policy_version, restored_meta = asyncio.run(_run_resume())
    self.assertEqual(restored_step, expected_meta["global_step"])
    self.assertEqual(policy_version, expected_meta["policy_version"])
    self.assertEqual(restored_meta, expected_meta)
    self._assert_dispatch_window_restores(
        restored_meta,
        expected_committed=set(expected_meta["committed_prompt_ids"]),
        expected_skipped=set(expected_meta["skipped_prompt_ids"]),
        next_batch=restored_step,
    )

  def test_grpo_checkpoint_save_and_resume(self):
    """Verifies explicit-step and latest-step checkpoint resume across Tunix TrainerWorker restarts."""
    output_dir = self.create_tempdir().full_path
    ckpt_flags = ("async_checkpointing=false", "save_checkpoint_on_completion=false")

    # Worker A: uninterrupted 2-step reference run saving RLProgram-shaped metadata at steps 1 and 2.
    worker_a, engine_a, batches = self._configured_worker(
        base_output_directory=output_dir,
        checkpoint_save_interval_steps=1,
        extra_flags=ckpt_flags,
    )
    payload = batches[0].payload
    step1_meta = {
        "step": 1,
        "global_step": 1,
        "policy_version": 1,
        "num_rollouts": _MINI_BATCH * _NUM_GENERATIONS,
        "num_microbatches": len(batches),
        "committed_prompt_ids": ["p0", "p1"],
        "skipped_prompt_ids": ["p_drop"],
        "resume_skip_count": 0,
    }
    # Distinct policy_version != step verifies the off-policy resume branch rather than fallback.
    step2_meta = {
        "step": 2,
        "global_step": 2,
        "policy_version": 5,
        "num_rollouts": _MINI_BATCH * _NUM_GENERATIONS,
        "num_microbatches": len(batches),
        "committed_prompt_ids": ["p0", "p1", "p2", "p3"],
        "skipped_prompt_ids": ["p_drop"],
        "resume_skip_count": 0,
    }
    try:
      step1, _ = self._run_train_step(worker_a, engine_a, batches)
      self.assertEqual(step1, 1)
      step1_params = _flat_params(engine_a.model)
      worker_a.save_checkpoint(metadata=step1_meta)

      step2, _ = self._run_train_step(worker_a, engine_a, batches)
      self.assertEqual(step2, 2)
      step2_params = _flat_params(engine_a.model)
      self.assertGreater(_max_diff(step2_params, step1_params)[0], 0.0)
      step2_logps = self._logps(worker_a, payload)
      worker_a.save_checkpoint(metadata=step2_meta)
    finally:
      worker_a.stop()

    # Worker B: fresh init must not auto-restore; explicit step=1 restore must match uninterrupted step 2.
    worker_b, engine_b, _ = self._configured_worker(
        base_output_directory=output_dir,
        checkpoint_save_interval_steps=1,
        extra_flags=ckpt_flags,
    )
    try:
      self.assertEqual(engine_b.train_step, 0)
      self.assertGreater(_max_diff(_flat_params(engine_b.model), step1_params)[0], 0.0)

      restored_step1_meta = worker_b.restore_checkpoint(step=1)
      self.assertEqual(restored_step1_meta, step1_meta)
      self.assertEqual(engine_b.train_step, 1)
      self.assertEqual(_max_diff(_flat_params(engine_b.model), step1_params)[0], 0.0)
      self._assert_dispatch_window_restores(
          restored_step1_meta,
          expected_committed={"p0", "p1"},
          expected_skipped={"p_drop"},
          next_batch=1,
      )

      resumed_step2, _ = self._run_train_step(worker_b, engine_b, batches)
      self.assertEqual(resumed_step2, 2)
      self.assertLessEqual(_max_diff(_flat_params(engine_b.model), step2_params)[0], 1e-5)
      np.testing.assert_allclose(self._logps(worker_b, payload), step2_logps, rtol=1e-5, atol=1e-5)
    finally:
      worker_b.stop()

    # Worker C: latest restore (step=None) through DistributedRLEngine.resume_from_checkpoint().
    worker_c, engine_c, _ = self._configured_worker(
        base_output_directory=output_dir,
        checkpoint_save_interval_steps=1,
        extra_flags=ckpt_flags,
    )
    try:
      self.assertEqual(engine_c.train_step, 0)
      self._resume_latest_on_worker(worker_c, step2_meta)
      self.assertEqual(engine_c.train_step, 2)
      self.assertEqual(_max_diff(_flat_params(engine_c.model), step2_params)[0], 0.0)
    finally:
      worker_c.stop()


# ---------------------------------------------------------------------------------------
# 3. Parity with pre_train/train.py's train_step.
# ---------------------------------------------------------------------------------------


class TrainPyParityTest(_MULTI_DEVICE_BASE):
  """The engine against `pre_train/train.py`'s jitted `train_step`: same model, data and initial state.

  Both paths use SGD with a constant learning rate and no clipping, so the parameters after N
  steps are `p0 - lr * sum(grads)` and a gradient difference reaches them linearly. (Adam
  normalises each element by its own magnitude, which hides a relative gradient error at step
  one, so it gets a single case.) train.py's state is a copy of the engine's, taken before
  either trains. Micro-batch k of a G-step update is rows `k::G` of the global batch, the split
  `gradient_accumulation.py` makes, and sequence lengths are ragged (see `_lm_batch`).

  Every case bounds the largest per-step relative loss difference by 1e-5, and
  `update_rel = ||dp_engine - dp_train_py|| / ||dp_train_py||` over the whole tree after
  `_STEPS` steps (`dp = p_final - p0`) by 1e-4 with float32 gradients and 3e-4 with bfloat16
  ones. The forward pass is float32 and the parameters differ by a fraction of one update, so
  for bfloat16 gradients it is the update gate that checks the order of the cast.

  train.py sums micro-batch gradients in the parameters' dtype (`gradient_accumulation.py`
  accumulates into `zeros_like` of them), divides by the token count, and then casts float32
  leaves to `grad_dtype`. With float32 weights and gradients, or bfloat16 weights and bfloat16
  gradients, both sides accumulate and update in the same dtype.
  """

  _STEPS = 2
  _LR = 0.1

  def _cfg(self, name: str, **overrides):
    """The tiny dense model with the SGD setup described in the class docstring."""
    # pylint: disable-next=import-outside-toplevel
    from maxtext.configs import pyconfig

    fields = {
        "opt_type": "sgd",
        "learning_rate": self._LR,
        "warmup_steps_fraction": 0.0,
        "learning_rate_final_fraction": 1.0,
        "gradient_clipping_threshold": 0.0,
        "steps": self._STEPS,
        "remat_policy": "none",
    }
    fields.update(overrides)
    return pyconfig.initialize(_argv(name, self.create_tempdir().full_path, _dense_overrides(**fields)))

  def _run(self, name: str, **overrides) -> dict[str, float]:
    """Trains the same model on the same data through train.py and the engine; returns the gaps."""
    # pylint: disable=import-outside-toplevel
    from maxtext.training_engine import maxtext_engine
    from maxtext.utils import maxtext_utils

    cfg = self._cfg(name, **overrides)
    num_micro = cfg.gradient_accumulation_steps
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    engine = maxtext_engine.MaxTextTrainingEngine(cfg, mesh=mesh)

    # train.py's state: a copy of the engine's, taken before either side trains.
    graphdef, state = nnx.split(engine.state)
    state_mesh_shardings = _state_shardings(state, mesh)
    state = jax.device_put(_copy_arrays(state), state_mesh_shardings)
    p_train_step, data_sharding = _jit_train_py_step(cfg, mesh, graphdef, state, state_mesh_shardings)
    p0 = _flat_params(engine.state.model)

    micro_rows = int(cfg.micro_batch_size_to_train_on)
    engine_losses, train_losses, denominators = [], [], []
    for step in range(self._STEPS):
      global_batch = _lm_batch(micro_rows * num_micro, cfg.max_target_length, cfg.vocab_size, seed=step)
      micro_batches = [{k: v[m::num_micro] for k, v in global_batch.items()} for m in range(num_micro)]
      denominators.extend(int(np.sum(mb["targets_segmentation"] != 0)) for mb in micro_batches)

      # pre_train/train.py, in the context its training loop calls it under (train.py `train_loop`).
      with jax.set_mesh(mesh), flax_spmd.logical_axis_rules(cfg.logical_axis_rules):
        state, metrics = p_train_step(state, jax.device_put(global_batch, data_sharding))
      train_losses.append(float(metrics["scalar"]["learning/loss"]))

      # The engine, as its callers drive it: no context at all.
      if step == 0:
        engine.compile(micro_batches[0])
      for micro_batch in micro_batches:
        engine.fwd_bwd(micro_batch)
      engine.update()
      loss = engine.get_metrics().weighted_metrics["loss"]
      engine_losses.append(float(np.sum(loss.unreduced_sum) / np.sum(loss.denominator)))

    # Precondition: with every denominator a power of two the bf16 cases could not see the cast
    # order (see `_lm_batch`).
    self.assertTrue(any(d & (d - 1) for d in denominators), f"every denominator is a power of two: {denominators}")
    p_engine = _flat_params(engine.state.model)
    p_train = _flat_params(nnx.merge(graphdef, state).model)
    self.assertEqual(set(p_engine), set(p_train))
    loss_rel = max(abs(e - t) / abs(t) for e, t in zip(engine_losses, train_losses))
    max_abs, max_rel = _max_diff(p_engine, p_train)
    result = {
        "loss_rel": loss_rel,
        "update_rel": _update_rel(p0, p_engine, p_train),
        "param_max_abs": max_abs,
        "param_max_rel": max_rel,
    }
    _measure(
        suite="parity",
        case=name,
        engine_losses=",".join(f"{l:.7f}" for l in engine_losses),
        train_losses=",".join(f"{l:.7f}" for l in train_losses),
        **{k: f"{v:.3e}" for k, v in result.items()},
    )
    engine.close()
    return result

  def _check(self, result, update_gate):
    """The loss at every step within 1e-5 relative, and the update within `update_gate`."""
    self.assertLessEqual(result["loss_rel"], 1e-5, result)
    self.assertLessEqual(result["update_rel"], update_gate, result)

  def test_float32_grads_one_micro_batch(self):
    self._check(self._run("parity_fp32_g1", grad_dtype="float32", gradient_accumulation_steps=1), 1e-4)

  def test_float32_grads_two_micro_batches(self):
    self._check(self._run("parity_fp32_g2", grad_dtype="float32", gradient_accumulation_steps=2), 1e-4)

  def test_float32_grads_two_micro_batches_adamw(self):
    """Within the gate but not exact, unlike the two-micro-batch SGD cases.

    XLA can fold train.py's accumulating add into the token embedding's gradient scatter-add, while
    the engine's `accumulate` adds in source order, and Adam's per-element normalization magnifies
    that rounding difference on elements whose gradients are near zero. It is not a reason to loosen
    the gate.
    """
    self._check(
        self._run("parity_fp32_g2_adamw", grad_dtype="float32", gradient_accumulation_steps=2, opt_type="adamw"), 1e-4
    )

  def test_bfloat16_weights_default_accumulation(self):
    self._check(
        self._run("parity_bf16w_g2", weight_dtype="bfloat16", grad_dtype="bfloat16", gradient_accumulation_steps=2),
        3e-4,
    )


# ---------------------------------------------------------------------------------------
# 4. MoE load-balancing loss under gradient accumulation.
# ---------------------------------------------------------------------------------------


class MoeLoadBalanceTest(_MULTI_DEVICE_BASE):
  """How train.py's accumulation path and the engine weight the MoE load-balancing loss.

  `loss_fn` returns `xent_sum + moe_lb_loss * total_weights` (`_add_aux_loss`), and gradient
  accumulation divides the summed gradient by the total token count, so each micro-batch's lb is
  weighted by its token share. Both G=2 paths are expected to agree with the lb loss on as well
  as off.

  Each path takes one SGD step at lb weight 0 and `_LB_WEIGHT`, with `g = (p0 - p1) / lr`. The
  test asserts that the gradients are finite, that the lb loss reaches the router, and that the
  two G=2 paths agree with it off and on.
  """

  _LR = 0.1
  _LB_WEIGHT = 0.01

  def _cfg(self, name, **overrides):
    """A tiny qwen3 MoE (4 experts, top-2) on the dense-matmul path, trained with plain SGD."""
    # pylint: disable-next=import-outside-toplevel
    from maxtext.configs import pyconfig

    fields = _dense_overrides(
        model_name="qwen3-30b-a3b",
        override_model_config=True,
        base_emb_dim=32,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        head_dim=16,
        base_mlp_dim=64,
        base_moe_mlp_dim=32,
        base_num_decoder_layers=1,
        vocab_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        sparse_matmul=False,
        megablox=False,
        opt_type="sgd",
        learning_rate=self._LR,
        warmup_steps_fraction=0.0,
        learning_rate_final_fraction=1.0,
        gradient_clipping_threshold=0.0,
        grad_dtype="float32",
        steps=1,
        remat_policy="none",
    )
    fields.update(overrides)
    return pyconfig.initialize(_argv(name, self.create_tempdir().full_path, fields))

  def _router_grads(self, lb_weight: float) -> tuple[dict[str, dict[str, np.ndarray]], int]:
    """Router gradients of the engine (G=2) and train.py (G=2), and the batch's token count.

    The gradients are `{path name: {router param: gradient}}`.
    """
    # pylint: disable=import-outside-toplevel
    from maxtext.training_engine import maxtext_engine
    from maxtext.utils import maxtext_utils

    cfg = self._cfg("moe_lb_engine", gradient_accumulation_steps=2, load_balance_loss_weight=lb_weight)
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    engine = maxtext_engine.MaxTextTrainingEngine(cfg, mesh=mesh)
    graphdef, state0 = nnx.split(engine.state)
    state_mesh_shardings = _state_shardings(state0, mesh)
    state0 = _copy_arrays(state0)
    p0 = _flat_params(engine.state.model)
    rows = int(cfg.micro_batch_size_to_train_on)
    global_batch = _lm_batch(2 * rows, cfg.max_target_length, cfg.vocab_size, seed=0)

    grads = {}
    state = jax.device_put(_copy_arrays(state0), state_mesh_shardings)
    step, data_sharding = _jit_train_py_step(cfg, mesh, graphdef, state, state_mesh_shardings)
    with jax.set_mesh(mesh), flax_spmd.logical_axis_rules(cfg.logical_axis_rules):
      state, _ = step(state, jax.device_put(global_batch, data_sharding))
    p1 = _flat_params(nnx.merge(graphdef, state).model)
    grads["train_py_g2"] = {k: (v - p1[k]) / self._LR for k, v in p0.items()}
    del step, state, p1
    jax.clear_caches()

    micro_batches = [{k: v[m::2] for k, v in global_batch.items()} for m in range(2)]
    shares = [int(np.sum(mb["targets_segmentation"] != 0)) for mb in micro_batches]
    self.assertNotEqual(shares[0], shares[1], f"equal token shares cannot tell token-share from 1/G weighting: {shares}")
    engine.compile(micro_batches[0])
    for micro_batch in micro_batches:
      engine.fwd_bwd(micro_batch)
    engine.update()
    p1 = _flat_params(engine.state.model)
    grads["engine_g2"] = {k: (v - p1[k]) / self._LR for k, v in p0.items()}
    engine.close()
    total_weights = int(np.sum(global_batch["targets_segmentation"] != 0))
    router = [k for k in p0 if "gate" in k and "moe" in k.lower()] or [k for k in p0 if "gate" in k]
    return {label: {k: g[k] for k in router} for label, g in grads.items()}, total_weights

  @staticmethod
  def _norm(tree) -> float:
    return math.sqrt(sum(float(np.sum(v**2)) for v in tree.values()))

  @staticmethod
  def _diff(a, b) -> dict:
    return {k: a[k] - b[k] for k in a}

  def test_load_balance_loss_weighting(self):
    off, _ = self._router_grads(0.0)
    on, total_weights = self._router_grads(self._LB_WEIGHT)
    self.assertTrue(on["engine_g2"], "found no router parameters to measure")
    for state_name, grads in (("off", off), ("on", on)):
      for label, tree in grads.items():
        self.assertTrue(all(np.all(np.isfinite(v)) for v in tree.values()), f"{state_name}/{label}")

    off_rel = self._norm(self._diff(off["engine_g2"], off["train_py_g2"])) / self._norm(off["train_py_g2"])
    self.assertLessEqual(off_rel, 1e-4, f"engine and train.py disagree with lb loss off: {off_rel}")

    lb_delta_train_py = self._diff(on["train_py_g2"], off["train_py_g2"])
    lb_delta_norm = self._norm(lb_delta_train_py)
    self.assertGreater(lb_delta_norm, 0.0, "the lb loss does not reach the router, so this checks nothing")

    lb_engine = self._diff(on["engine_g2"], off["engine_g2"])
    lb_rel = self._norm(self._diff(lb_engine, lb_delta_train_py)) / lb_delta_norm
    self.assertLessEqual(lb_rel, 1e-3, f"engine and train.py weight the lb loss differently: {lb_rel}")

    norms = {label: self._norm(tree) for label, tree in on.items()}
    total_rel = self._norm(self._diff(on["engine_g2"], on["train_py_g2"])) / self._norm(on["train_py_g2"])
    # With the lb loss on, the engine weights it as train.py's accumulation path does.
    self.assertLessEqual(total_rel, 1e-4, f"engine and train.py weight the lb loss differently: {total_rel}")
    _measure(
        suite="moe_lb",
        router_params=len(on["engine_g2"]),
        total_weights=total_weights,
        grad_norm_engine_g2=f"{norms['engine_g2']:.4e}",
        grad_norm_train_py_g2=f"{norms['train_py_g2']:.4e}",
        lb_delta_norm_train_py_g2=f"{lb_delta_norm:.4e}",
        ratio_engine_over_train_py_g2=f"{norms['engine_g2'] / max(norms['train_py_g2'], 1e-30):.3f}",
        router_grad_rel_diff_off=f"{off_rel:.3e}",
        router_grad_rel_diff_engine_vs_train_py_g2=f"{total_rel:.3e}",
    )


def _main(argv):
  """Runs the standalone training engine test suites inside the child subprocess."""
  _names = argv[1:] or list(_SUITES)
  if jax.device_count() < _REQUIRED_DEVICES:
    raise SystemExit(
        f"needs {_REQUIRED_DEVICES} devices, got {jax.device_count()}; run this through pytest, which sets "
        f"XLA_FLAGS=--xla_force_host_platform_device_count={_REQUIRED_DEVICES}"
    )
  _loader = unittest.defaultTestLoader
  _runner = unittest.TextTestRunner(verbosity=2)
  ran = 0
  for name in _names:
    for case in _loader.loadTestsFromTestCase(globals()[name]):
      res = _runner.run(case)
      jax.clear_caches()
      if not res.wasSuccessful():
        sys.exit(1)
      ran += res.testsRun - len(res.skipped)
  print(f"{_SENTINEL} ran={ran}")


if __name__ == "__main__":
  if _IN_CHILD:
    app.run(_main, argv=sys.argv)
  else:
    absltest.main()
