# Copyright 2026 Google LLC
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

"""Ahead-of-time compilation tests for `base_engine_compile` and `memory_report`.

`training_engine/base_engine_compile.py` reports a configuration's cost and peak memory from
shapes alone, with no weights and no hardware. That report is worth only the claim behind it --
that the kernels it compiled are the kernels training will run -- and `AbstractMaxTextEngine`
reaches them differently: it traces its optimizer moments rather than allocating them, and
derives their shardings by propagation rather than off real arrays.

So these tests compare the optimized HLO of all three kernels against a live `PreTrainingEngine`
that has actually stepped. `test_the_comparison_can_fail` guards the vacuous case.

The multi-device parity and Zero-1 memory-report tests run via `cpu_mesh_child.run_phase` on a
four-device CPU mesh (in-process when four CPU devices are already present, as in CPU CI, or in a
fresh child process per phase otherwise).
"""

# Every `_engine._private` below reads a member of the class under test from its own test.
# pylint: disable=protected-access

import contextlib
import functools
import io
import json
import os
import re
import subprocess
import sys
import types
from typing import Any
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec as P
from maxtext.configs import maxtext_engine_types
from maxtext.configs import pyconfig
from maxtext.trainers.pre_train import train_compile as pre_train_compile
from maxtext.training_engine import engine_kernels
from maxtext.training_engine import base_engine_compile
from maxtext.training_engine import maxtext_engine_compile
from maxtext.training_engine import memory_report
from maxtext.training_engine import pretrain_engine
from maxtext.utils import maxtext_utils
from tests.utils import cpu_mesh_child
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import pytest

_REQUIRED_DEVICES = 4

_MIB = 2**20
_GIB = 2**30
_FLOAT32_BYTES = 4

# Two ways, so that a sharded leaf's per-device bytes differ from its global ones. Abstract, so no
# second device is needed: `shard_shape` and `memory_kind` are all the report reads off a sharding.
_MESH = AbstractMesh((2,), ("data",), axis_types=(AxisType.Explicit,))


def _make_test_case(cls: type[Any]) -> type[parameterized.TestCase]:
  """Materializes a plain test-method class as a `parameterized.TestCase` without module-level collection."""
  namespace = {k: v for k, v in cls.__dict__.items() if k not in ("__dict__", "__weakref__")}
  bases = tuple(b for b in cls.__bases__ if b is not object) + (parameterized.TestCase,)
  return parameterized.TestGeneratorMetaclass(cls.__name__, bases, namespace)


def _run_classes(*classes: type[Any]) -> None:
  """Runs one or more test classes on the active 4-device CPU mesh, raising on any failure."""
  if jax.device_count() < _REQUIRED_DEVICES:
    raise AssertionError(
        f"needs {_REQUIRED_DEVICES} devices, got {jax.device_count()}; run this through pytest or "
        f"set XLA_FLAGS=--xla_force_host_platform_device_count={_REQUIRED_DEVICES}"
    )
  loader = unittest.defaultTestLoader
  suite = unittest.TestSuite(loader.loadTestsFromTestCase(_make_test_case(cls)) for cls in classes)
  result = unittest.TextTestRunner(verbosity=2).run(suite)
  if not result.wasSuccessful():
    raise AssertionError(
        f"{len(result.failures)} failure(s), {len(result.errors)} error(s) in "
        f"{', '.join(c.__name__ for c in classes)}"
    )
  ran = result.testsRun - len(result.skipped)
  if ran <= 0:
    raise AssertionError(f"every test skipped in {', '.join(c.__name__ for c in classes)}")


class BaseEngineCompileTest(absltest.TestCase):
  """Tests `AbstractMaxTextEngine` ahead-of-time kernel compilation isolation."""

  def test_maxtext_engine_compile_alias_exports_base_engine_compile(self):
    """`maxtext_engine_compile` re-exports `base_engine_compile` symbols for compatibility."""
    self.assertIs(maxtext_engine_compile.AbstractMaxTextEngine, base_engine_compile.AbstractMaxTextEngine)
    self.assertIs(maxtext_engine_compile.compile_engine, base_engine_compile.compile_engine)
    self.assertIs(maxtext_engine_compile.main, base_engine_compile.main)

  def test_abstract_maxtext_engine_compiles_without_rl_deps(self):
    """`AbstractMaxTextEngine` traces and compiles kernels in an isolated process without RL/Tunix deps."""
    pkg = base_engine_compile.__package__
    root_pkg = pkg.rsplit(".", 1)[0]
    script = """
import importlib
from importlib.abc import MetaPathFinder
import json
import sys
from unittest import mock

sys.path[:] = json.loads(sys.argv[1])
pkg, root_pkg, test_config_path, tmp_dir = sys.argv[2:6]
blocked_segments = ("tunix", "vllm", "tpu_raiden", "tpu_sync", "rl_engine", "rl_engine_compile")


def _is_blocked(mod_name: str) -> bool:
  return any(
      mod_name == seg
      or mod_name.startswith(f"{seg}.")
      or mod_name.endswith(f".{seg}")
      or f".{seg}." in mod_name
      for seg in blocked_segments
  )


class _BlockFinder(MetaPathFinder):
  def find_spec(self, fullname, path=None, target=None):
    if _is_blocked(fullname):
      raise ModuleNotFoundError(f"Blocked import: {fullname}", name=fullname)
    return None


sys.meta_path.insert(0, _BlockFinder())

from flax import nnx
import jax
import jax.numpy as jnp
import optax

pyconfig = importlib.import_module(f"{root_pkg}.configs.pyconfig")
engine_types = importlib.import_module(f"{pkg}.engine_types")
compile_mod = importlib.import_module(f"{pkg}.base_engine_compile")
maxtext_utils = importlib.import_module(f"{root_pkg}.utils.maxtext_utils")
model_creation_utils = importlib.import_module(f"{root_pkg}.utils.model_creation_utils")
train_utils = importlib.import_module(f"{root_pkg}.utils.train_utils")


class _DummyNNXModel(nnx.Module):
  def __init__(self):
    self.weights = nnx.Param(jnp.array([1.0, 2.0]))


config = pyconfig.initialize(
    [None, test_config_path],
    run_name="xaot_compile_test",
    base_output_directory=tmp_dir,
    skip_jax_distributed_system=True,
    enable_checkpointing=False,
)
mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)

with (
    mock.patch.object(
        train_utils,
        "create_training_optimizer",
        return_value=(lambda step: jnp.array(0.001), optax.sgd(0.01)),
    ),
    mock.patch.object(
        model_creation_utils,
        "create_nnx_abstract_model",
        return_value=(None, nnx.eval_shape(_DummyNNXModel)),
    ),
):
  engine = compile_mod.AbstractMaxTextEngine(config, mesh)
  engine.with_loss_fn(
      lambda model, *_args, **_kwargs: engine_types.WeightedMetric(
          unreduced_sum=jnp.sum(model.weights[...]),
          denominator=jnp.array(1.0),
      )
  )
  compiled = engine.compile_kernels({"inputs": jax.ShapeDtypeStruct((2, 2), jnp.float32)})

assert tuple(compiled.keys()) == engine_types.KERNEL_NAMES, tuple(compiled.keys())
leaked = [m for m in sys.modules if _is_blocked(m)]
assert not leaked, f"Blocked modules loaded during XAOT compile: {leaked}"
"""
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            json.dumps([p for p in sys.path if p]),
            pkg,
            root_pkg,
            get_test_config_path(),
            self.create_tempdir().full_path,
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=os.path.dirname(os.path.abspath(__file__)),
        env=env,
    )
    self.assertEqual(
        result.returncode,
        0,
        msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
    )


def _tiny_overrides(data_parallelism: int = _REQUIRED_DEVICES) -> list[str]:
  """A tiny real decoder, big enough that every sharding decision is visible in the HLO.

  `adamw` rather than `sgd`: its moments are the part of the train state the abstract path has
  to invent, and so the part most likely to be wrong.
  """
  return [
      "model_name=default",
      "enable_checkpointing=False",
      "convert_checkpoint_if_possible=False",
      "skip_jax_distributed_system=True",
      "enable_tensorboard=False",
      "record_internal_nn_metrics=False",
      "enable_dropout=False",
      "init_weights_seed=0",
      "dtype=float32",
      "weight_dtype=float32",
      "grad_dtype=float32",
      "remat_policy=none",
      "scan_layers=False",
      "attention=dot_product",
      "shard_mode=explicit",
      f"ici_data_parallelism={data_parallelism}",
      "ici_fsdp_parallelism=1",
      "ici_tensor_parallelism=1",
      "per_device_batch_size=1",
      "vocab_size=128",
      "base_emb_dim=64",
      "base_mlp_dim=128",
      "base_num_decoder_layers=2",
      "base_num_query_heads=4",
      "base_num_kv_heads=4",
      "head_dim=16",
      "max_target_length=32",
      "opt_type=adamw",
      "learning_rate=1e-2",
      "gradient_clipping_threshold=0.0",
      "warmup_steps_fraction=0.0",
      "learning_rate_final_fraction=1.0",
      "gradient_accumulation_steps=1",
      "profiler_steps=0",
  ]


def _config(*extra: str, data_parallelism: int = _REQUIRED_DEVICES, **overrides: Any) -> pyconfig.HyperParameters:
  """The tiny decoder, with each override replacing the default of the same key rather than repeating it."""
  extra_list = list(extra) + [f"{key}={value}" for key, value in overrides.items()]
  replaced = {override.split("=", 1)[0] for override in extra_list}
  defaults = [override for override in _tiny_overrides(data_parallelism) if override.split("=", 1)[0] not in replaced]
  return pyconfig.initialize(
      [
          "base_engine_compile_test.py",
          get_test_config_path("base.yml"),
          "run_name=engine_xaot_test",
      ]
      + defaults
      + extra_list,
      config_class=maxtext_engine_types.CompileConfig,
  )


def _config_and_mesh(**overrides) -> tuple[pyconfig.HyperParameters, jax.sharding.Mesh]:
  cfg = _config(**overrides)
  return cfg, maxtext_utils.get_mesh_from_config(cfg)


def _batch(cfg: pyconfig.HyperParameters, seed: int) -> dict[str, np.ndarray]:
  """One micro-batch shaped for `maxtext.trainers.pre_train.train.loss_fn`.

  NumPy rather than `jnp`, as a real driver's batch is: a committed array built here would
  arrive replicated and be rejected by `jax.jit`'s exact `in_shardings` match.
  """
  batch, seq = int(cfg.micro_batch_size_to_train_on), cfg.max_target_length
  rng = np.random.default_rng(seed)
  tokens = rng.integers(1, cfg.vocab_size, size=(batch, seq)).astype(np.int32)
  positions = np.tile(np.arange(seq, dtype=np.int32), (batch, 1))
  segmentation = np.ones((batch, seq), dtype=np.int32)
  return {
      "inputs": tokens,
      "targets": np.roll(tokens, -1, axis=-1),
      "inputs_position": positions,
      "inputs_segmentation": segmentation,
      "targets_segmentation": segmentation,
  }


def _abstract(batch: dict[str, np.ndarray]) -> dict[str, jax.ShapeDtypeStruct]:
  """The same batch with the data taken out -- all an AOT compile is given."""
  return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), batch)


def _script_argv(*overrides: str) -> tuple[str, ...]:
  """`main`'s argv for a model small enough to compile inside a test."""
  return (
      "",
      get_test_config_path("base.yml"),
      "compile_topology=v6e-4",
      "compile_topology_num_slices=1",
      "per_device_batch_size=1",
      "max_target_length=128",
      "base_emb_dim=128",
      "base_mlp_dim=128",
      "base_num_decoder_layers=2",
      "enable_checkpointing=false",
  ) + overrides


class _LiveKernels:
  """Records every kernel dispatch on a live engine and exposes the compiled executables that ran."""

  _ATTRIBUTES = {
      "fwd_bwd": "_compiled_fwd_bwd",
      "accumulate": "_compiled_accumulate",
      "update": "_compiled_update",
  }

  def __init__(self, engine: pretrain_engine.PreTrainingEngine):
    self._engine = engine
    self._dispatched = {}
    self.calls: dict[str, list] = {}
    for name, attribute in self._ATTRIBUTES.items():
      self._dispatched[name] = getattr(engine, attribute)
      setattr(engine, attribute, self._spy(name))

  def _spy(self, name: str):
    """Returns a stand-in for one kernel's dispatch handle that records its arguments and forwards."""

    def call(*args):
      self.calls.setdefault(name, []).append(
          # The sharding as well as the shape: `jax.jit` keys its cache on both.
          jax.tree.map(
              lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=getattr(x, "sharding", None)),
              args,
          )
      )
      return self._dispatched[name](*args)

    return call

  def compiled(self) -> dict[str, jax.stages.Compiled]:
    """Returns the compiled executable behind each kernel's dispatch."""
    missing = sorted(set(self._ATTRIBUTES) - set(self.calls))
    if missing:
      raise AssertionError(f"these kernels were never dispatched, so they have no HLO to read: {missing}")
    return {name: self._dispatched[name] for name in self.calls}


# Optimized HLO carries a source-location index -- `<id> "<name>"` header lines, plus the
# `metadata={...}` and `stack_frame_id=N` referring into it -- which names where the Python was,
# not what the program does, and differs between two lowerings of the same kernel. Same
# normalization as `tests/integration/aot_identical_test.py` and `hlo_diff_test.py`.
_SOURCE_ID_LINE = re.compile(r'^\s*\d+\s+(?:"[^"]*"|\{[^}]*\})\s*$')
_METADATA = re.compile(r"metadata=\{[^}]*\}")
_STACK_FRAME = re.compile(r"stack_frame_id=\d+")


def _normalize(hlo: str) -> str:
  """Strips source-location bookkeeping from optimized HLO, leaving the program."""
  lines = []
  for line in hlo.splitlines():
    if _SOURCE_ID_LINE.match(line):
      continue
    line = _METADATA.sub("metadata={}", line)
    lines.append(_STACK_FRAME.sub("stack_frame_id=0", line))
  return "\n".join(lines)


class EngineAotParityTest:
  """A live engine and an abstract one compile to the same bytes."""

  __test__ = False  # materialized and run via `AotParityCpuMeshTest`.

  def _live(self, cfg, mesh, micro_batches: int = 2):
    """Runs one full optimizer step and returns the engine plus its dispatched kernels.

    Two micro-batches: `accumulate` runs only from the second on, so a single-micro-batch run
    would leave it with nothing on the live side to compare against.
    """
    engine = pretrain_engine.PreTrainingEngine(cfg, mesh=mesh)
    engine.compile(_batch(cfg, 0))
    kernels = _LiveKernels(engine)
    for micro in range(micro_batches):
      engine.fwd_bwd(_batch(cfg, micro))
    engine.update()
    return engine, kernels

  @parameterized.named_parameters(
      # The gradient all-reduce is deferred to the update, so the reduced/unreduced tags have to
      # survive onto the abstract gradients too.
      ("data_parallel", {}),
      # Zero-1 shards the moments by moving real arrays on the live path and by restating avals
      # on the abstract one.
      ("zero1", {"shard_optimizer_over_data": "True"}),
      ("fsdp", {"ici_data_parallelism": 1, "ici_fsdp_parallelism": _REQUIRED_DEVICES}),
      # The hard case for the abstract path: JAX propagates a layout through `zeros_like` only on
      # Explicit axes, so the moments' shardings have to be observed on a stand-in mesh.
      ("auto_shard_mode", {"shard_mode": "auto", "ici_data_parallelism": 1, "ici_fsdp_parallelism": _REQUIRED_DEVICES}),
      # Gradients narrower than the parameters, which the AOT path must read off the
      # forward/backward kernel's outputs rather than assume.
      ("bfloat16_grads", {"grad_dtype": "bfloat16"}),
  )
  def test_aot_compiles_the_same_hlo_the_trainer_runs(self, overrides):
    """Verifies AOT compiled HLO matches the HLO dispatched by a live engine."""
    cfg, mesh = _config_and_mesh(**overrides)

    _, kernels = self._live(cfg, mesh)
    live_compiled = kernels.compiled()
    aot_compiled = base_engine_compile.AbstractMaxTextEngine(cfg, mesh).compile_kernels(_abstract(_batch(cfg, 0)))

    self.assertEqual(sorted(live_compiled), sorted(aot_compiled))
    for name in live_compiled:
      # Optimized HLO, which is what the cost and memory analyses are measured on and what the
      # hardware actually runs.
      self.assertEqual(
          _normalize(live_compiled[name].as_text()),
          _normalize(aot_compiled[name].as_text()),
          f"{name}: the AOT executable differs from the one training ran",
      )

  def test_the_comparison_can_fail(self):
    """The vacuity guard for every assertion above.

    Width rather than sequence length, which would be the obvious knob and the wrong one:
    `_update_kernel` sees gradients and moments, never a sequence, so a shorter sequence leaves
    its HLO byte-identical and the guard would silently test nothing on that kernel.
    """
    cfg, mesh = _config_and_mesh()
    wider = _config(base_mlp_dim=256)

    compiled = base_engine_compile.AbstractMaxTextEngine(cfg, mesh).compile_kernels(_abstract(_batch(cfg, 0)))
    compiled_wider = base_engine_compile.AbstractMaxTextEngine(wider, mesh).compile_kernels(_abstract(_batch(wider, 0)))

    for name, narrow in compiled.items():
      self.assertNotEqual(
          _normalize(narrow.as_text()),
          _normalize(compiled_wider[name].as_text()),
          f"{name}: doubling the MLP width changed nothing that survives normalization",
      )

  def test_recompiling_reproduces_the_kernels_training_ran(self):
    """`engine.compile_kernels()` compiles the same kernels `compile()` dispatched on a live engine."""
    cfg, mesh = _config_and_mesh()

    engine, kernels = self._live(cfg, mesh)
    dispatched = kernels.compiled()
    recompiled = engine.compile_kernels(_batch(cfg, 0))

    for name in dispatched:
      self.assertEqual(_normalize(dispatched[name].as_text()), _normalize(recompiled[name].as_text()), name)

  def test_compile_covers_the_eval_kernel_too(self):
    """`compile()` is a promise that nothing after it stalls on XLA, and eval is part of a step.

    The eval kernel is compiled off the same dummy batch as the training ones, so a first
    `eval_step` of that shape has to dispatch through the executable rather than replace it.
    """
    cfg, mesh = _config_and_mesh()

    engine = pretrain_engine.PreTrainingEngine(cfg, mesh=mesh)
    engine.compile(_batch(cfg, 0))
    compiled = engine._compiled_eval

    self.assertIsInstance(compiled, jax.stages.Compiled)
    with engine.eval_context():
      engine.eval_step(_batch(cfg, 1))
    self.assertIs(engine._compiled_eval, compiled, "the first eval_step recompiled instead of dispatching")

  def test_the_abstract_train_state_matches_the_live_one_leaf_for_leaf(self):
    """Where a divergence would come from, stated directly rather than through the HLO.

    Same tree, paths, shapes, dtypes and shardings -- including the adamw moments and the
    `count` scalars, whose eager shardings come from two different places on the two paths.
    """
    cfg, mesh = _config_and_mesh()

    live = pretrain_engine.PreTrainingEngine(cfg, mesh=mesh)
    live.compile(_batch(cfg, 0))
    abstract = base_engine_compile.AbstractMaxTextEngine(cfg, mesh)

    live_leaves = jax.tree_util.tree_flatten_with_path(nnx.split(live.state)[1])[0]
    abstract_leaves = jax.tree_util.tree_flatten_with_path(nnx.split(abstract.state)[1])[0]

    self.assertNotEmpty(live_leaves)
    self.assertEqual(len(live_leaves), len(abstract_leaves))
    for (live_path, live_leaf), (abstract_path, abstract_leaf) in zip(live_leaves, abstract_leaves):
      where = jax.tree_util.keystr(live_path)
      self.assertEqual(where, jax.tree_util.keystr(abstract_path))
      self.assertIsInstance(abstract_leaf, jax.ShapeDtypeStruct, f"{where} was materialized")
      self.assertEqual(live_leaf.shape, abstract_leaf.shape, where)
      self.assertEqual(live_leaf.dtype, abstract_leaf.dtype, where)
      self.assertEqual(live._mesh_sharding(live_leaf), abstract._mesh_sharding(abstract_leaf), where)

  def test_every_step_after_the_first_runs_the_same_kernels(self):
    """Otherwise an AOT report describes a program that runs once and is then replaced.

    `nnx.Optimizer` builds optax's `count` and its own `step` with `jnp.zeros` under no mesh, so
    they reach the first update uncommitted and come back from it committed -- a second argument
    signature, and a second compile of the largest kernel in the engine. `_settle_state`
    settles them up front; this pins it, for every dispatch of every kernel over both steps.
    """
    cfg, mesh = _config_and_mesh()

    engine, kernels = self._live(cfg, mesh)
    for micro in range(2):
      engine.fwd_bwd(_batch(cfg, micro))
    engine.update()

    # Two micro-batches per step: `fwd_bwd` runs for each, `accumulate` for the second.
    per_step = {"fwd_bwd": 2, "accumulate": 1, "update": 1}
    self.assertEqual(sorted(kernels.calls), sorted(per_step))
    for name, calls in kernels.calls.items():
      self.assertLen(calls, 2 * per_step[name], f"{name} should have been dispatched {per_step[name]}x per step")
      first, *later = (jax.tree_util.tree_flatten_with_path(call)[0] for call in calls)
      for index, call in enumerate(later, start=1):
        differing = [jax.tree_util.keystr(path) for (path, a), (_, b) in zip(first, call) if a != b]
        self.assertEmpty(differing, f"{name} dispatch {index} has a different signature from the first")

  def test_zero1_and_the_deferred_all_reduce_engage_on_both_paths(self):
    """Guards the two parameterizations that would otherwise pass by both doing nothing."""
    cfg, mesh = _config_and_mesh(shard_optimizer_over_data=True)

    # `compile()`, not a full step: both flags are set while the kernels are traced.
    live = pretrain_engine.PreTrainingEngine(cfg, mesh=mesh)
    live.compile(_batch(cfg, 0))
    abstract = base_engine_compile.AbstractMaxTextEngine(cfg, mesh)
    abstract.compile_kernels(_abstract(_batch(cfg, 0)))

    for engine, label in ((live, "live"), (abstract, "abstract")):
      self.assertIsNotNone(engine._zero1_params_shardings, f"Zero-1 never engaged on the {label} engine")
      self.assertIsNotNone(engine._unreduced_grad_shardings, f"the deferral never engaged on the {label} engine")

  def test_the_hlo_dump_filters_match_the_names_xla_gives_the_kernels(self):
    """Those filters are a claim about names XLA derives from the jitted callables.

    Nothing checks the claim at runtime: a filter that matches nothing leaves an empty dump, not
    an error, so a renamed kernel would go unnoticed until someone went looking for HLO.
    """
    cfg, mesh = _config_and_mesh()
    compiled = base_engine_compile.AbstractMaxTextEngine(cfg, mesh).compile_kernels(_abstract(_batch(cfg, 0)))

    self.assertLen(compiled, len(base_engine_compile.KERNEL_NAMES))
    for name, kernel in compiled.items():
      module = re.search(r"^HloModule (\S+?),", kernel.as_text(), re.MULTILINE)
      self.assertIsNotNone(module, "the executable has no module name to match against")
      self.assertRegex(module.group(1), base_engine_compile.HLO_DUMP_DEFAULTS["dump_hlo_local_module_name"])
      self.assertIn(base_engine_compile.HLO_DUMP_DEFAULTS["dump_hlo_module_name"], module.group(1))
      # The name the empty-dump error tells the user to match.
      self.assertEqual(module.group(1), f"jit_{name}")


class AbstractMaxTextEngineTest(absltest.TestCase):
  """What an engine built without weights will and will not do."""

  def setUp(self):
    """Builds a tiny config and mesh matching the active device count."""
    super().setUp()
    self.cfg, self.mesh = _config_and_mesh(data_parallelism=jax.device_count())

  def test_refuses_to_run_anything(self):
    """Silence here would be worse than an error: `update()` would report a step count."""
    engine = base_engine_compile.AbstractMaxTextEngine(self.cfg, self.mesh)

    for operation, call in (
        ("fwd_bwd", lambda: engine.fwd_bwd(_batch(self.cfg, 0))),
        ("update", engine.update),
        ("fwd_only", lambda: engine.fwd_only(_batch(self.cfg, 0))),
        ("save_checkpoint", lambda: engine.save_checkpoint({"step": 0})),
        ("restore_checkpoint", engine.restore_checkpoint),
    ):
      with self.subTest(operation=operation):
        with self.assertRaisesRegex(RuntimeError, "has only shapes"):
          call()

  def test_requires_a_mesh(self):
    """Verifies `AbstractMaxTextEngine` rejects `mesh=None`."""
    with self.assertRaisesRegex(ValueError, "requires a mesh"):
      base_engine_compile.AbstractMaxTextEngine(self.cfg, None)

  def test_compiling_needs_something_to_compile_against(self):
    """Verifies `compile_kernels(None)` raises `ValueError`."""
    engine = base_engine_compile.AbstractMaxTextEngine(self.cfg, self.mesh)

    with self.assertRaisesRegex(ValueError, "needs a dummy payload"):
      engine.compile_kernels(None)


@pytest.mark.tpu_backend
class Qwen3TopologyTest(absltest.TestCase):
  """The worked example: qwen3-0.6b compiled for four v6e chips this host does not have.

  Needs libtpu, which knows a v6e's shape, but no TPU: the mesh is a topology description and
  nothing is executed on it. That is the case the script exists for, and the one the parity
  tests above miss, since they run on a mesh of real (if simulated) devices.
  """

  # Compiling qwen3-0.6b for a v6e-4 is the slowest thing in this file, and the two tests that
  # read the report only read it, so they share one compiled in `setUpClass`.
  _compiled: dict[str, Any] = {}

  @classmethod
  def setUpClass(cls):
    """Compiles `qwen3-0.6b` once per class so xdist keeps its tests grouped on one worker."""
    super().setUpClass()
    cfg = cls._qwen3_config()
    cls._compiled = base_engine_compile.compile_engine_kernels(cfg, pre_train_compile.get_topology_mesh(cfg))

  @classmethod
  def tearDownClass(cls):
    """Releases compiled executables after the class finishes."""
    cls._compiled = {}
    super().tearDownClass()

  def setUp(self):
    """Restores `jax_default_prng_impl` after each test."""
    super().setUp()
    # `base_engine_compile.main` sets this process-wide; put it back so the tests above cannot
    # be reordered into a different RNG implementation.
    previous = jax.config.jax_default_prng_impl
    self.addCleanup(jax.config.update, "jax_default_prng_impl", previous)

  @classmethod
  def _qwen3_config(cls) -> pyconfig.HyperParameters:
    """qwen3-0.6b at a sequence length short enough to compile inside a test."""
    return pyconfig.initialize(
        [
            "",
            get_test_config_path("base.yml"),
            "model_name=qwen3-0.6b",
            "run_name=engine_aot_qwen3_test",
            "compile_topology=v6e-4",
            "compile_topology_num_slices=1",
            "ici_fsdp_parallelism=4",
            "per_device_batch_size=1",
            "max_target_length=512",
            "attention=flash",
            "enable_checkpointing=false",
            "profiler_steps=0",
        ],
        config_class=maxtext_engine_types.CompileConfig,
    )

  def _compiled_kernels(self) -> dict[str, Any]:
    compiled = Qwen3TopologyTest._compiled
    if not compiled:
      raise AssertionError("Qwen3TopologyTest.setUpClass did not compile kernels")
    return compiled

  def test_compiles_all_three_kernels_with_no_weights_and_no_hardware(self):
    """Verifies all three kernels compile with non-zero args and FLOPs."""
    compiled = self._compiled_kernels()

    self.assertEqual(sorted(compiled), sorted(base_engine_compile.KERNEL_NAMES))
    for name, executable in compiled.items():
      memory = executable.memory_analysis()
      with self.subTest(kernel=name):
        # A report of zero would mean the kernel was lowered with its arguments closed over as
        # constants rather than passed.
        self.assertGreater(memory.argument_size_in_bytes, 0)
        self.assertGreater(executable.cost_analysis()["flops"], 0)

  def test_reports_the_forward_backward_peak_rather_than_the_updates(self):
    """A sanity check on the numbers, not just on their existence.

    Activations dominate a training step and the optimizer's arithmetic is elementwise, so a
    report where the update needs the most scratch describes something other than this model --
    most likely a batch that never reached the kernel.
    """
    compiled = self._compiled_kernels()

    fwd_bwd = compiled["fwd_bwd"].memory_analysis()
    update = compiled["update"].memory_analysis()
    self.assertGreater(fwd_bwd.temp_size_in_bytes, update.temp_size_in_bytes)
    # Two adamw moments per parameter on top of the parameters themselves, so the update's
    # arguments outweigh a single micro-batch's.
    self.assertGreater(update.argument_size_in_bytes, fwd_bwd.argument_size_in_bytes)

  def test_the_whole_script_writes_one_executable_per_kernel(self):
    """Verifies `main` saves one serialized executable per kernel."""
    output = os.path.join(self.create_tempdir().full_path, "engine.pickle")

    base_engine_compile.main(_script_argv("run_name=engine_aot_save_test", f"compiled_trainstep_file={output}"))

    for name in base_engine_compile.KERNEL_NAMES:
      written = base_engine_compile.kernel_save_path(output, name)
      self.assertTrue(os.path.exists(written), f"{name} was not written to {written}")
      self.assertGreater(os.path.getsize(written), 0, written)

  def test_a_dump_that_matched_nothing_says_which_filter_was_wrong(self):
    """`upload_dump` deletes what it uploaded, and cannot be handed a directory XLA skipped.

    `jit_train_step` is `train.py`'s name for its fused step and the config default, and it is
    exactly what none of the engine's three kernels are called.
    """
    local_dir = os.path.join(self.create_tempdir().full_path, "xla_dump")

    with self.assertRaisesRegex(FileNotFoundError, "matched none of the engine's kernels") as raised:
      base_engine_compile.main(
          _script_argv(
              "run_name=engine_aot_dump_test",
              "dump_hlo=true",
              f"dump_hlo_local_dir={local_dir}",
              "dump_hlo_local_module_name=jit_train_step",
          )
      )
    # The names to match are the modules XLA actually writes, which
    # `test_the_hlo_dump_filters_match_the_names_xla_gives_the_kernels` pins as `jit_<kernel>`.
    for name in base_engine_compile.KERNEL_NAMES:
      self.assertIn(f"jit_{name}", str(raised.exception))
    self.assertNotIn("jit_first_kernel", str(raised.exception))

  def test_diloco_is_refused_rather_than_silently_reported_on(self):
    """The engine has no outer step, so these numbers would describe a different run."""
    with self.assertRaisesRegex(NotImplementedError, "enable_diloco"):
      base_engine_compile.main(_script_argv("run_name=engine_aot_diloco_test", "enable_diloco=true"))


class CompileHelpersTest(absltest.TestCase):
  """The pieces of the script that decide what gets compiled, and under which name."""

  def test_the_shaped_batch_is_one_micro_batch_not_the_global_one(self):
    """Verifies `get_shaped_micro_batch` sizes axis 0 to a micro-batch."""
    cfg = _config(gradient_accumulation_steps=4)
    shaped = base_engine_compile.get_shaped_micro_batch(cfg)

    self.assertNotEmpty(shaped)
    for key, aval in shaped.items():
      self.assertEqual(aval.shape[0], int(cfg.micro_batch_size_to_train_on), key)

  def test_the_shaped_batch_matches_the_shapes_a_driver_feeds(self):
    """`train.loss_fn` slices its batch, so a mismatch here is a recompile, not an error."""
    cfg = _config()
    shaped = base_engine_compile.get_shaped_micro_batch(cfg)
    driven = _batch(cfg, 0)

    self.assertContainsSubset(driven.keys(), shaped.keys())
    for key, array in driven.items():
      self.assertEqual(shaped[key].shape, array.shape, key)
      self.assertEqual(shaped[key].dtype, array.dtype, key)

  def test_an_abstract_batch_is_traced_rather_than_closed_over(self):
    """`is_jax_dynamic` decides this, and a batch it classifies static is not passed at all."""
    batch = _batch(_config(), 0)
    dynamic, static = engine_kernels.split_static_and_dynamic(_abstract(batch))

    self.assertEmpty(static)
    self.assertEqual(sorted(dynamic), sorted(batch))

  def test_each_kernel_is_saved_to_its_own_file(self):
    """Verifies `kernel_save_path` produces distinct paths per kernel."""
    paths = [
        base_engine_compile.kernel_save_path("/tmp/engine.pickle", name) for name in base_engine_compile.KERNEL_NAMES
    ]

    self.assertEqual(len(set(paths)), len(base_engine_compile.KERNEL_NAMES))
    self.assertEqual(paths[0], "/tmp/engine_fwd_bwd.pickle")

  def test_a_requested_dump_is_pointed_at_the_kernels(self):
    """Verifies `with_engine_hlo_dump_defaults` injects engine HLO module filters when dumping."""
    argv = base_engine_compile.with_engine_hlo_dump_defaults(["", "base.yml", "dump_hlo=True"])

    self.assertEqual(argv[:3], ["", "base.yml", "dump_hlo=True"])
    self.assertContainsSubset([f"{key}={value}" for key, value in base_engine_compile.HLO_DUMP_DEFAULTS.items()], argv)

  def test_a_run_that_asked_for_no_dump_is_left_alone(self):
    """The regex reaches `XLA_FLAGS` either way, so widening it here would dump on every run."""
    argv = ["", "base.yml", "compile_topology=v6e-4"]

    self.assertEqual(base_engine_compile.with_engine_hlo_dump_defaults(argv), argv)

  def test_an_explicit_filter_is_not_overridden(self):
    """Verifies explicit `dump_hlo_module_name` overrides are preserved."""
    argv = base_engine_compile.with_engine_hlo_dump_defaults(
        ["", "base.yml", "dump_hlo=true", "dump_hlo_module_name=first"]
    )
    defaults = base_engine_compile.HLO_DUMP_DEFAULTS
    self.assertIn("dump_hlo_module_name=first", argv)
    self.assertNotIn(f"dump_hlo_module_name={defaults['dump_hlo_module_name']}", argv)
    self.assertIn(f"dump_hlo_local_module_name={defaults['dump_hlo_local_module_name']}", argv)


def _aval(num_bytes: int, spec: P = P(), memory_kind: str | None = None) -> jax.ShapeDtypeStruct:
  """A float32 aval of `num_bytes` global bytes on `_MESH`.

  Nothing is allocated, so size is free.
  """
  sharding = NamedSharding(_MESH, spec)
  if memory_kind is not None:
    sharding = sharding.with_memory_kind(memory_kind)
  return jax.ShapeDtypeStruct((num_bytes // _FLOAT32_BYTES,), jnp.float32, sharding=sharding)


def _state(optimizer: dict[str, Any]) -> nnx.State:
  """A train state shaped as `nnx.split(TrainStateNNX(...))` shapes it: a model and an optimizer."""
  return nnx.State({"model": {"kernel": _aval(64 * _MIB)}, "optimizer": optimizer})


class _Compiled:
  """Stands in for `jax.stages.Compiled`, of which the report reads only `memory_analysis()`."""

  def __init__(self, **sizes: int):
    stats = {
        f"{prefix}{field}_size_in_bytes": 0
        for prefix in ("", "host_")
        for field in ("argument", "output", "alias", "temp", "generated_code")
    }
    unknown = set(sizes) - set(stats)
    if unknown:
      raise TypeError(f"not CompiledMemoryStats fields: {sorted(unknown)}")
    stats.update(sizes)
    self._stats = types.SimpleNamespace(**stats)

  def memory_analysis(self) -> types.SimpleNamespace:
    return self._stats


def _kernels(**per_kernel: dict[str, int]) -> dict[str, _Compiled]:
  """One stand-in per kernel, in `KERNEL_NAMES` order; a kernel not given reports all zeros."""
  return {name: _Compiled(**per_kernel.get(name, {})) for name in base_engine_compile.KERNEL_NAMES}


def _by_kernel(rows) -> dict[str, Any]:
  return {row.kernel: row for row in rows}


def _header(lines: list[str]) -> str:
  """The table's column-header line; matched on its first columns, since legend prose can start with "kernel"."""
  return next(line for line in lines if re.match(r"kernel\s+arg\s+out\b", line))


class MemoryReportTest(absltest.TestCase):
  """The arithmetic, on stand-in executables whose numbers are chosen to tell the cases apart."""

  def test_state_not_passed_added_to_the_kernels_that_run_beside_it(self):
    """What a kernel runs beside without being passed it is in HBM while it runs, so it is added to its total.

    `fwd_bwd` is not passed the optimizer; `accumulate` is passed neither
    model nor optimizer; `update` is passed all of it.
    """
    optimizer = {"mu": _aval(8 * _MIB), "nu": _aval(8 * _MIB)}
    compiled = _kernels(
        fwd_bwd={"argument_size_in_bytes": 100 * _MIB},
        accumulate={
            "argument_size_in_bytes": 10 * _MIB,
            "output_size_in_bytes": 5 * _MIB,
            "alias_size_in_bytes": 5 * _MIB,
        },
        update={"argument_size_in_bytes": 100 * _MIB},
    )

    rows = _by_kernel(memory_report.memory_report(compiled, _state(optimizer)))

    self.assertEqual(rows["fwd_bwd"].not_passed, ("optimizer", memory_report.ACCUMULATOR))
    self.assertEqual(rows["fwd_bwd"].device_not_passed, 16 * _MIB + 5 * _MIB)
    self.assertEqual(rows["fwd_bwd"].device_total, 121 * _MIB)
    self.assertEqual(rows["accumulate"].not_passed, ("model", "optimizer"))
    self.assertEqual(rows["accumulate"].device_not_passed, 64 * _MIB + 16 * _MIB)
    self.assertEqual(rows["accumulate"].device_total, 10 * _MIB + 64 * _MIB + 16 * _MIB)
    # The update's own arguments already include all of it; adding it again double-counts it.
    self.assertEqual(rows["update"].not_passed, ())
    self.assertEqual(rows["update"].device_not_passed, 0)
    self.assertEqual(rows["update"].device_total, 100 * _MIB)

  def test_donated_buffer_counted_once(self):
    """`update` donates its 40 MiB state: that buffer is in the 100 MiB of arguments and the 60 of outputs."""
    compiled = _kernels(
        update={
            "argument_size_in_bytes": 100 * _MIB,
            "output_size_in_bytes": 60 * _MIB,
            "alias_size_in_bytes": 40 * _MIB,
            "temp_size_in_bytes": 10 * _MIB,
        }
    )

    row = _by_kernel(memory_report.memory_report(compiled, _state({})))["update"]

    self.assertEqual(row.resident, 130 * _MIB)

  def test_host_bytes_excluded_from_device_peak(self):
    """`update` with host-memory buffers, with byte counts taken from a TPU compile.

    The offloaded state is donated on the host, so it is in the host arguments,
    the host outputs
    and the host alias alike. None of it counts toward the device peak.
    """
    offloaded = 1_192_568_320
    compiled = _kernels(
        update={
            "argument_size_in_bytes": 1_192_578_048,
            "output_size_in_bytes": 596_295_392,
            "alias_size_in_bytes": 596_294_144,
            "temp_size_in_bytes": 1_529_469_760,
            "host_argument_size_in_bytes": offloaded,
            "host_output_size_in_bytes": offloaded,
            "host_alias_size_in_bytes": offloaded,
        }
    )

    row = _by_kernel(memory_report.memory_report(compiled, _state({})))["update"]

    self.assertEqual(
        (row.host_argument, row.host_output, row.host_alias),
        (offloaded, offloaded, offloaded),
    )
    self.assertEqual(row.resident, 1_192_578_048 + 596_295_392 - 596_294_144 + 1_529_469_760)
    self.assertEqual(row.device_total, row.resident)

  def test_host_temp_excluded_from_device_peak(self):
    """Host temp, e.g. activations offloaded by `decoder_layer_input=offload`, has its own column.

    It is host RAM, so it is not part of `resident`.
    """
    offloaded = 58_720_256
    forward = {
        "argument_size_in_bytes": 100 * _MIB,
        "temp_size_in_bytes": 10 * _MIB,
        "host_temp_size_in_bytes": offloaded,
    }
    compiled = _kernels(fwd_bwd=forward)

    rows = memory_report.memory_report(compiled, _state({}))
    report = memory_report.format_memory_report(rows).splitlines()

    self.assertIn("host temp", _header(report))
    row = _by_kernel(rows)["fwd_bwd"]
    self.assertEqual(row.host_temp, offloaded)
    self.assertEqual(row.resident, 110 * _MIB)
    self.assertEqual(row.device_total, 110 * _MIB)
    cells = next(line for line in report if line.startswith("fwd_bwd ")).split()
    # kernel, 7 device columns, host arg, host out, host alias, then host temp.
    self.assertEqual(cells[11], f"{offloaded / _GIB:.2f}")
    self.assertEqual(_by_kernel(rows)["update"].host_temp, 0)

  def test_xla_counts_donated_buffer_twice(self):
    """On a real executable, a donated buffer is in `argument` and `output`, and `resident` counts it once."""
    buffer = jnp.zeros((256 * 1024,), jnp.float32)
    update = jax.jit(lambda state, grads: state - grads, donate_argnums=(0,))
    compiled = {"update": update.lower(buffer, buffer).compile()}

    row = memory_report.memory_report(compiled, _state({}))[0]

    self.assertEqual(row.alias, buffer.nbytes)
    self.assertEqual(
        row.argument + row.output,
        3 * buffer.nbytes,
        "the raw sum counts the donated state twice",
    )
    self.assertEqual(row.resident - row.temp, 2 * buffer.nbytes)

  def test_host_optimizer_not_counted_as_device(self):
    """An optimizer in host memory moves from `+state` to `host state` for each kernel it is not passed to."""
    for memory_kind in ("pinned_host", "unpinned_host"):
      with self.subTest(memory_kind=memory_kind):
        optimizer = {
            "mu": _aval(8 * _MIB, memory_kind=memory_kind),
            "nu": _aval(8 * _MIB, memory_kind=memory_kind),
        }

        rows = _by_kernel(memory_report.memory_report(_kernels(), _state(optimizer)))

        self.assertEqual(rows["fwd_bwd"].device_not_passed, 0)
        self.assertEqual(rows["fwd_bwd"].host_not_passed, 16 * _MIB)
        self.assertEqual(rows["accumulate"].device_not_passed, 64 * _MIB)
        self.assertEqual(rows["accumulate"].host_not_passed, 16 * _MIB)

  def test_device_and_unset_memory_kind_count_as_device(self):
    """A concrete mesh reports `device`; an abstract one, or a leaf not yet placed, reports None."""
    optimizer = {
        "mu": _aval(8 * _MIB, memory_kind="device"),
        "nu": _aval(8 * _MIB),
        "count": _aval(8 * _MIB, memory_kind="pinned_host"),
    }

    row = _by_kernel(memory_report.memory_report(_kernels(), _state(optimizer)))["fwd_bwd"]

    self.assertEqual(row.device_not_passed, 16 * _MIB)
    self.assertEqual(row.host_not_passed, 8 * _MIB)

  def test_per_device_bytes_follow_sharding(self):
    """What fits is per device: a leaf split two ways costs each device half of it."""
    self.assertEqual(
        memory_report.per_device_bytes(_aval(8 * _MIB, P("data"))),
        (4 * _MIB, 0),
    )
    self.assertEqual(memory_report.per_device_bytes(_aval(8 * _MIB)), (8 * _MIB, 0))
    unsharded = jax.ShapeDtypeStruct((2 * _MIB,), jnp.float32)
    self.assertEqual(memory_report.per_device_bytes(unsharded), (8 * _MIB, 0))

    optimizer = {"mu": _aval(8 * _MIB, P("data")), "nu": _aval(8 * _MIB)}
    row = _by_kernel(memory_report.memory_report(_kernels(), _state(optimizer)))["fwd_bwd"]
    self.assertEqual(row.device_not_passed, 12 * _MIB)

  def test_prng_key_leaf_bytes(self):
    """The model's RNG state carries key dtypes, which `np.dtype` refuses; threefry keys are 8 bytes."""
    keys = jax.ShapeDtypeStruct((3,), jax.random.key(0).dtype)

    self.assertEqual(memory_report.per_device_bytes(keys), (24, 0))

  def test_peak_includes_state_not_passed(self):
    """The peak is the largest `device_total`, even when another kernel has the largest `resident`."""
    optimizer = {"mu": _aval(8 * _MIB), "nu": _aval(8 * _MIB)}
    compiled = _kernels(
        fwd_bwd={
            "argument_size_in_bytes": 60 * _MIB,
            "temp_size_in_bytes": 40 * _MIB,
        },
        update={
            "argument_size_in_bytes": 100 * _MIB,
            "temp_size_in_bytes": 10 * _MIB,
        },
    )

    rows = memory_report.memory_report(compiled, _state(optimizer))
    by_kernel = _by_kernel(rows)
    peak = memory_report.device_peak(rows)

    self.assertGreater(by_kernel["update"].resident, by_kernel["fwd_bwd"].resident)
    self.assertEqual(peak.kernel, "fwd_bwd")
    self.assertEqual(peak.device_total, 116 * _MIB)

  def test_verdict_names_peak_and_parts(self):
    """Verifies formatted peak verdict names kernel, device total, and host overflow."""
    # Sized in whole hundredths of a GiB so the expected strings are exact.
    compiled = _kernels(
        fwd_bwd={
            "argument_size_in_bytes": 40 * _GIB,
            "temp_size_in_bytes": 20 * _GIB,
        },
        accumulate={
            "argument_size_in_bytes": int(2.5 * _GIB),
            "output_size_in_bytes": int(1.25 * _GIB),
            "alias_size_in_bytes": int(1.25 * _GIB),
        },
        update={"argument_size_in_bytes": 50 * _GIB},
    )
    on_device = {"mu": _aval(int(4.375 * _GIB)), "nu": _aval(int(4.375 * _GIB))}
    on_host = {key: _aval(int(4.375 * _GIB), memory_kind="pinned_host") for key in ("mu", "nu")}
    cases = (
        (
            on_device,
            " ".join(
                (
                    "TRAIN-KERNEL DEVICE PEAK: 70.00 GiB (fwd_bwd 60.00 + optimizer state + gradient accumulator 10.00",
                    "not passed to it)",
                )
            ),
        ),
        (
            on_host,
            " ".join(
                (
                    "TRAIN-KERNEL DEVICE PEAK: 61.25 GiB (fwd_bwd 60.00 + optimizer state + gradient accumulator",
                    "1.25 not passed to it; 8.75 GiB more of it is on host)",
                )
            ),
        ),
    )
    for optimizer, verdict in cases:
      with self.subTest(verdict=verdict):
        report = memory_report.format_memory_report(memory_report.memory_report(compiled, _state(optimizer)))
        lines = report.splitlines()

        self.assertEqual(lines[-1], verdict)
        for name in base_engine_compile.KERNEL_NAMES:
          self.assertLen([line for line in lines if line.startswith(f"{name} ")], 1, name)

  def test_verdict_when_update_is_peak(self):
    """Verifies formatted peak verdict when `update` dominates."""
    compiled = _kernels(update={"argument_size_in_bytes": 50 * _GIB})

    report = memory_report.format_memory_report(memory_report.memory_report(compiled, _state({})))

    self.assertEqual(
        report.splitlines()[-1],
        "TRAIN-KERNEL DEVICE PEAK: 50.00 GiB (update, which is passed all the" " train state it runs with)",
    )

  def test_table_cells_align_with_headers(self):
    """The table body, cell by cell: every value distinct, so a swapped column or a wrong field shows.

    Sized in quarter GiBs so every cell prints exactly.
    """
    compiled = _kernels(
        fwd_bwd={
            "argument_size_in_bytes": 3 * _GIB,
            "output_size_in_bytes": 2 * _GIB,
            "alias_size_in_bytes": 1 * _GIB,
            "temp_size_in_bytes": 4 * _GIB,
            "host_argument_size_in_bytes": _GIB // 2,
            "host_output_size_in_bytes": 3 * _GIB // 4,
            "host_alias_size_in_bytes": _GIB // 4,
            "host_temp_size_in_bytes": 7 * _GIB // 4,
        }
    )
    optimizer = {
        "mu": _aval(9 * _GIB // 4),
        "nu": _aval(11 * _GIB // 4, memory_kind="pinned_host"),
    }
    expected = {
        "arg": "3.00",
        "out": "2.00",
        "alias": "1.00",
        "temp": "4.00",
        "resident": "8.00",
        "+state": "2.25",
        "total": "10.25",
        "host arg": "0.50",
        "host out": "0.75",
        "host alias": "0.25",
        "host temp": "1.75",
        "host state": "2.75",
    }

    lines = memory_report.format_memory_report(memory_report.memory_report(compiled, _state(optimizer))).splitlines()
    header = _header(lines)
    row = next(line for line in lines if line.startswith("fwd_bwd "))

    self.assertEqual(row.split()[: len(expected) + 1], ["fwd_bwd", *expected.values()])
    self.assertTrue(row.endswith(f"   optimizer, {memory_report.ACCUMULATOR}"), row)
    # Right-aligned: each cell ends where its header ends, in this order left to right.
    position = len("kernel")
    for name, cell in expected.items():
      with self.subTest(column=name):
        end = header.index(name, position) + len(name)
        self.assertEqual(row[end - len(cell) : end], cell)
        self.assertEqual(row[end - len(cell) - 1], " ")
        position = end
    self.assertGreater(header.index("state not passed", position), position)

  def test_legend_lists_exclusions(self):
    """The legend lists what the train-kernel peak excludes, so it is not read as the whole step's peak."""
    report = memory_report.format_memory_report(memory_report.memory_report(_kernels(), _state({})))
    lines = report.splitlines()
    legend = " ".join(lines[: lines.index(_header(lines))])

    self.assertNotIn("ENGINE DEVICE PEAK", report)
    for excluded in (
        "weight-sync staging",
        "release_weight_sync",
        "fwd_only",
        "eval",
        "generated code",
        "the caller",
    ):
      with self.subTest(excluded=excluded):
        self.assertIn(excluded, legend)

  def test_rejects_unaccounted_state(self):
    """Each of these would otherwise report a peak lower than the real one."""
    with self.assertRaisesRegex(ValueError, "no entry for kernel 'fwd_only'"):
      memory_report.memory_report({"fwd_only": _Compiled()}, _state({}))
    with self.assertRaisesRegex(ValueError, r"no \['optimizer'\] subtree"):
      memory_report.memory_report(_kernels(), nnx.State({"model": {"kernel": _aval(_MIB)}}))
    # A third subtree, e.g. an EMA of the weights: resident, and in no kernel's arguments or `+state`.
    third = nnx.State(
        {
            "model": {"kernel": _aval(_MIB)},
            "optimizer": {},
            "ema": {"kernel": _aval(_MIB)},
        }
    )
    with self.assertRaisesRegex(
        ValueError,
        r"subtrees \['ema'\] that STATE_NOT_PASSED does not classify",
    ):
      memory_report.memory_report(_kernels(), third)

    no_analysis = _Compiled()
    no_analysis.memory_analysis = lambda: None
    with self.assertRaisesRegex(ValueError, "has no memory analysis"):
      memory_report.memory_report({"update": no_analysis}, _state({}))
    with self.assertRaisesRegex(ValueError, "accumulate was not compiled"):
      memory_report.memory_report({"fwd_bwd": _Compiled()}, _state({}))
    with self.assertRaisesRegex(ValueError, "accumulate has no memory analysis"):
      memory_report.memory_report({"fwd_bwd": _Compiled(), "accumulate": no_analysis}, _state({}))

  def test_every_kernel_has_state_entry(self):
    """A kernel added to the engine must be classified here, or the report refuses to run."""
    self.assertEqual(
        sorted(memory_report.STATE_NOT_PASSED),
        sorted(base_engine_compile.KERNEL_NAMES),
    )


def _subtree_bytes(state, key: str, memory: int = 0) -> int:
  """Bytes per device of one top-level subtree, by the report's own per-leaf rule.

  `memory` indexes `per_device_bytes`'s `(device, host)`: device bytes by
  default, 1 for host.
  """
  return sum(memory_report.per_device_bytes(leaf)[memory] for leaf in jax.tree.leaves(state[key]))


def _run_main(test: absltest.TestCase, *extra: str) -> str:
  """Runs `main` itself on this host's CPU and returns what it printed.

  Only the topology lookup, which needs libtpu, is replaced. `main` sets the
  PRNG implementation
  process-wide, so it is put back. Each of `extra` replaces the default of the
  same key.
  """
  previous = jax.config.jax_default_prng_impl
  test.addCleanup(jax.config.update, "jax_default_prng_impl", previous)
  replaced = {override.split("=", 1)[0] for override in extra}
  defaults = [
      override
      for override in _tiny_overrides(1)
      if not override.startswith("ici_") and override.split("=", 1)[0] not in replaced
  ]
  argv = (
      [
          "",
          get_test_config_path("base.yml"),
          "run_name=engine_compile_main_test",
      ]
      + ["compile_topology=v6e-1", "compile_topology_num_slices=1"]
      + defaults
      + list(extra)
  )
  stdout = io.StringIO()
  with (
      mock.patch.dict(os.environ),
      mock.patch.object(
          pre_train_compile,
          "get_topology_mesh",
          maxtext_utils.get_mesh_from_config,
      ),
      contextlib.redirect_stdout(stdout),
  ):
    base_engine_compile.main(argv)
  return stdout.getvalue()


class CompiledMemoryReportTest(absltest.TestCase):
  """The report on the engine's real kernels, checked against what XLA says it allocated."""

  @classmethod
  def setUpClass(cls):
    """Compiles a shared tiny single-device abstract engine for memory report checks."""
    super().setUpClass()
    cfg = _config(data_parallelism=1)
    cls._engine, micro_batch = base_engine_compile._engine_and_micro_batch(cfg, maxtext_utils.get_mesh_from_config(cfg))
    cls._compiled = cls._engine.compile_kernels(micro_batch)

  # CPU only: the report counts logical shard bytes, while a TPU executable's buffers also carry
  # tiled-layout padding, so the byte counts are exactly equal only on XLA:CPU.
  def test_report_matches_xla_allocation(self):
    """The report's bytes match XLA's, and each kernel is charged with what it runs beside.

    `update` donates the whole train state and `accumulate` the running
    gradient sum, so their aliases are XLA's own counts of those. `fwd_bwd` is
    not passed the optimizer, and `accumulate` is passed neither model nor
    optimizer.
    """
    state = self._engine.train_state_avals()
    model, optimizer = _subtree_bytes(state, "model"), _subtree_bytes(state, "optimizer")
    params, _ = nnx.split_state(state["model"], nnx.Param, ...)
    # One float32 gradient per parameter, plus the float32 denominator.
    gradient_sum = sum(memory_report.per_device_bytes(leaf)[0] for leaf in jax.tree.leaves(params)) + 4
    rows = _by_kernel(memory_report.memory_report(self._compiled, state))

    self.assertGreater(optimizer, 0)
    self.assertEqual(rows["update"].alias, model + optimizer)
    self.assertEqual(rows["update"].device_not_passed, 0)
    self.assertEqual(rows["accumulate"].alias, gradient_sum)
    self.assertEqual(rows["accumulate"].device_not_passed, model + optimizer)
    self.assertGreaterEqual(rows["fwd_bwd"].argument, model)
    self.assertLess(
        rows["fwd_bwd"].argument,
        model + optimizer,
        "the optimizer is among fwd_bwd's arguments",
    )
    # Sized by what `accumulate` returns, which is the donated sum plus XLA's output tuple.
    self.assertEqual(rows["fwd_bwd"].device_not_passed, optimizer + rows["accumulate"].output)
    self.assertGreaterEqual(rows["accumulate"].output, gradient_sum)

  # CPU only: the report counts logical shard bytes, while a TPU executable's buffers also carry
  # tiled-layout padding, so the byte counts are exactly equal only on XLA:CPU.
  def test_accumulator_is_sized_in_grad_dtype(self):
    """The running gradient sum is sized in `grad_dtype` independently of weight dtype."""
    cfg = _config("weight_dtype=bfloat16", "grad_dtype=float32", data_parallelism=1)
    engine, micro_batch = base_engine_compile._engine_and_micro_batch(cfg, maxtext_utils.get_mesh_from_config(cfg))
    compiled = engine.compile_kernels(micro_batch)
    state = engine.train_state_avals()
    params, _ = nnx.split_state(state["model"], nnx.Param, ...)
    leaves = jax.tree.leaves(params)
    self.assertTrue(all(leaf.dtype == jnp.bfloat16 for leaf in leaves), "the weights are not narrower than the sum")
    # The parameters' bytes in float32, plus the float32 denominator.
    float32_sum = 2 * sum(memory_report.per_device_bytes(leaf)[0] for leaf in leaves) + 4
    rows = _by_kernel(memory_report.memory_report(compiled, state))

    self.assertEqual(rows["accumulate"].alias, float32_sum)
    self.assertGreaterEqual(rows["fwd_bwd"].device_not_passed - _subtree_bytes(state, "optimizer"), float32_sum)

  def test_train_state_avals_returns_copy(self):
    """The engine's cached state is re-placed in place on a recompile, so a caller must not share it."""
    cfg = _config(data_parallelism=1)
    engine, micro_batch = base_engine_compile._engine_and_micro_batch(cfg, maxtext_utils.get_mesh_from_config(cfg))
    engine.compile_kernels(micro_batch)

    handed_out = engine.train_state_avals()
    self.assertIsNot(handed_out, engine._read_state_pure())
    handed_out["optimizer"] = nnx.State({})

    self.assertGreater(
        _subtree_bytes(engine._read_state_pure(), "optimizer"),
        0,
        "the caller's edit reached the engine",
    )
    self.assertEqual(
        _subtree_bytes(engine.train_state_avals(), "optimizer"),
        _subtree_bytes(engine._read_state_pure(), "optimizer"),
    )

  def test_train_state_avals_requires_compile(self):
    """Before compiling, the optimizer is not yet on the layout it runs on."""
    cfg = _config(data_parallelism=1)
    engine = base_engine_compile.AbstractMaxTextEngine(cfg, maxtext_utils.get_mesh_from_config(cfg))

    with self.assertRaisesRegex(RuntimeError, "only meaningful after compile_kernels"):
      engine.train_state_avals()

  def test_main_prints_report_after_analyses(self):
    """Verifies `main` prints the memory report summary after raw kernel analyses."""
    lines = _run_main(self).splitlines()
    raw = [index for index, line in enumerate(lines) if line.startswith("Memory analysis: ")]
    verdict = [index for index, line in enumerate(lines) if line.startswith("TRAIN-KERNEL DEVICE PEAK: ")]
    self.assertLen(
        raw,
        len(base_engine_compile.KERNEL_NAMES),
        "the raw analyses must still be printed",
    )
    self.assertLen(verdict, 1)
    self.assertGreater(verdict[0], raw[-1])
    self.assertRegex(
        lines[verdict[0]],
        r"^TRAIN-KERNEL DEVICE PEAK: \d+\.\d\d GiB" r" \((fwd_bwd|accumulate|update)\b",
    )
    for name in base_engine_compile.KERNEL_NAMES:
      self.assertLen(
          [line for line in lines[raw[-1] : verdict[0]] if line.startswith(f"{name} ")],
          1,
          name,
      )

  def test_main_saves_executables_before_report(self):
    """When `memory_report` raises (here: no memory analysis), the executables are already saved."""
    output = os.path.join(self.create_tempdir().full_path, "engine.pickle")

    with mock.patch.object(jax.stages.Compiled, "memory_analysis", return_value=None):
      with self.assertRaisesRegex(ValueError, "has no memory analysis on this backend"):
        _run_main(self, f"compiled_trainstep_file={output}")

    for name in base_engine_compile.KERNEL_NAMES:
      written = base_engine_compile.kernel_save_path(output, name)
      self.assertTrue(os.path.exists(written), f"{name} was not written to {written}")
      self.assertGreater(os.path.getsize(written), 0, written)

  def test_offload_moves_optimizer_out_of_peak(self):
    """Offload shifts the optimizer subtree from device `+state` to `host state`."""
    off_state = self._engine.train_state_avals()
    off = _by_kernel(memory_report.memory_report(self._compiled, off_state))
    on_cfg = _config("optimizer_memory_host_offload=True", data_parallelism=1)
    on_engine, on_compiled = base_engine_compile.compile_engine(on_cfg, maxtext_utils.get_mesh_from_config(on_cfg))
    on_state = on_engine.train_state_avals()
    on = _by_kernel(memory_report.memory_report(on_compiled, on_state))

    optimizer = _subtree_bytes(off_state, "optimizer")
    self.assertGreater(optimizer, 0)
    # All of it moves, scalars included, and nothing of it is left on the device.
    self.assertEqual(_subtree_bytes(on_state, "optimizer", memory=1), optimizer)
    self.assertEqual(_subtree_bytes(on_state, "optimizer"), 0)
    for name in ("fwd_bwd", "accumulate"):
      with self.subTest(kernel=name):
        self.assertEqual(on[name].resident, off[name].resident, "offload changed a kernel it is not passed to")
        # The optimizer moves from `+state` to `host state`; what else each kernel runs beside stays.
        self.assertEqual(off[name].device_not_passed - on[name].device_not_passed, optimizer)
        self.assertEqual((off[name].host_not_passed, on[name].host_not_passed), (0, optimizer))
        self.assertEqual(off[name].device_total - on[name].device_total, optimizer)
    self.assertEqual((off["update"].host_argument, off["update"].host_output), (0, 0))
    # `update` is passed the optimizer either way, so offload can only move its bytes between the
    # device and host columns. Which one is up to the backend: XLA:CPU has a single memory space
    # and counts a pinned_host argument in `argument`.
    self.assertEqual(
        on["update"].argument + on["update"].host_argument, off["update"].argument + off["update"].host_argument
    )


class Zero1MemoryReportTest:
  """Zero-1 shards the optimizer at compile time, so the report must read the state after it."""

  __test__ = False  # materialized and run via `AotParityCpuMeshTest`.

  def test_report_counts_sharded_optimizer(self):
    """Verifies memory report counts Zero-1 sharded optimizer state after compile."""
    cfg = _config("shard_optimizer_over_data=True")
    engine = base_engine_compile.AbstractMaxTextEngine(cfg, maxtext_utils.get_mesh_from_config(cfg))
    # Counted before compiling: compiling re-places this tree in place, so counting it afterwards
    # would read the sharded layout.
    unsharded = _subtree_bytes(engine._read_state_pure(), "optimizer")
    compiled = engine.compile_kernels(base_engine_compile.get_shaped_micro_batch(cfg))
    state = engine.train_state_avals()
    rows = _by_kernel(memory_report.memory_report(compiled, state))

    self.assertIsNotNone(engine._zero1_params_shardings, "Zero-1 never engaged")
    model = _subtree_bytes(state, "model")
    # `accumulate` runs beside the whole train state: its `+state` less the model is the optimizer as counted.
    optimizer = rows["accumulate"].device_not_passed - model
    self.assertEqual(rows["update"].alias, model + optimizer)
    self.assertEqual(rows["fwd_bwd"].device_not_passed, optimizer + rows["accumulate"].output)
    # The pre-compile, unsharded optimizer is ~4x larger and does not match XLA's count.
    self.assertNotEqual(rows["update"].alias, model + unsharded)
    self.assertGreater(unsharded, 3 * optimizer)


_PHASES = {
    "aot_parity": functools.partial(_run_classes, EngineAotParityTest),
    "zero1_memory_report": functools.partial(_run_classes, Zero1MemoryReportTest),
}


class AotParityCpuMeshTest(parameterized.TestCase):
  """Runs the 4-device XAOT suites in-process when 4 CPU devices exist, else in a child per phase."""

  @parameterized.named_parameters(*((phase, phase) for phase in _PHASES))
  def test_phase(self, phase: str):
    """Runs one independent phase of the 4-device XAOT test suite."""
    cpu_mesh_child.run_phase(__file__, phase, _PHASES, num_devices=_REQUIRED_DEVICES)


if __name__ == "__main__":
  cpu_mesh_child.main(_PHASES)
