# Copyright 2023–2027 Google LLC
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

"""Unit tests for TPU compiler defaults and class-fixture grouping in `tests/conftest.py`."""

import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import pytest

from tests.conftest import (
    _CPU_TEST_XLA_DEFAULTS,
    _has_shared_class_fixture,
    _restore_jax_prng_and_libtpu_env,
    _tpu_test_compiler_defaults,
    clear_jax_compilation_cache,
)


class ConftestTpuCompilerDefaultsTest(unittest.TestCase):
  """Tests `_tpu_test_compiler_defaults` and effort-level restoration in `tests/conftest.py`."""

  def _make_fake_config(self, opt_level="O2", mem_level="O2"):
    """Returns a minimal stand-in for `jax.config` with update tracking."""
    cfg = types.SimpleNamespace(
        jax_default_prng_impl="threefry2x32",
        jax_use_shardy_partitioner=True,
        jax_optimization_level=opt_level,
        jax_memory_fitting_level=mem_level,
    )
    cfg.update = lambda key, val: setattr(cfg, key, val)
    return cfg

  def test_tpu_sets_o0_and_o1_and_restores_on_teardown(self):
    fake_cfg = self._make_fake_config(opt_level="O2", mem_level="O2")
    tpu_dev = types.SimpleNamespace(platform="tpu")
    env = {"JAX_PLATFORMS": "", "INPUTS_DEVICE_TYPE": ""}
    with (
        mock.patch.dict(os.environ, env, clear=False),
        mock.patch.object(jax, "config", fake_cfg),
        mock.patch.object(jax, "devices", return_value=[tpu_dev]),
    ):
      os.environ.pop("JAX_OPTIMIZATION_LEVEL", None)
      os.environ.pop("JAX_MEMORY_FITTING_LEVEL", None)
      with _tpu_test_compiler_defaults():
        self.assertEqual(fake_cfg.jax_optimization_level, "O0")
        self.assertEqual(fake_cfg.jax_memory_fitting_level, "O1")
    self.assertEqual(fake_cfg.jax_optimization_level, "O2")
    self.assertEqual(fake_cfg.jax_memory_fitting_level, "O2")

  def test_skips_cpu_and_gpu_and_still_yields(self):
    cases = [
        (
            "jax_platforms_cpu",
            {"JAX_PLATFORMS": "cpu", "INPUTS_DEVICE_TYPE": ""},
            [types.SimpleNamespace(platform="tpu")],
        ),
        ("device_type_cpu", {"JAX_PLATFORMS": "", "INPUTS_DEVICE_TYPE": "cpu"}, [types.SimpleNamespace(platform="tpu")]),
        ("gpu_only", {"JAX_PLATFORMS": "", "INPUTS_DEVICE_TYPE": ""}, [types.SimpleNamespace(platform="gpu")]),
    ]
    for name, env, devices in cases:
      with self.subTest(case=name):
        fake_cfg = self._make_fake_config(opt_level="O2", mem_level="O2")
        yielded = False
        with (
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch.object(jax, "config", fake_cfg),
            mock.patch.object(jax, "devices", return_value=devices),
        ):
          os.environ.pop("JAX_OPTIMIZATION_LEVEL", None)
          os.environ.pop("JAX_MEMORY_FITTING_LEVEL", None)
          with _tpu_test_compiler_defaults():
            yielded = True
            self.assertEqual(fake_cfg.jax_optimization_level, "O2")
            self.assertEqual(fake_cfg.jax_memory_fitting_level, "O2")
        self.assertTrue(yielded)

  def test_respects_caller_env_overrides(self):
    fake_cfg = self._make_fake_config(opt_level="O2", mem_level="O2")
    tpu_dev = types.SimpleNamespace(platform="tpu")
    env = {
        "JAX_PLATFORMS": "",
        "INPUTS_DEVICE_TYPE": "",
        "JAX_OPTIMIZATION_LEVEL": "O2",
        "JAX_MEMORY_FITTING_LEVEL": "O2",
    }
    with (
        mock.patch.dict(os.environ, env, clear=False),
        mock.patch.object(jax, "config", fake_cfg),
        mock.patch.object(jax, "devices", return_value=[tpu_dev]),
    ):
      with _tpu_test_compiler_defaults():
        self.assertEqual(fake_cfg.jax_optimization_level, "O2")
        self.assertEqual(fake_cfg.jax_memory_fitting_level, "O2")

  def test_restore_context_restores_per_test_effort_overrides(self):
    fake_cfg = self._make_fake_config(opt_level="O0", mem_level="O1")
    with mock.patch.object(jax, "config", fake_cfg):
      with _restore_jax_prng_and_libtpu_env():
        fake_cfg.update("jax_optimization_level", "O2")
        fake_cfg.update("jax_memory_fitting_level", "O2")
    self.assertEqual(fake_cfg.jax_optimization_level, "O0")
    self.assertEqual(fake_cfg.jax_memory_fitting_level, "O1")

  def test_pytest_session_runs_conftest_fixtures_cleanly_on_cpu(self):
    """End-to-end check that the autouse session fixture yields cleanly under pytest on CPU."""
    conftest_mod = sys.modules[_has_shared_class_fixture.__module__]
    with tempfile.TemporaryDirectory() as tmpdir:
      workdir = pathlib.Path(tmpdir).resolve()
      (workdir / "smoke_test.py").write_text("def test_ok():\n  assert True\n", encoding="utf-8")
      out = io.StringIO()
      err = io.StringIO()
      sys.modules.pop("smoke_test", None)
      try:
        with (
            mock.patch.dict(
                os.environ,
                {
                    "JAX_PLATFORMS": "cpu",
                    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                    "PYTEST_ADDOPTS": "",
                },
            ),
            contextlib.chdir(workdir),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
          returncode = pytest.main(
              ["-q", "-p", "no:cacheprovider", f"--rootdir={workdir}", "smoke_test.py"],
              plugins=[conftest_mod],
          )
      finally:
        sys.modules.pop("smoke_test", None)
    self.assertEqual(int(returncode), 0, out.getvalue() + err.getvalue())


class ConftestSharedClassFixtureTest(unittest.TestCase):
  """Tests `_has_shared_class_fixture` detection for `setUpClass` and `tearDownClass`."""

  def test_detects_setup_and_teardown_class_hooks(self):
    class PlainCase(unittest.TestCase):
      pass

    class SetUpClassCase(unittest.TestCase):

      @classmethod
      def setUpClass(cls):
        super().setUpClass()
        cls.initialized = True

    class TearDownClassCase(unittest.TestCase):

      @classmethod
      def tearDownClass(cls):
        cls.cleaned = True
        super().tearDownClass()

    class PlainPytestClass:
      pass

    class TeardownPytestClass:

      @classmethod
      def teardown_class(cls):
        pass

    self.assertFalse(_has_shared_class_fixture(types.SimpleNamespace(cls=PlainCase)))
    self.assertTrue(_has_shared_class_fixture(types.SimpleNamespace(cls=SetUpClassCase)))
    self.assertTrue(_has_shared_class_fixture(types.SimpleNamespace(cls=TearDownClassCase)))
    self.assertFalse(_has_shared_class_fixture(types.SimpleNamespace(cls=PlainPytestClass)))
    self.assertTrue(_has_shared_class_fixture(types.SimpleNamespace(cls=TeardownPytestClass)))

  def test_ignores_framework_default_absltest_setup_class_and_groups_custom_overrides(self):
    """Framework-default `absltest.TestCase.setUpClass` must not group stateless subclasses."""

    class PlainAbslCase(absltest.TestCase):
      pass

    class PlainParameterizedCase(parameterized.TestCase):
      pass

    # Simulate `absl-py` versions (e.g., 2.5.1) where `absltest.TestCase` defines its own
    # `setUpClass` shim in `absl.testing.absltest`.
    class SimulatedAbslBase(unittest.TestCase):

      @classmethod
      def setUpClass(cls):
        super().setUpClass()
        cls.framework_init = True

    SimulatedAbslBase.setUpClass.__func__.__module__ = "absl.testing.absltest"
    SimulatedAbslBase.__module__ = "absl.testing.absltest"

    class StatelessAbslSubclass(SimulatedAbslBase):
      pass

    class CustomSetUpAbslSubclass(SimulatedAbslBase):

      @classmethod
      def setUpClass(cls):
        super().setUpClass()
        cls.shared = True

    class CustomTearDownAbslSubclass(SimulatedAbslBase):

      @classmethod
      def tearDownClass(cls):
        cls.cleaned = True
        super().tearDownClass()

    class CustomSetUpMixin:

      @classmethod
      def setUpClass(cls):
        cls.mixin_init = True
        super().setUpClass()

    class LeftMixinAbslSubclass(CustomSetUpMixin, SimulatedAbslBase):
      pass

    class UnreachableMixinAbslSubclass(SimulatedAbslBase, CustomSetUpMixin):
      pass

    class CustomSetUpBase(unittest.TestCase):

      @classmethod
      def setUpClass(cls):
        super().setUpClass()
        cls.base_init = True

    class DiamondAbslSubclass(SimulatedAbslBase, CustomSetUpBase):
      pass

    @absltest.skipThisClass("abstract shared base")
    class SkipThisClassWithSetUp(absltest.TestCase):

      @classmethod
      def setUpClass(cls):
        super().setUpClass()
        cls.shared = True

    class ConcreteSkipThisClassSubclass(SkipThisClassWithSetUp):
      pass

    @absltest.skipThisClass("stateless shared base")
    class StatelessSkipThisClassBase(absltest.TestCase):
      pass

    class ConcreteStatelessSkipThisClassSubclass(StatelessSkipThisClassBase):
      pass

    self.assertFalse(_has_shared_class_fixture(types.SimpleNamespace(cls=PlainAbslCase)))
    self.assertFalse(_has_shared_class_fixture(types.SimpleNamespace(cls=PlainParameterizedCase)))
    self.assertFalse(_has_shared_class_fixture(types.SimpleNamespace(cls=StatelessAbslSubclass)))
    self.assertTrue(_has_shared_class_fixture(types.SimpleNamespace(cls=CustomSetUpAbslSubclass)))
    self.assertTrue(_has_shared_class_fixture(types.SimpleNamespace(cls=CustomTearDownAbslSubclass)))
    self.assertTrue(_has_shared_class_fixture(types.SimpleNamespace(cls=LeftMixinAbslSubclass)))
    self.assertFalse(_has_shared_class_fixture(types.SimpleNamespace(cls=UnreachableMixinAbslSubclass)))
    self.assertTrue(_has_shared_class_fixture(types.SimpleNamespace(cls=DiamondAbslSubclass)))
    self.assertTrue(_has_shared_class_fixture(types.SimpleNamespace(cls=ConcreteSkipThisClassSubclass)))
    self.assertFalse(_has_shared_class_fixture(types.SimpleNamespace(cls=ConcreteStatelessSkipThisClassSubclass)))

  def test_auto_xdist_group_runs_before_late_registered_xdist_worker_hook(self):
    """Verifies conftest marks `xdist_group` before plugins registered after conftest (like xdist 3.x)."""
    conftest_mod = sys.modules[_has_shared_class_fixture.__module__]
    observed_groups = {}

    class _FakeXdistWorkerPlugin:
      """Mimics pytest-xdist 3.x WorkerInteractor registered after conftest loading."""

      def pytest_collection_modifyitems(self, config, items):
        del config
        for item in items:
          mark = item.get_closest_marker("xdist_group")
          observed_groups[item.nodeid] = mark.args[0] if (mark and mark.args) else None

    sample = (
        "import unittest\n"
        "import pytest\n"
        "def _fw_setup(cls):\n"
        "  super(SimulatedAbslBase, cls).setUpClass()\n"
        "_fw_setup.__module__ = 'absl.testing.absltest'\n"
        "class SimulatedAbslBase(unittest.TestCase):\n"
        "  setUpClass = classmethod(_fw_setup)\n"
        "SimulatedAbslBase.__module__ = 'absl.testing.absltest'\n"
        "class GroupedCase(unittest.TestCase):\n"
        "  @classmethod\n"
        "  def setUpClass(cls):\n"
        "    super().setUpClass()\n"
        "  def test_a(self): pass\n"
        "  def test_b(self): pass\n"
        "class StatelessCase(unittest.TestCase):\n"
        "  def test_c(self): pass\n"
        "class StatelessAbslCase(SimulatedAbslBase):\n"
        "  def test_f(self): pass\n"
        "class GroupedAbslCase(SimulatedAbslBase):\n"
        "  @classmethod\n"
        "  def setUpClass(cls):\n"
        "    super().setUpClass()\n"
        "  def test_g(self): pass\n"
        "class TestFixtureGroupedPytestCase:\n"
        "  @pytest.fixture(scope='class', autouse=True)\n"
        "  def shared(self): yield\n"
        "  def test_d(self): pass\n"
        "class TestStatelessPytestCase:\n"
        "  def test_e(self): pass\n"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      workdir = pathlib.Path(tmpdir).resolve()
      (workdir / "group_order_test.py").write_text(sample, encoding="utf-8")
      out = io.StringIO()
      err = io.StringIO()
      sys.modules.pop("group_order_test", None)
      try:
        with (
            mock.patch.dict(
                os.environ,
                {
                    "JAX_PLATFORMS": "cpu",
                    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                    "PYTEST_ADDOPTS": "",
                },
            ),
            contextlib.chdir(workdir),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
          # Register conftest_mod first and _FakeXdistWorkerPlugin second (the exact order in
          # pytest-xdist 3.x `remote.py`, where `_prepareconfig` loads conftest before registering
          # `WorkerInteractor`). Without `tryfirst=True`, pluggy's LIFO order runs the worker
          # plugin first and misses every auto-added `xdist_group` marker.
          returncode = pytest.main(
              ["--collect-only", "-q", "-p", "no:cacheprovider", f"--rootdir={workdir}", "group_order_test.py"],
              plugins=[conftest_mod, _FakeXdistWorkerPlugin()],
          )
      finally:
        sys.modules.pop("group_order_test", None)
    self.assertEqual(int(returncode), 0, out.getvalue() + err.getvalue())
    self.assertEqual(
        observed_groups["group_order_test.py::GroupedCase::test_a"],
        "group_order_test_GroupedCase",
    )
    self.assertEqual(
        observed_groups["group_order_test.py::GroupedCase::test_b"],
        "group_order_test_GroupedCase",
    )
    self.assertIsNone(observed_groups["group_order_test.py::StatelessCase::test_c"])
    self.assertIsNone(observed_groups["group_order_test.py::StatelessAbslCase::test_f"])
    self.assertEqual(
        observed_groups["group_order_test.py::GroupedAbslCase::test_g"],
        "group_order_test_GroupedAbslCase",
    )
    self.assertEqual(
        observed_groups["group_order_test.py::TestFixtureGroupedPytestCase::test_d"],
        "group_order_test_TestFixtureGroupedPytestCase",
    )
    self.assertIsNone(observed_groups["group_order_test.py::TestStatelessPytestCase::test_e"])

  def test_skipped_parameterized_class_gets_zero_weight_with_conftest_and_class_split(self):
    """End-to-end check that `@pytest.mark.skip` above `@parameterized.product` gets 0 weight in class_split."""
    conftest_mod = sys.modules[_has_shared_class_fixture.__module__]
    sample = (
        "from absl.testing import parameterized\n"
        "import pytest\n"
        "class SkippedParamCase(parameterized.TestCase):\n"
        "  @pytest.mark.skip(reason='disabled')\n"
        "  @parameterized.product(i=list(range(8)))\n"
        "  def test_skip(self, i):\n"
        "    del i\n"
        "class RealA(parameterized.TestCase):\n"
        "  def test_a(self): pass\n"
        "class RealB(parameterized.TestCase):\n"
        "  def test_b(self): pass\n"
        "class RealC(parameterized.TestCase):\n"
        "  def test_c(self): pass\n"
    )
    # Asymmetric durations (fallback = 10s > RealB/RealC = 5s): without zero-weighting the 8 skipped
    # cases, they are dealt ahead of RealB/RealC (reaching 50s vs 50s) and push RealB onto shard 0.
    durations = {
        "param_skip_test.py::RealA::test_a": 20.0,
        "param_skip_test.py::RealB::test_b": 5.0,
        "param_skip_test.py::RealC::test_c": 5.0,
    }
    shard_nodeids = []
    with tempfile.TemporaryDirectory() as tmpdir:
      workdir = pathlib.Path(tmpdir).resolve()
      (workdir / "param_skip_test.py").write_text(sample, encoding="utf-8")
      (workdir / ".test_durations").write_text(json.dumps(durations), encoding="utf-8")
      for group_idx in (1, 2):
        out = io.StringIO()
        err = io.StringIO()
        sys.modules.pop("param_skip_test", None)
        try:
          with (
              mock.patch.dict(
                  os.environ,
                  {
                      "JAX_PLATFORMS": "cpu",
                      "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                      "PYTEST_ADDOPTS": "",
                  },
              ),
              contextlib.chdir(workdir),
              contextlib.redirect_stdout(out),
              contextlib.redirect_stderr(err),
          ):
            returncode = pytest.main(
                [
                    "--collect-only",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    f"--rootdir={workdir}",
                    "--class-splits=2",
                    f"--class-group={group_idx}",
                    "--class-split-by=xdist_group",
                    "param_skip_test.py",
                ],
                plugins=[conftest_mod],
            )
        finally:
          sys.modules.pop("param_skip_test", None)
        self.assertEqual(int(returncode), 0, out.getvalue() + err.getvalue())
        shard_nodeids.append([line for line in out.getvalue().splitlines() if line.startswith("param_skip_test.py::")])
    self.assertIn("param_skip_test.py::RealA::test_a", shard_nodeids[0])
    self.assertNotIn("param_skip_test.py::RealB::test_b", shard_nodeids[0])
    self.assertNotIn("param_skip_test.py::RealC::test_c", shard_nodeids[0])
    self.assertIn("param_skip_test.py::RealB::test_b", shard_nodeids[1])
    self.assertIn("param_skip_test.py::RealC::test_c", shard_nodeids[1])
    self.assertEqual(sum(len(s) for s in shard_nodeids), 11)

  def test_tpu7x_only_marker_skips_non_tpu7x_and_runs_on_tpu7x(self):
    """Verifies `tpu7x_only` is treated as a hardware marker and skips dynamically on non-TPU7x."""
    conftest_mod = sys.modules[_has_shared_class_fixture.__module__]
    observed_markers = {}

    class _MarkerCollector:
      """Captures markers applied during collection."""

      def pytest_collection_modifyitems(self, config, items):
        del config
        for item in items:
          observed_markers[item.name] = {m.name for m in item.iter_markers()}

    sample = "import pytest\n@pytest.mark.tpu7x_only\ndef test_only_tpu7x():\n  assert True\n"
    outcomes = {}

    class _OutcomeRecorder:
      """Records setup/call outcomes for each executed item."""

      def pytest_runtest_logreport(self, report):
        if report.when == "setup" and report.skipped:
          outcomes[report.nodeid] = "skipped"
        elif report.when == "call":
          outcomes[report.nodeid] = report.outcome

    with tempfile.TemporaryDirectory() as tmpdir:
      workdir = pathlib.Path(tmpdir).resolve()
      (workdir / "tpu7x_marker_test.py").write_text(sample, encoding="utf-8")
      for label, devices in (
          ("v6e", [types.SimpleNamespace(platform="tpu", device_kind="TPU v6 lite")]),
          ("tpu7x", [types.SimpleNamespace(platform="tpu", device_kind="TPU7x")]),
      ):
        outcomes.clear()
        observed_markers.clear()
        out = io.StringIO()
        err = io.StringIO()
        sys.modules.pop("tpu7x_marker_test", None)
        try:
          with (
              mock.patch.dict(
                  os.environ,
                  {
                      "JAX_PLATFORMS": "cpu",
                      "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                      "PYTEST_ADDOPTS": "",
                  },
              ),
              mock.patch.object(jax, "devices", return_value=devices),
              contextlib.chdir(workdir),
              contextlib.redirect_stdout(out),
              contextlib.redirect_stderr(err),
          ):
            returncode = pytest.main(
                ["-q", "-p", "no:cacheprovider", f"--rootdir={workdir}", "tpu7x_marker_test.py"],
                plugins=[conftest_mod, _MarkerCollector(), _OutcomeRecorder()],
            )
        finally:
          sys.modules.pop("tpu7x_marker_test", None)
        self.assertEqual(int(returncode), 0, f"{label}: {out.getvalue() + err.getvalue()}")
        self.assertIn("tpu7x_only", observed_markers["test_only_tpu7x"])
        self.assertNotIn("cpu_only", observed_markers["test_only_tpu7x"])
        expected_outcome = "passed" if label == "tpu7x" else "skipped"
        self.assertEqual(outcomes["tpu7x_marker_test.py::test_only_tpu7x"], expected_outcome)

  def test_pytest_markers_propagate_both_above_and_below_parameterized(self):
    """Verifies `@pytest.mark.*` propagates to absl parameterized methods in either decorator order."""
    conftest_mod = sys.modules[_has_shared_class_fixture.__module__]
    observed_markers = {}

    class _MarkerCollector:
      """Captures markers applied during collection."""

      def pytest_collection_modifyitems(self, config, items):
        del config
        for item in items:
          observed_markers[item.name] = {m.name for m in item.iter_markers()}

    sample = (
        "from absl.testing import parameterized\n"
        "import pytest\n"
        "class ParamOrderCase(parameterized.TestCase):\n"
        "  @parameterized.named_parameters(('a', 1), ('b', 2))\n"
        "  @pytest.mark.integration_test\n"
        "  @pytest.mark.tpu_only\n"
        "  @pytest.mark.skip_on_tpu7x\n"
        "  def test_below(self, x):\n"
        "    assert x > 0\n"
        "  @pytest.mark.tpu_only\n"
        "  @pytest.mark.tpu7x_only\n"
        "  @parameterized.named_parameters(('c', 3))\n"
        "  def test_above(self, x):\n"
        "    assert x > 0\n"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      workdir = pathlib.Path(tmpdir).resolve()
      (workdir / "param_order_test.py").write_text(sample, encoding="utf-8")
      out = io.StringIO()
      err = io.StringIO()
      sys.modules.pop("param_order_test", None)
      try:
        with (
            mock.patch.dict(
                os.environ,
                {
                    "JAX_PLATFORMS": "cpu",
                    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                    "PYTEST_ADDOPTS": "",
                },
            ),
            contextlib.chdir(workdir),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
          returncode = pytest.main(
              ["--collect-only", "-q", "-p", "no:cacheprovider", f"--rootdir={workdir}", "param_order_test.py"],
              plugins=[conftest_mod, _MarkerCollector()],
          )
      finally:
        sys.modules.pop("param_order_test", None)
    self.assertEqual(int(returncode), 0, out.getvalue() + err.getvalue())
    for name in ("test_below_a", "test_below_b"):
      self.assertTrue(
          {"integration_test", "tpu_only", "skip_on_tpu7x"}.issubset(observed_markers[name]),
          observed_markers,
      )
      self.assertNotIn("cpu_only", observed_markers[name])
    self.assertTrue({"tpu_only", "tpu7x_only"}.issubset(observed_markers["test_above_c"]), observed_markers)
    self.assertNotIn("cpu_only", observed_markers["test_above_c"])

  def test_get_changed_tests_gated_on_newly_added_markexpr(self):
    """`get_changed_tests` only runs when `-m` references `newly_added`."""
    conftest_mod = sys.modules[_has_shared_class_fixture.__module__]
    sample = "def test_alpha():\n  assert True\n"
    with tempfile.TemporaryDirectory() as tmpdir:
      workdir = pathlib.Path(tmpdir).resolve()
      test_file = workdir / "sample_newly_added_test.py"
      test_file.write_text(sample, encoding="utf-8")

      observed_markers = {}

      class _MarkerCollector:
        """Records markers applied to collected items."""

        def pytest_collection_modifyitems(self, config, items):
          del config
          for item in items:
            observed_markers[item.name] = {m.name for m in item.iter_markers()}

      for markexpr, expect_called in (
          (None, False),
          ("decoupled_target", False),
          ("not tpu_only and not gpu_only", False),
          ("not scheduled_only or newly_added", True),
      ):
        observed_markers.clear()
        args = ["--collect-only", "-q", "-p", "no:cacheprovider", f"--rootdir={workdir}"]
        if markexpr is not None:
          args.extend(["-m", markexpr])
        args.append("sample_newly_added_test.py")

        out = io.StringIO()
        err = io.StringIO()
        sys.modules.pop("sample_newly_added_test", None)
        try:
          with (
              mock.patch.object(
                  conftest_mod,
                  "get_changed_tests",
                  return_value={("sample_newly_added_test.py", "test_alpha")},
              ) as mock_get_changed,
              mock.patch.dict(
                  os.environ,
                  {
                      "JAX_PLATFORMS": "cpu",
                      "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                      "PYTEST_ADDOPTS": "",
                  },
              ),
              contextlib.chdir(workdir),
              contextlib.redirect_stdout(out),
              contextlib.redirect_stderr(err),
          ):
            returncode = pytest.main(args, plugins=[conftest_mod, _MarkerCollector()])
        finally:
          sys.modules.pop("sample_newly_added_test", None)

        self.assertIn(int(returncode), (0, 5), out.getvalue() + err.getvalue())
        if expect_called:
          mock_get_changed.assert_called_once()
          self.assertIn("newly_added", observed_markers["test_alpha"])
        else:
          mock_get_changed.assert_not_called()
          self.assertNotIn("newly_added", observed_markers.get("test_alpha", set()))

  def test_cpu_xla_defaults_disable_multi_thread_eigen(self):
    """Explicit CPU test runs default `--xla_cpu_multi_thread_eigen=false`."""
    self.assertIn(("--xla_cpu_multi_thread_eigen", "false"), _CPU_TEST_XLA_DEFAULTS)

  def test_restore_preserves_and_resets_compilation_cache_state(self):
    """`_restore_jax_prng_and_libtpu_env` restores cache config and resets latched JAX cache state."""
    from jax._src import compilation_cache as cc_internal  # pylint: disable=import-outside-toplevel
    from jax.experimental.compilation_cache import compilation_cache  # pylint: disable=import-outside-toplevel

    orig_enabled = jax.config.jax_enable_compilation_cache
    orig_dir = jax.config.jax_compilation_cache_dir
    fake_backend = types.SimpleNamespace(
        platform="tpu",
        runtime_type="tfrt",
        supports_executable_serialization=True,
    )
    try:
      with tempfile.TemporaryDirectory() as dir_a, tempfile.TemporaryDirectory() as dir_b:
        jax.config.update("jax_enable_compilation_cache", True)
        jax.config.update("jax_compilation_cache_dir", dir_a)
        compilation_cache.reset_cache()

        # 1. Disabling compilation cache latches _cache_used=False; teardown must restore True AND unlatch.
        with _restore_jax_prng_and_libtpu_env():
          jax.config.update("jax_enable_compilation_cache", False)
          compilation_cache.reset_cache()
          self.assertFalse(cc_internal.is_cache_used(fake_backend))
        self.assertTrue(jax.config.jax_enable_compilation_cache)
        self.assertTrue(cc_internal.is_cache_used(fake_backend))

        # 2. Mutating cache dir binds _cache to dir_b; teardown must restore dir_a AND reset _cache.
        with _restore_jax_prng_and_libtpu_env():
          jax.config.update("jax_compilation_cache_dir", dir_b)
          compilation_cache.reset_cache()
          cache_b = cc_internal._get_cache(fake_backend)  # pylint: disable=protected-access
          self.assertIsNotNone(cache_b)
          self.assertEqual(str(cache_b._path), dir_b)  # pylint: disable=protected-access
        self.assertEqual(jax.config.jax_compilation_cache_dir, dir_a)
        cache_a = cc_internal._get_cache(fake_backend)  # pylint: disable=protected-access
        self.assertIsNotNone(cache_a)
        self.assertEqual(str(cache_a._path), dir_a)  # pylint: disable=protected-access

        # 3. Leaving cache config unchanged does not needlessly reset the cache.
        with mock.patch.object(compilation_cache, "reset_cache") as mock_reset:
          with _restore_jax_prng_and_libtpu_env():
            pass
        mock_reset.assert_not_called()

        # 4. Module-exit teardown clears latched cache state so the next module can disable the cache.
        self.assertTrue(cc_internal.is_cache_used(fake_backend))
        gen = clear_jax_compilation_cache.__wrapped__()
        next(gen)
        with mock.patch.object(jax, "clear_caches"):
          next(gen, None)
        jax.config.update("jax_enable_compilation_cache", False)
        self.assertFalse(cc_internal.is_cache_used(fake_backend))
    finally:
      jax.config.update("jax_enable_compilation_cache", orig_enabled)
      jax.config.update("jax_compilation_cache_dir", orig_dir)
      compilation_cache.reset_cache()


if __name__ == "__main__":
  absltest.main()
