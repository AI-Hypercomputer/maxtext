# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for tools/dev/process_test_results.py."""

import contextlib
import io
import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET
from tools.dev import process_test_results

extract_job_name = process_test_results.extract_job_name
process_testcase = process_test_results.process_testcase
extract_shard_layout = process_test_results.extract_shard_layout
find_missing_shards = process_test_results.find_missing_shards

_ONE_TEST_SUITE_500S = '<testsuite><testcase name="t" classname="m.D" time="500.0"/></testsuite>'


class ProcessTestResultsTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    # The real budgets would trip on the made-up durations below; budget tests set their own.
    budgets = mock.patch.dict(process_test_results.SUITE_BUDGET_SEC, {}, clear=True)
    budgets.start()
    self.addCleanup(budgets.stop)

  def test_extract_job_name(self):
    self.assertEqual(extract_job_name("test-results-gpu-unit-1.xml"), "gpu-unit")
    self.assertEqual(extract_job_name("test-results-tpu-unit-1.xml"), "tpu-unit")
    self.assertEqual(
        extract_job_name("test-results-cpu-torch-reference-1.xml"),
        "cpu-torch-reference",
    )
    self.assertEqual(
        extract_job_name("test-results-tpu7x-post-training-unit-2.xml"),
        "tpu7x-post-training-unit",
    )
    self.assertEqual(extract_job_name("test-results-cpu-1.xml"), "cpu")
    self.assertEqual(extract_job_name("random.xml"), "unknown")

  def test_extract_job_name_drops_shard_layout_suffix(self):
    self.assertEqual(extract_job_name("test-results-tpu-unit-1of3.xml"), "tpu-unit")
    self.assertEqual(
        extract_job_name("test-results-tpu7x-post-training-unit-2of2.xml"),
        "tpu7x-post-training-unit",
    )

  def test_extract_shard_layout(self):
    self.assertEqual(extract_shard_layout("test-results-tpu-unit-1of3.xml"), (1, 3))
    self.assertEqual(extract_shard_layout("results/test-results-cpu-post-training-unit-2of2.xml"), (2, 2))
    self.assertEqual(extract_shard_layout("test-results-tpu-unit-2.xml"), (2, None))
    self.assertIsNone(extract_shard_layout("test-results-decoupled-targeted.xml"))
    self.assertIsNone(extract_shard_layout("random.xml"))

  def test_process_testcase_flavor_isolation(self):
    """Verifies that different test flavors have isolated baselines and do not trigger false regressions."""
    baseline_data = {
        "cpu-unit::tests.unit.qk_clip_test.QKClipMLATest.test_mla_dot_product_integration": 0.94,
        "gpu-unit::tests.unit.qk_clip_test.QKClipMLATest.test_mla_dot_product_integration": 15.0,
    }
    new_baseline = {}

    testcase_xml = ET.Element(
        "testcase",
        {
            "name": "test_mla_dot_product_integration",
            "classname": "tests.unit.qk_clip_test.QKClipMLATest",
            "time": "15.99",
        },
    )

    # Process under gpu-unit flavor. 15.99s compared against 15.0s baseline for gpu-unit should NOT trigger regression.
    failed = process_testcase(
        testcase_xml,
        "test-results-gpu-unit-1.xml",
        "gpu-unit",
        baseline_data,
        new_baseline,
    )
    self.assertIs(failed, False)
    self.assertIn(
        "gpu-unit::tests.unit.qk_clip_test.QKClipMLATest.test_mla_dot_product_integration",
        new_baseline,
    )
    self.assertEqual(
        new_baseline["gpu-unit::tests.unit.qk_clip_test.QKClipMLATest.test_mla_dot_product_integration"],
        15.99,
    )

  def test_process_testcase_regression_enforced_for_non_excluded_module(self):
    """Verifies that a genuine regression in a non-excluded module returns True."""
    baseline_data = {
        "gpu-unit::tests.unit.slow_test.SlowTest.test_slow": 1.0,
    }
    new_baseline = {}

    testcase_xml = ET.Element(
        "testcase",
        {
            "name": "test_slow",
            "classname": "tests.unit.slow_test.SlowTest",
            "time": "20.0",
        },
    )

    failed = process_testcase(
        testcase_xml,
        "test-results-gpu-unit-1.xml",
        "gpu-unit",
        baseline_data,
        new_baseline,
    )
    self.assertIs(failed, True)

  def test_process_testcase_regression_warn_only_for_excluded_module(self):
    """Verifies that a regression in an excluded module (moe_test) returns False."""
    baseline_data = {
        "tpu-unit::tests.unit.moe_test.RoutedMoeTest.test_ragged_sort": 25.0,
    }
    new_baseline = {}

    testcase_xml = ET.Element(
        "testcase",
        {
            "name": "test_ragged_sort",
            "classname": "tests.unit.moe_test.RoutedMoeTest",
            "time": "130.0",
        },
    )

    failed = process_testcase(
        testcase_xml,
        "test-results-tpu-unit-1.xml",
        "tpu-unit",
        baseline_data,
        new_baseline,
    )
    self.assertIs(failed, False)

  def test_process_testcase_regression_warn_only_for_attention_test(self):
    """Verifies that a regression in attention_test (excluded) returns False."""
    baseline_data = {
        "tpu-unit::tests.unit.attention_test.AttentionTest.test_ring_cp": 5.0,
    }
    new_baseline = {}

    testcase_xml = ET.Element(
        "testcase",
        {
            "name": "test_ring_cp",
            "classname": "tests.unit.attention_test.AttentionTest",
            "time": "40.0",
        },
    )

    failed = process_testcase(
        testcase_xml,
        "test-results-tpu-unit-1.xml",
        "tpu-unit",
        baseline_data,
        new_baseline,
    )
    self.assertIs(failed, False)

  def test_process_testcase_regression_enforced_for_megablox_gmm_3d_test(self):
    """megablox_gmm_3d_test left the warn-only list once the class split ended its shard-position swings."""
    testcase_xml = ET.Element(
        "testcase",
        {"name": "test_gmm_3d_lhs", "classname": "tests.unit.megablox_gmm_3d_test.Gmm3dTest", "time": "40.0"},
    )

    failed = process_testcase(
        testcase_xml,
        "test-results-tpu-unit-1of3.xml",
        "tpu-unit",
        {"tpu-unit::tests.unit.megablox_gmm_3d_test.Gmm3dTest.test_gmm_3d_lhs": 5.0},
        {},
    )
    self.assertIs(failed, True)

  def test_process_testcase_regression_warn_only_for_function_style_test_in_excluded_module(self):
    """Verifies that a module-level test function in an excluded module is warn-only too.

    For a plain test function the junit classname is the module itself, with no class segment.
    """
    baseline_data = {
        "tpu-unit::tests.unit.moe_test.test_ragged_sort_grad": 25.0,
    }
    new_baseline = {}

    testcase_xml = ET.Element(
        "testcase",
        {
            "name": "test_ragged_sort_grad",
            "classname": "tests.unit.moe_test",
            "time": "130.0",
        },
    )

    failed = process_testcase(
        testcase_xml,
        "test-results-tpu-unit-1.xml",
        "tpu-unit",
        baseline_data,
        new_baseline,
    )
    self.assertIs(failed, False)

  def test_process_testcase_regression_enforced_for_module_whose_name_merely_starts_like_an_excluded_one(self):
    """`tests.unit.moe_test_extra` is not `tests.unit.moe_test`; the match must compare whole dotted names."""
    baseline_data = {
        "tpu-unit::tests.unit.moe_test_extra.ExtraTest.test_slow": 1.0,
    }
    new_baseline = {}

    testcase_xml = ET.Element(
        "testcase",
        {
            "name": "test_slow",
            "classname": "tests.unit.moe_test_extra.ExtraTest",
            "time": "20.0",
        },
    )

    failed = process_testcase(
        testcase_xml,
        "test-results-tpu-unit-1.xml",
        "tpu-unit",
        baseline_data,
        new_baseline,
    )
    self.assertIs(failed, True)

  def test_process_testcase_skipped_returns_false(self):
    """Verifies that skipped tests return False and do not update baseline."""
    testcase_xml = ET.Element(
        "testcase",
        {"name": "test_skip", "classname": "tests.unit.foo.Bar", "time": "0.0"},
    )
    ET.SubElement(testcase_xml, "skipped")
    new_baseline = {}

    failed = process_testcase(
        testcase_xml,
        "test-results-tpu-unit-1.xml",
        "tpu-unit",
        {},
        new_baseline,
    )
    self.assertIs(failed, False)
    self.assertEqual(new_baseline, {})

  def test_process_testcase_failed_returns_false(self):
    """Verifies that failed tests return False and do not update baseline."""
    testcase_xml = ET.Element(
        "testcase",
        {"name": "test_fail", "classname": "tests.unit.foo.Bar", "time": "5.0"},
    )
    ET.SubElement(testcase_xml, "failure")
    new_baseline = {}

    failed = process_testcase(
        testcase_xml,
        "test-results-tpu-unit-1.xml",
        "tpu-unit",
        {},
        new_baseline,
    )
    self.assertIs(failed, False)
    self.assertEqual(new_baseline, {})

  def _write_suite(self, path, cases):
    """Writes a junit XML file with one <testcase> per (name, classname, time) tuple."""
    suite = ET.Element("testsuite")
    for name, classname, time in cases:
      ET.SubElement(suite, "testcase", {"name": name, "classname": classname, "time": time})
    ET.ElementTree(suite).write(path)

  def _run_main(self, argv):
    """Runs main() with the given arguments and returns its exit code."""
    with mock.patch("sys.argv", ["process_test_results.py"] + argv):
      with self.assertRaises(SystemExit) as cm:
        process_test_results.main()
    return cm.exception.code

  def test_main_adding_new_test_in_module_does_not_trigger_module_regression(self):
    """Verifies that adding new tests to a module does not trigger a per-module regression alert."""
    with tempfile.TemporaryDirectory() as tmpdir:
      self._write_suite(
          os.path.join(tmpdir, "test-results-tpu-unit-1.xml"),
          [
              ("test_existing", "tests.unit.some_test.SomeTest", "20.0"),
              ("test_newly_added", "tests.unit.some_test.SomeTest", "30.0"),
          ],
      )
      baseline_path = os.path.join(tmpdir, "baseline.json")
      with open(baseline_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "tpu-unit::tests.unit.some_test.SomeTest.test_existing": 20.0,
                "tpu-unit::MODULE::tests.unit.some_test": 20.0,
            },
            f,
        )
      save_baseline_path = os.path.join(tmpdir, "new_baseline.json")

      code = self._run_main([tmpdir, "--baseline", baseline_path, "--save-baseline", save_baseline_path])

      self.assertEqual(code, 0)
      with open(save_baseline_path, "r", encoding="utf-8") as f:
        saved = json.load(f)
      self.assertNotIn("tpu-unit::MODULE::tests.unit.some_test", saved)

  def test_main_records_reported_tests_and_skips_dashboard_for_a_flavor_with_a_missing_shard(self):
    """The tests that ran are recorded, the missing shard's tests keep their entries, and the short total stays off."""
    with tempfile.TemporaryDirectory() as tmpdir:
      self._write_suite(
          os.path.join(tmpdir, "test-results-tpu-unit-1of2.xml"),
          [("test_a", "tests.unit.some_test.SomeTest", "25.0")],
      )
      self._write_suite(
          os.path.join(tmpdir, "test-results-gpu-unit-1of1.xml"),
          [("test_a", "tests.unit.some_test.SomeTest", "7.0")],
      )
      baseline_path = os.path.join(tmpdir, "baseline.json")
      with open(baseline_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "tpu-unit::tests.unit.some_test.SomeTest.test_a": 20.0,
                "tpu-unit::tests.unit.some_test.SomeTest.test_b": 30.0,
                "gpu-unit::tests.unit.some_test.SomeTest.test_a": 5.0,
            },
            f,
        )
      save_baseline_path = os.path.join(tmpdir, "new_baseline.json")
      benchmark_path = os.path.join(tmpdir, "benchmark.json")

      out = io.StringIO()
      with contextlib.redirect_stdout(out):
        code = self._run_main(
            [
                tmpdir,
                "--baseline",
                baseline_path,
                "--save-baseline",
                save_baseline_path,
                "--output-benchmark",
                benchmark_path,
            ]
        )

      self.assertEqual(code, 0)
      self.assertIn(
          "::warning::[PARTIAL RESULTS] Flavor tpu-unit has no result file for worker group(s) 2.", out.getvalue()
      )
      with open(save_baseline_path, "r", encoding="utf-8") as f:
        saved = json.load(f)
      self.assertEqual(saved["tpu-unit::tests.unit.some_test.SomeTest.test_a"], 25.0)
      self.assertEqual(saved["tpu-unit::tests.unit.some_test.SomeTest.test_b"], 30.0)
      self.assertEqual(saved["gpu-unit::tests.unit.some_test.SomeTest.test_a"], 7.0)
      with open(benchmark_path, "r", encoding="utf-8") as f:
        names = [b["name"] for b in json.load(f)]
      self.assertIn("Total GPU-UNIT Tests Duration", names)
      self.assertNotIn("Total TPU-UNIT Tests Duration", names)

  def test_main_still_checks_regressions_in_a_flavor_with_a_missing_shard(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      self._write_suite(
          os.path.join(tmpdir, "test-results-tpu-unit-1of2.xml"),
          [("test_a", "tests.unit.some_test.SomeTest", "60.0")],
      )
      baseline_path = os.path.join(tmpdir, "baseline.json")
      with open(baseline_path, "w", encoding="utf-8") as f:
        json.dump({"tpu-unit::tests.unit.some_test.SomeTest.test_a": 20.0}, f)

      code = self._run_main([tmpdir, "--baseline", baseline_path])

    self.assertEqual(code, 1)

  def test_main_updates_entries_when_all_shards_are_present(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      self._write_suite(
          os.path.join(tmpdir, "test-results-tpu-unit-1of2.xml"),
          [("test_a", "tests.unit.some_test.SomeTest", "20.0")],
      )
      self._write_suite(
          os.path.join(tmpdir, "test-results-tpu-unit-2of2.xml"),
          [("test_b", "tests.unit.some_test.SomeTest", "30.0")],
      )
      save_baseline_path = os.path.join(tmpdir, "new_baseline.json")
      benchmark_path = os.path.join(tmpdir, "benchmark.json")

      code = self._run_main([tmpdir, "--save-baseline", save_baseline_path, "--output-benchmark", benchmark_path])

      self.assertEqual(code, 0)
      with open(save_baseline_path, "r", encoding="utf-8") as f:
        saved = json.load(f)
      self.assertEqual(saved["tpu-unit::tests.unit.some_test.SomeTest.test_b"], 30.0)
      with open(benchmark_path, "r", encoding="utf-8") as f:
        names = [b["name"] for b in json.load(f)]
      self.assertIn("Total TPU-UNIT Tests Duration", names)

  def test_main_writes_no_benchmark_file_when_no_flavor_has_dashboard_totals(self):
    """github-action-benchmark fails on an empty list, so no file is written and the workflow skips that step."""
    with tempfile.TemporaryDirectory() as tmpdir:
      self._write_suite(
          os.path.join(tmpdir, "test-results-tpu-unit-1of2.xml"),
          [("test_a", "tests.unit.some_test.SomeTest", "25.0")],
      )
      self._write_suite(
          os.path.join(tmpdir, "test-results-cpu-unit-1of1.xml"),
          [("test_a", "tests.unit.some_test.SomeTest", "7.0")],
      )
      save_baseline_path = os.path.join(tmpdir, "new_baseline.json")
      benchmark_path = os.path.join(tmpdir, "benchmark.json")

      code = self._run_main([tmpdir, "--save-baseline", save_baseline_path, "--output-benchmark", benchmark_path])

      self.assertEqual(code, 0)
      self.assertFalse(os.path.exists(benchmark_path))
      self.assertTrue(os.path.exists(save_baseline_path))

  def test_main_adds_step_times_of_passed_tests_to_the_benchmark(self):
    """A passed test's step time goes to the dashboard; a failed test's and a CPU flavor's do not."""
    step_time = '<properties><property name="step_time_seconds" value="{}"/></properties>'
    classname = "tests.integration.train_full_size_model_test.TrainFullSizeModelTest"
    with tempfile.TemporaryDirectory() as tmpdir:
      pathlib.Path(tmpdir, "test-results-tpu-integration-1of1.xml").write_text(
          "<testsuite>"
          f'<testcase name="test_trains" classname="{classname}" time="60.0">{step_time.format(1.25)}</testcase>'
          f'<testcase name="test_fails" classname="{classname}" time="60.0">{step_time.format(2.5)}'
          '<failure message="boom"/></testcase>'
          "</testsuite>",
          encoding="utf-8",
      )
      pathlib.Path(tmpdir, "test-results-cpu-integration-1of1.xml").write_text(
          f'<testsuite><testcase name="test_trains" classname="{classname}" time="9.0">{step_time.format(9.0)}'
          "</testcase></testsuite>",
          encoding="utf-8",
      )
      benchmark_path = os.path.join(tmpdir, "benchmark.json")

      code = self._run_main([tmpdir, "--output-benchmark", benchmark_path])

      self.assertEqual(code, 0)
      with open(benchmark_path, "r", encoding="utf-8") as f:
        step_times = {b["name"]: (b["value"], b["unit"]) for b in json.load(f) if b["name"].endswith("Step Time")}
      self.assertEqual(step_times, {"TPU-INTEGRATION TrainFullSizeModelTest.test_trains Step Time": (1.25, "sec")})

  def test_cpu_excluded_from_macro_benchmarks(self):
    """Verifies that CPU suites are skipped when building macro-level benchmark entries."""
    total_times_by_job = {
        "gpu-unit": 10.0,
        "tpu-unit": 20.0,
        "cpu-unit": 30.0,
        "cpu-torch-reference": 40.0,
    }
    benchmarks = []
    for job, total_time in total_times_by_job.items():
      if "cpu" in job.lower():
        continue
      benchmarks.append({"name": f"Total {job.upper()} Tests Duration", "value": total_time})

    names = [b["name"] for b in benchmarks]
    self.assertIn("Total GPU-UNIT Tests Duration", names)
    self.assertIn("Total TPU-UNIT Tests Duration", names)
    self.assertNotIn("Total CPU-UNIT Tests Duration", names)
    self.assertNotIn("Total CPU-TORCH-REFERENCE Tests Duration", names)

  def test_find_missing_shards_reports_missing_group(self):
    files = [
        "test-results/test-results-gpu-unit-1of2.xml",
        "test-results/test-results-gpu-unit-2of2.xml",
        "test-results/test-results-tpu-unit-1of3.xml",
        "test-results/test-results-tpu-unit-2of3.xml",
    ]
    self.assertEqual(find_missing_shards(files), {"tpu-unit": [3]})

  def test_find_missing_shards_complete_or_unsharded(self):
    files = [
        "test-results-tpu-unit-1of2.xml",
        "test-results-tpu-unit-2of2.xml",
        "test-results-cpu-unit-1.xml",
        "test-results-decoupled-targeted.xml",
    ]
    self.assertEqual(find_missing_shards(files), {})

  def test_main_prunes_stale_entries(self):
    """Completed flavors prune deleted/skipped tests while keeping failed tests and untouched flavors."""
    with tempfile.TemporaryDirectory() as tmpdir:
      root = pathlib.Path(tmpdir)
      (root / "test-results-tpu-unit-1of1.xml").write_text(
          "<testsuite>"
          '<testcase name="t_pass" classname="m.C" time="22.0"/>'
          '<testcase name="t_fail" classname="m.C" time="1.0"><failure/></testcase>'
          '<testcase name="t_skip" classname="m.C" time="0.0"><skipped/></testcase>'
          "</testsuite>",
          encoding="utf-8",
      )
      baseline_path = root / "baseline.json"
      save_path = root / "new_baseline.json"
      baseline_path.write_text(
          json.dumps(
              {
                  "tpu-unit::m.C.t_pass": 20.0,
                  "tpu-unit::m.C.t_fail": 30.0,
                  "tpu-unit::m.C.t_skip": 15.0,
                  "tpu-unit::m.C.t_deleted": 45.0,
                  "gpu-unit::m.G.t_gpu": 12.0,
              }
          ),
          encoding="utf-8",
      )

      self.assertEqual(self._run_main([tmpdir, "--baseline", str(baseline_path), "--save-baseline", str(save_path)]), 0)
      self.assertEqual(
          json.loads(save_path.read_text(encoding="utf-8")),
          {"tpu-unit::m.C.t_pass": 22.0, "tpu-unit::m.C.t_fail": 30.0, "gpu-unit::m.G.t_gpu": 12.0},
      )

  def test_corrupt_shard_skips_benchmark_and_baseline_save(self):
    """A flavor with a corrupt shard XML must not emit partial dashboard totals or overwrite the baseline."""
    with tempfile.TemporaryDirectory() as tmpdir:
      root = pathlib.Path(tmpdir)
      (root / "test-results-tpu-unit-1of2.xml").write_text(
          '<testsuite><testcase name="t1" classname="m.C" time="20.0"/></testsuite>',
          encoding="utf-8",
      )
      (root / "test-results-tpu-unit-2of2.xml").write_text("<testsuite><unclosed", encoding="utf-8")
      bench_path = root / "bench.json"
      save_path = root / "new_baseline.json"
      self.assertEqual(
          self._run_main([tmpdir, "--save-baseline", str(save_path), "--output-benchmark", str(bench_path)]),
          1,
      )
      self.assertFalse(bench_path.exists())
      self.assertFalse(save_path.exists())

  def _run_suite_case(self, baseline, files, extra_args=()):
    """Writes `files` ({name: xml text}) and `baseline`, runs main() and returns (exit code, output)."""
    with tempfile.TemporaryDirectory() as tmpdir:
      root = pathlib.Path(tmpdir)
      for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
      baseline_path = root / "baseline.json"
      baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
      out = io.StringIO()
      with contextlib.redirect_stdout(out):
        code = self._run_main([tmpdir, "--baseline", str(baseline_path), *extra_args])
    return code, out.getvalue()

  def test_suite_check_fails_a_pr_whose_new_tests_grow_a_flavor_past_both_limits(self):
    """1000 s of existing tests plus a 400 s new test is 1.40x and +400 s: over 1.20x and over 300 s."""
    code, out = self._run_suite_case(
        {"tpu-unit::m.C.t_1": 500.0, "tpu-unit::m.C.t_2": 500.0},
        {
            "test-results-tpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_1" classname="m.C" time="500.0"/>'
            '<testcase name="t_2" classname="m.C" time="500.0"/>'
            '<testcase name="t_new" classname="m.D" time="400.0"/>'
            "</testsuite>"
        },
    )

    self.assertEqual(code, 1)
    self.assertIn("::error::[SUITE REGRESSION] Flavor tpu-unit takes 1.40x its baseline time (+400s).", out)
    self.assertIn("m.D.t_new", out.split("Costliest new tests")[1])

  def test_suite_check_only_warns_on_warn_only_runs(self):
    code, out = self._run_suite_case(
        {"tpu-unit::m.C.t_1": 1000.0},
        {
            "test-results-tpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_1" classname="m.C" time="1000.0"/>'
            '<testcase name="t_new" classname="m.D" time="400.0"/>'
            "</testsuite>"
        },
        extra_args=["--warn-only"],
    )

    self.assertEqual(code, 0)
    self.assertIn("[SUITE REGRESSION] Flavor tpu-unit", out)

  def test_suite_check_passes_growth_under_the_floor_or_under_the_ratio(self):
    """gpu-unit grows 2.5x but only +150 s; tpu-unit grows +400 s but only 1.13x."""
    code, out = self._run_suite_case(
        {"gpu-unit::m.C.t_1": 100.0, "tpu-unit::m.C.t_1": 3000.0},
        {
            "test-results-gpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_1" classname="m.C" time="100.0"/>'
            '<testcase name="t_new" classname="m.D" time="150.0"/>'
            "</testsuite>",
            "test-results-tpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_1" classname="m.C" time="3000.0"/>'
            '<testcase name="t_new" classname="m.D" time="400.0"/>'
            "</testsuite>",
        },
    )

    self.assertEqual(code, 0)
    self.assertNotIn("SUITE REGRESSION", out)
    self.assertIn("[SUITE] Flavor gpu-unit: 250s vs 100s baseline for the same existing tests (2.50x, +150s)", out)
    self.assertIn("[SUITE] Flavor tpu-unit: 3400s vs 3000s baseline for the same existing tests (1.13x, +400s)", out)

  def test_suite_check_leaves_out_new_scheduled_only_tests(self):
    """A new scheduled_only test runs in its PR only because it is new (newly_added); later PRs skip it."""
    code, out = self._run_suite_case(
        {"tpu-unit::m.C.t_1": 1000.0},
        {
            "test-results-tpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_1" classname="m.C" time="1000.0"/>'
            '<testcase name="t_sweep" classname="m.D" time="900.0"><properties>'
            '<property name="marker" value="scheduled_only"/><property name="marker" value="newly_added"/>'
            "</properties></testcase>"
            "</testsuite>"
        },
    )

    self.assertEqual(code, 0)
    self.assertIn("[SUITE] Flavor tpu-unit: 1000s vs 1000s baseline for the same existing tests (1.00x, +0s)", out)

  def test_suite_check_skips_cpu_and_partial_flavors_and_ignores_failed_tests(self):
    code, out = self._run_suite_case(
        {"cpu-unit::m.C.t_1": 1000.0, "tpu-unit::m.C.t_1": 1000.0, "gpu-unit::m.C.t_1": 1000.0},
        {
            "test-results-cpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_1" classname="m.C" time="1000.0"/>'
            '<testcase name="t_new" classname="m.D" time="900.0"/>'
            "</testsuite>",
            # Group 2 of 2 is missing, so tpu-unit is partial.
            "test-results-tpu-unit-1of2.xml": "<testsuite>"
            '<testcase name="t_1" classname="m.C" time="1000.0"/>'
            '<testcase name="t_new" classname="m.D" time="900.0"/>'
            "</testsuite>",
            "test-results-gpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_1" classname="m.C" time="1000.0"/>'
            '<testcase name="t_new" classname="m.D" time="900.0"><failure/></testcase>'
            "</testsuite>",
        },
    )

    self.assertEqual(code, 0)
    self.assertNotIn("SUITE REGRESSION", out)
    self.assertNotIn("[SUITE] Flavor cpu-unit", out)
    self.assertNotIn("[SUITE] Flavor tpu-unit", out)
    self.assertIn("[SUITE] Flavor gpu-unit: 1000s vs 1000s baseline", out)

  def test_suite_check_leaves_failed_existing_tests_out_of_both_sides(self):
    """A failing test stops early; counting its short time against its baseline would hide new-test cost."""
    code, out = self._run_suite_case(
        {"tpu-unit::m.C.t_1": 1000.0, "tpu-unit::m.C.t_broken": 900.0},
        {
            "test-results-tpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_1" classname="m.C" time="1000.0"/>'
            '<testcase name="t_broken" classname="m.C" time="1.0"><failure/></testcase>'
            '<testcase name="t_new" classname="m.D" time="400.0"/>'
            "</testsuite>"
        },
    )

    self.assertEqual(code, 1)
    self.assertIn("[SUITE] Flavor tpu-unit: 1400s vs 1000s baseline for the same existing tests (1.40x, +400s)", out)

  def test_suite_check_limits_are_exclusive(self):
    """Exactly 1.20x, or exactly +300 s, is not over the limits."""
    code, out = self._run_suite_case(
        {"tpu-unit::m.C.t_1": 1500.0, "gpu-unit::m.C.t_1": 1000.0},
        {
            # 1800 s vs 1500 s: exactly 1.20x (and +300 s).
            "test-results-tpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_1" classname="m.C" time="1500.0"/>'
            '<testcase name="t_new" classname="m.D" time="300.0"/>'
            "</testsuite>",
            # 1300 s vs 1000 s: 1.30x but exactly +300 s.
            "test-results-gpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_1" classname="m.C" time="1000.0"/>'
            '<testcase name="t_new" classname="m.D" time="300.0"/>'
            "</testsuite>",
        },
    )

    self.assertEqual(code, 0)
    self.assertNotIn("SUITE REGRESSION", out)

  def test_suite_check_skips_decoupled_and_corrupt_flavors(self):
    code, out = self._run_suite_case(
        {"decoupled::m.C.t_1": 100.0, "tpu-unit::m.C.t_1": 1000.0},
        {
            "test-results-decoupled-targeted.xml": "<testsuite>"
            '<testcase name="t_1" classname="m.C" time="100.0"/>'
            '<testcase name="t_new" classname="m.D" time="900.0"/>'
            "</testsuite>",
            "test-results-tpu-unit-1of2.xml": "<testsuite>"
            '<testcase name="t_1" classname="m.C" time="1000.0"/>'
            '<testcase name="t_new" classname="m.D" time="900.0"/>'
            "</testsuite>",
            "test-results-tpu-unit-2of2.xml": "<testsuite><unclosed",
        },
    )

    self.assertEqual(code, 1)  # the corrupt file is a critical error on its own
    self.assertNotIn("[SUITE]", out)
    self.assertNotIn("SUITE REGRESSION", out)

  def test_suite_only_failure_names_the_suite_check_and_lists_the_slowest_existing_tests(self):
    """40 tests each 10 s slower: under the per-test limit (+15 s) one by one, but 1.25x and +400 s together."""
    cases = "".join(f'<testcase name="t_{i}" classname="m.C" time="50.0"/>' for i in range(40))
    code, out = self._run_suite_case(
        {f"tpu-unit::m.C.t_{i}": 40.0 for i in range(40)},
        {"test-results-tpu-unit-1of1.xml": f"<testsuite>{cases}</testsuite>"},
    )

    self.assertEqual(code, 1)
    self.assertNotIn("REGRESSION ALERT", out)
    self.assertIn("::error::[SUITE REGRESSION] Flavor tpu-unit takes 1.25x its baseline time (+400s).", out)
    self.assertIn("Existing tests that got slower the most:", out)
    self.assertIn("One or more flavors grew past the suite limits", out)
    self.assertNotIn("One or more tests regressed significantly.", out)

  def test_strip_xdist_group_suffix_in_junit_and_baseline(self):
    """Strips xdist `@<group>` suffixes (and pytest >= 9.2 `]@<group>]`) without touching `@` inside `[...]`."""
    strip = process_test_results.strip_xdist_group_suffix
    self.assertEqual(strip("test_plain"), "test_plain")
    self.assertEqual(strip("test_grouped@MyGroup"), "test_grouped")
    self.assertEqual(strip("test_param[user@host]"), "test_param[user@host]")
    self.assertEqual(strip("test_param[user@host]@MyGroup"), "test_param[user@host]")
    self.assertEqual(strip("test_param[user@host]@MyGroup]"), "test_param[user@host]")
    self.assertEqual(strip("test_nested[[a]@b]"), "test_nested[[a]@b]")

    with tempfile.TemporaryDirectory() as tmpdir:
      xml_dir = pathlib.Path(tmpdir) / "xml"
      xml_dir.mkdir()
      (xml_dir / "test-results-cpu-unit-1of1.xml").write_text(
          "<testsuite>"
          '<testcase name="test_a@MyGroup" classname="tests.unit.foo_test.Foo" time="3.5"/>'
          '<testcase name="test_b[user@host]@MyGroup]" classname="tests.unit.foo_test.Foo" time="4.2"/>'
          "</testsuite>",
          encoding="utf-8",
      )
      old_baseline = pathlib.Path(tmpdir) / "old.json"
      old_baseline.write_text(
          json.dumps({"cpu-unit::tests.unit.foo_test.Foo.test_a@MyGroup": 2.0}),
          encoding="utf-8",
      )
      new_baseline = pathlib.Path(tmpdir) / "new.json"
      argv = [
          "process_test_results.py",
          str(xml_dir),
          "--baseline",
          str(old_baseline),
          "--save-baseline",
          str(new_baseline),
          "--warn-only",
      ]
      with mock.patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
        with self.assertRaises(SystemExit) as cm:
          process_test_results.main()
      self.assertEqual(cm.exception.code, 0)
      saved = json.loads(new_baseline.read_text(encoding="utf-8"))
    self.assertEqual(
        saved,
        {
            "cpu-unit::tests.unit.foo_test.Foo.test_a": 3.5,
            "cpu-unit::tests.unit.foo_test.Foo.test_b[user@host]": 4.2,
        },
    )

  def _run_report_case(self, baseline, files, extra_args=("--warn-only",)):
    """Like _run_suite_case, with --report-md; returns (exit code, report text or None when not written, output)."""
    with tempfile.TemporaryDirectory() as tmpdir:
      report_path = pathlib.Path(tmpdir) / "report.md"
      code, out = self._run_suite_case(baseline, files, extra_args=["--report-md", str(report_path), *extra_args])
      report = report_path.read_text(encoding="utf-8") if report_path.exists() else None
    return code, report, out

  def test_report_lists_new_slow_tests_on_every_flavor_and_slowdowns_off_cpu(self):
    code, report, _ = self._run_report_case(
        {"cpu-unit::m.C.t_old": 100.0, "tpu-unit::m.C.t_old": 10.0},
        {
            "test-results-cpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_old" classname="m.C" time="125.0"/>'
            '<testcase name="t_new_slow" classname="m.D" time="45.0"/>'
            '<testcase name="t_new_fast" classname="m.D" time="19.0"/>'
            "</testsuite>",
            "test-results-tpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_old" classname="m.C" time="25.0"/>'
            '<testcase name="t_new_slow" classname="m.D" time="30.0"/>'
            "</testsuite>",
        },
    )

    self.assertEqual(code, 0)
    self.assertTrue(report.startswith(process_test_results.REPORT_MARKER))
    self.assertIn("1 new test(s) taking more than 20s (75s in total on PR runs)", report)
    self.assertIn("| `D.t_new_slow` | cpu-unit<br>tpu-unit | 45.0s<br>30.0s |", report)
    self.assertNotIn("t_new_fast", report)
    # Both t_old runs are +15s or more and 1.2x or more, but slowdowns on CPU flavors are not reported.
    self.assertIn("| `C.t_old` | tpu-unit | 10.0s → 25.0s (+15.0s) |", report)
    self.assertNotIn("cpu-unit | 100.0s", report)

  def test_report_leaves_out_small_ratio_slowdowns_and_failed_tests(self):
    code, report, _ = self._run_report_case(
        {"cpu-unit::m.C.t_long": 300.0, "cpu-unit::m.C.t_failed": 1.0},
        {
            "test-results-cpu-unit-1of1.xml": "<testsuite>"
            # +15s but only 1.05x: run-to-run noise on a long test.
            '<testcase name="t_long" classname="m.C" time="315.0"/>'
            '<testcase name="t_failed" classname="m.C" time="90.0"><failure/></testcase>'
            "</testsuite>"
        },
    )

    self.assertEqual(code, 0)
    self.assertIsNone(report)

  def test_report_tags_scheduled_only_tests_lists_them_last_and_never_marks_them_red(self):
    _, report, _ = self._run_report_case(
        {},
        {
            "test-results-cpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_sweep" classname="m.D" time="900.0"><properties>'
            '<property name="marker" value="scheduled_only"/></properties></testcase>'
            '<testcase name="t_new" classname="m.D" time="25.0"/>'
            "</testsuite>"
        },
    )

    self.assertIn("2 new test(s) taking more than 20s (25s in total on PR runs)", report)
    self.assertIn(f"| `D.t_sweep`{process_test_results.REPORT_SCHEDULED_ONLY_TAG} | cpu-unit | 900.0s |", report)
    self.assertLess(report.index("`D.t_new`"), report.index("`D.t_sweep`"))
    self.assertNotIn("\U0001f534", report)
    self.assertNotIn("color{red}", report)

  def test_report_marks_egregious_new_tests_and_slowdowns_in_red(self):
    _, report, _ = self._run_report_case(
        {"tpu-unit::m.C.t_old": 10.0},
        {
            "test-results-tpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_old" classname="m.C" time="45.0"/>'
            '<testcase name="t_huge" classname="m.D" time="120.0"/>'
            '<testcase name="t_mild" classname="m.D" time="30.0"/>'
            "</testsuite>"
        },
    )

    self.assertIn("\U0001f534 marks the worst offenders", report)
    self.assertIn("| \U0001f534 `D.t_huge` | tpu-unit | $\\color{red}{\\textbf{120.0s}}$ |", report)
    self.assertIn("| `D.t_mild` | tpu-unit | 30.0s |", report)
    self.assertIn("| \U0001f534 `C.t_old` | tpu-unit | 10.0s → 45.0s $\\color{red}{\\textbf{+35.0s}}$ |", report)

  def test_report_caps_rows(self):
    cases = "".join(f'<testcase name="t_{i}" classname="m.D" time="{30 + i}.0"/>' for i in range(30))
    _, report, _ = self._run_report_case({}, {"test-results-cpu-unit-1of1.xml": f"<testsuite>{cases}</testsuite>"})

    self.assertIn("30 new test(s) taking more than 20s", report)
    self.assertIn("`D.t_29`", report)  # Slowest first.
    self.assertNotIn("`D.t_0`", report)
    self.assertIn("...and 5 more", report)

  def test_new_test_limit_warns_without_failing_while_not_enforced(self):
    code, report, out = self._run_report_case(
        {},
        {"test-results-tpu-unit-1of1.xml": '<testsuite><testcase name="t_new" classname="m.D" time="90.0"/></testsuite>'},
        extra_args=(),
    )

    self.assertEqual(code, 0)
    self.assertIn("::warning::[NEW TEST LIMIT] New test m.D.t_new takes 90.0s on tpu-unit (limit 60s).", out)
    self.assertIn("\U0001f534 `D.t_new`", report)

  def test_pr_run_counts_only_new_tests_in_files_that_the_pr_changed(self):
    """A new test outside the PR's changed files landed on main after the latest scheduled run."""
    with tempfile.TemporaryDirectory() as tmpdir:
      changed_files = pathlib.Path(tmpdir) / "changed.txt"
      changed_files.write_text("src/maxtext/layers/moe.py\ntests/unit/touched_test.py\nREADME.md\n", encoding="utf-8")
      with mock.patch.dict(process_test_results.SUITE_BUDGET_SEC, {"tpu-unit": 100.0}, clear=True):
        code, report, out = self._run_report_case(
            {"tpu-unit::m.C.t_1": 90.0},
            {
                "test-results-tpu-unit-1of1.xml": "<testsuite>"
                '<testcase name="t_1" classname="m.C" time="90.0"/>'
                '<testcase name="t_landed" classname="tests.unit.other_test.OtherTest" time="95.0"/>'
                '<testcase name="t_touched" classname="tests.unit.touched_test.TouchedTest" time="25.0"/>'
                '<testcase name="t_function" classname="tests.unit.touched_test" time="21.0"/>'
                "</testsuite>"
            },
            extra_args=["--pr-changed-files", str(changed_files)],
        )

    self.assertEqual(code, 0)  # Over budget, but the PR's own new tests add only 46s.
    self.assertIn("`TouchedTest.t_touched`", report)
    self.assertIn("`touched_test.t_function`", report)
    self.assertNotIn("t_landed", report)
    self.assertNotIn("[NEW TEST LIMIT]", out)
    self.assertIn("[SUITE BUDGET] Flavor tpu-unit takes 231s, over its 100s budget; its new tests take 46s.", out)

  def test_short_test_name_keeps_class_or_module_and_parameters(self):
    short = process_test_results._short_test_name  # pylint: disable=protected-access
    self.assertEqual(short("tests.unit.moe_test.RoutedMoeTest.test_permute"), "RoutedMoeTest.test_permute")
    self.assertEqual(short("tests.unit.compile_cache_test.test_hit"), "compile_cache_test.test_hit")
    self.assertEqual(short("tests.unit.moe_test.test_topk[Type.MIXTRAL-False]"), "moe_test.test_topk[Type.MIXTRAL-False]")

  def test_changed_test_modules_keeps_only_python_files(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      path = pathlib.Path(tmpdir) / "changed.txt"
      path.write_text("tests/unit/a_test.py\ndocs/index.md\n\nsrc/maxtext/b.py\n", encoding="utf-8")
      self.assertEqual(process_test_results.changed_test_modules(str(path)), {"tests.unit.a_test", "src.maxtext.b"})

  def test_budget_only_warns_when_the_pr_adds_little_to_an_over_budget_flavor(self):
    """tpu-unit is over its 100s budget, but its new tests take only 30s (scheduled_only tests do not count)."""
    with mock.patch.dict(process_test_results.SUITE_BUDGET_SEC, {"tpu-unit": 100.0}, clear=True):
      code, report, out = self._run_report_case(
          {"tpu-unit::m.C.t_1": 120.0},
          {
              "test-results-tpu-unit-1of1.xml": "<testsuite>"
              '<testcase name="t_1" classname="m.C" time="120.0"/>'
              '<testcase name="t_new" classname="m.D" time="30.0"/>'
              '<testcase name="t_sweep" classname="m.D" time="900.0"><properties>'
              '<property name="marker" value="scheduled_only"/></properties></testcase>'
              "</testsuite>"
          },
          extra_args=(),
      )

    self.assertEqual(code, 0)
    self.assertIn(
        "::warning::[SUITE BUDGET] Flavor tpu-unit takes 150s, over its 100s budget; its new tests take 30s.", out
    )
    self.assertNotIn("over their time budget", report)

  def test_budget_fails_a_pr_whose_new_tests_grow_an_over_budget_flavor(self):
    with mock.patch.dict(process_test_results.SUITE_BUDGET_SEC, {"tpu-unit": 100.0}, clear=True):
      code, report, out = self._run_report_case(
          {"tpu-unit::m.C.t_1": 80.0},
          {
              "test-results-tpu-unit-1of1.xml": "<testsuite>"
              '<testcase name="t_1" classname="m.C" time="80.0"/>'
              '<testcase name="t_new" classname="m.D" time="61.0"/>'
              "</testsuite>"
          },
          extra_args=(),
      )

    self.assertEqual(code, 1)
    self.assertIn("::error::[SUITE BUDGET] Flavor tpu-unit takes 141s, over its 100s budget", out)
    self.assertIn("### \U0001f534 1 flavor(s) over their time budget", report)
    self.assertIn("| tpu-unit | $\\color{red}{\\textbf{141s}}$ / 100s | 61s |", report)

  def test_budget_skips_flavors_with_a_missing_shard_and_flavors_without_a_budget(self):
    with mock.patch.dict(process_test_results.SUITE_BUDGET_SEC, {"tpu-unit": 10.0}, clear=True):
      code, _, out = self._run_report_case(
          {},
          {
              "test-results-tpu-unit-1of2.xml": _ONE_TEST_SUITE_500S,
              "test-results-gpu-unit-1of1.xml": _ONE_TEST_SUITE_500S,
          },
          extra_args=(),
      )

    self.assertEqual(code, 0)
    self.assertNotIn("SUITE BUDGET", out)

  def test_report_tags_a_slowed_down_scheduled_only_test_and_never_marks_it_red(self):
    _, report, _ = self._run_report_case(
        {"tpu-unit::m.C.t_sweep": 100.0},
        {
            "test-results-tpu-unit-1of1.xml": "<testsuite>"
            '<testcase name="t_sweep" classname="m.C" time="200.0"><properties>'
            '<property name="marker" value="scheduled_only"/></properties></testcase>'
            "</testsuite>"
        },
    )

    self.assertIn(
        f"| `C.t_sweep`{process_test_results.REPORT_SCHEDULED_ONLY_TAG} | tpu-unit | 100.0s \u2192 200.0s (+100.0s) |",
        report,
    )
    self.assertNotIn("\U0001f534", report)

  def test_budget_failure_does_not_fail_a_warn_only_run(self):
    with mock.patch.dict(process_test_results.SUITE_BUDGET_SEC, {"tpu-unit": 100.0}, clear=True):
      code, _, out = self._run_report_case(
          {},
          {"test-results-tpu-unit-1of1.xml": '<testsuite><testcase name="t" classname="m.D" time="200.0"/></testsuite>'},
      )

    self.assertEqual(code, 0)
    self.assertIn("::error::[SUITE BUDGET] Flavor tpu-unit takes 200s", out)

  def test_log_lists_every_row_that_the_capped_report_leaves_out(self):
    cases = "".join(f'<testcase name="t_{i}" classname="m.D" time="{30 + i}.0"/>' for i in range(30))
    _, report, out = self._run_report_case({}, {"test-results-cpu-unit-1of1.xml": f"<testsuite>{cases}</testsuite>"})

    self.assertNotIn("`D.t_0`", report)
    self.assertIn("`D.t_0`", out)
    self.assertIn("the Track Test Duration job log lists them all", report)

  def test_output_benchmark_writes_only_durations_and_count_benchmark_writes_only_counts(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      self._write_suite(
          os.path.join(tmpdir, "test-results-gpu-unit-1of1.xml"),
          [
              ("test_a", "tests.unit.some_test.SomeTest", "12.5"),
              ("test_b", "tests.unit.some_test.SomeTest", "7.5"),
          ],
      )
      duration_path = os.path.join(tmpdir, "benchmark-results.json")
      count_path = os.path.join(tmpdir, "benchmark-counts.json")

      code = self._run_main(
          [
              tmpdir,
              "--output-benchmark",
              duration_path,
              "--output-count-benchmark",
              count_path,
          ]
      )

      self.assertEqual(code, 0)
      with open(duration_path, "r", encoding="utf-8") as f:
        duration_entries = json.load(f)
      with open(count_path, "r", encoding="utf-8") as f:
        count_entries = json.load(f)

      self.assertEqual(
          duration_entries,
          [{"name": "Total GPU-UNIT Tests Duration", "unit": "sec", "value": 20.0}],
      )
      self.assertEqual(
          count_entries,
          [{"name": "Total GPU-UNIT Tests Count", "unit": "count", "value": 2}],
      )

  def test_output_count_benchmark_applies_same_exclusions_and_omits_empty_file(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      self._write_suite(
          os.path.join(tmpdir, "test-results-tpu-unit-1of2.xml"),
          [("test_a", "tests.unit.some_test.SomeTest", "25.0")],
      )
      self._write_suite(
          os.path.join(tmpdir, "test-results-cpu-unit-1of1.xml"),
          [("test_a", "tests.unit.some_test.SomeTest", "7.0")],
      )
      count_path = os.path.join(tmpdir, "benchmark-counts.json")

      code = self._run_main([tmpdir, "--output-count-benchmark", count_path])

      self.assertEqual(code, 0)
      self.assertFalse(os.path.exists(count_path))


if __name__ == "__main__":
  unittest.main()
