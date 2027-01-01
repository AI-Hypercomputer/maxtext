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

"""Enforces test limits and generates macro-level benchmark metrics in a single pass."""

import argparse
import glob
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

# Relative regression threshold ratio (1.20 = 20% slower)
REL_REGRESSION_OTHER_RATIO = 1.20

# Absolute increase thresholds to filter out noise
ABS_INCREASE_UNIT_SEC = 15.0
ABS_INCREASE_INTEGRATION_SEC = 30.0

# Modules excluded from per-test regression enforcement: their per-test regressions are logged as warnings for
# visibility but do not fail the CI run.
# Before the class-level split (tests/utils/class_split.py), pytest-split dealt single tests, and its deal changed
# whenever the set of selected tests or their recorded durations changed (PR runs deselect scheduled_only tests, so
# a PR's shards never matched the nightly's). The first test in each shard paid a cold-compile penalty (~30-130s)
# while later tests reused the cache (~4-25s), which created false duration swings (e.g. 5s -> 130s) that depended
# on shard position, not code changes. See: https://github.com/AI-Hypercomputer/maxtext/pull/5308
# The class split keeps a class's tests together on TPU unit flavors, which ended those swings for
# megablox_gmm_3d_test, megablox_relayout_test, m3.qwen3_vl_comparison_test and tiling_test (no alert for them in a
# week of runs; their largest increase in 28 PR runs was about 2s), so they are enforced again. What stays:
# - tests.unit.moe_test: MoePinSparseCoreAllGathersTest is a one-test class that reuses a compile of another class
#   when both land on the same shard (~0.5s) and pays it otherwise (~95s), as the deal follows recorded durations.
# - tests.unit.attention_test: MLATest reuses compiles of AttentionTest and CompressedAttentionTest when they share a
#   shard, so tests such as test_tpu_dot_product_context_parallel_with_indexer_lb_cp4_smallk take ~38s or ~50s
#   depending on the deal, just under the 15s limit today.
# - tests.integration.pipeline_parallelism_test: integration flavors still use pytest-split.
# TODO: Drop moe_test and attention_test once their classes no longer depend on another class's compile (e.g. by
# keeping the classes of a module on one shard; tests/conftest.py clears the JAX caches after each module anyway).
EXCLUDED_MODULES_PER_TEST = {
    "tests.unit.moe_test",
    "tests.unit.attention_test",
    "tests.integration.pipeline_parallelism_test",
}

# Suite-level check of new-test cost, per flavor: enforced on PR runs; other runs only warn (--warn-only).
# A flavor fails when its passed tests, new ones included, take more than SUITE_RATIO_LIMIT times the baseline time of
# the same existing tests AND more than SUITE_FLOOR_SEC longer. Using the same existing tests on both sides keeps the
# difference in test selection between PR and scheduled runs out of the ratio. A normal PR run stays within a few
# percent of its baseline, so the limit only trips on real growth; the floor keeps small flavors from failing over
# a single quick test. Known limit: a renamed, moved or re-parametrized test has a new baseline key, so it counts as
# new and its old entry gives no credit; a large rename can trip the check on the renaming PR and on PRs that run
# before the next scheduled run records the new names. Track is not a required check, so such a failure can be ignored.
SUITE_RATIO_LIMIT = 1.20
SUITE_FLOOR_SEC = 300.0
SUITE_TOP_NEW_TESTS = 10

# Limit on a single new test of the PR (see "new_by_pr" in process_testcase()), on every flavor. CPU runners are noisy
# for diffs but not for absolute times: a test that takes this long is slow on any runner. Warn-only for now (a
# warning annotation and a red row in the slow-test report). Known limit: on TPU, the first test of a class that lands
# alone on a shard pays the cold compile, so a new test can cross the limit on one run and not on the next.
NEW_TEST_LIMIT_SEC = 60.0

# Fixed time budget per flavor: the seconds that its passed, non-scheduled_only tests may take on a run ("pr_time",
# printed as [BUDGET] for every flavor on every run). The ratio checks above compare a PR with the latest scheduled run
# only, so a suite that grows a little with every PR never trips them; a fixed budget does. A flavor over its budget is
# reported as a warning on every run, and fails a PR run only when the PR's own new tests add more than
# BUDGET_NEW_TEST_FLOOR_SEC to it, so a PR is not blamed for growth it did not add.
# Provisional values: the 2026-12-05 per-test baseline totals +5%. That baseline also counts scheduled_only tests, so
# the budgets have that much extra headroom; retune them from the [BUDGET] lines of scheduled runs, and lower a budget
# once its flavor gets faster. tpu7x flavors have no budget: PR runs run only the tpu7x tests that the PR touched.
# Flavors without a budget (e.g. decoupled) are not checked.
SUITE_BUDGET_SEC = {
    "cpu-integration": 8500.0,
    "cpu-post-training-integration": 400.0,
    "cpu-post-training-unit": 3200.0,
    "cpu-torch-reference": 300.0,
    "cpu-unit": 30400.0,
    "gpu-integration": 300.0,
    "gpu-unit": 100.0,
    "tpu-integration": 1600.0,
    "tpu-post-training-integration": 200.0,
    "tpu-post-training-unit": 400.0,
    "tpu-unit": 2100.0,
}
BUDGET_NEW_TEST_FLOOR_SEC = 60.0

# Slow-test report (--report-md), posted on the PR and as the "Slow Test Report" check run by
# .github/scripts/publish_slow_test_report.sh. The report itself never fails the run; it covers every flavor, CPU
# included (the per-test regression and suite checks above skip CPU, which holds most of the test time).
# - a new test (no baseline entry) is listed when it takes more than REPORT_NEW_TEST_SEC;
# - an existing test on a non-CPU flavor is listed when it is at least REPORT_SLOWDOWN_SEC slower than its baseline
#   and at least REL_REGRESSION_OTHER_RATIO times it;
# - a flavor is listed when it fails its budget (see SUITE_BUDGET_SEC).
# scheduled_only tests are listed too, tagged as such: they do not slow down PR runs, so they are never marked severe.
# Rows over NEW_TEST_LIMIT_SEC or REPORT_SEVERE_SLOWDOWN_SEC are marked in red: the tests a reviewer should push back on.
REPORT_NEW_TEST_SEC = 20.0
REPORT_SLOWDOWN_SEC = 10.0
REPORT_SEVERE_SLOWDOWN_SEC = 30.0
REPORT_SCHEDULED_ONLY_TAG = " *(scheduled_only)*"
REPORT_MAX_ROWS = 25
REPORT_MARKER = "<!-- maxtext-slow-test-report -->"

# The JUnit property in which a training test records its step time in seconds (see train_full_size_model_test.py).
# main() adds the value of each passed test to the dashboard data, where github-action-benchmark alerts on regressions.
STEP_TIME_PROPERTY = "step_time_seconds"


def extract_job_name(xml_file):
  """Extracts job/flavor name from XML filename."""
  basename = os.path.basename(xml_file)
  parts = basename.removesuffix(".xml").split("-")
  if len(parts) >= 4 and parts[0] == "test" and parts[1] == "results":
    return "-".join(parts[2:-1])
  elif len(parts) >= 3:
    return parts[2]
  else:
    return "unknown"


_SHARD_SUFFIX_RE = re.compile(r"^(\d+)(?:of(\d+))?$")


def extract_shard_layout(xml_file):
  """Extracts (worker_group, total_workers) from a shard result filename.

  'test-results-<flavor>-<G>of<N>.xml' gives (G, N) and 'test-results-<flavor>-<G>.xml' gives
  (G, None). Any other name gives None.
  """
  parts = os.path.basename(xml_file).removesuffix(".xml").split("-")
  if len(parts) < 4 or parts[0] != "test" or parts[1] != "results":
    return None
  match = _SHARD_SUFFIX_RE.match(parts[-1])
  if not match:
    return None
  group = int(match.group(1))
  total = int(match.group(2)) if match.group(2) else None
  return group, total


def find_missing_shards(xml_files):
  """Returns {job_name: [missing worker groups]} for jobs whose result files do not cover 1..N.

  A shard that was cancelled or timed out never uploads its XML, so the total N carried by the
  'GofN' suffix of its sibling files is larger than the number of groups seen. Files without a
  'GofN' suffix carry no expectation and are never reported.
  """
  expected_total = {}
  seen_groups = {}
  for xml_file in xml_files:
    layout = extract_shard_layout(xml_file)
    if layout is None:
      continue
    group, total = layout
    job_name = extract_job_name(xml_file)
    seen_groups.setdefault(job_name, set()).add(group)
    if total is not None:
      expected_total[job_name] = max(expected_total.get(job_name, 0), total)

  missing = {}
  for job_name, total in sorted(expected_total.items()):
    missing_groups = [g for g in range(1, total + 1) if g not in seen_groups[job_name]]
    if missing_groups:
      missing[job_name] = missing_groups
  return missing


def strip_xdist_group_suffix(name):
  """Strips a trailing pytest-xdist `@<group>` suffix from a JUnit testcase name.

  Preserves `@` inside `[...]` parametrization values, and normalizes the pytest >= 9.2 JUnit XML
  artifact where `test_x[p]@Group` is emitted as `test_x[p]@Group]`.
  """
  if name.endswith("]") and "]@" in name:
    close_at = name.rfind("]@")
    prefix = name[: close_at + 1]
    if prefix.count("[") > 0 and prefix.count("[") == prefix.count("]"):
      return prefix
  at_idx = name.rfind("@")
  if at_idx != -1 and at_idx > name.rfind("]"):
    return name[:at_idx]
  return name


def testcase_markers(testcase):
  """Returns the pytest markers that tests/conftest.py records as 'marker' properties of a JUnit testcase."""
  markers = set()
  properties_elem = testcase.find("properties")
  if properties_elem is not None:
    for prop in properties_elem.findall("property"):
      if prop.get("name") == "marker":
        markers.add(prop.get("value"))
  return markers


def testcase_step_time(testcase):
  """Returns the STEP_TIME_PROPERTY of a passed JUnit testcase, or None."""
  if any(testcase.find(tag) is not None for tag in ("skipped", "failure", "error")):
    return None
  properties_elem = testcase.find("properties")
  if properties_elem is not None:
    for prop in properties_elem.findall("property"):
      if prop.get("name") == STEP_TIME_PROPERTY:
        return float(prop.get("value"))
  return None


def _in_modules(classname, modules):
  """Returns whether a JUnit classname ("<module>" or "<module>.<Class>") belongs to one of `modules`."""
  parts = classname.split(".")
  return any(".".join(parts[:i]) in modules for i in range(1, len(parts) + 1))


def changed_test_modules(path):
  """Reads a file with one changed repository path per line and returns the dotted module names of its .py files."""
  with open(path, "r", encoding="utf-8") as f:
    return {line.strip().removesuffix(".py").replace("/", ".") for line in f if line.strip().endswith(".py")}


def process_testcase(
    testcase, xml_file, job_name, baseline_data, new_baseline_data, suite_stats=None, pr_changed_modules=None
):
  """Processes a passed testcase: updates `new_baseline_data` and `suite_stats`, then checks for a per-test regression.

  Returns True when the test regressed and its module is not in EXCLUDED_MODULES_PER_TEST.
  `suite_stats[job_name]` holds the flavor's totals for check_suite_growth(): "base" (baseline seconds of the tests
  that have a baseline entry), "now" (seconds of the same tests plus the new ones), "new_tests" ((seconds, name) of the
  tests with no entry, scheduled_only ones aside) and "increases" ((seconds over baseline, name, baseline seconds,
  is scheduled_only) of the tests with one); "pr_time" (seconds of the non-scheduled_only tests, for the budget);
  "new_by_pr" (the "new_tests" that the change under test added); and "new_scheduled_only" ((seconds, name) of the new
  scheduled_only tests). On a PR run, a test with no baseline entry may also have landed on main after the latest
  scheduled run, so when `pr_changed_modules` (the modules of the files the PR changed) is given, only the new tests in
  those modules go to "new_by_pr"; the new-test limit, the budget and the slow-test report use "new_by_pr".
  """
  # Skip skipped, failed, or errored tests to avoid capturing ~0s or truncated durations.
  if testcase.find("skipped") is not None or testcase.find("failure") is not None or testcase.find("error") is not None:
    return False

  time_val = float(testcase.get("time", 0.0))
  classname = testcase.get("classname", "unknown")
  name = strip_xdist_group_suffix(testcase.get("name", "unknown"))
  full_name = f"{classname}.{name}"
  markers = testcase_markers(testcase)

  baseline_key = f"{job_name}::{full_name}"
  base_time = baseline_data.get(baseline_key)
  new_baseline_data[baseline_key] = time_val

  if suite_stats is not None:
    stats = suite_stats.setdefault(
        job_name,
        {
            "base": 0.0,
            "now": 0.0,
            "pr_time": 0.0,
            "new_tests": [],
            "new_by_pr": [],
            "increases": [],
            "new_scheduled_only": [],
        },
    )
    is_scheduled_only = "scheduled_only" in markers
    if not is_scheduled_only:
      stats["pr_time"] += time_val
    if base_time is not None:
      stats["base"] += base_time
      stats["now"] += time_val
      stats["increases"].append((time_val - base_time, full_name, base_time, is_scheduled_only))
    elif not is_scheduled_only:
      stats["now"] += time_val
      stats["new_tests"].append((time_val, full_name))
      if pr_changed_modules is None or _in_modules(classname, pr_changed_modules):
        stats["new_by_pr"].append((time_val, full_name))
    else:
      # A new scheduled_only test runs here only because the PR adds or changes it (newly_added), and later PR runs
      # skip it, so it is left out of the suite totals; the slow-test report still lists it, tagged scheduled_only.
      stats["new_scheduled_only"].append((time_val, full_name))

  # Skip per-test regression checking for CPU tests due to shared CPU multi-tenancy noise, and for tests without a
  # baseline above 0 (the ratio needs one).
  is_cpu = "cpu" in os.path.basename(xml_file).lower() or "cpu" in job_name.lower()
  if is_cpu or base_time is None or base_time <= 0:
    return False

  is_integration = "integration_test" in markers
  abs_noise_threshold = ABS_INCREASE_INTEGRATION_SEC if is_integration else ABS_INCREASE_UNIT_SEC
  test_type = "Integration Test" if is_integration else "Unit Test"

  ratio = time_val / base_time
  increase = time_val - base_time
  failed = False
  if ratio >= REL_REGRESSION_OTHER_RATIO and increase > abs_noise_threshold:
    # classname is "<module>.<Class>" for a test method and "<module>" for a test function.
    is_excluded = any(classname == m or classname.startswith(m + ".") for m in EXCLUDED_MODULES_PER_TEST)
    if is_excluded:
      print(
          f"::warning::[PER-TEST REGRESSION ALERT] {test_type} significantly degraded"
          " (Warn-only: module excluded due to shard-position noise)."
      )
    else:
      print(f"::error::[REGRESSION ALERT] {test_type} significantly degraded!")
      failed = True
    print(f"  Test: {full_name}")
    print(f"  Flavor: {job_name}")
    print(f"  File: {os.path.basename(xml_file)}")
    print(f"  Previous Duration: {base_time:.2f}s")
    print(f"  New Duration: {time_val:.2f}s")
    print(f"  Increase: +{increase:.2f}s ({(ratio - 1) * 100:.1f}%)")
    print(f"  Thresholds: >{(REL_REGRESSION_OTHER_RATIO - 1) * 100:.0f}% AND >{abs_noise_threshold}s")
    print("-" * 50)

  return failed


def check_suite_growth(suite_stats, skip_jobs):
  """Prints each checked flavor's suite growth and returns the flavors over both suite limits.

  CPU and decoupled flavors (runner noise), flavors in `skip_jobs` (a missing or unreadable shard result file) and
  flavors with no baseline time are not checked.
  """
  over_limit = []
  for job_name, stats in sorted(suite_stats.items()):
    if job_name == "unknown" or "cpu" in job_name.lower() or "decoupled" in job_name.lower() or job_name in skip_jobs:
      continue
    base, now, new_tests = stats["base"], stats["now"], stats["new_tests"]
    if base <= 0:
      continue
    ratio = now / base
    increase = now - base
    new_time = sum(t for t, _ in new_tests)
    print(
        f"[SUITE] Flavor {job_name}: {now:.0f}s vs {base:.0f}s baseline for the same existing tests "
        f"({ratio:.2f}x, {increase:+.0f}s); {len(new_tests)} new test(s) took {new_time:.0f}s."
    )
    if ratio > SUITE_RATIO_LIMIT and increase > SUITE_FLOOR_SEC:
      over_limit.append(job_name)
      print(f"::error::[SUITE REGRESSION] Flavor {job_name} takes {ratio:.2f}x its baseline time (+{increase:.0f}s).")
      print(f"  Thresholds: >{SUITE_RATIO_LIMIT:.2f}x AND >{SUITE_FLOOR_SEC:.0f}s")
      if new_tests:
        print("  Costliest new tests (mark long sweeps scheduled_only to keep them off PR runs):")
        for t, name in sorted(new_tests, reverse=True)[:SUITE_TOP_NEW_TESTS]:
          print(f"    {t:8.1f}s  {name}")
        print("  A renamed or moved test counts as new: if these were only renamed, this can be ignored (not required).")
      slower = [(d, name) for d, name, _, _ in sorted(stats["increases"], reverse=True) if d > 0][:SUITE_TOP_NEW_TESTS]
      if slower:
        print("  Existing tests that got slower the most:")
        for d, name in slower:
          print(f"    {d:+8.1f}s  {name}")
      print("-" * 50)
  return over_limit


def check_new_test_limit(suite_stats):
  """Prints a warning for each new test of the PR over NEW_TEST_LIMIT_SEC."""
  over_limit = sorted(
      ((seconds, job_name, name) for job_name, stats in suite_stats.items() for seconds, name in stats["new_by_pr"]),
      reverse=True,
  )
  for seconds, job_name, name in over_limit:
    if seconds <= NEW_TEST_LIMIT_SEC or job_name == "unknown":
      continue
    print(
        f"::warning::[NEW TEST LIMIT] New test {name} takes {seconds:.1f}s on {job_name} (limit "
        f"{NEW_TEST_LIMIT_SEC:.0f}s). Make it faster or mark it scheduled_only."
    )


def check_suite_budgets(suite_stats, skip_jobs):
  """Prints the flavors over their SUITE_BUDGET_SEC and returns the failing ones as (flavor, seconds, budget, new).

  A flavor fails when it is over its budget and the PR's new tests ("new_by_pr") take more than
  BUDGET_NEW_TEST_FLOOR_SEC; over its budget alone is a warning. Flavors in `skip_jobs` (a missing or unreadable shard
  result file) have short totals and are not checked.
  """
  failing = []
  for job_name, stats in sorted(suite_stats.items()):
    budget = SUITE_BUDGET_SEC.get(job_name)
    if budget is None or job_name in skip_jobs:
      continue
    print(f"[BUDGET] Flavor {job_name}: {stats['pr_time']:.0f}s of its {budget:.0f}s budget.")
    if stats["pr_time"] <= budget:
      continue
    new_time = sum(t for t, _ in stats["new_by_pr"])
    message = (
        f"Flavor {job_name} takes {stats['pr_time']:.0f}s, over its {budget:.0f}s budget; "
        f"its new tests take {new_time:.0f}s."
    )
    if new_time > BUDGET_NEW_TEST_FLOOR_SEC:
      failing.append((job_name, stats["pr_time"], budget, new_time))
      print(
          f"::error::[SUITE BUDGET] {message} Speed up or remove tests to make room for new ones. A renamed or "
          "moved test counts as new: if these were only renamed, this can be ignored (not required)."
      )
    else:
      print(f"::warning::[SUITE BUDGET] {message}")
  return failing


def _red(text):
  """Renders `text` in bold red in a GitHub comment (GitHub math supports \\color; markdown has no colors)."""
  return f"$\\color{{red}}{{\\textbf{{{text}}}}}$"


def _group_by_test(rows):
  """Groups report rows by test name.

  Takes (seconds, flavor, name, cell, severe, scheduled_only) rows and returns
  [(max seconds, name, any severe, any scheduled_only, [(flavor, cell)])], PR-run tests first, then slowest first.
  """
  grouped = {}
  for seconds, flavor, name, cell, severe, scheduled_only in rows:
    entry = grouped.setdefault(name, [0.0, False, False, []])
    entry[0] = max(entry[0], seconds)
    entry[1] = entry[1] or severe
    entry[2] = entry[2] or scheduled_only
    entry[3].append((flavor, cell))
  result = [(s, name, sev, sched, sorted(f)) for name, (s, sev, sched, f) in grouped.items()]
  return sorted(result, key=lambda r: (r[3], -r[0], r[1]))


def _short_test_name(full_name):
  """Returns "<Class>.<test>" (or "<module>.<test>" for a test function) from "<module>[.<Class>].<test>[params]"."""
  base, bracket, params = full_name.partition("[")
  return ".".join(base.split(".")[-2:]) + bracket + params


def _report_table(lines, value_header, grouped, max_rows):
  """Appends a markdown table of `grouped` rows (from _group_by_test) to `lines`, capped at `max_rows` (None: all)."""
  lines.append(f"| Test | Flavor | {value_header} |")
  lines.append("| --- | --- | --- |")
  for _, name, severe, scheduled_only, flavors in grouped[:max_rows]:
    prefix = "\U0001f534 " if severe else ""
    tag = REPORT_SCHEDULED_ONLY_TAG if scheduled_only else ""
    flavor_names = "<br>".join(flavor for flavor, _ in flavors)
    cells = "<br>".join(cell for _, cell in flavors)
    lines.append(f"| {prefix}`{_short_test_name(name)}`{tag} | {flavor_names} | {cells} |")
  if max_rows is not None and len(grouped) > max_rows:
    lines.append(f"\n...and {len(grouped) - max_rows} more (the Track Test Duration job log lists them all).")
  lines.append("")


def build_slow_test_report(suite_stats, budget_failures, max_rows=REPORT_MAX_ROWS):
  """Returns a markdown report of new slow tests, slowed-down tests and failed budgets, or "" when there are none.

  `budget_failures` is the list returned by check_suite_budgets(); each table is capped at `max_rows` (None: all).
  """
  new_rows, slower_rows = [], []
  for job_name, stats in suite_stats.items():
    if job_name == "unknown":
      continue
    new_tests = [(t, n, False) for t, n in stats["new_by_pr"]]
    new_tests += [(t, n, True) for t, n in stats["new_scheduled_only"]]
    for seconds, name, scheduled_only in new_tests:
      if seconds > REPORT_NEW_TEST_SEC:
        severe = not scheduled_only and seconds > NEW_TEST_LIMIT_SEC
        cell = _red(f"{seconds:.1f}s") if severe else f"{seconds:.1f}s"
        new_rows.append((seconds, job_name, name, cell, severe, scheduled_only))
    # Slowdowns on CPU flavors are runner noise as often as not (a PR that changed only CI scripts showed dozens of
    # 10-60s "slowdowns" there), so only new CPU tests are reported; the per-test regression check skips CPU too.
    is_cpu = "cpu" in job_name.lower()
    for increase, name, base_time, scheduled_only in [] if is_cpu else stats["increases"]:
      now = base_time + increase
      if increase >= REPORT_SLOWDOWN_SEC and now >= base_time * REL_REGRESSION_OTHER_RATIO:
        severe = not scheduled_only and increase >= REPORT_SEVERE_SLOWDOWN_SEC
        delta = _red(f"+{increase:.1f}s") if severe else f"(+{increase:.1f}s)"
        cell = f"{base_time:.1f}s \u2192 {now:.1f}s {delta}"
        slower_rows.append((increase, job_name, name, cell, severe, scheduled_only))
  if not new_rows and not slower_rows and not budget_failures:
    return ""

  new_grouped, slower_grouped = _group_by_test(new_rows), _group_by_test(slower_rows)
  lines = [REPORT_MARKER, "## \u23f1\ufe0f Slow test report", ""]
  lines.append(
      "This PR adds slow tests or makes existing ones slower. Every second added here is paid by every later PR. "
      "Please check regressions, and ask your agent to optimize tests. Some ideas: jit init/forward/backward instead "
      "of running eagerly on TPU, use scaled-down models and synthetic data, and cache shared references. Keep one "
      "fast test per feature on every PR and mark slower variants scheduled_only."
  )
  if any(r[4] for r in new_rows + slower_rows):
    lines.append("")
    lines.append(
        f"\U0001f534 marks the worst offenders: new tests over the {NEW_TEST_LIMIT_SEC:.0f}s limit, or "
        f"tests slowed down by {REPORT_SEVERE_SLOWDOWN_SEC:.0f}s or more."
    )
  lines.append("")
  if budget_failures:
    lines.append(f"### \U0001f534 {len(budget_failures)} flavor(s) over their time budget")
    lines.append("")
    lines.append("| Flavor | Time / budget | New tests in this PR |")
    lines.append("| --- | --- | --- |")
    for job_name, seconds, budget, new_time in budget_failures:
      lines.append(f"| {job_name} | {_red(f'{seconds:.0f}s')} / {budget:.0f}s | {new_time:.0f}s |")
    lines.append("")
    lines.append(
        "Speed up or remove tests in these flavors to make room for new ones. A renamed or moved test counts as new: "
        "if these were only renamed, this can be ignored."
    )
    lines.append("")
  if new_grouped:
    pr_total = sum(r[0] for r in new_rows if not r[5])
    lines.append(
        f"### {len(new_grouped)} new test(s) taking more than {REPORT_NEW_TEST_SEC:.0f}s "
        f"({pr_total:.0f}s in total on PR runs)"
    )
    lines.append("")
    _report_table(lines, "Duration", new_grouped, max_rows)
  if slower_grouped:
    lines.append(
        f"### {len(slower_grouped)} existing test(s) slower by {REPORT_SLOWDOWN_SEC:.0f}s or more "
        f"(and by {(REL_REGRESSION_OTHER_RATIO - 1) * 100:.0f}% or more) than on main"
    )
    lines.append("")
    _report_table(lines, "Main \u2192 this PR", slower_grouped, max_rows)
  lines.append(
      "Tests tagged *scheduled_only* run only on scheduled runs, so they do not slow down PRs; they are listed for "
      "visibility. A renamed or moved test counts as new. Slowdowns are not reported for CPU flavors, where they are "
      "mostly runner noise."
  )
  return "\n".join(lines) + "\n"


def main():
  """Parses XML files and processes test results."""
  parser = argparse.ArgumentParser(
      description="Enforce test limits, check regressions, and parse JUnit XML to Benchmark format."
  )
  parser.add_argument("xml_dir", help="Directory containing JUnit XML files")
  parser.add_argument("--baseline", type=str, help="Path to the baseline JSON file", default=None)
  parser.add_argument(
      "--save-baseline",
      type=str,
      help="Path to save the new baseline JSON file",
      default=None,
  )
  parser.add_argument(
      "--warn-only",
      action="store_true",
      help="Report regressions but do not return a non-zero exit code",
  )
  parser.add_argument(
      "--output-benchmark",
      type=str,
      help="Path to save the duration benchmark JSON file",
      default=None,
  )
  parser.add_argument(
      "--output-count-benchmark",
      type=str,
      help="Path to save the test count benchmark JSON file",
      default=None,
  )
  parser.add_argument(
      "--report-md",
      type=str,
      help="Path to write a markdown report of new slow and slowed-down tests (written only when there are any)",
      default=None,
  )
  parser.add_argument(
      "--pr-changed-files",
      type=str,
      help="File listing the paths that the PR changed: only new tests in those files count as the PR's new tests",
      default=None,
  )
  args = parser.parse_args()

  xml_files = sorted(glob.glob(os.path.join(args.xml_dir, "*.xml")))
  if not xml_files:
    print(f"No XML files found in {args.xml_dir}")
    sys.exit(0)

  baseline_data = {}
  if args.baseline and os.path.exists(args.baseline):
    try:
      with open(args.baseline, "r", encoding="utf-8") as f:
        loaded = json.load(f)
      # Keep the '<flavor>::<test>' entries that hold a duration (a number >= 0). Old keys without the flavor separator
      # '::' (or with '::MODULE::') and any other value are dropped here, once, for the checks and the saved baseline.
      baseline_data = {
          k: v
          for k, v in loaded.items()
          if "::" in k and "::MODULE::" not in k and isinstance(v, (int, float)) and v >= 0
      }
    except Exception as e:  # pylint: disable=broad-exception-caught
      print(f"Error loading baseline {args.baseline}: {e}")

  pr_changed_modules = changed_test_modules(args.pr_changed_files) if args.pr_changed_files else None

  # Initialize with existing baseline data, so flavors and tests that do not run in this invocation keep their entries.
  new_baseline_data = dict(baseline_data)
  has_regression = False
  has_errors = False

  total_times_by_job = {}
  total_tests_by_job = {}
  active_keys_by_job = {}
  corrupt_jobs = set()
  suite_stats = {}
  step_times_by_job = {}

  # A shard that was cancelled or timed out leaves no result file. Its tests keep their previous baseline
  # entries and the tests that ran are recorded as usual, but the flavor's totals would be short, so they
  # stay off the dashboard.
  missing_shards = find_missing_shards(xml_files)
  for job_name, groups in missing_shards.items():
    missing_groups = ", ".join(str(g) for g in groups)
    print(
        f"::warning::[PARTIAL RESULTS] Flavor {job_name} has no result file for worker group(s) {missing_groups}. "
        "Its totals stay off the dashboard; the tests of the missing group(s) keep their previous baseline entries."
    )

  for xml_file in xml_files:
    job_name = extract_job_name(xml_file)

    try:
      tree = ET.parse(xml_file)
      root = tree.getroot()

      job_time = 0.0
      job_count = 0

      for testcase in root.iter("testcase"):
        job_count += 1
        time_val = float(testcase.get("time", 0.0))
        job_time += time_val

        if testcase.find("skipped") is None:
          name = strip_xdist_group_suffix(testcase.get("name", "unknown"))
          classname = testcase.get("classname", "unknown")
          active_keys_by_job.setdefault(job_name, set()).add(f"{job_name}::{classname}.{name}")
          step_time = testcase_step_time(testcase)
          if step_time is not None:
            step_times_by_job.setdefault(job_name, {})[f"{classname}.{name}"] = step_time

        # Micro-level regression check (enforced for non-excluded modules, warn-only for excluded); also adds the
        # test to its flavor's suite totals.
        if process_testcase(
            testcase, xml_file, job_name, baseline_data, new_baseline_data, suite_stats, pr_changed_modules
        ):
          has_regression = True

      if job_name != "unknown" or job_count > 0:
        total_times_by_job[job_name] = total_times_by_job.get(job_name, 0.0) + job_time
        total_tests_by_job[job_name] = total_tests_by_job.get(job_name, 0) + job_count

    except Exception as e:  # pylint: disable=broad-exception-caught
      print(f"Error parsing or processing {xml_file}: {e}")
      corrupt_jobs.add(job_name)
      has_errors = True

  # Suite-level check of new-test cost (like-for-like time per flavor, new tests included).
  has_suite_regression = bool(check_suite_growth(suite_stats, set(missing_shards) | corrupt_jobs))
  check_new_test_limit(suite_stats)
  budget_failures = check_suite_budgets(suite_stats, set(missing_shards) | corrupt_jobs)

  if args.report_md:
    report = build_slow_test_report(suite_stats, budget_failures)
    if report:
      with open(args.report_md, "w", encoding="utf-8") as f:
        f.write(report)
      # The log gets every row; the PR comment and check run get the capped report.
      full_report = build_slow_test_report(suite_stats, budget_failures, max_rows=None)
      print(f"Wrote slow-test report to {args.report_md}. All rows:\n{full_report}")
    else:
      print("No new slow or slowed-down tests to report.")

  # Prune stale baseline entries (deleted, renamed, moved, or skipped tests) for flavors that ran all shards.
  # Flavors that did not run in this invocation or have missing/corrupt shards keep their previous baseline entries.
  for job_name in total_times_by_job:
    if job_name == "unknown" or job_name in missing_shards or job_name in corrupt_jobs:
      continue
    active_keys = active_keys_by_job.get(job_name, set())
    if not active_keys:
      print(f"::warning::[EMPTY RESULTS] Flavor {job_name} recorded 0 active tests; preserving its baseline entries.")
      continue
    prefix = f"{job_name}::"
    for key in [k for k in new_baseline_data if k.startswith(prefix) and k not in active_keys]:
      del new_baseline_data[key]

  # Output macro-level benchmark JSON files if requested. Durations and counts are emitted separately
  # so github-action-benchmark alerts apply only to duration regressions, not test-count growth.
  if args.output_benchmark or args.output_count_benchmark:
    duration_benchmarks = []
    count_benchmarks = []
    for job, total_time in sorted(total_times_by_job.items()):
      # Exclude CPU/decoupled suites (runner noise) and flavors with missing/corrupt shards or 0 active tests
      if (
          "cpu" in job.lower()
          or "decoupled" in job.lower()
          or job in missing_shards
          or job in corrupt_jobs
          or not active_keys_by_job.get(job)
      ):
        continue
      duration_benchmarks.append(
          {
              "name": f"Total {job.upper()} Tests Duration",
              "unit": "sec",
              "value": total_time,
          }
      )
      count_benchmarks.append(
          {
              "name": f"Total {job.upper()} Tests Count",
              "unit": "count",
              "value": total_tests_by_job.get(job, 0),
          }
      )
    # A test's step time doesn't depend on the other shards of its flavor, so only CPU runner noise is left out.
    for job, step_times in sorted(step_times_by_job.items()):
      if "cpu" in job.lower() or "decoupled" in job.lower():
        continue
      for full_name, step_time in sorted(step_times.items()):
        duration_benchmarks.append(
            {"name": f"{job.upper()} {_short_test_name(full_name)} Step Time", "unit": "sec", "value": step_time}
        )

    for out_path, entries, label in (
        (args.output_benchmark, duration_benchmarks, "benchmark"),
        (args.output_count_benchmark, count_benchmarks, "count benchmark"),
    ):
      if not out_path:
        continue
      if not entries:
        # github-action-benchmark fails on an empty list. Without the file, track_performance.yml skips that step.
        print(f"No flavor has dashboard totals in this run; {out_path} is not written.")
        continue
      try:
        dirname = os.path.dirname(out_path)
        if dirname:
          os.makedirs(dirname, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
          json.dump(entries, f, indent=2)
        print(f"Saved {label} results to {out_path}")
      except Exception as e:  # pylint: disable=broad-exception-caught
        print(f"Error saving {label} results: {e}")
        has_errors = True

  # Save baseline only if no critical execution/parsing errors occurred
  if args.save_baseline:
    if has_errors:
      print(
          "Warning: Critical errors occurred during parsing. "
          "Skipping saving of the new baseline to prevent corruption."
      )
    else:
      try:
        dirname = os.path.dirname(args.save_baseline)
        if dirname:
          os.makedirs(dirname, exist_ok=True)
        sorted_baseline = dict(sorted(new_baseline_data.items()))
        with open(args.save_baseline, "w", encoding="utf-8") as f:
          json.dump(sorted_baseline, f, indent=2)
        print(f"Saved new baseline to {args.save_baseline}")
      except Exception as e:  # pylint: disable=broad-exception-caught
        print(f"Error saving baseline {args.save_baseline}: {e}")
        has_errors = True

  # Determine final exit status
  if has_errors:
    print("\nOne or more critical errors occurred during execution.")
    sys.exit(1)
  elif has_regression or has_suite_regression or budget_failures:
    if has_regression:
      print("\nOne or more tests regressed significantly.")
    if has_suite_regression:
      print("\nOne or more flavors grew past the suite limits (see [SUITE REGRESSION] above).")
    if budget_failures:
      print("\nOne or more flavors are over their time budget (see [SUITE BUDGET] above).")
    if args.warn_only:
      print("Non-blocking mode active: exiting with code 0.")
      sys.exit(0)
    else:
      sys.exit(1)
  else:
    print("All tests passed execution time and regression checks.")
    sys.exit(0)


if __name__ == "__main__":
  main()
