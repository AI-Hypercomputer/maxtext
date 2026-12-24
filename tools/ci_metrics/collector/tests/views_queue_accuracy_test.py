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

"""Offline tests for b/592024773 collector queue, timing, attempt-selection, and label accuracy."""

from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

_PACKAGE_PARENT = str(Path(__file__).resolve().parents[2])
if _PACKAGE_PARENT not in sys.path:
  sys.path.insert(0, _PACKAGE_PARENT)

from collector import derive
from collector import rows
from collector import views

MONTH = "2026-11"
TPU_LABEL = "linux-x86-ct6e-180-4tpu"
TPU8_LABEL = "linux-x86-ct6e-180-8tpu"
GPU_LABEL = "linux-x86-a2-48-a100-4gpu"
CPU_LABEL = "linux-x86-n4-32"
CPU16_LABEL = "linux-x86-n4-16"
HOSTED_LABEL = "ubuntu-latest"
BASE = datetime(2026, 11, 21, 0, 0, tzinfo=timezone.utc)


def _iso(moment: datetime) -> str:
  return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


class _FakeStore:
  """Minimal in-memory store for `views.load_month`."""

  def __init__(self, records: list[rows.Row]):
    self.records = records

  def months(self, kind: str) -> list[str]:
    del kind
    return [MONTH]

  def read_rows(self, kind: str, months: list[str] | None = None) -> list[rows.Row]:
    del months
    return [record for record in self.records if rows.row_kind(record) == kind]


def _run(
    run_id: int,
    *,
    attempt: int = 1,
    event: str = "pull_request",
    conclusion: str = "success",
    created_at: datetime = BASE,
    run_started_at: datetime | None = None,
    pr: int | None = 6448,
    merged_at: datetime | None = BASE + timedelta(hours=12),
    head_sha: str = "aaa",
    pr_head_sha: str = "aaa",
    author: str | None = "dev-user",
    superseded: bool = False,
) -> rows.RunRow:
  """Builds a synthetic RunRow for testing."""
  return rows.RunRow(
      run_id=run_id,
      attempt=attempt,
      workflow_path=".github/workflows/ci_pipeline.yml",
      workflow_name="MaxText Package Tests",
      event=event,
      status="completed",
      conclusion=conclusion,
      created_at=_iso(created_at),
      run_started_at=_iso(run_started_at) if run_started_at is not None else None,
      head_sha=head_sha,
      superseded=superseded,
      pr_number=pr,
      pr_state="closed" if merged_at else ("open" if pr is not None else None),
      pr_merged_at=_iso(merged_at) if merged_at else None,
      pr_head_sha=pr_head_sha if pr is not None else None,
      pr_user=author if pr is not None else None,
  )


def _executed_job(
    run_id: int,
    job_id: int,
    name: str,
    label: str,
    *,
    attempt: int = 1,
    created: datetime = BASE,
    wait_s: int = 60,
    setup_s: int | None = 30,
    test_s: int = 300,
    conclusion: str = "success",
    carried_over: bool = False,
) -> rows.JobRow:
  """Builds a synthetic JobRow for a job that held a runner (or carried over from an earlier attempt)."""
  started = created - timedelta(seconds=60) if carried_over else created + timedelta(seconds=wait_s)
  if setup_s is not None:
    test_start = started + timedelta(seconds=setup_s)
    completed = test_start + timedelta(seconds=test_s)
    steps = [
        {
            "name": "Run Tests",
            "number": 1,
            "status": "completed",
            "conclusion": conclusion,
            "started_at": _iso(test_start),
            "completed_at": _iso(completed),
        }
    ]
  else:
    completed = started + timedelta(seconds=test_s)
    steps = [
        {
            "name": "Run Step",
            "number": 1,
            "status": "completed",
            "conclusion": conclusion,
            "started_at": _iso(started),
            "completed_at": _iso(completed),
        }
    ]
  return rows.JobRow(
      job_id=job_id,
      run_id=run_id,
      attempt=attempt,
      name=name,
      status="completed",
      conclusion=conclusion,
      created_at=_iso(created),
      started_at=_iso(started),
      completed_at=_iso(completed),
      labels=[label],
      steps=steps,
  )


def _cwq_job(
    run_id: int,
    job_id: int,
    name: str,
    label: str,
    *,
    attempt: int = 1,
    created: datetime = BASE,
    wait_s: int = 5500,
    conclusion: str = "cancelled",
) -> rows.JobRow:
  """Builds a job with `started_at == created_at`, no steps, and `completed_at = created + wait_s`."""
  return rows.JobRow(
      job_id=job_id,
      run_id=run_id,
      attempt=attempt,
      name=name,
      status="completed",
      conclusion=conclusion,
      created_at=_iso(created),
      started_at=_iso(created),
      completed_at=_iso(created + timedelta(seconds=wait_s)),
      labels=[label] if label else [],
      steps=[],
  )


class DeriveAccuracyTest(unittest.TestCase):
  """Tests for RC #2a, #3, #4, #5c, and #6a/b helpers in `derive.py`."""

  def test_n4_16_maps_to_cpu_lane(self) -> None:
    self.assertEqual(derive.device_lane({"labels": [CPU16_LABEL]}), derive.LANE_CPU)
    self.assertEqual(derive.device_lane({"labels": ["LINUX-X86-N4-16"]}), derive.LANE_CPU)

  def test_pathways_worker_parsing_and_setup_exclusion(self) -> None:
    self.assertEqual(
        derive.parse_execute_tests_name("TPU Pathways Unit Tests (1) / tpu-pathways-unit"),
        ("tpu-pathways-unit", 1),
    )
    self.assertEqual(
        derive.parse_execute_tests_name("TPU Pathways Unit Tests (2) / tpu-pathways-unit"),
        ("tpu-pathways-unit", 2),
    )
    self.assertEqual(
        derive.parse_execute_tests_name("TPU Pathways Integration Tests (2) / tpu-pathways-integration"),
        ("tpu-pathways-integration", 2),
    )
    self.assertEqual(
        derive.parse_execute_tests_name("TPU Pretrain Tests (tpu-unit) / Execute Tests (3) / tpu-unit"),
        ("tpu-unit", 3),
    )
    # Single-worker Pathways without "(N)" and Setup Parameters must not parse as numbered workers.
    self.assertIsNone(derive.parse_execute_tests_name("TPU Pathways Integration Tests / tpu-pathways-integration"))
    self.assertIsNone(derive.parse_execute_tests_name("TPU Pretrain Tests (tpu-unit) / Setup Parameters"))
    self.assertIsNone(derive.parse_execute_tests_name("TPU Pathways Unit Tests (1) / Setup Parameters"))

    jobs = [
        {"name": "TPU Pathways Unit Tests (1) / tpu-pathways-unit"},
        {"name": "TPU Pathways Unit Tests (2) / tpu-pathways-unit"},
    ]
    self.assertEqual(derive.worker_count(jobs, "tpu-pathways-unit"), 2)
    self.assertEqual(derive.test_flavors(jobs), ["tpu-pathways-unit"])

  def test_pure_test_seconds_excludes_setup_without_double_counting(self) -> None:
    job = views.job_payload(
        _executed_job(
            1, 10, "GPU Tests (gpu-unit) / Execute Tests (1) / gpu-unit", GPU_LABEL, wait_s=120, setup_s=50, test_s=250
        )
    )
    self.assertEqual(derive.queue_seconds(job), 120.0)
    self.assertEqual(derive.setup_seconds(job), 50.0)
    self.assertEqual(derive.run_seconds(job), 300.0)
    self.assertEqual(derive.test_seconds(job), 250.0)
    self.assertAlmostEqual(
        (derive.queue_seconds(job) or 0.0) + (derive.setup_seconds(job) or 0.0) + (derive.test_seconds(job) or 0.0),
        (derive.queue_seconds(job) or 0.0) + (derive.run_seconds(job) or 0.0),
    )

    # Non-test job without "Run Tests" step: setup_seconds is None, test_seconds equals run_seconds.
    build_job = views.job_payload(
        _executed_job(1, 11, "Build MaxText Package / Build Wheel", "linux-x86-n4-16-buildkit", setup_s=None, test_s=95)
    )
    self.assertIsNone(derive.setup_seconds(build_job))
    self.assertEqual(derive.run_seconds(build_job), 95.0)
    self.assertEqual(derive.test_seconds(build_job), 95.0)

  def test_cancelled_while_queued_vs_skipped_vs_instant_cancel_vs_held(self) -> None:
    cwq = views.job_payload(_cwq_job(1, 20, "TPU Pretrain / Execute Tests (1) / tpu-unit", TPU_LABEL, wait_s=5516))
    self.assertTrue(derive.is_cancelled_while_queued(cwq))
    self.assertFalse(derive.held_a_runner(cwq))
    self.assertIsNone(derive.queue_seconds(cwq))
    self.assertEqual(derive.wait_seconds(cwq), 5516.0)
    self.assertIsNone(derive.setup_seconds(cwq))
    self.assertIsNone(derive.run_seconds(cwq))
    self.assertIsNone(derive.test_seconds(cwq))

    skipped = views.job_payload(
        _cwq_job(1, 21, "TPU Pretrain / Execute Tests (2) / tpu-unit", TPU_LABEL, wait_s=500, conclusion="skipped")
    )
    self.assertFalse(derive.is_cancelled_while_queued(skipped))
    self.assertIsNone(derive.wait_seconds(skipped))

    instant = views.job_payload(_cwq_job(1, 22, "Notify failed build", HOSTED_LABEL, wait_s=0, conclusion="cancelled"))
    self.assertFalse(derive.is_cancelled_while_queued(instant))
    self.assertIsNone(derive.wait_seconds(instant))

    # Cancelled AFTER acquiring a runner: held_a_runner is True, not cancelled_while_queued.
    cancelled_after_start = views.job_payload(
        _executed_job(
            1,
            23,
            "TPU Pretrain / Execute Tests (3) / tpu-unit",
            TPU_LABEL,
            wait_s=600,
            test_s=120,
            conclusion="cancelled",
        )
    )
    self.assertFalse(derive.is_cancelled_while_queued(cancelled_after_start))
    self.assertTrue(derive.held_a_runner(cancelled_after_start))
    self.assertEqual(derive.wait_seconds(cancelled_after_start), 600.0)
    self.assertEqual(derive.run_seconds(cancelled_after_start), 150.0)

  def test_hosted_merged_intervals_do_not_double_count_parallel_jobs(self) -> None:
    # Stage 1: two parallel Hosted jobs created at t=0, starting at t=140s and t=150s, finishing at t=170s and t=230s.
    # Stage 2 (serial): created at t=240s, starting at t=805s (565s wait), finishing at t=810s (5s run).
    # Plus a skipped Hosted job and a TPU job (both ignored).
    jobs = [
        views.job_payload(
            _executed_job(1, 1, "Analyze", HOSTED_LABEL, created=BASE, wait_s=140, setup_s=None, test_s=30)
        ),
        views.job_payload(_executed_job(1, 2, "Lint", HOSTED_LABEL, created=BASE, wait_s=150, setup_s=None, test_s=80)),
        views.job_payload(
            _executed_job(
                1,
                3,
                "Gate",
                HOSTED_LABEL,
                created=BASE + timedelta(seconds=240),
                wait_s=565,
                setup_s=None,
                test_s=5,
            )
        ),
        views.job_payload(_cwq_job(1, 4, "Notify", HOSTED_LABEL, created=BASE, wait_s=300, conclusion="skipped")),
        views.job_payload(
            _executed_job(1, 5, "TPU Pretrain / Execute Tests (1) / tpu-unit", TPU_LABEL, created=BASE, wait_s=999)
        ),
    ]
    # Queue union: [0, 150] U [240, 805] = 150 + 565 = 715s (NOT 140 + 150 + 565 = 855s).
    self.assertEqual(derive.hosted_queue_seconds(jobs), 715.0)
    # Run union: [140, 170] U [150, 230] U [805, 810] = [140, 230] U [805, 810] = 90 + 5 = 95s.
    self.assertEqual(derive.hosted_run_seconds(jobs), 95.0)
    # No Hosted jobs -> None.
    self.assertIsNone(derive.hosted_queue_seconds([jobs[-1]]))
    self.assertIsNone(derive.hosted_run_seconds([jobs[-1]]))

  def test_workflow_queue_seconds_and_phase_split(self) -> None:
    job = views.job_payload(
        _executed_job(
            1, 1, "Analyze", HOSTED_LABEL, created=BASE + timedelta(minutes=10), wait_s=30, setup_s=None, test_s=60
        )
    )
    split = derive.phase_split([job], run_created_at=_iso(BASE))
    self.assertEqual(split.workflow_queue_seconds, 600.0)
    self.assertEqual(derive.workflow_queue_seconds([job], _iso(BASE)), 600.0)
    # Clock skew (first job before anchor) clamps at 0.0.
    self.assertEqual(derive.workflow_queue_seconds([job], _iso(BASE + timedelta(minutes=20))), 0.0)
    self.assertIsNone(derive.workflow_queue_seconds([job], None))


class ViewsQueueAccuracyTest(unittest.TestCase):
  """Tests for RC #1–#6 across `build_runs_view`, `build_queue_view`, and `build_pr_view`."""

  def test_skip_ci_tests_attempt2_selected_and_workflow_anchor_uses_run_started_at(self) -> None:
    # Mirrors PR #6448: Attempt 1 (day 1) ran 2 CPU jobs only; Attempt 2 (day 3) ran 2 CPU + 4 TPU jobs.
    # GitHub's GET /runs/{id} for Attempt 2 keeps Attempt 1's created_at (2 days earlier), while run_started_at
    # is the real Attempt 2 start time.
    att2_start = BASE + timedelta(days=2, hours=21)
    records: list[rows.Row] = [
        _run(100, attempt=1, pr=6448, created_at=BASE, run_started_at=BASE),
        _executed_job(
            100,
            1,
            "CPU Pretrain / Execute Tests (1) / cpu-unit",
            CPU_LABEL,
            attempt=1,
            created=BASE,
            wait_s=4400,
            test_s=100,
        ),
        _executed_job(
            100,
            2,
            "CPU Pretrain / Execute Tests (2) / cpu-unit",
            CPU_LABEL,
            attempt=1,
            created=BASE,
            wait_s=4300,
            test_s=100,
        ),
        _run(100, attempt=2, pr=6448, created_at=BASE, run_started_at=att2_start),
        _executed_job(
            100,
            11,
            "CPU Pretrain / Execute Tests (1) / cpu-unit",
            CPU_LABEL,
            attempt=2,
            created=att2_start + timedelta(seconds=4),
            wait_s=120,
            test_s=100,
        ),
        _executed_job(
            100,
            12,
            "CPU Pretrain / Execute Tests (2) / cpu-unit",
            CPU_LABEL,
            attempt=2,
            created=att2_start + timedelta(seconds=4),
            wait_s=120,
            test_s=100,
        ),
        _executed_job(
            100,
            13,
            "TPU Pretrain / Execute Tests (1) / tpu-unit",
            TPU_LABEL,
            attempt=2,
            created=att2_start + timedelta(seconds=60),
            wait_s=23370,
            test_s=300,
        ),
        _executed_job(
            100,
            14,
            "TPU Pathways Unit Tests (1) / tpu-pathways-unit",
            TPU_LABEL,
            attempt=2,
            created=att2_start + timedelta(seconds=60),
            wait_s=18648,
            test_s=400,
        ),
        _executed_job(
            100,
            15,
            "TPU Pathways Unit Tests (2) / tpu-pathways-unit",
            TPU_LABEL,
            attempt=2,
            created=att2_start + timedelta(seconds=60),
            wait_s=12792,
            test_s=350,
        ),
        _executed_job(
            100,
            16,
            "CPU Posttrain / Execute Tests (1) / cpu-post-training-unit",
            CPU16_LABEL,
            attempt=2,
            created=att2_start + timedelta(seconds=60),
            wait_s=90,
            test_s=80,
        ),
    ]
    data = views.load_month(_FakeStore(records), MONTH)
    runs_view = views.build_runs_view(data)
    run_rows = views.from_columnar(runs_view["tables"]["runs"])
    job_rows = views.from_columnar(runs_view["tables"]["jobs"])

    self.assertEqual(len(run_rows), 1)
    r = run_rows[0]
    self.assertEqual(r["selected_attempt"], 2)
    self.assertEqual(r["attempts"], 2)
    # Must anchor at att2_start (4s), NOT Attempt 1's created_at (2+ days)!
    self.assertEqual(r["workflow_queue_seconds"], 4.0)
    # Machine seconds: Att 2 = 2*(30+100) + (30+300) + (30+400) + (30+350) + (30+80) = 1510s.
    # Rerun machine seconds: Att 1 = 2*(30+100) = 260s.
    self.assertEqual(r["machine_seconds"], 1510.0)
    self.assertEqual(r["rerun_machine_seconds"], 260.0)

    # All 6 Attempt-2 jobs present, Pathways workers 1 & 2 distinct, linux-x86-n4-16 mapped to CPU.
    self.assertEqual(len(job_rows), 6)
    self.assertTrue(all(j["attempt"] == 2 for j in job_rows))
    by_name = {j["name"]: j for j in job_rows}
    self.assertEqual(by_name["TPU Pathways Unit Tests (1) / tpu-pathways-unit"]["worker"], 1)
    self.assertEqual(by_name["TPU Pathways Unit Tests (2) / tpu-pathways-unit"]["worker"], 2)
    self.assertEqual(by_name["CPU Posttrain / Execute Tests (1) / cpu-post-training-unit"]["lane"], derive.LANE_CPU)

  def test_skip_ci_tests_attempt2_plus_attempt3_flaky_retry_picks_attempt2(self) -> None:
    # Mirrors PR #6535: Att 1 has 2 cancelled-while-queued CPU jobs, Att 2 runs 4 full test jobs,
    # Att 3 retries 1 flaky TPU job and carries over the other 3.
    t2 = BASE + timedelta(minutes=23)
    t3 = BASE + timedelta(hours=5)
    records: list[rows.Row] = [
        _run(200, attempt=1, pr=6535, created_at=BASE, run_started_at=BASE, conclusion="cancelled"),
        _cwq_job(200, 1, "CPU Pretrain / Execute Tests (1) / cpu-unit", CPU_LABEL, attempt=1, created=BASE, wait_s=900),
        _cwq_job(200, 2, "CPU Pretrain / Execute Tests (2) / cpu-unit", CPU_LABEL, attempt=1, created=BASE, wait_s=930),
        _run(200, attempt=2, pr=6535, created_at=t2, run_started_at=t2, conclusion="failure"),
        _executed_job(
            200,
            11,
            "CPU Pretrain / Execute Tests (1) / cpu-unit",
            CPU_LABEL,
            attempt=2,
            created=t2,
            wait_s=6400,
            test_s=100,
        ),
        _executed_job(
            200,
            12,
            "CPU Pretrain / Execute Tests (2) / cpu-unit",
            CPU_LABEL,
            attempt=2,
            created=t2,
            wait_s=6000,
            test_s=100,
        ),
        _executed_job(
            200,
            13,
            "TPU Pretrain / Execute Tests (1) / tpu-unit",
            TPU_LABEL,
            attempt=2,
            created=t2,
            wait_s=3282,
            test_s=200,
            conclusion="failure",
        ),
        _executed_job(
            200,
            14,
            "TPU Pretrain / Execute Tests (2) / tpu-unit",
            TPU_LABEL,
            attempt=2,
            created=t2,
            wait_s=3000,
            test_s=200,
        ),
        _run(200, attempt=3, pr=6535, created_at=BASE, run_started_at=t3, conclusion="success"),
        _executed_job(
            200, 21, "CPU Pretrain / Execute Tests (1) / cpu-unit", CPU_LABEL, attempt=3, created=t3, carried_over=True
        ),
        _executed_job(
            200, 22, "CPU Pretrain / Execute Tests (2) / cpu-unit", CPU_LABEL, attempt=3, created=t3, carried_over=True
        ),
        _executed_job(
            200,
            23,
            "TPU Pretrain / Execute Tests (1) / tpu-unit",
            TPU_LABEL,
            attempt=3,
            created=t3,
            wait_s=90,
            test_s=180,
        ),
        _executed_job(
            200, 24, "TPU Pretrain / Execute Tests (2) / tpu-unit", TPU_LABEL, attempt=3, created=t3, carried_over=True
        ),
    ]
    data = views.load_month(_FakeStore(records), MONTH)
    runs_view = views.build_runs_view(data)
    r = views.from_columnar(runs_view["tables"]["runs"])[0]
    self.assertEqual(r["selected_attempt"], 2)
    self.assertEqual(r["attempts"], 3)
    # Rerun machine seconds counts Att 3's 1 executed job (30 + 180 = 210s), NOT carried-over jobs.
    self.assertEqual(r["rerun_machine_seconds"], 210.0)

    # Queue view aggregates ALL non-carried-over attempts: CPU has 2 cwq (Att 1) + 2 held (Att 2) = 4 jobs;
    # TPU has 2 held (Att 2) + 1 held (Att 3) = 3 jobs.
    q_rows = views.from_columnar(views.build_queue_view(data)["tables"]["queue"])
    by_pool = {row["pool"]: row for row in q_rows}
    self.assertEqual(by_pool[CPU_LABEL]["jobs_counted"], 4)
    self.assertEqual(by_pool[CPU_LABEL]["cancelled_jobs_counted"], 2)
    self.assertEqual(by_pool[CPU_LABEL]["longest_wait_seconds"], 6400.0)
    # Surviving-job median (6200s from Att 2 held jobs) is not diluted by Att 1's early 900s/930s aborts!
    self.assertEqual(by_pool[CPU_LABEL]["median_wait_seconds"], 6200.0)
    self.assertEqual(by_pool[TPU_LABEL]["jobs_counted"], 3)
    self.assertEqual(by_pool[TPU_LABEL]["cancelled_jobs_counted"], 0)
    self.assertEqual(by_pool[TPU_LABEL]["longest_wait_seconds"], 3282.0)

  def test_flaky_single_job_retry_keeps_attempt1_full_test_suite(self) -> None:
    t2 = BASE + timedelta(hours=2)
    records: list[rows.Row] = [
        _run(300, attempt=1, pr=6410, created_at=BASE, run_started_at=BASE, conclusion="failure"),
        _executed_job(
            300,
            1,
            "TPU Pretrain / Execute Tests (1) / tpu-unit",
            TPU_LABEL,
            attempt=1,
            created=BASE,
            wait_s=300,
            test_s=400,
            conclusion="failure",
        ),
        _executed_job(
            300,
            2,
            "TPU Pretrain / Execute Tests (2) / tpu-unit",
            TPU_LABEL,
            attempt=1,
            created=BASE,
            wait_s=310,
            test_s=400,
        ),
        _executed_job(
            300,
            3,
            "CPU Pretrain / Execute Tests (1) / cpu-unit",
            CPU_LABEL,
            attempt=1,
            created=BASE,
            wait_s=100,
            test_s=200,
        ),
        _run(300, attempt=2, pr=6410, created_at=BASE, run_started_at=t2, conclusion="success"),
        _executed_job(
            300,
            11,
            "TPU Pretrain / Execute Tests (1) / tpu-unit",
            TPU_LABEL,
            attempt=2,
            created=t2,
            wait_s=45,
            test_s=390,
        ),
        _executed_job(
            300, 12, "TPU Pretrain / Execute Tests (2) / tpu-unit", TPU_LABEL, attempt=2, created=t2, carried_over=True
        ),
        _executed_job(
            300, 13, "CPU Pretrain / Execute Tests (1) / cpu-unit", CPU_LABEL, attempt=2, created=t2, carried_over=True
        ),
    ]
    data = views.load_month(_FakeStore(records), MONTH)
    runs_view = views.build_runs_view(data)
    r = views.from_columnar(runs_view["tables"]["runs"])[0]
    jobs = views.from_columnar(runs_view["tables"]["jobs"])
    self.assertEqual(r["selected_attempt"], 1)
    self.assertEqual(len(jobs), 3)
    self.assertEqual(r["rerun_machine_seconds"], 420.0)

  def test_attempt2_without_run_started_at_never_falls_back_to_attempt1_created_at(self) -> None:
    att2_job_time = BASE + timedelta(days=3)
    records: list[rows.Row] = [
        _run(350, attempt=1, pr=6449, created_at=BASE, run_started_at=BASE),
        _run(350, attempt=2, pr=6449, created_at=BASE, run_started_at=None),
        _executed_job(350, 1, "TPU Pretrain / Execute Tests (1) / tpu-unit", TPU_LABEL, attempt=2, created=att2_job_time),
    ]
    data = views.load_month(_FakeStore(records), MONTH)
    r = views.from_columnar(views.build_runs_view(data)["tables"]["runs"])[0]
    self.assertEqual(r["selected_attempt"], 2)
    self.assertIsNone(r["workflow_queue_seconds"])

  def test_prefer_runs_that_tested_recognizes_attempt2_tests(self) -> None:
    # Run 400 on final head ran tests only on Attempt 2; Run 401 (newer, no tests) should yield to Run 400.
    records: list[rows.Row] = [
        _run(400, attempt=1, pr=6550, created_at=BASE, run_started_at=BASE, conclusion="success"),
        _executed_job(400, 1, "Analyze", HOSTED_LABEL, attempt=1, created=BASE, setup_s=None),
        _run(400, attempt=2, pr=6550, created_at=BASE, run_started_at=BASE + timedelta(hours=1), conclusion="success"),
        _executed_job(
            400, 2, "TPU Pretrain / Execute Tests (1) / tpu-unit", TPU_LABEL, attempt=2, created=BASE + timedelta(hours=1)
        ),
        _run(
            401,
            attempt=1,
            pr=6550,
            created_at=BASE + timedelta(hours=2),
            run_started_at=BASE + timedelta(hours=2),
            conclusion="success",
        ),
        _executed_job(401, 3, "Analyze", HOSTED_LABEL, attempt=1, created=BASE + timedelta(hours=2), setup_s=None),
    ]
    data = views.load_month(_FakeStore(records), MONTH)
    self.assertEqual(data.merged_pr_runs.get(6550), 400)

  def test_queue_view_covers_open_unmerged_superseded_hosted_and_cancelled(self) -> None:
    records: list[rows.Row] = [
        # 1. Representative merged Copybara PR run with Hosted + TPU.
        _run(500, pr=6600, created_at=BASE, merged_at=BASE + timedelta(hours=1), author="copybara-service[bot]"),
        _executed_job(500, 1, "Analyze", HOSTED_LABEL, created=BASE, wait_s=180, setup_s=None, test_s=30),
        _executed_job(500, 2, "TPU Pretrain / Execute Tests (1) / tpu-unit", TPU_LABEL, created=BASE, wait_s=600),
        # 2. Open PR run (unmerged, with a cancelled-while-queued TPU job and a skipped job).
        _run(
            501, pr=6601, created_at=BASE + timedelta(minutes=5), merged_at=None, author="alice", conclusion="cancelled"
        ),
        _cwq_job(
            501,
            3,
            "TPU Pretrain / Execute Tests (1) / tpu-unit",
            TPU_LABEL,
            created=BASE + timedelta(minutes=5),
            wait_s=7200,
        ),
        _cwq_job(
            501,
            4,
            "TPU Pretrain / Execute Tests (2) / tpu-unit",
            TPU_LABEL,
            created=BASE + timedelta(minutes=5),
            wait_s=100,
            conclusion="skipped",
        ),
        # 3. Superseded earlier run of merged PR #6600 (inherits is_merged_pr=True, is_representative=False).
        _run(
            502,
            pr=6600,
            created_at=BASE - timedelta(hours=1),
            merged_at=None,
            author="copybara-service[bot]",
            superseded=True,
            conclusion="cancelled",
        ),
        _cwq_job(
            502,
            5,
            "TPU Pretrain / Execute Tests (1) / tpu-unit",
            TPU8_LABEL,
            created=BASE - timedelta(hours=1),
            wait_s=3600,
        ),
        # 4. Scheduled run (non-superseded -> probe) + superseded scheduled run (NOT a probe).
        _run(503, event="schedule", pr=None, created_at=BASE, merged_at=None, author=None),
        _executed_job(503, 6, "TPU Pretrain / Execute Tests (1) / tpu-unit", TPU_LABEL, created=BASE, wait_s=420),
        _run(
            504,
            event="schedule",
            pr=None,
            created_at=BASE + timedelta(minutes=1),
            merged_at=None,
            author=None,
            superseded=True,
            conclusion="cancelled",
        ),
        _cwq_job(
            504,
            7,
            "TPU Pretrain / Execute Tests (1) / tpu-unit",
            TPU_LABEL,
            created=BASE + timedelta(minutes=1),
            wait_s=9999,
        ),
    ]
    data = views.load_month(_FakeStore(records), MONTH)
    q_rows = views.from_columnar(views.build_queue_view(data)["tables"]["queue"])
    by_key = {(row["run_id"], row["pool"]): row for row in q_rows}

    # Hosted pool emitted for PR #6600.
    self.assertIn((500, HOSTED_LABEL), by_key)
    self.assertEqual(by_key[(500, HOSTED_LABEL)]["lane"], derive.LANE_HOSTED)
    self.assertEqual(by_key[(500, HOSTED_LABEL)]["longest_wait_seconds"], 180.0)
    self.assertEqual(by_key[(500, HOSTED_LABEL)]["author"], "copybara-service[bot]")
    self.assertTrue(by_key[(500, HOSTED_LABEL)]["is_merged_pr"])
    self.assertTrue(by_key[(500, HOSTED_LABEL)]["is_representative"])

    # Open PR #6601 included with cancelled_jobs_counted=1 (skipped job excluded).
    open_tpu = by_key[(501, TPU_LABEL)]
    self.assertEqual(open_tpu["pr"], 6601)
    self.assertEqual(open_tpu["author"], "alice")
    self.assertFalse(open_tpu["is_merged_pr"])
    self.assertFalse(open_tpu["is_representative"])
    self.assertEqual(open_tpu["jobs_counted"], 1)
    self.assertEqual(open_tpu["cancelled_jobs_counted"], 1)
    self.assertEqual(open_tpu["longest_wait_seconds"], 7200.0)
    # Probe must point to non-superseded scheduled run 503 (420s), NOT superseded run 504 (9999s).
    self.assertEqual(open_tpu["probe_run_id"], 503)
    self.assertEqual(open_tpu["probe_wait_seconds"], 420.0)

    # Superseded earlier run of merged PR #6600 included; is_merged_pr=True, is_representative=False.
    sup = by_key[(502, TPU8_LABEL)]
    self.assertEqual(sup["pr"], 6600)
    self.assertTrue(sup["is_merged_pr"])
    self.assertFalse(sup["is_representative"])
    self.assertEqual(sup["cancelled_jobs_counted"], 1)

    # Scheduled run has author=None, is_merged_pr=False, is_representative=True (non-superseded) vs False (superseded).
    self.assertIsNone(by_key[(503, TPU_LABEL)]["author"])
    self.assertFalse(by_key[(503, TPU_LABEL)]["is_merged_pr"])
    self.assertTrue(by_key[(503, TPU_LABEL)]["is_representative"])
    self.assertFalse(by_key[(504, TPU_LABEL)]["is_representative"])

  def test_runs_and_pr_views_emit_cancelled_while_queued_with_null_run_timings(self) -> None:
    records: list[rows.Row] = [
        _run(600, pr=5746, created_at=BASE, run_started_at=BASE, conclusion="cancelled"),
        _cwq_job(
            600,
            1,
            "TPU Pathways Unit Tests (1) / tpu-pathways-unit",
            TPU_LABEL,
            created=BASE + timedelta(minutes=8),
            wait_s=5516,
        ),
        _cwq_job(
            600,
            2,
            "TPU Pretrain / Execute Tests (1) / tpu-unit",
            TPU_LABEL,
            created=BASE + timedelta(minutes=8),
            wait_s=100,
            conclusion="skipped",
        ),
    ]
    data = views.load_month(_FakeStore(records), MONTH)
    runs_view = views.build_runs_view(data)
    run_row = views.from_columnar(runs_view["tables"]["runs"])[0]
    self.assertEqual(run_row["workflow_queue_seconds"], 480.0)

    job_rows = {j["job_id"]: j for j in views.from_columnar(runs_view["tables"]["jobs"])}
    cwq = job_rows[1]
    self.assertTrue(cwq["cancelled_while_queued"])
    self.assertEqual(cwq["queued_seconds"], 5516.0)
    self.assertIsNone(cwq["setup_seconds"])
    self.assertIsNone(cwq["run_seconds"])
    self.assertIsNone(cwq["test_seconds"])
    self.assertEqual(cwq["worker"], 1)

    skipped = job_rows[2]
    self.assertFalse(skipped["cancelled_while_queued"])
    self.assertIsNone(skipped["queued_seconds"])
    self.assertIsNone(skipped["test_seconds"])

    # PR drilldown file matches schema contract cleanly.
    pr_view = views.build_pr_view(5746, data)
    pr_att = views.from_columnar(pr_view["tables"]["attempts"])[0]
    self.assertEqual(pr_att["workflow_queue_seconds"], 480.0)
    pr_jobs = {j["job_id"]: j for j in views.from_columnar(pr_view["tables"]["jobs"])}
    self.assertTrue(pr_jobs[1]["cancelled_while_queued"])
    self.assertEqual(pr_jobs[1]["queued_seconds"], 5516.0)

  def test_overlap_counts_uses_selected_attempt_window_not_attempt1_created(self) -> None:
    # Run 700 had Attempt 1 on Day 1 and Attempt 2 (selected, 1h long) on Day 5.
    # Run 701 ran on Day 3 (inside the idle gap between attempts) and must NOT count as overlapping Run 700.
    # Run 702 ran during Attempt 2 on Day 5 and MUST count as overlapping Run 700.
    day1 = BASE
    day3 = BASE + timedelta(days=2)
    day5 = BASE + timedelta(days=4)
    records: list[rows.Row] = [
        _run(700, attempt=1, pr=6700, created_at=day1, run_started_at=day1, conclusion="failure"),
        _executed_job(700, 1, "Analyze", HOSTED_LABEL, attempt=1, created=day1, setup_s=None, test_s=60),
        _run(700, attempt=2, pr=6700, created_at=day1, run_started_at=day5, conclusion="success"),
        _executed_job(
            700,
            2,
            "TPU Pretrain / Execute Tests (1) / tpu-unit",
            TPU_LABEL,
            attempt=2,
            created=day5,
            wait_s=60,
            setup_s=60,
            test_s=1800,
        ),
        _run(701, attempt=1, pr=6701, created_at=day3, run_started_at=day3, conclusion="success"),
        _executed_job(
            701,
            3,
            "TPU Pretrain / Execute Tests (1) / tpu-unit",
            TPU_LABEL,
            attempt=1,
            created=day3,
            wait_s=60,
            setup_s=60,
            test_s=1800,
        ),
        _run(
            702,
            attempt=1,
            pr=6702,
            created_at=day5 + timedelta(minutes=10),
            run_started_at=day5 + timedelta(minutes=10),
            conclusion="success",
        ),
        _executed_job(
            702,
            4,
            "TPU Pretrain / Execute Tests (1) / tpu-unit",
            TPU_LABEL,
            attempt=1,
            created=day5 + timedelta(minutes=10),
            wait_s=60,
            setup_s=60,
            test_s=1800,
        ),
    ]
    data = views.load_month(_FakeStore(records), MONTH)
    by_pr = {r["pr"]: r for r in views.from_columnar(views.build_runs_view(data)["tables"]["runs"])}
    self.assertEqual(by_pr[6700]["selected_attempt"], 2)
    self.assertEqual(by_pr[6700]["overlapping_runs"], 1)
    self.assertEqual(by_pr[6701]["overlapping_runs"], 0)
    self.assertEqual(by_pr[6702]["overlapping_runs"], 1)

  def test_prefer_runs_that_tested_skips_post_merge_zero_job_cancelled_run(self) -> None:
    # Run 710 tested PR 6710 before merge; Run 711 was created 2s after merge and cancelled with 0 jobs.
    merged = BASE + timedelta(hours=1)
    records: list[rows.Row] = [
        _run(710, attempt=1, pr=6710, created_at=BASE, run_started_at=BASE, merged_at=merged, conclusion="success"),
        _executed_job(710, 1, "TPU Pretrain / Execute Tests (1) / tpu-unit", TPU_LABEL, attempt=1, created=BASE),
        _run(
            711,
            attempt=1,
            pr=6710,
            created_at=merged + timedelta(seconds=2),
            run_started_at=merged + timedelta(seconds=2),
            merged_at=merged,
            conclusion="cancelled",
        ),
    ]
    data = views.load_month(_FakeStore(records), MONTH)
    self.assertEqual(data.merged_pr_runs.get(6710), 710)

  def test_prefer_runs_that_tested_skips_post_merge_hosted_only_run(self) -> None:
    # Run 720 tested PR 6720 before merge; Run 721 ran 5 days after merge with only Hosted jobs (no tests).
    merged = BASE + timedelta(hours=1)
    later = merged + timedelta(days=5)
    records: list[rows.Row] = [
        _run(720, attempt=1, pr=6720, created_at=BASE, run_started_at=BASE, merged_at=merged, conclusion="success"),
        _executed_job(720, 1, "TPU Pretrain / Execute Tests (1) / tpu-unit", TPU_LABEL, attempt=1, created=BASE),
        _run(721, attempt=1, pr=6720, created_at=later, run_started_at=later, merged_at=merged, conclusion="success"),
        _executed_job(721, 2, "Analyze", HOSTED_LABEL, attempt=1, created=later, setup_s=None, test_s=13),
    ]
    data = views.load_month(_FakeStore(records), MONTH)
    self.assertEqual(data.merged_pr_runs.get(6720), 720)

  def test_attempt2_without_timestamps_does_not_fall_back_to_attempt1_created_at(self) -> None:
    day1 = BASE
    day5 = BASE + timedelta(days=4)
    records: list[rows.Row] = [
        _run(730, attempt=1, pr=6730, created_at=day1, run_started_at=day1, conclusion="failure"),
        _executed_job(730, 1, "Analyze", HOSTED_LABEL, attempt=1, created=day1, setup_s=None, test_s=60),
        _run(730, attempt=2, pr=6730, created_at=day1, run_started_at=None, conclusion="cancelled"),
    ]
    data = views.load_month(_FakeStore(records), MONTH)
    att2 = data.attempts.get((730, 2))
    self.assertIsNotNone(att2)
    assert att2 is not None
    self.assertIsNone(views._attempt_window(att2))


if __name__ == "__main__":
  unittest.main()
