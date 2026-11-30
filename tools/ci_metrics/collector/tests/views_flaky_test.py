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

"""Offline tests for multi-attempt rescues, stale stayed-red filtering, and carried-over wasted time."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

_PACKAGE_PARENT = str(Path(__file__).resolve().parents[2])
if _PACKAGE_PARENT not in sys.path:
  sys.path.insert(0, _PACKAGE_PARENT)

from collector import derive
from collector import rows
from collector import store
from collector import views

MONTH = "2026-11"
RUN_ID = 44390634640
JOB_NAME = "TPU Pathways Unit Tests (2) / tpu-pathways-unit"
TPU_LABEL = "linux-x86-ct6e-180-4tpu"


def _run_payload(attempt: int = 1, conclusion: str = "success") -> dict[str, Any]:
  return {
      "id": RUN_ID,
      "run_attempt": attempt,
      "name": "MaxText Package Tests",
      "path": ".github/workflows/ci_pipeline.yml",
      "event": "pull_request",
      "status": "completed",
      "conclusion": conclusion,
      "created_at": "2026-11-18T20:25:00Z",
      "head_sha": "abc123",
  }


def _pull() -> dict[str, Any]:
  return {
      "number": 6410,
      "state": "closed",
      "title": "PR 6410",
      "merged_at": "2026-11-19T05:00:00Z",
      "head": {"sha": "abc123"},
      "base": {"ref": "main"},
      "user": {"login": "someone"},
  }


def _job(
    job_id: int,
    attempt: int,
    conclusion: str,
    *,
    created_at: str,
    started_at: str,
    completed_at: str,
    name: str = JOB_NAME,
    with_steps: bool = True,
) -> dict[str, Any]:
  steps = (
      [
          {
              "name": "Run Tests",
              "number": 1,
              "status": "completed",
              "conclusion": conclusion,
              "started_at": started_at,
              "completed_at": completed_at,
          }
      ]
      if with_steps
      else []
  )
  return {
      "id": job_id,
      "run_id": RUN_ID,
      "run_attempt": attempt,
      "name": name,
      "status": "completed",
      "conclusion": conclusion,
      "created_at": created_at,
      "started_at": started_at,
      "completed_at": completed_at,
      "labels": [TPU_LABEL],
      "steps": steps,
  }


class MultiFailureRescueTest(unittest.TestCase):
  """A job that fails multiple times before passing keeps one key anchored on its first failure."""

  def setUp(self) -> None:
    super().setUp()
    self.tmp_dir = tempfile.mkdtemp(prefix="ci-metrics-flaky-")
    self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
    self.row_store = store.Store(self.tmp_dir)

  def test_rescue_pairs_anchor_on_first_failure_and_replace_stayed_red_row(self):
    # Attempt 1 fails (real 21m run), attempt 2 carries over attempt 1's failure, attempt 3 passes.
    a1 = [
        _job(
            101,
            1,
            "failure",
            created_at="2026-11-18T20:25:55Z",
            started_at="2026-11-18T20:55:57Z",
            completed_at="2026-11-18T21:16:58Z",
        )
    ]
    a2 = [
        _job(
            102,
            2,
            "failure",
            created_at="2026-11-18T21:27:17Z",
            started_at="2026-11-18T20:55:57Z",  # carried over: started < created
            completed_at="2026-11-18T21:16:58Z",
        )
    ]
    a3 = [
        _job(
            103,
            3,
            "success",
            created_at="2026-11-19T01:40:07Z",
            started_at="2026-11-19T02:53:02Z",
            completed_at="2026-11-19T03:59:14Z",
        )
    ]

    # Tick 1: only attempt 1 seen -> stayed red on failed_attempt=1.
    tick1 = rows.rescue_rows(_run_payload(1, "failure"), {1: a1}, collected_at="2026-11-18T21:20:00Z")
    tick1 += rows.failed_never_rescued_rows(_run_payload(1, "failure"), {1: a1}, collected_at="2026-11-18T21:20:00Z")
    self.assertEqual(len(tick1), 1)
    self.assertFalse(tick1[0].rescued)
    self.assertEqual(tick1[0].failed_attempt, 1)
    self.row_store.append(rows.KIND_RESCUE, tick1, month=MONTH)

    # Tick 2: attempts 1 and 2 seen -> still stayed red on failed_attempt=1.
    tick2 = rows.rescue_rows(_run_payload(2, "failure"), {1: a1, 2: a2}, collected_at="2026-11-18T22:20:00Z")
    tick2 += rows.failed_never_rescued_rows(_run_payload(2, "failure"), {1: a1, 2: a2}, collected_at="2026-11-18T22:20:00Z")
    self.assertEqual(len(tick2), 1)
    self.assertFalse(tick2[0].rescued)
    self.assertEqual(tick2[0].failed_attempt, 1)
    self.row_store.append(rows.KIND_RESCUE, tick2, month=MONTH)

    # Tick 3: attempt 3 passes -> rescued row ALSO uses failed_attempt=1, replacing the stayed-red row!
    tick3 = rows.rescue_rows(_run_payload(3, "success"), {1: a1, 2: a2, 3: a3}, collected_at="2026-11-19T04:20:00Z")
    tick3 += rows.failed_never_rescued_rows(
        _run_payload(3, "success"), {1: a1, 2: a2, 3: a3}, collected_at="2026-11-19T04:20:00Z"
    )
    self.assertEqual(len(tick3), 1)
    self.assertTrue(tick3[0].rescued)
    self.assertEqual(tick3[0].failed_attempt, 1)
    self.assertEqual(tick3[0].failed_job_id, 101)
    self.assertEqual(tick3[0].rescued_attempt, 3)
    self.row_store.append(rows.KIND_RESCUE, tick3, month=MONTH)

    stored = self.row_store.read(rows.KIND_RESCUE, [MONTH])
    self.assertEqual(len(stored), 1)
    self.assertTrue(stored[0]["rescued"])
    self.assertEqual(stored[0]["failed_attempt"], 1)
    self.assertEqual(stored[0]["rescued_attempt"], 3)

    # derive.find_rescues agrees and computes the real attempt-1 wasted time (not None from carried-over attempt 2).
    derived = derive.find_rescues({1: a1, 2: a2, 3: a3})
    self.assertEqual(len(derived), 1)
    self.assertEqual(derived[0].failed_attempt, 1)
    self.assertEqual(derived[0].passed_attempt, 3)
    self.assertEqual(derived[0].failed_job_id, 101)
    self.assertEqual(derived[0].wasted_seconds, 1261.0)

  def test_cancelled_between_failures_keeps_same_failed_attempt_key(self):
    attempts = {
        1: [
            _job(
                101,
                1,
                "failure",
                created_at="2026-11-18T20:00:00Z",
                started_at="2026-11-18T20:01:00Z",
                completed_at="2026-11-18T20:10:00Z",
            )
        ],
        2: [
            _job(
                102,
                2,
                "cancelled",
                created_at="2026-11-18T21:00:00Z",
                started_at="2026-11-18T21:01:00Z",
                completed_at="2026-11-18T21:02:00Z",
            )
        ],
        3: [
            _job(
                103,
                3,
                "failure",
                created_at="2026-11-18T22:00:00Z",
                started_at="2026-11-18T22:01:00Z",
                completed_at="2026-11-18T22:10:00Z",
            )
        ],
    }
    unrescued = rows.failed_never_rescued_rows(_run_payload(3, "failure"), attempts)
    self.assertEqual(len(unrescued), 1)
    self.assertEqual(unrescued[0].failed_attempt, 1)

    attempts[4] = [
        _job(
            104,
            4,
            "success",
            created_at="2026-11-18T23:00:00Z",
            started_at="2026-11-18T23:01:00Z",
            completed_at="2026-11-18T23:10:00Z",
        )
    ]
    rescued = rows.rescue_rows(_run_payload(4, "success"), attempts)
    self.assertEqual(len(rescued), 1)
    self.assertEqual(rescued[0].failed_attempt, 1)
    self.assertEqual(rescued[0].rescued_attempt, 4)

  def test_fail_pass_fail_emits_both_rescue_and_subsequent_stayed_red(self):
    attempts = {
        1: [
            _job(
                101,
                1,
                "failure",
                created_at="2026-11-18T20:00:00Z",
                started_at="2026-11-18T20:01:00Z",
                completed_at="2026-11-18T20:10:00Z",
            )
        ],
        2: [
            _job(
                102,
                2,
                "success",
                created_at="2026-11-18T21:00:00Z",
                started_at="2026-11-18T21:01:00Z",
                completed_at="2026-11-18T21:10:00Z",
            )
        ],
        3: [
            _job(
                103,
                3,
                "failure",
                created_at="2026-11-18T22:00:00Z",
                started_at="2026-11-18T22:01:00Z",
                completed_at="2026-11-18T22:10:00Z",
            )
        ],
    }
    rescued = rows.rescue_rows(_run_payload(3, "failure"), attempts)
    unrescued = rows.failed_never_rescued_rows(_run_payload(3, "failure"), attempts)
    self.assertEqual([(r.failed_attempt, r.rescued_attempt) for r in rescued], [(1, 2)])
    self.assertEqual([(r.failed_attempt, r.rescued) for r in unrescued], [(3, False)])


class FlakyViewHistoricalCleanupTest(unittest.TestCase):
  """`build_flaky_view` cleans historical stale stayed-red rows and carried-over null wasted time."""

  def setUp(self) -> None:
    super().setUp()
    self.tmp_dir = tempfile.mkdtemp(prefix="ci-metrics-flaky-view-")
    self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
    self.row_store = store.Store(self.tmp_dir)

  def _store_attempt(self, attempt: int, jobs_list: list[dict[str, Any]], conclusion: str = "success") -> None:
    run = _run_payload(attempt, conclusion)
    self.row_store.append(rows.KIND_RUN, [rows.run_row(run, _pull(), collected_at="2026-11-19T05:00:00Z")], month=MONTH)
    self.row_store.append(
        rows.KIND_JOB,
        [rows.job_row(run, job, collected_at="2026-11-19T05:00:00Z") for job in jobs_list],
        month=MONTH,
    )

  def test_drops_historical_stale_stayed_red_and_recovers_carried_over_wasted_seconds(self):
    # Reproduces PR #6410 run 44390634640: attempt 1 failed (1261s), attempt 5 carried over attempt 1,
    # attempt 6 passed. Historical NDJSON has BOTH a stale `rescued=False, failed_attempt=1` row AND a
    # `rescued=True, failed_attempt=5, rescued_attempt=6` row pointing to the carried-over job.
    j1 = _job(
        101,
        1,
        "failure",
        created_at="2026-11-18T20:25:55Z",
        started_at="2026-11-18T20:55:57Z",
        completed_at="2026-11-18T21:16:58Z",
    )
    j5 = _job(
        105,
        5,
        "failure",
        created_at="2026-11-18T23:34:30Z",
        started_at="2026-11-18T20:55:57Z",  # carried over from attempt 1
        completed_at="2026-11-18T21:16:58Z",
    )
    j6 = _job(
        106,
        6,
        "success",
        created_at="2026-11-19T01:40:07Z",
        started_at="2026-11-19T02:53:02Z",
        completed_at="2026-11-19T03:59:14Z",
    )
    self._store_attempt(1, [j1], conclusion="failure")
    self._store_attempt(5, [j5], conclusion="failure")
    self._store_attempt(6, [j6], conclusion="success")

    # Also store a failed test on attempt 1 so we verify rescue_tests follows the origin attempt too.
    self.row_store.append(
        rows.KIND_TEST,
        [
            rows.TestRow(
                run_id=RUN_ID,
                attempt=1,
                suite_id="tpu-pathways-unit",
                flavor="tpu-pathways-unit",
                worker=None,
                classname="pkg.Test",
                name="test_x",
                status="failed",
                duration=12.5,
                failure_message="oom",
                collected_at="2026-11-18T21:20:00Z",
            )
        ],
        month=MONTH,
    )

    # Write historical mismatched rescue rows directly to the store.
    stale_red = rows.RescueRow(
        run_id=RUN_ID,
        job_name=JOB_NAME,
        rescued=False,
        failed_attempt=1,
        failed_job_id=101,
        failed_conclusion="failure",
        failed_created_at=j1["created_at"],
        failed_started_at=j1["started_at"],
        failed_completed_at=j1["completed_at"],
        final_attempt=4,
        final_conclusion="failure",
        attempts_seen=[1, 2, 3, 4],
        labels=[TPU_LABEL],
        event="pull_request",
        collected_at="2026-11-18T23:22:14Z",
    )
    later_rescue = rows.RescueRow(
        run_id=RUN_ID,
        job_name=JOB_NAME,
        rescued=True,
        failed_attempt=5,
        failed_job_id=105,
        failed_conclusion="failure",
        failed_created_at=j5["created_at"],
        failed_started_at=j5["started_at"],
        failed_completed_at=j5["completed_at"],
        rescued_attempt=6,
        rescued_job_id=106,
        final_attempt=6,
        final_conclusion="success",
        attempts_seen=[1, 2, 3, 4, 5, 6],
        labels=[TPU_LABEL],
        event="pull_request",
        collected_at="2026-11-19T04:21:50Z",
    )
    self.row_store.append(rows.KIND_RESCUE, [stale_red, later_rescue], month=MONTH)

    data = views.load_month(self.row_store, MONTH)
    flaky = views.build_flaky_view(data)
    records = views.from_columnar(flaky["tables"]["rescues"])
    self.assertEqual(len(records), 1)
    self.assertTrue(records[0]["rescued"])
    self.assertEqual(records[0]["failed_attempt"], 5)
    self.assertEqual(records[0]["rescued_attempt"], 6)
    self.assertEqual(records[0]["wasted_seconds"], 1261.0)

  def test_keeps_legitimate_stayed_red_after_earlier_rescue_and_preserves_none_when_never_ran(self):
    # Job failed attempt 1, passed attempt 2, then failed attempt 3 without ever holding a runner.
    j1 = _job(
        201,
        1,
        "failure",
        created_at="2026-11-18T20:00:00Z",
        started_at="2026-11-18T20:01:00Z",
        completed_at="2026-11-18T20:11:00Z",
    )
    j2 = _job(
        202,
        2,
        "success",
        created_at="2026-11-18T21:00:00Z",
        started_at="2026-11-18T21:01:00Z",
        completed_at="2026-11-18T21:11:00Z",
    )
    j3 = _job(
        203,
        3,
        "failure",
        created_at="2026-11-18T22:00:00Z",
        started_at="2026-11-18T22:00:00Z",  # never held a runner: started == created, no steps
        completed_at="2026-11-18T22:00:00Z",
        with_steps=False,
    )
    self._store_attempt(1, [j1], conclusion="failure")
    self._store_attempt(2, [j2], conclusion="success")
    self._store_attempt(3, [j3], conclusion="failure")

    r1 = rows.RescueRow(
        run_id=RUN_ID,
        job_name=JOB_NAME,
        rescued=True,
        failed_attempt=1,
        failed_job_id=201,
        failed_conclusion="failure",
        failed_created_at=j1["created_at"],
        rescued_attempt=2,
        rescued_job_id=202,
        final_attempt=3,
        final_conclusion="failure",
        attempts_seen=[1, 2, 3],
        labels=[TPU_LABEL],
        event="pull_request",
        collected_at="2026-11-18T22:10:00Z",
    )
    r3 = rows.RescueRow(
        run_id=RUN_ID,
        job_name=JOB_NAME,
        rescued=False,
        failed_attempt=3,
        failed_job_id=203,
        failed_conclusion="failure",
        failed_created_at=j3["created_at"],
        final_attempt=3,
        final_conclusion="failure",
        attempts_seen=[1, 2, 3],
        labels=[TPU_LABEL],
        event="pull_request",
        collected_at="2026-11-18T22:10:00Z",
    )
    self.row_store.append(rows.KIND_RESCUE, [r1, r3], month=MONTH)

    data = views.load_month(self.row_store, MONTH)
    records = views.from_columnar(views.build_flaky_view(data)["tables"]["rescues"])
    self.assertEqual(len(records), 2)
    self.assertEqual([(r["failed_attempt"], r["rescued"], r["wasted_seconds"]) for r in records], [
        (1, True, 600.0),
        (3, False, None),
    ])


if __name__ == "__main__":
  unittest.main()
