# Copyright 2023–2027 Google LLC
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

"""Calculates the optimal number of workers for a given test flavor."""

import argparse
import json
import math
import os
import sys


# Maximum worker limits by hardware flavor
# cpu-unit (pre-training unit tests) gets more shards than the other CPU flavors to cut its wall time.
MAX_CPU_UNIT_WORKERS = 5
MAX_CPU_WORKERS = 2
MAX_TPU_WORKERS = 3
MAX_GPU_WORKERS = 3
DEFAULT_WORKERS = 1

# Right-sizing parameters for fast test suites
LIGHTWEIGHT_SUITE_MINUTES_THRESHOLD = 16.0
TARGET_MINUTES_PER_WORKER = 8.0
# Default pytest-xdist workers per CPU shard: the cap on CPU_XDIST_WORKERS in
# .github/workflows/run_tests_against_package.yml, reached on 128 GB runners.
CPU_XDIST_PARALLELISM = 8


def get_max_workers_for_flavor(flavor: str) -> int:
  """Returns the maximum worker safety cap for a given test flavor."""
  if flavor == "cpu-unit":
    return MAX_CPU_UNIT_WORKERS
  if flavor.startswith("cpu-"):
    return MAX_CPU_WORKERS
  if flavor.startswith("tpu-") or flavor.startswith("tpu7x-"):
    return MAX_TPU_WORKERS
  if flavor.startswith("gpu-"):
    return MAX_GPU_WORKERS
  return DEFAULT_WORKERS


def calculate_workers(
    flavor: str,
    baseline_data: dict[str, float] | None = None,
    xdist_parallelism: int = CPU_XDIST_PARALLELISM,
) -> tuple[int, list[int]]:
  """Calculates total workers and worker groups based on baseline data.

  Args:
    flavor: The test flavor name (e.g. 'cpu-unit', 'tpu-unit').
    baseline_data: Optional dictionary mapping baseline keys to durations (sec).
    xdist_parallelism: pytest-xdist workers per shard for CPU flavors (depends on the runner's memory).

  Returns:
    A tuple of (total_workers, worker_groups).
  """
  max_workers = get_max_workers_for_flavor(flavor)

  if not baseline_data:
    return max_workers, list(range(1, max_workers + 1))

  prefix = f"{flavor}::"
  matching = [float(dur) for k, dur in baseline_data.items() if k.startswith(prefix) and isinstance(dur, (int, float))]
  test_count = len(matching)
  total_seconds = sum(matching)
  total_minutes = total_seconds / 60.0

  if test_count == 0:
    return DEFAULT_WORKERS, [DEFAULT_WORKERS]

  # CPU flavors run under pytest-xdist (-n bounded by the runner's memory rather than its vCPUs, see #6052),
  # so summed per-test durations reflect CPU-minutes across workers rather than single-VM wall-minutes.
  if flavor.startswith("cpu-"):
    effective_minutes = max(max(matching) / 60.0, total_minutes / xdist_parallelism)
  else:
    effective_minutes = total_minutes

  # Never allocate more workers than available tests
  workers = min(max_workers, test_count)

  # For lightweight test suites, right-size worker count
  if effective_minutes < LIGHTWEIGHT_SUITE_MINUTES_THRESHOLD:
    workers = min(workers, max(1, math.ceil(effective_minutes / TARGET_MINUTES_PER_WORKER)))

  workers = max(1, workers)
  return workers, list(range(1, workers + 1))


def main() -> int:
  """CLI entry point for calculating worker parameters."""
  parser = argparse.ArgumentParser(description="Calculate total workers and worker groups for a test flavor.")
  parser.add_argument(
      "--flavor",
      type=str,
      required=True,
      help="Test flavor name (e.g. cpu-unit, tpu-unit)",
  )
  parser.add_argument(
      "--baseline",
      type=str,
      default=None,
      help="Path to per_test_baseline.json",
  )
  parser.add_argument(
      "--xdist-parallelism",
      type=int,
      default=CPU_XDIST_PARALLELISM,
      help="pytest-xdist workers per shard for CPU flavors",
  )

  args = parser.parse_args()

  baseline_data = None
  if args.baseline and os.path.isfile(args.baseline):
    try:
      with open(args.baseline, "r", encoding="utf-8") as f:
        baseline_data = json.load(f)
    except Exception as e:  # pylint: disable=broad-exception-caught
      print(
          f"Warning: Failed to read baseline file '{args.baseline}': {e}",
          file=sys.stderr,
      )

  total_workers, worker_groups = calculate_workers(args.flavor, baseline_data, args.xdist_parallelism)
  worker_groups_json = json.dumps(worker_groups)

  print(f"total_workers={total_workers}")
  print(f"worker_groups={worker_groups_json}")

  return 0


if __name__ == "__main__":
  sys.exit(main())
