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

"""Computes CI shard counts, runner pools, and converted `.test_durations` for every flavor in one pass."""

import argparse
import json
import os
import sys

# Support both `python3 tools/dev/prepare_ci_test_plan.py` and `from tools.dev import prepare_ci_test_plan`.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
  sys.path.insert(0, _REPO_ROOT)

from tools.dev import calculate_workers  # pylint: disable=wrong-import-position
from tools.dev import convert_durations  # pylint: disable=wrong-import-position

# Runner pool for each flavor. Kept in sync with run_tests_coordinator.yml for standalone callers.
DEFAULT_CLOUD_RUNNERS = {
    "tpu-unit": "linux-x86-ct6e-180-4tpu",
    "tpu-integration": "linux-x86-ct6e-180-4tpu",
    "tpu-post-training-unit": "linux-x86-ct6e-180-4tpu",
    "tpu-post-training-integration": "linux-x86-ct6e-180-4tpu",
    "tpu7x-unit": "linux-x86-tpu7x-224-4tpu",
    "tpu7x-integration": "linux-x86-tpu7x-224-4tpu",
    "tpu7x-post-training-unit": "linux-x86-tpu7x-224-4tpu",
    "tpu7x-post-training-integration": "linux-x86-tpu7x-224-4tpu",
    "gpu-unit": "linux-x86-a2-48-a100-4gpu",
    "gpu-integration": "linux-x86-a2-48-a100-4gpu",
    "cpu-unit": "linux-x86-n4-32",
    "cpu-integration": "linux-x86-n4-32",
    "cpu-post-training-unit": "linux-x86-n4-32",
    "cpu-post-training-integration": "linux-x86-n4-32",
}

SPLIT_CPU_RUNNERS = {
    "cpu-integration": "linux-x86-n2-32",
    "cpu-post-training-unit": "linux-x86-n4-16",
    "cpu-post-training-integration": "linux-x86-n4-16",
}


def cloud_runner_for_flavor(flavor: str, cpu_runner_split: bool = False) -> str:
  """Returns the self-hosted runner label for `flavor`."""
  if cpu_runner_split and flavor in SPLIT_CPU_RUNNERS:
    return SPLIT_CPU_RUNNERS[flavor]
  return DEFAULT_CLOUD_RUNNERS[flavor]


def xdist_parallelism_for_runner(cloud_runner: str) -> int:
  """Returns expected pytest-xdist workers per CPU shard used to size shard count."""
  if cloud_runner in ("linux-x86-n4-16", "linux-x86-n2-16"):
    return 4
  return calculate_workers.CPU_XDIST_PARALLELISM


def build_test_plan(
    baseline_data: dict[str, float] | None,
    *,
    cpu_runner_split: bool = False,
    tpu7x_newly_added_only: bool = False,
    output_dir: str | None = None,
    repo_root: str = _REPO_ROOT,
) -> dict[str, dict[str, object]]:
  """Builds the per-flavor worker/runner plan and optionally writes `<flavor>.test_durations` files."""
  if output_dir and baseline_data is not None:
    os.makedirs(output_dir, exist_ok=True)

  plan: dict[str, dict[str, object]] = {}
  for flavor in DEFAULT_CLOUD_RUNNERS:
    runner = cloud_runner_for_flavor(flavor, cpu_runner_split=cpu_runner_split)
    if tpu7x_newly_added_only and flavor.startswith("tpu7x-"):
      total_workers, worker_groups = 1, [1]
    else:
      xdist_parallelism = xdist_parallelism_for_runner(runner)
      total_workers, worker_groups = calculate_workers.calculate_workers(
          flavor, baseline_data, xdist_parallelism=xdist_parallelism
      )
    plan[flavor] = {
        "total_workers": total_workers,
        "worker_groups": worker_groups,
        "cloud_runner": runner,
    }
    if output_dir and baseline_data is not None:
      converted = convert_durations.convert_durations(baseline_data, target_flavor=flavor, repo_root=repo_root)
      out_path = os.path.join(output_dir, f"{flavor}.test_durations")
      with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(converted, handle, indent=2)
  return plan


def main(argv: list[str] | None = None) -> int:
  """CLI entry point: prints compact JSON test plan to stdout and writes converted duration files."""
  parser = argparse.ArgumentParser(description="Compute CI test plan and per-flavor .test_durations files.")
  parser.add_argument("--baseline", type=str, default=None, help="Path to per_test_baseline.json")
  parser.add_argument("--output-dir", type=str, default=None, help="Directory to write <flavor>.test_durations files")
  parser.add_argument(
      "--cpu-runner-split",
      type=str,
      default="false",
      help="Whether MAXTEXT_CPU_RUNNER_SPLIT is enabled ('true' or 'false')",
  )
  parser.add_argument(
      "--tpu7x-newly-added-only",
      type=str,
      default="false",
      help="Whether tpu7x flavors run newly_added_only on 1 worker ('true' or 'false')",
  )
  parser.add_argument("--repo-root", type=str, default=_REPO_ROOT, help="Repository root for duration key conversion")
  args = parser.parse_args(argv)

  baseline_data = None
  if args.baseline and os.path.isfile(args.baseline):
    try:
      with open(args.baseline, "r", encoding="utf-8") as handle:
        loaded = json.load(handle)
      if isinstance(loaded, dict):
        baseline_data = {
            k: float(v) for k, v in loaded.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
    except (OSError, ValueError) as exc:
      print(f"Warning: Failed to read baseline file '{args.baseline}': {exc}", file=sys.stderr)

  plan = build_test_plan(
      baseline_data,
      cpu_runner_split=args.cpu_runner_split.lower() == "true",
      tpu7x_newly_added_only=args.tpu7x_newly_added_only.lower() == "true",
      output_dir=args.output_dir,
      repo_root=args.repo_root,
  )
  print(json.dumps(plan, separators=(",", ":")))
  return 0


if __name__ == "__main__":
  sys.exit(main())
