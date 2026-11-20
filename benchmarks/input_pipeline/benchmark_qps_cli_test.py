# Copyright 2023–2026 Google LLC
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

"""CLI smoke tests for `benchmark_qps` subcommands."""

import io
import unittest
from unittest import mock

from benchmarks.input_pipeline import benchmark_qps
from benchmarks.input_pipeline import qps_runner


class BenchmarkQpsCliTest(unittest.TestCase):

  def test_subcommands_parse_and_help_exits_zero(self):
    parser = qps_runner.create_parser()
    run_args = parser.parse_args(
        [
            "run",
            "--backend=gcs",
            "--hardware=tpu",
            "--devices_per_host=4",
            "--set=grain_train_files=gs://b/x-*",
            "--sweep=grain_worker_count=0,2",
        ]
    )
    self.assertEqual(
        (run_args.command, run_args.backend, run_args.hardware, run_args.devices_per_host), ("run", "gcs", "tpu", 4)
    )
    merge_args = parser.parse_args(["merge", "host_0.json", "host_1.json", "--output_json=out.json"])
    self.assertEqual((merge_args.command, merge_args.output_json), ("merge", "out.json"))
    cmp_args = parser.parse_args(["compare", "base.json", "cand.json", "--fail_on_parity_mismatch"])
    self.assertEqual((cmp_args.command, cmp_args.fail_on_parity_mismatch), ("compare", True))

    with mock.patch("sys.stdout", new=io.StringIO()), self.assertRaises(SystemExit) as ctx:
      benchmark_qps.main(["benchmark_qps", "--help"])
    self.assertEqual(ctx.exception.code, 0)


if __name__ == "__main__":
  unittest.main()
