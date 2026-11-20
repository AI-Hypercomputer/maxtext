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

"""CLI for the MaxText input-pipeline GCS QPS and step-time benchmark.

Subcommands: `run`, `merge`, and `compare`. See `README.md` for full examples.

Local smoke run (fake GCS HTTP server, 2 simulated hosts):

  python3 -m benchmarks.input_pipeline.benchmark_qps run \
    --backend=emulator --num_hosts=2 --steps=5

Live GCS run (paired timing + trace passes):

  python3 -m benchmarks.input_pipeline.benchmark_qps run \
    --backend=gcs --num_hosts=4 \
    --set grain_train_files='gs://BUCKET/c4/en/3.0.1/c4-train.array_record-*' \
    --output_json=/tmp/qps.json --output_markdown=/tmp/qps.md

Multi-host merge and cross-run comparison:

  python3 -m benchmarks.input_pipeline.benchmark_qps merge \
    'gs://BUCKET/runs/exp1/host_*.json' --output_json=/tmp/exp1.json
  python3 -m benchmarks.input_pipeline.benchmark_qps compare \
    /tmp/base.json /tmp/exp1.json
"""

import sys

from benchmarks.input_pipeline import qps_runner


def main(argv=None):
  sys.exit(qps_runner.main(sys.argv if argv is None else argv))


if __name__ == "__main__":
  main()
