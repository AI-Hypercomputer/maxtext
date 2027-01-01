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

"""Minimal 2-process CPU Gloo end-to-end smoke tests against `InstrumentedGCSServer`."""

import json
import os
import pickle
import socket
import subprocess
import sys
import tempfile
import unittest
import warnings

import pytest

from benchmarks.input_pipeline import benchmark_qps
from benchmarks.input_pipeline import benchmark_qps_utils as qps_utils
from benchmarks.input_pipeline import host_worker


def _sentencepiece_picklable() -> bool:
  """Returns True when `SentencePieceTokenizer` survives pickle round-tripping for multiprocess workers."""
  from maxtext.input_pipeline import tokenizer  # pylint: disable=import-outside-toplevel

  tok = tokenizer.SentencePieceTokenizer(host_worker._default_tokenizer(), True, False)  # pylint: disable=protected-access
  try:
    pickle.loads(pickle.dumps(tok)).encode("probe")
    return True
  except (pickle.PicklingError, TypeError) as exc:
    warnings.warn(
        f"SentencePieceTokenizer is not picklable ({exc}); falling back to grain_worker_count=0 in E2E test.",
        stacklevel=2,
    )
    return False


@pytest.mark.cpu_only
@pytest.mark.scheduled_only
class BenchmarkEndToEndTest(unittest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.repo_root = qps_utils.REPO_ROOT
    cls.worker_count = 1 if _sentencepiece_picklable() else 0

  def test_local_multihost_sweep_trace_matches_emulator_and_parity(self):
    args = benchmark_qps.create_parser().parse_args(
        [
            "run",
            "--backend=emulator",
            "--num_shards=8",
            "--records_per_shard=64",
            "--num_hosts=2",
            "--devices_per_host=1",
            f"--set=grain_worker_count={self.worker_count}",
            "--set=grain_num_threads=2",
            "--set=per_device_batch_size=2",
            "--set=max_target_length=256",
            "--sweep=grain_prefetch_buffer_size=16,32",
            "--warmup_steps=1",
            "--steps=2",
            "--measure_mode=trace",
            "--host_timeout_s=300",
        ]
    )
    report = benchmark_qps.run_benchmark(args, emulator_client_trace=True)
    self.assertEqual(report["kind"], "cluster_report")
    runs = report["runs"]
    self.assertEqual(len(runs), 2)
    for r in runs:
      self.assertNotIn("error", r, msg=r.get("error"))
      emu = r["requests"]["emulator"]
      trace = r["requests"]["client_trace"]
      self.assertGreater(emu["total_gets"], 0)
      self.assertEqual(trace["total_gets"], emu["total_gets"], msg=r["label"])
      self.assertEqual(r["passes"]["trace"]["client_trace_stats"]["unmatched_http_requests"], 0)
      self.assertIn("array-record", r["metadata"]["packages"])
      self.assertEqual(r["distinct_streams"], 2)
      if self.worker_count > 0:
        self.assertGreaterEqual(r["passes"]["trace"]["client_trace_stats"]["files"], 4)
    self.assertEqual([r["parity_vs_baseline"]["status"] for r in runs], ["BASELINE", "MATCH"])

  def test_distributed_mode_and_merge_round_trip(self):
    with tempfile.TemporaryDirectory() as td:
      local_out = os.path.join(td, "local.json")
      dist_template = os.path.join(td, "dist", "host_{host_id}.json")
      merged_out = os.path.join(td, "merged.json")
      common = [
          "run",
          "--backend=emulator",
          "--num_shards=8",
          "--records_per_shard=64",
          "--num_hosts=2",
          "--set=grain_worker_count=0",
          "--set=grain_num_threads=2",
          "--set=grain_prefetch_buffer_size=16",
          "--set=per_device_batch_size=2",
          "--set=max_target_length=256",
          "--warmup_steps=1",
          "--steps=2",
          "--measure_mode=timing",
          "--host_timeout_s=300",
      ]
      self.assertEqual(benchmark_qps.main(["benchmark_qps", *common, f"--output_json={local_out}"]), 0)

      with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        coord = f"127.0.0.1:{sock.getsockname()[1]}"
      env = {
          k: v
          for k, v in os.environ.items()
          if not k.startswith(("JAX_", "TPU_", "LIBTPU_", "XML_OUTPUT_FILE", "GTEST_"))
          and not k.lower().endswith("_proxy")
      }
      env["PYTHONPATH"] = f"{self.repo_root}:{os.path.join(self.repo_root, 'src')}"
      procs = [
          subprocess.Popen(  # pylint: disable=consider-using-with
              [
                  sys.executable,
                  "-m",
                  "benchmarks.input_pipeline.benchmark_qps",
                  *common,
                  f"--coordinator_address={coord}",
                  f"--host_id={h}",
                  f"--output_json={dist_template}",
              ],
              env=env,
              stdout=subprocess.PIPE,
              stderr=subprocess.STDOUT,
              text=True,
          )
          for h in (0, 1)
      ]
      for h, p in enumerate(procs):
        out, _ = p.communicate(timeout=300)
        self.assertEqual(p.returncode, 0, msg=f"host {h} failed:\n{out}")

      rc = benchmark_qps.main(["benchmark_qps", "merge", os.path.join(td, "dist"), f"--output_json={merged_out}"])
      self.assertEqual(rc, 0)
      with open(local_out, "r", encoding="utf-8") as f:
        local_rep = json.load(f)
      with open(merged_out, "r", encoding="utf-8") as f:
        merged_rep = json.load(f)
      self.assertEqual(merged_rep["runs"][0]["digests"], local_rep["runs"][0]["digests"])
      self.assertEqual(merged_rep["runs"][0]["distinct_streams"], 2)


if __name__ == "__main__":
  unittest.main()
