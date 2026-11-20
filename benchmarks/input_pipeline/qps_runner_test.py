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

"""Fast unit tests for sweep expansion, merge, compare, hashing, and worker env setup."""

import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from benchmarks.input_pipeline import gcs_trace
from benchmarks.input_pipeline import host_worker
from benchmarks.input_pipeline import qps_runner


def _make_host_report(
    host_id: int,
    num_hosts: int = 2,
    hostname: str | None = None,
    digest: str | None = None,
    latencies: list[float] | None = None,
    per_sec: dict[str, int] | None = None,
    per_sec_startup: dict[str, int] | None = None,
    total_gets: int = 10,
    nic_rx: int = 1000,
    packages: dict[str, str] | None = None,
    overrides: dict[str, str] | None = None,
) -> dict:
  """Builds a minimal synthetic `host_report` payload for unit tests."""
  lats = latencies if latencies is not None else [0.1, 0.2]
  p_sec = per_sec if per_sec is not None else {"0": 4, "1": 6}
  p_sec_s = per_sec_startup if per_sec_startup is not None else {"0": 4}
  return {
      "schema_version": 1,
      "kind": "host_report",
      "host_id": host_id,
      "runs": [
          {
              "label": "baseline",
              "passes": {
                  "trace": {
                      "host_id": host_id,
                      "num_hosts": num_hosts,
                      "pid": 100 + host_id,
                      "traced": True,
                      "origin_ts": 1000.0,
                      "marks": {
                          "init_start": 1000.0,
                          "init_end": 1001.0 + host_id,
                          "first_batch_end": 1002.0 + host_id,
                          "warmup_end": 1002.5 + host_id,
                          "steady_end": 1003.5 + host_id,
                          "step_starts": [1002.5, 1003.0],
                      },
                      "steps": len(lats),
                      "warmup_steps": 1,
                      "step_latencies_s": lats,
                      "packed_docs_first_batch": 2,
                      "packed_docs_steady": 4,
                      "global_batch_size_to_load": 4 * num_hosts,
                      "local_batch_size": 4,
                      "digest": digest or f"{host_id:064x}",
                      "digest_batches": len(lats) + 2,
                      "nic": {"rx_bytes": nic_rx},
                      "metadata": {
                          "packages": packages or {"array-record": "0.8.6"},
                          "maxtext_git_sha": "abc123",
                          "hardware": "cpu",
                          "devices_per_host": 1,
                          "num_hosts": num_hosts,
                          "hostname": hostname or f"vm-{host_id}",
                          "maxtext_overrides": overrides or {"grain_prefetch_buffer_size": "500"},
                          "env": {},
                          "absl_flags": {},
                      },
                      "requests_client_trace": {
                          "total_gets": total_gets,
                          "total_metadata_requests": 1,
                          "by_outcome": {"ok": total_gets},
                          "by_status": {"206": total_gets},
                          "per_second_gets": p_sec,
                          "per_second_startup_gets": p_sec_s,
                          "bytes_received": 1024 * total_gets,
                          "steady_gets_per_step": {"per_step_cluster": [2, 2], "mean": 2.0, "max": 2},
                          "per_phase": {
                              "init": {"gets": 4, "wall_s": 1.0, "bytes_received": 4096},
                              "first_batch": {"gets": 2, "wall_s": 1.0, "bytes_received": 2048},
                              "warmup": {"gets": 0, "wall_s": 0.5, "bytes_received": 0},
                              "steady": {"gets": 4, "wall_s": 1.0, "bytes_received": 4096},
                          },
                          "per_host": {str(host_id): {"gets": total_gets}},
                      },
                  }
              },
          }
      ],
  }


class QpsRunnerTest(unittest.TestCase):

  def test_expand_sweeps_ofat_and_grid_with_pipe_delimiter(self):
    ofat = qps_runner.expand_sweeps(
        set_items=["grain_train_files=gs://b/x-*"],
        sweep_items=["grain_prefetch_buffer_size=500,32", "grain_reader_options=a:1,b:2|a:3,b:4"],
        sweep_env_items=["ARRAY_RECORD_GCS_TRANSPORT=http,grpc"],
        sweep_absl_items=["grain_reuse_gcs_readers=false,true"],
        sweep_mode="ofat",
        label_prefix="exp",
    )
    # 1 baseline + 1 extra value per axis across 4 axes = 5.
    self.assertEqual(len(ofat), 5)
    self.assertEqual(ofat[0].label, "exp:baseline")
    self.assertEqual(ofat[0].maxtext_overrides["grain_reader_options"], "a:1,b:2")
    self.assertEqual(ofat[2].maxtext_overrides["grain_reader_options"], "a:3,b:4")
    self.assertEqual(ofat[3].env, {"ARRAY_RECORD_GCS_TRANSPORT": "grpc"})
    self.assertEqual(ofat[4].absl_flags, {"grain_reuse_gcs_readers": "true"})

    grid = qps_runner.expand_sweeps(
        sweep_items=["grain_worker_count=0,2"],
        sweep_env_items=["ARRAY_RECORD_GCS_TRANSPORT=http,grpc"],
        sweep_mode="grid",
    )
    self.assertEqual(len(grid), 4)

  def test_merge_host_reports_and_validation(self):
    h0 = _make_host_report(0, latencies=[0.1, 0.3], per_sec={"0": 3, "1": 5}, per_sec_startup={"0": 3}, nic_rx=500)
    h1 = _make_host_report(1, latencies=[0.2, 0.4], per_sec={"0": 7, "1": 2}, per_sec_startup={"0": 4}, nic_rx=700)
    merged = qps_runner.merge_host_reports([h1, h0])
    run = merged["runs"][0]
    req = run["requests"]["client_trace"]
    self.assertEqual(req["total_gets"], 20)
    self.assertEqual(req["peak_1s_qps"], 10)  # second 0: 3 + 7
    self.assertEqual(req["startup_peak_1s_qps"], 7)  # second 0: 3 + 4
    self.assertAlmostEqual(run["timing"]["step_p50_s"], 0.25)
    self.assertEqual(run["nic_rx_bytes"], 1200)  # distinct hostnames vm-0 + vm-1

    same_vm = qps_runner.merge_host_reports(
        [_make_host_report(0, hostname="shared", nic_rx=500), _make_host_report(1, hostname="shared", nic_rx=700)]
    )
    self.assertEqual(same_vm["runs"][0]["nic_rx_bytes"], 700)

    with self.assertRaises(ValueError):
      qps_runner.merge_host_reports([h0])  # missing host 1
    with self.assertRaises(ValueError):
      qps_runner.merge_host_reports([h0, _make_host_report(0)])  # duplicate host 0
    with self.assertRaises(ValueError):
      qps_runner.merge_host_reports([h0, _make_host_report(1, packages={"array-record": "0.10.0"})])

  def test_compare_reports_diff_delta_and_parity(self):
    with tempfile.TemporaryDirectory() as td:
      base_p = os.path.join(td, "base.json")
      match_p = os.path.join(td, "match.json")
      mismatch_p = os.path.join(td, "mismatch.json")
      diff_key_p = os.path.join(td, "diff_key.json")
      for path, gets, pkgs, ov, d0 in [
          (base_p, 100, {"array-record": "0.8.6"}, {"grain_worker_count": "0"}, "a" * 64),
          (match_p, 50, {"array-record": "0.10.0"}, {"grain_worker_count": "0"}, "a" * 64),
          (mismatch_p, 50, {"array-record": "0.10.0"}, {"grain_worker_count": "0"}, "b" * 64),
          (diff_key_p, 50, {"array-record": "0.10.0"}, {"grain_worker_count": "2"}, "c" * 64),
      ]:
        rep = qps_runner.merge_host_reports(
            [_make_host_report(0, num_hosts=1, total_gets=gets, packages=pkgs, overrides=ov, digest=d0)]
        )
        with open(path, "w", encoding="utf-8") as f:
          json.dump(rep, f)

      runs, md = qps_runner.compare_reports([base_p, match_p, mismatch_p, diff_key_p])
      self.assertEqual([r["parity_vs_baseline"]["status"] for r in runs], ["BASELINE", "MATCH", "MISMATCH", "N/A"])
      self.assertIn("`packages.array-record`", md)
      self.assertIn("-50.0%", md)
      self.assertEqual(qps_runner.main(["benchmark_qps", "compare", base_p, match_p, "--fail_on_parity_mismatch"]), 0)
      self.assertEqual(qps_runner.main(["benchmark_qps", "compare", base_p, mismatch_p, "--fail_on_parity_mismatch"]), 1)

  def test_record_order_digest_sharded_and_origin_histogram(self):
    @dataclasses.dataclass
    class _Dev:
      id: int

    @dataclasses.dataclass
    class _Shard:
      device: _Dev
      index: tuple
      data: np.ndarray

    class _FakeShardedArray:

      def __init__(self, shards):
        self.addressable_shards = shards

      def __array__(self, dtype=None):
        raise RuntimeError("non-fully-addressable global jax.Array")

    s0 = _Shard(_Dev(0), (slice(0, 2),), np.array([1, 2], dtype=np.int32))
    s1 = _Shard(_Dev(1), (slice(2, 4),), np.array([3, 4], dtype=np.int32))
    d_a, d_b = gcs_trace.RecordOrderDigest(), gcs_trace.RecordOrderDigest()
    d_a.update({"inputs": _FakeShardedArray([s1, s0])})
    d_b.update({"inputs": _FakeShardedArray([s0, s1])})
    self.assertEqual(d_a.hexdigest(), d_b.hexdigest())

    marks = {
        0: gcs_trace.PhaseMarks(
            host=0, init_start=10.0, init_end=11.0, first_batch_end=11.5, warmup_end=12.0, steady_end=14.0
        )
    }
    reqs = [
        gcs_trace.GcsRequest(ts=10.2, host=0, source="raw-client"),
        gcs_trace.GcsRequest(ts=10.9, host=0, source="raw-client"),
        gcs_trace.GcsRequest(ts=12.4, host=0, source="raw-client"),
    ]
    summary = gcs_trace.summarize_requests(reqs, marks, origin_ts_by_host={0: 10.0})
    self.assertEqual(summary["per_second_gets"], {"0": 2, "2": 1})
    self.assertEqual(summary["per_second_startup_gets"], {"0": 2})

  def test_worker_env_sitecustomize_and_maxtext_src(self):
    with tempfile.TemporaryDirectory() as td:
      fake_src = os.path.join(td, "custom_src")
      os.makedirs(os.path.join(fake_src, "maxtext", "configs"))
      with open(os.path.join(fake_src, "maxtext", "__init__.py"), "w", encoding="utf-8") as f:
        f.write("MARKER = 'custom'\n")
      resolved_src, resolved_cfg = qps_runner.resolve_maxtext_paths(fake_src, "")
      self.assertEqual(resolved_src, fake_src)
      self.assertEqual(resolved_cfg, os.path.join(fake_src, "maxtext", "configs", "base.yml"))

      with self.assertRaises(ValueError):
        qps_runner.resolve_maxtext_paths(td, "")  # missing maxtext/ subdir

      site_dir = os.path.join(td, "site")
      trace_dir = os.path.join(td, "traces")
      os.makedirs(trace_dir)
      qps_runner.write_sitecustomize(site_dir)

      cpu_env = qps_runner.build_worker_env(
          hardware="cpu",
          devices_per_host=4,
          host_id=2,
          traced=True,
          trace_dir=trace_dir,
          sitecustomize_dir=site_dir,
          maxtext_src=fake_src,
          absl_flags={"grain_reuse_gcs_readers": "true"},
          base_env={"XLA_FLAGS": "--xla_dump_to=/tmp/x --xla_force_host_platform_device_count=1"},
      )
      self.assertEqual(cpu_env["JAX_PLATFORMS"], "cpu")
      self.assertIn("--xla_dump_to=/tmp/x", cpu_env["XLA_FLAGS"])
      self.assertIn("--xla_force_host_platform_device_count=4", cpu_env["XLA_FLAGS"])
      self.assertNotIn("device_count=1", cpu_env["XLA_FLAGS"])

      tpu_env = qps_runner.build_worker_env(
          hardware="tpu", devices_per_host=None, host_id=None, traced=False, base_env={"JAX_PLATFORMS": "cpu"}
      )
      self.assertNotIn("JAX_PLATFORMS", tpu_env)
      host_worker.validate_devices_per_host("tpu", None, 4)
      host_worker.validate_devices_per_host("tpu", 4, 4)
      with self.assertRaises(ValueError):
        host_worker.validate_devices_per_host("tpu", 8, 4)

      probe = subprocess.check_output(
          [
              sys.executable,
              "-c",
              "import os, sys, maxtext; from absl import flags; "
              "flags.DEFINE_bool('grain_reuse_gcs_readers', False, ''); "
              "os.write(2, b'stderr-probe\\n'); "
              "print(maxtext.__file__, flags.FLAGS.grain_reuse_gcs_readers)",
          ],
          env=cpu_env,
          text=True,
      ).strip()
      self.assertIn(os.path.join(fake_src, "maxtext", "__init__.py"), probe)
      self.assertTrue(probe.endswith("True"))
      clog_files = [f for f in os.listdir(trace_dir) if f.startswith("host2.pid") and f.endswith(".clog")]
      self.assertEqual(len(clog_files), 1)
      with open(os.path.join(trace_dir, clog_files[0]), "r", encoding="utf-8") as f:
        self.assertIn("stderr-probe", f.read())


if __name__ == "__main__":
  unittest.main()
