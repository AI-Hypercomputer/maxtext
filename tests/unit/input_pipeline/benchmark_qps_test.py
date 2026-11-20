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

"""Fast unit tests for `benchmarks/input_pipeline` trace parsing, emulator, runner, and CLI."""

import dataclasses
import enum
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock
from urllib import error as urllib_error
from urllib import request as urllib_request

import numpy as np

from benchmarks.input_pipeline import benchmark_qps
from benchmarks.input_pipeline import benchmark_qps_utils as qps_utils
from benchmarks.input_pipeline import gcs_emulator
from benchmarks.input_pipeline import gcs_trace
from benchmarks.input_pipeline import host_worker

# Unix time of 2026-11-19T02:00:00Z.
T0 = 1795053600.0
LOC_STUB = " (google/cloud/storage/internal/logging_stub.cc:192)"
LOC_CURL = " (google/cloud/internal/curl_handle.cc:250)"
LOC_RPC = " (google/cloud/internal/log_wrapper.cc:24)"


def _ts(offset_s: float) -> str:
  whole = int(offset_s)
  nanos = int(round((offset_s - whole) * 1e9))
  return f"2026-11-19T02:00:{whole:02d}.{nanos:09d}Z"


def _rec(offset_s: float, sev: str, tid: str, msg: str, loc: str = LOC_STUB) -> str:
  return f"{_ts(offset_s)} [{sev}] <{tid}> {msg}{loc}\n"


# Format matches google-cloud-cpp LoggingStub (raw-client) + CurlHandle::FlushDebug (http).
REST_TRACE = "".join(
    [
        "I1119 02:00:00.000000 python noise that is not a clog record\n",
        _rec(
            0.10,
            "INFO",
            "11",
            "ReadObject() << ReadObjectRangeRequest={bucket_name=bkt, object_name=c4/s-00000, read-last=1048576}",
        ),
        _rec(
            0.11,
            "DEBUG",
            "11",
            "PerformWorkUntil == curl(Info): Connected to storage.googleapis.com\n"
            ">> curl(Send Header): GET /storage/v1/b/bkt/o/c4%2Fs-00000?alt=media HTTP/1.1\r\n"
            "Host: storage.googleapis.com\r\n"
            "Range: bytes=-1048576\r\n"
            "authorization: Bearer <redacted>\r\n\n"
            "<< curl(Recv Header): HTTP/1.1 206 Partial Content\r\n\n"
            "<< curl(Recv Header): Content-Length: 1048576\r\n",
            LOC_CURL,
        ),
        _rec(0.12, "DEBUG", "11", "WriteCallback << curl(Recv Data): size=524288 data=......\n", LOC_CURL),
        _rec(0.13, "DEBUG", "11", "WriteCallback << curl(Recv Data): size=524288 data=......\n", LOC_CURL),
        # Bounded range read on another thread.
        _rec(
            0.50,
            "INFO",
            "12",
            "ReadObject() << ReadObjectRangeRequest={bucket_name=bkt, object_name=c4/s-00001, generation=7, "
            "read-range=ReadRangeData={begin=4096, end=69632}}",
        ),
        _rec(
            0.51,
            "DEBUG",
            "12",
            ">> curl(Send Header): GET /storage/v1/b/bkt/o/c4%2Fs-00001?alt=media&generation=7 HTTP/1.1\r\n"
            "Range: bytes=4096-69631\r\n\n"
            "<< curl(Recv Header): HTTP/2 206 \r\n\n"
            "<< curl(Recv Header): content-length: 65536\r\n\n"
            "<< curl(Recv Data): size=65536 data=....\n",
            LOC_CURL,
        ),
        # Throttled open (429) followed by a retry on the same thread.
        _rec(
            0.90,
            "INFO",
            "11",
            "ReadObject() << ReadObjectRangeRequest={bucket_name=bkt, object_name=c4/s-00002, read-offset=100}",
        ),
        _rec(
            0.91,
            "DEBUG",
            "11",
            ">> curl(Send Header): GET /storage/v1/b/bkt/o/c4%2Fs-00002?alt=media HTTP/1.1\r\n"
            "Range: bytes=100-\r\n\n"
            "<< curl(Recv Header): HTTP/1.1 429 Too Many Requests\r\n",
            LOC_CURL,
        ),
        _rec(0.92, "INFO", "11", "ReadObject() >> status={RESOURCE_EXHAUSTED: rate limit exceeded error_info={...}}"),
        _rec(
            1.95,
            "INFO",
            "11",
            "ReadObject() << ReadObjectRangeRequest={bucket_name=bkt, object_name=c4/s-00002, read-offset=100}",
        ),
        _rec(
            1.96,
            "DEBUG",
            "11",
            ">> curl(Send Header): GET /storage/v1/b/bkt/o/c4%2Fs-00002?alt=media HTTP/1.1\r\n"
            "Range: bytes=100-\r\n\n"
            "<< curl(Recv Header): HTTP/1.1 206 Partial Content\r\n\n"
            "<< curl(Recv Header): content-length: 900000\r\n\n"
            "<< curl(Recv Data): size=16384 data=....\n",
            LOC_CURL,
        ),
        # 503 on a fourth object.
        _rec(2.40, "INFO", "13", "ReadObject() << ReadObjectRangeRequest={bucket_name=bkt, object_name=c4/s-00003}"),
        _rec(
            2.41,
            "DEBUG",
            "13",
            ">> curl(Send Header): GET /storage/v1/b/bkt/o/c4%2Fs-00003?alt=media HTTP/1.1\r\n\n"
            "<< curl(Recv Header): HTTP/1.1 503 Service Unavailable\r\n",
            LOC_CURL,
        ),
        _rec(2.42, "INFO", "13", "ReadObject() >> status={UNAVAILABLE: backend error}"),
        _rec(2.50, "INFO", "13", "ListObjects() << ListObjectsRequest={bucket_name=bkt, prefix=c4/}"),
    ]
)

GRPC_TRACE = "".join(
    [
        _rec(
            5.00,
            "DEBUG",
            "21",
            'ReadObject() << bucket: "projects/_/buckets/bkt" object: "c4/s-00009" read_offset: -1048576',
            LOC_RPC,
        ),
        _rec(5.01, "DEBUG", "21", "ReadObject() >> not null", LOC_RPC),
        _rec(5.02, "DEBUG", "21", "Read(r1)() << (void)", LOC_RPC),
        _rec(5.03, "DEBUG", "21", 'Read(r1)() >> checksummed_data { content: "abc" }', LOC_RPC),
        _rec(5.04, "DEBUG", "21", "Read(r1)() >> OK", LOC_RPC),
        _rec(
            5.10,
            "DEBUG",
            "22",
            'ReadObject() << bucket: "projects/_/buckets/bkt" object: "c4/s-00010" read_offset: 4096 read_limit: 8192',
            LOC_RPC,
        ),
        _rec(5.11, "DEBUG", "22", "Read(r2)() << (void)", LOC_RPC),
        _rec(5.12, "DEBUG", "22", "Read(r2)() >> RESOURCE_EXHAUSTED: Quota exceeded", LOC_RPC),
        _rec(
            5.20,
            "DEBUG",
            "23",
            'ReadObject() << bucket: "projects/_/buckets/bkt" object: "c4/s-00011" read_offset: 64',
            LOC_RPC,
        ),
        _rec(5.21, "DEBUG", "23", "Read(r3)() << (void)", LOC_RPC),
        _rec(5.22, "DEBUG", "23", "Cancel(r3)() << (void)", LOC_RPC),
        _rec(5.30, "DEBUG", "24", 'ReadObject() << bucket: "projects/_/buckets/bkt" object: "c4/s-00012"', LOC_RPC),
        _rec(5.31, "DEBUG", "24", "Read(r4)() >> UNAVAILABLE: connection reset", LOC_RPC),
    ]
)


def _make_host_report(
    host_id: int,
    num_hosts: int = 2,
    hostname: str | None = None,
    digest: str | None = None,
    latencies: list[float] | None = None,
    per_sec: dict[str, int] | None = None,
    per_sec_startup: dict[str, int] | None = None,
    per_100ms: dict[str, int] | None = None,
    per_100ms_startup: dict[str, int] | None = None,
    peak_1s_qps: int | None = None,
    startup_peak_1s_qps: int | None = None,
    total_gets: int = 10,
    nic_rx: int = 1000,
    packages: dict[str, str] | None = None,
    overrides: dict[str, str] | None = None,
    order_config: dict | None = None,
) -> dict:
  """Builds a minimal synthetic `host_report` payload for unit tests."""
  lats = latencies if latencies is not None else [0.1, 0.2]
  p_sec = per_sec if per_sec is not None else {"0": 4, "1": 6}
  p_sec_s = per_sec_startup if per_sec_startup is not None else {"0": 4}
  meta = {
      "packages": packages or {"array-record": "0.8.6"},
      "maxtext_git_sha": "abc123",
      "hardware": "cpu",
      "devices_per_host": 1,
      "num_hosts": num_hosts,
      "hostname": hostname or f"vm-{host_id}",
      "maxtext_overrides": overrides or {"grain_prefetch_buffer_size": "500"},
      "env": {},
  }
  if order_config is not None:
    meta["order_config"] = order_config
  req_trace = {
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
  }
  if per_100ms is not None:
    req_trace["per_100ms_gets"] = per_100ms
  if per_100ms_startup is not None:
    req_trace["per_100ms_startup_gets"] = per_100ms_startup
  if peak_1s_qps is not None:
    req_trace["peak_1s_qps"] = peak_1s_qps
  if startup_peak_1s_qps is not None:
    req_trace["startup_peak_1s_qps"] = startup_peak_1s_qps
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
                      "metadata": meta,
                      "requests_client_trace": req_trace,
                  }
              },
          }
      ],
  }


class ClogParserTest(unittest.TestCase):

  def test_rest_raw_client_with_http_trace(self):
    res = gcs_trace.parse_clog_lines(REST_TRACE.splitlines(keepends=True), host=3, pid=99)
    media = [r for r in res.requests if r.is_media]
    self.assertEqual(len(media), 5)
    self.assertEqual(res.unmatched_http_requests, 0)
    self.assertEqual(res.http_requests_seen, 5)
    r0, r1, r2, r3, r4 = media
    self.assertEqual(
        (r0.object_name, r0.range_kind, r0.last_n, r0.status, r0.outcome), ("c4/s-00000", "last", 1048576, "206", "ok")
    )
    self.assertEqual(r0.bytes_received, 1048576)
    self.assertEqual(r0.content_length, 1048576)
    self.assertEqual((r1.range_kind, r1.start, r1.end, r1.status), ("range", 4096, 69632, "206"))
    self.assertEqual(r1.requested_bytes, 65536)
    self.assertEqual(r1.bytes_received, 65536)
    self.assertEqual((r2.range_kind, r2.start, r2.end, r2.status, r2.outcome), ("offset", 100, None, "429", "throttled"))
    # Retry is a separate measured request; it stopped early (16 KiB of 900000), so it counts as cancelled.
    self.assertEqual((r3.status, r3.outcome, r3.bytes_received), ("206", "cancelled", 16384))
    self.assertEqual((r4.range_kind, r4.status, r4.outcome), ("full", "503", "unavailable"))
    self.assertTrue(all(r.host == 3 and r.pid == 99 for r in res.requests))
    self.assertAlmostEqual(r0.ts, T0 + 0.10, places=6)
    meta = [r for r in res.requests if not r.is_media]
    self.assertEqual([(m.method, m.range_kind) for m in meta], [("ListObjects", "list")])
    self.assertEqual(sum(n for _, _, n in res.http_bytes_timeline), 1048576 + 65536 + 16384)

  def test_http_only_trace_defines_requests(self):
    lines = [
        l for l in REST_TRACE.splitlines(keepends=True) if "ReadObjectRangeRequest" not in l and "ListObjects" not in l
    ]
    res = gcs_trace.parse_clog_lines(lines)
    media = [r for r in res.requests if r.is_media]
    self.assertEqual(len(media), 5)
    self.assertEqual([r.source for r in media], ["http"] * 5)
    self.assertEqual([r.status for r in media], ["206", "206", "429", "206", "503"])
    self.assertEqual([r.range_kind for r in media], ["last", "range", "offset", "offset", "full"])
    self.assertEqual((media[1].start, media[1].end), (4096, 69632))

  def test_grpc_trace(self):
    res = gcs_trace.parse_clog_lines(GRPC_TRACE.splitlines(keepends=True), host=1)
    self.assertEqual(len(res.requests), 4)
    a, b, c, d = res.requests
    self.assertEqual((a.source, a.range_kind, a.last_n, a.outcome), ("grpc", "last", 1048576, "ok"))
    self.assertEqual(
        (b.range_kind, b.start, b.end, b.status, b.outcome), ("range", 4096, 12288, "RESOURCE_EXHAUSTED", "throttled")
    )
    self.assertEqual((c.range_kind, c.start, c.outcome), ("offset", 64, "cancelled"))
    self.assertEqual((d.range_kind, d.outcome), ("full", "unavailable"))
    self.assertEqual(a.bucket, "bkt")

  def test_grpc_lines_not_double_counted_with_raw_client(self):
    lines = (
        _rec(1.0, "INFO", "31", "ReadObject() << ReadObjectRangeRequest={bucket_name=bkt, object_name=o, read-last=100}")
        + _rec(
            1.0, "DEBUG", "31", 'ReadObject() << bucket: "projects/_/buckets/bkt" object: "o" read_offset: -100', LOC_RPC
        )
        + _rec(1.1, "DEBUG", "31", "Read(z)() >> RESOURCE_EXHAUSTED: slow down", LOC_RPC)
    )
    res = gcs_trace.parse_clog_lines(lines.splitlines(keepends=True))
    self.assertEqual(len(res.requests), 1)
    self.assertEqual(res.grpc_requests_seen, 1)
    self.assertEqual((res.requests[0].source, res.requests[0].outcome), ("raw-client", "throttled"))

  def test_pre_header_raw_failure_cleared_before_retry(self):
    # Pre-header failure (no curl Send Header) followed by a retry on the same thread for the same object.
    lines = (
        _rec(1.00, "INFO", "11", "ReadObject() << ReadObjectRangeRequest={bucket_name=bkt, object_name=c4/s-0}")
        + _rec(1.01, "INFO", "11", "ReadObject() >> status={UNAVAILABLE: DNS lookup failed}")
        + _rec(1.50, "INFO", "11", "ReadObject() << ReadObjectRangeRequest={bucket_name=bkt, object_name=c4/s-0}")
        + _rec(
            1.51,
            "DEBUG",
            "11",
            ">> curl(Send Header): GET /storage/v1/b/bkt/o/c4%2Fs-0?alt=media HTTP/1.1\r\n"
            "Range: bytes=0-4095\r\n\n"
            "<< curl(Recv Header): HTTP/1.1 206 Partial Content\r\n\n"
            "<< curl(Recv Header): Content-Length: 4096\r\n\n"
            "<< curl(Recv Data): size=4096 data=....\n",
            LOC_CURL,
        )
    )
    res = gcs_trace.parse_clog_lines(lines.splitlines(keepends=True))
    self.assertEqual(res.unmatched_http_requests, 0)
    self.assertEqual(len(res.requests), 2)
    r0, r1 = res.requests
    self.assertEqual(
        (r0.status, r0.outcome, r0.bytes_received, r0.content_length), ("UNAVAILABLE", "unavailable", 0, None)
    )
    self.assertEqual((r1.status, r1.outcome, r1.bytes_received, r1.content_length), ("206", "ok", 4096, 4096))

  def test_parse_trace_dir_tags_host_and_pid(self):
    with tempfile.TemporaryDirectory() as d:
      with open(os.path.join(d, "host2.pid1234.clog"), "w", encoding="utf-8") as f:
        f.write(REST_TRACE)
      with open(os.path.join(d, "host0.pid55.clog"), "w", encoding="utf-8") as f:
        f.write(GRPC_TRACE)
      with open(os.path.join(d, "unrelated.log"), "w", encoding="utf-8") as f:
        f.write(REST_TRACE)
      res = gcs_trace.parse_trace_dir(d)
    self.assertEqual(sum(1 for r in res.requests if r.is_media), 9)
    self.assertEqual({(r.host, r.pid) for r in res.requests}, {(2, 1234), (0, 55)})
    self.assertEqual([r.ts for r in res.requests], sorted(r.ts for r in res.requests))

  def test_streaming_parse_skips_flush_summaries_and_sums_body_flushes(self):
    lines = [
        _rec(0.10, "INFO", "11", "ReadObject() << ReadObjectRangeRequest={bucket_name=bkt, object_name=o, read-last=64}")
    ]
    lines.append(
        _rec(
            0.11,
            "DEBUG",
            "11",
            ">> curl(Send Header): GET /storage/v1/b/bkt/o/o?alt=media HTTP/1.1\r\nRange: bytes=-64\r\n\n"
            "<< curl(Recv Header): HTTP/1.1 206 Partial Content\r\n",
            LOC_CURL,
        )
    )
    for i in range(2000):
      t = 0.2 + i * 1e-4
      lines.append(
          _rec(t, "DEBUG", "11", "WriteCallback recv_count=1 (0 with no data), send_count=0 (0 with no data).", LOC_CURL)
      )
      lines.append(_rec(t, "DEBUG", "11", "WriteCallback << curl(Recv Data): size=8 data=........\n", LOC_CURL))
    text = "".join(lines).splitlines(keepends=True)
    res = gcs_trace.parse_clog_lines(iter(text), has_raw=gcs_trace.file_has_raw_client_lines(text))
    self.assertEqual(res.records, 2 + 4000)
    self.assertEqual(len(res.requests), 1)
    self.assertEqual((res.requests[0].status, res.requests[0].bytes_received), ("206", 16000))
    self.assertEqual(sum(n for _, _, n in res.http_bytes_timeline), 16000)
    self.assertLess(len(res.http_bytes_timeline), 2000)  # Aggregated into 10 ms buckets.

  def test_client_trace_env(self):
    env = gcs_trace.client_trace_env()
    self.assertEqual(env["GOOGLE_CLOUD_CPP_ENABLE_CLOG"], "yes")
    self.assertEqual(env["CLOUD_STORAGE_ENABLE_TRACING"], "raw-client,http,rpc,rpc-streams")
    self.assertEqual(env["GOOGLE_CLOUD_CPP_ENABLE_TRACING"], "rpc,rpc-streams")
    self.assertEqual(set(env), set(gcs_trace.CLIENT_TRACE_ENV_KEYS))
    self.assertEqual(gcs_trace.client_trace_env(http=False, grpc=False)["CLOUD_STORAGE_ENABLE_TRACING"], "raw-client")
    self.assertNotIn("GOOGLE_CLOUD_CPP_ENABLE_TRACING", gcs_trace.client_trace_env(grpc=False))


class SummaryTest(unittest.TestCase):

  def test_peak_window(self):
    self.assertEqual(gcs_trace.peak_window_count([]), 0)
    self.assertEqual(gcs_trace.peak_window_count([0.0, 0.5, 0.99, 1.0, 1.5, 3.0]), 3)  # Half-open [t, t + 1).
    self.assertEqual(gcs_trace.peak_window_count([0.0, 0.5, 0.99, 1.0, 1.4, 3.0]), 4)
    self.assertEqual(gcs_trace.peak_window_count([0.0, 1.0, 2.0]), 1)
    self.assertEqual(gcs_trace.peak_window_count([5.0] * 7 + [9.0]), 7)

  def test_phase_assignment_and_peaks(self):
    marks = {
        0: gcs_trace.PhaseMarks(0, T0, T0 + 1, T0 + 2, T0 + 3, T0 + 5, step_starts=[T0 + 3, T0 + 4]),
        1: gcs_trace.PhaseMarks(1, T0, T0 + 1.5, T0 + 2.5, T0 + 3.5, T0 + 5.5, step_starts=[T0 + 3.5, T0 + 4.5]),
    }

    def req(ts, host, outcome="ok", kind="range"):
      return gcs_trace.GcsRequest(ts=T0 + ts, host=host, object_name=f"o{host}", outcome=outcome, range_kind=kind)

    reqs = [req(0.1, 0, kind="last")] * 3 + [req(0.2, 1, kind="last")] * 4  # init: 7 GETs within 1s.
    reqs += [req(0.9, 1, kind="last")]  # Host 1 init.
    reqs += [req(1.05, 0)] * 2  # Host 0 is already in first_batch at t=1.05.
    reqs += [req(3.2, 0), req(4.2, 0, "throttled"), req(4.3, 0, "cancelled"), req(3.7, 1)]
    reqs += [gcs_trace.GcsRequest(ts=T0 + 0.05, host=0, method="ListObjects", range_kind="list")]
    s = gcs_trace.summarize_requests(reqs, marks)
    self.assertEqual(s["total_gets"], 14)
    self.assertEqual(s["total_metadata_requests"], 1)
    self.assertEqual(s["per_phase"]["init"]["gets"], 8)
    self.assertEqual(s["per_phase"]["first_batch"]["gets"], 2)
    self.assertEqual(s["per_phase"]["steady"]["gets"], 4)
    self.assertEqual(s["per_phase"]["init"]["peak_1s_qps"], 8)
    self.assertEqual(s["startup_peak_1s_qps"], 10)
    self.assertEqual(s["by_outcome"], {"cancelled": 1, "ok": 12, "throttled": 1})
    self.assertEqual(s["steady_gets_per_step"]["per_step_cluster"], [2, 2])
    self.assertEqual(s["per_host"]["1"]["by_phase"]["init"], 5)
    self.assertEqual(s["per_phase"]["init"]["wall_s"], 1.5)

  def test_no_marks(self):
    s = gcs_trace.summarize_requests([gcs_trace.GcsRequest(ts=T0)], {})
    self.assertEqual(s["total_gets"], 1)


class ProcTest(unittest.TestCase):

  NET_DEV_1 = """Inter-|   Receive                                                |  Transmit
 face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed
    lo: 1000      10    0    0    0     0          0         0     1000      10    0    0    0     0       0          0
  ens4: 5000000   4000    0    0    0     0          0         0   200000    1500    0    0    0     0       0          0
"""
  NET_DEV_2 = """Inter-|   Receive                                                |  Transmit
 face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed
    lo: 9000      90    0    0    0     0          0         0     9000      90    0    0    0     0       0          0
  ens4: 7500000   6000    0    0    0     0          0         0   260000    1900    0    0    0     0       0          0
"""

  def test_parse_and_delta(self):
    a = gcs_trace.parse_proc_net_dev(self.NET_DEV_1)
    b = gcs_trace.parse_proc_net_dev(self.NET_DEV_2)
    self.assertEqual(a["ens4"], {"rx_bytes": 5000000, "rx_packets": 4000, "tx_bytes": 200000, "tx_packets": 1500})
    d = gcs_trace.net_dev_delta(a, b)
    self.assertEqual(d["rx_bytes"], 2500000)
    self.assertEqual(d["tx_bytes"], 60000)
    self.assertNotIn("lo", d["per_interface"])
    self.assertEqual(gcs_trace.net_dev_delta(a, b, include_loopback=True)["rx_bytes"], 2508000)

  def test_live_proc(self):
    self.assertIn("lo", gcs_trace.read_net_dev())
    stats = gcs_trace.read_process_tree_stats()
    self.assertGreaterEqual(stats["processes"], 1)
    self.assertGreater(stats["rss_bytes"], 0)
    self.assertGreater(stats["open_fds"], 0)
    self.assertIn(os.getpid(), gcs_trace.process_tree_pids())


class DigestTest(unittest.TestCase):

  def _batches(self, seed):
    rng = np.random.default_rng(seed)
    return [
        {"inputs": rng.integers(0, 100, (2, 8), dtype=np.int32), "inputs_segmentation": np.ones((2, 8), np.int32)}
        for _ in range(4)
    ]

  def _digest(self, batches):
    d = gcs_trace.RecordOrderDigest()
    for b in batches:
      d.update(b)
    return d.hexdigest()

  def test_deterministic_and_order_sensitive(self):
    self.assertEqual(self._digest(self._batches(0)), self._digest(self._batches(0)))
    self.assertNotEqual(self._digest(self._batches(0)), self._digest(self._batches(1)))
    b = self._batches(0)
    self.assertNotEqual(self._digest(b), self._digest([b[1], b[0]] + b[2:]))
    # Key insertion order must not matter.
    self.assertEqual(self._digest([dict(reversed(list(x.items()))) for x in b]), self._digest(b))
    # dtype and shape are part of the digest.
    self.assertNotEqual(
        self._digest([{"inputs": np.zeros(4, np.int32)}]), self._digest([{"inputs": np.zeros(4, np.int64)}])
    )
    self.assertNotEqual(self._digest([{"inputs": np.zeros((2, 2))}]), self._digest([{"inputs": np.zeros(4)}]))


class EmulatorTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.root = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
    os.makedirs(os.path.join(self.root, "d"))
    self.payload = bytes(range(256)) * 400  # 102400 bytes.
    with open(os.path.join(self.root, "d", "obj-0"), "wb") as f:
      f.write(self.payload)

  def _get(self, endpoint, path, rng=None):
    req = urllib_request.Request(endpoint + path, headers={"Range": rng} if rng else {})
    try:
      with urllib_request.urlopen(req, timeout=10) as resp:
        return resp.status, resp.read()
    except urllib_error.HTTPError as e:
      return e.code, e.read()

  def test_ranges_list_and_path_traversal(self):
    srv = gcs_emulator.InstrumentedGCSServer(self.root, "bkt", host_index=4)
    ep = srv.start()
    try:
      self.assertEqual(gcs_emulator.emulator_env(ep)["CLOUD_STORAGE_EMULATOR_ENDPOINT"], ep)
      media = "/storage/v1/b/bkt/o/d%2Fobj-0?alt=media"
      self.assertEqual(self._get(ep, media, "bytes=-1000"), (206, self.payload[-1000:]))
      self.assertEqual(self._get(ep, media, "bytes=10-19"), (206, self.payload[10:20]))
      self.assertEqual(self._get(ep, media, "bytes=102000-"), (206, self.payload[102000:]))
      self.assertEqual(self._get(ep, media), (200, self.payload))
      code, body = self._get(ep, "/storage/v1/b/bkt/o?prefix=d/&matchGlob=d/obj-*")
      self.assertEqual(code, 200)
      self.assertIn(b'"name": "d/obj-0"', body)
      self.assertEqual(self._get(ep, "/storage/v1/b/bkt/o/d%2Fmissing?alt=media")[0], 404)
      with tempfile.NamedTemporaryFile(dir=os.path.dirname(self.root), delete=False) as outside:
        outside.write(b"secret")
        outside_name = os.path.basename(outside.name)
      self.addCleanup(os.unlink, os.path.join(os.path.dirname(self.root), outside_name))
      self.assertEqual(self._get(ep, f"/storage/v1/b/bkt/o/..%2F{outside_name}?alt=media")[0], 404)
    finally:
      srv.stop()
    reqs = srv.snapshot()
    media_reqs = [r for r in reqs if r.is_media]
    self.assertEqual([r.range_kind for r in media_reqs], ["last", "range", "offset", "full"])
    self.assertEqual([r.status for r in media_reqs], ["206", "206", "206", "200"])
    self.assertEqual([r.outcome for r in media_reqs], ["ok", "ok", "ok", "ok"])
    self.assertEqual([r.bytes_received for r in media_reqs], [1000, 10, 400, 102400])
    self.assertTrue(all(r.host == 4 and r.source == "emulator" for r in reqs))
    self.assertEqual(sum(1 for r in reqs if r.method == "ListObjects"), 1)


class BenchmarkQpsTest(unittest.TestCase):

  def test_expand_sweeps_single_factor_and_grid_with_pipe_delimiter(self):
    single_factor = qps_utils.expand_sweeps(
        set_items=["grain_train_files=gs://b/x-*"],
        sweep_items=["grain_prefetch_buffer_size=500,32", "grain_reader_options=a:1,b:2|a:3,b:4"],
        sweep_env_items=["ARRAY_RECORD_GCS_TRANSPORT=http,grpc"],
        sweep_mode="single_factor",
    )
    # 1 baseline + 1 extra value per axis across 3 axes = 4.
    self.assertEqual(len(single_factor), 4)
    self.assertEqual(single_factor[0].label, "baseline")
    self.assertEqual(single_factor[0].maxtext_overrides["grain_reader_options"], "a:1,b:2")
    self.assertEqual(single_factor[2].maxtext_overrides["grain_reader_options"], "a:3,b:4")
    self.assertEqual(single_factor[3].env, {"ARRAY_RECORD_GCS_TRANSPORT": "grpc"})

    grid = qps_utils.expand_sweeps(
        sweep_items=["grain_worker_count=0,2"],
        sweep_env_items=["ARRAY_RECORD_GCS_TRANSPORT=http,grpc"],
        sweep_mode="grid",
    )
    self.assertEqual(len(grid), 4)

  def test_merge_host_reports_and_validation(self):
    # Legacy JSONs (no per_100ms_gets) fall back to per_second_gets.
    h0 = _make_host_report(0, latencies=[0.1, 0.3], per_sec={"0": 3, "1": 5}, per_sec_startup={"0": 3}, nic_rx=500)
    h1 = _make_host_report(1, latencies=[0.2, 0.4], per_sec={"0": 7, "1": 2}, per_sec_startup={"0": 4}, nic_rx=700)
    merged = qps_utils.merge_host_reports([h1, h0])
    run = merged["runs"][0]
    req = run["requests"]["client_trace"]
    self.assertEqual(req["total_gets"], 20)
    self.assertEqual(req["peak_1s_qps"], 10)  # legacy fallback: second 0 = 3 + 7
    self.assertEqual(req["startup_peak_1s_qps"], 7)  # legacy fallback: second 0 = 3 + 4
    self.assertAlmostEqual(run["timing"]["step_p50_s"], 0.25)
    self.assertEqual(run["nic_rx_bytes"], 1200)  # distinct hostnames vm-0 + vm-1

    # Multi-host burst straddling a 1-second boundary (0.8s..1.2s) is captured via 100 ms rolling 10-bin peak.
    b0 = _make_host_report(
        0,
        per_sec={"0": 3, "1": 4},
        per_sec_startup={"0": 3, "1": 4},
        per_100ms={"8": 3, "11": 4},
        per_100ms_startup={"8": 3, "11": 4},
    )
    b1 = _make_host_report(
        1,
        per_sec={"0": 5, "1": 6},
        per_sec_startup={"0": 5, "1": 6},
        per_100ms={"9": 5, "12": 6},
        per_100ms_startup={"9": 5, "12": 6},
    )
    straddle = qps_utils.merge_host_reports([b0, b1])["runs"][0]["requests"]["client_trace"]
    self.assertEqual(straddle["peak_1s_qps"], 18)  # bins 8..12: 3 + 5 + 4 + 6 (vs. fixed 1-s max 10)
    self.assertEqual(straddle["startup_peak_1s_qps"], 18)

    # Single-host merge preserves the exact per-host sliding-window peak.
    single = qps_utils.merge_host_reports(
        [
            _make_host_report(
                0,
                num_hosts=1,
                per_sec={"0": 5, "1": 8},
                per_100ms={"0": 5, "10": 8},
                peak_1s_qps=13,
                startup_peak_1s_qps=9,
            )
        ]
    )["runs"][0]["requests"]["client_trace"]
    self.assertEqual((single["peak_1s_qps"], single["startup_peak_1s_qps"]), (13, 9))

    same_vm = qps_utils.merge_host_reports(
        [_make_host_report(0, hostname="shared", nic_rx=500), _make_host_report(1, hostname="shared", nic_rx=700)]
    )
    self.assertEqual(same_vm["runs"][0]["nic_rx_bytes"], 700)

    with self.assertRaisesRegex(ValueError, "Expected distinct host_ids"):
      qps_utils.merge_host_reports([h0])  # missing host 1
    with self.assertRaisesRegex(ValueError, "Expected distinct host_ids"):
      qps_utils.merge_host_reports([h0, _make_host_report(0)])  # duplicate host 0
    with self.assertRaisesRegex(ValueError, "do not match host 0"):
      qps_utils.merge_host_reports([h0, _make_host_report(1, packages={"array-record": "0.10.0"})])

    # Identical errors across hosts are deduplicated on merge.
    err_merged = qps_utils.merge_host_reports(
        [
            {"schema_version": 1, "kind": "host_report", "host_id": 0, "runs": [{"label": "b", "error": "boom"}]},
            {"schema_version": 1, "kind": "host_report", "host_id": 1, "runs": [{"label": "b", "error": "boom"}]},
        ]
    )
    self.assertEqual(err_merged["runs"][0]["error"], "boom")

  def test_compare_reports_diff_delta_and_parity(self):
    with tempfile.TemporaryDirectory() as td:
      base_p = os.path.join(td, "base.json")
      match_p = os.path.join(td, "match.json")
      mismatch_p = os.path.join(td, "mismatch.json")
      diff_key_p = os.path.join(td, "diff_key.json")
      diff_extra_key_p = os.path.join(td, "diff_extra_key.json")
      diff_yaml_default_p = os.path.join(td, "diff_yaml_default.json")
      base_oc = {
          "grain_worker_count": 0,
          "enable_data_shuffling": True,
          "grain_shuffle_buffer_size": 100,
          "mesh_shape": [1, 4],
      }
      for path, gets, pkgs, ov, oc, d0 in [
          (base_p, 100, {"array-record": "0.8.6"}, {"grain_worker_count": "0"}, base_oc, "a" * 64),
          (match_p, 50, {"array-record": "0.10.0"}, {"grain_worker_count": "0"}, dict(base_oc), "a" * 64),
          (mismatch_p, 50, {"array-record": "0.10.0"}, {"grain_worker_count": "0"}, dict(base_oc), "b" * 64),
          (
              diff_key_p,
              50,
              {"array-record": "0.10.0"},
              {"grain_worker_count": "2"},
              {**base_oc, "grain_worker_count": 2},
              "c" * 64,
          ),
          # Order-affecting key outside the original 9 (enable_data_shuffling) -> N/A, not MISMATCH.
          (
              diff_extra_key_p,
              50,
              {"array-record": "0.10.0"},
              {"grain_worker_count": "0", "enable_data_shuffling": "False"},
              {**base_oc, "enable_data_shuffling": False},
              "d" * 64,
          ),
          # Same explicit overrides, but a YAML default changed across commits -> N/A, not MISMATCH.
          (
              diff_yaml_default_p,
              50,
              {"array-record": "0.10.0"},
              {"grain_worker_count": "0"},
              {**base_oc, "grain_shuffle_buffer_size": 200},
              "e" * 64,
          ),
      ]:
        rep = qps_utils.merge_host_reports(
            [_make_host_report(0, num_hosts=1, total_gets=gets, packages=pkgs, overrides=ov, order_config=oc, digest=d0)]
        )
        with open(path, "w", encoding="utf-8") as f:
          json.dump(rep, f)

      runs, md = qps_utils.compare_reports(
          [base_p, match_p, mismatch_p, diff_key_p, diff_extra_key_p, diff_yaml_default_p]
      )
      self.assertEqual(
          [r["parity_vs_baseline"]["status"] for r in runs], ["BASELINE", "MATCH", "MISMATCH", "N/A", "N/A", "N/A"]
      )
      self.assertIn("`packages.array-record`", md)
      self.assertIn("-50.0%", md)
      self.assertEqual(benchmark_qps.main(["benchmark_qps", "compare", base_p, match_p, "--fail_on_parity_mismatch"]), 0)
      self.assertEqual(
          benchmark_qps.main(["benchmark_qps", "compare", base_p, diff_yaml_default_p, "--fail_on_parity_mismatch"]), 0
      )
      self.assertEqual(
          benchmark_qps.main(["benchmark_qps", "compare", base_p, mismatch_p, "--fail_on_parity_mismatch"]), 1
      )

      # Legacy fallback without order_config still covers keys outside the original 9.
      k_a = qps_utils.compute_parity_key(1, 4, 1, 2, {"enable_data_shuffling": "True"})
      k_b = qps_utils.compute_parity_key(1, 4, 1, 2, {"enable_data_shuffling": "False"})
      self.assertNotEqual(k_a, k_b)

      # _extract_order_config normalizes enums/tuples/worktree tokenizer paths and handles missing fields.
      class _TokType(enum.Enum):
        SP = "sentencepiece"

      wt_a = os.path.join(td, "wt_a", "assets")
      wt_b = os.path.join(td, "wt_b", "assets")
      for root in (wt_a, wt_b):
        os.makedirs(os.path.join(root, "tokenizers"))
        with open(os.path.join(root, "tokenizers", "tokenizer.default"), "w", encoding="utf-8") as f:
          f.write("")
      mesh = types.SimpleNamespace(devices=np.empty((1, 4)))
      cfg_a = types.SimpleNamespace(
          grain_worker_count=2,
          data_sharding=(("data",),),
          tokenizer_type=_TokType.SP,
          tokenizer_path=os.path.join(wt_a, "tokenizers", "tokenizer.default"),
      )
      cfg_b = types.SimpleNamespace(
          grain_worker_count=2,
          data_sharding=[["data"]],
          tokenizer_type="sentencepiece",
          tokenizer_path=os.path.join(wt_b, "tokenizers", "tokenizer.default"),
      )
      oc_a = host_worker._extract_order_config(cfg_a, mesh, assets_roots=(wt_a,))  # pylint: disable=protected-access
      oc_b = host_worker._extract_order_config(cfg_b, mesh, assets_roots=(wt_b,))  # pylint: disable=protected-access
      self.assertEqual(oc_a, oc_b)
      self.assertEqual(oc_a["mesh_shape"], [1, 4])
      self.assertEqual(oc_a["tokenizer_path"], "<maxtext_assets>/tokenizers/tokenizer.default")
      self.assertIsNone(oc_a["grain_use_elastic_iterator"])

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
    self.assertEqual(summary["per_100ms_gets"], {"2": 1, "9": 1, "24": 1})
    self.assertEqual(summary["per_100ms_startup_gets"], {"2": 1, "9": 1})

  def test_worker_env_sitecustomize_and_maxtext_src(self):
    with tempfile.TemporaryDirectory() as td:
      fake_src = os.path.join(td, "custom_src")
      os.makedirs(os.path.join(fake_src, "maxtext", "configs"))
      with open(os.path.join(fake_src, "maxtext", "__init__.py"), "w", encoding="utf-8") as f:
        f.write("MARKER = 'custom'\n")
      resolved_src, resolved_cfg = qps_utils.resolve_maxtext_paths(fake_src, "")
      self.assertEqual(resolved_src, fake_src)
      self.assertEqual(resolved_cfg, os.path.join(fake_src, "maxtext", "configs", "base.yml"))

      with self.assertRaisesRegex(ValueError, "does not contain a 'maxtext/' package"):
        qps_utils.resolve_maxtext_paths(td, "")  # missing maxtext/ subdir

      site_dir = os.path.join(td, "site")
      trace_dir = os.path.join(td, "traces")
      os.makedirs(trace_dir)
      qps_utils.write_sitecustomize(site_dir)

      cpu_env = qps_utils.build_worker_env(
          hardware="cpu",
          devices_per_host=4,
          host_id=2,
          traced=True,
          trace_dir=trace_dir,
          sitecustomize_dir=site_dir,
          maxtext_src=fake_src,
          user_env={"ARRAY_RECORD_GCS_TRANSPORT": "grpc"},
          base_env={"XLA_FLAGS": "--xla_dump_to=/tmp/x --xla_force_host_platform_device_count=1"},
      )
      self.assertEqual(cpu_env["JAX_PLATFORMS"], "cpu")
      self.assertIn("--xla_dump_to=/tmp/x", cpu_env["XLA_FLAGS"])
      self.assertIn("--xla_force_host_platform_device_count=4", cpu_env["XLA_FLAGS"])
      self.assertNotIn("device_count=1", cpu_env["XLA_FLAGS"])

      tpu_env = qps_utils.build_worker_env(
          hardware="tpu", devices_per_host=None, host_id=None, traced=False, base_env={"JAX_PLATFORMS": "cpu"}
      )
      self.assertNotIn("JAX_PLATFORMS", tpu_env)
      host_worker.validate_devices_per_host("tpu", None, 4)
      host_worker.validate_devices_per_host("tpu", 4, 4)
      with self.assertRaisesRegex(ValueError, "--devices_per_host=8 does not match"):
        host_worker.validate_devices_per_host("tpu", 8, 4)

      probe = subprocess.check_output(
          [
              sys.executable,
              "-c",
              "import os, maxtext; from absl import flags; "
              "os.write(2, b'stderr-probe\\n'); "
              "print(maxtext.__file__, os.environ.get('ARRAY_RECORD_GCS_TRANSPORT'), flags.FLAGS.is_parsed())",
          ],
          env=cpu_env,
          text=True,
      ).strip()
      self.assertIn(os.path.join(fake_src, "maxtext", "__init__.py"), probe)
      self.assertTrue(probe.endswith("grpc True"))
      clog_files = [f for f in os.listdir(trace_dir) if f.startswith("host2.pid") and f.endswith(".clog")]
      self.assertEqual(len(clog_files), 1)
      with open(os.path.join(trace_dir, clog_files[0]), "r", encoding="utf-8") as f:
        self.assertIn("stderr-probe", f.read())

  def test_cli_subcommands_parse_and_help_exits_zero(self):
    parser = benchmark_qps.create_parser()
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

  def test_multivm_partial_failure_preserves_host_id_and_keep_traces(self):
    parser = benchmark_qps.create_parser()
    # Multi-VM TPU auto-discovery (no --host_id / JAX_PROCESS_ID) with --backend=gcs and no --set grain_train_files.
    args = parser.parse_args(
        [
            "run",
            "--backend=gcs",
            "--hardware=tpu",
            "--measure_mode=timing",
            "--sweep=grain_worker_count=0,2,4",
        ]
    )

    def _fake_pass(point, pass_name, *_args, **_kwargs):
      if point.maxtext_overrides["grain_worker_count"] == "2":
        raise RuntimeError("worker failed on count=2")
      return [{"host_id": 3, "pass_name": pass_name}]

    with (
        mock.patch.dict(os.environ, {}, clear=False),
        mock.patch.object(benchmark_qps, "_run_single_pass", side_effect=_fake_pass),
        mock.patch("sys.stdout", new=io.StringIO()),
    ):
      os.environ.pop("JAX_PROCESS_ID", None)
      report = benchmark_qps.run_benchmark(args)
    self.assertEqual(report["kind"], "host_report")
    self.assertEqual(report["host_id"], 3)
    self.assertEqual(len(report["runs"]), 3)
    self.assertIn("passes", report["runs"][0])
    self.assertIn("worker failed on count=2", report["runs"][1]["error"])
    self.assertIn("passes", report["runs"][2])

    # All points fail: fall back to JAX_PROCESS_ID when set, else 0.
    with (
        mock.patch.dict(os.environ, {"JAX_PROCESS_ID": "5"}, clear=False),
        mock.patch.object(benchmark_qps, "_run_single_pass", side_effect=RuntimeError("all failed")),
        mock.patch("sys.stdout", new=io.StringIO()),
    ):
      fail_env_rep = benchmark_qps.run_benchmark(args)
    self.assertEqual(fail_env_rep["host_id"], 5)
    self.assertEqual(len(fail_env_rep["runs"]), 3)

    with (
        mock.patch.dict(os.environ, {}, clear=False),
        mock.patch.object(benchmark_qps, "_run_single_pass", side_effect=RuntimeError("all failed")),
        mock.patch("sys.stdout", new=io.StringIO()),
    ):
      os.environ.pop("JAX_PROCESS_ID", None)
      fail_zero_rep = benchmark_qps.run_benchmark(args)
    self.assertEqual(fail_zero_rep["host_id"], 0)

    # --trace_dir prints and records the retained trace directory path.
    with tempfile.TemporaryDirectory() as td:
      trace_args = parser.parse_args(
          [
              "run",
              "--backend=gcs",
              "--hardware=tpu",
              "--host_id=1",
              "--measure_mode=trace",
              f"--trace_dir={td}",
          ]
      )
      buf = io.StringIO()
      with (
          mock.patch.object(benchmark_qps, "_spawn_and_collect", return_value=[{"host_id": 1}]),
          mock.patch("sys.stdout", new=buf),
      ):
        trace_rep = benchmark_qps.run_benchmark(trace_args)
      kept_dir = trace_rep["runs"][0]["trace_dir"]
      self.assertTrue(os.path.isdir(kept_dir))
      self.assertEqual(trace_rep["runs"][0]["passes"]["trace"]["trace_dir"], kept_dir)
      self.assertIn(os.path.dirname(kept_dir), buf.getvalue())

  def test_spawn_and_collect_fail_fast_and_log_tail(self):
    stub_sh = (
        "#!/bin/sh\n"
        'for a in "$@"; do\n'
        '  case "$a" in --spec_file=*) sf="${a#--spec_file=}" ;; esac\n'
        "done\n"
        'if grep -q \'"fail"\' "$sf"; then\n'
        '  i=0; while [ "$i" -lt 80 ]; do echo "line-$i"; i=$((i+1)); done\n'
        "  exit 2\n"
        "fi\n"
        'echo "before-timeout-marker"\n'
        "exec sleep 60\n"
    )
    with tempfile.TemporaryDirectory() as td:
      stub_exe = os.path.join(td, "stub_worker.sh")
      with open(stub_exe, "w", encoding="utf-8") as f:
        f.write(stub_sh)
      os.chmod(stub_exe, 0o755)
      env = dict(os.environ)

      # Fail-fast: worker 0 exits non-zero while worker 1 sleeps; must abort far before timeout_s=30.
      t0 = time.monotonic()
      with self.assertRaisesRegex(RuntimeError, "killed after peer worker 0 failed") as ctx:
        benchmark_qps._spawn_and_collect(  # pylint: disable=protected-access
            [
                {"mode": "fail", "result_file": os.path.join(td, "r0.json")},
                {"mode": "sleep", "result_file": os.path.join(td, "r1.json")},
            ],
            [env, env],
            stub_exe,
            timeout_s=30.0,
        )
      self.assertLess(time.monotonic() - t0, 5.0)
      err = str(ctx.exception)
      self.assertIn("worker 0: exited with code 2", err)
      self.assertIn("truncated 30 earlier lines", err)
      self.assertIn("line-79", err)
      self.assertNotIn("line-0\n", err)

      # Timeout includes the tail of the worker log.
      with self.assertRaisesRegex(RuntimeError, "timed out after 0.4s") as ctx:
        benchmark_qps._spawn_and_collect(  # pylint: disable=protected-access
            [{"mode": "sleep", "result_file": os.path.join(td, "r_to.json")}],
            [env],
            stub_exe,
            timeout_s=0.4,
        )
      self.assertIn("before-timeout-marker", str(ctx.exception))

  def test_build_pyconfig_argv_custom_yaml_and_reserved_overrides(self):
    with tempfile.TemporaryDirectory() as td:
      base_yml = os.path.join(td, "base.yml")
      parent_yml = os.path.join(td, "parent.yml")
      child_yml = os.path.join(td, "child.yml")
      no_tok_yml = os.path.join(td, "no_tok.yml")
      with open(base_yml, "w", encoding="utf-8") as f:
        f.write("dataset_type: synthetic\nper_device_batch_size: 12.0\n")
      with open(parent_yml, "w", encoding="utf-8") as f:
        f.write(
            'base_config: "base.yml"\n'
            "dataset_type: hf\n"
            "per_device_batch_size: 2.0\n"
            'tokenizer_path: "/custom/hf-tok"\n'
        )
      with open(child_yml, "w", encoding="utf-8") as f:
        f.write('base_config: "parent.yml"\neval_interval: 5\n')
      with open(no_tok_yml, "w", encoding="utf-8") as f:
        f.write('base_config: "base.yml"\ntokenize_train_data: false\n')

      # Default base.yml gets all fallback defaults + default tokenizer.
      base_argv, _ = host_worker._build_pyconfig_argv(  # pylint: disable=protected-access
          {"hardware": "cpu", "maxtext_config": base_yml, "maxtext_overrides": {}},
          td,
          default_tokenizer_fn=lambda: "/default/tok",
      )
      self.assertIn("dataset_type=grain", base_argv)
      self.assertIn("per_device_batch_size=4", base_argv)
      self.assertIn("tokenizer_path=/default/tok", base_argv)

      # Custom YAML chain (excluding base.yml) is preserved without clobbering.
      child_argv, _ = host_worker._build_pyconfig_argv(  # pylint: disable=protected-access
          {"hardware": "cpu", "maxtext_config": child_yml, "maxtext_overrides": {}},
          td,
          default_tokenizer_fn=lambda: "/default/tok",
      )
      self.assertFalse(any(a.startswith("dataset_type=") for a in child_argv))
      self.assertFalse(any(a.startswith("per_device_batch_size=") for a in child_argv))
      self.assertFalse(any(a.startswith("eval_interval=") for a in child_argv))
      self.assertFalse(any(a.startswith("tokenizer_path=") for a in child_argv))
      self.assertIn("run_name=qps_bench", child_argv)

      # tokenize_train_data=false in YAML or false/0/no/off via CLI skips default tokenizer; CLI true overrides YAML.
      no_tok_argv, _ = host_worker._build_pyconfig_argv(  # pylint: disable=protected-access
          {"hardware": "cpu", "maxtext_config": no_tok_yml, "maxtext_overrides": {}},
          td,
          default_tokenizer_fn=lambda: "/default/tok",
      )
      self.assertFalse(any(a.startswith("tokenizer_path=") for a in no_tok_argv))
      for falsy in ("false", "0", "no", "OFF"):
        argv_f, _ = host_worker._build_pyconfig_argv(  # pylint: disable=protected-access
            {"hardware": "cpu", "maxtext_config": base_yml, "maxtext_overrides": {"tokenize_train_data": falsy}},
            td,
            default_tokenizer_fn=lambda: "/default/tok",
        )
        self.assertFalse(any(a.startswith("tokenizer_path=") for a in argv_f), msg=falsy)
      override_true_argv, _ = host_worker._build_pyconfig_argv(  # pylint: disable=protected-access
          {"hardware": "cpu", "maxtext_config": no_tok_yml, "maxtext_overrides": {"tokenize_train_data": "true"}},
          td,
          default_tokenizer_fn=lambda: "/default/tok",
      )
      self.assertIn("tokenizer_path=/default/tok", override_true_argv)

      # Reserved overrides are rejected cleanly with ValueError.
      with self.assertRaisesRegex(ValueError, "use --hardware instead"):
        host_worker._build_pyconfig_argv(  # pylint: disable=protected-access
            {"hardware": "cpu", "maxtext_config": base_yml, "maxtext_overrides": {"hardware": "tpu"}}, td
        )
      with self.assertRaisesRegex(ValueError, "owns jax.distributed initialization"):
        host_worker._build_pyconfig_argv(  # pylint: disable=protected-access
            {
                "hardware": "cpu",
                "maxtext_config": base_yml,
                "maxtext_overrides": {"skip_jax_distributed_system": "False"},
            },
            td,
        )
      bad_args = benchmark_qps.create_parser().parse_args(["run", "--set=hardware=tpu"])
      with self.assertRaisesRegex(ValueError, "use --hardware instead"):
        benchmark_qps.run_benchmark(bad_args)

  def test_build_mesh_allow_split_and_unsupported_options(self):
    devices = [object()] * 4
    fake_jax = types.SimpleNamespace(
        devices=lambda: devices,
        sharding=types.SimpleNamespace(Mesh=lambda dev_mesh, axes: (dev_mesh, axes)),
    )

    def _cfg(**kw):
      base = {
          "num_slices": 1,
          "ici_parallelism": [1, -1],
          "dcn_parallelism": [1, -1],
          "mesh_axes": ["data", "fsdp"],
          "allow_split_physical_axes": False,
          "custom_mesh": "",
          "mesh_ring_axis": "",
          "optimize_mesh_for_tpu_v6e": False,
          "use_lineage": False,
          "subslice_shape": "",
      }
      base.update(kw)
      return types.SimpleNamespace(**base)

    with (
        mock.patch("jax.experimental.mesh_utils.create_device_mesh", return_value="single") as mock_single,
        mock.patch("jax.experimental.mesh_utils.create_hybrid_device_mesh", return_value="hybrid") as mock_hybrid,
        mock.patch("maxtext.utils.max_utils.fill_unspecified_mesh_axes", side_effect=lambda p, _n, _k: p),
    ):
      host_worker._build_mesh(_cfg(allow_split_physical_axes=False), fake_jax)  # pylint: disable=protected-access
      mock_single.assert_called_once_with([1, -1], devices)

      mock_single.reset_mock()
      host_worker._build_mesh(_cfg(allow_split_physical_axes=True), fake_jax)  # pylint: disable=protected-access
      mock_single.assert_called_once_with([1, -1], devices, contiguous_submeshes=False, allow_split_physical_axes=True)

      host_worker._build_mesh(_cfg(num_slices=2, allow_split_physical_axes=True), fake_jax)  # pylint: disable=protected-access
      mock_hybrid.assert_called_once_with([1, -1], [1, -1], devices, allow_split_physical_axes=True)

      for field, val in [
          ("custom_mesh", "2x4"),
          ("mesh_ring_axis", "fsdp"),
          ("optimize_mesh_for_tpu_v6e", True),
          ("use_lineage", True),
          ("subslice_shape", "2,2,1"),
      ]:
        with self.assertRaisesRegex(ValueError, f"does not support mesh option.*{field}"):
          host_worker._build_mesh(_cfg(**{field: val}), fake_jax)  # pylint: disable=protected-access


if __name__ == "__main__":
  unittest.main()
