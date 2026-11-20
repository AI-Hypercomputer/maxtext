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

"""CLI and orchestrator for the MaxText input-pipeline GCS QPS benchmark.

Executes MaxText's real `pyconfig.initialize` -> `create_device_mesh` ->
`create_data_iterator` path across one or more isolated host subprocesses
(`host_worker.py`). Supports three subcommands (`README.md` has full examples):

- `run`: executes a single config or a `single_factor`/`grid` sweep on CPU (local
  multi-host Gloo or multi-VM distributed), TPU, or GPU.
- `merge`: combines per-host JSON files from a multi-host run into one cluster
  report (computing approx. (100 ms resolution) barrier-relative peak 1-second
  QPS without copying raw logs).
- `compare`: compares a baseline JSON against one or more candidate JSONs,
  printing version/config diffs, `% change vs. baseline`, and SHA-256
  batch-order parity.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

from benchmarks.input_pipeline import benchmark_qps_utils as qps_utils
from benchmarks.input_pipeline import gcs_emulator
from benchmarks.input_pipeline import gcs_trace
from benchmarks.input_pipeline import generate_synthetic_arrayrecords


def _passes_for(args: argparse.Namespace, *, emulator_client_trace: bool = False) -> tuple[str, ...]:
  client_tracing = args.backend == "gcs" or (args.backend == "emulator" and emulator_client_trace)
  if not client_tracing:
    return ("measure",)
  return {"paired": ("timing", "trace"), "timing": ("timing",), "trace": ("trace",)}[args.measure_mode]


def _tail_log(path: str, max_lines: int = 50) -> str:
  """Returns up to the last `max_lines` of `path`, noting omitted earlier lines."""
  if not os.path.exists(path):
    return ""
  total = 0
  tail: collections.deque[str] = collections.deque(maxlen=max_lines)
  with open(path, "r", encoding="utf-8", errors="replace") as lf:
    for line in lf:
      total += 1
      tail.append(line)
  body = "".join(tail).rstrip()
  if total > max_lines:
    return f"... (truncated {total - max_lines} earlier lines; showing last {max_lines})\n{body}"
  return body


def _configured_host_id(args: argparse.Namespace) -> int | None:
  if args.host_id is not None:
    return int(args.host_id)
  env_hi = os.environ.get("JAX_PROCESS_ID")
  return int(env_hi) if env_hi else None


def _spawn_and_collect(
    specs: Sequence[dict[str, Any]],
    envs: Sequence[dict[str, str]],
    python_exe: str,
    timeout_s: float,
) -> list[dict[str, Any]]:
  """Launches `host_worker.py` subprocesses, waits with timeout, and returns their JSON results."""
  temp_files: list[str] = []
  log_paths: list[str] = []
  procs: list[subprocess.Popen[Any]] = []
  try:
    for spec, env in zip(specs, envs):
      with tempfile.NamedTemporaryFile("w", suffix=".json", prefix="qps_spec_", delete=False, encoding="utf-8") as f:
        json.dump(spec, f)
        spec_path = f.name
        temp_files.append(spec_path)
      # Redirect stdout/stderr to a file rather than a pipe so verbose logs
      # cannot fill OS pipe buffers and orphaned Grain workers cannot hang wait.
      with tempfile.NamedTemporaryFile("w", suffix=".log", prefix="qps_worker_", delete=False, encoding="utf-8") as lf:
        log_path = lf.name
        temp_files.append(log_path)
        log_paths.append(log_path)
        procs.append(
            subprocess.Popen(  # pylint: disable=consider-using-with
                [python_exe, "-m", "benchmarks.input_pipeline.host_worker", f"--spec_file={spec_path}"],
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )

    deadline = time.time() + timeout_s
    done: set[int] = set()
    failed_worker: int | None = None
    while len(done) < len(procs) and time.time() < deadline:
      for i, p in enumerate(procs):
        if i in done:
          continue
        rc = p.poll()
        if rc is not None:
          qps_utils.kill_process_group(p.pid, proc=p)
          done.add(i)
          if rc != 0 and failed_worker is None:
            failed_worker = i
      if failed_worker is not None:
        break
      if len(done) < len(procs):
        time.sleep(0.1)

    unfinished = [i for i in range(len(procs)) if i not in done]
    for i in unfinished:
      qps_utils.kill_process_group(procs[i].pid, proc=procs[i])
      try:
        procs[i].wait(timeout=10)
      except subprocess.TimeoutExpired:
        pass

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    for i, (spec, p) in enumerate(zip(specs, procs)):
      if i in unfinished:
        if failed_worker is not None:
          errors.append(f"worker {i}: killed after peer worker {failed_worker} failed")
        else:
          tail = _tail_log(log_paths[i])
          msg = f"worker {i}: timed out after {timeout_s}s"
          errors.append(f"{msg}\n{tail}" if tail else msg)
        continue
      res_file = spec["result_file"]
      if os.path.exists(res_file):
        with open(res_file, "r", encoding="utf-8") as f:
          data = json.load(f)
        if "error" in data:
          errors.append(data["error"])
        elif p.returncode != 0:
          tail = _tail_log(log_paths[i])
          msg = f"worker {i}: exited with code {p.returncode}"
          errors.append(f"{msg}\n{tail}" if tail else msg)
        else:
          results.append(data)
      else:
        tail = _tail_log(log_paths[i])
        msg = f"worker {i}: exited with code {p.returncode} without writing result"
        errors.append(f"{msg}\n{tail}" if tail else msg)
    if errors:
      raise RuntimeError("Host worker failure(s):\n" + "\n".join(errors))
    return results
  finally:
    for p in procs:
      qps_utils.kill_process_group(p.pid, proc=p)
    for path in temp_files:
      try:
        os.unlink(path)
      except OSError:
        pass


def _is_local_cpu_mode(args: argparse.Namespace) -> bool:
  return (
      args.hardware == "cpu"
      and not (args.coordinator_address or os.environ.get("JAX_COORDINATOR_ADDRESS"))
      and args.host_id is None
      and os.environ.get("JAX_PROCESS_ID") is None
  )


def _run_single_pass(
    point: qps_utils.SweepPoint,
    pass_name: str,
    args: argparse.Namespace,
    *,
    local_mode: bool,
    maxtext_src: str,
    maxtext_config: str,
    emulator_root: str,
    python_exe: str,
) -> list[dict[str, Any]]:
  """Runs one pass (`timing`, `trace`, or `measure`) for a single sweep point."""
  traced = pass_name == "trace"
  measure_qps = pass_name != "timing"
  keep_traces = bool(args.trace_dir)
  scratch = tempfile.mkdtemp(prefix="qps_pass_")
  trace_base = ""
  try:
    if traced:
      if keep_traces:
        os.makedirs(args.trace_dir, exist_ok=True)
      trace_base = tempfile.mkdtemp(prefix="qps_trace_", dir=args.trace_dir or None)
      if keep_traces:
        print(f"    keeping traces for {point.label} in {trace_base}", flush=True)
    site_dir = os.path.join(scratch, "site")
    qps_utils.write_sitecustomize(site_dir)

    if local_mode:
      num_hosts: int | None = int(args.num_hosts or 1)
      coord = qps_utils.free_local_address() if num_hosts > 1 else ""
      ranks: list[int | None] = list(range(num_hosts))
    else:
      coord = args.coordinator_address or os.environ.get("JAX_COORDINATOR_ADDRESS") or ""
      env_nh = os.environ.get("JAX_NUM_PROCESSES")
      num_hosts = args.num_hosts if args.num_hosts is not None else (int(env_nh) if env_nh else None)
      ranks = [_configured_host_id(args)]

    servers: list[gcs_emulator.InstrumentedGCSServer] = []
    try:
      if args.backend == "emulator":
        for r in ranks:
          srv = gcs_emulator.InstrumentedGCSServer(emulator_root, qps_utils.EMULATOR_BUCKET, host_index=int(r or 0))
          srv.start()
          servers.append(srv)

      specs, envs = [], []
      for idx, r in enumerate(ranks):
        h_trace = os.path.join(trace_base, f"host_{idx}") if trace_base else ""
        if h_trace:
          os.makedirs(h_trace, exist_ok=True)
        specs.append(
            {
                "hardware": args.hardware,
                "devices_per_host": args.devices_per_host if args.hardware != "cpu" else (args.devices_per_host or 1),
                "num_hosts": num_hosts,
                "host_id": r,
                "coordinator_address": coord,
                "maxtext_config": maxtext_config,
                "maxtext_overrides": point.maxtext_overrides,
                "env": point.env,
                "warmup_steps": args.warmup_steps,
                "steps": args.steps,
                "target_step_time_s": args.target_step_time_s,
                "traced": traced,
                "trace_dir": h_trace,
                "result_file": os.path.join(scratch, f"result_{idx}.json"),
            }
        )
        envs.append(
            qps_utils.build_worker_env(
                hardware=args.hardware,
                devices_per_host=args.devices_per_host,
                host_id=r,
                traced=traced,
                trace_dir=h_trace,
                sitecustomize_dir=site_dir,
                maxtext_src=maxtext_src,
                emulator_endpoint=servers[idx].endpoint if servers else "",
                user_env=point.env,
            )
        )

      host_results = _spawn_and_collect(specs, envs, python_exe, args.host_timeout_s)
    finally:
      for srv in servers:
        srv.stop()

    if trace_base and keep_traces:
      for spec, res in zip(specs, host_results):
        res["trace_dir"] = spec["trace_dir"]
    if servers and measure_qps:
      for srv, res in zip(servers, host_results):
        hid = int(res["host_id"])
        reqs = srv.snapshot()
        for req in reqs:
          req.host = hid
        marks = {hid: gcs_trace.PhaseMarks(host=hid, **res["marks"])}
        res["requests_emulator"] = gcs_trace.summarize_requests(
            reqs, marks, origin_ts_by_host={hid: float(res["origin_ts"])}
        )
    return host_results
  finally:
    shutil.rmtree(scratch, ignore_errors=True)
    if trace_base and not keep_traces:
      shutil.rmtree(trace_base, ignore_errors=True)


def run_benchmark(args: argparse.Namespace, *, emulator_client_trace: bool = False) -> dict[str, Any]:
  """Runs the configured benchmark sweep (local CPU or distributed host) and returns the report."""
  maxtext_src, maxtext_config = qps_utils.resolve_maxtext_paths(args.maxtext_src, args.maxtext_config)
  points = qps_utils.expand_sweeps(
      set_items=args.set,
      sweep_items=args.sweep,
      env_items=args.env,
      sweep_env_items=args.sweep_env,
      sweep_mode=args.sweep_mode,
  )
  for point in points:
    qps_utils.validate_maxtext_overrides(point.maxtext_overrides)

  emulator_root = ""
  if args.backend == "emulator":
    emulator_root = tempfile.mkdtemp(prefix="qps_bench_data_")
    generate_synthetic_arrayrecords.generate_text_dataset(
        emulator_root, num_shards=args.num_shards, records_per_shard=args.records_per_shard
    )
    emu_pattern = f"gs://{qps_utils.EMULATOR_BUCKET}/text/{generate_synthetic_arrayrecords.SHARD_PREFIX}-*"
    points = [
        dataclasses.replace(p, maxtext_overrides={"grain_train_files": emu_pattern, **p.maxtext_overrides})
        for p in points
    ]

  local_mode = _is_local_cpu_mode(args)
  python_exe = args.python or sys.executable
  per_host_runs: dict[int, list[dict[str, Any]]] = {h: [] for h in range(int(args.num_hosts or 1))} if local_mode else {}
  single_host_runs: list[dict[str, Any]] = []
  resolved_host_id: int | None = None if local_mode else _configured_host_id(args)

  try:
    for point in points:
      passes = _passes_for(args, emulator_client_trace=emulator_client_trace)
      print(f">>> {point.label} passes={passes}", flush=True)
      pass_results_by_host: dict[int, dict[str, Any]] = {}
      single_pass_map: dict[str, Any] = {}
      run_error = ""
      for pass_name in passes:
        try:
          host_results = _run_single_pass(
              point,
              pass_name,
              args,
              local_mode=local_mode,
              maxtext_src=maxtext_src,
              maxtext_config=maxtext_config,
              emulator_root=emulator_root,
              python_exe=python_exe,
          )
        except RuntimeError as e:
          run_error = str(e)
          print(f"!!! {point.label} failed: {e}", flush=True)
          break
        if local_mode:
          for res in host_results:
            pass_results_by_host.setdefault(int(res["host_id"]), {})[pass_name] = res
        else:
          res = host_results[0]
          if resolved_host_id is None:
            resolved_host_id = int(res["host_id"])
          single_pass_map[pass_name] = res

      if run_error:
        if local_mode:
          for hid in per_host_runs:
            per_host_runs[hid].append({"label": point.label, "error": run_error})
        else:
          single_host_runs.append({"label": point.label, "error": run_error})
        continue

      if local_mode:
        for hid, pmap in sorted(pass_results_by_host.items()):
          per_host_runs.setdefault(hid, []).append({"label": point.label, "passes": pmap})
      else:
        run_entry: dict[str, Any] = {"label": point.label, "passes": single_pass_map}
        trace_dir = single_pass_map.get("trace", {}).get("trace_dir")
        if trace_dir:
          run_entry["trace_dir"] = trace_dir
        single_host_runs.append(run_entry)
  finally:
    if emulator_root:
      shutil.rmtree(emulator_root, ignore_errors=True)

  if local_mode:
    host_reports = [
        {"schema_version": 1, "kind": "host_report", "host_id": hid, "runs": runs}
        for hid, runs in sorted(per_host_runs.items())
    ]
    return qps_utils.merge_host_reports(host_reports, shared_host_nic=True)
  return {
      "schema_version": 1,
      "kind": "host_report",
      "host_id": resolved_host_id if resolved_host_id is not None else 0,
      "runs": single_host_runs,
  }


def create_parser() -> argparse.ArgumentParser:
  """Builds the top-level CLI parser with `run`, `merge`, and `compare` subcommands."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = parser.add_subparsers(dest="command", required=True)

  p_run = sub.add_parser("run", help="Run a single config or sweep on this machine.")
  g = p_run.add_argument_group("config and sweeps")
  g.add_argument("--maxtext_config", default="", help="Path to MaxText YAML config (default: base.yml).")
  g.add_argument("--set", action="append", default=[], metavar="K=V", help="Fixed MaxText config override (repeatable).")
  g.add_argument(
      "--sweep",
      action="append",
      default=[],
      metavar="K=V1,V2",
      help="MaxText config sweep axis, comma- or pipe-separated values (repeatable).",
  )
  g.add_argument(
      "--env", action="append", default=[], metavar="K=V", help="Fixed environment variable override (repeatable)."
  )
  g.add_argument(
      "--sweep_env", action="append", default=[], metavar="K=V1,V2", help="Environment variable sweep axis (repeatable)."
  )
  g.add_argument(
      "--sweep_mode",
      choices=("single_factor", "grid"),
      default="single_factor",
      help=(
          "How to expand multiple sweep axes: 'single_factor' varies one axis at a time from the baseline"
          " (first value of each axis); 'grid' runs the full Cartesian product (default: single_factor)."
      ),
  )

  g = p_run.add_argument_group("hardware and topology")
  g.add_argument(
      "--hardware",
      choices=qps_utils.HARDWARE_CHOICES,
      default="cpu",
      help="Accelerator/backend target for host_worker.py (default: cpu).",
  )
  g.add_argument(
      "--devices_per_host",
      type=int,
      default=None,
      help="Devices per host (virtual count on CPU; validated against local devices on TPU/GPU).",
  )
  g.add_argument("--num_hosts", type=int, default=None, help="Total hosts in the run (default: 1 on CPU; auto on TPU).")
  g.add_argument("--host_id", type=int, default=None, help="This host's rank in 0..num_hosts-1 for multi-VM runs.")
  g.add_argument(
      "--coordinator_address",
      default="",
      help="HOST:PORT of rank 0 for multi-VM runs (falls back to JAX_COORDINATOR_ADDRESS).",
  )
  g.add_argument("--maxtext_src", default="", help="Path to another MaxText checkout's src/ directory to benchmark.")
  g.add_argument("--python", default="", help="Python interpreter for host_worker.py (default: current Python).")

  g = p_run.add_argument_group("backend and measurement")
  g.add_argument(
      "--backend",
      choices=("emulator", "gcs", "posix"),
      default="emulator",
      help=(
          "Storage backend: local fake GCS 'emulator', live 'gcs', or 'posix' (e.g. Lustre, GCSFuse, local disk)"
          " (default: emulator)."
      ),
  )
  g.add_argument(
      "--num_shards",
      type=int,
      default=16,
      help="Number of synthetic ArrayRecord shards to generate for --backend=emulator (default: 16).",
  )
  g.add_argument(
      "--records_per_shard",
      type=int,
      default=256,
      help="Records per synthetic shard for --backend=emulator (default: 256).",
  )
  g.add_argument(
      "--warmup_steps",
      type=int,
      default=2,
      help="Unmeasured warmup steps per host before steady-state timing (default: 2).",
  )
  g.add_argument("--steps", type=int, default=10, help="Measured steady-state steps per host (default: 10).")
  g.add_argument(
      "--target_step_time_s",
      type=float,
      default=0.0,
      help="Optional target step duration in seconds; sleeps after data load to simulate training compute.",
  )
  g.add_argument(
      "--measure_mode",
      choices=("paired", "timing", "trace"),
      default="paired",
      help=(
          "Measurement passes for --backend=gcs: 'paired' runs untraced timing then traced QPS;"
          " 'timing' or 'trace' runs one pass (default: paired)."
      ),
  )
  g.add_argument(
      "--trace_dir",
      default="",
      help=(
          "Optional directory to keep raw per-process google-cloud-cpp C++ GCS request logs (.clog) after parsing"
          " for debugging. If unset, logs are written to a temporary directory and deleted automatically."
      ),
  )
  g.add_argument(
      "--host_timeout_s",
      type=float,
      default=3600.0,
      help="Per-pass timeout in seconds before killing unresponsive host workers (default: 3600).",
  )

  g = p_run.add_argument_group("output")
  g.add_argument(
      "--output_json", default="", help="Output JSON path, local or gs:// (supports {host_id} in multi-VM mode)."
  )
  g.add_argument("--output_markdown", default="", help="Optional output Markdown summary path (local or gs://).")

  p_merge = sub.add_parser("merge", help="Merge per-host JSON files from a multi-host run.")
  p_merge.add_argument("inputs", nargs="+", help="Per-host JSON paths, globs, or directories (local or gs://).")
  p_merge.add_argument("--output_json", required=True, help="Output path for the merged cluster report JSON.")
  p_merge.add_argument("--output_markdown", default="", help="Optional output path for the rendered Markdown tables.")

  p_cmp = sub.add_parser("compare", help="Compare a baseline report against one or more candidate reports.")
  p_cmp.add_argument("baseline", help="Baseline cluster report JSON, host report JSON, or host directory.")
  p_cmp.add_argument(
      "candidates", nargs="+", help="One or more candidate reports or host directories to compare against baseline."
  )
  p_cmp.add_argument("--output_markdown", default="", help="Optional output path for the comparison Markdown tables.")
  p_cmp.add_argument(
      "--fail_on_parity_mismatch",
      action="store_true",
      help="Exit with code 1 if any compatible candidate has a SHA-256 batch-order mismatch vs. baseline.",
  )

  return parser


def main(argv: Sequence[str] | None = None) -> int:
  args = create_parser().parse_args(list(argv[1:]) if argv is not None else None)
  if args.command == "run":
    prev_sigterm = signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
      report = run_benchmark(args)
      if report["kind"] == "cluster_report":
        md = qps_utils.render_markdown(report["runs"])
        print(md)
        if args.output_json:
          qps_utils.write_text(args.output_json, json.dumps(report, indent=2, default=str))
        if args.output_markdown:
          qps_utils.write_text(args.output_markdown, md)
      else:
        hid = report["host_id"]
        if args.output_json:
          out_path = args.output_json.format(host_id=hid)
          qps_utils.write_text(out_path, json.dumps(report, indent=2, default=str))
          print(f"Wrote host {hid} report to {out_path} ({len(report['runs'])} run(s)).")
        else:
          print(f"Finished host {hid} ({len(report['runs'])} run(s); pass --output_json to save).")
      return 1 if any("error" in r for r in report["runs"]) else 0
    finally:
      signal.signal(signal.SIGTERM, prev_sigterm)

  if args.command == "merge":
    paths = qps_utils.expand_input_paths(args.inputs)
    if not paths:
      raise FileNotFoundError(f"No files matched {args.inputs!r}")
    host_reports = [json.loads(qps_utils.read_text(p)) for p in paths]
    report = qps_utils.merge_host_reports(host_reports)
    md = qps_utils.render_markdown(report["runs"])
    print(md)
    qps_utils.write_text(args.output_json, json.dumps(report, indent=2, default=str))
    if args.output_markdown:
      qps_utils.write_text(args.output_markdown, md)
    return 1 if any("error" in r for r in report["runs"]) else 0

  runs, md = qps_utils.compare_reports([args.baseline, *args.candidates])
  print(md)
  if args.output_markdown:
    qps_utils.write_text(args.output_markdown, md)
  if args.fail_on_parity_mismatch and any(r.get("parity_vs_baseline", {}).get("status") == "MISMATCH" for r in runs):
    return 1
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv))
