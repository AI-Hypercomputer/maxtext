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

"""Runner, merger, and comparator for the MaxText input-pipeline GCS QPS benchmark.

Executes MaxText's real `pyconfig.initialize` -> `create_device_mesh` ->
`create_data_iterator` path across one or more isolated host subprocesses
(`host_worker.py`). Supports three subcommands:

- `run`: executes a single config or an `ofat`/`grid` sweep on CPU (local
  multi-host Gloo or multi-VM distributed), TPU, or GPU.
- `merge`: combines per-host JSON files from a multi-host run into one cluster
  report (computing exact barrier-relative peak 1-second QPS without copying
  raw logs).
- `compare`: compares a baseline JSON against one or more candidate JSONs,
  printing version/config diffs, `% change vs. baseline`, and SHA-256
  batch-order parity.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import itertools
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

from benchmarks.input_pipeline import gcs_emulator
from benchmarks.input_pipeline import gcs_trace
from benchmarks.input_pipeline import generate_synthetic_arrayrecords

EMULATOR_BUCKET = "qps-bench"
HARDWARE_CHOICES = ("cpu", "tpu", "gpu", "gpu_multiprocess")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# MaxText overrides that legitimately change yielded batch contents/order.
_ORDER_AFFECTING_KEYS = (
    "grain_worker_count",
    "per_device_batch_size",
    "max_target_length",
    "data_shuffle_seed",
    "data_sharding",
    "grain_file_type",
    "train_data_columns",
    "packing",
    "grain_packing_type",
)

_SITECUSTOMIZE_SRC = """\
import json
import os
import sys

# Redirect stderr (fd 2, where google-cloud-cpp writes request logs) to one
# file per host and worker process before any GCS client is created.
_trace_dir = os.environ.get("QPS_BENCH_TRACE_DIR", "")
_host = (
    os.environ.get("QPS_BENCH_HOST_ID")
    or os.environ.get("JAX_PROCESS_ID")
    or os.environ.get("TPU_WORKER_ID")
    or "0"
)
if _trace_dir:
  _path = os.path.join(_trace_dir, f"host{_host}.pid{os.getpid()}.clog")
  _fd = os.open(_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
  sys.stderr.flush()
  os.dup2(_fd, 2)
  os.close(_fd)

# Parse extra absl flags in every host and spawned Grain worker before reading.
# Hook FlagValues.__setitem__ because flags are defined lazily on module import
# (after sitecustomize runs), while known_only=True drops undefined flags.
_absl_raw = os.environ.get("QPS_BENCH_ABSL_FLAGS", "")
if _absl_raw:
  from absl import flags as _absl_flags
  _absl_flags.disclaim_key_flags()
  _pending = json.loads(_absl_raw)
  _orig_setitem = _absl_flags.FlagValues.__setitem__
  def _apply_on_define(self, name, flag):
    _orig_setitem(self, name, flag)
    if self is _absl_flags.FLAGS and name in _pending:
      flag.parse(_pending[name])
      flag.present += 1
      flag.using_default_value = False
  _absl_flags.FlagValues.__setitem__ = _apply_on_define
  _absl_flags.FLAGS(
      ["worker"] + [f"--{k}={v}" for k, v in _pending.items()],
      known_only=True,
  )
"""


@dataclasses.dataclass(frozen=True)
class SweepPoint:
  """One concrete configuration expanded from `--set` and `--sweep*` flags."""

  label: str
  maxtext_overrides: dict[str, str]
  env: dict[str, str]
  absl_flags: dict[str, str]


def _parse_bool(value: str) -> bool:
  return value.strip().lower() in ("1", "true", "yes")


def _parse_kv(items: Sequence[str], flag_name: str) -> dict[str, str]:
  out: dict[str, str] = {}
  for item in items:
    key, sep, val = item.partition("=")
    if not sep or not key.strip():
      raise ValueError(f"Malformed {flag_name} {item!r}; expected KEY=VALUE.")
    out[key.strip()] = val.strip()
  return out


def _split_sweep_values(raw: str) -> list[str]:
  sep = "|" if "|" in raw else ","
  return [v.strip() for v in raw.split(sep)]


def _parse_sweep_axes(items: Sequence[str], flag_name: str, kind: str) -> list[tuple[str, str, list[str]]]:
  axes: list[tuple[str, str, list[str]]] = []
  for item in items:
    key, sep, raw = item.partition("=")
    if not sep or not key.strip():
      raise ValueError(f"Malformed {flag_name} {item!r}; expected KEY=V1,V2,...")
    axes.append((kind, key.strip(), _split_sweep_values(raw)))
  return axes


def expand_sweeps(
    set_items: Sequence[str] = (),
    sweep_items: Sequence[str] = (),
    env_items: Sequence[str] = (),
    sweep_env_items: Sequence[str] = (),
    absl_items: Sequence[str] = (),
    sweep_absl_items: Sequence[str] = (),
    sweep_mode: str = "ofat",
    label_prefix: str = "",
) -> list[SweepPoint]:
  """Expands repeatable `--set` / `--sweep*` flags into concrete `SweepPoint`s."""
  base_mt = _parse_kv(set_items, "--set")
  base_env = _parse_kv(env_items, "--env")
  base_absl = _parse_kv(absl_items, "--absl_flag")
  axes = (
      _parse_sweep_axes(sweep_items, "--sweep", "mt")
      + _parse_sweep_axes(sweep_env_items, "--sweep_env", "env")
      + _parse_sweep_axes(sweep_absl_items, "--sweep_absl", "absl")
  )

  def _make_point(choices: Sequence[tuple[str, str, str]], diff_parts: Sequence[str]) -> SweepPoint:
    mt, env, absl_f = dict(base_mt), dict(base_env), dict(base_absl)
    for kind, key, val in choices:
      {"mt": mt, "env": env, "absl": absl_f}[kind][key] = val
    suffix = ",".join(diff_parts) if diff_parts else "baseline"
    label = f"{label_prefix}:{suffix}" if label_prefix else suffix
    return SweepPoint(label=label, maxtext_overrides=mt, env=env, absl_flags=absl_f)

  if not axes:
    return [_make_point((), ())]

  if sweep_mode == "ofat":
    baseline = [(kind, key, vals[0]) for kind, key, vals in axes]
    points = [_make_point(baseline, ())]
    for idx, (kind, key, vals) in enumerate(axes):
      for val in vals[1:]:
        choices = list(baseline)
        choices[idx] = (kind, key, val)
        points.append(_make_point(choices, (f"{key}={val}",)))
    return points

  if sweep_mode == "grid":
    points = []
    for combo in itertools.product(*(vals for _, _, vals in axes)):
      choices = [(kind, key, val) for (kind, key, _), val in zip(axes, combo)]
      parts = [f"{key}={val}" for (_, key, _), val in zip(axes, combo)]
      points.append(_make_point(choices, parts))
    return points

  raise ValueError(f"Unsupported --sweep_mode={sweep_mode!r}; expected 'ofat' or 'grid'.")


def write_sitecustomize(directory: str) -> str:
  """Writes the temporary worker startup hook into `directory`."""
  os.makedirs(directory, exist_ok=True)
  path = os.path.join(directory, "sitecustomize.py")
  with open(path, "w", encoding="utf-8") as f:
    f.write(_SITECUSTOMIZE_SRC)
  return path


def _set_xla_host_device_count(xla_flags: str, count: int) -> str:
  tokens = [t for t in shlex.split(xla_flags) if not t.startswith("--xla_force_host_platform_device_count")]
  tokens.append(f"--xla_force_host_platform_device_count={count}")
  return shlex.join(tokens)


def resolve_maxtext_paths(maxtext_src: str = "", maxtext_config: str = "", repo_root: str = REPO_ROOT) -> tuple[str, str]:
  """Validates optional `--maxtext_src` and resolves the default MaxText YAML config path."""
  resolved_src = ""
  if maxtext_src:
    resolved_src = os.path.abspath(maxtext_src)
    if not os.path.isdir(os.path.join(resolved_src, "maxtext")):
      raise ValueError(f"--maxtext_src={maxtext_src!r} does not contain a 'maxtext/' package directory.")
  if maxtext_config:
    resolved_cfg = maxtext_config
  elif resolved_src:
    resolved_cfg = os.path.join(resolved_src, "maxtext", "configs", "base.yml")
  else:
    resolved_cfg = os.path.join(repo_root, "src", "maxtext", "configs", "base.yml")
  return resolved_src, resolved_cfg


def build_worker_env(
    *,
    hardware: str,
    devices_per_host: int | None,
    host_id: int | None,
    traced: bool,
    trace_dir: str = "",
    sitecustomize_dir: str = "",
    maxtext_src: str = "",
    repo_root: str = REPO_ROOT,
    emulator_endpoint: str = "",
    user_env: Mapping[str, str] | None = None,
    absl_flags: Mapping[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
  """Constructs the environment dictionary for a `host_worker.py` subprocess."""
  env = dict(os.environ if base_env is None else base_env)
  for key in gcs_trace.CLIENT_TRACE_ENV_KEYS + ("QPS_BENCH_TRACE_DIR", "QPS_BENCH_ABSL_FLAGS", "QPS_BENCH_HOST_ID"):
    env.pop(key, None)

  if hardware == "cpu":
    env["JAX_PLATFORMS"] = "cpu"
    env.setdefault("JAX_CPU_COLLECTIVES_IMPLEMENTATION", "gloo")
    env["XLA_FLAGS"] = _set_xla_host_device_count(env.get("XLA_FLAGS", ""), devices_per_host or 1)
  else:
    env.pop("JAX_PLATFORMS", None)

  py_parts: list[str] = []
  if sitecustomize_dir:
    py_parts.append(sitecustomize_dir)
  if maxtext_src:
    py_parts.append(os.path.abspath(maxtext_src))
  py_parts.append(repo_root)
  default_src = os.path.join(repo_root, "src")
  if not maxtext_src and os.path.isdir(default_src):
    py_parts.append(default_src)
  if env.get("PYTHONPATH"):
    py_parts.append(env["PYTHONPATH"])
  env["PYTHONPATH"] = os.pathsep.join(py_parts)

  if emulator_endpoint:
    env.pop("DECOUPLE_GCLOUD", None)
    env.update(gcs_emulator.emulator_env(emulator_endpoint))
  if traced and trace_dir:
    env.update(gcs_trace.client_trace_env())
    env["QPS_BENCH_TRACE_DIR"] = trace_dir
  if host_id is not None:
    env["QPS_BENCH_HOST_ID"] = str(host_id)
  if absl_flags:
    env["QPS_BENCH_ABSL_FLAGS"] = json.dumps(dict(absl_flags))
  if user_env:
    env.update(dict(user_env))
  return env


def _free_local_address() -> str:
  with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    return f"127.0.0.1:{sock.getsockname()[1]}"


def _kill_process_group(pgid: int, grace_s: float = 3.0) -> None:
  """Sends SIGTERM, then SIGKILL after `grace_s`, to every process in `pgid`."""

  def _signal(sig: int) -> bool:
    try:
      os.killpg(pgid, sig)
      return True
    except (ProcessLookupError, PermissionError):
      return False

  if not _signal(signal.SIGTERM):
    return
  deadline = time.time() + grace_s
  while time.time() < deadline:
    try:
      os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
      return
    time.sleep(0.05)
  _signal(signal.SIGKILL)


def _read_text(path: str) -> str:
  if path.startswith("gs://"):
    from etils import epath  # pylint: disable=import-outside-toplevel

    return epath.Path(path).read_text()
  with open(path, "r", encoding="utf-8") as f:
    return f.read()


def _write_text(path: str, text: str) -> None:
  """Writes UTF-8 text to a local file or `gs://` URI, creating parent dirs."""
  if path.startswith("gs://"):
    from etils import epath  # pylint: disable=import-outside-toplevel

    out = epath.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return
  parent = os.path.dirname(os.path.abspath(path))
  if parent:
    os.makedirs(parent, exist_ok=True)
  with open(path, "w", encoding="utf-8") as f:
    f.write(text)


def _expand_input_paths(inputs: Sequence[str]) -> list[str]:
  """Expands local or `gs://` file paths, globs, and directories of `host_*.json`."""
  paths: list[str] = []
  for item in inputs:
    has_glob = any(ch in item for ch in ("*", "?", "["))
    if item.startswith("gs://"):
      from etils import epath  # pylint: disable=import-outside-toplevel

      if has_glob:
        parts = item.split("/")
        split_at = next(i for i, p in enumerate(parts) if any(ch in p for ch in ("*", "?", "[")))
        base = "/".join(parts[:split_at])
        pattern = "/".join(parts[split_at:])
        paths.extend(sorted(str(p) for p in epath.Path(base).glob(pattern)))
      elif epath.Path(item).is_dir():
        paths.extend(sorted(str(p) for p in epath.Path(item).glob("host_*.json")))
      else:
        paths.append(item)
    elif has_glob:
      paths.extend(sorted(glob.glob(item)))
    elif os.path.isdir(item):
      paths.extend(sorted(glob.glob(os.path.join(item, "host_*.json"))))
    else:
      paths.append(item)
  return paths


def _scrape(url: str) -> str:
  from urllib import request  # pylint: disable=import-outside-toplevel

  with request.urlopen(url, timeout=10) as resp:  # pylint: disable=consider-using-with
    return resp.read().decode("utf-8", errors="replace")


def _percentile(values: Sequence[float], q: float) -> float:
  if not values:
    return 0.0
  s = sorted(values)
  k = (len(s) - 1) * q / 100.0
  lo, hi = int(k), min(int(k) + 1, len(s) - 1)
  return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _sum_int_dicts(dicts: Sequence[Mapping[str, int]]) -> dict[str, int]:
  out: dict[str, int] = {}
  for d in dicts:
    for k, v in d.items():
      out[k] = out.get(k, 0) + int(v)
  return out


def _merge_request_summaries(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
  """Combines per-host `gcs_trace.summarize_requests` dicts into a cluster summary."""
  per_phase: dict[str, Any] = {}
  phase_names: list[str] = []
  for s in summaries:
    for p in s.get("per_phase", {}):
      if p not in phase_names:
        phase_names.append(p)
  for phase in phase_names:
    entries = [s["per_phase"][phase] for s in summaries if phase in s.get("per_phase", {})]
    gets = sum(int(e["gets"]) for e in entries)
    wall_s = max((float(e["wall_s"]) for e in entries), default=0.0)
    per_phase[phase] = {
        "gets": gets,
        "metadata_requests": sum(int(e.get("metadata_requests", 0)) for e in entries),
        "wall_s": round(wall_s, 4),
        "avg_qps": round(gets / wall_s, 2) if wall_s > 0 else None,
        "by_outcome": dict(sorted(_sum_int_dicts([e.get("by_outcome", {}) for e in entries]).items())),
        "by_range_kind": dict(sorted(_sum_int_dicts([e.get("by_range_kind", {}) for e in entries]).items())),
        "bytes_received": sum(int(e.get("bytes_received", 0)) for e in entries),
        "requested_bytes_known": sum(int(e.get("requested_bytes_known", 0)) for e in entries),
    }

  step_lists = [s.get("steady_gets_per_step", {}).get("per_step_cluster", []) for s in summaries]
  n_steps = max((len(lst) for lst in step_lists), default=0)
  cluster_step_gets = [sum(lst[i] if i < len(lst) else 0 for lst in step_lists) for i in range(n_steps)]

  per_sec_raw = _sum_int_dicts([s.get("per_second_gets", {}) for s in summaries])
  per_sec = {k: per_sec_raw[k] for k in sorted(per_sec_raw, key=int)}
  per_sec_start_raw = _sum_int_dicts([s.get("per_second_startup_gets", {}) for s in summaries])
  per_sec_start = {k: per_sec_start_raw[k] for k in sorted(per_sec_start_raw, key=int)}

  per_host: dict[str, Any] = {}
  for s in summaries:
    per_host.update(s.get("per_host", {}))

  return {
      "total_gets": sum(int(s.get("total_gets", 0)) for s in summaries),
      "total_metadata_requests": sum(int(s.get("total_metadata_requests", 0)) for s in summaries),
      "metadata_by_method": dict(sorted(_sum_int_dicts([s.get("metadata_by_method", {}) for s in summaries]).items())),
      "by_outcome": dict(sorted(_sum_int_dicts([s.get("by_outcome", {}) for s in summaries]).items())),
      "by_status": dict(sorted(_sum_int_dicts([s.get("by_status", {}) for s in summaries]).items())),
      "by_range_kind": dict(sorted(_sum_int_dicts([s.get("by_range_kind", {}) for s in summaries]).items())),
      "by_category": dict(sorted(_sum_int_dicts([s.get("by_category", {}) for s in summaries]).items())),
      "by_source": dict(sorted(_sum_int_dicts([s.get("by_source", {}) for s in summaries]).items())),
      "peak_1s_qps": max(per_sec.values(), default=max((int(s.get("peak_1s_qps", 0)) for s in summaries), default=0)),
      "startup_peak_1s_qps": max(
          per_sec_start.values(), default=max((int(s.get("startup_peak_1s_qps", 0)) for s in summaries), default=0)
      ),
      "per_second_gets": per_sec,
      "per_second_startup_gets": per_sec_start,
      "bytes_received": sum(int(s.get("bytes_received", 0)) for s in summaries),
      "http_bytes_received_by_phase": _sum_int_dicts([s.get("http_bytes_received_by_phase", {}) for s in summaries]),
      "unique_objects": max((int(s.get("unique_objects", 0)) for s in summaries), default=0),
      "steady_gets_per_step": {
          "per_step_cluster": cluster_step_gets,
          "mean": round(sum(cluster_step_gets) / len(cluster_step_gets), 3) if cluster_step_gets else 0.0,
          "max": max(cluster_step_gets, default=0),
      },
      "per_phase": per_phase,
      "per_host": dict(sorted(per_host.items(), key=lambda kv: int(kv[0]))),
  }


def _summarize_timing(host_passes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
  steps = int(host_passes[0]["steps"])
  per_step_max = [max(r["step_latencies_s"][s] for r in host_passes) for s in range(steps)]
  all_lat = [x for r in host_passes for x in r["step_latencies_s"]]
  init = [r["marks"]["init_end"] - r["marks"]["init_start"] for r in host_passes]
  first = [r["marks"]["first_batch_end"] - r["marks"]["init_end"] for r in host_passes]
  steady_wall = [r["marks"]["steady_end"] - r["marks"]["warmup_end"] for r in host_passes]
  data_wait = [sum(r["step_latencies_s"]) for r in host_passes]
  return {
      "init_s_max": round(max(init), 4),
      "init_s_mean": round(sum(init) / len(init), 4),
      "first_batch_s_max": round(max(first), 4),
      "time_to_first_batch_s_max": round(max(i + f for i, f in zip(init, first)), 4),
      "step_p50_s": round(_percentile(all_lat, 50), 5),
      "step_p90_s": round(_percentile(all_lat, 90), 5),
      "step_p99_s": round(_percentile(all_lat, 99), 5),
      "step_max_s": round(max(all_lat, default=0.0), 5),
      "cluster_step_p50_s": round(_percentile(per_step_max, 50), 5),
      "cluster_step_p99_s": round(_percentile(per_step_max, 99), 5),
      "examples_per_s_per_host": round(
          sum(steps * int(r["local_batch_size"]) / max(1e-9, w) for r, w in zip(host_passes, steady_wall))
          / len(host_passes),
          2,
      ),
      "data_wait_examples_per_s_per_host": round(
          sum(steps * int(r["local_batch_size"]) / max(1e-9, w) for r, w in zip(host_passes, data_wait))
          / len(host_passes),
          2,
      ),
      "steady_wall_s_max": round(max(steady_wall), 4),
      "packed_docs_per_step_per_host": round(
          sum(int(r.get("packed_docs_steady", 0)) for r in host_passes) / max(1, steps * len(host_passes)), 3
      ),
  }


def _aggregate_nic_rx_bytes(host_passes: Sequence[Mapping[str, Any]], shared_host_nic: bool = False) -> int:
  """Sums NIC RX bytes across distinct machines without double-counting processes on one VM."""
  if shared_host_nic:
    return max((int(r.get("nic", {}).get("rx_bytes", 0)) for r in host_passes), default=0)
  per_machine: dict[str, int] = {}
  for r in host_passes:
    hostname = r.get("metadata", {}).get("hostname") or f"host-{r['host_id']}"
    rx = int(r.get("nic", {}).get("rx_bytes", 0))
    per_machine[hostname] = max(per_machine.get(hostname, 0), rx)
  return sum(per_machine.values())


def _merge_pass(host_passes: Sequence[Mapping[str, Any]], shared_host_nic: bool = False) -> dict[str, Any]:
  """Validates and merges one benchmark pass across all hosts `0..num_hosts-1`."""
  ordered = sorted(host_passes, key=lambda r: int(r["host_id"]))
  num_hosts_set = {int(r["num_hosts"]) for r in ordered}
  if len(num_hosts_set) != 1:
    raise ValueError(f"Mismatched num_hosts across host reports: {sorted(num_hosts_set)}")
  expected = num_hosts_set.pop()
  host_ids = [int(r["host_id"]) for r in ordered]
  if host_ids != list(range(expected)):
    raise ValueError(f"Expected distinct host_ids 0..{expected - 1}, got {host_ids}")

  def _compat_key(r: Mapping[str, Any]) -> tuple[Any, ...]:
    m = r.get("metadata", {})
    return (
        m.get("packages"),
        m.get("maxtext_git_sha"),
        m.get("hardware"),
        m.get("maxtext_overrides"),
        m.get("env"),
        m.get("absl_flags"),
    )

  ref_key = _compat_key(ordered[0])
  for r in ordered[1:]:
    if _compat_key(r) != ref_key:
      raise ValueError(f"Host {r['host_id']} config or package versions do not match host 0.")

  out: dict[str, Any] = {
      "traced": bool(ordered[0].get("traced", False)),
      "timing": _summarize_timing(ordered),
      "nic_rx_bytes": _aggregate_nic_rx_bytes(ordered, shared_host_nic=shared_host_nic),
      "global_batch_size_to_load": int(ordered[0]["global_batch_size_to_load"]),
      "digests": [r["digest"] for r in ordered],
      "distinct_streams": len({r["digest"] for r in ordered}),
      "hosts": [
          {k: r[k] for k in ("host_id", "pid", "digest", "process_tree_after", "process_tree_io_delta") if k in r}
          for r in ordered
      ],
      "metadata": dict(ordered[0].get("metadata", {})),
  }
  request_keys = sorted({k for r in ordered for k in r if k.startswith("requests_") and r[k] is not None})
  for rk in request_keys:
    out[rk] = _merge_request_summaries([r[rk] for r in ordered if rk in r and r[rk] is not None])
  if any("client_trace_stats" in r for r in ordered):
    stats = [r["client_trace_stats"] for r in ordered if "client_trace_stats" in r]
    out["client_trace_stats"] = {
        k: sum(int(s.get(k, 0)) for s in stats)
        for k in ("files", "records", "http_requests_seen", "grpc_requests_seen", "unmatched_http_requests")
    }
  return out


def compute_parity_key(
    num_hosts: int,
    devices_per_host: int,
    warmup_steps: int,
    steps: int,
    maxtext_overrides: Mapping[str, str],
) -> list[Any]:
  """Builds a JSON-serializable key grouping runs expected to yield identical batches."""
  order_overrides = {k: str(maxtext_overrides[k]) for k in _ORDER_AFFECTING_KEYS if k in maxtext_overrides}
  return [int(num_hosts), int(devices_per_host), int(warmup_steps), int(steps), order_overrides]


def check_parity(runs: Sequence[dict[str, Any]], baseline_run: Mapping[str, Any] | None = None) -> None:
  """Annotates each run dict with `parity_vs_baseline`."""
  if baseline_run is not None:
    base_key = json.dumps(baseline_run.get("parity_key"), sort_keys=True)
    base_digests = baseline_run.get("digests", [])
    base_label = baseline_run.get("label", "baseline")
    for res in runs:
      if "error" in res:
        continue
      if res is baseline_run:
        res["parity_vs_baseline"] = {"baseline": base_label, "status": "BASELINE"}
      elif json.dumps(res.get("parity_key"), sort_keys=True) != base_key:
        res["parity_vs_baseline"] = {"baseline": base_label, "status": "N/A"}
      elif res.get("digests") == base_digests:
        res["parity_vs_baseline"] = {"baseline": base_label, "status": "MATCH"}
      else:
        res["parity_vs_baseline"] = {
            "baseline": base_label,
            "status": "MISMATCH",
            "mismatched_hosts": [h for h, (a, b) in enumerate(zip(res.get("digests", []), base_digests)) if a != b],
        }
    return

  refs: dict[str, Mapping[str, Any]] = {}
  for res in runs:
    if "error" in res:
      continue
    key = json.dumps(res.get("parity_key"), sort_keys=True)
    if key not in refs:
      refs[key] = res
      res["parity_vs_baseline"] = {"baseline": res["label"], "status": "BASELINE"}
      continue
    ref = refs[key]
    ok = res.get("digests") == ref.get("digests")
    res["parity_vs_baseline"] = {
        "baseline": ref["label"],
        "status": "MATCH" if ok else "MISMATCH",
        "mismatched_hosts": [h for h, (a, b) in enumerate(zip(res.get("digests", []), ref.get("digests", []))) if a != b],
    }


def merge_host_reports(host_reports: Sequence[Mapping[str, Any]], shared_host_nic: bool = False) -> dict[str, Any]:
  """Merges per-host `run` JSON payloads into a single `cluster_report` dict."""
  if not host_reports:
    raise ValueError("No host report files provided to merge.")
  run_counts = {len(r.get("runs", [])) for r in host_reports}
  if len(run_counts) != 1:
    raise ValueError(f"Mismatched number of sweep runs across host reports: {sorted(run_counts)}")
  n_runs = run_counts.pop()

  merged_runs: list[dict[str, Any]] = []
  for idx in range(n_runs):
    entries = [r["runs"][idx] for r in host_reports]
    label = entries[0]["label"]
    errors = [e["error"] for e in entries if "error" in e]
    if errors:
      merged_runs.append({"label": label, "error": "\n".join(errors)})
      continue
    pass_names = list(entries[0]["passes"].keys())
    merged_passes = {
        p: _merge_pass([e["passes"][p] for e in entries], shared_host_nic=shared_host_nic) for p in pass_names
    }
    timing_pass = merged_passes.get("timing") or merged_passes.get("measure") or merged_passes["trace"]
    qps_pass = merged_passes.get("trace") or merged_passes.get("measure") or merged_passes["timing"]
    requests = {
        k.removeprefix("requests_"): v for k, v in qps_pass.items() if k.startswith("requests_") and v is not None
    }
    unique_ex = int(qps_pass["global_batch_size_to_load"])
    for q in requests.values():
      q["steady_gets_per_unique_example"] = round(q["steady_gets_per_step"]["mean"] / max(1, unique_ex), 4)
    meta = dict(timing_pass["metadata"])
    parity_key = compute_parity_key(
        num_hosts=int(meta.get("num_hosts", len(entries))),
        devices_per_host=int(meta.get("devices_per_host", 1)),
        warmup_steps=int(entries[0]["passes"][pass_names[0]]["warmup_steps"]),
        steps=int(entries[0]["passes"][pass_names[0]]["steps"]),
        maxtext_overrides=meta.get("maxtext_overrides", {}),
    )
    run_out: dict[str, Any] = {
        "label": label,
        "parity_key": parity_key,
        "metadata": meta,
        "timing": timing_pass["timing"],
        "timing_from_traced_pass": timing_pass["traced"],
        "requests": requests,
        "nic_rx_bytes": qps_pass["nic_rx_bytes"],
        "unique_examples_per_step": unique_ex,
        "digests": timing_pass["digests"],
        "distinct_streams": timing_pass["distinct_streams"],
        "passes": merged_passes,
    }
    if "timing" in merged_passes and "trace" in merged_passes:
      run_out["digests_identical_across_passes"] = merged_passes["timing"]["digests"] == merged_passes["trace"]["digests"]
    for opt in ("gcsfuse_metrics_delta", "cloud_monitoring"):
      if opt in entries[0]:
        run_out[opt] = entries[0][opt]
    merged_runs.append(run_out)

  check_parity(merged_runs)
  return {"schema_version": 1, "kind": "cluster_report", "runs": merged_runs}


def _passes_for(args: argparse.Namespace) -> tuple[str, ...]:
  client_tracing = args.backend == "gcs" or (args.backend == "emulator" and args.emulator_client_trace)
  if not client_tracing:
    return ("measure",)
  return {"paired": ("timing", "trace"), "timing": ("timing",), "trace": ("trace",)}[args.measure_mode]


def _spawn_and_collect(
    specs: Sequence[dict[str, Any]],
    envs: Sequence[dict[str, str]],
    python_exe: str,
    timeout_s: float,
) -> list[dict[str, Any]]:
  """Launches `host_worker.py` subprocesses, waits with timeout, and returns their JSON results."""
  spec_files: list[str] = []
  procs: list[subprocess.Popen[str]] = []
  try:
    for spec, env in zip(specs, envs):
      with tempfile.NamedTemporaryFile("w", suffix=".json", prefix="qps_spec_", delete=False, encoding="utf-8") as f:
        json.dump(spec, f)
        spec_files.append(f.name)
      procs.append(
          subprocess.Popen(  # pylint: disable=consider-using-with
              [python_exe, "-m", "benchmarks.input_pipeline.host_worker", f"--spec_file={f.name}"],
              env=env,
              stdout=subprocess.PIPE,
              stderr=subprocess.PIPE,
              text=True,
              start_new_session=True,
          )
      )

    deadline = time.time() + timeout_s
    outputs: dict[int, tuple[str, str]] = {}
    while len(outputs) < len(procs) and time.time() < deadline:
      for i, p in enumerate(procs):
        if i in outputs:
          continue
        if p.poll() is not None:
          outputs[i] = p.communicate()
      if len(outputs) < len(procs):
        time.sleep(0.1)

    timed_out = [i for i in range(len(procs)) if i not in outputs]
    for i in timed_out:
      _kill_process_group(procs[i].pid)
      outputs[i] = procs[i].communicate()

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    for i, (spec, p) in enumerate(zip(specs, procs)):
      if i in timed_out:
        errors.append(f"worker {i}: timed out after {timeout_s}s")
        continue
      res_file = spec["result_file"]
      if os.path.exists(res_file):
        with open(res_file, "r", encoding="utf-8") as f:
          data = json.load(f)
        if "error" in data:
          errors.append(data["error"])
        elif p.returncode != 0:
          stdout, stderr = outputs[i]
          errors.append(f"worker {i}: exited with code {p.returncode}\n{stderr or stdout}")
        else:
          results.append(data)
      else:
        stdout, stderr = outputs[i]
        errors.append(f"worker {i}: exited with code {p.returncode} without writing result\n{stderr or stdout}")
    if errors:
      raise RuntimeError("Host worker failure(s):\n" + "\n".join(errors))
    return results
  finally:
    for p in procs:
      _kill_process_group(p.pid)
    for sf in spec_files:
      try:
        os.unlink(sf)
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
    point: SweepPoint,
    pass_name: str,
    args: argparse.Namespace,
    *,
    local_mode: bool,
    maxtext_src: str,
    maxtext_config: str,
    emulator_root: str,
    python_exe: str,
    cleanup_dirs: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
  """Runs one pass (`timing`, `trace`, or `measure`) for a single sweep point."""
  traced = pass_name == "trace"
  measure_qps = pass_name != "timing"
  scratch = tempfile.mkdtemp(prefix="qps_pass_")
  cleanup_dirs.append(scratch)
  trace_base = ""
  if traced:
    if args.trace_root:
      os.makedirs(args.trace_root, exist_ok=True)
    trace_base = tempfile.mkdtemp(prefix="qps_trace_", dir=args.trace_root or None)
    if not args.keep_traces:
      cleanup_dirs.append(trace_base)
  site_dir = ""
  if traced or point.absl_flags:
    site_dir = os.path.join(scratch, "site")
    write_sitecustomize(site_dir)

  if local_mode:
    num_hosts: int | None = int(args.num_hosts or 1)
    coord = _free_local_address() if num_hosts > 1 else ""
    ranks: list[int | None] = list(range(num_hosts))
  else:
    coord = args.coordinator_address or os.environ.get("JAX_COORDINATOR_ADDRESS") or ""
    env_nh = os.environ.get("JAX_NUM_PROCESSES")
    env_hi = os.environ.get("JAX_PROCESS_ID")
    num_hosts = args.num_hosts if args.num_hosts is not None else (int(env_nh) if env_nh is not None else None)
    rank = args.host_id if args.host_id is not None else (int(env_hi) if env_hi is not None else None)
    ranks = [rank]

  servers: list[gcs_emulator.InstrumentedGCSServer] = []
  if args.backend == "emulator":
    for r in ranks:
      srv = gcs_emulator.InstrumentedGCSServer(
          emulator_root,
          EMULATOR_BUCKET,
          host_index=int(r or 0),
          fail_every_n=args.emulator_fail_every_n,
          fail_status=args.emulator_fail_status,
      )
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
            "absl_flags": point.absl_flags,
            "warmup_steps": args.warmup_steps,
            "steps": args.steps,
            "target_step_time_s": args.target_step_time_s,
            "lockstep": args.lockstep,
            "traced": traced,
            "trace_dir": h_trace,
            "result_file": os.path.join(scratch, f"result_{idx}.json"),
        }
    )
    envs.append(
        build_worker_env(
            hardware=args.hardware,
            devices_per_host=args.devices_per_host,
            host_id=r,
            traced=traced,
            trace_dir=h_trace,
            sitecustomize_dir=site_dir,
            maxtext_src=maxtext_src,
            emulator_endpoint=servers[idx].endpoint if servers else "",
            user_env=point.env,
            absl_flags=point.absl_flags,
        )
    )

  fuse_before = (
      _scrape(args.gcsfuse_metrics_url) if measure_qps and args.gcsfuse_metrics_url and args.backend == "posix" else ""
  )
  wall_start = time.time()
  try:
    host_results = _spawn_and_collect(specs, envs, python_exe, args.host_timeout_s)
  finally:
    for srv in servers:
      srv.stop()
  wall_end = time.time()

  extra: dict[str, Any] = {}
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
  if fuse_before:
    after = gcs_trace.parse_prometheus_counter(_scrape(args.gcsfuse_metrics_url), args.gcsfuse_metric)
    before = gcs_trace.parse_prometheus_counter(fuse_before, args.gcsfuse_metric)
    extra["gcsfuse_metrics_delta"] = {k: v - before.get(k, 0.0) for k, v in after.items()}
  train_files = point.maxtext_overrides.get("grain_train_files", "")
  if measure_qps and args.cloud_monitoring_project and train_files.startswith("gs://"):
    if local_mode or int(host_results[0]["host_id"]) == 0:
      if args.cloud_monitoring_delay_s > 0:
        time.sleep(args.cloud_monitoring_delay_s)
      extra["cloud_monitoring"] = gcs_trace.query_cloud_monitoring_request_count(
          args.cloud_monitoring_project, train_files.removeprefix("gs://").split("/", 1)[0], wall_start, wall_end
      )
  return host_results, extra


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
  """Runs the configured benchmark sweep (local CPU or distributed host) and returns the report."""
  maxtext_src, maxtext_config = resolve_maxtext_paths(args.maxtext_src, args.maxtext_config)
  points = expand_sweeps(
      set_items=args.set,
      sweep_items=args.sweep,
      env_items=args.env,
      sweep_env_items=args.sweep_env,
      absl_items=args.absl_flag,
      sweep_absl_items=args.sweep_absl,
      sweep_mode=args.sweep_mode,
      label_prefix=args.label,
  )

  cleanup_dirs: list[str] = []
  emulator_root = ""
  if args.backend == "emulator":
    emulator_root = args.data_dir or tempfile.mkdtemp(prefix="qps_bench_data_")
    if not args.data_dir:
      cleanup_dirs.append(emulator_root)
    generate_synthetic_arrayrecords.generate_text_dataset(
        emulator_root, num_shards=args.num_shards, records_per_shard=args.records_per_shard
    )
    emu_pattern = f"gs://{EMULATOR_BUCKET}/text/{generate_synthetic_arrayrecords.SHARD_PREFIX}-*"
    points = [
        dataclasses.replace(p, maxtext_overrides={"grain_train_files": emu_pattern, **p.maxtext_overrides})
        for p in points
    ]
  else:
    for p in points:
      mt = p.maxtext_overrides
      if (
          mt.get("dataset_type", "grain") == "grain"
          and "grain_train_files" not in mt
          and "grain_train_mixture_config_path" not in mt
      ):
        raise ValueError(
            "Pass --set grain_train_files='gs://...' (or grain_train_mixture_config_path) for --backend=gcs/posix."
        )

  local_mode = _is_local_cpu_mode(args)
  python_exe = args.python or sys.executable
  per_host_runs: dict[int, list[dict[str, Any]]] = {}

  try:
    for point in points:
      passes = _passes_for(args)
      print(f">>> {point.label} passes={passes}", flush=True)
      pass_results_by_host: dict[int, dict[str, Any]] = {}
      extra_run_fields: dict[str, Any] = {}
      run_error = ""
      for pass_name in passes:
        try:
          host_results, extra = _run_single_pass(
              point,
              pass_name,
              args,
              local_mode=local_mode,
              maxtext_src=maxtext_src,
              maxtext_config=maxtext_config,
              emulator_root=emulator_root,
              python_exe=python_exe,
              cleanup_dirs=cleanup_dirs,
          )
        except RuntimeError as e:
          run_error = str(e)
          print(f"!!! {point.label} failed: {e}", flush=True)
          break
        extra_run_fields.update(extra)
        for res in host_results:
          pass_results_by_host.setdefault(int(res["host_id"]), {})[pass_name] = res

      if run_error:
        err_ranks = list(range(int(args.num_hosts or 1))) if local_mode else [int(args.host_id or 0)]
        for hid in err_ranks:
          per_host_runs.setdefault(hid, []).append({"label": point.label, "error": run_error})
        continue
      for hid, pmap in sorted(pass_results_by_host.items()):
        entry: dict[str, Any] = {"label": point.label, "passes": pmap, **extra_run_fields}
        per_host_runs.setdefault(hid, []).append(entry)
  finally:
    for d in cleanup_dirs:
      shutil.rmtree(d, ignore_errors=True)

  host_reports = [
      {"schema_version": 1, "kind": "host_report", "host_id": hid, "runs": runs}
      for hid, runs in sorted(per_host_runs.items())
  ]
  if local_mode:
    return merge_host_reports(host_reports, shared_host_nic=True)
  return host_reports[0]


def _fmt(v: Any, nd: int = 3) -> str:
  if v is None:
    return "-"
  if isinstance(v, float):
    return f"{v:.{nd}f}"
  return str(v)


def _fmt_delta(base: float | None, val: float | None) -> str:
  if base is None or val is None or base == 0:
    return "-"
  return f"{(val - base) / base * 100.0:+.1f}%"


def _flatten_metadata(meta: Mapping[str, Any]) -> dict[str, Any]:
  flat: dict[str, Any] = {}
  for key in ("maxtext_git_sha", "maxtext_git_dirty", "maxtext_file", "hardware", "devices_per_host", "num_hosts"):
    if key in meta:
      flat[key] = meta[key]
  for group in ("packages", "maxtext_overrides", "env", "absl_flags"):
    for k, v in (meta.get(group) or {}).items():
      flat[f"{group}.{k}"] = v
  return flat


def render_markdown(runs: Sequence[Mapping[str, Any]], include_diff: bool = False) -> str:
  """Renders versions/config diff (optional), timing, GCS QPS, and parity Markdown tables."""
  lines: list[str] = []
  valid = [r for r in runs if "error" not in r]
  base = valid[0] if valid else None
  show_delta = include_diff or len(valid) > 1

  if include_diff and len(valid) > 1:
    flat_by_run = [_flatten_metadata(r.get("metadata", {})) for r in valid]
    all_keys = sorted({k for f in flat_by_run for k in f})
    diff_keys = [k for k in all_keys if len({json.dumps(f.get(k), sort_keys=True) for f in flat_by_run}) > 1]
    if diff_keys:
      lines += ["## Versions and config diff", ""]
      lines.append("| Field | " + " | ".join(r["label"] for r in valid) + " |")
      lines.append("|---|" + "|".join("---" for _ in valid) + "|")
      for k in diff_keys:
        vals = [str(f.get(k, "-")) for f in flat_by_run]
        lines.append(f"| `{k}` | " + " | ".join(vals) + " |")
      lines.append("")

  lines += ["## Step time and throughput (untraced pass unless marked `[traced]`)", ""]
  hdr = "| Run | Init s (max) | 1st batch s (max) | Step p50 s | Step p90 s | Step p99 s | Examples/s/host |"
  sep = "|---|---|---|---|---|---|---|"
  if show_delta:
    hdr += " Init vs. base | p99 vs. base |"
    sep += "---|---|"
  lines += [hdr, sep]
  base_t = base["timing"] if base else {}
  for r in runs:
    if "error" in r:
      lines.append(f"| {r['label']} | ERROR |" + " |" * (7 if show_delta else 5))
      continue
    t = r["timing"]
    tag = " [traced]" if r.get("timing_from_traced_pass") else ""
    row = (
        f"| {r['label']}{tag} | {_fmt(t['init_s_max'])} | {_fmt(t['first_batch_s_max'])} |"
        f" {_fmt(t['step_p50_s'], 4)} | {_fmt(t['step_p90_s'], 4)} | {_fmt(t['step_p99_s'], 4)} |"
        f" {_fmt(t['examples_per_s_per_host'], 1)} |"
    )
    if show_delta:
      if r is base:
        row += " Baseline | Baseline |"
      else:
        d_init = _fmt_delta(base_t["init_s_max"], t["init_s_max"])
        d_p99 = _fmt_delta(base_t["step_p99_s"], t["step_p99_s"])
        row += f" {d_init} | {d_p99} |"
    lines.append(row)

  lines += ["", "## Measured GCS requests", ""]
  hdr = (
      "| Run | Source | GETs total | init | first_batch | warmup | steady | Steady GETs/step |"
      " Startup peak 1s QPS | Peak 1s QPS | 429 | 503 | Cancelled | Bytes recv MiB | NIC RX MiB |"
  )
  sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
  if show_delta:
    hdr += " GETs vs. base | Startup peak vs. base |"
    sep += "---|---|"
  lines += [hdr, sep]
  base_reqs = base.get("requests", {}) if base else {}
  for r in valid:
    for source, q in r.get("requests", {}).items():
      pp = q["per_phase"]
      oc = q["by_outcome"]
      row = (
          f"| {r['label']} | {source} | {q['total_gets']} | {pp.get('init', {}).get('gets', 0)} |"
          f" {pp.get('first_batch', {}).get('gets', 0)} | {pp.get('warmup', {}).get('gets', 0)} |"
          f" {pp.get('steady', {}).get('gets', 0)} | {_fmt(q['steady_gets_per_step']['mean'], 2)} |"
          f" {q['startup_peak_1s_qps']} | {q['peak_1s_qps']} | {oc.get('throttled', 0)} |"
          f" {oc.get('unavailable', 0)} | {oc.get('cancelled', 0)} | {q['bytes_received'] / 2**20:.2f} |"
          f" {r.get('nic_rx_bytes', 0) / 2**20:.2f} |"
      )
      if show_delta:
        bq = base_reqs.get(source)
        if r is base and bq is not None:
          row += " Baseline | Baseline |"
        elif bq is not None:
          row += (
              f" {_fmt_delta(bq['total_gets'], q['total_gets'])} |"
              f" {_fmt_delta(bq['startup_peak_1s_qps'], q['startup_peak_1s_qps'])} |"
          )
        else:
          row += " - | - |"
      lines.append(row)

  lines += ["", "## Batch-order parity (SHA-256 over local shards)", ""]
  lines += [
      "| Run | Baseline | Status | Distinct streams | Per-host digests (first 12 hex) |",
      "|---|---|---|---|---|",
  ]
  for r in valid:
    pv = r.get("parity_vs_baseline", {"baseline": "-", "status": "-"})
    short = ", ".join(d[:12] for d in r.get("digests", []))
    lines.append(f"| {r['label']} | {pv['baseline']} | {pv['status']} | {r.get('distinct_streams', 0)} | {short} |")
  return "\n".join(lines) + "\n"


def _load_report(path: str) -> dict[str, Any]:
  expanded = _expand_input_paths([path])
  if not expanded:
    raise FileNotFoundError(f"No files matched {path!r}")
  payloads = [json.loads(_read_text(p)) for p in expanded]
  if len(payloads) > 1 or payloads[0].get("kind") == "host_report":
    return merge_host_reports(payloads)
  return payloads[0]


def compare_reports(report_paths: Sequence[str]) -> tuple[list[dict[str, Any]], str]:
  """Loads baseline + candidate reports, annotates parity, and returns `(runs, markdown)`."""
  all_runs: list[dict[str, Any]] = []
  for path in report_paths:
    stem = os.path.basename(path.rstrip("/")).removesuffix(".json")
    report = _load_report(path)
    runs = [dict(r) for r in report.get("runs", [])]
    for r in runs:
      if len(runs) == 1 and r.get("label") == "baseline":
        r["label"] = stem
      else:
        r["label"] = f"{stem}:{r['label']}"
      all_runs.append(r)
  baseline = next((r for r in all_runs if "error" not in r), None)
  check_parity(all_runs, baseline_run=baseline)
  return all_runs, render_markdown(all_runs, include_diff=True)


def create_parser() -> argparse.ArgumentParser:
  """Builds the top-level CLI parser with `run`, `merge`, and `compare` subcommands."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = parser.add_subparsers(dest="command", required=True)

  p_run = sub.add_parser("run", help="Run a single config or sweep on this machine.")
  g = p_run.add_argument_group("config and sweeps")
  g.add_argument("--maxtext_config", default="", help="Path to MaxText YAML config (default: base.yml).")
  g.add_argument("--set", action="append", default=[], metavar="K=V", help="Fixed MaxText override (repeatable).")
  g.add_argument("--sweep", action="append", default=[], metavar="K=V1,V2", help="MaxText sweep axis (repeatable).")
  g.add_argument("--env", action="append", default=[], metavar="K=V", help="Fixed env var override (repeatable).")
  g.add_argument("--sweep_env", action="append", default=[], metavar="K=V1,V2", help="Env var sweep axis (repeatable).")
  g.add_argument("--absl_flag", action="append", default=[], metavar="F=V", help="Fixed absl flag (repeatable).")
  g.add_argument(
      "--sweep_absl", action="append", default=[], metavar="F=V1,V2", help="absl flag sweep axis (repeatable)."
  )
  g.add_argument("--sweep_mode", choices=("ofat", "grid"), default="ofat")
  g.add_argument("--label", default="", help="Optional run label prefix.")

  g = p_run.add_argument_group("hardware and topology")
  g.add_argument("--hardware", choices=HARDWARE_CHOICES, default="cpu")
  g.add_argument("--devices_per_host", type=int, default=None, help="Devices/host (CPU virtual count; TPU/GPU check).")
  g.add_argument("--num_hosts", type=int, default=None, help="Total hosts (default 1 on CPU; auto on TPU).")
  g.add_argument("--host_id", type=int, default=None, help="This host's rank (0..num_hosts-1) for multi-VM runs.")
  g.add_argument("--coordinator_address", default="", help="HOST:PORT for multi-VM runs (or JAX_COORDINATOR_ADDRESS).")
  g.add_argument("--maxtext_src", default="", help="Path to another MaxText checkout's src/ directory.")
  g.add_argument("--python", default="", help="Python interpreter for host_worker.py (default: current Python).")

  g = p_run.add_argument_group("backend and measurement")
  g.add_argument("--backend", choices=("emulator", "gcs", "posix"), default="emulator")
  g.add_argument("--data_dir", default="", help="Emulator synthetic dataset directory (generated if missing).")
  g.add_argument("--num_shards", type=int, default=16)
  g.add_argument("--records_per_shard", type=int, default=256)
  g.add_argument("--warmup_steps", type=int, default=2)
  g.add_argument("--steps", type=int, default=10)
  g.add_argument("--target_step_time_s", type=float, default=0.0, help="Optional sleep to pace steps.")
  g.add_argument("--lockstep", type=_parse_bool, default=True)
  g.add_argument("--measure_mode", choices=("paired", "timing", "trace"), default="paired")
  g.add_argument("--emulator_client_trace", action="store_true")
  g.add_argument("--emulator_fail_every_n", type=int, default=0)
  g.add_argument("--emulator_fail_status", type=int, default=429)
  g.add_argument("--trace_root", default="")
  g.add_argument("--keep_traces", action="store_true")
  g.add_argument("--cloud_monitoring_project", default="")
  g.add_argument("--cloud_monitoring_delay_s", type=float, default=240.0)
  g.add_argument("--gcsfuse_metrics_url", default="")
  g.add_argument("--gcsfuse_metric", default="gcs_request_count")
  g.add_argument("--host_timeout_s", type=float, default=3600.0)

  g = p_run.add_argument_group("output")
  g.add_argument("--output_json", default="", help="Local or gs:// JSON path (supports {host_id} in multi-VM mode).")
  g.add_argument("--output_markdown", default="")

  p_merge = sub.add_parser("merge", help="Merge per-host JSON files from a multi-host run.")
  p_merge.add_argument("inputs", nargs="+", help="Host JSON paths, globs, or directories (local or gs://).")
  p_merge.add_argument("--output_json", required=True)
  p_merge.add_argument("--output_markdown", default="")

  p_cmp = sub.add_parser("compare", help="Compare a baseline report against one or more candidate reports.")
  p_cmp.add_argument("baseline", help="Baseline JSON report or host directory.")
  p_cmp.add_argument("candidates", nargs="+", help="Candidate JSON reports or host directories.")
  p_cmp.add_argument("--output_markdown", default="")
  p_cmp.add_argument("--fail_on_parity_mismatch", action="store_true")

  return parser


def main(argv: Sequence[str] | None = None) -> int:
  args = create_parser().parse_args(list(argv[1:]) if argv is not None else None)
  if args.command == "run":
    report = run_benchmark(args)
    if report["kind"] == "cluster_report":
      md = render_markdown(report["runs"])
      print(md)
      if args.output_json:
        _write_text(args.output_json, json.dumps(report, indent=2, default=str))
      if args.output_markdown:
        _write_text(args.output_markdown, md)
    else:
      hid = report["host_id"]
      if args.output_json:
        out_path = args.output_json.format(host_id=hid)
        _write_text(out_path, json.dumps(report, indent=2, default=str))
        print(f"Wrote host {hid} report to {out_path} ({len(report['runs'])} run(s)).")
      else:
        print(f"Finished host {hid} ({len(report['runs'])} run(s); pass --output_json to save).")
    return 1 if any("error" in r for r in report["runs"]) else 0

  if args.command == "merge":
    paths = _expand_input_paths(args.inputs)
    if not paths:
      raise FileNotFoundError(f"No files matched {args.inputs!r}")
    host_reports = [json.loads(_read_text(p)) for p in paths]
    report = merge_host_reports(host_reports)
    md = render_markdown(report["runs"])
    print(md)
    _write_text(args.output_json, json.dumps(report, indent=2, default=str))
    if args.output_markdown:
      _write_text(args.output_markdown, md)
    return 1 if any("error" in r for r in report["runs"]) else 0

  runs, md = compare_reports([args.baseline, *args.candidates])
  print(md)
  if args.output_markdown:
    _write_text(args.output_markdown, md)
  if args.fail_on_parity_mismatch and any(r.get("parity_vs_baseline", {}).get("status") == "MISMATCH" for r in runs):
    return 1
  return 0
