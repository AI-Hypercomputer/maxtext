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

"""Per-host worker entry point for `benchmark_qps.py`.

Launched as a subprocess by `qps_runner.py` with a temporary `sitecustomize.py`
on `PYTHONPATH` so the host process and any spawned Grain `mp_prefetch` workers
automatically redirect C++ GCS client logs and parse extra `absl` flags before
initializing any GCS client.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Mapping, Sequence

from benchmarks.input_pipeline import gcs_trace

_TRACKED_PACKAGES = ("array-record", "grain", "grain-nightly", "jax", "jaxlib", "numpy")


def _write_json(path: str, payload: Mapping[str, Any]) -> None:
  """Writes `payload` as formatted JSON to a local path or `gs://` URI."""
  text = json.dumps(payload, indent=2, default=str)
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


def _package_versions() -> dict[str, str]:
  versions: dict[str, str] = {}
  for pkg in _TRACKED_PACKAGES:
    try:
      versions[pkg] = importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
      continue
  return versions


def _git_info(path: str) -> tuple[str, bool | None]:
  """Returns `(commit_sha, is_dirty)` for the git repo containing `path`, or `('', None)`."""
  cwd = os.path.dirname(os.path.abspath(path))
  try:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
    ).strip()
    return sha, bool(status)
  except (OSError, subprocess.SubprocessError):
    return "", None


def _default_tokenizer(name: str = "tokenizer.default") -> str:
  from maxtext.utils import globals as mt_globals  # pylint: disable=import-outside-toplevel

  for root in (mt_globals.MAXTEXT_ASSETS_ROOT, os.path.join(mt_globals.MAXTEXT_PKG_DIR, "assets")):
    candidate = os.path.join(root, "tokenizers", name)
    if os.path.exists(candidate):
      return candidate
  raise FileNotFoundError(f"Bundled tokenizer {name!r} not found; pass --set tokenizer_path=...")


def _packed_docs(batch: Mapping[str, Any]) -> int:
  """Counts local examples/packed documents without triggering cross-host `jax.Array` gathers."""
  import numpy as np  # pylint: disable=import-outside-toplevel

  key = "inputs_segmentation" if "inputs_segmentation" in batch else "inputs"
  val = batch[key]
  if hasattr(val, "addressable_shards"):
    seen: set[Any] = set()
    total = 0
    for shard in sorted(val.addressable_shards, key=lambda s: s.device.id):
      if shard.index in seen:
        continue
      seen.add(shard.index)
      arr = np.asarray(shard.data)
      total += int(np.sum(np.max(arr, axis=-1))) if key == "inputs_segmentation" else int(arr.shape[0])
    return total
  arr = np.asarray(val)
  return int(np.sum(np.max(arr, axis=-1))) if key == "inputs_segmentation" else int(arr.shape[0])


def _bounded_close(it: Any, timeout_s: float = 10.0) -> bool:
  """Closes an iterator within `timeout_s`; returns True if close is still stuck."""
  if it is None or not hasattr(it, "close"):
    return False
  closer = threading.Thread(target=it.close, daemon=True)
  closer.start()
  closer.join(timeout_s)
  return closer.is_alive()


def _init_distributed(spec: Mapping[str, Any], jax_mod: Any) -> tuple[int, int]:
  """Initializes `jax.distributed` when running multi-host and returns `(host_id, num_hosts)`."""
  hardware = spec["hardware"]
  coord = spec.get("coordinator_address") or ""
  num_hosts = spec.get("num_hosts")
  host_id = spec.get("host_id")

  if hardware == "cpu":
    if num_hosts is not None and num_hosts > 1:
      jax_mod.distributed.initialize(
          coordinator_address=coord,
          num_processes=int(num_hosts),
          process_id=int(host_id),
      )
      return int(jax_mod.process_index()), int(jax_mod.process_count())
    return int(host_id or 0), int(num_hosts or 1)

  if hardware == "tpu":
    if coord:
      kwargs: dict[str, Any] = {"coordinator_address": coord}
      if num_hosts is not None:
        kwargs["num_processes"] = int(num_hosts)
      if host_id is not None:
        kwargs["process_id"] = int(host_id)
      jax_mod.distributed.initialize(**kwargs)
    elif not jax_mod.distributed.is_initialized() and num_hosts != 1:
      jax_mod.distributed.initialize()
    return int(jax_mod.process_index()), int(jax_mod.process_count())

  if coord:
    jax_mod.distributed.initialize(
        coordinator_address=coord,
        num_processes=int(num_hosts),
        process_id=int(host_id),
    )
  elif os.environ.get("JAX_COORDINATOR_IP"):
    jax_mod.distributed.initialize(
        coordinator_address=f"{os.environ['JAX_COORDINATOR_IP']}:{os.environ['JAX_COORDINATOR_PORT']}",
        num_processes=int(os.environ["NNODES"]),
        process_id=int(os.environ["NODE_RANK"]),
    )
  elif not jax_mod.distributed.is_initialized() and (
      hardware == "gpu_multiprocess" or (num_hosts is not None and num_hosts > 1) or os.environ.get("SLURM_PROCID")
  ):
    jax_mod.distributed.initialize()
  return int(jax_mod.process_index()), int(jax_mod.process_count())


def _build_pyconfig(spec: Mapping[str, Any]) -> tuple[Any, str]:
  """Initializes MaxText `pyconfig` using `spec['maxtext_config']` and user overrides."""
  from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
  from maxtext.utils import globals as mt_globals  # pylint: disable=import-outside-toplevel

  overrides: Mapping[str, str] = spec.get("maxtext_overrides", {})
  config_path = spec.get("maxtext_config") or os.path.join(mt_globals.MAXTEXT_CONFIGS_DIR, "base.yml")
  defaults = {
      "run_name": "qps_bench",
      "dataset_type": "grain",
      "grain_file_type": "arrayrecord",
      "enable_checkpointing": "False",
      "eval_interval": "-1",
      "num_epoch": "1000",
      "per_device_batch_size": "4",
  }
  argv = ["", config_path]
  for k, v in defaults.items():
    if k not in overrides:
      argv.append(f"{k}={v}")
  if "tokenizer_path" not in overrides and str(overrides.get("tokenize_train_data", "True")).lower() != "false":
    argv.append(f"tokenizer_path={_default_tokenizer()}")
  for k, v in overrides.items():
    argv.append(f"{k}={v}")
  # The worker owns jax.distributed initialization and hardware selection.
  argv.append("skip_jax_distributed_system=True")
  argv.append(f"hardware={spec['hardware']}")
  return pyconfig.initialize(argv), config_path


def validate_devices_per_host(hardware: str, requested_devices: int | None, local_devices: int) -> None:
  """Ensures explicit `--devices_per_host` matches physical devices on TPU/GPU."""
  if requested_devices is not None and hardware != "cpu" and local_devices != int(requested_devices):
    raise ValueError(
        f"--devices_per_host={requested_devices} does not match jax.local_device_count()={local_devices} on "
        f"hardware={hardware}. Set CUDA_VISIBLE_DEVICES / TPU_VISIBLE_CHIPS, or use --hardware=cpu "
        "to simulate virtual devices."
    )


def _build_mesh(config: Any, jax_mod: Any):
  """Builds a JAX `Mesh` without importing `maxtext_utils` (which pulls in checkpointing)."""
  from jax.experimental import mesh_utils  # pylint: disable=import-outside-toplevel
  from maxtext.utils import max_utils  # pylint: disable=import-outside-toplevel

  devices = jax_mod.devices()
  num_slices = int(config.num_slices)
  ici = max_utils.fill_unspecified_mesh_axes(config.ici_parallelism.copy(), len(devices) // num_slices, "ICI")
  if num_slices > 1:
    dcn = max_utils.fill_unspecified_mesh_axes(config.dcn_parallelism.copy(), num_slices, "DCN")
    dev_mesh = mesh_utils.create_hybrid_device_mesh(ici, dcn, devices)
  else:
    dev_mesh = mesh_utils.create_device_mesh(ici, devices)
  return jax_mod.sharding.Mesh(dev_mesh, config.mesh_axes), len(devices)


def run_worker(spec: Mapping[str, Any]) -> dict[str, Any]:
  """Runs one benchmark pass on this host and returns its serializable result dict."""
  import jax  # pylint: disable=import-outside-toplevel
  from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel
  import maxtext  # pylint: disable=import-outside-toplevel
  from maxtext.input_pipeline import input_pipeline_interface  # pylint: disable=import-outside-toplevel

  host_id, num_hosts = _init_distributed(spec, jax)
  local_devices = int(jax.local_device_count())
  validate_devices_per_host(spec["hardware"], spec.get("devices_per_host"), local_devices)

  config, config_path = _build_pyconfig(spec)
  mesh, total_devices = _build_mesh(config, jax)

  digest = gcs_trace.RecordOrderDigest()
  proc_before = gcs_trace.read_process_tree_stats()
  net_before = gcs_trace.read_net_dev()
  if num_hosts > 1:
    multihost_utils.sync_global_devices("qps_bench_start")
  origin_ts = time.time()

  init_start = time.time()
  train_it, _ = input_pipeline_interface.create_data_iterator(config, mesh)
  init_end = time.time()

  first_batch = next(train_it)
  digest.update(first_batch)
  docs_first = _packed_docs(first_batch)
  first_batch_end = time.time()

  lockstep = bool(spec.get("lockstep", True))
  target_step_time_s = float(spec.get("target_step_time_s", 0.0))
  warmup_steps = int(spec.get("warmup_steps", 2))
  steps = int(spec.get("steps", 10))

  def _step(tag: str) -> tuple[float, int]:
    if lockstep and num_hosts > 1:
      multihost_utils.sync_global_devices(tag)
    t0 = time.perf_counter()
    batch = next(train_it)
    dt = time.perf_counter() - t0
    digest.update(batch)
    if target_step_time_s > dt:
      time.sleep(target_step_time_s - dt)
    return dt, _packed_docs(batch)

  for i in range(warmup_steps):
    _step(f"qps_bench_warmup_{i}")
  warmup_end = time.time()

  step_starts: list[float] = []
  latencies: list[float] = []
  docs_steady = 0
  for i in range(steps):
    step_starts.append(time.time())
    dt, n_docs = _step(f"qps_bench_step_{i}")
    latencies.append(dt)
    docs_steady += n_docs
  steady_end = time.time()

  net_after = gcs_trace.read_net_dev()
  proc_after = gcs_trace.read_process_tree_stats()

  marks_dict = {
      "init_start": init_start,
      "init_end": init_end,
      "first_batch_end": first_batch_end,
      "warmup_end": warmup_end,
      "steady_end": steady_end,
      "step_starts": step_starts,
  }
  maxtext_file = os.path.abspath(maxtext.__file__)
  git_sha, git_dirty = _git_info(maxtext_file)
  global_batch = int(getattr(config, "global_batch_size_to_load", config.per_device_batch_size * total_devices))
  result: dict[str, Any] = {
      "host_id": host_id,
      "num_hosts": num_hosts,
      "pid": os.getpid(),
      "traced": bool(spec.get("traced", False)),
      "origin_ts": origin_ts,
      "marks": marks_dict,
      "steps": steps,
      "warmup_steps": warmup_steps,
      "step_latencies_s": latencies,
      "packed_docs_first_batch": docs_first,
      "packed_docs_steady": docs_steady,
      "global_batch_size_to_load": global_batch,
      "local_batch_size": max(1, global_batch // max(1, num_hosts)),
      "digest": digest.hexdigest(),
      "digest_batches": digest.batches,
      "process_tree_after": proc_after,
      "process_tree_io_delta": {k: proc_after[k] - proc_before[k] for k in ("rchar", "syscr", "read_bytes")},
      "nic": gcs_trace.net_dev_delta(net_before, net_after),
      "metadata": {
          "packages": _package_versions(),
          "maxtext_file": maxtext_file,
          "maxtext_git_sha": git_sha,
          "maxtext_git_dirty": git_dirty,
          "python_version": platform.python_version(),
          "hostname": socket.gethostname(),
          "cpu_count": os.cpu_count(),
          "hardware": spec["hardware"],
          "devices_per_host": local_devices,
          "num_hosts": num_hosts,
          "maxtext_config": config_path,
          "maxtext_overrides": dict(spec.get("maxtext_overrides", {})),
          "env": dict(spec.get("env", {})),
          "absl_flags": dict(spec.get("absl_flags", {})),
      },
  }

  # Stop workers before parsing trace logs so in-flight worker logs are flushed
  # (requests after steady_end are tagged as teardown). Always write result_file
  # even if close() timed out, then hard-exit so stuck workers cannot hang exit.
  close_stuck = _bounded_close(train_it)

  trace_dir = spec.get("trace_dir") or ""
  if trace_dir and os.path.isdir(trace_dir):
    sys.stderr.flush()
    parsed = gcs_trace.parse_trace_dir(trace_dir, max_workers=1)
    # Normalize request host IDs to the resolved JAX process index (covers auto-discovered TPU hosts).
    for req in parsed.requests:
      req.host = host_id
    timeline = [(ts, host_id, n) for ts, _, n in parsed.http_bytes_timeline]
    marks = {host_id: gcs_trace.PhaseMarks(host=host_id, **marks_dict)}
    result["requests_client_trace"] = gcs_trace.summarize_requests(
        parsed.requests, marks, timeline, origin_ts_by_host={host_id: origin_ts}
    )
    result["client_trace_stats"] = {
        "files": len([f for f in os.listdir(trace_dir) if f.endswith(".clog")]),
        "records": parsed.records,
        "http_requests_seen": parsed.http_requests_seen,
        "grpc_requests_seen": parsed.grpc_requests_seen,
        "unmatched_http_requests": parsed.unmatched_http_requests,
    }

  result_file = spec["result_file"].format(host_id=host_id)
  _write_json(result_file, result)
  if close_stuck:
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # pylint: disable=protected-access
  if jax.distributed.is_initialized():
    jax.distributed.shutdown()
  return result


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--spec_file", required=True)
  args = parser.parse_args(list(argv[1:]) if argv is not None else None)
  with open(args.spec_file, "r", encoding="utf-8") as f:
    spec = json.load(f)
  try:
    run_worker(spec)
    return 0
  except BaseException as e:  # pylint: disable=broad-exception-caught
    host_id = spec.get("host_id") if spec.get("host_id") is not None else 0
    err = f"host {host_id}: {type(e).__name__}: {e}\n{traceback.format_exc()}"
    err_file = spec["result_file"].format(host_id=host_id)
    try:
      _write_json(err_file, {"host_id": host_id, "error": err})
    except Exception:  # pylint: disable=broad-exception-caught
      print(err, flush=True)
    return 1


if __name__ == "__main__":
  sys.exit(main(sys.argv))
