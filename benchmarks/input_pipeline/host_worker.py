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

Launched as a subprocess by `benchmark_qps.py` with a temporary `sitecustomize.py`
on `PYTHONPATH` so the host process and any spawned Grain `mp_prefetch` workers
automatically redirect C++ GCS client logs before initializing any GCS client.
"""

from __future__ import annotations

import argparse
import enum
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
from typing import Any, Callable, Mapping, Sequence

from benchmarks.input_pipeline import benchmark_qps_utils as qps_utils
from benchmarks.input_pipeline import gcs_trace

_TRACKED_PACKAGES = ("array-record", "grain", "grain-nightly", "jax", "jaxlib", "numpy")
_UNSUPPORTED_MESH_FIELDS = (
    "custom_mesh",
    "mesh_ring_axis",
    "optimize_mesh_for_tpu_v6e",
    "use_lineage",
    "subslice_shape",
)


def _write_json(path: str, payload: Mapping[str, Any]) -> None:
  """Writes `payload` as formatted JSON to a local path."""
  parent = os.path.dirname(os.path.abspath(path))
  if parent:
    os.makedirs(parent, exist_ok=True)
  with open(path, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, default=str)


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


def _is_false_bool(val: Any) -> bool:
  if isinstance(val, bool):
    return not val
  if isinstance(val, (int, float)):
    return val == 0
  return str(val).strip().lower() in ("false", "0", "no", "off")


def _resolve_yaml_file(path: str, configs_dir: str) -> str:
  if os.path.isfile(path):
    return path
  if path.startswith("src/maxtext/configs/"):
    candidate = os.path.join(configs_dir, path.removeprefix("src/maxtext/configs/"))
    if os.path.isfile(candidate):
      return candidate
  candidate = os.path.join(configs_dir, path)
  return candidate if os.path.isfile(candidate) else path


def _load_custom_yaml_values(config_path: str, configs_dir: str) -> dict[str, Any]:
  """Reads keys explicitly defined in a custom YAML and its `base_config` chain (excluding `base.yml`)."""
  import yaml  # pylint: disable=import-outside-toplevel

  base_yml_real = os.path.realpath(os.path.join(configs_dir, "base.yml"))
  visited: set[str] = set()

  def _walk(path: str) -> dict[str, Any]:
    resolved = _resolve_yaml_file(path, configs_dir)
    real = os.path.realpath(resolved)
    if real == base_yml_real or real in visited or not os.path.isfile(resolved):
      return {}
    visited.add(real)
    with open(resolved, "r", encoding="utf-8") as f:
      loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, Mapping):
      return {}
    merged: dict[str, Any] = {}
    parent_ref = loaded.get("base_config")
    if isinstance(parent_ref, str) and parent_ref:
      if os.path.isabs(parent_ref):
        parent_path = parent_ref
      else:
        parent_path = os.path.join(os.path.dirname(resolved), parent_ref)
        if not os.path.isfile(parent_path):
          parent_path = os.path.join(configs_dir, parent_ref)
      merged.update(_walk(parent_path))
    for k, v in loaded.items():
      if k != "base_config":
        merged[str(k)] = v
    return merged

  return _walk(config_path)


def _build_pyconfig_argv(
    spec: Mapping[str, Any],
    configs_dir: str,
    default_tokenizer_fn: Callable[[], str] = _default_tokenizer,
) -> tuple[list[str], str]:
  """Constructs `pyconfig.initialize` argv without clobbering keys defined in a custom YAML."""
  overrides: Mapping[str, str] = spec.get("maxtext_overrides", {})
  qps_utils.validate_maxtext_overrides(overrides)
  config_path = spec.get("maxtext_config") or os.path.join(configs_dir, "base.yml")
  custom_yaml = _load_custom_yaml_values(config_path, configs_dir)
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
    if k not in overrides and k not in custom_yaml:
      argv.append(f"{k}={v}")
  tokenize_val = overrides.get("tokenize_train_data", custom_yaml.get("tokenize_train_data", True))
  tok_type = str(overrides.get("tokenizer_type", custom_yaml.get("tokenizer_type", "sentencepiece"))).strip().lower()
  if (
      "tokenizer_path" not in overrides
      and "tokenizer_path" not in custom_yaml
      and not _is_false_bool(tokenize_val)
      and tok_type == "sentencepiece"
  ):
    argv.append(f"tokenizer_path={default_tokenizer_fn()}")
  for k, v in overrides.items():
    argv.append(f"{k}={v}")
  # The worker owns jax.distributed initialization and hardware selection.
  argv.append("skip_jax_distributed_system=True")
  argv.append(f"hardware={spec['hardware']}")
  return argv, config_path


def _build_pyconfig(spec: Mapping[str, Any]) -> tuple[Any, str]:
  """Initializes MaxText `pyconfig` using `spec['maxtext_config']` and user overrides."""
  from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
  from maxtext.utils import globals as mt_globals  # pylint: disable=import-outside-toplevel

  argv, config_path = _build_pyconfig_argv(spec, mt_globals.MAXTEXT_CONFIGS_DIR)
  return pyconfig.initialize(argv), config_path


def _normalize_order_value(val: Any) -> Any:
  if isinstance(val, enum.Enum):
    return _normalize_order_value(val.value)
  if isinstance(val, (tuple, list)):
    return [_normalize_order_value(x) for x in val]
  if isinstance(val, Mapping):
    return {str(k): _normalize_order_value(v) for k, v in sorted(val.items())}
  if isinstance(val, (bool, int, float, str)) or val is None:
    return val
  return str(val)


def _normalize_tokenizer_path(val: Any, assets_roots: Sequence[str]) -> Any:
  """Rewrites bundled MaxText asset paths relative to `<maxtext_assets>` for cross-worktree parity."""
  if not isinstance(val, str) or not val or "://" in val:
    return val
  real_val = os.path.realpath(val)
  for root in assets_roots:
    if not root:
      continue
    real_root = os.path.realpath(root)
    if real_val.startswith(real_root + os.sep):
      rel = os.path.relpath(real_val, real_root).replace(os.sep, "/")
      return f"<maxtext_assets>/{rel}"
  return val


def _extract_order_config(config: Any, mesh: Any, assets_roots: Sequence[str] = ()) -> dict[str, Any]:
  """Extracts resolved order-affecting config fields and mesh shape for parity keying."""
  # Use getattr with None default so older MaxText commits via --maxtext_src missing newer fields still work.
  order_cfg = {k: _normalize_order_value(getattr(config, k, None)) for k in qps_utils.ORDER_CONFIG_KEYS}
  order_cfg["tokenizer_path"] = _normalize_tokenizer_path(order_cfg["tokenizer_path"], assets_roots)
  order_cfg["mesh_shape"] = [int(d) for d in mesh.devices.shape]
  return order_cfg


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

  unsupported = [f"{k}={getattr(config, k)!r}" for k in _UNSUPPORTED_MESH_FIELDS if getattr(config, k, None)]
  if unsupported:
    raise ValueError(f"host_worker._build_mesh does not support mesh option(s): {', '.join(unsupported)}.")

  devices = jax_mod.devices()
  num_slices = int(config.num_slices)
  ici = max_utils.fill_unspecified_mesh_axes(config.ici_parallelism.copy(), len(devices) // num_slices, "ICI")
  # Allow older MaxText commits via --maxtext_src that may omit newer mesh fields.
  allow_split = bool(getattr(config, "allow_split_physical_axes", False))
  if num_slices > 1:
    dcn = max_utils.fill_unspecified_mesh_axes(config.dcn_parallelism.copy(), num_slices, "DCN")
    dev_mesh = mesh_utils.create_hybrid_device_mesh(ici, dcn, devices, allow_split_physical_axes=allow_split)
  elif allow_split:
    dev_mesh = mesh_utils.create_device_mesh(ici, devices, contiguous_submeshes=False, allow_split_physical_axes=True)
  else:
    dev_mesh = mesh_utils.create_device_mesh(ici, devices)
  return jax_mod.sharding.Mesh(dev_mesh, config.mesh_axes)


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
  mesh = _build_mesh(config, jax)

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
  first_batch_end = time.time()
  digest.update(first_batch)
  docs_first = _packed_docs(first_batch)

  target_step_time_s = float(spec["target_step_time_s"])
  warmup_steps = int(spec["warmup_steps"])
  steps = int(spec["steps"])

  def _step(tag: str) -> tuple[float, int]:
    if num_hosts > 1:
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
  from maxtext.utils import globals as mt_globals  # pylint: disable=import-outside-toplevel

  maxtext_file = os.path.abspath(maxtext.__file__)
  git_sha, git_dirty = _git_info(maxtext_file)
  global_batch = int(config.global_batch_size_to_load)
  assets_roots = (
      mt_globals.MAXTEXT_ASSETS_ROOT,
      os.path.join(os.path.dirname(maxtext_file), "assets"),
  )
  result: dict[str, Any] = {
      "host_id": host_id,
      "num_hosts": num_hosts,
      "pid": os.getpid(),
      "traced": bool(spec["traced"]),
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
          "order_config": _extract_order_config(config, mesh, assets_roots=assets_roots),
          "env": dict(spec.get("env", {})),
      },
  }

  # Stop workers before parsing trace logs so in-flight worker logs are flushed
  # (requests after steady_end are tagged as teardown). Always write result_file
  # even if close() timed out, then hard-exit so stuck workers cannot hang exit.
  close_stuck = _bounded_close(train_it)

  trace_dir = spec.get("trace_dir") or ""
  if trace_dir and os.path.isdir(trace_dir):
    sys.stderr.flush()
    parsed = gcs_trace.parse_trace_dir(trace_dir)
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

  _write_json(spec["result_file"], result)
  # Shut down JAX distributed before any hard exit so rank 0 does not tear down
  # the coordination service while peer hosts are still closing/parsing traces.
  if jax.distributed.is_initialized():
    jax.distributed.shutdown()
  if close_stuck:
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # pylint: disable=protected-access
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
  except Exception as e:  # pylint: disable=broad-exception-caught
    host_id = spec.get("host_id") if spec.get("host_id") is not None else 0
    err = f"host {host_id}: {type(e).__name__}: {e}\n{traceback.format_exc()}"
    try:
      _write_json(spec["result_file"], {"host_id": host_id, "error": err})
    except Exception:  # pylint: disable=broad-exception-caught
      print(err, flush=True)
    return 1


if __name__ == "__main__":
  sys.exit(main(sys.argv))
