# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Trainer -> rollout-server weight hand-off through a flat checkpoint on local disk (/dev/shm).

The trainer writes ``{param key: array}`` (``save_flat_params``), where the key is the parameter's path in the MaxText
NNX state. The rollout server's worker loads it and assigns each array into its live model state by the same key
(``reload_into_runner``): both sides build the MaxText model with the same config, so the paths match; the vLLM wrapper
nests the MaxText model under ``model``, which the key normalization strips.
"""

from __future__ import annotations

import os
import time
from typing import Any

import jax
import numpy as np

_IGNORED = {"model", "value"}  # the vLLM wrapper's attribute and nnx's VariableState leaf attribute


def param_key(path) -> str:
  """A stable name for a leaf of an NNX state from its tree path, e.g. ``decoder.layers_0.mlp.wi_0.kernel``."""
  parts = []
  for entry in path:
    name = getattr(entry, "key", getattr(entry, "name", None))
    if name is None:
      name = str(entry)
    name = str(name)
    if name in _IGNORED:
      continue
    parts.append(name)
  return ".".join(parts)


def save_flat_params(params, path: str, dtype=np.float32) -> dict[str, Any]:
  """Writes the parameters as one ``.npz``-like directory of ``.npy`` files plus an index; returns stats."""
  os.makedirs(path, exist_ok=True)
  t0 = time.time()
  leaves = jax.tree_util.tree_flatten_with_path(params)[0]
  index = []
  total = 0
  for tree_path, leaf in leaves:
    value = getattr(leaf, "value", leaf)
    if not hasattr(value, "shape"):
      continue
    key = param_key(tree_path)
    arr = np.asarray(jax.device_get(value)).astype(dtype)
    np.save(os.path.join(path, key + ".npy"), arr)
    index.append(key)
    total += arr.nbytes
  with open(os.path.join(path, "INDEX"), "w", encoding="utf-8") as f:
    f.write("\n".join(index))
  return {"params": len(index), "bytes": total, "seconds": time.time() - t0}


def load_flat_params(path: str) -> dict[str, np.ndarray]:
  with open(os.path.join(path, "INDEX"), encoding="utf-8") as f:
    keys = [k for k in f.read().split("\n") if k]
  # no mmap: libtpu pins the host pages it DMAs from; file-backed pages that get unmapped later (``del flat``) were the
  # likely cause of the vfio DMA faults seen minutes after an in-place update
  return {k: np.load(os.path.join(path, k + ".npy")) for k in keys}


def reload_into_runner(worker, path: str) -> dict[str, Any]:
  """Runs inside the vLLM worker (collective_rpc): assigns the flat params into the runner's live NNX state, inside
  tpu_inference's weight-update session (the KV cache is freed first and reallocated after: an incoming set of weights
  would otherwise double peak HBM, and KV computed under the old weights is stale anyway)."""
  runner = worker.model_runner
  worker.synchronize_device()  # no in-flight device work while buffers are swapped
  # MAXTEXT_RL_FREE_KV=0 keeps the KV cache allocated across the swap (HBM permitting): re-allocating it may force the
  # runner to re-trace/compile its executables, which costs minutes per update on this workload
  free_kv = os.environ.get("MAXTEXT_RL_FREE_KV", "1") != "0"
  worker.start_weight_update(free_kv_cache=free_kv)
  try:
    result = _assign_flat_params(runner, path)
  finally:
    worker.finish_weight_update()
    worker.synchronize_device()
  # NOTE: do not call worker.reset_encoder_cache() here: the scheduler keeps its own encoder-cache bookkeeping and a
  # worker-only reset desyncs them ("Encoder cache miss" assertion on the next step). The server calls the engine-level
  # AsyncLLM.reset_encoder_cache() around the update instead.
  return result


def _assign_flat_params(runner, path: str) -> dict[str, Any]:
  """Loads flat numpy weights into the vLLM runner state in place."""
  state = runner.state
  flat = load_flat_params(path)
  leaves, treedef = jax.tree_util.tree_flatten_with_path(state)
  new_leaves = []
  loaded = missing = 0
  missing_keys: list[str] = []
  for tree_path, leaf in leaves:
    key = param_key(tree_path)
    if hasattr(leaf, "shape") and key in flat:
      src = flat[key]
      if tuple(src.shape) != tuple(leaf.shape):
        raise ValueError(f"shape mismatch for {key}: checkpoint {src.shape} vs model {leaf.shape}")
      host = np.array(src, dtype=leaf.dtype, copy=True)  # always a fresh, anonymous host buffer
      new_leaves.append(jax.device_put(host, leaf.sharding))
      loaded += 1
    else:
      if hasattr(leaf, "shape"):
        missing += 1
        if len(missing_keys) < 10:
          missing_keys.append(key)
      new_leaves.append(leaf)
  runner.state = jax.tree_util.tree_unflatten(treedef, new_leaves)
  runner.refresh_state_leaves()
  jax.block_until_ready(new_leaves)
  n_ckpt = len(flat)
  del flat
  return {"loaded": loaded, "missing": missing, "missing_examples": missing_keys, "checkpoint_params": n_ckpt}
