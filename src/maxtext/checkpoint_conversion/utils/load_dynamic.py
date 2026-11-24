# Copyright 2023–2025 Google LLC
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

"""Dynamic loading of HuggingFace checkpoints during training/eval workloads directly in the target format.

This module allows loading HuggingFace checkpoints (in Safetensors format)
directly during MaxText training or evaluation runs, performing on-the-fly sharded
restore and CPU/TPU transformations. This avoids offline pre-conversion steps
and prevents host OOM.

By default the whole checkpoint is read (`load_sharded_hf_state`) and then converted
(`transform_hf_state_to_mt_state`), so HBM holds the HF checkpoint and the MaxText weights at
once. With `safetensors_dynamic_streaming=True` (experimental) the checkpoint is instead streamed
a few decoder layers at a time (see `hf_streaming_load`): each read call's tensors (about 4 GiB
per host) are read straight into HBM, converted on the TPU chips, and written into the sharded
MaxText weights.

Usage:
  To load Hugging Face checkpoints directly, configure the following flags:
  1. `source_checkpoint_layout`: Set to `"safetensors_dynamic"`.
  2. `load_parameters_path`: Set to the source path of the Hugging Face checkpoint.
  3. Optional: `safetensors_dynamic_streaming=True` to stream the checkpoint layer by layer.

Examples:
  A. Load from a Google Cloud Storage (GCS) directory containing `.safetensors`:
     ```
     python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
         run_name=my_run \
         model_name=llama3.1-8b \
         source_checkpoint_layout="safetensors_dynamic" \
         load_parameters_path="gs://my-bucket/path/to/safetensors_directory/"
     ```

  B. Load directly from the Hugging Face Hub (automatically cached to GCS). The repo must match
     `model_name`:
     ```
     python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
         run_name=my_run \
         model_name=llama3.1-8b \
         source_checkpoint_layout="safetensors_dynamic" \
         load_parameters_path="hf://meta-llama/Llama-3.1-8B" \
         base_output_directory="gs://my-bucket/output/"
     ```

  C. Load from the Hugging Face Hub repo listed in `HF_IDS[model_name]`. Leave
     `load_parameters_path` unset (or pass `load_parameters_path=""` to clear a YAML value).
     ```
     python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
         run_name=my_run \
         model_name=llama3.1-8b \
         source_checkpoint_layout="safetensors_dynamic" \
         base_output_directory="gs://my-bucket/output"
     ```

Note:
  - Weights from the Hugging Face Hub are cached under `<base_output_directory>/hf_cache/`, so
    `base_output_directory` must start with "gs://".
  - `hf_access_token` (or the `HF_TOKEN` environment variable) is required when downloading gated models.
  - Loaded weights use `weight_dtype`, regardless of the checkpoint dtype.
  - Both training (`load_state_if_possible`) and NNX `model_creation_utils.from_pretrained` support this layout.
  - The Pathways backend (`enable_single_controller=True`) is not supported.
"""

import collections
import concurrent.futures
import contextlib
import functools
import importlib.util
import json
import multiprocessing
import os
import random
import time

from etils.epath import backend as epath_backend
from etils.epath import gpath
from flax import nnx
import flax.traverse_util
import huggingface_hub
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from maxtext.checkpoint_conversion.utils import hf_model_configs
from maxtext.checkpoint_conversion.utils import hf_streaming_load
from maxtext.checkpoint_conversion.utils import param_mapping
from maxtext.checkpoint_conversion.utils import tensor_handling
from maxtext.common.gcloud_stub import gcs_storage
from maxtext.utils import gcs_utils
from maxtext.utils import globals as maxtext_globals
from maxtext.utils import max_logging
import numpy as np
from orbax.checkpoint import v1 as ocp_v1
from orbax.checkpoint._src.arrays import sharding as sharding_utils


# Route GCS through the decoupling helper so this module imports cleanly in
# decoupled environments where google-cloud-storage is intentionally absent.
storage = gcs_storage()

HF_MODEL_CONFIGS = hf_model_configs.HF_MODEL_CONFIGS
get_hf_loading_function = tensor_handling.get_hf_loading_function


def build_gcs_cache_worker(fpath, gcs_cache_dir, hf_access_token):
  """Caches a file from Hugging Face to a GCS bucket cache directory.

  Args:
    fpath: The full remote file path on the Hugging Face virtual file system
      (e.g., "meta-llama/Meta-Llama-3-8B/model-00001-of-00004.safetensors").
    gcs_cache_dir: The destination directory in GCS.
    hf_access_token: The access token for Hugging Face.
  """
  fs = huggingface_hub.HfFileSystem(token=hf_access_token)
  time.sleep(random.uniform(0.0, 5.0))

  bucket_name, blob_prefix = gcs_utils.parse_gcs_bucket_and_prefix(gcs_cache_dir)
  blob_name = os.path.join(blob_prefix, os.path.basename(fpath))

  storage_client = storage.Client()
  bucket = storage_client.bucket(bucket_name)
  blob = bucket.blob(blob_name)

  if blob.exists():
    max_logging.log(f"[Worker] Cache hit for {os.path.basename(fpath)}.")
    return

  t0 = time.time()
  max_retries = 5
  for attempt in range(max_retries):
    try:
      with fs.open(fpath, "rb") as remote_f:
        blob.chunk_size = 1024 * 1024 * 32  # 32MB chunks
        blob.upload_from_file(remote_f, client=storage_client)
      print(
          f"[Worker] Cached {os.path.basename(fpath)} in" f" {time.time() - t0:.1f}s",
          flush=True,
      )
      break
    except Exception as e:  # pylint: disable=broad-exception-caught
      if attempt < max_retries - 1:
        max_logging.log(
            f"Error fetching {fpath} to GCS: {e}. Retrying in 15 seconds..." f" (Attempt {attempt+1}/{max_retries})"
        )
        time.sleep(15)
      else:
        max_logging.log(f"Failed to fetch {fpath} to GCS after {max_retries} attempts.")
        raise


def _hub_files_to_cache(fs, repo_id):
  """The files of an HF Hub repo to copy to the GCS cache: the safetensors, and config.json if there is one.

  config.json's `quantization_config` decides how the mappings read the tensors.
  """
  files = list(fs.glob(f"{repo_id}/*.safetensors"))
  if fs.exists(f"{repo_id}/config.json"):
    files.append(f"{repo_id}/config.json")
  return files


# `_checkpoint_quantization_config` result for a checkpoint whose config.json has no `quantization_config`.
_NOT_QUANTIZED = "not quantized"


def _checkpoint_quantization_config(path):
  """The `quantization_config` in the checkpoint's own config.json.

  Returns the dict (possibly empty), `_NOT_QUANTIZED` if config.json has none, or None if the checkpoint
  has no config.json. Any other error reading it raises: every host reads config.json on its own, and a
  host that fell back to the stock config would build different mappings than the others and hang them.
  """
  if not path:
    return None
  from etils import epath  # pylint: disable=import-outside-toplevel

  config_path = epath.Path(path) / "config.json"
  if not config_path.exists():
    return None
  config = json.loads(config_path.read_text())
  for section in (config, config.get("text_config") or {}):
    if isinstance(section.get("quantization_config"), dict):
      return section["quantization_config"]
  return _NOT_QUANTIZED


def get_hf_config_and_mappings(maxtext_config, path=None):
  """Gets HF config and parameter mapping based on the MaxText config.

  If the checkpoint at `path` has a config.json, its `quantization_config` (or its absence) overrides the stock
  config's, so mappings that dequantize on load follow the checkpoint actually being read.
  """
  model_key = maxtext_config.model_name
  if "-Instruct" in model_key:
    model_key = model_key.replace("-Instruct", "")
  hf_config_obj = HF_MODEL_CONFIGS[model_key]
  hf_config_dict = hf_config_obj.to_dict()
  quantization_config = _checkpoint_quantization_config(path)
  if quantization_config == _NOT_QUANTIZED:
    # Drop the stock config's: hooks read it with `config.get("quantization_config", {})`.
    hf_config_dict.pop("quantization_config", None)
    if isinstance(hf_config_dict.get("text_config"), dict):
      hf_config_dict["text_config"].pop("quantization_config", None)
  elif quantization_config is not None:
    hf_config_dict["quantization_config"] = quantization_config

  param_map_mt_to_hf = param_mapping.PARAM_MAPPING[model_key](
      hf_config_dict, maxtext_config, scan_layers=maxtext_config.scan_layers
  )
  hook_fn_map_mt = param_mapping.HOOK_FNS[model_key](
      hf_config_dict, maxtext_config, scan_layers=maxtext_config.scan_layers, saving_to_hf=False
  )
  return param_map_mt_to_hf, hook_fn_map_mt


def _leading_axis_shardings(abstract_state, devices, num_groups=None):
  """Shards each tensor along its leading axis only, so each process reads one contiguous byte range.

  A safetensors tensor is stored row-major, so a shard is contiguous in the file only if it splits the
  leading axis alone. A sharding that splits an inner axis makes every process read many small strided
  ranges, and Orbax then reads whole file spans instead: each host reads almost the whole checkpoint.

  Each leading axis is split across all devices if it divides evenly, else across processes (copies on a
  process's local devices), else not at all (only small tensors such as norms and routers in practice).

  Args:
    abstract_state: Tree of `jax.ShapeDtypeStruct` from the checkpoint metadata.
    devices: All devices.
    num_groups: If set, splits the devices into this many groups by id instead of one per process. For
      tests on one process.

  Returns:
    A tree of `NamedSharding` matching `abstract_state`.
  """
  if num_groups is None:
    by_process = {}
    for device in devices:
      by_process.setdefault(device.process_index, []).append(device)
    groups = [sorted(group, key=lambda d: d.id) for _, group in sorted(by_process.items())]
  else:
    ordered = sorted(devices, key=lambda d: d.id)
    size = len(ordered) // num_groups
    groups = [ordered[i * size : (i + 1) * size] for i in range(num_groups)]
  if len({len(group) for group in groups}) != 1 or sum(map(len, groups)) != len(devices):
    raise ValueError(f"Cannot split {len(devices)} devices into {len(groups)} groups of equal size.")
  mesh = Mesh(np.array(groups), ("process", "local"))
  num_processes, num_local = mesh.devices.shape

  def leading_axis_sharding(sds):
    rows = sds.shape[0] if sds.shape else 1
    if rows % (num_processes * num_local) == 0:
      return NamedSharding(mesh, PartitionSpec(("process", "local")))
    if rows % num_processes == 0:
      return NamedSharding(mesh, PartitionSpec("process"))
    return NamedSharding(mesh, PartitionSpec())

  return jax.tree.map(leading_axis_sharding, abstract_state)


@contextlib.contextmanager
def _no_gcs_read_ahead():
  """Makes gcsfs read only the requested bytes of a `gs://` file within this context.

  Orbax reads each byte range through `epath`, whose `gs://` backend (gcsfs) also reads `default_block_size`
  (5 MiB) ahead. Each host reads one range per tensor, so a host of DeepSeek-V3 on 128 hosts needed about
  230 KB per tensor but downloaded 5.3 MB. The class attribute is set because gcsfs instances are cached per
  thread and Orbax opens files from worker threads. Writes still use blocks of at least 256 KiB.
  """
  try:
    import gcsfs  # pylint: disable=import-outside-toplevel
  except ImportError:
    yield
    return
  block_size = gcsfs.GCSFileSystem.default_block_size
  gcsfs.GCSFileSystem.default_block_size = 0
  try:
    yield
  finally:
    gcsfs.GCSFileSystem.default_block_size = block_size


# tf.io.gfile reads `gs://` files through a buffer of this size (`GCS_READ_CACHE_BLOCK_SIZE_MB`).
_TF_GCS_BUFFER_BYTES = 64 << 20


class _GcsRangeFile:
  """A `gs://` file opened for reading, which reads small ranges with gcsfs and others with etils' default backend.

  If TensorFlow is installed, etils opens `gs://` files with `tf.io.gfile`. A read smaller than its 64 MiB buffer
  fills the buffer, which stays until the file is closed, and Orbax opens the file again for each byte range. A host
  that needs one small range of each of thousands of tensors (fine-grained MoE on many hosts) then downloads up to
  64 MiB per range and holds many such buffers at once. A small range is instead fetched with one gcsfs request for
  exactly its bytes. A range of at least the buffer size is not over-read by `tf.io.gfile`, which reads it about 3
  times faster than gcsfs (llama3.1-70b on one v5p host: 169 s against 536 s), so such ranges keep the default backend.
  """

  def __init__(self, path: str, default_backend):
    self._path = path
    self._default_backend = default_backend
    self._offset = 0

  def __enter__(self):
    return self

  def __exit__(self, *unused_exc_info):
    return False

  def close(self):
    pass

  def tell(self) -> int:
    return self._offset

  def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
    if whence != os.SEEK_SET:
      raise ValueError(f"Only os.SEEK_SET is supported, got whence={whence}.")
    self._offset = offset
    return offset

  def read(self, n: int | None = -1) -> bytes:
    """Reads `n` bytes from the current offset, or up to the end of the file if `n` is None or negative."""
    if n is None:
      n = -1
    if 0 <= n < _TF_GCS_BUFFER_BYTES:
      # `cat_file` needs no open file, whose metadata request would double the requests of a small range.
      fs = epath_backend.fsspec_backend.fs(self._path)
      data = fs.cat_file(self._path, start=self._offset, end=self._offset + n) if n else b""
    else:
      with self._default_backend.open(self._path, "rb") as f:
        f.seek(self._offset)
        data = f.read(n)
    self._offset += len(data)
    return data


class _GcsfsPath(gpath.PosixGPath):
  """A `gs://` path whose files are read through `_GcsRangeFile`."""

  def open(self, mode="r", **kwargs):
    if mode != "rb":
      return super().open(mode, **kwargs)
    return _GcsRangeFile(self._path_str, self._backend)


def load_sharded_hf_state(path, num_groups=None):
  """Loads HF state sharded across the TPU mesh to avoid host OOM.

  On one process, each tensor is sharded as much as possible. On several processes, each tensor is
  sharded along its leading axis only; see `_leading_axis_shardings`.

  This holds the whole HF checkpoint in HBM at once. With `safetensors_dynamic_streaming=True`,
  `load_safetensors_dynamic_state` streams it with `hf_streaming_load` instead.

  Args:
    path: A directory path (either local or GCS starting with gs://) containing
      the .safetensors files (e.g., "gs://my-bucket/hf_cache/model_id" or
      "/path/to/safetensors_directory/"). If a Hugging Face Hub ID was used,
      it should already be cached/downloaded to GCS before calling this
      function.
    num_groups: If set, shards as on several processes, with the devices split into this many groups by
      id. For tests on one process.

  Returns:
    The loaded Hugging Face state dictionary mapping parameter names to
    JAX arrays.
  """
  t0 = time.time()
  multi_process = num_groups is not None or jax.process_count() > 1
  # Leading-axis shards are contiguous, so never read whole spans: with more than 1024 tensors in a file
  # (fine-grained MoE), Orbax's automatic choice would otherwise read whole spans again.
  safetensors_options = ocp_v1.options.SafetensorsOptions(max_over_read_ratio=1.0) if multi_process else None
  use_gcsfs = str(path).startswith("gs://") and importlib.util.find_spec("gcsfs") is not None
  file_options = ocp_v1.options.FileOptions(path_class=_GcsfsPath) if use_gcsfs else None
  context = ocp_v1.Context(
      checkpoint_layout=ocp_v1.options.CheckpointLayout.SAFETENSORS,
      safetensors_options=safetensors_options,
      file_options=file_options,
  )
  with context:
    metadata = ocp_v1.pytree_metadata(path)
    simple_abstract_state = metadata.metadata

    # Distributed Sharded Download: Tell JAX to shard the HF Safetensors download
    # across the entire TPU mesh to avoid Host OOM.
    current_global_devices = jax.devices()
    if multi_process:
      shardings = _leading_axis_shardings(simple_abstract_state, current_global_devices, num_groups)
    else:
      shardings = sharding_utils.construct_maximal_shardings(simple_abstract_state, devices=current_global_devices)

    def combine_sharding(sds, single_sharding):
      return jax.ShapeDtypeStruct(shape=sds.shape, dtype=sds.dtype, sharding=single_sharding)

    sharded_abstract_state = jax.tree.map(combine_sharding, simple_abstract_state, shardings)

    max_logging.log("Reading raw Safetensors into memory (Distributed Sharded GCS Download)...")
    with _no_gcs_read_ahead():
      hf_state = ocp_v1.load_pytree(path, sharded_abstract_state)
    max_logging.log(f"load_sharded_hf_state took {time.time() - t0:.2f}s")
    return hf_state


# Prefix renames from the older multimodal checkpoint layout (e.g. `google/gemma-3-4b-it`) to the names
# transformers uses after loading, which the param mappings use. Same as transformers' llava renames.
_LEGACY_HF_PREFIXES = (
    ("language_model.model.", "model.language_model."),
    ("language_model.lm_head.", "lm_head."),
    ("vision_tower.", "model.vision_tower."),
    ("multi_modal_projector.", "model.multi_modal_projector."),
)


def _hf_keys_in(hf_source):
  """Yields every HF key in a (possibly nested) list or tuple of HF keys."""
  if isinstance(hf_source, (list, tuple)):
    for item in hf_source:
      yield from _hf_keys_in(item)
  else:
    yield hf_source


def rename_legacy_hf_keys(hf_state, param_map_mt_to_hf):
  """Renames HF tensors stored under a legacy prefix to the names the mapping uses.

  A tensor is renamed only if the mapping does not use its stored name but uses the renamed one, so
  checkpoints already in the mapping's layout are unchanged.
  """
  mapped = set(_hf_keys_in(list(param_map_mt_to_hf.values())))
  for key in [k for k in hf_state if k not in mapped]:
    for old, new in _LEGACY_HF_PREFIXES:
      if key.startswith(old) and new + key[len(old) :] in mapped:
        hf_state[new + key[len(old) :]] = hf_state.pop(key)
        break
  return hf_state


def transform_hf_state_to_mt_state(hf_state, target_tree, param_map_mt_to_hf, hook_fn_map_mt, maxtext_config):
  """Transforms HF state into MaxText state by applying param mappings and mathematical hooks.

  `hf_streaming_load` (used with `safetensors_dynamic_streaming=True`) must produce the same weights.
  """
  t0 = time.time()

  flat_target = flax.traverse_util.flatten_dict(target_tree, sep=".")
  flat_restored = flat_target.copy()

  mapped_count = 0
  keys_missed = []
  max_logging.log("Starting fast in-memory Distributed Transformations...")

  def target_name(mt_key):
    mt_name = mt_key.replace("params-", "").replace("-", ".")
    candidates = [mt_name, f"params.{mt_name}", mt_key.replace("-", ".")]
    # A key of another variable collection (DeepSeek `MoEBiasVar-...`, `Tid2EidVar-...`) names a
    # leaf that the weights state holds without the collection.
    if tensor_handling.is_variable_collection_key(mt_key):
      candidates.append(mt_key.partition("-")[2].replace("-", "."))
    return next((name for name in candidates if name in flat_target), None)

  # DeepSeek-V3 maps its gate bias both as a weight (`params-...`) and in `MoEBiasVar`, and both keys
  # name the same leaf. The collection key stacks it along the right axis, so the other is skipped.
  collection_targets = {
      target_name(k)
      for k in param_map_mt_to_hf
      if not isinstance(k, tuple) and tensor_handling.is_variable_collection_key(k)
  } - {None}

  active_entries = []
  for mt_key, hf_source in param_map_mt_to_hf.items():
    # A tuple of MaxText keys is a composite key: one HF source split into several leaves.
    mt_keys = mt_key if isinstance(mt_key, tuple) else (mt_key,)
    check_names = [target_name(k) for k in mt_keys]
    if None in check_names:
      keys_missed.extend(k.replace("params-", "").replace("-", ".") for k, n in zip(mt_keys, check_names) if n is None)
      continue
    if (
        not isinstance(mt_key, tuple)
        and not tensor_handling.is_variable_collection_key(mt_key)
        and check_names[0] in collection_targets
    ):
      continue
    active_entries.append((mt_key, check_names, hf_source))

  # An HF tensor may feed several MaxText leaves (gemma4 maps `experts.gate_up_proj` to both `wi_0`
  # and `wi_1`), so each tensor is dropped only after its last active use. Device buffers of HF tensors
  # popped for the last time are freed as soon as the hook or load has produced its output, so the result
  # and its inputs do not coexist in HBM; tensors a later leaf still needs stay in `hf_state`.
  remaining_uses = collections.Counter(
      key for _, _, hf_source in active_entries for key in _hf_keys_in([hf_source]) if key is not None
  )
  last_popped = []
  deferred_popped = []
  # HF keys whose device buffer was adopted zero-copy by an earlier restored leaf, mapped to those leaves.
  pinned = {}

  def tensor_getter(key):
    remaining_uses[key] -= 1
    if remaining_uses[key] <= 0:
      arr = hf_state.pop(key)
      if isinstance(arr, jax.Array) and key not in pinned:
        last_popped.append(arr)
      return arr
    return hf_state[key]

  for mt_key, check_names, hf_source in active_entries:
    leaves = [flat_target[name] for name in check_names]
    hook_fn = hook_fn_map_mt.get(mt_key)
    # A composite key with a stacked (list) source builds each of its leaves on its own (`num_parts`), so the
    # stacked composite never holds them all at once. A composite key with one source tensor (unscanned) loads its
    # leaves as one target and splits it below.
    num_parts = len(leaves) if isinstance(mt_key, tuple) and isinstance(hf_source, list) else 0
    if isinstance(mt_key, tuple):
      target_leaf = leaves[0] if num_parts else tensor_handling.composite_target_leaf(leaves)
      hook_fn = tensor_handling.composite_hook_fn(hook_fn, len(leaves))
    else:
      target_leaf = leaves[0]

    if hook_fn is not None:

      def _deleting_hook_fn(w, shape, _fn=hook_fn):
        res = tensor_handling.apply_hook_fns(w, shape, _fn)
        tensor_handling._delete_inputs(res, last_popped)  # pylint: disable=protected-access
        deferred_popped.extend(x for x in last_popped if not x.is_deleted())
        last_popped.clear()
        return res

      hook_fn = _deleting_hook_fn

    load_fn = get_hf_loading_function(
        hf_source,
        tensor_getter,
        hook_fn,
        target_leaf,
        maxtext_config,
        mt_key,
        num_parts=num_parts,
    )

    # Execute transformation and assign to flat_restored
    t_layer = time.time()
    loaded = load_fn()
    # A popped HF tensor may also be the loaded leaf itself, or share its buffer: _delete_inputs keeps those.
    deferred_popped.extend(last_popped)
    last_popped.clear()
    tensor_handling._delete_inputs(loaded if num_parts else [loaded], deferred_popped)  # pylint: disable=protected-access
    deferred_popped.clear()
    if isinstance(mt_key, tuple):
      if num_parts:
        parts = loaded
      else:
        keep = [hf_state[k] for k in _hf_keys_in([hf_source]) if k in hf_state]
        for k in _hf_keys_in([hf_source]):
          keep.extend(pinned.get(k, ()))
        parts = tensor_handling._split_parts(loaded, len(leaves), keep)  # pylint: disable=protected-access
        del keep
      del loaded
      for i, (name, leaf) in enumerate(zip(check_names, leaves)):
        part, parts[i] = parts[i], None
        if getattr(leaf, "sharding", None) is not None and getattr(part, "sharding", None) != leaf.sharding:
          part = tensor_handling._reshard(part, leaf.sharding, delete_input=True)  # pylint: disable=protected-access
        flat_restored[name] = part
    else:
      flat_restored[check_names[0]] = loaded
      if isinstance(loaded, jax.Array):
        for k in _hf_keys_in([hf_source]):
          if k in hf_state and tensor_handling._shares_buffer(loaded, hf_state[k]):  # pylint: disable=protected-access
            pinned.setdefault(k, []).append(loaded)

    max_logging.log(f"Transformed {', '.join(check_names)} from {hf_source} in {time.time() - t_layer:.4f}s")
    mapped_count += 1

  if mapped_count == 0:
    max_logging.log(f"All transformations missed! Sample missed mt_names: {keys_missed[:5]}")
    max_logging.log(f"Sample flat_target keys: {list(flat_target.keys())[:5]}")

  max_logging.log(f"Successfully mapped {mapped_count} parameters.")
  restored_params = flax.traverse_util.unflatten_dict(flat_restored, sep=".")

  restored_params = restored_params.get("params", restored_params)

  max_logging.log(f"transform_hf_state_to_mt_state took {time.time() - t0:.2f}s")

  return {"params": restored_params}


def load_safetensors_dynamic_state(path, abstract_params, maxtext_config):
  """Loads HF safetensors and converts them into MaxText weights on device.

  By default, reads every tensor sharded across `jax.devices()`, then maps, transforms and stacks the
  tensors into the target layout. With `maxtext_config.safetensors_dynamic_streaming`, streams the
  checkpoint a few decoder layers at a time instead (see `hf_streaming_load`).

  Args:
    path: The safetensors source: a `gs://` or local directory, or an HF repo ID with or without the
      `hf://` prefix. If empty, `HF_IDS[maxtext_config.model_name]` is used. An HF repo is first
      copied to `<base_output_directory>/hf_cache/` by host 0.
    abstract_params: The target weights: Linen's `params` collection or the NNX params state, not the
      full train state.
    maxtext_config: The MaxText config.

  Returns:
    A tuple `(None, {"params": weights})`. Each weight has the dtype and sharding of its leaf in
    `abstract_params`.

  Raises:
    ValueError: If `maxtext_config` is None, if `path` is empty and `HF_IDS` has no entry for the
      model, or if an HF repo is used without a `gs://` `base_output_directory`.
  """
  if maxtext_config is None:
    raise ValueError("maxtext_config must be provided for safetensors_dynamic loading.")

  model_name = maxtext_config.model_name

  if not path:
    # Use the exact name: -Instruct variants have their own HF_IDS entries, and stripping the suffix
    # would load the base model's weights.
    if model_name not in maxtext_globals.HF_IDS:
      raise ValueError(
          f"No HF repo for model_name={model_name} in HF_IDS; set load_parameters_path to the safetensors"
          " location (a gs:// or local directory, or hf://<repo>)."
      )
    path = maxtext_globals.HF_IDS[model_name]

  if path.startswith("hf://"):
    path = path[5:]

  if not path.startswith("gs://") and not os.path.isdir(path):
    repo_id = path
    host_id = jax.process_index()

    if hasattr(maxtext_config, "base_output_directory") and maxtext_config.base_output_directory.startswith("gs://"):
      gcs_cache_dir = f"{maxtext_config.base_output_directory.rstrip('/')}/hf_cache/{repo_id.replace('/', '_')}"
      path = gcs_cache_dir

      # Only Host 0 downloads to the shared GCS cache
      if host_id == 0:
        max_logging.log("Dynamic HF Hub Fast DL: Host 0 is downloading to shared GCS" f" Cache: {gcs_cache_dir}")
        t_gcs_start = time.time()
        # Only host 0 calls the HF API: anonymous calls from every host of a large job are rate-limited (HTTP 429).
        fs = huggingface_hub.HfFileSystem(token=maxtext_config.hf_access_token)
        if maxtext_config.safetensors_dynamic_streaming:
          files = _hub_files_to_cache(fs, repo_id)
        else:
          files = fs.glob(f"{repo_id}/*.safetensors")

        # List existing blobs to avoid spawning processes for already cached
        # files
        storage_client = storage.Client()
        bucket_name = gcs_cache_dir.replace("gs://", "").split("/", maxsplit=1)[0]
        blob_prefix = (
            gcs_cache_dir.replace("gs://", "").split("/", maxsplit=1)[1]
            if "/" in gcs_cache_dir.replace("gs://", "")
            else ""
        )

        existing_blobs = {blob.name for blob in storage_client.list_blobs(bucket_name, prefix=blob_prefix)}

        files_to_download = []
        for fpath in files:
          expected_blob_name = os.path.join(blob_prefix, os.path.basename(fpath))
          if expected_blob_name not in existing_blobs:
            files_to_download.append(fpath)

        if files_to_download:
          with concurrent.futures.ProcessPoolExecutor(
              max_workers=32, mp_context=multiprocessing.get_context("spawn")
          ) as executor:
            futures = [
                executor.submit(
                    build_gcs_cache_worker,
                    fpath,
                    gcs_cache_dir,
                    maxtext_config.hf_access_token,
                )
                for fpath in files_to_download
            ]

            while futures:
              done, futures = concurrent.futures.wait(futures, timeout=10)

              # Raise any exceptions if a worker failed
              for f in done:
                f.result()

        t_gcs_end = time.time()
        max_logging.log(
            f"GCS caching complete in {t_gcs_end - t_gcs_start:.2f}s."
            f" Downloaded {len(files_to_download)} missing files."
        )

      # Global barrier: all hosts wait for Host 0 to finish downloading to the
      # shared GCS bucket
      max_logging.log(f"Host {host_id} waiting for GCS cache at {gcs_cache_dir} to be" " populated by Host 0...")
      jax.experimental.multihost_utils.sync_global_devices("dynamic_hf_download_complete")
      max_logging.log(f"Host {host_id} detected GCS cache is ready!")

    else:
      raise ValueError("base_output_directory with gs:// prefix is required for " "huggingface downloads.")

  t_total = time.time()
  streaming = maxtext_config.safetensors_dynamic_streaming
  # Only the streaming loader takes `quantization_config` from the checkpoint's own config.json.
  param_map_mt_to_hf, hook_fn_map_mt = get_hf_config_and_mappings(maxtext_config, path if streaming else None)
  num_steps = 2 if streaming else 3
  max_logging.log(f"[1/{num_steps}] Mappings derived in {time.time() - t_total:.2f}s")

  target_tree = abstract_params.to_pure_dict() if isinstance(abstract_params, nnx.State) else abstract_params

  if streaming:
    t1 = time.time()
    # Read, convert, and place the weights a few decoder layers at a time. The next
    # read call is fetched while the current one is converted, so at most two calls
    # of HF tensors (about 4 GiB per host each) are in host RAM / HBM at once.
    restored_params = hf_streaming_load.load_hf_params_streaming(
        path,
        target_tree,
        param_map_mt_to_hf,
        hook_fn_map_mt,
        maxtext_config,
        rename_hf_keys=functools.partial(rename_legacy_hf_keys, param_map_mt_to_hf=param_map_mt_to_hf),
    )
    max_logging.log(f"[2/2] Streamed and converted HF weights in {time.time() - t1:.2f}s")
  else:
    t1 = time.time()
    hf_state = rename_legacy_hf_keys(load_sharded_hf_state(path), param_map_mt_to_hf)
    max_logging.log(f"[2/3] Distributed Sharded GCS load completed in {time.time() - t1:.2f}s")

    t2 = time.time()
    # Transform Hugging Face weight tensors on-the-fly into MaxText format
    # in-memory. This is done in-memory on each host, sharded across the mesh.
    restored_params = transform_hf_state_to_mt_state(
        hf_state, target_tree, param_map_mt_to_hf, hook_fn_map_mt, maxtext_config
    )
    max_logging.log(f"[3/3] CPU Transformations completed in {time.time() - t2:.2f}s")
  max_logging.log(f"Total safetensors_dynamic duration: {time.time() - t_total:.2f}s")

  return None, restored_params
