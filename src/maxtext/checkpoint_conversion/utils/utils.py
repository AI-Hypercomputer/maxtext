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

"""Checkpoint conversion utility functions."""

import contextlib
import errno
import functools
import gc
import io
import logging
import ntpath
import os
import re
import stat
import struct
import tempfile
import time
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable
from tqdm import tqdm
import resource
import numpy as np
import psutil
import pathlib
from etils import epath

import jax
import jax.numpy as jnp
from jax import tree
from jax.experimental import multihost_utils
from jaxtyping import Array

from safetensors import safe_open
from safetensors.numpy import save_file as numpy_save_file
from safetensors.numpy import save as numpy_save
from safetensors.flax import save as save_flax_to_bytes

from huggingface_hub import HfApi, hf_hub_download, repo_exists, snapshot_download
from huggingface_hub.utils import EntryNotFoundError

from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from transformers import AutoModelForCausalLM

from flax.training import train_state
from maxtext.common import checkpointing
from maxtext.common.gcloud_stub import gcs_storage
from maxtext.checkpoint_conversion.utils.tensor_handling import nesting_depth, single_stack_axis, stacked_axes
from maxtext.utils import checkpoint_dtype_utils
from maxtext.utils import max_logging
from maxtext.utils import sparsity_utils
import orbax.checkpoint as ocp

_storage = gcs_storage()
Client = _storage.Client
transfer_manager = _storage.transfer_manager


SAFE_TENSORS_CONFIG_FILE = "config.json"
SAFE_TENSORS_WEIGHTS_FILE = "model.safetensors"
SAFE_TENSORS_INDEX_FILE = "model.safetensors.index.json"
DEFAULT_MAX_SHARD_SIZE = 1024 * 1024 * 1024 * 3  # 3GB default


def hf_hub_repo_id(output_dir: str) -> str:
  """Returns the Hub repo ID of an `hf://<org>/<repo>` output path.

  Only the literal prefix is removed: `str.lstrip("hf://")` would strip every leading `h`, `f`, `:` and `/`,
  turning e.g. `hf://hf-user/model` into `-user/model`.
  """
  return output_dir.removeprefix("hf://")


def _get_local_directory(output_dir: str) -> str:
  """Determines the local directory for saving files."""
  if output_dir.startswith("gs://") or output_dir.startswith("hf://"):
    # Fallback to a generic temp directory name if used directly
    local_dir = os.path.join(os.path.expanduser("~"), ".cache", "maxtext_hf_conversion_temp", "temp_files")
  else:
    local_dir = output_dir
  os.makedirs(local_dir, exist_ok=True)
  return local_dir


def validate_and_filter_param_map_keys(param_map_keys, maxtext_state_keys):
  """Validates param_mapping coverage and filters unused keys, for to_maxtext and to_huggingface.

  Preprocess maxtext keys for transformation.
  - Ensures every MaxText checkpoint key (`maxtext_state_keys`) is covered by
    the flattened param_mapping.
  - Keys in the param_mapping that are not present in the checkpoint (common for
    multi-variant maps like gemma3, qwen3, deepseek) are skipped.

  Args:
    param_map_keys: MaxText keys from the `PARAM_MAPPING`. These can be:
      - `atomic_mt_key`: A single string representing one MaxText parameter that map to HF parameter(s).
      - `composite_mt_key`: A tuple of strings representing multiple MaxText parameters that map to HF parameter(s).
    maxtext_state_keys: Set of MaxText keys loaded from the Orbax checkpoint.

  Returns:
    A list of 'filtered' mapping keys (strings or tuples) that are fully present
    and valid based on `maxtext_state_keys`.

  Raises:
    ValueError: If `maxtext_state_keys` is NOT a subset of the flattened
      `param_map_keys`.
  """
  flattened_map_keys = set()
  for key in param_map_keys:
    if isinstance(key, tuple):
      flattened_map_keys.update(key)
    else:
      flattened_map_keys.add(key)

  # 1 Validate: every maxtext state key must be covered by param map
  missing_keys = maxtext_state_keys - flattened_map_keys
  if missing_keys:
    hint = ""
    ckpt_has_scanned = any("scanned_blocks" in k for k in missing_keys)
    map_has_scanned = any("scanned_blocks" in k for k in flattened_map_keys)
    if ckpt_has_scanned and not map_has_scanned:
      hint = "\nHint: checkpoint keys contain 'scanned_blocks' but param_map does not — try scan_layers=True."
    elif map_has_scanned and not ckpt_has_scanned:
      hint = "\nHint: param_map contains 'scanned_blocks' keys but checkpoint does not — try scan_layers=False."
    raise ValueError(
        "maxtext_state_dict must be a subset of flattened param_map"
        + f"\nparam map\n{param_map_keys}"
        + f"\nmaxtext:\n{maxtext_state_keys}"
        + f"\nmissing keys:\n{missing_keys}"
        + hint
    )

  # 2 Filter: param map may have extra keys
  extra_keys = flattened_map_keys - maxtext_state_keys
  if extra_keys:
    max_logging.log(f"Warning: extra keys in param_map are skipped: {extra_keys}")

  # skip extra keys in param map
  filtered_map_keys = []
  for key in param_map_keys:
    if (isinstance(key, str) and key in maxtext_state_keys) or (
        isinstance(key, tuple) and all(k in maxtext_state_keys for k in key)
    ):
      filtered_map_keys.append(key)
  return filtered_map_keys


def apply_hook_fns(weight, target_shape, hook_fns):
  """Apply hook functions, essential for to_maxtext and to_huggingface"""
  # If hook is unsepecified, use identity
  if hook_fns is None:
    return weight
  if not isinstance(hook_fns, list):
    hook_fns = [hook_fns]
  # Apply a list of hooks, be careful of order
  for hook_fn in hook_fns:
    weight = hook_fn(weight, target_shape)
  return weight


def convert_jax_weight_to_numpy(weight: "jax.Array", dtype_str: None | str = None) -> np.ndarray:
  """Converts a JAX array to a NumPy array with the specified dtype, used in to_huggingface.

  Args:
    weight: The input JAX array, potentially sharded across devices.
    dtype_str: The target NumPy dtype as a string (e.g., 'float32', 'bfloat16').
      If None, the dtype of the input JAX array is preserved. Defaults to None.

  Returns:
    A NumPy array containing the data from `weight`, cast to `dtype_str` if provided.
  """
  final_dtype_str = str(weight.dtype) if dtype_str is None else dtype_str
  expected_shape = weight.shape

  if str(weight.dtype) != final_dtype_str:
    # Cast in JAX before process_allgather to reduce interconnect data transfer and host RAM
    # usage when downcasting dtypes.
    weight = weight.astype(final_dtype_str)

  weight = multihost_utils.process_allgather(weight)
  # Use np.asarray to avoid redundant copies when the gathered buffer can be viewed directly.
  np_array = np.asarray(weight)
  return np_array.reshape(expected_shape)


def torch_tensor_to_numpy(tensor) -> np.ndarray:
  """Converts a CPU PyTorch tensor to a NumPy array, preserving bfloat16 via `ml_dtypes.bfloat16`."""
  import ml_dtypes  # pylint: disable=import-outside-toplevel
  import torch  # pylint: disable=import-outside-toplevel

  if tensor.dtype == torch.bfloat16:  # No native numpy bfloat16: reinterpret the bits.
    return tensor.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
  return tensor.numpy()


def resolve_weight_norm_alias(key: str, available_keys) -> str:
  """Maps legacy `weight_g`/`weight_v` keys to PyTorch 2.x `parametrizations.weight.original{0,1}` when needed."""
  if key in available_keys:
    return key
  for legacy, modern in (
      (".weight_g", ".parametrizations.weight.original0"),
      (".weight_v", ".parametrizations.weight.original1"),
  ):
    if key.endswith(legacy):
      candidate = key[: -len(legacy)] + modern
      if candidate in available_keys:
        return candidate
  return key


class PthReader:
  """Reads single tensors (as numpy) from a PyTorch `.pth` state dict file (e.g. `Wan2.1_VAE.pth`)."""

  def __init__(self, weights_path: str):
    try:
      import torch  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
      raise ImportError("Reading PyTorch .pth checkpoints needs torch.") from exc
    if not os.path.isfile(weights_path):
      raise FileNotFoundError(f"Weights file not found: {weights_path}")
    self.state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)

  def get(self, key: str) -> np.ndarray:
    resolved = resolve_weight_norm_alias(key, self.state_dict)
    if resolved not in self.state_dict:
      raise KeyError(f"Checkpoint key '{key}' not found in state dict.")
    return torch_tensor_to_numpy(self.state_dict[resolved].detach().cpu())


CHECKPOINT_FILE_SUFFIXES = (".safetensors", ".pth", ".bin")


def has_checkpoint_files(subdir: str) -> bool:
  """Returns True when `subdir` contains at least one `.safetensors`, `.pth`, or `.bin` weight file."""
  return any(name.endswith(CHECKPOINT_FILE_SUFFIXES) for name in os.listdir(subdir))


def _process(hf_path, processed_slice, output_weights, current_hook_fns, hf_shape_map, save_dtype):
  """Applies hooks, converts a JAX slice to NumPy, and appends it to the output list, used in to_huggingface"""
  # --- Case 1: 1-to-N Splitting (hf_path is a tuple) ---
  if isinstance(hf_path, tuple):
    # Perform safety check on the collective tuple key first
    if hf_path not in hf_shape_map:
      raise ValueError(f"HF path tuple '{hf_path}' not found in hf_shape_map.")
    target_hf_shapes = hf_shape_map[hf_path]

    # Apply hooks (your hook function returns a tuple of sliced JAX arrays)
    if current_hook_fns:
      processed_slice = apply_hook_fns(processed_slice, target_hf_shapes, current_hook_fns)

    # Iterate, unpack, and convert each component independently
    for path, single_slice, shape in zip(hf_path, processed_slice, target_hf_shapes):
      numpy_slice = convert_jax_weight_to_numpy(single_slice, save_dtype).reshape(shape)
      output_weights.append((path, numpy_slice))

  # --- Case 2: Legacy Standard 1-to-1 Mapping (hf_path is a single string) ---
  else:
    if hf_path not in hf_shape_map:
      raise ValueError(f"HF path '{hf_path}' not found in hf_shape_map.")
    target_hf_shape = hf_shape_map[hf_path]

    if current_hook_fns:
      processed_slice = apply_hook_fns(processed_slice, target_hf_shape, current_hook_fns)
    numpy_slice = convert_jax_weight_to_numpy(processed_slice, save_dtype).reshape(target_hf_shape)
    output_weights.append((hf_path, numpy_slice))


@functools.lru_cache(maxsize=None)
def _get_cached_export_sparsify_jit(rule: sparsity_utils.NMSparsityRule, axis: int):
  """Returns a cached jitted N:M sparsifier keyed by `(rule, axis)` for export."""
  return jax.jit(functools.partial(sparsity_utils.sparsify, how=rule, axis=axis))


def _maybe_sparsify_outputs(output_weights, maxtext_config):
  """Applies N:M magnitude sparsity to exported decoder weights if configured.

  Uses the same layer selection (`weight_sparsity_layers`,
  `weight_sparsity_mlp_layers`, `weight_sparsity_attn_layers`,
  `weight_sparsity_experts_only`, `weight_sparsity_experts_only_layers`) and
  mask (`sparsity_utils.sparsify`) as weight-only sparsity in training, so that
  the exported weights have the
  structure the model was trained with. Hugging Face matmul weights are laid
  out as [..., out, in], so groups of M are taken along the last (input) axis,
  which corresponds to the innermost contracting axis in MaxText. Runs on host
  CPU so post-gather weights are not copied back onto a single accelerator's
  HBM.
  """
  n = getattr(maxtext_config, "weight_sparsity_n", None)
  m = getattr(maxtext_config, "weight_sparsity_m", None)
  if n is None or m is None or getattr(maxtext_config, "quantization", ""):
    return output_weights

  decoder_block = getattr(maxtext_config, "decoder_block", "")
  # Gemma 2 pairs two HF decoder layers (2*i local, 2*i+1 global) per MaxText layer.
  is_paired_layers = getattr(decoder_block, "value", str(decoder_block)).lower() == "gemma2"
  if sparsity_utils.has_submodule_sparse_layers(maxtext_config):
    mlp_idx, attn_idx = sparsity_utils.get_sparse_submodule_layer_indices(maxtext_config)
    if is_paired_layers:
      mlp_layers = {hf_idx for i in (mlp_idx or ()) for hf_idx in (2 * i, 2 * i + 1)}
      attn_layers = {hf_idx for i in (attn_idx or ()) for hf_idx in (2 * i, 2 * i + 1)}
    else:
      mlp_layers = set() if mlp_idx is None else set(mlp_idx)
      attn_layers = set() if attn_idx is None else set(attn_idx)
    target_layers = None
    experts_only_layers = None
  else:
    sparse_indices = sparsity_utils.get_sparse_layer_indices(maxtext_config)
    eo_indices = sparsity_utils.get_sparse_experts_only_layer_indices(maxtext_config)
    if not eo_indices:
      experts_only_layers = None
    elif is_paired_layers:
      experts_only_layers = {hf_idx for i in eo_indices for hf_idx in (2 * i, 2 * i + 1)}
    else:
      experts_only_layers = set(eo_indices)
    if sparse_indices is None:
      if experts_only_layers is None:
        num_decoder_layers = getattr(maxtext_config, "num_decoder_layers", None)
        if num_decoder_layers is None:
          target_layers = None
        else:
          hf_num_layers = 2 * num_decoder_layers if is_paired_layers else num_decoder_layers
          target_layers = set(range(hf_num_layers))
      else:
        target_layers = None
    elif is_paired_layers:
      target_layers = {hf_idx for i in sparse_indices for hf_idx in (2 * i, 2 * i + 1)}
    else:
      target_layers = set(sparse_indices)
    mlp_layers = attn_layers = None
  experts_only = bool(getattr(maxtext_config, "weight_sparsity_experts_only", False))
  scan_layers = bool(getattr(maxtext_config, "scan_layers", False))
  rule = sparsity_utils.NMSparsityRule(n=n, m=m)
  cpu_device = jax.devices("cpu")[0]
  with jax.default_device(cpu_device):
    for i, (hf_path, weight) in enumerate(output_weights):
      if weight.ndim >= 2 and sparsity_utils.is_sparsifiable_hf_param(
          hf_path,
          target_layers,
          experts_only,
          mlp_layers=mlp_layers,
          attn_layers=attn_layers,
          experts_only_layers=experts_only_layers,
          scan_layers=scan_layers,
      ):
        axis = sparsity_utils.hf_param_sparsity_axis(hf_path, decoder_block)
        sparsify_fn = _get_cached_export_sparsify_jit(rule, axis)
        output_weights[i] = (hf_path, np.asarray(sparsify_fn(jax.device_put(weight, cpu_device))))
  return output_weights


def process_maxtext_param(
    maxtext_param_key: str | tuple[str, ...],
    maxtext_param_weight: jax.Array | list[jax.Array],
    param_map: dict[str, Any],
    hook_fn_map: dict[str, Any],
    hf_shape_map: dict[str, Any],
    maxtext_config: Any,
) -> list[tuple[str, np.ndarray]]:
  """Processes a single MaxText parameter (or a group of parameters) for conversion, used in to_huggingface.

  This function is responsible for taking a MaxText parameter and transforming
  it into one or more Hugging Face compatible parameters. It handles various
  scenarios based on:
  - the MaxText key form (`atomic_mt_key` or `composite_mt_key`)
  - the Hugging Face value form (unscanned string, scanned list of strings,
    unscanned with expert stacking, or scanned with expert stacking).

  Args:
    maxtext_param_key: The key identifying the MaxText parameter(s). Can be
      an `atomic_mt_key` (str) or a `composite_mt_key` (tuple of str) mapping
      to HF parameter(s).
    maxtext_param_weight: The actual weight(s) of the MaxText parameter(s).
      This can be a single `jax.Array` for an `atomic_mt_key` or a list of
      `jax.Array` for a `composite_mt_key`.
    param_map: A dictionary mapping MaxText parameter keys to their corresponding
      Hugging Face target path(s).
    hook_fn_map: A dictionary mapping MaxText parameter keys to transformation
      functions (hooks) that should be applied to the weights.
    hf_shape_map: A dictionary mapping Hugging Face parameter paths to their
      expected shapes.
    maxtext_config: The MaxText configuration object, used to determine
      details like `param_scan_axis` and `base_num_decoder_layers`.

  Returns:
    A list of tuples, where each tuple contains:
    - hf_path (str): The Hugging Face parameter path.
    - hf_weight (np.ndarray): The transformed Hugging Face compatible weight.
  """
  max_logging.log(f"maxtext param: {maxtext_param_key}")

  if maxtext_param_key not in param_map:
    raise ValueError(f"MaxText param key '{maxtext_param_key}' not found in param_map.")
  hf_target_paths = param_map[maxtext_param_key]
  if hf_target_paths is None:
    max_logging.log(f"\tskipping parameter mapped to None: {maxtext_param_key}")
    return []
  if not hf_target_paths:
    raise ValueError(f"No HF target paths found for MaxText key '{maxtext_param_key}'")

  # If maxtext_param_key is not in hook_fn_map, current_hook_fns is None, indicating identity (no transformation)
  current_hook_fns = hook_fn_map.get(maxtext_param_key)
  save_dtype = checkpoint_dtype_utils.param_save_dtype(
      maxtext_param_key, maxtext_config.weight_dtype, model_name=getattr(maxtext_config, "model_name", None)
  )

  # This list will store tuples of (hf_path, hf_weight)
  output_weights = []

  # Case 1: Unscanned
  if not isinstance(hf_target_paths, list):
    max_logging.log("\tunscan")
    hf_path = hf_target_paths
    _process(
        hf_path,
        maxtext_param_weight,
        output_weights,
        current_hook_fns,
        hf_shape_map,
        save_dtype=save_dtype,
    )
    return _maybe_sparsify_outputs(output_weights, maxtext_config)

  # Stacked MaxText weight
  # This handles the 3 remaining cases:
  # 2. Standard scanned layers (1D list of targets from a tensor stacked only on the layer axis)
  # 3. Unscanned MoE layers (1D list of targets from a tensor stacked only on the expert axis)
  # 4. Scanned MoE layers (2D list of targets from a tensor stacked on expert and layer axes)

  if not isinstance(hf_target_paths[0], list):
    # Case 2 or 3: The source tensor is stacked on a single axis.
    if maxtext_config.scan_layers:
      max_logging.log("\tscan")
      # Case 2: Standard scanned layer, stacked as `single_stack_axis` says.
      weight_sample = maxtext_param_weight[0] if isinstance(maxtext_param_weight, list) else maxtext_param_weight
      axis_to_slice = single_stack_axis(maxtext_param_key, maxtext_config, getattr(weight_sample, "shape", ()))
    else:
      max_logging.log("\tunscan moe")
      # Case 3: Unscanned MoE layer. Stacked ONLY on the expert axis. Assuming expert is axis 0.
      axis_to_slice = 0

    # Iterate through the slices of the MaxText weight along the determined stacking axis.
    for i, hf_path in enumerate(hf_target_paths):
      if isinstance(maxtext_param_weight, list):
        # Handles `composite_mt_key` mappings where weight is a list of tensors.
        weight_slice = [jax.lax.index_in_dim(x, i, axis=axis_to_slice, keepdims=False) for x in maxtext_param_weight]
      else:
        # Handles `atomic_mt_key` mappings by slicing the single tensor.
        weight_slice = jax.lax.index_in_dim(maxtext_param_weight, i, axis=axis_to_slice, keepdims=False)
      _process(
          hf_path,
          weight_slice,
          output_weights,
          current_hook_fns,
          hf_shape_map,
          save_dtype=save_dtype,
      )

    return _maybe_sparsify_outputs(output_weights, maxtext_config)

  # Case 4: Multi-axis stacked -- the exact inverse of _build_multi_axis_stacked_tensor.
  # `stacked_axes` says where the stacked axes sit in the MaxText tensor: leading for
  # scanned MoE (experts, layers), at (param_scan_axis, param_scan_axis + 1) for a
  # nested block scan's (blocks, local), or all three for weights that are both.
  # Slicing removes one axis at a time, so once the first `level` axes are gone the
  # next one has shifted down to `axes[level] - level`.
  key_str = maxtext_param_key[0] if isinstance(maxtext_param_key, tuple) else maxtext_param_key
  depth = nesting_depth(hf_target_paths)
  axes = stacked_axes(key_str, maxtext_config, depth)
  max_logging.log("\tscan nested local" if axes != tuple(range(depth)) else "\tscan moe")

  def _emit_slices(weight, hf_paths, level):
    if level == depth:
      _process(
          hf_paths,
          weight,
          output_weights,
          current_hook_fns,
          hf_shape_map,
          save_dtype=save_dtype,
      )
      return
    axis_to_slice = axes[level] - level
    for idx, sub_paths in enumerate(hf_paths):
      if isinstance(weight, list):
        # Handles `composite_mt_key` mappings where weight is a list of tensors.
        weight_slice = [jax.lax.index_in_dim(x, idx, axis=axis_to_slice, keepdims=False) for x in weight]
      else:
        weight_slice = jax.lax.index_in_dim(weight, idx, axis=axis_to_slice, keepdims=False)
      _emit_slices(weight_slice, sub_paths, level + 1)

  _emit_slices(maxtext_param_weight, hf_target_paths, 0)

  return _maybe_sparsify_outputs(output_weights, maxtext_config)


def create_huggingface_hub_repo_if_not_exist(repo_id, repo_type):
  if not repo_exists(repo_id, repo_type=repo_type):
    api = HfApi()
    api.create_repo(
        repo_id=repo_id,
        repo_type=repo_type,
        exist_ok=True,
        private=True,
    )
    max_logging.log(f"\n Created new HuggingFace Hub {repo_type} repo: {repo_id}.")


def save_config_file(
    config,
    local_path_to_save_to: str,
    output_dir_final: str,
    file_name: str,
    remove_local_copy_after_upload: bool = False,
):
  """Saves the model configuration file(config.json)."""
  if jax.process_index() == 0:
    if config.model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
      config.architectures = [MODEL_FOR_CAUSAL_LM_MAPPING_NAMES[config.model_type]]
    if output_dir_final.startswith("hf://"):
      max_logging.log(f"  Serializing {file_name} to memory for Hugging Face Hub upload...")
      json_string = config.to_json_string()
      json_bytes = json_string.encode("utf-8")
      repo_id = hf_hub_repo_id(output_dir_final)
      api = HfApi()
      with io.BytesIO(json_bytes) as f:
        api.upload_file(
            path_or_fileobj=f,
            path_in_repo=file_name,
            repo_id=repo_id,
            repo_type="model",
        )
      max_logging.log(f"  Successfully uploaded {file_name} to HF repo: {repo_id}")
    else:
      # local storage
      actual_local_file_path = os.path.join(local_path_to_save_to, file_name)
      config.to_json_file(actual_local_file_path)
      max_logging.log(f"   Saved {file_name} to {actual_local_file_path}")
      # upload
      if output_dir_final.startswith("gs://"):
        upload_file_to_gcs(
            actual_local_file_path,
            os.path.join(output_dir_final, file_name),
            remove_local_file_after_upload=remove_local_copy_after_upload,
        )


def shard_checkpoint(
    weights_dict: dict[str, Array],
    max_shard_size: int = DEFAULT_MAX_SHARD_SIZE,
    weights_name: str = "model.safetensors",
) -> tuple[dict[str, dict[str, Array]], None | dict]:
  """Shards a model checkpoint into smaller pieces based on size constraints.

  Args:
      weights_dict: Model weights dictionary to shard
      max_shard_size: Maximum size in bytes for each shard
      weights_name: Base filename for the shards

  Returns:
      tuple of (sharded weights dict, optional index dict)
      Index contains metadata and weight mapping information
  """
  # Track current shard and accumulated sizes
  current_shard: dict[str, Array] = {}
  shards: list[dict[str, Array]] = [current_shard]
  current_size = 0
  total_size = 0

  # Iterate through weights in sorted order for deterministic sharding
  for key, tensor in sorted(weights_dict.items()):
    weight_size = tensor.size * tensor.itemsize
    # Start new shard if current one would exceed size limit
    if (current_size + weight_size > max_shard_size) and len(current_shard.items()):
      current_shard = {}
      shards.append(current_shard)
      current_size = 0

    # Add weight to current shard and update sizes
    current_shard[key] = tensor
    current_size += weight_size
    total_size += weight_size

  # Return single shard without index if no sharding needed
  if len(shards) == 1:
    return {weights_name: shards[0]}, None

  # Generate shard filenames and build index
  shard_dict = {}
  weight_map = {}

  for idx, shard in enumerate(shards, 1):
    # Create numbered shard filename
    shard_name = weights_name.replace(".safetensors", f"-{idx:05d}-of-{len(shards):05d}.safetensors")
    shard_dict[shard_name] = shard

    # Map each weight to its shard file
    for key in shard:
      weight_map[key] = shard_name

  return shard_dict, {
      "metadata": {"total_size": total_size},
      "weight_map": weight_map,
  }


def save_safetensor_file(
    state_dict,
    local_dir_to_save_to: str,
    output_dir_final: str,
    file_name: str,
):
  """Saves a single safetensor file, from memory to remote when uploading"""
  if jax.process_index() == 0:
    state_dict = {k: v for k, v in state_dict.items() if v is not None}
    if "model.safetensors" in state_dict and isinstance(state_dict["model.safetensors"], dict):
      state_dict = state_dict["model.safetensors"]

    # safetensors' numpy backend (0.8.0) serializes a non-contiguous array's
    # raw buffer and ignores strides, writing the correct shape metadata with
    # untransposed data -- silent corruption. Its torch backend raises on
    # non-contiguous input instead; the numpy path does not. Any hook ending in
    # `.T` (e.g. the DeepSeek-V4 MHC alpha composite) produces exactly such a
    # view, so normalise every tensor to C-contiguous before writing.
    for _key in list(state_dict.keys()):
      _val = state_dict[_key]
      if isinstance(_val, np.ndarray) and not _val.flags["C_CONTIGUOUS"]:
        state_dict[_key] = np.ascontiguousarray(_val)

    if output_dir_final.startswith("gs://"):
      local_path = os.path.join(local_dir_to_save_to, file_name)
      numpy_save_file(state_dict, local_path, metadata={"format": "pt"})
      state_dict.clear()
      gc.collect()
      cloud_path = os.path.join(output_dir_final, file_name)
      upload_file_to_gcs(local_file=local_path, gs_bucket_path=cloud_path, remove_local_file_after_upload=True)
    elif output_dir_final.startswith("hf://"):
      max_logging.log(f"  Serializing {file_name} to memory for Hugging Face Hub upload...")
      serialized_content = save_flax_to_bytes(state_dict, metadata={"format": "pt"})
      # Upload in-memory; skip local storage
      repo_id = hf_hub_repo_id(output_dir_final)
      api = HfApi()
      with io.BytesIO(serialized_content) as f:
        api.upload_file(
            path_or_fileobj=f,
            path_in_repo=file_name,
            repo_id=repo_id,
            repo_type="model",
        )
      max_logging.log(f"  Successfully uploaded {file_name} to HF repo: {repo_id}")
    else:
      # local storage
      local_path = os.path.join(local_dir_to_save_to, file_name)
      numpy_save_file(state_dict, local_path, metadata={"format": "pt"})
      max_logging.log(f"   Saved {file_name} to {local_path}")


def save_index_file(
    index: dict,
    local_dir_to_save_to: str,
    output_dir_final: str,
    file_name: str,
    remove_local_copy_after_upload: bool = False,
):
  """Saves the model index json file (model.safetensors.index.json)."""
  if jax.process_index() == 0:
    local_path = os.path.join(local_dir_to_save_to, file_name)

    if output_dir_final.startswith("hf://"):
      max_logging.log(f"   Serialized {file_name} to memory for Hugging Face Hub upload.")
      json_bytes = json.dumps(index, indent=2).encode("utf-8")
      repo_id = hf_hub_repo_id(output_dir_final)
      api = HfApi()
      with io.BytesIO(json_bytes) as f:
        api.upload_file(
            path_or_fileobj=f,
            path_in_repo=file_name,
            repo_id=repo_id,
            repo_type="model",
        )
      max_logging.log(f"   Successfully uploaded {file_name} to HF repo: {repo_id}")
    else:
      with open(local_path, "wt", encoding="utf8") as f:
        json.dump(index, f, indent=2)
      max_logging.log(f"   Saved {file_name} to {local_path}")
      if output_dir_final.startswith("gs://"):
        upload_file_to_gcs(
            local_path,
            os.path.join(output_dir_final, file_name),
            remove_local_file_after_upload=remove_local_copy_after_upload,
        )
        max_logging.log(f"   Successfully uploaded {file_name} to GCS: {output_dir_final}")


def save_weight_files(
    shards,
    index,
    local_dir_to_save_to: str,
    output_dir_final: str,
    parallel_threads=4,
    remove_local_copy_after_upload: bool = False,
):
  """Saves weight files and index if needed.

  Requires local system to have at least `parallel_threads * DEFAULT_MAX_SHARD_SIZE`
  free disk space, as each thread will maintain a local cache of its shard during processing.
  """
  if index is None:
    # 'shards' is actually the single state_dict here
    save_safetensor_file(shards, local_dir_to_save_to, output_dir_final, SAFE_TENSORS_WEIGHTS_FILE)
  else:
    if output_dir_final.startswith("gs://"):

      def _save_and_upload(shard_name, shard_dict):
        local_path = os.path.join(local_dir_to_save_to, shard_name)
        numpy_save_file(shard_dict, local_path, metadata={"format": "pt"})
        shard_dict.clear()
        del shard_dict
        gc.collect()
        cloud_path = os.path.join(output_dir_final, shard_name)
        upload_file_to_gcs(local_file=local_path, gs_bucket_path=cloud_path, remove_local_file_after_upload=True)

      with ThreadPoolExecutor(max_workers=parallel_threads) as executor:
        futures = []
        for shard_name in list(shards.keys()):
          shard_dict = shards.pop(shard_name)
          if "model.safetensors" in shard_dict and isinstance(shard_dict["model.safetensors"], dict):
            shard_dict = shard_dict["model.safetensors"]
          shard_dict = {k: v for k, v in shard_dict.items() if v is not None}
          futures.append(executor.submit(_save_and_upload, shard_name, shard_dict))

        for future in futures:
          future.result()
    else:
      for shard_name in list(shards.keys()):
        shard_dict = shards.pop(shard_name)
        save_safetensor_file(
            shard_dict,
            local_dir_to_save_to,
            output_dir_final,
            shard_name,
        )
        shard_dict.clear()
        gc.collect()

    # Save index file
    save_index_file(
        index, local_dir_to_save_to, output_dir_final, SAFE_TENSORS_INDEX_FILE, remove_local_copy_after_upload
    )


@contextlib.contextmanager
def get_local_save_path_manager(output_dir: str):
  """
  Context manager to provide a local path for saving files.
  If output_dir is remote (GCS/HF), a temporary local directory is created.
  If output_dir is local, it's used directly.
  Yields:
      tuple: (path_to_use_for_saving: str, is_temporary: bool)
  """
  if output_dir.startswith("gs://") or output_dir.startswith("hf://"):
    with tempfile.TemporaryDirectory(prefix="maxtext_hf_save_") as temp_dir:
      max_logging.log(f"   Using temporary local staging directory: {temp_dir}")
      yield temp_dir, True  # path, is_temporary
  else:
    os.makedirs(output_dir, exist_ok=True)
    max_logging.log(f"   Using local directory: {output_dir}")
    yield output_dir, False  # path, is_temporary


def save_model_files(
    weight_arrays: dict,
    config,  # HF config object
    tokenizer: None | Any,  # transformers.PreTrainedTokenizerBase
    processor,
    output_dir: str,
    parallel_threads=4,
):
  """
  Saves model files (config and weights) to the specified directory.
  When uploading to GCS/HF hub,
          *.safetensors are uploaded from memory to remote, no local storage is used to save disk usage
  """

  if output_dir.startswith("hf://"):
    repo_id = hf_hub_repo_id(output_dir)
    create_huggingface_hub_repo_if_not_exist(repo_id=repo_id, repo_type="model")
  else:
    repo_id = None

  max_logging.log(f"\n-> Saving model and tokenizer (if provided) to {output_dir}...")

  with get_local_save_path_manager(output_dir) as (current_save_path, is_temp_path):
    remove_local_copy = is_temp_path

    if jax.process_index() == 0:
      files_to_upload = []
      if processor is not None:
        max_logging.log(f"    Saving image processor files to {current_save_path}...")
        saved_image_processor_files = processor.save_pretrained(current_save_path)
        max_logging.log(f"    Processor files saved locally: {saved_image_processor_files}")
      elif tokenizer is not None:
        max_logging.log(f"    Saving tokenizer files to {current_save_path}...")
        saved_tokenizer_files = tokenizer.save_pretrained(current_save_path)
        max_logging.log(f"    Tokenizer files saved locally: {saved_tokenizer_files}")
      files_to_upload = [os.path.join(current_save_path, f) for f in os.listdir(current_save_path)]

      if output_dir.startswith("gs://"):
        for local_file_path in files_to_upload:
          if not os.path.exists(local_file_path):
            max_logging.log(f"   Warning: Tokenizer file {local_file_path} not found locally. Skipping upload to GCS.")
            continue
          file_name = os.path.basename(local_file_path)
          upload_file_to_gcs(
              local_file_path,
              os.path.join(output_dir, file_name),
              remove_local_file_after_upload=remove_local_copy,
          )
      elif output_dir.startswith("hf://") and repo_id:
        api = HfApi()
        for local_file_path in files_to_upload:
          if not os.path.exists(local_file_path):
            max_logging.log(f"   Warning: Tokenizer file {local_file_path} not found locally. Skipping upload to HF Hub.")
            continue
          file_name = os.path.basename(local_file_path)
          api.upload_file(
              path_or_fileobj=local_file_path,
              path_in_repo=file_name,
              repo_id=repo_id,
              repo_type="model",
          )
          if remove_local_copy:
            os.remove(local_file_path)
            max_logging.log(f"   Removed local copy: {local_file_path}")

      # Save config.json
      save_config_file(config, current_save_path, output_dir, SAFE_TENSORS_CONFIG_FILE, remove_local_copy)

    # Save .safetensors files (sharding can be outside process guard if weights are replicated)
    # The actual file saving within save_weight_files is guarded.
    # Unwrap nested dict if needed
    shards, index = shard_checkpoint(weight_arrays)
    weight_arrays.clear()
    gc.collect()
    save_weight_files(shards, index, current_save_path, output_dir, parallel_threads, remove_local_copy)

  if jax.process_index() == 0:
    max_logging.log(f"✅ Model and tokenizer (if provided) successfully processed for {output_dir}")


def upload_state_dict_to_gcs(state_dict: dict, gs_bucket_path: str):
  """Uploads a state_dict from memory to Google Cloud Storage.

  Args:
      state_dict: A PyTorch model's state_dict.
      gs_bucket_path: GCS destination (e.g., "gs://my-bucket/models/model.pt").
  """
  # TODO: max retries exceeded when uploading hf checkpoint for deepseek3-671b, b/457821616
  # Standardize bucket path format
  gs_bucket_path = gs_bucket_path.removeprefix("gs://")
  bucket_name, *blob_path_parts = gs_bucket_path.split("/")
  blob_name = "/".join(blob_path_parts)

  # 1. Serialize the state_dict to an in-memory byte buffer
  data = numpy_save(state_dict, metadata={"format": "pt"})
  buffer = io.BytesIO(data)
  buffer.seek(0)  # Rewind the buffer to the beginning

  # 2. Upload the bytes to GCS
  storage_client = Client()
  bucket = storage_client.bucket(bucket_name)
  blob = bucket.blob(blob_name)

  print(f"-> Uploading in-memory state_dict to {gs_bucket_path}...")
  blob.upload_from_file(buffer, content_type="application/octet-stream", timeout=600)
  print(f"✅ Uploaded to {bucket.name}/{blob_name}")


def upload_file_to_gcs(local_file: str, gs_bucket_path: str, remove_local_file_after_upload=False):
  """Uploads a single file to Google Cloud Storage.

  Args:
      local_file: Path to local file
      gs_bucket_path: GCS destination (e.g. "gs://my-bucket/path/file.txt" or "my-bucket/path/file.txt")
  """
  # Standardize bucket path format
  gs_bucket_path = gs_bucket_path.removeprefix("gs://")
  bucket_name = gs_bucket_path.split("/")[0]
  blob_name = gs_bucket_path[len(bucket_name) :].lstrip("/")

  max_logging.log(f"-> Uploading {local_file} to {gs_bucket_path}...")
  # Upload file
  storage_client = Client()
  bucket = storage_client.bucket(bucket_name)
  blob = bucket.blob(blob_name)
  # set large timeout to support large safetensors
  blob.upload_from_filename(local_file, timeout=600)

  max_logging.log(f"✅ Uploaded {local_file} to {bucket.name}/{blob_name}")

  if remove_local_file_after_upload:
    os.remove(local_file)
    max_logging.log(f"✅ Deleted {local_file}")


def upload_folder_to_gcs(local_folder: str, gs_bucket_path: str, num_workers: int = 4):
  """Uploads all files from a local folder to Google Cloud Storage.

  Args:
      local_folder: Path to local folder (e.g. "data/images")
      gs_bucket_path: GCS destination (e.g. "gs://my-bucket/images" or "my-bucket/images")
      num_workers: Number of parallel upload workers
  """
  start_time = time.time()

  # Standardize bucket path format
  gs_bucket_path = gs_bucket_path.removeprefix("gs://")
  bucket_name = gs_bucket_path.split("/")[0]
  destination_dir = gs_bucket_path[len(bucket_name) :]
  if destination_dir.startswith("/"):
    destination_dir = destination_dir[1:]
  # Ensure destination ends with "/"
  if destination_dir != "" and not destination_dir.endswith("/"):
    destination_dir += "/"

  # Get files to upload
  files_in_local_folder = os.listdir(local_folder)
  # Set up GCS client
  storage_client = Client()
  bucket = storage_client.bucket(bucket_name)

  # Upload files in parallel
  results = transfer_manager.upload_many_from_filenames(
      bucket,
      files_in_local_folder,
      source_directory=local_folder,
      max_workers=num_workers,
      blob_name_prefix=destination_dir,
      timeout=600,
      deadline=None,
  )

  # Report results
  for name, result in zip(files_in_local_folder, results):
    if isinstance(result, Exception):
      max_logging.log(f"Failed to upload {name}: {result}")
    else:
      max_logging.log(f"✅ Uploaded {name} to {bucket.name}/{destination_dir}{name}")

  max_logging.log(f"Upload completed in {time.time() - start_time}s")


def print_ram_usage(stage=""):
  memory = psutil.virtual_memory()
  max_logging.log(
      f"[{stage}] RAM Usage: {memory.used / (1024**3):.2f}/{memory.total / (1024**3):.2f} GB ({memory.percent:.1f}%)"
  )


def print_peak_memory():
  # Returns peak usage in Kilobytes on Linux
  peak_memory_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  max_logging.log(f"Peak Memory: {peak_memory_kb / 1024**2:.2f} GB")


class MemoryMonitorTqdm(tqdm):
  """Custom tqdm class that displays memory usage in the progress bar."""

  def format_meter(
      self,
      n,
      total,
      elapsed,
      postfix=None,
      **extra_kwargs,
  ):
    """Override to add memory usage info to the postfix."""
    # Get memory info
    memory = psutil.virtual_memory()
    used_gb = memory.used / (1024**3)
    total_gb = memory.total / (1024**3)
    memory_percent = memory.percent

    # Create memory postfix
    memory_info = f"RAM: {used_gb:.1f}/{total_gb:.1f}GB ({memory_percent:.1f}%)"

    # Add memory info to postfix
    if postfix:
      if isinstance(postfix, dict):
        postfix["memory"] = memory_info
      else:
        postfix = f"{postfix}, {memory_info}"
    else:
      postfix = memory_info

    return super().format_meter(n=n, total=total, elapsed=elapsed, postfix=postfix, **extra_kwargs)


def _recursive_update(d: dict, u: dict) -> dict:
  """Recursively updates dictionary d with dictionary u in place."""
  for k, v in u.items():
    if isinstance(v, dict) and isinstance(d.get(k), dict):
      _recursive_update(d[k], v)
    else:
      d[k] = v
  return d


def _param_key_from_checkpoint_tree_path(checkpoint_tree: Any, path_tuple: tuple[Any, ...]) -> str:
  """Derives the `-`-delimited MaxText parameter key for a leaf path in an Orbax `checkpoint_tree`."""
  raw_keys = [getattr(e, "key", getattr(e, "idx", getattr(e, "name", e))) for e in path_tuple]
  if isinstance(checkpoint_tree, dict) and "params" in checkpoint_tree and raw_keys and raw_keys[0] == "params":
    actual = checkpoint_tree["params"]
    if isinstance(actual, dict) and "params" in actual and len(path_tuple) >= 2:
      prefix = f"{raw_keys[1]}-"
      sub_path = path_tuple[2:]
    else:
      prefix = "params-"
      sub_path = path_tuple[1:]
  elif (
      isinstance(checkpoint_tree, dict)
      and "base" in checkpoint_tree
      and isinstance(checkpoint_tree["base"], dict)
      and raw_keys
      and raw_keys[0] == "base"
  ):
    prefix = "params-"
    sub_path = path_tuple[1:]
  else:
    prefix = "params-"
    sub_path = path_tuple
  return prefix + "-".join(param_key_parts_from_path(sub_path))


def load_orbax_checkpoint(config) -> dict:
  """Loads Orbax checkpoints from Base and/or LoRA paths in config.

  Args:
    config: MaxText config containing checkpoint storage settings

  Returns:
    Dictionary containing all weights merged into a single structure.
  """
  # Create Orbax checkpointer
  ckptr = ocp.Checkpointer(
      ocp.PyTreeCheckpointHandler(
          restore_concurrent_gb=config.checkpoint_storage_concurrent_gb,
          use_ocdbt=config.checkpoint_storage_use_ocdbt,
          use_zarr3=config.checkpoint_storage_use_zarr3,
      )
  )

  # Create a mesh with all devices for unsharded restoration
  devices = np.array(jax.devices()).reshape((-1,))
  single_device_mesh = jax.sharding.Mesh(devices, ("x",))

  def create_restore_args(tree_root, path_tuple, tree_metadata):
    """Create restore args for unsharded restoration, preserving fp32 state when weight_dtype is bfloat16."""
    if hasattr(tree_metadata, "shape"):
      restore_dtype = None
      raw_dtype = tree_metadata.dtype if hasattr(tree_metadata, "dtype") else None
      if isinstance(raw_dtype, (np.dtype, jnp.dtype, type, str)):
        try:
          orig_dtype = jnp.dtype(tree_metadata.dtype)
          weight_dtype = getattr(config, "weight_dtype", None)
          if jnp.issubdtype(orig_dtype, jnp.floating) and weight_dtype is not None:
            mt_key = _param_key_from_checkpoint_tree_path(tree_root, path_tuple)
            target_dtype = checkpoint_dtype_utils.param_save_dtype(
                mt_key, weight_dtype, model_name=getattr(config, "model_name", None)
            )
            restore_dtype = jnp.dtype(getattr(target_dtype, "value", target_dtype))
          else:
            restore_dtype = orig_dtype
        except (TypeError, ValueError, RecursionError):
          restore_dtype = None
      return ocp.ArrayRestoreArgs(
          sharding=jax.sharding.NamedSharding(single_device_mesh, jax.sharding.PartitionSpec()),
          dtype=restore_dtype,
      )
    return None

  lora_path = config.lora.lora_restore_path
  paths = [p for p in [config.load_parameters_path, lora_path] if p]

  merged_dict = {}
  for i, path in enumerate(paths):
    checkpoint_path = epath.Path(path)
    metadata = ckptr.metadata(checkpoint_path)
    checkpoint_tree = metadata.item_metadata.tree
    if isinstance(checkpoint_tree, dict):
      if "params" in checkpoint_tree:
        checkpoint_tree = {"params": checkpoint_tree["params"]}
        max_logging.log(f"Filtering checkpoint to only load 'params' from {path}")
      else:
        filtered_tree = {k: v for k, v in checkpoint_tree.items() if k not in ("opt_state", "optimizer")}
        if len(filtered_tree) < len(checkpoint_tree):
          checkpoint_tree = filtered_tree
          max_logging.log(f"Filtering checkpoint to exclude optimizer keys from {path}")

    restore_args = jax.tree_util.tree_map_with_path(
        lambda path_tuple, x, tree_root=checkpoint_tree: (
            create_restore_args(tree_root, path_tuple, x) if hasattr(x, "shape") else None
        ),
        checkpoint_tree,
        is_leaf=lambda x: hasattr(x, "shape"),
    )
    restored = ckptr.restore(
        checkpoint_path,
        args=ocp.args.PyTreeRestore(item=checkpoint_tree, restore_args=restore_args, partial_restore=True),
    )

    if i == 0:
      merged_dict = restored
    else:
      # Recursively update base checkpoint with LoRA adapter checkpoint keys to avoid overwriting
      _recursive_update(merged_dict, restored)

  return merged_dict


def save_adapter_files(output_dir, weights, config, found_modules, model_id):
  """Saves HF LoRA adapter weights and config."""
  os.makedirs(output_dir, exist_ok=True)
  adapter_file = os.path.join(output_dir, "adapter_model.safetensors")
  numpy_save_file(weights, adapter_file)

  # Create PEFT adapter_config.json
  adapter_config = {
      "base_model_name_or_path": model_id,
      "peft_type": "LORA",
      "task_type": "CAUSAL_LM",
      "r": config.lora.lora_rank,
      "lora_alpha": config.lora.lora_alpha,
      "target_modules": list(found_modules),
      "lora_dropout": 0.0,
      "bias": "none",
      "inference_mode": True,
  }
  config_file = os.path.join(output_dir, "adapter_config.json")
  with open(config_file, "w", encoding="utf-8") as f:
    json.dump(adapter_config, f, indent=4)


def param_key_parts_from_path(path_tuple) -> list[str]:
  """Convert a JAX tree path into MaxText dash-joined key segments.

  Normalizes two NNX storage artifacts so the result follows the MaxText-Linen
  naming convention and matches the param-mapping tables (e.g.
  ``params-decoder-layers_0-self_attention-query-kernel``):

  * ``nnx.List`` layer stacks flatten to an *integer* path key
    (``decoder -> layers -> 0 -> ...``), which Orbax may restore as a numeric
    *string* (``"0"``). Either form is folded into the preceding segment as
    ``<name>_<idx>`` (``layers_0``), matching Linen's ``layers_0`` name. (A pure
    integer key would otherwise raise ``TypeError: sequence item N: expected str
    instance, int found`` when joined; a string ``"0"`` would mismatch the
    ``layers_0`` mapping.)
  * ``nnx.Variable`` leaves flatten with a trailing ``value`` key
    (``...-kernel -> value``). That wrapper segment is dropped, since MaxText-Linen
    param keys have no such suffix.

  Scanned / plain Linen string paths (no integer key, no trailing ``value``) are
  returned unchanged.

  Args:
    path_tuple: A path produced by ``jax.tree_util.tree_flatten_with_path`` or
      ``tree_leaves_with_path`` (a sequence of ``DictKey`` / ``SequenceKey`` /
      ``GetAttrKey`` / ``FlattenedIndexKey`` entries).

  Returns:
    The list of string key segments, e.g. ``["decoder", "layers_0", "kernel"]``.
  """
  parts: list[str] = []
  for entry in path_tuple:
    key = getattr(entry, "key", getattr(entry, "idx", getattr(entry, "name", entry)))
    # Fold a layer/expert index (an int, or a numeric string after an Orbax
    # round-trip) into the preceding segment: ["layers", 0] -> "layers_0".
    if (isinstance(key, int) or (isinstance(key, str) and key.isdigit())) and parts:
      parts[-1] = f"{parts[-1]}_{key}"
    else:
      parts.append(str(key))
  # Drop the trailing ``value`` segment that NNX adds for each ``nnx.Variable``
  # leaf (``...-kernel -> value``); MaxText-Linen param keys have no such wrapper.
  if parts and parts[-1] == "value":
    parts.pop()
  return parts


def extract_nnx_weights(weights_dict: dict) -> dict[str, np.ndarray]:
  """Extract weights from NNX checkpoint structure.

  NNX checkpoints have structure: {'decoder': {'decoder_norm': {'scale': {'value': array}}}}
  This function flattens it to: {'params-decoder-decoder_norm-scale': array}

  Args:
    weights_dict: NNX checkpoint weights dictionary

  Returns:
    Dictionary mapping parameter names to weight arrays
  """
  result = {}
  leaves_with_paths = jax.tree_util.tree_leaves_with_path(weights_dict)
  for path_tuple, leaf_value in leaves_with_paths:
    path_keys = param_key_parts_from_path(path_tuple)
    # Skip NNX RNG state variables (not model weights)
    if "to_nnx__rngs" in path_keys or any(k == "rngs" or k.endswith("_rngs") for k in path_keys):
      continue
    maxtext_param_key = "params-" + "-".join(path_keys)
    if not isinstance(leaf_value, (jax.Array, np.ndarray)):
      raise ValueError(f"Leaf value for {maxtext_param_key} is not an array. Type: {type(leaf_value)}.")
    result[maxtext_param_key] = leaf_value
  return result


def extract_linen_weights(weights_dict: dict, prefix: str = "params-") -> dict[str, np.ndarray]:
  """Extract weights from Linen checkpoint structure.

  Linen checkpoints have structure: {'params': {'decoder': {'decoder_norm': {'scale': array}}}}
  This function flattens it to: {'params-decoder-decoder_norm-scale': array}

  Args:
    weights_dict: Linen checkpoint weights dictionary
    prefix: Prefix for parameter keys (defaults to "params-")

  Returns:
    Dictionary mapping parameter names to weight arrays
  """
  result = {}
  leaves_with_paths = jax.tree_util.tree_leaves_with_path(weights_dict)
  for path_tuple, leaf_value in leaves_with_paths:
    path_keys = param_key_parts_from_path(path_tuple)
    maxtext_param_key = prefix + "-".join(path_keys)
    if not isinstance(leaf_value, (jax.Array, np.ndarray)):
      raise ValueError(f"Leaf value for {maxtext_param_key} is not an array. Type: {type(leaf_value)}.")
    result[maxtext_param_key] = leaf_value
  return result


def detect_and_extract_checkpoint(checkpoint_dict: dict) -> dict[str, np.ndarray]:
  """Detect checkpoint type (Linen vs NNX) and extract weights.

  Handles multiple NNX checkpoint variants:
  - Linen: {'params': {'params': {'decoder': {...}, 'token_embedder': ... {WEIGHT_ARRAY}}}}
  - NNX-SFT: {'decoder': {...}, 'token_embedder': ... {'value': WEIGHT_ARRAY}}
  - NNX-RL: {'base': {'decoder': {...}, 'token_embedder': ... {'value': WEIGHT_ARRAY}}}

  Currently, we align all extracted weights to MaxText-Linen naming convention
  like "params-decoder-decoder_norm-scale". This allows reusing the same param_mapping
  for both Linen and NNX checkpoints.

  Args:
    checkpoint_dict: Raw checkpoint dictionary from Orbax

  Returns:
    Dictionary mapping MaxText parameter names to weight arrays
  """
  # Detect checkpoint type by structure
  actual_weights_dict = checkpoint_dict.get("params")

  if actual_weights_dict is None:
    # NNX checkpoint: structure is directly at the root
    # Check for NNX-RL variant with 'base' wrapper
    if "base" in checkpoint_dict and isinstance(checkpoint_dict["base"], dict):
      # NNX-RL: {'base': {'decoder': ..., 'token_embedder': ...}}
      max_logging.log("Detected NNX-RL checkpoint structure (with 'base' wrapper)")
      return extract_nnx_weights(checkpoint_dict["base"])
    else:
      # NNX-SFT: {'decoder': ..., 'token_embedder': ...}
      max_logging.log("Detected NNX-SFT checkpoint structure")
      return extract_nnx_weights(checkpoint_dict)
  else:
    # Linen checkpoint: check if there's a nested 'params' key
    if isinstance(actual_weights_dict, dict) and "params" in actual_weights_dict:
      extra_collections = [k for k in actual_weights_dict if k != "params"]
      if extra_collections:
        max_logging.log(
            f"Detected multi-collection Linen checkpoint structure with collections: {list(actual_weights_dict.keys())}"
        )
        result = {}
        for col_name, col_dict in actual_weights_dict.items():
          result.update(extract_linen_weights(col_dict, prefix=f"{col_name}-"))
        return result
      else:
        actual_weights_dict = actual_weights_dict["params"]
        max_logging.log("Detected Linen checkpoint structure")
    else:
      max_logging.log("Detected Linen checkpoint structure (single params layer)")
    return extract_linen_weights(actual_weights_dict)


def load_hf_dict_from_transformers(model_id: str, token: str, revision: str | None = None, dtype: str = "auto"):
  """Loads the HuggingFace model based on model_id (Eager mode only), used in to_maxtext"""

  # 1. Handle special cases requiring specific model classes
  if model_id in ["Qwen/Qwen3-Omni-30B-A3B-Instruct"]:
    from transformers import Qwen3OmniMoeForConditionalGeneration  # pylint: disable=import-outside-toplevel

    model_classes = [Qwen3OmniMoeForConditionalGeneration]
  # 2. For all other models, use AutoModel cascade logic
  else:
    from transformers import AutoModel, AutoModelForImageTextToText  # pylint: disable=import-outside-toplevel
    # Fallback cascade:
    # 1. AutoModelForCausalLM (Standard text-only LLMs)
    # 2. AutoModelForImageTextToText (Multimodal VLMs with LM head, e.g. Muse-Spark)
    # 3. Base AutoModel (Final fallback)
    model_classes = [AutoModelForCausalLM, AutoModelForImageTextToText, AutoModel]

  # Note: transformers deprecates `torch_dtype` in favor of standard `dtype` in model loading
  last_exception = None
  for model_class in model_classes:
    try:
      hf_model = model_class.from_pretrained(model_id, token=token, revision=revision, dtype=dtype)
      break
    except (ValueError, OSError, RuntimeError, ImportError) as e:
      max_logging.log(f"Failed to load using {model_class.__name__}: {e!r}")
      last_exception = e
  else:
    # This else block is executed if the loop completes without a break.
    error_message = (
        f"Could not load HuggingFace model {model_id} with any of the attempted classes. " f"Last error: {last_exception}"
    )
    raise ValueError(error_message) from last_exception

  return hf_model.state_dict()


_RAW_SAFETENSORS_DTYPES = {
    "BOOL": np.bool_,
    "U8": np.uint8,
    "I8": np.int8,
    "I16": np.int16,
    "U16": np.uint16,
    "I32": np.int32,
    "U32": np.uint32,
    "I64": np.int64,
    "U64": np.uint64,
    "F16": np.float16,
    "BF16": jnp.bfloat16,
    "F32": np.float32,
    "F64": np.float64,
    "F8_E4M3": jnp.float8_e4m3fn,
    "F8_E5M2": jnp.float8_e5m2,
    "F8_E8M0": jnp.float8_e8m0fnu,
}


_MAX_SAFETENSORS_HEADER_BYTES = 100 << 20
_MAX_SAFETENSORS_RANK = 64
_MAX_SAFETENSORS_DIM = int(np.iinfo(np.intp).max)
_SAFETENSORS_NP_FALLBACK_DTYPES = frozenset({"F8_E4M3", "F8_E5M2", "F8_E8M0"})
_SAFETENSORS_DTYPE_RE = re.compile(r"^[A-Z0-9_]{1,32}$")
_HF_SHARED_BLOBS_MARKER = ".huggingface-shared-blobs"
_HF_XET_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_real_dir(path: str) -> bool:
  """Returns whether `path` is an existing non-symlink directory."""
  try:
    return stat.S_ISDIR(os.lstat(path).st_mode)
  except OSError:
    return False


def _is_real_file(path: str) -> bool:
  """Returns whether `path` is an existing non-symlink regular file."""
  try:
    return stat.S_ISREG(os.lstat(path).st_mode)
  except OSError:
    return False


def validate_relative_shard_path(shard: Any, *, require_safetensors: bool = False) -> str:
  """Validates that `shard` is a normalized relative path using `/` separators."""
  if not isinstance(shard, str) or not shard or "\x00" in shard or shard.startswith("/") or "\\" in shard:
    raise ValueError(f"Invalid checkpoint shard path {shard!r}: must be a non-empty relative path.")
  parts = shard.split("/")
  if any(part in ("", ".", "..") for part in parts):
    raise ValueError(f"Invalid checkpoint shard path {shard!r}: '.', '..', and empty segments are not allowed.")
  if any(ntpath.splitdrive(part)[0] for part in parts):
    raise ValueError(f"Invalid checkpoint shard path {shard!r}: drive-prefix segments are not allowed.")
  if require_safetensors and not shard.endswith(".safetensors"):
    raise ValueError(f"Invalid checkpoint shard path {shard!r}: must end with '.safetensors'.")
  return shard


def _hf_hub_repo_dir(real_local_dir: str) -> str | None:
  """Returns the innermost Hugging Face Hub `models--<repo>` dir for `real_local_dir`, if any."""
  cur = real_local_dir
  while True:
    parent, name = os.path.split(cur)
    if not name:
      return None
    grandparent, parent_name = os.path.split(parent)
    repo_dir = os.path.basename(grandparent)
    if parent_name == "snapshots" and repo_dir.startswith("models--"):
      return grandparent if len(repo_dir) > len("models--") else None
    cur = parent


def _in_hf_hub_blobs(joined_path: str, real_shard: str, real_local_dir: str) -> bool:
  """Checks whether `real_shard` sits in the repo's `blobs/` dir or a linked Hub shared blob store."""
  repo_dir = _hf_hub_repo_dir(real_local_dir)
  if repo_dir is None:
    return False
  blobs_dir = os.path.join(repo_dir, "blobs")
  if not _is_real_dir(blobs_dir):
    return False
  shard_name = os.path.basename(real_shard)
  if os.path.dirname(real_shard) == blobs_dir and not shard_name.endswith(".incomplete"):
    return True
  # Support two-hop huggingface_hub v1 shared blobs:
  # snapshots/<rev>/<file> -> ../../blobs/<etag> -> ../../blobs/<2-hex>/<64-hex>.
  if not os.path.islink(joined_path):
    return False
  parent_real = os.path.realpath(os.path.dirname(joined_path))
  if os.path.commonpath([real_local_dir, parent_real]) != real_local_dir:
    return False
  try:
    hop1 = os.path.normpath(os.path.join(parent_real, os.readlink(joined_path)))
    if os.path.dirname(hop1) != blobs_dir or os.path.basename(hop1).endswith(".incomplete") or not os.path.islink(hop1):
      return False
    hop2 = os.path.normpath(os.path.join(blobs_dir, os.readlink(hop1)))
  except OSError:
    return False
  if hop2 != real_shard or _HF_XET_HASH_RE.fullmatch(shard_name) is None:
    return False
  shared_dir = os.path.join(os.path.dirname(repo_dir), "blobs")
  if not _is_real_dir(shared_dir) or not _is_real_file(os.path.join(shared_dir, _HF_SHARED_BLOBS_MARKER)):
    return False
  prefix_dir = os.path.dirname(real_shard)
  return (
      os.path.dirname(prefix_dir) == shared_dir
      and os.path.basename(prefix_dir) == shard_name[:2]
      and _is_real_dir(prefix_dir)
  )


def validate_local_shard_path(
    shard: Any, local_dir: str, *, require_safetensors: bool = False, must_exist: bool = True
) -> str:
  """Validates that a local checkpoint file resolves inside `local_dir` (or HF Hub `blobs/` when present)."""
  validate_relative_shard_path(shard, require_safetensors=require_safetensors)
  real_local_dir = os.path.realpath(local_dir)
  joined = os.path.join(local_dir, shard)
  real_shard = os.path.realpath(joined)
  in_local_dir = os.path.commonpath([real_local_dir, real_shard]) == real_local_dir and real_shard != real_local_dir
  in_blobs_dir = not in_local_dir and must_exist and _in_hf_hub_blobs(joined, real_shard, real_local_dir)
  if not (in_local_dir or in_blobs_dir):
    raise ValueError(
        f"Invalid checkpoint shard path {shard!r}: resolved path escapes {real_local_dir!r} "
        "(pass a repo ID, a --local-dir download, or a standard Hugging Face Hub snapshot)."
    )
  if must_exist:
    try:
      st_mode = os.lstat(real_shard).st_mode
    except FileNotFoundError:
      raise ValueError(f"Invalid checkpoint shard path {shard!r}: target file does not exist.") from None
    if not stat.S_ISREG(st_mode):
      raise ValueError(f"Invalid checkpoint shard path {shard!r}: must be a regular file.")
  return real_shard


@contextlib.contextmanager
def _open_regular_file_rb(path: str | os.PathLike[str], error_message: str, *, follow_symlinks: bool = True):
  """Opens `path` non-blockingly and yields `(file_obj, size)` after confirming it is a regular file."""
  flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
  if not follow_symlinks:
    flags |= getattr(os, "O_NOFOLLOW", 0)
  try:
    fd = os.open(path, flags)
  except OSError as exc:
    if exc.errno in (errno.ELOOP, getattr(errno, "EMLINK", -1)):
      raise ValueError(error_message) from exc
    raise
  try:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
      raise ValueError(error_message)
    with os.fdopen(fd, "rb") as f:
      fd = -1
      yield f, st.st_size
  finally:
    if fd >= 0:
      os.close(fd)


def read_safetensors_index_weight_map(
    index_path: str | os.PathLike[str], label: str, *, follow_symlinks: bool = True
) -> dict[str, Any]:
  """Reads a SafeTensors index JSON file with a size bound and returns its `weight_map` dict."""
  not_reg_err = f"Invalid checkpoint shard path {label!r}: must be a regular file."
  with _open_regular_file_rb(index_path, not_reg_err, follow_symlinks=follow_symlinks) as (f, file_len):
    if file_len > _MAX_SAFETENSORS_HEADER_BYTES:
      raise ValueError(f"Checkpoint index {label!r} exceeds maximum size of {_MAX_SAFETENSORS_HEADER_BYTES} bytes.")
    raw = f.read(_MAX_SAFETENSORS_HEADER_BYTES + 1)
  if len(raw) > _MAX_SAFETENSORS_HEADER_BYTES:
    raise ValueError(f"Checkpoint index {label!r} exceeds maximum size of {_MAX_SAFETENSORS_HEADER_BYTES} bytes.")
  try:
    index_data = json.loads(raw.decode("utf-8"))
  except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
    raise ValueError(f"Invalid checkpoint index JSON in {label!r}: {exc}") from exc
  if not isinstance(index_data, dict):
    raise ValueError(f"Invalid checkpoint index {label!r}: root must be a JSON object.")
  weight_map = index_data.get("weight_map")
  if not isinstance(weight_map, dict):
    raise ValueError(f"Invalid checkpoint index {label!r}: 'weight_map' must be a JSON object.")
  return weight_map


def _short_repr(value: Any, limit: int = 120) -> str:
  """Returns a bounded representation for header keys or dtype codes in error messages."""
  if not isinstance(value, str):
    return f"type={type(value).__name__}"
  if len(value) <= limit:
    return repr(value)
  return f"{value[:limit]!r}...(len={len(value)})"


def safetensors_raw_fallback_dtypes(framework: str) -> frozenset[str]:
  """Returns SafeTensors dtype codes that should use direct reads instead of `safe_open.get_tensor`."""
  return _SAFETENSORS_NP_FALLBACK_DTYPES if framework in ("np", "flax") else frozenset()


def _parse_safetensors_header(sf, file_len: int, ckpt_path: str | os.PathLike[str]) -> tuple[int, dict[str, Any]]:
  """Reads and validates the bounded JSON header from an open SafeTensors file object."""
  header_len_bytes = sf.read(8)
  if len(header_len_bytes) != 8:
    raise ValueError(f"Truncated SafeTensors header length in {ckpt_path!r}.")
  header_len = struct.unpack("<Q", header_len_bytes)[0]
  max_header = min(file_len - 8, _MAX_SAFETENSORS_HEADER_BYTES)
  if header_len == 0 or header_len > max_header:
    raise ValueError(f"Invalid SafeTensors header length {header_len} in {ckpt_path!r}.")
  header_bytes = sf.read(header_len)
  if len(header_bytes) != header_len:
    raise ValueError(f"Truncated SafeTensors header in {ckpt_path!r}.")
  try:
    header = json.loads(header_bytes.decode("utf-8"))
  except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
    raise ValueError(f"Invalid SafeTensors header JSON in {ckpt_path!r}: {exc}") from exc
  if not isinstance(header, dict):
    raise ValueError(f"Invalid SafeTensors header in {ckpt_path!r}: root must be an object.")
  return header_len, header


@contextlib.contextmanager
def _open_safetensors_header(ckpt_path: str | os.PathLike[str], *, follow_symlinks: bool = True):
  """Opens a regular SafeTensors file non-blockingly and yields `(file_obj, file_len, header_len, header)`."""
  not_reg_err = f"Checkpoint path {ckpt_path!r} must be a regular file."
  with _open_regular_file_rb(ckpt_path, not_reg_err, follow_symlinks=follow_symlinks) as (sf, file_len):
    header_len, header = _parse_safetensors_header(sf, file_len, ckpt_path)
    yield sf, file_len, header_len, header


def _validate_safetensors_shape(shape: Any, key: str, ckpt_path: str | os.PathLike[str]) -> tuple[int, ...]:
  """Validates a SafeTensors shape list against rank and dimension bounds."""
  if (
      not isinstance(shape, list)
      or len(shape) > _MAX_SAFETENSORS_RANK
      or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 or d > _MAX_SAFETENSORS_DIM for d in shape)
  ):
    shape_desc = f"len={len(shape)}" if isinstance(shape, list) else f"type={type(shape).__name__}"
    raise ValueError(f"Invalid SafeTensors shape ({shape_desc}) for {key!r} in {ckpt_path!r}.")
  return tuple(shape)


def _read_safetensor_entry(
    raw_state: tuple[Any, int, int, dict[str, Any]], key: str, ckpt_path: str | os.PathLike[str]
) -> np.ndarray:
  """Reads one validated tensor entry from an already-opened SafeTensors header state."""
  if key == "__metadata__":
    raise ValueError(f"Key {key!r} is metadata, not a tensor in {ckpt_path}")
  sf, file_len, header_len, header = raw_state
  if key not in header:
    raise KeyError(f"Key {key!r} not found in {ckpt_path}")
  entry = header[key]
  if not isinstance(entry, dict):
    raise ValueError(f"Invalid SafeTensors metadata entry for {_short_repr(key)} in {ckpt_path!r}.")
  dtype_code = entry.get("dtype")
  if not isinstance(dtype_code, str) or dtype_code not in _RAW_SAFETENSORS_DTYPES:
    raise ValueError(f"Unsupported SafeTensors dtype {_short_repr(dtype_code)} for {_short_repr(key)} in {ckpt_path!r}.")
  np_dtype = np.dtype(_RAW_SAFETENSORS_DTYPES[dtype_code])
  shape = _validate_safetensors_shape(entry.get("shape"), key, ckpt_path)
  offsets = entry.get("data_offsets")
  if (
      not isinstance(offsets, list)
      or len(offsets) != 2
      or any(isinstance(o, bool) or not isinstance(o, int) for o in offsets)
  ):
    off_desc = f"len={len(offsets)}" if isinstance(offsets, list) else f"type={type(offsets).__name__}"
    raise ValueError(f"Invalid SafeTensors data_offsets ({off_desc}) for {key!r} in {ckpt_path!r}.")
  begin, end = offsets
  data_len = file_len - (8 + header_len)
  if begin < 0 or end < begin or end > data_len:
    raise ValueError(f"Out-of-bounds SafeTensors data_offsets for {key!r} in {ckpt_path!r}.")
  byte_len = end - begin
  if byte_len % np_dtype.itemsize != 0:
    raise ValueError(f"SafeTensors byte length mismatch for {key!r} in {ckpt_path!r}.")
  expected_elems = byte_len // np_dtype.itemsize
  if any(d == 0 for d in shape):
    num_elems = 0
  else:
    num_elems = 1
    for d in shape:
      if d > expected_elems // num_elems:
        raise ValueError(f"SafeTensors byte length mismatch for {key!r} in {ckpt_path!r}.")
      num_elems *= d
  if num_elems != expected_elems:
    raise ValueError(f"SafeTensors byte length mismatch for {key!r} in {ckpt_path!r}.")
  sf.seek(8 + header_len + begin)
  raw_bytes = sf.read(byte_len)
  if len(raw_bytes) != byte_len:
    raise ValueError(f"Truncated SafeTensors tensor payload for {key!r} in {ckpt_path!r}.")
  return np.frombuffer(raw_bytes, dtype=np_dtype).reshape(shape).copy()


def read_safetensors_header_specs(
    ckpt_path: str | os.PathLike[str],
    *,
    follow_symlinks: bool = True,
    lookup_cached: Callable[[tuple[int, int, int, int, int]], Any] | None = None,
    allowed_keys: Any = None,
) -> tuple[Any, tuple[int, int, int, int, int]]:
  """Reads `{key: (shape, dtype)}` metadata and `(dev, ino, size, mtime_ns, ctime_ns)` without `mmap`."""
  not_reg_err = f"Checkpoint path {ckpt_path!r} must be a regular file."
  with _open_regular_file_rb(ckpt_path, not_reg_err, follow_symlinks=follow_symlinks) as (sf, file_len):
    st = os.fstat(sf.fileno())
    file_id = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    if lookup_cached is not None:
      cached = lookup_cached(file_id)
      if cached is not None:
        return cached, file_id
    _, header = _parse_safetensors_header(sf, file_len, ckpt_path)
  specs: dict[str, tuple[tuple[int, ...], np.dtype | str]] = {}
  for key, entry in header.items():
    if key == "__metadata__" or (allowed_keys is not None and key not in allowed_keys):
      continue
    if not isinstance(entry, dict):
      raise ValueError(f"Invalid SafeTensors metadata entry for {_short_repr(key)} in {ckpt_path!r}.")
    dtype_code = entry.get("dtype")
    if not isinstance(dtype_code, str) or _SAFETENSORS_DTYPE_RE.fullmatch(dtype_code) is None:
      raise ValueError(
          f"Unsupported SafeTensors dtype {_short_repr(dtype_code)} for {_short_repr(key)} in {ckpt_path!r}."
      )
    shape = _validate_safetensors_shape(entry.get("shape"), key, ckpt_path)
    dt = _RAW_SAFETENSORS_DTYPES.get(dtype_code)
    specs[key] = (shape, np.dtype(dt) if dt is not None else dtype_code)
  return specs, file_id


def read_safetensor_slice(ckpt_path: str | os.PathLike[str], key: str, *, follow_symlinks: bool = True) -> np.ndarray:
  """Reads a single SafeTensors entry directly into a NumPy array without requiring PyTorch."""
  if key == "__metadata__":
    raise ValueError(f"Key {key!r} is metadata, not a tensor in {ckpt_path}")
  with _open_safetensors_header(ckpt_path, follow_symlinks=follow_symlinks) as raw_state:
    return _read_safetensor_entry(raw_state, key, ckpt_path)


def load_hf_dict_from_safetensors(model_id_or_path, token, revision, framework="pt"):
  """
  If the safetensor contains more HF keys than MaxText model,
  these HF keys will be loaded but ignored during conversion.
  For example, if maxtext has deepseek3 with mtp=false,
  then safetensor weight with prefix `model.layers.61` will be the extra keys.
  """
  # Determine if the path is local or remote
  is_local = os.path.isdir(model_id_or_path)
  if is_local:
    local_path = model_id_or_path
  else:
    # Download only the safetensors files to the local HF cache
    local_path = snapshot_download(
        repo_id=model_id_or_path,
        token=token,
        revision=revision,
    )
  # load safetensors
  ckpt_paths = sorted(pathlib.Path(local_path).rglob("[!.]*.safetensors"))
  hf_state_dict = {}
  max_logging.log(f"Loading {len(ckpt_paths)} checkpoints")
  for ckpt_path in tqdm(ckpt_paths, total=len(ckpt_paths)):
    open_path = ckpt_path
    if is_local:
      rel_path = os.path.relpath(ckpt_path, local_path).replace(os.sep, "/")
      open_path = validate_local_shard_path(rel_path, local_path, require_safetensors=True)
    fallback_dtypes = set(safetensors_raw_fallback_dtypes(framework))
    with contextlib.ExitStack() as stack:
      f = stack.enter_context(safe_open(open_path, framework=framework, device="cpu"))
      raw_state = None
      for key in f.keys():
        dtype_code = f.get_slice(key).get_dtype() if framework in ("np", "flax") else None
        if dtype_code not in fallback_dtypes:
          try:
            hf_state_dict[key] = f.get_tensor(key)
            continue
          except (AttributeError, TypeError):
            if dtype_code is not None and dtype_code in _RAW_SAFETENSORS_DTYPES:
              fallback_dtypes.add(dtype_code)
        if raw_state is None:
          raw_state = stack.enter_context(_open_safetensors_header(open_path, follow_symlinks=not is_local))
        hf_state_dict[key] = _read_safetensor_entry(raw_state, key, open_path)
  return hf_state_dict


def load_passthrough_hf_weights_by_prefix(
    model_id_or_path: str,
    prefixes: tuple[str, ...],
    token: str | None = None,
    existing_keys: set[str] | None = None,
) -> dict[str, np.ndarray]:
  """Loads untouched HF tensors matching prefixes (e.g. encoder-free multimodal weights).

  For Hugging Face Hub repos, resolves `model.safetensors.index.json` first and downloads only the
  shards containing keys matching `prefixes` (falling back to `model.safetensors` for single-file
  repos) instead of downloading the entire checkpoint.
  """
  skip = existing_keys or set()
  if model_id_or_path.startswith("gs://"):
    max_logging.warning(
        f"Skipping HF passthrough weight load from GCS path {model_id_or_path!r}; pass a local directory or HF repo ID."
    )
    return {}
  is_local = os.path.isdir(model_id_or_path)
  if is_local:
    ckpt_paths = sorted(pathlib.Path(model_id_or_path).rglob("[!.]*.safetensors"))
  else:
    try:
      index_path = hf_hub_download(
          repo_id=model_id_or_path,
          filename="model.safetensors.index.json",
          token=token,
      )
    except (FileNotFoundError, OSError, EntryNotFoundError):
      try:
        ckpt_paths = [pathlib.Path(hf_hub_download(repo_id=model_id_or_path, filename="model.safetensors", token=token))]
      except (FileNotFoundError, OSError, EntryNotFoundError):
        ckpt_paths = []
    else:
      weight_map = read_safetensors_index_weight_map(index_path, "model.safetensors.index.json")
      shard_files = sorted(
          {
              validate_relative_shard_path(shard, require_safetensors=True)
              for key, shard in weight_map.items()
              if key not in skip and any(key.startswith(p) for p in prefixes)
          }
      )
      ckpt_paths = [
          pathlib.Path(hf_hub_download(repo_id=model_id_or_path, filename=shard, token=token)) for shard in shard_files
      ]
  passthrough: dict[str, np.ndarray] = {}
  for ckpt_path in ckpt_paths:
    open_path = ckpt_path
    if is_local:
      rel_path = os.path.relpath(ckpt_path, model_id_or_path).replace(os.sep, "/")
      open_path = validate_local_shard_path(rel_path, model_id_or_path, require_safetensors=True)
    with safe_open(open_path, framework="flax", device="cpu") as f:
      for key in f.keys():
        if key not in skip and any(key.startswith(p) for p in prefixes):
          try:
            passthrough[key] = np.asarray(f.get_tensor(key))
          except (AttributeError, TypeError):
            passthrough[key] = read_safetensor_slice(open_path, key, follow_symlinks=not is_local)
  if not passthrough:
    max_logging.warning(f"No passthrough HF tensors matched prefixes {prefixes} in {model_id_or_path!r}.")
  return passthrough


def shard_jax_weights(jax_weights, device_count, mem_info):
  """Shards the checkpoint weights across the simulated devices.

  Args:
    jax_weights: Pytree of model weights (numpy arrays).
    device_count: The number of simulated devices.
    mem_info: Process object to track memory usage.

  Returns:
    Pytree of sharded JAX arrays.
  """
  # Setup mesh & sharding specs
  if len(jax.devices()) != device_count:
    max_logging.log(
        "WARNING: hardware/simulated device mismatch. "
        f"Actual JAX devices: {len(jax.devices())}, Requested count: {device_count}."
    )
  max_logging.log(f"Shard weights across {len(jax.devices())} devices")
  max_logging.log("Note: Axis 0 sharding is the default and will not be logged individually.")
  # Pre-define sharding specs
  mesh = jax.sharding.Mesh(jax.devices(), "checkpoint_sharding_axis")
  # No sharding (replicated specifically for 0D scalars)
  s0 = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  # Sharding along axis 0
  s1 = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("checkpoint_sharding_axis"))
  # Sharding along axis 1
  s2 = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "checkpoint_sharding_axis"))
  # No sharding (replicated)
  s3 = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None))

  def checkpoint_device_put(arr):
    """Determines correct sharding spec based on shape and shards the input array.

    Args:
      arr: A numpy array (or jax array).

    Returns:
      A sharded jax array.
    """
    if not isinstance(arr, (np.ndarray, jax.Array)):
      # materialize lazy tensor
      arr = np.array(arr)

    if len(arr.shape) == 0:
      max_logging.log("0D scalar detected, replicating")
      return jax.device_put(arr, device=s0)
    elif arr.shape[0] % device_count == 0:
      # Sharding axis 0: Omit log for brevity per the summary log above.
      return jax.device_put(arr, device=s1)
    elif len(arr.shape) > 1 and arr.shape[1] % device_count == 0:
      max_logging.log(f"Sharding axis 1. Tensor shape {arr.shape}")
      return jax.device_put(arr, device=s2)
    else:
      max_logging.log(f"Not sharding. Tensor shape {arr.shape}")
      return jax.device_put(arr, device=s3)

  # Weight sharding
  start = time.time()
  # convert all weights to jax.numpy with sharding if applicable
  jax_weights_flat, jax_weights_struct = tree.flatten(jax_weights)
  del jax_weights
  gc.collect()

  jax_weights_new = []
  jax_weights_flat.reverse()
  num_weights = len(jax_weights_flat)
  for _ in tqdm(range(num_weights)):
    jax_weight = jax_weights_flat.pop()
    jax_weights_new.append(checkpoint_device_put(jax_weight))
    del jax_weight
    gc.collect()
    logging.debug("Memory usage: %f GB", mem_info.memory_info().rss / (1024**3))

  jax_weights = tree.unflatten(jax_weights_struct, jax_weights_new)
  max_logging.log(f"Elapse for checkpoint sharding: {(time.time() - start) / 60:.2f} min")

  return jax_weights


def save_weights_to_checkpoint(
    maxtext_model_path: str,
    jax_weights: dict,
    device_count: int,
    use_ocdbt: bool,
    use_zarr3: bool,
    config=None,
):
  """Saves model weights to a MaxText-compatible checkpoint with optional sharding.

  This function handles the conversion of NumPy weights into sharded JAX arrays
  across a specified number of simulated devices. If the device count is 1,
  the sharding and JAX conversion steps are skipped.

  Args:
      maxtext_model_path: The destination directory or URI for the MaxText checkpoint.
      jax_weights: A dictionary mapping parameter names to weight arrays (typically NumPy).
      device_count: The number of simulated devices to shard across. If 1, weights
          are saved in their original format.
      use_ocdbt: If True, enables the Optimized Checkpoint Database with Transactions
          (OCDBT) format for improved metadata handling.
      use_zarr3: If True, uses the Zarr3 storage format for the underlying array data.
      config: Optional config to save with checkpoint metadata and size Orbax write buffers.
  """
  mem_info = psutil.Process()
  logging.debug("Memory usage: %f GB", mem_info.memory_info().rss / (1024**3))
  gc.collect()

  # Weight sharding
  if device_count > 1:
    jax_weights = shard_jax_weights(jax_weights, device_count, mem_info)
  else:
    # If number of simulated devices is 1, SKIP sharding and SKIP jax conversion.
    max_logging.log("Single device: Skip sharding")

  # Save checkpoint
  start = time.time()
  # dummy configs for the checkpoint_manager
  step_number_to_save_new_ckpt = 0
  enable_checkpointing = True
  async_checkpointing = False
  save_interval_steps = 1

  checkpoint_manager = checkpointing.create_orbax_checkpoint_manager(
      maxtext_model_path,
      enable_checkpointing,
      async_checkpointing,
      save_interval_steps,
      use_ocdbt=use_ocdbt,
      use_zarr3=use_zarr3,
      # Sets Orbax-V1 I/O write timeout to 60 minutes (up from 20-minute default) to facilitate large model saving.
      enable_continuous_checkpointing=True,
      # Pass when set on config; standalone callers pass config=None and keep the 96 GB default.
      **(
          {"checkpoint_storage_concurrent_gb": config.checkpoint_storage_concurrent_gb}
          if getattr(config, "checkpoint_storage_concurrent_gb", None) is not None
          else {}
      ),
  )
  if checkpoint_manager is None:
    raise RuntimeError("Failed to create Orbax checkpoint manager.")

  params = jax_weights if (isinstance(jax_weights, dict) and "params" in jax_weights) else {"params": jax_weights}
  state_new = train_state.TrainState(
      step=step_number_to_save_new_ckpt, apply_fn=None, params=params, tx=None, opt_state={}  # type: ignore
  )

  logging.debug("Memory usage: %f GB", mem_info.memory_info().rss / (1024**3))
  if checkpointing.save_checkpoint(checkpoint_manager, step_number_to_save_new_ckpt, state_new, config=config):
    max_logging.log(f"saved a checkpoint at step {step_number_to_save_new_ckpt}")
  # Upon preemption, exit when and only when all ongoing saves are complete.
  checkpointing.wait_until_finished(checkpoint_manager)

  max_logging.log(f"Elapse for checkpoint save: {(time.time() - start) / 60:.2f} min")
