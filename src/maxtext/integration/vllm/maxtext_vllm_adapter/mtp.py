# Copyright 2026 Google LLC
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

"""Standalone vLLM draft-model adapter and HF weight loader for MaxText MTP."""

import fcntl
import hashlib
import json
import os
from pathlib import PurePosixPath
import stat
import tempfile
from typing import Any

from etils import epath
from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
from jax import numpy as jnp
from jax.sharding import Mesh
import numpy as np

from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE
from maxtext.integration.vllm.hybrid_cache_utils import normalize_vllm_input_positions
from maxtext.utils import max_logging
from maxtext.utils import model_creation_utils
try:
  from vllm.config import VllmConfig
  from .adapter import AttentionMetadata, generate_maxtext_config
except ImportError:  # Trainer environments without vllm only use load_mtp_block_from_hf.
  VllmConfig = Any  # type: ignore[misc,assignment]
  AttentionMetadata = Any  # type: ignore[misc,assignment]
  generate_maxtext_config = None  # type: ignore[assignment]


def _dequantize_fp8_blockwise(weight: np.ndarray, scale_inv: np.ndarray) -> np.ndarray:
  """Dequantizes a 2D FP8 weight matrix using its blockwise weight_scale_inv tensor."""
  w = np.asarray(weight, dtype=np.float32)
  s = np.asarray(scale_inv, dtype=np.float32)
  if w.ndim == 2 and s.ndim == 2:
    if w.shape[0] % s.shape[0] == 0 and w.shape[1] % s.shape[1] == 0:
      bm = w.shape[0] // s.shape[0]
      bn = w.shape[1] // s.shape[1]
      return (w.reshape(s.shape[0], bm, s.shape[1], bn) * s[:, None, :, None]).reshape(w.shape)
    bm = (w.shape[0] + s.shape[0] - 1) // s.shape[0]
    bn = (w.shape[1] + s.shape[1] - 1) // s.shape[1]
    s_exp = np.repeat(np.repeat(s, bm, axis=0), bn, axis=1)[: w.shape[0], : w.shape[1]]
    return w * s_exp
  return w * s


def _atomic_copy(remote_path: epath.Path, local_path: str) -> None:
  """Copies a remote file via a sibling temp file + os.replace so partial writes never persist."""
  parent_dir = os.path.dirname(os.path.abspath(local_path))
  with tempfile.NamedTemporaryFile(
      dir=parent_dir, prefix=f".{os.path.basename(local_path)}.", suffix=".tmp", delete=False
  ) as tmp_file:
    tmp_path = tmp_file.name
  try:
    remote_path.copy(tmp_path, overwrite=True)
    os.replace(tmp_path, local_path)
  except BaseException:
    if os.path.exists(tmp_path):
      os.remove(tmp_path)
    raise


def _atomic_write_text(local_path: str, text: str) -> None:
  """Writes text via a sibling temp file + os.replace so partial writes never persist."""
  parent_dir = os.path.dirname(os.path.abspath(local_path))
  tmp_path = None
  try:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=parent_dir,
        prefix=f".{os.path.basename(local_path)}.",
        suffix=".tmp",
        delete=False,
    ) as tmp_file:
      tmp_path = tmp_file.name
      tmp_file.write(text)
    os.replace(tmp_path, local_path)
  except BaseException:
    if tmp_path is not None and os.path.exists(tmp_path):
      os.remove(tmp_path)
    raise


def _ensure_private_cache_root() -> str:
  """Creates and validates a user-private (0o700) staging root for GCS MTP checkpoints."""
  xdg_cache = os.environ.get("XDG_CACHE_HOME")
  if xdg_cache:
    root = os.path.join(xdg_cache, "maxtext", "mtp_hf")
  else:
    home_dir = os.path.expanduser("~")
    if home_dir and home_dir != "~" and os.path.isdir(home_dir):
      root = os.path.join(home_dir, ".cache", "maxtext", "mtp_hf")
    else:
      return tempfile.mkdtemp(prefix="maxtext_mtp_hf_")
  os.makedirs(os.path.dirname(root), mode=0o700, exist_ok=True)
  try:
    os.mkdir(root, 0o700)
    os.chmod(root, 0o700)
  except FileExistsError:
    pass
  st = os.lstat(root)
  if not stat.S_ISDIR(st.st_mode):
    raise PermissionError(f"MTP cache root {root!r} must be a non-symlink directory.")
  if st.st_uid != os.geteuid():
    raise PermissionError(f"MTP cache root {root!r} is owned by uid {st.st_uid}, expected {os.geteuid()}.")
  if st.st_mode & 0o077:
    raise PermissionError(
        f"MTP cache root {root!r} must be user-private (mode 0o700), got {oct(stat.S_IMODE(st.st_mode))}."
    )
  return root


def _validate_shard_path(shard: Any, local_dir: str) -> str:
  """Validates a checkpoint shard path from index.json stays strictly within local_dir."""
  if not isinstance(shard, str) or not shard or shard.startswith(("/", "\\")) or "\\" in shard:
    raise ValueError(f"Invalid checkpoint shard path {shard!r}: must be a non-empty relative path.")
  posix_path = PurePosixPath(shard)
  if posix_path.is_absolute() or not posix_path.parts or any(part in ("", ".", "..") for part in posix_path.parts):
    raise ValueError(f"Invalid checkpoint shard path {shard!r}: path traversal or empty segments are not allowed.")
  real_local_dir = os.path.realpath(local_dir)
  shard_local = os.path.join(local_dir, shard)
  real_shard = os.path.realpath(shard_local)
  if os.path.commonpath([real_local_dir, real_shard]) != real_local_dir or real_shard == real_local_dir:
    raise ValueError(f"Invalid checkpoint shard path {shard!r}: resolved path escapes {real_local_dir!r}.")
  return shard_local


def _stage_gcs_mtp_hf_checkpoint(gcs_uri: str) -> str:
  """Stages index.json and mtp.* safetensors shards from a gs:// URI to a user-private cache."""
  cache_root = _ensure_private_cache_root()
  cache_key = hashlib.sha256(gcs_uri.rstrip("/").encode("utf-8")).hexdigest()[:16]
  local_dir = os.path.join(cache_root, cache_key)
  lock_path = os.path.join(cache_root, f"{cache_key}.lock")
  done_marker = os.path.join(local_dir, ".done")
  with open(lock_path, "w", encoding="utf-8") as lock_file:
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
    if os.path.exists(done_marker):
      return local_dir
    os.makedirs(local_dir, mode=0o700, exist_ok=True)
    remote_dir = epath.Path(gcs_uri)
    cfg_remote = remote_dir / "config.json"
    cfg_local = os.path.join(local_dir, "config.json")
    if cfg_remote.exists() and not os.path.exists(cfg_local):
      _atomic_copy(cfg_remote, cfg_local)
    index_remote = remote_dir / "model.safetensors.index.json"
    single_remote = remote_dir / "model.safetensors"
    if index_remote.exists():
      index_local = os.path.join(local_dir, "model.safetensors.index.json")
      index_text = index_remote.read_text()
      weight_map = json.loads(index_text).get("weight_map", {})
      if not isinstance(weight_map, dict):
        raise ValueError(f"Invalid weight_map in {gcs_uri}/model.safetensors.index.json")
      validated_shards = {shard: _validate_shard_path(shard, local_dir) for shard in set(weight_map.values())}
      mtp_shards = sorted({shard for k, shard in weight_map.items() if k.startswith("mtp.")})
      if not mtp_shards:
        raise ValueError(f"No mtp.* keys found in {gcs_uri}/model.safetensors.index.json")
      _atomic_write_text(index_local, index_text)
      for shard in mtp_shards:
        shard_local = validated_shards[shard]
        if not os.path.exists(shard_local):
          os.makedirs(os.path.dirname(shard_local), mode=0o700, exist_ok=True)
          max_logging.log(f"Staging MTP safetensors shard {shard} from {gcs_uri} to {local_dir}...")
          _atomic_copy(remote_dir / shard, shard_local)
    elif single_remote.exists():
      shard_local = os.path.join(local_dir, "model.safetensors")
      if not os.path.exists(shard_local):
        _atomic_copy(single_remote, shard_local)
    else:
      raise FileNotFoundError(f"No model.safetensors.index.json or model.safetensors found at {gcs_uri}")
    _atomic_write_text(done_marker, "ok\n")
  return local_dir


def _build_mtp_hf_text_config(config, hf_config_dict: dict | None) -> dict[str, Any]:
  """Builds the HF `text_config` dict for MTP mapping from MaxText config + HF config.json."""
  text_cfg: dict[str, Any] = {}
  attr_sources = (
      ("hidden_size", ("emb_dim", "base_emb_dim")),
      ("num_hidden_layers", ("num_decoder_layers", "base_num_decoder_layers")),
      ("num_attention_heads", ("num_query_heads", "base_num_query_heads")),
      ("num_key_value_heads", ("base_num_kv_heads",)),
      ("head_dim", ("head_dim",)),
      ("num_experts", ("num_experts",)),
      ("moe_intermediate_size", ("base_moe_mlp_dim", "moe_mlp_dim")),
      ("linear_num_key_heads", ("gdn_num_key_heads",)),
      ("linear_num_value_heads", ("gdn_num_value_heads",)),
      ("linear_key_head_dim", ("gdn_key_head_dim",)),
      ("linear_value_head_dim", ("gdn_value_head_dim",)),
  )
  for hf_key, mt_attrs in attr_sources:
    for attr in mt_attrs:
      val = getattr(config, attr, None)
      if val is not None:
        text_cfg[hf_key] = int(val)
        break
  if isinstance(hf_config_dict, dict):
    src_text = hf_config_dict.get("text_config", hf_config_dict)
    if isinstance(src_text, dict):
      for k, v in src_text.items():
        if v is not None:
          text_cfg[k] = v
  required = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim")
  missing = [k for k in required if not text_cfg.get(k)]
  if text_cfg.get("num_experts", 1) > 1 and not text_cfg.get("moe_intermediate_size"):
    missing.append("moe_intermediate_size")
  if missing:
    raise ValueError(f"Missing required HF config fields for MTP weight loading: {missing}")
  return text_cfg


def load_mtp_block_from_hf(
    model: nnx.Module,
    config,
    mesh: jax.sharding.Mesh,
    hf_checkpoint_path: str,
    hf_config_dict: dict | None = None,
) -> bool:
  """Populates `model.mtp_block` from HuggingFace safetensors using MaxText's PARAM_MAPPING.

  Used by ``MaxTextMTPForCausalLM`` to load standalone MTP drafter weights
  directly from HuggingFace safetensors (local path, HF repo, or ``gs://`` URI),
  while trunk embeddings and LM head weights are zero-copy bound from the target
  ``MaxTextForCausalLM`` via ``bind_target_weights()``.
  """
  # pylint: disable=import-outside-toplevel,protected-access
  from maxtext.checkpoint_conversion.to_maxtext import LazyHFLoader, resolve_scale_key
  from maxtext.checkpoint_conversion.utils.param_mapping import (
      HOOK_FNS,
      PARAM_MAPPING,
      QWEN3_5_MAXTEXT_TO_HF_PARAM_HOOK_FN,
      QWEN3_5_MAXTEXT_TO_HF_PARAM_MAPPING,
  )
  from maxtext.checkpoint_conversion.utils.tensor_handling import apply_hook_fns
  from safetensors import safe_open

  if getattr(model, "mtp_block", None) is None:
    raise ValueError("Cannot load MTP weights: model.mtp_block is not initialized.")
  if not hf_checkpoint_path:
    raise ValueError("Cannot load MTP weights: hf_checkpoint_path is empty.")

  hf_token = (
      getattr(config, "hf_access_token", None)
      or os.environ.get("HF_TOKEN")
      or os.environ.get("HUGGING_FACE_HUB_TOKEN")
      or None
  )
  local_or_repo = (
      _stage_gcs_mtp_hf_checkpoint(str(hf_checkpoint_path))
      if str(hf_checkpoint_path).startswith("gs://")
      else str(hf_checkpoint_path)
  )
  if os.path.isdir(local_or_repo):
    files = set(os.listdir(local_or_repo))
    if "model.safetensors.index.json" not in files and "model.safetensors" not in files:
      raise FileNotFoundError(
          f"No model.safetensors.index.json or model.safetensors found in MTP checkpoint dir {local_or_repo}"
      )
    if "model.safetensors.index.json" in files:
      with open(os.path.join(local_or_repo, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        local_weight_map = json.load(f).get("weight_map", {})
      if not isinstance(local_weight_map, dict):
        raise ValueError(f"Invalid weight_map in {local_or_repo}/model.safetensors.index.json")
      for shard in set(local_weight_map.values()):
        _validate_shard_path(shard, local_or_repo)
    if hf_config_dict is None and "config.json" in files:
      with open(os.path.join(local_or_repo, "config.json"), "r", encoding="utf-8") as f:
        hf_config_dict = json.load(f)
  elif hf_config_dict is None:
    from huggingface_hub import hf_hub_download  # pylint: disable=import-outside-toplevel

    cfg_path = hf_hub_download(repo_id=local_or_repo, filename="config.json", token=hf_token)
    with open(cfg_path, "r", encoding="utf-8") as f:
      hf_config_dict = json.load(f)

  text_cfg = _build_mtp_hf_text_config(config, hf_config_dict)
  full_hf_cfg = {"text_config": text_cfg}

  save_dtype = str(getattr(config, "weight_dtype", "bfloat16"))
  loader = LazyHFLoader(local_or_repo, token=hf_token, save_dtype=save_dtype)

  if None in loader.shard_map:
    shard_name = loader.shard_map[None]
    if os.path.isdir(local_or_repo):
      single_shard_path = _validate_shard_path(shard_name, local_or_repo)
    else:
      from huggingface_hub import hf_hub_download  # pylint: disable=import-outside-toplevel

      single_shard_path = hf_hub_download(
          repo_id=local_or_repo,
          filename=shard_name,
          token=hf_token,
          revision=getattr(loader, "revision", None),
      )
    loader._local_shard_paths[shard_name] = single_shard_path  # pylint: disable=protected-access
    with safe_open(single_shard_path, framework="np") as sf:
      available_hf_keys = set(sf.keys())
  else:
    available_hf_keys = {k for k in loader.shard_map if k is not None}
  if not any(k.startswith("mtp.") for k in available_hf_keys):
    raise ValueError(f"No mtp.* keys found in HF checkpoint {hf_checkpoint_path}.")

  model_key = str(getattr(config, "model_name", "")).replace("-Instruct", "")
  map_fn = PARAM_MAPPING.get(model_key, QWEN3_5_MAXTEXT_TO_HF_PARAM_MAPPING)
  hook_fn_builder = HOOK_FNS.get(model_key, QWEN3_5_MAXTEXT_TO_HF_PARAM_HOOK_FN)
  mapping = map_fn(full_hf_cfg, config, scan_layers=False)
  hooks = hook_fn_builder(full_hf_cfg, config, scan_layers=False, saving_to_hf=False)

  mtp_sharded_state = nnx.state(model.mtp_block).filter(
      lambda path, var: (
          (not path or str(getattr(path[0], "key", path[0])) != "decoder")
          and not isinstance(var, (nnx.RngState, nnx.Cache, nnx.Intermediate, nnx.BatchStat))
      )
  )
  # Use `_logical_partition_specs` rather than `nnx.get_partition_spec`, because
  # callers hold `logical_axis_rules` open and physical mesh tuples would defeat
  # `_VLLM_ZERO_PAD_AXES` dispatch in `_align_checkpoint_to_model_shapes`.
  mtp_logical_axes = model_creation_utils._logical_partition_specs(mtp_sharded_state)

  def _to_dict(tree, unwrap_fn):
    if isinstance(tree, nnx.Variable):
      return unwrap_fn(tree)
    if hasattr(tree, "items"):
      return {k: _to_dict(v, unwrap_fn) for k, v in tree.items()}
    return tree

  mtp_model_arrays = _to_dict(mtp_sharded_state, lambda v: v.get_value() if hasattr(v, "get_value") else v[...])

  replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  ckpt_mtp: dict[str, Any] = {}
  evenly_shardable = model_creation_utils._stored_shape_evenly_shardable

  raw_block_size = getattr(config, "weight_block_size", None)
  block_size = raw_block_size[0] if isinstance(raw_block_size, (list, tuple)) else (raw_block_size or 128)

  def _scale_dim(dim: int) -> int:
    return dim if dim < block_size else dim // block_size

  def _resolve_target(key_str: str):
    parts = key_str.split("-")[2:]
    parent = mtp_model_arrays
    for p in parts[:-1]:
      parent = parent.get(p, {}) if isinstance(parent, dict) else {}
    if not isinstance(parent, dict):
      return None
    leaf_name = parts[-1]
    if leaf_name in parent:
      return parts, leaf_name, parent[leaf_name]
    if leaf_name in ("wi_0", "wi_1") and "wi" in parent:
      return parts, leaf_name, parent["wi"]
    if leaf_name in ("wi_0_scale", "wi_1_scale") and "wi_scale" in parent:
      return parts, leaf_name, parent["wi_scale"]
    return None

  def _resolve_unpadded_shape(key_str: str, leaf: str, target_arr) -> tuple[int, ...]:
    if key_str.endswith(("-key-kernel", "-value-kernel")) and target_arr.ndim == 3:
      return (target_arr.shape[0], int(text_cfg["num_key_value_heads"]), target_arr.shape[2])
    if key_str.endswith(("-key-kernel_scale", "-value-kernel_scale")) and target_arr.ndim == 3:
      return (target_arr.shape[0], _scale_dim(int(text_cfg["num_key_value_heads"])), target_arr.shape[2])
    if leaf in ("wi_0", "wi_1"):
      return (
          target_arr.shape[0],
          target_arr.shape[1],
          int(text_cfg.get("moe_intermediate_size", target_arr.shape[2] // 2)),
      )
    if leaf in ("wi_0_scale", "wi_1_scale") and target_arr.ndim == 3:
      moe_dim = text_cfg.get("moe_intermediate_size")
      if moe_dim is not None:
        return (target_arr.shape[0], target_arr.shape[1], _scale_dim(int(moe_dim)))
    if leaf == "wo" and target_arr.ndim == 3:
      return (
          target_arr.shape[0],
          int(text_cfg.get("moe_intermediate_size", target_arr.shape[1])),
          target_arr.shape[2],
      )
    if leaf == "wo_scale" and target_arr.ndim == 3:
      moe_dim = text_cfg.get("moe_intermediate_size")
      if moe_dim is not None:
        return (target_arr.shape[0], _scale_dim(int(moe_dim)), target_arr.shape[2])
    return target_arr.shape

  def _store_leaf(parts: list[str], leaf_name: str, sharded_arr) -> None:
    node = ckpt_mtp
    for p in parts[:-1]:
      node = node.setdefault(p, {})
    node[leaf_name] = sharded_arr

  def _shard_numpy(raw_np: np.ndarray, target_arr):
    sharding = target_arr.sharding if evenly_shardable(target_arr, raw_np.shape) else replicated_sharding
    return jax.make_array_from_callback(
        raw_np.shape,
        sharding,
        lambda idx, a=raw_np, dt=target_arr.dtype: jnp.asarray(a[idx], dtype=dt),
    )

  def _get_hf_tensor_maybe_dequant(hf_key: str, target_dtype) -> np.ndarray:
    scale_key = f"{hf_key}_scale_inv"
    is_fp8_target = "float8" in str(target_dtype)
    if not is_fp8_target and scale_key in available_hf_keys:
      w_f32 = loader.get_tensor(hf_key, dtype="float32")
      s_f32 = loader.get_tensor(scale_key, dtype="float32")
      return _dequantize_fp8_blockwise(w_f32, s_f32).astype(np.dtype(target_dtype))
    return loader.get_tensor(hf_key)

  def _load_expert_list(hf_list: list[str], unpadded_shape: tuple[int, ...], target_arr, hook):
    sharding = target_arr.sharding if evenly_shardable(target_arr, unpadded_shape) else replicated_sharding
    addr_map = sharding.addressable_devices_indices_map(unpadded_shape)
    slice_shape = unpadded_shape[1:]
    needed_experts = sorted({e for idx in addr_map.values() for e in range(*idx[0].indices(len(hf_list)))})
    expert_cache = {
        e: apply_hook_fns(_get_hf_tensor_maybe_dequant(hf_list[e], target_arr.dtype), slice_shape, hook)
        for e in needed_experts
    }
    actual_shape = (len(hf_list),) + expert_cache[needed_experts[0]].shape
    sharding = target_arr.sharding if evenly_shardable(target_arr, actual_shape) else replicated_sharding
    addr_map = sharding.addressable_devices_indices_map(actual_shape)
    # If sharding widened (e.g. EP -> replicated), fetch any experts not yet in the host-local cache.
    missing_experts = sorted(
        {e for idx in addr_map.values() for e in range(*idx[0].indices(len(hf_list))) if e not in expert_cache}
    )
    for e in missing_experts:
      expert_cache[e] = apply_hook_fns(_get_hf_tensor_maybe_dequant(hf_list[e], target_arr.dtype), slice_shape, hook)
    device_buffers = []
    for dev, idx in addr_map.items():
      exp_indices = range(*idx[0].indices(len(hf_list)))
      stacked = np.stack([expert_cache[e] for e in exp_indices], axis=0)
      if len(idx) > 1:
        stacked = stacked[(slice(None),) + idx[1:]]
      device_buffers.append(jax.device_put(jnp.asarray(stacked, dtype=target_arr.dtype), dev))
    return jax.make_array_from_single_device_arrays(actual_shape, sharding, device_buffers)

  for mt_key, hf_source in mapping.items():
    if isinstance(mt_key, tuple):
      if not mt_key or not all(isinstance(k, str) and k.startswith("params-mtp_block-") for k in mt_key):
        continue
      resolved_subs = [_resolve_target(k) for k in mt_key]
      if not any(r is not None for r in resolved_subs):
        continue
      hook = hooks.get(mt_key)
      if isinstance(hf_source, str) and (not available_hf_keys or hf_source in available_hf_keys):
        transformed = apply_hook_fns(loader.get_tensor(hf_source), None, hook)
        for sub_idx, resolved in enumerate(resolved_subs):
          if resolved is None:
            continue
          sub_parts, sub_leaf, sub_target = resolved
          _store_leaf(sub_parts, sub_leaf, _shard_numpy(transformed[..., sub_idx], sub_target))
      elif isinstance(hf_source, str) and hf_source.endswith(".mlp.experts.gate_up_proj"):
        layer_prefix = hf_source.split(".mlp.experts.")[0]
        num_experts = int(text_cfg.get("num_experts", getattr(config, "num_experts", 1)))
        per_expert_suffixes = ("gate_proj.weight", "up_proj.weight")
        for sub_idx, (sub_key, resolved) in enumerate(zip(mt_key, resolved_subs)):
          if resolved is None:
            continue
          sub_parts, sub_leaf, sub_target = resolved
          hf_list = [f"{layer_prefix}.mlp.experts.{e}.{per_expert_suffixes[sub_idx]}" for e in range(num_experts)]
          if available_hf_keys and hf_list[0] not in available_hf_keys:
            raise KeyError(f"Neither '{hf_source}' nor '{hf_list[0]}' found in {hf_checkpoint_path} for '{sub_key}'.")
          sub_unpadded = _resolve_unpadded_shape(sub_key, sub_leaf, sub_target)
          _store_leaf(
              sub_parts,
              sub_leaf,
              _load_expert_list(hf_list, sub_unpadded, sub_target, lambda t, _s=None: t.T),
          )
      continue

    if not isinstance(mt_key, str) or not mt_key.startswith("params-mtp_block-"):
      continue
    resolved = _resolve_target(mt_key)
    if resolved is None:
      continue
    parts, leaf_name, target_arr = resolved
    unpadded_shape = _resolve_unpadded_shape(mt_key, leaf_name, target_arr)
    hook = hooks.get(mt_key)

    if isinstance(hf_source, list):
      first_resolved = resolve_scale_key(hf_source[0], available_hf_keys) if available_hf_keys else hf_source[0]
      if available_hf_keys and first_resolved not in available_hf_keys:
        if leaf_name == "wo":
          layer_prefix = hf_source[0].split(".mlp.experts.")[0]
          down_key = f"{layer_prefix}.mlp.experts.down_proj"
          if down_key not in available_hf_keys:
            raise KeyError(f"Neither '{hf_source[0]}' nor '{down_key}' found in {hf_checkpoint_path} for '{mt_key}'.")
          raw_np = np.swapaxes(loader.get_tensor(down_key), -1, -2)
          sharded_arr = _shard_numpy(raw_np, target_arr)
        else:
          raise KeyError(f"Expected HF key '{hf_source[0]}' for '{mt_key}' not found in {hf_checkpoint_path}.")
      else:
        sharded_arr = _load_expert_list(hf_source, unpadded_shape, target_arr, hook)
    elif (
        isinstance(hf_source, str)
        and leaf_name == "wo"
        and hf_source.endswith(".mlp.experts.down_proj")
        and available_hf_keys
        and hf_source not in available_hf_keys
    ):
      layer_prefix = hf_source.split(".mlp.experts.")[0]
      num_experts = int(text_cfg.get("num_experts", getattr(config, "num_experts", 1)))
      hf_list = [f"{layer_prefix}.mlp.experts.{e}.down_proj.weight" for e in range(num_experts)]
      if hf_list[0] not in available_hf_keys:
        raise KeyError(f"Neither '{hf_source}' nor '{hf_list[0]}' found in {hf_checkpoint_path} for '{mt_key}'.")
      sharded_arr = _load_expert_list(hf_list, unpadded_shape, target_arr, lambda t, _s=None: t.T)
    else:
      raw_np = apply_hook_fns(_get_hf_tensor_maybe_dequant(hf_source, target_arr.dtype), unpadded_shape, hook)
      sharded_arr = _shard_numpy(raw_np, target_arr)

    _store_leaf(parts, leaf_name, sharded_arr)

  with mesh:
    ckpt_mtp = model_creation_utils._fuse_moe_weights(ckpt_mtp, mtp_model_arrays, config)

    def _filter_keys(ckpt, model_dict):
      if not hasattr(ckpt, "items") or not hasattr(model_dict, "items"):
        return ckpt
      return {k: _filter_keys(ckpt[k], model_dict[k]) for k in model_dict if k in ckpt}

    ckpt_mtp = _filter_keys(ckpt_mtp, mtp_model_arrays)

    def _collect_missing_leaves(model_node, ckpt_node, prefix=""):
      if isinstance(model_node, dict):
        missing = []
        ckpt_is_dict = isinstance(ckpt_node, dict)
        for k, v in model_node.items():
          child_path = f"{prefix}.{k}" if prefix else str(k)
          if not ckpt_is_dict or k not in ckpt_node:
            missing.extend(_collect_missing_leaves(v, None, child_path))
          else:
            missing.extend(_collect_missing_leaves(v, ckpt_node[k], child_path))
        return missing
      return [prefix] if ckpt_node is None else []

    missing_leaves = _collect_missing_leaves(mtp_model_arrays, ckpt_mtp)
    if missing_leaves:
      raise ValueError(
          f"MTP checkpoint {hf_checkpoint_path} left {len(missing_leaves)} expected parameter leaf(s) unpopulated: "
          f"{missing_leaves[:10]}"
      )

    def _align_tree(ckpt, model_arr, axes):
      if isinstance(ckpt, dict):
        return {k: _align_tree(v, model_arr[k], axes.get(k) if isinstance(axes, dict) else None) for k, v in ckpt.items()}
      if not isinstance(ckpt, (jax.Array, jax.ShapeDtypeStruct, np.ndarray)):
        return ckpt
      return model_creation_utils._align_checkpoint_to_model_shapes(ckpt, model_arr, axes)

    ckpt_mtp = _align_tree(ckpt_mtp, mtp_model_arrays, mtp_logical_axes)
    if not ckpt_mtp:
      raise ValueError(f"No matching MTP parameters were loaded from {hf_checkpoint_path}.")
    nnx.update(model.mtp_block, ckpt_mtp)

  max_logging.log(f"Loaded MTP weights into model.mtp_block from {hf_checkpoint_path}")
  return True


def _resolve_target_model_root(target_state):
  """Unwraps MaxTextForCausalLM's nnx.State down to the Transformer root mapping."""
  root = target_state["model"] if "model" in target_state else target_state
  if "base" in root and "token_embedder" not in root:
    root = root["base"]
  return root


class MaxTextMTPForCausalLM(nnx.Module):
  """Standalone vLLM draft-model adapter for MaxText Multi-Token Prediction (MTP).

  Loaded through tpu-inference's standard ``get_model(..., is_draft_model=True)``
  path inside ``Eagle3Proposer``. Instantiates only ``MultiTokenPredictionBlock``
  plus thin ``token_embedder`` / ``logits_dense`` holders whose 0-D scalar
  placeholder leaves are zero-copy replaced by the target ``MaxTextForCausalLM``
  weights via ``bind_target_weights()`` (and re-bound on every RL weight sync).
  """

  _self_manages_sharding: bool = True

  def __init__(self, vllm_config: VllmConfig, rng_key: jax.Array, mesh: Mesh):
    self.vllm_config = vllm_config
    self.cfg = vllm_config.model_config
    self.maxtext_config = generate_maxtext_config(vllm_config, is_draft_model=True)
    self.mesh = mesh
    self.model_mode = MODEL_MODE_AUTOREGRESSIVE
    self._self_manages_sharding = True

    self.token_embedder: nnx.Module | None = None
    self.logits_dense: nnx.Module | None = None
    self.mtp_block: nnx.Module | None = None

    if getattr(getattr(vllm_config, "load_config", None), "load_format", None) == "dummy":
      self.load_weights(rng_key)

  def modules(self):
    """Dummy method to satisfy vLLM's internal cleanup logic."""
    return []

  @property
  def mtp_layer(self) -> nnx.Module | None:
    """Returns the first Multi-Token Prediction layer, if initialized."""
    return getattr(self.mtp_block, "mtp_layer_1", None)

  def _resolve_hf_checkpoint_path(self) -> str | None:
    """Resolves the HF checkpoint path containing `mtp.*` safetensors weights."""
    explicit_mtp_hf = getattr(self.maxtext_config, "mtp_hf_checkpoint_path", None)
    if not explicit_mtp_hf:
      add_cfg = getattr(self.vllm_config, "additional_config", None) or {}
      mt_add_cfg = add_cfg.get("maxtext_config", {}) if isinstance(add_cfg, dict) else {}
      explicit_mtp_hf = mt_add_cfg.get("mtp_hf_checkpoint_path") if isinstance(mt_add_cfg, dict) else None
    if explicit_mtp_hf:
      return str(explicit_mtp_hf)
    spec_cfg = getattr(self.vllm_config, "speculative_config", None)
    draft_cfg = getattr(spec_cfg, "draft_model_config", None) if spec_cfg is not None else None
    for candidate in (getattr(draft_cfg, "model", None), getattr(self.cfg, "model", None)):
      if candidate:
        return str(candidate)
    return None

  def _build_mtp_modules(self, rng_key: jax.Array):
    """Instantiates sharded `mtp_block` and zero-HBM `token_embedder`/`logits_dense` holders."""
    # pylint: disable=import-outside-toplevel
    from maxtext.common.common_types import get_weight_dtype
    from maxtext.layers import linears, multi_token_prediction, quantizations
    from maxtext.layers.embeddings import Embed
    from maxtext.utils import maxtext_utils_nnx, sharding

    cfg = self.maxtext_config
    quant = quantizations.configure_quantization(cfg)
    lm_head_axes = sharding.lm_head_logical_axes(False)

    def _create_shared_holders():
      rngs = nnx.Rngs(params=rng_key)
      token_embedder = Embed(
          mesh=self.mesh,
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          attend_dtype=jnp.float32 if cfg.logits_dot_in_fp32 else cfg.dtype,
          embedding_init=jax.nn.initializers.zeros,
          config=cfg,
          rngs=rngs,
      )
      logits_dense = None
      if not cfg.logits_via_embedding:
        logits_dense = linears.DenseGeneral(
            in_features_shape=cfg.emb_dim,
            out_features_shape=cfg.vocab_size,
            weight_dtype=get_weight_dtype(cfg, "logits_dense"),
            dtype=jnp.float32 if cfg.logits_dot_in_fp32 else cfg.dtype,
            kernel_axes=lm_head_axes[1],
            shard_mode=cfg.shard_mode,
            matmul_precision=cfg.matmul_precision,
            parameter_memory_host_offload=cfg.parameter_memory_host_offload,
            weight_quant=quantizations.get_weight_quant_config(cfg, "logits_dense"),
            weight_grad_in_kernel_order=cfg.lm_head_weight_grad_in_kernel_order,
            kernel_init=lambda _key, shape, dtype, *_axes: jnp.zeros(shape, dtype=dtype),
            rngs=rngs,
        )
      return token_embedder, logits_dense

    def _create_mtp_block():
      return multi_token_prediction.MultiTokenPredictionBlock(
          config=cfg,
          mesh=self.mesh,
          transformer_layer_module=None,
          decoder=None,
          rngs=nnx.Rngs(params=rng_key),
          model_mode=self.model_mode,
          quant=quant,
      )

    with self.mesh, logical_axis_rules(cfg.logical_axis_rules):
      # Build token_embedder / logits_dense abstractly and fill their parameter
      # leaves with 0-D scalar placeholders so no vocab x hidden buffers are
      # allocated in HBM. Concrete jax.Array leaves (rather than
      # ShapeDtypeStruct) are still required so tpu-inference's `@nnx.jit`
      # `create_jit_model` and `nnx.split` treedef capture succeed before
      # `bind_target_weights()` zero-copy aliases the target weights.
      token_embedder, logits_dense = nnx.eval_shape(_create_shared_holders)
      for holder in (token_embedder, logits_dense):
        if holder is not None:
          scalar_state = jax.tree_util.tree_map(
              lambda leaf: jnp.zeros((), dtype=leaf.dtype) if isinstance(leaf, jax.ShapeDtypeStruct) else leaf,
              nnx.state(holder),
          )
          nnx.update(holder, scalar_state)

      abs_mtp = nnx.eval_shape(_create_mtp_block)
      mtp_graphdef, abs_mtp_state = nnx.split(abs_mtp)
      mtp_named_sharding = sharding.nnx_construct_named_sharding(abs_mtp_state, self.mesh)
      abstract_mtp_state = jax.tree.map(
          lambda a, s: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=s),
          abs_mtp_state,
          mtp_named_sharding,
      )
      abstract_mtp = nnx.merge(mtp_graphdef, abstract_mtp_state)
      mtp_block = maxtext_utils_nnx.create_nnx_sharded_model(abstract_mtp, _create_mtp_block, mesh=self.mesh)
      return token_embedder, logits_dense, mtp_block

  def load_weights(self, rng_key: jax.Array) -> None:
    """Initializes the standalone MTP block and loads its weights from HF safetensors."""
    if self.mtp_block is not None:
      return

    token_embedder, logits_dense, mtp_block = self._build_mtp_modules(rng_key)
    self.token_embedder = nnx.data(token_embedder)
    self.logits_dense = nnx.data(logits_dense) if logits_dense is not None else None
    self.mtp_block = nnx.data(mtp_block)

    hf_ckpt_path = self._resolve_hf_checkpoint_path()
    load_format = getattr(getattr(self.vllm_config, "load_config", None), "load_format", None)
    if not hf_ckpt_path:
      if load_format == "dummy":
        return
      raise ValueError(
          "No HuggingFace checkpoint path configured for MTP weights "
          "(set `additional_config.maxtext_config.mtp_hf_checkpoint_path` or `model`)."
      )
    hf_cfg_obj = getattr(self.cfg, "hf_config", None)
    hf_cfg_dict = hf_cfg_obj.to_dict() if hasattr(hf_cfg_obj, "to_dict") else None
    with self.mesh, logical_axis_rules(self.maxtext_config.logical_axis_rules):
      load_mtp_block_from_hf(self, self.maxtext_config, self.mesh, hf_ckpt_path, hf_config_dict=hf_cfg_dict)
      # Same as the target model in MaxTextForCausalLM.load_weights.
      if self.maxtext_config.fp8_dense_per_channel and self.maxtext_config.quantization == "serve_fp8_weight":
        from maxtext.layers import linears  # pylint: disable=import-outside-toplevel

        num_requant = linears.requantize_model_dense_fp8_to_per_channel(self.mtp_block)
        if num_requant > 0:
          max_logging.log(f"Requantized {num_requant} block-wise FP8 MTP DenseGeneral layers to per-channel.")

  def bind_target_weights(self, draft_state: nnx.State, target_state: nnx.State) -> None:
    """Zero-copy binds shared target embedding and LM head weights into `draft_state`.

    Called once at draft model load time and again on every RL policy weight sync
    via `TPUModelRunner.refresh_state_leaves()`, replacing the 0-D scalar
    placeholder leaves with aliases to the target model's sharded arrays.
    """
    target_root = _resolve_target_model_root(target_state)

    def _get_val(var):
      return var.get_value() if hasattr(var, "get_value") else var.value

    def _set_val(var, new_val):
      if hasattr(var, "set_value"):
        var.set_value(new_val)
      else:
        var.value = new_val

    if "token_embedder" in draft_state:
      if "token_embedder" not in target_root or "embedding" not in target_root["token_embedder"]:
        raise KeyError("Cannot bind MTP shared weights: target_state is missing `token_embedder.embedding`.")
      _set_val(draft_state["token_embedder"]["embedding"], _get_val(target_root["token_embedder"]["embedding"]))

    if "logits_dense" in draft_state:
      if (
          "decoder" not in target_root
          or "logits_dense" not in target_root["decoder"]
          or "kernel" not in target_root["decoder"]["logits_dense"]
      ):
        raise KeyError("Cannot bind MTP shared weights: target_state is missing `decoder.logits_dense.kernel`.")
      target_logits_dense = target_root["decoder"]["logits_dense"]
      _set_val(
          draft_state["logits_dense"]["kernel"],
          _get_val(target_logits_dense["kernel"]),
      )
      if "kernel_scale" in draft_state["logits_dense"] and draft_state["logits_dense"]["kernel_scale"] is not None:
        if "kernel_scale" not in target_logits_dense or target_logits_dense["kernel_scale"] is None:
          raise KeyError("Cannot bind MTP shared weights: target_state is missing `decoder.logits_dense.kernel_scale`.")
        _set_val(
            draft_state["logits_dense"]["kernel_scale"],
            _get_val(target_logits_dense["kernel_scale"]),
        )

  def __call__(
      self,
      kv_caches: list[jax.Array],
      input_ids: jax.Array,
      hidden_states: jax.Array | None = None,
      attention_metadata: AttentionMetadata | dict | None = None,
      _layer_name_to_kvcache_index: tuple | dict | None = None,
  ) -> tuple[list[jax.Array], jax.Array, list[jax.Array], None]:
    """Executes one Multi-Token Prediction (MTP) draft step."""
    mtp_layer = self.mtp_layer
    if self.token_embedder is None or mtp_layer is None:
      raise ValueError("MTP draft model is not initialized.")
    if self.token_embedder.embedding[...].ndim == 0:
      raise RuntimeError(
          "MTP draft model `token_embedder.embedding` is still an unbound 0-D placeholder. "
          "Call `bind_target_weights(draft_state, target_state)` (requires tpu-inference with "
          "`bind_target_weights` support) before executing the draft model."
      )
    if hidden_states is None:
      raise ValueError("MTP draft model requires target/previous hidden_states.")

    attn_meta = (
        attention_metadata.get("draft_layer.0") or next(iter(attention_metadata.values()))
        if isinstance(attention_metadata, dict)
        else attention_metadata
    )
    input_positions = normalize_vllm_input_positions(getattr(attn_meta, "input_positions", None))

    draft_kv_index = (
        dict(_layer_name_to_kvcache_index).get("draft_layer.0", len(kv_caches) - 1)
        if (kv_caches and _layer_name_to_kvcache_index is not None)
        else (len(kv_caches) - 1 if kv_caches else None)
    )
    draft_kv_cache = kv_caches[draft_kv_index] if draft_kv_index is not None else None

    input_ids_2d = jnp.expand_dims(input_ids, axis=1) if input_ids.ndim == 1 else input_ids
    prev_hidden_3d = jnp.expand_dims(hidden_states, axis=1) if hidden_states.ndim == 2 else hidden_states

    with self.mesh, logical_axis_rules(self.maxtext_config.logical_axis_rules):
      target_embeds_3d = self.token_embedder(input_ids_2d.astype(jnp.int32), model_mode=self.model_mode)
      raw_hidden, updated_draft_kv = mtp_layer(  # pylint: disable=not-callable
          prev_hidden_state=prev_hidden_3d.astype(self.maxtext_config.dtype),
          target_token_embedding=target_embeds_3d.astype(self.maxtext_config.dtype),
          position_ids=input_positions,
          decoder_segment_ids=None,
          deterministic=True,
          model_mode=self.model_mode,
          kv_cache=draft_kv_cache,
          attention_metadata=attn_meta,
          return_kv_cache=True,
      )
      normed_hidden = mtp_layer.final_norm(raw_hidden)
      normed_hidden = normed_hidden.reshape((-1, normed_hidden.shape[-1]))

    if kv_caches and draft_kv_index is not None and updated_draft_kv is not None:
      kv_caches = list(kv_caches)
      kv_caches[draft_kv_index] = updated_draft_kv

    return kv_caches, normed_hidden, [normed_hidden], None

  def compute_logits(self, hidden_states: jax.Array, lora_metadata=None) -> jax.Array:
    """Projects already-normalized MTP hidden states (`mtp.norm`) to vocab logits."""
    del lora_metadata
    # pylint: disable=import-outside-toplevel
    from maxtext.layers.embeddings import attend_on_embedding
    from maxtext.utils import sharding

    cfg = self.maxtext_config
    with self.mesh, logical_axis_rules(cfg.logical_axis_rules):
      y = jnp.expand_dims(hidden_states, axis=1) if hidden_states.ndim == 2 else hidden_states
      out_sharding = sharding.create_sharding(self.mesh, (None, None, "activation_vocab"))
      if cfg.logits_via_embedding:
        if self.token_embedder is None:
          raise ValueError("MTP token_embedder is not initialized.")
        if self.token_embedder.embedding[...].ndim == 0:
          raise RuntimeError(
              "MTP draft model `token_embedder.embedding` is still an unbound 0-D placeholder. "
              "Call `bind_target_weights(draft_state, target_state)` before computing draft logits."
          )
        attend_dtype = jnp.float32 if cfg.logits_dot_in_fp32 else cfg.dtype
        logits = attend_on_embedding(y, self.token_embedder.embedding[...], attend_dtype, cfg, out_sharding)
        if cfg.normalize_embedding_logits:
          logits = logits / jnp.sqrt(y.shape[-1])
        if cfg.final_logits_soft_cap:
          logits = jnp.tanh(logits / cfg.final_logits_soft_cap) * cfg.final_logits_soft_cap
      else:
        if self.logits_dense is None:
          raise ValueError("MTP logits_dense is not initialized.")
        if self.logits_dense.kernel[...].ndim == 0:
          raise RuntimeError(
              "MTP draft model `logits_dense.kernel` is still an unbound 0-D placeholder. "
              "Call `bind_target_weights(draft_state, target_state)` before computing draft logits."
          )
        logits = self.logits_dense(y, out_sharding=out_sharding)
      if cfg.cast_logits_to_fp32:
        logits = logits.astype(jnp.float32)
      return logits.squeeze(1)

  def combine_hidden_states(self, hidden_states: jax.Array) -> jax.Array:
    """Identity pass-through for EAGLE3/MTP proposer compatibility."""
    return hidden_states
