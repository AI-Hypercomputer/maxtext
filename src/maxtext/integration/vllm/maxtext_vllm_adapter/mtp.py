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
from vllm.config import VllmConfig

from .adapter import AttentionMetadata, generate_maxtext_config


def _stage_gcs_mtp_hf_checkpoint(gcs_uri: str) -> str:
  """Stages index.json and mtp.* safetensors shards from a gs:// URI to a local /tmp cache."""
  cache_key = hashlib.sha256(gcs_uri.rstrip("/").encode("utf-8")).hexdigest()[:16]
  local_dir = os.path.join("/tmp", f"maxtext_mtp_hf_{cache_key}")
  lock_path = f"{local_dir}.lock"
  done_marker = os.path.join(local_dir, ".done")
  os.makedirs("/tmp", exist_ok=True)
  with open(lock_path, "w", encoding="utf-8") as lock_file:
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
    if os.path.exists(done_marker):
      return local_dir
    os.makedirs(local_dir, exist_ok=True)
    remote_dir = epath.Path(gcs_uri)
    cfg_remote = remote_dir / "config.json"
    if cfg_remote.exists() and not os.path.exists(os.path.join(local_dir, "config.json")):
      cfg_remote.copy(os.path.join(local_dir, "config.json"))
    index_remote = remote_dir / "model.safetensors.index.json"
    single_remote = remote_dir / "model.safetensors"
    if index_remote.exists():
      index_local = os.path.join(local_dir, "model.safetensors.index.json")
      index_text = index_remote.read_text()
      with open(index_local, "w", encoding="utf-8") as f:
        f.write(index_text)
      weight_map = json.loads(index_text).get("weight_map", {})
      mtp_shards = sorted({shard for k, shard in weight_map.items() if k.startswith("mtp.")})
      for shard in mtp_shards:
        shard_local = os.path.join(local_dir, shard)
        if not os.path.exists(shard_local):
          max_logging.log(f"Staging MTP safetensors shard {shard} from {gcs_uri} to {local_dir}...")
          (remote_dir / shard).copy(shard_local)
    elif single_remote.exists():
      shard_local = os.path.join(local_dir, "model.safetensors")
      if not os.path.exists(shard_local):
        single_remote.copy(shard_local)
    else:
      raise FileNotFoundError(f"No model.safetensors.index.json or model.safetensors found at {gcs_uri}")
    with open(done_marker, "w", encoding="utf-8") as f:
      f.write("ok\n")
  return local_dir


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
  from maxtext.checkpoint_conversion.to_maxtext import LazyHFLoader
  from maxtext.checkpoint_conversion.utils.param_mapping import (
      HOOK_FNS,
      PARAM_MAPPING,
      QWEN3_5_MAXTEXT_TO_HF_PARAM_HOOK_FN,
      QWEN3_5_MAXTEXT_TO_HF_PARAM_MAPPING,
  )
  from maxtext.checkpoint_conversion.utils.tensor_handling import apply_hook_fns
  from safetensors import safe_open

  if getattr(model, "mtp_block", None) is None or not hf_checkpoint_path:
    return False

  local_or_repo = (
      _stage_gcs_mtp_hf_checkpoint(str(hf_checkpoint_path))
      if str(hf_checkpoint_path).startswith("gs://")
      else str(hf_checkpoint_path)
  )
  if os.path.isdir(local_or_repo):
    files = set(os.listdir(local_or_repo))
    if "model.safetensors.index.json" not in files and "model.safetensors" not in files:
      max_logging.log(f"Skipping MTP HF weight load: no safetensors found in {local_or_repo}")
      return False
    if hf_config_dict is None and "config.json" in files:
      with open(os.path.join(local_or_repo, "config.json"), "r", encoding="utf-8") as f:
        hf_config_dict = json.load(f)

  text_cfg = {
      "hidden_size": int(getattr(config, "emb_dim", getattr(config, "base_emb_dim", 2048))),
      "num_hidden_layers": int(getattr(config, "num_decoder_layers", getattr(config, "base_num_decoder_layers", 40))),
      "num_attention_heads": int(getattr(config, "num_query_heads", getattr(config, "base_num_query_heads", 16))),
      "num_key_value_heads": int(getattr(config, "hf_num_kv_heads", 2) or 2),
      "head_dim": int(getattr(config, "head_dim", 256)),
      "num_experts": int(getattr(config, "num_experts", 1) or 1),
      "moe_intermediate_size": int(getattr(config, "base_moe_mlp_dim", getattr(config, "moe_mlp_dim", 512)) or 512),
      "linear_num_key_heads": int(getattr(config, "gdn_num_key_heads", 16) or 16),
      "linear_num_value_heads": int(getattr(config, "gdn_num_value_heads", 32) or 32),
      "linear_key_head_dim": int(getattr(config, "gdn_key_head_dim", 128) or 128),
      "linear_value_head_dim": int(getattr(config, "gdn_value_head_dim", 128) or 128),
  }
  if isinstance(hf_config_dict, dict):
    src_text = hf_config_dict.get("text_config", hf_config_dict)
    if isinstance(src_text, dict):
      for k, v in src_text.items():
        if v is not None:
          text_cfg[k] = v
  full_hf_cfg = {"text_config": text_cfg}

  hf_token = (
      getattr(config, "hf_access_token", None)
      or os.environ.get("HF_TOKEN")
      or os.environ.get("HUGGING_FACE_HUB_TOKEN")
      or None
  )
  save_dtype = str(getattr(config, "weight_dtype", "bfloat16"))
  loader = LazyHFLoader(local_or_repo, token=hf_token, save_dtype=save_dtype)

  if None in loader.shard_map and os.path.isdir(local_or_repo):
    with safe_open(os.path.join(local_or_repo, "model.safetensors"), framework="np") as sf:
      available_hf_keys = set(sf.keys())
  else:
    available_hf_keys = {k for k in loader.shard_map if k is not None}
  if available_hf_keys and not any(k.startswith("mtp.") for k in available_hf_keys):
    max_logging.log(f"No mtp.* keys found in HF checkpoint {hf_checkpoint_path}; skipping MTP HF load.")
    return False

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
  mtp_specs = nnx.get_partition_spec(mtp_sharded_state)

  def _to_dict(tree, unwrap_fn):
    if isinstance(tree, nnx.Variable):
      return unwrap_fn(tree)
    if hasattr(tree, "items"):
      return {k: _to_dict(v, unwrap_fn) for k, v in tree.items()}
    return tree

  mtp_model_arrays = _to_dict(mtp_sharded_state, lambda v: v.get_value() if hasattr(v, "get_value") else v[...])
  mtp_logical_axes = _to_dict(mtp_specs, lambda v: v.get_value() if hasattr(v, "get_value") else v)

  replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  ckpt_mtp: dict[str, Any] = {}
  fused_gate_up_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
  evenly_shardable = model_creation_utils._stored_shape_evenly_shardable

  for mt_key, hf_source in mapping.items():
    if not isinstance(mt_key, str) or not mt_key.startswith("params-mtp_block-"):
      continue
    parts = mt_key.split("-")[2:]
    parent = mtp_model_arrays
    for p in parts[:-1]:
      parent = parent.get(p, {}) if isinstance(parent, dict) else {}
    if not isinstance(parent, dict):
      continue
    leaf_name = parts[-1]
    if leaf_name in parent:
      target_arr = parent[leaf_name]
    elif leaf_name in ("wi_0", "wi_1") and "wi" in parent:
      target_arr = parent["wi"]
    else:
      continue

    if mt_key.endswith(("-key-kernel", "-value-kernel")):
      unpadded_shape = (target_arr.shape[0], int(text_cfg["num_key_value_heads"]), target_arr.shape[2])
    elif leaf_name in ("wi_0", "wi_1"):
      unpadded_shape = (
          target_arr.shape[0],
          target_arr.shape[1],
          int(text_cfg.get("moe_intermediate_size", target_arr.shape[2] // 2)),
      )
    elif leaf_name == "wo" and target_arr.ndim == 3:
      unpadded_shape = (
          target_arr.shape[0],
          int(text_cfg.get("moe_intermediate_size", target_arr.shape[1])),
          target_arr.shape[2],
      )
    else:
      unpadded_shape = target_arr.shape

    sharding = target_arr.sharding if evenly_shardable(target_arr, unpadded_shape) else replicated_sharding
    hook = hooks.get(mt_key)

    if isinstance(hf_source, list):
      if available_hf_keys and hf_source[0] not in available_hf_keys:
        layer_prefix = hf_source[0].split(".mlp.experts.")[0]
        if leaf_name in ("wi_0", "wi_1"):
          gu_key = f"{layer_prefix}.mlp.experts.gate_up_proj"
          if gu_key not in fused_gate_up_cache:
            gu = loader.get_tensor(gu_key)
            g, u = np.split(gu, 2, axis=-2)
            fused_gate_up_cache[gu_key] = (np.swapaxes(g, -1, -2), np.swapaxes(u, -1, -2))
          raw_np = fused_gate_up_cache[gu_key][0 if leaf_name == "wi_0" else 1]
        else:
          raw_np = np.swapaxes(loader.get_tensor(f"{layer_prefix}.mlp.experts.down_proj"), -1, -2)
        sharding = target_arr.sharding if evenly_shardable(target_arr, raw_np.shape) else replicated_sharding
        sharded_arr = jax.make_array_from_callback(
            raw_np.shape,
            sharding,
            lambda idx, a=raw_np, dt=target_arr.dtype: jnp.asarray(a[idx], dtype=dt),
        )
      else:
        addr_map = sharding.addressable_devices_indices_map(unpadded_shape)
        slice_shape = unpadded_shape[1:]
        needed_experts = sorted({e for idx in addr_map.values() for e in range(*idx[0].indices(len(hf_source)))})
        expert_cache = {e: apply_hook_fns(loader.get_tensor(hf_source[e]), slice_shape, hook) for e in needed_experts}
        actual_shape = (len(hf_source),) + expert_cache[needed_experts[0]].shape
        sharding = target_arr.sharding if evenly_shardable(target_arr, actual_shape) else replicated_sharding
        addr_map = sharding.addressable_devices_indices_map(actual_shape)
        device_buffers = []
        for dev, idx in addr_map.items():
          exp_indices = range(*idx[0].indices(len(hf_source)))
          stacked = np.stack([expert_cache[e] for e in exp_indices], axis=0)
          if len(idx) > 1:
            stacked = stacked[(slice(None),) + idx[1:]]
          device_buffers.append(jax.device_put(jnp.asarray(stacked, dtype=target_arr.dtype), dev))
        sharded_arr = jax.make_array_from_single_device_arrays(actual_shape, sharding, device_buffers)
    else:
      raw_np = apply_hook_fns(loader.get_tensor(hf_source), unpadded_shape, hook)
      sharding = target_arr.sharding if evenly_shardable(target_arr, raw_np.shape) else replicated_sharding
      sharded_arr = jax.make_array_from_callback(
          raw_np.shape,
          sharding,
          lambda idx, a=raw_np, dt=target_arr.dtype: jnp.asarray(a[idx], dtype=dt),
      )

    node = ckpt_mtp
    for p in parts[:-1]:
      node = node.setdefault(p, {})
    node[leaf_name] = sharded_arr

  with mesh:
    ckpt_mtp = model_creation_utils._fuse_moe_weights(ckpt_mtp, mtp_model_arrays, config)

    def _filter_keys(ckpt, model_dict):
      if not hasattr(ckpt, "items") or not hasattr(model_dict, "items"):
        return ckpt
      return {k: _filter_keys(ckpt[k], model_dict[k]) for k in model_dict if k in ckpt}

    ckpt_mtp = _filter_keys(ckpt_mtp, mtp_model_arrays)

    def _align_tree(ckpt, model_arr, axes):
      if isinstance(ckpt, dict):
        return {k: _align_tree(v, model_arr[k], axes.get(k) if isinstance(axes, dict) else None) for k, v in ckpt.items()}
      if not isinstance(ckpt, (jax.Array, jax.ShapeDtypeStruct, np.ndarray)):
        return ckpt
      return model_creation_utils._align_checkpoint_to_model_shapes(ckpt, model_arr, axes)

    ckpt_mtp = _align_tree(ckpt_mtp, mtp_model_arrays, mtp_logical_axes)
    nnx.update(model.mtp_block, ckpt_mtp)

  max_logging.log(f"Loaded MTP weights into model.mtp_block from {hf_checkpoint_path}")
  return True


def _delete_array_leaves(val) -> None:
  """Frees device buffers held by `val` when replacing placeholder draft weights."""
  for leaf in jax.tree_util.tree_leaves(val):
    if isinstance(leaf, jax.Array) and not leaf.is_deleted():
      leaf.delete()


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
  plus thin ``token_embedder`` / ``logits_dense`` holders whose parameter leaves
  are zero-copy bound to the target ``MaxTextForCausalLM`` via
  ``bind_target_weights()`` (and re-bound on every RL weight sync).
  """

  _self_manages_sharding: bool = True

  def __init__(self, vllm_config: VllmConfig, rng_key: jax.Array, mesh: Mesh):
    self.vllm_config = vllm_config
    self.cfg = vllm_config.model_config
    self.maxtext_config = generate_maxtext_config(vllm_config, is_draft_model=True)
    self.mesh = mesh
    self.model_mode = MODEL_MODE_AUTOREGRESSIVE
    self._self_manages_sharding = True
    self._placeholders_allocated = False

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
    """Instantiates sharded `token_embedder`, optional `logits_dense`, and `mtp_block`."""
    # pylint: disable=import-outside-toplevel
    from maxtext.common.common_types import get_weight_dtype
    from maxtext.layers import linears, multi_token_prediction, quantizations
    from maxtext.layers.embeddings import Embed
    from maxtext.utils import maxtext_utils_nnx, sharding

    cfg = self.maxtext_config
    quant = quantizations.configure_quantization(cfg)
    lm_head_axes = sharding.lm_head_logical_axes(False)

    class _MTPComponents(nnx.Module):

      def __init__(self, token_embedder, logits_dense, mtp_block):
        self.token_embedder = token_embedder
        self.logits_dense = logits_dense
        self.mtp_block = mtp_block

    def _create_components():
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
      mtp_block = multi_token_prediction.MultiTokenPredictionBlock(
          config=cfg,
          mesh=self.mesh,
          transformer_layer_module=None,
          decoder=None,
          rngs=rngs,
          model_mode=self.model_mode,
          quant=quant,
      )
      return _MTPComponents(token_embedder, logits_dense, mtp_block)

    with self.mesh, logical_axis_rules(cfg.logical_axis_rules):
      abstract_components = nnx.eval_shape(_create_components)
      sharded = maxtext_utils_nnx.create_nnx_sharded_model(abstract_components, _create_components, mesh=self.mesh)
      return sharded.token_embedder, sharded.logits_dense, sharded.mtp_block

  def load_weights(self, rng_key: jax.Array) -> None:
    """Initializes the standalone MTP block and loads its weights from HF safetensors."""
    if self.mtp_block is not None:
      return

    token_embedder, logits_dense, mtp_block = self._build_mtp_modules(rng_key)
    self.token_embedder = nnx.data(token_embedder)
    self.logits_dense = nnx.data(logits_dense) if logits_dense is not None else None
    self.mtp_block = nnx.data(mtp_block)
    self._placeholders_allocated = True

    hf_ckpt_path = self._resolve_hf_checkpoint_path()
    if hf_ckpt_path:
      hf_cfg_obj = getattr(self.cfg, "hf_config", None)
      hf_cfg_dict = hf_cfg_obj.to_dict() if hasattr(hf_cfg_obj, "to_dict") else None
      with self.mesh, logical_axis_rules(self.maxtext_config.logical_axis_rules):
        load_mtp_block_from_hf(self, self.maxtext_config, self.mesh, hf_ckpt_path, hf_config_dict=hf_cfg_dict)

  def bind_target_weights(self, draft_state: nnx.State, target_state: nnx.State) -> None:
    """Zero-copy binds shared target embedding and LM head weights into `draft_state`.

    Called once at draft model load time and again on every RL policy weight sync
    via `TPUModelRunner.refresh_state_leaves()`. Placeholder buffers allocated
    during draft init are freed on the first bind so no duplicate HBM persists.
    """
    target_root = _resolve_target_model_root(target_state)
    free_placeholders = self._placeholders_allocated

    def _get_val(var):
      return var.get_value() if hasattr(var, "get_value") else var.value

    def _set_val(var, new_val):
      if hasattr(var, "set_value"):
        var.set_value(new_val)
      else:
        var.value = new_val

    if "token_embedder" in draft_state and "token_embedder" in target_root:
      draft_var = draft_state["token_embedder"]["embedding"]
      target_val = _get_val(target_root["token_embedder"]["embedding"])
      old_val = _get_val(draft_var)
      _set_val(draft_var, target_val)
      if free_placeholders and old_val is not target_val:
        _delete_array_leaves(old_val)

    if "logits_dense" in draft_state and "decoder" in target_root and "logits_dense" in target_root["decoder"]:
      draft_var = draft_state["logits_dense"]["kernel"]
      target_val = _get_val(target_root["decoder"]["logits_dense"]["kernel"])
      old_val = _get_val(draft_var)
      _set_val(draft_var, target_val)
      if free_placeholders and old_val is not target_val:
        _delete_array_leaves(old_val)

    self._placeholders_allocated = False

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
        attend_dtype = jnp.float32 if cfg.logits_dot_in_fp32 else cfg.dtype
        logits = attend_on_embedding(y, self.token_embedder.embedding[...], attend_dtype, cfg, out_sharding)
        if cfg.normalize_embedding_logits:
          logits = logits / jnp.sqrt(y.shape[-1])
        if cfg.final_logits_soft_cap:
          logits = jnp.tanh(logits / cfg.final_logits_soft_cap) * cfg.final_logits_soft_cap
      else:
        if self.logits_dense is None:
          raise ValueError("MTP logits_dense is not initialized.")
        logits = self.logits_dense(y, out_sharding=out_sharding)
      if cfg.cast_logits_to_fp32:
        logits = logits.astype(jnp.float32)
      return logits.squeeze(1)

  def combine_hidden_states(self, hidden_states: jax.Array) -> jax.Array:
    """Identity pass-through for EAGLE3/MTP proposer compatibility."""
    return hidden_states
