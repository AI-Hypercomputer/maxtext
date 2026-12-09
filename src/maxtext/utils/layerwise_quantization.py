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


r"""Layerwise quantization for large models

Provides a utility to load and quantize a checkpoint layer by layer. Currently, it supports DeepSeek-family models only.

Example cmd:

python3 -m maxtext.utils.layerwise_quantization  src/maxtext/configs/base.yml \
  tokenizer_path=${TOKENIZER_PATH?} load_parameters_path=${LOAD_PARAMS_PATH?} \
  model_name=deepseek2-16b ici_fsdp_parallelism=1 ici_autoregressive_parallelism=1 \
  ici_tensor_parallelism=-1 scan_layers=false weight_dtype=bfloat16 per_device_batch_size=1 \
  attention=dot_product quantization=int8 async_checkpointing=false enable_single_controller=true \
  tokenizer_type=huggingface megablox=false sparse_matmul=false \
  save_quantized_params_path=${SAVE_PARAMS_PATH?} checkpoint_storage_use_ocdbt=False \
  checkpoint_storage_use_zarr3=False

"""

import os
from typing import Any, Sequence

from absl import app
from aqt.jax.v2 import aqt_tensor
from flax import nnx
from flax.core.spmd import logical_axis_rules
from flax.nnx import variablelib
import jax
import jax.numpy as jnp
from maxtext.common import common_types
from maxtext.common import checkpointing
from maxtext.layers import quantizations
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import model_creation_utils
import orbax.checkpoint as ocp
from maxtext.configs import pyconfig

IGNORE = ocp.PLACEHOLDER
PRNGKeyType = Any
DictKey = jax.tree_util.DictKey


def get_original_path_key(aqt_k_tuple: tuple[DictKey, ...]) -> tuple[DictKey, ...] | None:
  """
  Maps an AQT PyTree path (tuple of keys) to its corresponding original parameter path.
  Only returns a path if it corresponds to a parameter to be removed.
  """
  aqt_k = list(aqt_k_tuple)
  str_path = jax.tree_util.keystr(aqt_k_tuple)
  if "AqtEinsum_" in str_path:
    return None
  if "AqtDotGeneral_" not in str_path:
    return None
  aqt_module_index = -1
  for i, key in enumerate(aqt_k):
    if isinstance(key, DictKey) and key.key.startswith("AqtDotGeneral_"):
      aqt_module_index = i
      break
  if aqt_module_index == -1:
    return None
  if (
      len(aqt_k) > aqt_module_index + 2
      and isinstance(aqt_k[aqt_module_index + 1], DictKey)
      and aqt_k[aqt_module_index + 1].key == "qrhs"
      and isinstance(aqt_k[aqt_module_index + 2], DictKey)
      and aqt_k[aqt_module_index + 2].key == "frozen"
  ):
    parent_path = tuple(aqt_k[:aqt_module_index])
    return parent_path + (DictKey("kernel"),)
  return None


def get_quantized_param_paths(aqt_params: Any, params: Any) -> set[tuple[DictKey, ...]]:
  """
  Identifies the set of paths in the original params tree that have been quantized.
  """

  def is_qtensor(x):
    return isinstance(x, aqt_tensor.QTensor)

  aqt_param_flat, _ = jax.tree_util.tree_flatten_with_path(aqt_params, is_leaf=is_qtensor)
  if not aqt_param_flat:
    return set()
  param_tree_flat_with_path, _ = jax.tree_util.tree_flatten_with_path(params)
  params_path_set: set[tuple[DictKey, ...]] = {tuple(k) for k, _ in param_tree_flat_with_path}
  original_param_paths_to_remove: set[tuple[DictKey, ...]] = set()
  for aqt_k_tuple, _ in aqt_param_flat:
    original_k_tuple = get_original_path_key(aqt_k_tuple)
    if original_k_tuple is None:
      continue
    if original_k_tuple in params_path_set:
      original_param_paths_to_remove.add(original_k_tuple)
      continue
    params_keys_str = {jax.tree_util.keystr(k) for k in params_path_set}
    raise ValueError(
        f"Mapped AQT path {jax.tree_util.keystr(aqt_k_tuple)} to {jax.tree_util.keystr(original_k_tuple)},"
        f" but not found in params. Available: {params_keys_str}"
    )
  return original_param_paths_to_remove


def remove_quantized_params(params: Any, aqt_vars: Any) -> Any:
  """Replaces the values in the original params tree that are now quantized with empty dicts."""
  quantized_param_path_set = get_quantized_param_paths(aqt_vars, params)
  if not quantized_param_path_set:
    return params

  def _map_fn(path, value):
    return {} if tuple(path) in quantized_param_path_set else value

  return jax.tree_util.tree_map_with_path(_map_fn, params)


# --- Function to restructure NNX-Run AQT tree to match PURE LINEN saved format ---
def insert_deepseekmoeblock_scope(aqt_layer_tree: dict[str, Any]) -> dict[str, Any]:
  """
  Moves top-level AqtEinsum_* entries into the existing 'DeepSeekMoeBlock_0'
  dict to match the pure Linen AQT structure.
  """
  if not isinstance(aqt_layer_tree, dict):
    return aqt_layer_tree

  new_tree = dict(aqt_layer_tree)  # Start with a copy

  einsum_items = {key: new_tree.pop(key) for key in list(new_tree.keys()) if key.startswith("AqtEinsum_")}

  if einsum_items:
    if "DeepSeekMoeBlock_0" not in new_tree:
      # This case indicates the MoE block itself was missing, which is unexpected
      max_logging.log("Error: 'DeepSeekMoeBlock_0' not found in AQT vars for MoE layer.")
      new_tree["DeepSeekMoeBlock_0"] = {}
    elif not isinstance(new_tree["DeepSeekMoeBlock_0"], dict):
      max_logging.log(f"Error: 'DeepSeekMoeBlock_0' is not a dict, type: {type(new_tree['DeepSeekMoeBlock_0'])}")
      new_tree["DeepSeekMoeBlock_0"] = {}

    # Merge einsum_items into the DeepSeekMoeBlock_0 dict
    new_tree["DeepSeekMoeBlock_0"].update(einsum_items)

  return new_tree


class LayerwiseQuantization:
  """
  Layerwise quantization for large models.
  """

  def __init__(self, config: Any, rng: PRNGKeyType):
    self.config = config
    self.rng = rng

    # Mesh definition
    devices_array = maxtext_utils.create_device_mesh(config=config)
    self._mesh = jax.sharding.Mesh(devices_array, config.mesh_axes)

    self.quant = quantizations.configure_quantization(config)
    # NNX builds the model via from_pretrained; no Linen abstract-state
    # bookkeeping is needed here.
    self.unboxed_abstract_state = None

  def load_and_quantize(self) -> None:
    """
    Load parameters layer by layer and quantize them.
    """
    self._load_and_quantize_nnx()

  def _load_and_quantize_nnx(self) -> None:
    """Whole-model NNX convert: load full-precision via TRAIN-mode `from_pretrained`,
    transfer kernels into a fresh CONVERT-mode model, run a forward (the
    `ToNNX(AqtDotGeneral)` bridge auto-captures `qrhs.frozen`), strip kernels at
    quantized paths, and save the serve-mode-shaped state.

    Two-step load: input checkpoints are typically full-precision (no AQT state
    on disk), so we can't `from_pretrained(quant_mode_str="convert")` directly —
    orbax would fail to find the missing `qrhs.frozen` leaves. Instead we load
    in TRAIN mode (which has only kernels), then copy them into a randomly
    initialized CONVERT model that already has the AQT variables provisioned.
    """
    config = self.config
    # MODEL_MODE_TRAIN avoids the PREFILL/AUTOREGRESSIVE cache plumbing — AQT
    # layers populate `qrhs.frozen` regardless of model_mode, so train mode is
    # simpler and faster.
    max_logging.log("Loading full-precision NNX checkpoint in TRAIN mode...")
    with self._mesh:
      train_model = model_creation_utils.from_pretrained(
          config,
          mesh=self._mesh,
          model_mode=common_types.MODEL_MODE_TRAIN,
          quant_mode_str="train",
      )

    max_logging.log("Building CONVERT-mode model (random init) and copying kernels in...")
    rngs = maxtext_utils_nnx.create_nnx_rngs(config, rng_key=self.rng)
    with self._mesh, logical_axis_rules(config.logical_axis_rules):
      convert_model = model_creation_utils.from_config(
          config,
          mesh=self._mesh,
          rngs=rngs,
          model_mode=common_types.MODEL_MODE_TRAIN,
          quant_mode_str="convert",
      )
    self._copy_kernel_leaves_(convert_model, train_model)
    del train_model

    # Forward populates AqtDotGeneral_0.qrhs.frozen on every quantized layer.
    L = config.max_target_length
    decoder_input_tokens = jnp.zeros((1, L), dtype=jnp.int32)
    decoder_positions = jnp.arange(L, dtype=jnp.int32)[None, :]
    decoder_segment_ids = jnp.ones((1, L), dtype=jnp.int32)
    max_logging.log("Running CONVERT-mode forward to populate AQT scale factors...")
    with self._mesh, logical_axis_rules(config.logical_axis_rules):
      _ = convert_model(
          decoder_input_tokens,
          decoder_positions,
          decoder_segment_ids=decoder_segment_ids,
          enable_dropout=False,
          model_mode=common_types.MODEL_MODE_TRAIN,
      )

    # Convert-mode state has both `kernel` (full precision) and `AqtDotGeneral_0.qrhs.frozen`
    # at every quantized DenseGeneral; the serve-mode reader expects only the latter.
    # We filter out transient runtime state (RngState, Cache, Intermediate, BatchStat) so only persistent weights are saved.
    convert_state = (
        nnx.state(convert_model)
        .filter(lambda path, var: not isinstance(var, (nnx.RngState, nnx.Cache, nnx.Intermediate, nnx.BatchStat)))
        .to_pure_dict()
    )
    serve_state = self._strip_kernels_at_quantized_paths(convert_state)

    if config.save_quantized_params_path:
      max_logging.log(f"Saving NNX-format quantized checkpoint to {config.save_quantized_params_path}")

      # Ensure every jax.Array carries a NamedSharding (Orbax rejects SingleDeviceSharding
      # when JAX distributed state is initialized on a single-device mesh).
      replicated = jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec())
      serve_state = jax.tree.map(
          lambda x: (
              jax.device_put(x, replicated)
              if isinstance(x, jax.Array) and not isinstance(x.sharding, jax.sharding.NamedSharding)
              else x
          ),
          serve_state,
      )

      # Wrap each leaf in `{"value": <array>}` so the on-disk shape matches what
      # `from_pretrained`'s NNX-detection branch reads back (it later does
      # `tree.map(lambda v: v["value"], ...)` on each leaf). Save directly via
      # orbax — `save_params_to_path` would add an outer `{"params": ...}` wrap
      # that the NNX path doesn't expect.
      def _wrap_value(node):
        if isinstance(node, dict):
          return {k: _wrap_value(v) for k, v in node.items()}
        return {"value": node}

      wrapped = _wrap_value(serve_state)
      orbax_checkpointer = ocp.PyTreeCheckpointer(
          use_ocdbt=config.checkpoint_storage_use_ocdbt,
          use_zarr3=config.checkpoint_storage_use_zarr3,
      )
      orbax_checkpointer.save(config.save_quantized_params_path, wrapped, force=True)
      max_logging.log(f"Saved NNX-format quantized checkpoint at: {config.save_quantized_params_path}")
    else:
      max_logging.log("Skipping save: save_quantized_params_path is null.")

  @staticmethod
  def _copy_kernel_leaves_(dst_model, src_model):
    """Copy full-precision parameter leaves from src into dst, leaving dst's
    AQT quantizer state and transient runtime variables untouched.
    """
    aqt_var_type = variablelib.variable_type_from_name("aqt", allow_register=True)
    src_flat = dict(nnx.state(src_model).flat_state())
    dst_state = nnx.state(dst_model)
    for path, dst_var in dst_state.flat_state():
      if path not in src_flat:
        continue
      if isinstance(dst_var, (nnx.RngState, nnx.Cache, nnx.Intermediate, nnx.BatchStat, aqt_var_type)):
        continue
      if any(isinstance(k, str) and k.startswith(("AqtDotGeneral_", "AqtEinsum_", "quant_einsum")) for k in path):
        continue
      src_val = src_flat[path].get_value()
      dst_val = dst_var.get_value()
      if hasattr(dst_val, "shape") and hasattr(src_val, "shape"):
        if dst_val.shape != src_val.shape:
          raise ValueError(f"Shape mismatch copying {path}: src {src_val.shape} vs dst {dst_val.shape}")
        dst_var.set_value(src_val)
    nnx.update(dst_model, dst_state)

  @staticmethod
  def _strip_kernels_at_quantized_paths(state_dict):
    """Drop full-precision weights at nodes that have quantized AQT state.

    In convert mode each quantized DenseGeneral keeps both the full-precision
    `kernel` (an nnx.Param) and `AqtDotGeneral_0.qrhs.frozen`, while each
    quantized RoutedMoE keeps `wi_0`/`wi_1`/`wo` (or prefused `wi`) alongside
    `quant_einsum_wi_0`/`quant_einsum_wi_1`/`quant_einsum_wo`. Serve mode (the
    on-disk shape `from_pretrained` reads back) only carries the quantized AQT
    state; the full-precision kernels are recreated as dummy zeros.
    """
    if not isinstance(state_dict, dict):
      return state_dict
    has_aqt = bool(state_dict.get("AqtDotGeneral_0"))
    has_fused_moe_aqt = bool(state_dict.get("quant_einsum_wi_0")) and bool(state_dict.get("quant_einsum_wi_1"))
    out = {}
    for k, v in state_dict.items():
      if (k == "kernel" and has_aqt) or bool(state_dict.get(f"quant_einsum_{k}")) or (k == "wi" and has_fused_moe_aqt):
        continue
      out[k] = LayerwiseQuantization._strip_kernels_at_quantized_paths(v) if isinstance(v, dict) else v
    return out

  def _load_layer(self, layer_name):
    """Loads a specific layer's parameters from the checkpoint."""

    config = self.config
    with logical_axis_rules(config.logical_axis_rules):

      params = checkpointing.load_params_from_path(
          config.load_parameters_path,
          self._create_partial_abstract_params(self.unboxed_abstract_state.params, layer_name),
          config.checkpoint_storage_concurrent_gb,
          config.checkpoint_storage_use_ocdbt,
          config.checkpoint_storage_use_zarr3,
      )
    return params

  def _create_partial_abstract_params(self, abstract_unboxed_params, layer):
    """Creates a partial abstract params structure using ocp.PLACEHOLDER."""

    def _should_keep(path, _):
      # True if the layer name is part of the path
      return any(isinstance(key, jax.tree_util.DictKey) and key.key == layer for key in path)

    def _map_fn(path, value):
      if not _should_keep(path, value):
        return IGNORE
      if isinstance(value, jax.ShapeDtypeStruct):
        zeros_array = jnp.zeros(value.shape, value.dtype)
        if value.sharding is not None:
          try:
            return jax.device_put(zeros_array, value.sharding)
          except Exception as e:  # pylint: disable=broad-except
            max_logging.log(f"Error applying sharding for path {path}: {e}")
            return zeros_array
        return zeros_array
      return value

    return jax.tree_util.tree_map_with_path(_map_fn, abstract_unboxed_params)


def main(argv: Sequence[str]) -> None:
  jax.config.update("jax_default_prng_impl", "unsafe_rbg")
  os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"
  config = pyconfig.initialize(argv)
  validate_config(config)
  max_utils.print_system_information()
  rng = jax.random.PRNGKey(1234)
  quantization = LayerwiseQuantization(config, rng)
  quantization.load_and_quantize()


def validate_config(config):
  assert (
      config.load_full_state_path == ""
  ), "Operation on full states not supported! Convert to parameter checkpoint first."


if __name__ == "__main__":
  app.run(main)
