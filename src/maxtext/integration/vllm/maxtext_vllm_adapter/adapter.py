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

"""vLLM adapter for MaxText models."""

import functools
import os
import weakref
from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec
import numpy as np
from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE
from maxtext.configs import pyconfig
from maxtext.integration.vllm.convert_utils import (
    DEFAULT_TPU_NUM_LANES,
    compute_padded_moe_mlp_dim,
    get_moe_intermediate_size,
)
from maxtext.integration.vllm.hybrid_cache_utils import (
    gather_layer_kv_caches,
    get_hf_text_config,
    get_hybrid_layer_kinds,
    get_hybrid_state_layout,
    is_hybrid_hf_config,
    is_mamba_prefix_caching_enabled,
    make_patched_get_kv_cache_spec,
    normalize_vllm_input_positions,
    register_maxtext_hybrid_model_config,
    resolve_layer_kv_cache_indices,
    scatter_layer_kv_caches,
    tpu_inference_supports_jax_hybrid_models,
    validate_hybrid_detection,
)
from maxtext.integration.vllm import scanned_checkpoint_loader
from maxtext.utils import lora_utils
from maxtext.utils import max_logging
from maxtext.utils import model_creation_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from maxtext.layers import linears
from tpu_inference.models.jax.utils.multi_modal_utils import merge_multimodal_embeddings
from .multimodal import get_multimodal_handler, pad_embeddings_for_deepstack, split_deepstack_embeddings

try:
  from tpu_inference.layers.common.attention_metadata import AttentionMetadata
except ImportError:
  # Mock for documentation build or environments without tpu_inference
  class AttentionMetadata:
    input_positions: jax.Array


from vllm.config import VllmConfig

# Threshold to determine if the ratio of attention to mamba layers is highly imbalanced.
# If max_count / min_count >= this threshold, we group KV cache allocations by the
# smaller count to prevent excessive memory padding for the minority layer type.
_HYBRID_LAYER_IMBALANCE_THRESHOLD = 1.5


def next_power_of_two(x: int) -> int:
  """Finds the smallest power of 2 >= x using bit manipulation.

  Args:
    x: The input number (should be an integer).

  Returns:
    The smallest integer power of 2 that is >= x.
  """
  assert x > 0
  if x == 1:
    return 1
  return 1 << (x - 1).bit_length()


def generate_maxtext_config(vllm_config: VllmConfig, *, is_draft_model: bool = False) -> pyconfig.HyperParameters:
  """Generates a MaxText configuration from a vLLM configuration.

  This function takes a vLLM configuration object and translates relevant
  parameters into a MaxText `HyperParameters` object. It handles loading
  paths and model names from the vLLM config, and applies a base MaxText
  vLLM configuration file.

  Args:
    vllm_config: The vLLM configuration object containing model and load
      parameters.

  Returns:
    A `pyconfig.HyperParameters` object configured for MaxText.

  Raises:
    ValueError: If `hf_config_path` is not provided in the vLLM model config.
  """
  if "maxtext_config" in vllm_config.additional_config:
    overrides = dict(vllm_config.additional_config["maxtext_config"])
  else:
    overrides = {}

  if vllm_config.load_config.load_format == "dummy":
    for path_key in ("load_parameters_path", "load_scanned_parameters_path"):
      if overrides.get(path_key):
        max_logging.log(f"Warning: {path_key} is set when using dummy load format. Checkpoint loading will be skipped.")
        overrides[path_key] = ""

  if overrides.get("attention") == "vllm_batched_rpa" or overrides.get("use_batched_rpa", False):
    os.environ["USE_BATCHED_RPA_KERNEL"] = "1"

  # Add base config path to positional args
  base_config_path = os.path.join(MAXTEXT_CONFIGS_DIR, "inference", "vllm.yml")
  argv_list = ["", str(base_config_path)]

  # Gather sharding information from vLLM config to determine transformations to apply
  sharding_config = vllm_config.sharding_config
  tp = sharding_config.tp_size
  ep = sharding_config.expert_size
  attn_dp = sharding_config.attn_dp_size

  # Calculate the maximum TP size across attention and MLP dimensions
  kv_tp_size = tp * ep
  moe_mlp_tp_size = tp * attn_dp

  # Gather information on the hidden size of MoE models to determine if padding is needed
  # to meet MLP MoE requirements for tpu-inference GMM_v2 kernel.
  hf_config = (
      vllm_config.model_config.hf_config.text_config
      if hasattr(vllm_config.model_config.hf_config, "text_config")
      else vllm_config.model_config.hf_config
  )
  hidden_size = get_moe_intermediate_size(hf_config)
  try:
    num_lanes = pltpu.get_tpu_info().num_lanes
  except Exception:  # pylint: disable=broad-exception-caught
    num_lanes = DEFAULT_TPU_NUM_LANES
  num_kv_heads = hf_config.num_key_value_heads

  # Number of KV heads in global attention layers (None if the field is absent or unset).
  num_global_kv_heads = getattr(hf_config, "num_global_key_value_heads", None)
  use_global_kv_heads = num_global_kv_heads is not None

  max_logging.log(
      f"vLLM sharding config: hidden_size={hidden_size}, kv_heads={num_kv_heads}, global_kv_heads={num_global_kv_heads}, "
      f"num_lanes={num_lanes}, tp={tp}, attn_dp={attn_dp}, ep={ep}, moe_mlp_tp_size={moe_mlp_tp_size}"
  )

  # The native tpu-inference model paths derive use_ep from
  # parallel_config.enable_expert_parallel, but the mesh built by
  # ShardingConfigManager.from_vllm_config takes expert parallelism only from
  # additional_config's sharding_strategy. MaxText derives use_ep from the mesh, so
  # --enable-expert-parallel alone leaves the experts unsharded here while the native
  # implementation of the same model runs expert-parallel. Warn rather than fail, since
  # the run is still correct, only sharded differently than the flag suggests.
  expert_shard_degree = ep * sharding_config.attn_dp_expert_size
  if vllm_config.parallel_config.enable_expert_parallel and expert_shard_degree == 1:
    max_logging.warning(
        "--enable-expert-parallel was requested but the mesh has no expert shards "
        f"(expert={ep}, attn_dp_expert={sharding_config.attn_dp_expert_size}), so MaxText will shard the MoE over "
        "the MLP dimension instead of the expert dimension. The vLLM flag does not reach the JAX mesh; set "
        'expert_parallelism in the vLLM additional_config sharding_strategy, e.g. \'{"sharding": '
        '{"sharding_strategy": {"expert_parallelism": <num_devices>}}}\', to actually shard experts.'
    )

  # Replicate the number of KV heads if its less than the total degree of model parallelism
  if kv_tp_size % num_kv_heads == 0 and num_kv_heads < kv_tp_size:
    if overrides.get("use_m3_model"):
      # Padding relies on the legacy restore replicating the checkpoint's KV heads, which m3 models do not have.
      raise ValueError(
          f"use_m3_model=True does not support padding num_kv_heads ({num_kv_heads}) to the degree of tensor "
          f"parallelism ({kv_tp_size}); use a tensor parallelism of at most {num_kv_heads}."
      )
    max_logging.log(
        f"Padding num_kv_heads from {num_kv_heads} to {kv_tp_size} to match the degree of tensor parallelism."
    )
    overrides["base_num_kv_heads"] = kv_tp_size

  # Replicate the number of global KV heads if its less than the total degree of model parallelism
  if use_global_kv_heads and kv_tp_size % num_global_kv_heads == 0 and num_global_kv_heads < kv_tp_size:
    max_logging.log(
        f"Padding num_global_kv_heads from {num_global_kv_heads} "
        f"to {kv_tp_size} to match the degree of tensor parallelism."
    )
    overrides["global_num_kv_heads"] = kv_tp_size

  # Pad the hidden size of MoE models if the MLP dimension is less than expected by the GMM_v2 kernel in tpu-inference.
  # The GMM_v2 kernel requires the MLP dimension per expert to be at least 2x the number of TPU lanes
  # to ensure efficient execution. See the validate_inputs() method in the following file for more details:
  # https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/megablox/gmm_v2.py
  padded_hidden_size = compute_padded_moe_mlp_dim(hidden_size, moe_mlp_tp_size, num_lanes)
  if padded_hidden_size is not None and padded_hidden_size != hidden_size:

    # This inflates every expert weight, so it is a real memory/FLOP cost rather than a
    # cosmetic reshape: at moe_mlp_tp_size=4 a 512-wide MoE is padded to 1024 (2x the MoE
    # weights), and at moe_mlp_tp_size=8 to 2048 (4x). Log it at WARNING so it is visible
    # under vLLM's logging configuration, which does not surface absl INFO records.
    max_logging.warning(
        f"Padding moe_intermediate_size from {hidden_size} to {padded_hidden_size} to match MLP MoE requirements "
        f"(moe_mlp_tp_size={moe_mlp_tp_size}, 2*num_lanes={2 * num_lanes}). This multiplies the MoE weights and "
        f"MoE FLOPs by {padded_hidden_size / hidden_size:g}x. Consider sharding the MoE over the expert axis "
        f"instead, by setting expert_parallelism in the vLLM additional_config sharding_strategy."
    )
    overrides["padded_base_moe_mlp_dim"] = padded_hidden_size

  # Mamba prefix caching pins the mamba block size to the attention one.
  cache_config = vllm_config.cache_config
  if is_mamba_prefix_caching_enabled(cache_config, getattr(vllm_config, "model_config", None)):
    overrides["gdn_mamba_block_size"] = cache_config.block_size

  # Propagate speculative token count so GDN and batched RPA size verify windows properly.
  spec_config = getattr(vllm_config, "speculative_config", None)
  num_spec_tokens = getattr(spec_config, "num_speculative_tokens", 0) if spec_config is not None else 0
  if isinstance(num_spec_tokens, int) and num_spec_tokens > 0:
    overrides.setdefault("vllm_num_spec_tokens", num_spec_tokens)

  if is_draft_model:
    # Standalone MTP draft model builds only MultiTokenPredictionBlock (never restores trunk weights).
    overrides["mtp_num_layers"] = 1
    overrides["load_parameters_path"] = ""
    overrides["load_scanned_parameters_path"] = ""

  maxtext_config = pyconfig.initialize(argv_list, **overrides)
  return maxtext_config


# MaxText configs built for a vLLM config, keyed by id(vllm_config).
# Weakrefable configs are held weakly and evicted on GC via weakref.finalize so
# discarded engines do not pin memory; non-weakrefable stubs fall back to a
# strong reference so their id cannot be reused while cached.
_MAXTEXT_CONFIG_BY_VLLM_CONFIG: dict[
    int,
    tuple[weakref.ReferenceType[VllmConfig] | None, VllmConfig | None, pyconfig.HyperParameters],
] = {}


def _evict_maxtext_config(config_id: int, ref: weakref.ReferenceType[VllmConfig]) -> None:
  """Drops a cached MaxText config when its owning vLLM config is collected."""
  entry = _MAXTEXT_CONFIG_BY_VLLM_CONFIG.get(config_id)
  if entry is not None and entry[0] is ref:
    _MAXTEXT_CONFIG_BY_VLLM_CONFIG.pop(config_id, None)


def _maxtext_config_for(vllm_config: VllmConfig) -> pyconfig.HyperParameters:
  """Returns the MaxText config for ``vllm_config``, building it only once."""
  config_id = id(vllm_config)
  entry = _MAXTEXT_CONFIG_BY_VLLM_CONFIG.get(config_id)
  if entry is not None:
    ref, strong_cfg, cached_cfg = entry
    if (ref() if ref is not None else strong_cfg) is vllm_config:
      return cached_cfg
  maxtext_config = generate_maxtext_config(vllm_config)
  try:
    ref = weakref.ref(vllm_config)
    weakref.finalize(vllm_config, _evict_maxtext_config, config_id, ref)
    _MAXTEXT_CONFIG_BY_VLLM_CONFIG[config_id] = (ref, None, maxtext_config)
  except TypeError:
    _MAXTEXT_CONFIG_BY_VLLM_CONFIG[config_id] = (None, vllm_config, maxtext_config)
  return maxtext_config


def _should_normalize_hidden_in_call(
    model: nnx.Module | None,
    maxtext_config: pyconfig.HyperParameters,
    vllm_config: VllmConfig | None,
) -> bool:
  """Returns whether ``MaxTextForCausalLM.__call__`` applies final decoder_norm to ``hidden``."""
  spec_config = getattr(vllm_config, "speculative_config", None)
  if getattr(spec_config, "method", None) != "mtp":
    return False
  if getattr(maxtext_config, "use_m3_model", False):
    return False
  decoder = getattr(model, "decoder", None)
  return decoder is not None and (hasattr(decoder, "apply_decoder_norm") or hasattr(decoder, "decoder_norm"))


# Runtime-only NNX variable types excluded from checkpoint restore in `model_creation_utils.from_pretrained`.
_TRANSIENT_STATE_TYPES = (nnx.RngState, nnx.Cache, nnx.Intermediate, nnx.BatchStat)


class _ScannedCheckpointModelTarget:
  """Adapts an abstract MaxText NNX state to `scanned_checkpoint_loader`."""

  def __init__(self, state: nnx.State) -> None:
    self._state = state

  @property
  def transformer_state(self) -> nnx.State:
    return self._state

  def delete_cache(self) -> None:
    """No-op because `load_weights` runs before `state_leaves` and KV-cache setup."""

  def reinitialize_cache(self) -> None:
    """No-op because `load_weights` updates `state` in place before KV-cache setup."""

  def update_params(self, updated_weights: object) -> None:
    del updated_weights
    raise NotImplementedError("MaxTextForCausalLM updates nnx.State in place via reinitialize_cache().")


class MaxTextForCausalLM(nnx.Module):
  """A vLLM-compatible causal language model wrapper for MaxText.

  This class serves as the primary interface for integrating MaxText models
  into the vLLM serving framework, specifically for causal language modeling
  tasks. It handles configuration generation, model initialization, and execution
  of the decoding step.
  """

  # Signal to tpu-inference model_loader that this class manages its own
  # JIT-sharded initialization (via create_nnx_model with out_shardings).
  # When True, model_loader skips wrapping __init__ in an outer bare @jax.jit,
  _self_manages_sharding: bool = True
  supports_multimodal: bool = False

  # --- Hybrid attention + recurrent (Mamba/GDN) models ----------------------
  # One MaxTextForCausalLM class serves every MaxText model, so it cannot
  # declare vLLM's class-level `is_hybrid`. Instead it opts in to
  # tpu-inference's per-config JAX hybrid hooks
  # (`KVCacheManager._jax_hybrid_mamba_layer_configs`), which use these
  # classmethods to build the Mamba KV cache specs.

  @classmethod
  def is_hybrid_config(cls, hf_text_config) -> bool:
    """Whether the HF text config mixes attention with recurrent layers."""
    return is_hybrid_hf_config(hf_text_config)

  @classmethod
  def get_hybrid_layer_types(cls, vllm_config: VllmConfig) -> list[str]:
    """Returns "attention" or "mamba" for each decoder layer (`layer.{i}`)."""
    return get_hybrid_layer_kinds(_maxtext_config_for(vllm_config))

  @classmethod
  def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig) -> tuple[tuple[int, ...], ...]:
    """Per-request recurrent state shapes of one recurrent layer: (conv state, SSM state)."""
    import torch  # pylint: disable=import-outside-toplevel

    shapes, _, _ = get_hybrid_state_layout(_maxtext_config_for(vllm_config), torch)
    return tuple(tuple(shape) for shape in shapes)

  @classmethod
  def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig) -> tuple:
    """Dtypes of the recurrent state tensors (torch dtypes).

    Qwen GDN keeps its short convolution history in BF16, but the recurrence is
    accumulated and persisted in FP32; declaring both as the model dtype would
    silently quantize the recurrent state after every generated token.
    """
    import torch  # pylint: disable=import-outside-toplevel

    _, dtypes, _ = get_hybrid_state_layout(_maxtext_config_for(vllm_config), torch)
    return tuple(dtypes)

  def __init__(self, vllm_config: VllmConfig, rng_key: jax.Array, mesh: Mesh):
    """Initializes the MaxTextForCausalLM model.

    Args:
      vllm_config: The vLLM configuration object.
      rng_key: A JAX random key for model initialization.
      mesh: The JAX mesh device for model sharding.
    """
    self.vllm_config = vllm_config
    self.cfg = vllm_config.model_config
    self.maxtext_config = _maxtext_config_for(vllm_config)
    validate_hybrid_detection(self.maxtext_config.decoder_block, get_hf_text_config(self.cfg))
    if self.maxtext_config.use_multimodal:
      self.multimodal_handler = get_multimodal_handler(self.maxtext_config.model_name)
    else:
      self.multimodal_handler = None
      if self.cfg.is_multimodal_model:
        mm_config = self.cfg.multimodal_config
        mm_limits = mm_config.limit_per_prompt if mm_config is not None else {}
        limits_zeroed = bool(mm_limits) and all(limit.count == 0 for limit in mm_limits.values())
        if mm_config is None or mm_config.enable_mm_embeds or self.cfg.supports_multimodal_inputs or not limits_zeroed:
          raise ValueError(
              f"use_multimodal=False for {self.maxtext_config.model_name!r} is incompatible with an active "
              "vLLM multimodal configuration; register the adapter with use_multimodal=False, or disable "
              "enable_mm_embeds and set all supported limit_mm_per_prompt counts to 0."
          )
    self.num_deepstack_layers = (
        self.multimodal_handler.num_deepstack_layers(self.maxtext_config) if self.multimodal_handler is not None else 0
    )

    # Model configuration
    self.mesh = mesh
    self.model_mode = MODEL_MODE_AUTOREGRESSIVE
    self.is_text_generation_model = True

    # Model creation
    self.model: nnx.Module | None = None

    # Indicates that the model handles its own sharding logic
    self._self_manages_sharding = True

    # Handle dummy weight loading during initialization
    if vllm_config.load_config.load_format == "dummy":
      self.load_weights(rng_key)

    elif self.maxtext_config.load_parameters_path is None:
      max_logging.log("Warning: No load_parameters_path provided. The model will be initialized with random weights.")

  def modules(self):
    """Dummy method to satisfy vLLM's internal cleanup logic."""
    return []

  # pylint: disable=keyword-arg-before-vararg
  def __call__(
      self,
      kv_caches: list[jax.Array],
      input_ids: jax.Array,
      attention_metadata: AttentionMetadata,
      inputs_embeds: jax.Array | None = None,
      _input_positions=None,
      _layer_name_to_kvcache_index=None,
      *args,
      **kwargs,
  ) -> tuple[list[jax.Array], jax.Array, list[jax.Array], list[jax.Array] | None]:
    """Performs a forward pass through the causal language model.

    The positional layout mirrors the tpu-inference runner's model call
    (``kv_caches, input_ids, attention_metadata, inputs_embeds, input_positions,
    layer_name_to_kvcache_index, lora_metadata, ...``), the same contract the
    native JAX models such as Gemma4 consume.

    Args:
      kv_caches: The physical KV caches allocated by tpu-inference, in the
        runner's slot order. This is not necessarily layer order (see
        ``_layer_name_to_kvcache_index``).
      input_ids: A JAX array of input token IDs.
      attention_metadata: Attention metadata for the decoding process.
      inputs_embeds: Optional precomputed input embeddings.
      _input_positions: Unused; positions are read from ``attention_metadata``.
      _layer_name_to_kvcache_index: ``layer.{i} -> index into kv_caches``, as a
        static tuple of pairs (or dict). MaxText decoders index caches by layer
        (``kv_caches[lyr]``), so the list is re-ordered by this map before the
        forward pass and scattered back afterwards. ``None`` keeps the
        positional interpretation.
      *args: Remaining positional runner arguments (unused).
      **kwargs: Arbitrary keyword arguments.

    Returns:
      A tuple containing:
        - updated_kv_caches: A list of updated KV caches.
        - hidden: The hidden states.
        - aux_hidden_states: A list of auxiliary hidden states.
        - expert_indices: A list of expert indices or None.

    Raises:
      ValueError: If the model is not an instance of `nnx.Module`.
    """
    if not isinstance(self.model, nnx.Module):
      raise ValueError("Model must be an instance of type nnx.Module.")

    # For hybrid models, attention_metadata can arrive as a GroupedAttentionMetadata
    # (a mapping from layer names like "layer.0" to per-group AttentionMetadata).
    # Keep the mapping so each decoder layer (GDN or full attention) receives its
    # own group's block tables and state indices.

    # Present the decoder a layer-ordered view of the physical cache list. With
    # the vLLM hybrid layout all Mamba/GDN caches precede the attention caches,
    # so kv_caches[lyr] would otherwise hand an attention layer a 3D conv state.
    if kv_caches is not None:
      physical_indices = resolve_layer_kv_cache_indices(_layer_name_to_kvcache_index, len(kv_caches))
      layer_kv_caches = gather_layer_kv_caches(kv_caches, physical_indices)
    else:
      physical_indices = None
      layer_kv_caches = None

    # MaxText decode treats vLLM's flattened tokens as a batch with seq_len=1.
    # MRoPE positions arrive channel-first and must also move their 3 channels
    # to MaxText's trailing dimension.
    deepstack_kwargs = {}
    if inputs_embeds is not None:
      if self.num_deepstack_layers:
        # tpu-inference capture_model precompiles the backbone for both emb_dim (unpacked) and
        # (1 + num_deepstack_layers) * emb_dim (packed).
        emb_dim = self.maxtext_config.emb_dim
        packed_dim = emb_dim * (1 + self.num_deepstack_layers)
        embed_width = inputs_embeds.shape[-1]
        if embed_width == packed_dim:
          inputs_embeds, deepstack_features, has_deepstack = split_deepstack_embeddings(
              inputs_embeds, self.num_deepstack_layers
          )
          deepstack_kwargs = {
              "deepstack_visual_embeds": [
                  features[:, None, :].astype(self.maxtext_config.dtype) for features in deepstack_features
              ],
              "deepstack_visual_mask": has_deepstack[:, None],
          }
        elif embed_width != emb_dim:
          raise ValueError(
              f"Unexpected inputs_embeds width {embed_width} for {self.num_deepstack_layers} deepstack layers: "
              f"expected {emb_dim} (unpacked) or {packed_dim} (packed)."
          )
      decoder_input_embeddings = inputs_embeds[:, None, :].astype(self.maxtext_config.dtype)
      # tpu-inference passes input_ids=None with precomputed embeddings. The
      # decoder still requires a shape-compatible token array, but does not use
      # its values when decoder_input_embeddings is present.
      input_ids = jnp.zeros((inputs_embeds.shape[0], 1), dtype=jnp.int32)
    else:
      decoder_input_embeddings = None
      input_ids = jnp.expand_dims(input_ids, axis=1)

    if isinstance(attention_metadata, dict):
      first_meta = next(iter(attention_metadata.values()))
      positions = getattr(first_meta, "input_positions", None)
    else:
      positions = getattr(attention_metadata, "input_positions", None)
    if positions is None:
      positions = _input_positions
    input_positions = normalize_vllm_input_positions(positions)

    # Filter kwargs to only those accepted by self.model.
    model_kwargs = dict(kwargs)
    for extra_key in (
        "inputs_embeds",
        "input_positions",
        "layer_name_to_kvcache_index",
        "_layer_name_to_kv_cache",
        "shared_attention_metadata",
        "intermediate_tensors",
        "lora_metadata",
        "is_first_rank",
        "is_last_rank",
    ):
      model_kwargs.pop(extra_key, None)

    with self.mesh, logical_axis_rules(self.maxtext_config.logical_axis_rules):
      aux_hidden_states = []
      expert_indices = None
      if self.maxtext_config.use_m3_model:
        # m3 models (`m3.models.MODEL_VLLM_SERVING_SUPPORT`) take external paged `kv_caches` and
        # `attention_metadata` directly without `model_mode` or runner-only kwargs.
        res = self.model(
            input_ids,
            input_positions,
            kv_caches=layer_kv_caches,
            attention_metadata=attention_metadata,
            decoder_input_embeddings=decoder_input_embeddings,
        )
      else:
        res = self.model(
            decoder_input_tokens=input_ids,
            decoder_input_embeddings=decoder_input_embeddings,
            decoder_positions=input_positions,
            kv_caches=layer_kv_caches,
            attention_metadata=attention_metadata,
            model_mode=self.model_mode,
            **deepstack_kwargs,
            **model_kwargs,
        )

      if isinstance(res, tuple) and len(res) == 3:
        hidden, layer_kv_caches, expert_indices = res
        if expert_indices is not None:
          # Replicate across mesh for multi-host device_get() in tpu_runner.
          expert_indices = jax.lax.with_sharding_constraint(
              expert_indices,
              NamedSharding(self.mesh, PartitionSpec()),
          )
      else:
        hidden, layer_kv_caches = res

      # Hand the updated caches back in the runner's physical order.
      if kv_caches is not None:
        kv_caches = scatter_layer_kv_caches(kv_caches, layer_kv_caches, physical_indices)

      # To be compatible with vLLM, we reshape to (batch * seq, dim).
      spec_config = getattr(getattr(self, "vllm_config", None), "speculative_config", None)
      spec_method = getattr(spec_config, "method", None) if spec_config is not None else None
      if _should_normalize_hidden_in_call(self.model, self.maxtext_config, getattr(self, "vllm_config", None)):
        # Normalize once here so `hidden` matches tpu-inference's post-norm MTP
        # contract without allocating a duplicate aux tensor; compute_logits
        # passes normalize_y=False to avoid double normalization.
        decoder = self.model.decoder
        if hasattr(decoder, "apply_decoder_norm"):
          hidden = decoder.apply_decoder_norm(hidden)
        else:
          hidden = decoder.decoder_norm(hidden)
        hidden = hidden.reshape((-1, hidden.shape[-1]))
      else:
        hidden = hidden.reshape((-1, hidden.shape[-1]))
        if spec_method == "mtp":
          decoder = getattr(self.model, "decoder", None)
          if decoder is not None and hasattr(decoder, "decoder_norm"):
            normed_hidden = decoder.decoder_norm(hidden)
            aux_hidden_states = [normed_hidden.reshape((-1, normed_hidden.shape[-1]))]
          else:
            aux_hidden_states = [hidden]
        elif spec_method in ("eagle", "eagle3", "dflash", "dspark"):
          aux_hidden_states = [hidden]

    return kv_caches, hidden, aux_hidden_states, expert_indices

  def forward(self, *args, **kwargs):
    """Alias for __call__ for compatibility.

    Args:
      *args: Variable length argument list.
      **kwargs: Arbitrary keyword arguments.

    Returns:
      The result of the `__call__` method.
    """
    return self(*args, **kwargs)

  def get_input_embeddings(self) -> jax.Array:
    """Returns the input embeddings of the model.

    Returns:
      A JAX array representing the input embeddings.
    """
    if not isinstance(self.model, nnx.Module):
      raise ValueError("Model is not initialized.")

    with self.mesh, logical_axis_rules(self.maxtext_config.logical_axis_rules):
      return self.model.token_embedder.embedding

  def embed_multimodal(self, **kwargs) -> list[jax.Array]:
    """Computes embeddings using the configured model family's handler."""
    if not isinstance(self.model, nnx.Module):
      raise ValueError("Model is not initialized.")
    if self.multimodal_handler is None:
      raise ValueError(f"No vLLM multimodal handler is registered for {self.maxtext_config.model_name!r}.")
    return self.multimodal_handler.embed_multimodal(self.model, self.maxtext_config, self.mesh, **kwargs)

  def embed_input_ids(
      self,
      input_ids: jax.Array,
      multimodal_embeddings: jax.Array | None = None,
      is_multimodal: jax.Array | None = None,
  ) -> jax.Array:
    """Embeds the input token IDs using the model's token embedder.

    Args:
      input_ids: A JAX array of input token IDs.
      multimodal_embeddings: Optional modality embeddings to merge.
      is_multimodal: Optional mask identifying multimodal inputs.

    Returns:
      A JAX array of embedded input tokens.
    """
    if not isinstance(self.model, nnx.Module):
      raise ValueError("Model is not initialized.")

    with self.mesh, logical_axis_rules(self.maxtext_config.logical_axis_rules):
      inputs_embeds = self.model.token_embedder(input_ids)
      if self.num_deepstack_layers:
        inputs_embeds = pad_embeddings_for_deepstack(inputs_embeds, self.num_deepstack_layers)

      if multimodal_embeddings is not None:
        if self.multimodal_handler is None:
          raise ValueError(f"No vLLM multimodal handler is registered for {self.maxtext_config.model_name!r}.")
        placeholder_ids = self.multimodal_handler.placeholder_token_ids(self.cfg.hf_config)

        inputs_embeds = merge_multimodal_embeddings(
            input_ids,
            inputs_embeds,
            multimodal_embeddings,
            placeholder_ids,
        )
      return inputs_embeds

  def compute_logits(self, hidden_states: jax.Array) -> jax.Array:
    """Computes the logits from the hidden states using the underlying decoder model.

    Args:
      hidden_states: A JAX array of hidden states.

    Returns:
      A JAX array of logits.
    """
    if not isinstance(self.model, nnx.Module):
      raise ValueError("Model is not initialized.")

    with self.mesh, logical_axis_rules(self.maxtext_config.logical_axis_rules):
      # Reshape to (num_tokens, 1, hidden_dim) for decoder output head
      y = jnp.expand_dims(hidden_states, axis=1)

      # Compute logits using the MaxText decoder's output head
      if self.maxtext_config.use_m3_model:
        logits = self.model.apply_output_head(y)
      elif _should_normalize_hidden_in_call(self.model, self.maxtext_config, getattr(self, "vllm_config", None)):
        logits = self.model.decoder.apply_output_head(
            self.model.token_embedder, y, True, self.model_mode, normalize_y=False
        )
      else:
        logits = self.model.decoder.apply_output_head(self.model.token_embedder, y, True, self.model_mode)

      # Reshape back to (num_tokens, vocab_size)
      return logits.squeeze(1)

  def load_weights(self, rng_key: jax.Array) -> None:
    """Loads model weights using the underlying decoder model.

    Args:
      rng_key: A JAX random key for model initialization.
    """
    if self.model is not None:
      return

    if self.maxtext_config.load_scanned_parameters_path:
      if self.maxtext_config.use_m3_model:
        raise ValueError("load_scanned_parameters_path is not supported with use_m3_model=True in the vLLM adapter.")
      if self.maxtext_config.lora.enable_lora:
        raise NotImplementedError("LoRA is not supported with load_scanned_parameters_path in the vLLM adapter yet.")
      raw_overrides = (
          self.vllm_config.additional_config["maxtext_config"]
          if "maxtext_config" in self.vllm_config.additional_config
          else {}
      )
      loader_overrides = {
          k: v for k, v in raw_overrides.items() if k not in ("load_scanned_parameters_path", "load_parameters_path")
      }
      # `generate_maxtext_config` loads `inference/vllm.yml` (`override_model_config: true`,
      # `weight_dtype: bfloat16`), whereas `load_scanned_checkpoint` defaults to `base.yml`
      # (`override_model_config: false`, `weight_dtype: "float32"`).
      loader_overrides.setdefault("override_model_config", True)
      loader_overrides.setdefault("weight_dtype", self.maxtext_config.weight_dtype.name)
      init_fn, abstract_model = model_creation_utils.create_nnx_abstract_model(
          self.maxtext_config, mesh=self.mesh, model_mode=self.model_mode, rng_key=rng_key
      )
      graphdef, state = nnx.split(abstract_model)
      non_param_spec = state.filter(nnx.Not(nnx.Param))
      unsupported = [
          f"{'.'.join(map(str, path))} ({type(var).__name__})"
          for path, var in non_param_spec.flat_state()
          if not isinstance(var, _TRANSIENT_STATE_TYPES)
      ]
      if unsupported:
        raise NotImplementedError(
            "load_scanned_parameters_path does not support persistent non-Param state variables "
            f"({len(unsupported)} found); first keys: {unsupported[:10]}"
        )
      if jax.tree_util.tree_leaves(non_param_spec):
        non_param_shardings = jax.tree.map(lambda leaf: leaf.sharding, non_param_spec)

        @functools.partial(jax.jit, out_shardings=non_param_shardings)
        def _init_non_param() -> nnx.State:
          return nnx.state(init_fn(), _TRANSIENT_STATE_TYPES)

        with jax.set_mesh(self.mesh), logical_axis_rules(self.maxtext_config.logical_axis_rules):
          nnx.update(state, _init_non_param())
      # `tpu_inference`'s model loader enters vLLM's mesh before calling `load_weights`, whose axis names
      # differ from MaxText's `base.yml` restore mesh (e.g. `autoregressive`). Clear the ambient mesh so
      # `load_scanned_checkpoint` traces and restores on its own mesh, matching direct caller invocations.
      with jax.set_mesh(None):
        scanned_checkpoint_loader.load_scanned_checkpoint(
            self.maxtext_config.load_scanned_parameters_path,
            _ScannedCheckpointModelTarget(state),
            loader_overrides,
        )
      unloaded = [
          jax.tree_util.keystr(path)
          for path, leaf in jax.tree_util.tree_leaves_with_path(state)
          if isinstance(leaf, jax.ShapeDtypeStruct)
      ]
      if unloaded:
        raise RuntimeError(
            f"load_scanned_parameters_path left {len(unloaded)} abstract leaf/leaves unpopulated; "
            f"first keys: {unloaded[:10]}"
        )
      self.model = nnx.data(nnx.merge(graphdef, state))
      patch_raiden_worker_h2d()
      return

    if self.maxtext_config.use_m3_model and self.maxtext_config.lora.enable_lora:
      raise NotImplementedError("LoRA is not supported with use_m3_model=True in the vLLM adapter yet.")

    with self.mesh, logical_axis_rules(self.maxtext_config.logical_axis_rules):
      model = model_creation_utils.from_pretrained(
          self.maxtext_config, mesh=self.mesh, model_mode=self.model_mode, rng_key=rng_key
      )
      if self.maxtext_config.use_m3_model:
        model = unscan_m3_model(model, self.mesh, self.model_mode)
      if self.maxtext_config.fp8_dense_per_channel and self.maxtext_config.quantization == "serve_fp8_weight":
        num_requant = linears.requantize_model_dense_fp8_to_per_channel(model)
        if num_requant > 0:
          max_logging.log(f"Requantized {num_requant} block-wise FP8 DenseGeneral layers to per-channel.")
      if getattr(self.maxtext_config, "rollout_fused_mlp", False):
        if self.maxtext_config.lora.enable_lora:
          raise ValueError("rollout_fused_mlp=True removes the MlpBlock wi_0/wi_1 modules that LoRA adapts.")
        num_fused = linears.fuse_model_mlp_wi(model)
        if num_fused > 0:
          max_logging.log(f"Fused {num_fused} MlpBlock wi_0/wi_1 projections into 3D wi.")
      if self.maxtext_config.lora.enable_lora:
        model = lora_utils.apply_lora_to_model(model, self.mesh, self.maxtext_config)
        if self.maxtext_config.lora.lora_restore_path:
          lora_utils.restore_lora_from_path(model, self.maxtext_config)
      self.model = nnx.data(model)
    patch_raiden_worker_h2d()

  def get_mrope_input_positions(
      self,
      input_tokens: list[int],
      mm_features: list = None,
  ) -> tuple[np.ndarray, int]:
    """Gets the MRoPE positions, shape (3, seq_len), and the position delta of a prompt."""
    if mm_features:
      if self.multimodal_handler is None:
        raise ValueError(f"No vLLM multimodal handler is registered for {self.maxtext_config.model_name!r}.")
      return self.multimodal_handler.mrope_input_positions(self.maxtext_config, input_tokens, mm_features)

    # A text-only prompt uses the same sequential position on all three axes.
    seq_len = len(input_tokens)
    # Use NumPy rather than JAX (jnp) to avoid triggering XLA compilations on every distinct seq_len.
    pos_range = np.arange(seq_len, dtype=np.int32)
    # M-RoPE expects 3D position vectors (3, seq_len) and position_delta (int)
    positions = np.stack([pos_range, pos_range, pos_range], axis=0)
    return positions, 0


def unscan_m3_model(model: nnx.Module, mesh: Mesh, model_mode: str) -> nnx.Module:
  """Returns an m3 serving model with its decoder layers unstacked, as serving runs them.

  A scanned checkpoint is restored into a scanned model (`scan_layers=True`), whose
  layers share one stacked state. m3 paged-cache serving runs its layers one by one,
  each against its own KV cache, so the stack is split once here after loading. A
  model that was built unscanned is returned as is.

  Args:
    model: The m3 model returned by `from_pretrained`; its `config` says whether it was scanned.
    mesh: The serving mesh the model was built on.
    model_mode: The model mode the model was built with.
  """
  from maxtext.m3.infra import scan as m3_scan  # pylint: disable=import-outside-toplevel

  config = model.config
  if not config.scan_layers:
    return model
  unscanned_config = config.replace(scan_layers=False)
  _, unscanned = model_creation_utils.create_nnx_abstract_model(unscanned_config, mesh, model_mode=model_mode)
  return m3_scan.unscan(model, unscanned, free_source=True)


# Monkey-patch KVCacheManager.get_kv_cache_spec to support GDN/Mamba layers in Pure JAX path.
def patch_kv_cache_manager():
  """Monkey-patches KVCacheManager to support hybrid Attention + GDN/Mamba models."""
  # pylint: disable=import-outside-toplevel,protected-access
  try:
    from tpu_inference.runner.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import MambaSpec
    import torch
  except ImportError as e:
    # Gracefully handle missing imports in standard JAX environments (e.g. unit tests on CPU)
    max_logging.log(f"Skipping KVCacheManager patch (tpu_inference or dependencies not installed): {e}")
    return

  if tpu_inference_supports_jax_hybrid_models():
    max_logging.log("Skipping legacy KVCacheManager patch (tpu-inference provides native JAX hybrid hooks).")
    return

  try:
    original_get_kv_cache_spec = KVCacheManager.get_kv_cache_spec
  except AttributeError as e:
    # Raise a clear error if packages exist but patch target is missing (indicating API change or mismatch)
    raise RuntimeError(
        "Failed to apply KVCacheManager patch: KVCacheManager.get_kv_cache_spec not found. "
        "This usually indicates a vLLM / tpu-inference API change or version mismatch."
    ) from e

  KVCacheManager.get_kv_cache_spec = make_patched_get_kv_cache_spec(
      original_get_kv_cache_spec,
      MambaSpec,
      torch,
      imbalance_threshold=_HYBRID_LAYER_IMBALANCE_THRESHOLD,
  )
  max_logging.log("Successfully applied KVCacheManager patch for hybrid GDN models.")


def patch_vllm_hybrid_model_config():
  """Registers a MaxTextForCausalLM verifier in vLLM's MODELS_CONFIG_MAP.

  The verifier applies vLLM's generic HybridAttentionMambaModelConfig to any
  MaxText model whose HF config contains recurrent layers (hybrid or
  pure-recurrent), so vLLM populates ``mamba_block_size`` (and, on
  pre-vllm#63830, ``mamba_cache_mode``) for it. See
  ``register_maxtext_hybrid_model_config``.
  """
  # pylint: disable=import-outside-toplevel,g-import-not-at-top
  try:
    from vllm.model_executor.models import config as vllm_models_config
  except ImportError as e:
    max_logging.log(f"Skipping vLLM hybrid model config registration: {e}")
    return

  hybrid_config_cls = getattr(vllm_models_config, "HybridAttentionMambaModelConfig", None)
  models_config_map = getattr(vllm_models_config, "MODELS_CONFIG_MAP", None)
  if hybrid_config_cls is None or models_config_map is None:
    max_logging.log(
        "Skipping vLLM hybrid model config registration: installed vLLM has no "
        "MODELS_CONFIG_MAP / HybridAttentionMambaModelConfig."
    )
    return

  if register_maxtext_hybrid_model_config(
      models_config_map,
      vllm_models_config.VerifyAndUpdateConfig,
      hybrid_config_cls,
  ):
    max_logging.log("Registered MaxTextForCausalLM hybrid model config in vLLM MODELS_CONFIG_MAP.")


def patch_pallas_tpu_reciprocal():
  """Shims JAX >= 0.11.2 `jax.experimental.pallas.tpu` symbols on older JAX releases.

  tpu-inference switched its Pallas kernels to `pltpu.{reciprocal, DeviceIdType,
  semaphore_signal, semaphore_wait, annotate}` (e.g. vllm-project/tpu-inference#3810),
  which JAX only exports on `jax.experimental.pallas.tpu` starting from v0.11.2. With
  JAX 0.11.0 pinned for post-training, kernels that reference these attributes fail at
  trace time with `AttributeError`. This aliases `reciprocal`, `DeviceIdType`,
  `semaphore_signal`, and `semaphore_wait` from `jax.experimental.pallas` onto `pltpu`
  when absent, and installs a no-op `pltpu.annotate(ref, **kwargs) -> ref` shim.

  TODO: Remove once post-training moves to JAX >= 0.11.2.
  """
  import warnings  # pylint: disable=import-outside-toplevel

  with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    for attr in ("reciprocal", "DeviceIdType", "semaphore_signal", "semaphore_wait"):
      if not hasattr(pltpu, attr) and hasattr(pl, attr):
        setattr(pltpu, attr, getattr(pl, attr))
        max_logging.log(f"Aliased pltpu.{attr} to pl.{attr} for JAX < 0.11.2 compatibility.")
    if not hasattr(pltpu, "annotate"):
      pltpu.annotate = lambda ref, **kwargs: ref
      max_logging.log("Added no-op pltpu.annotate shim for JAX < 0.11.2 compatibility.")


def patch_raiden_worker_h2d():
  """Monkey-patches TPUWorker.raiden_h2d and RaidenWorkerSync to apply Raiden weights to runner."""
  try:
    from tunix.rl.weight_sync.raiden_synchronizer import patch_raiden_worker_sync  # pylint: disable=import-outside-toplevel

    patch_raiden_worker_sync()
  except Exception as e:  # pylint: disable=broad-exception-caught
    max_logging.log(f"Skipping raiden worker sync patch: {e}")
