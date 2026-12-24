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

"""Common types."""

import enum
import fnmatch
import types
from typing import Any, Sequence

import numpy as np

import jax
import jax.numpy as jnp
from flax import nnx
from flax import struct
from flax.nnx import variablelib

Config = Any

Array = jnp.ndarray
PRNGKey = jnp.ndarray
DType = jnp.dtype
Shape = Sequence[int]

# Delayed-scaling `quantization` modes that do not support gradient accumulation (`gradient_accumulation_steps > 1`)
# regardless of `use_qwix_quantization`, shared by config validation and the elastic HBM fallback. `"fp8"` also
# lacks gradient accumulation support with `use_qwix_quantization=False` (AQT `Fp8Quantization`), whereas with
# `use_qwix_quantization=True` it uses stateless `qwix.QtProvider` identically to `"fp8_e4m3"`.
DELAYED_SCALING_FP8_QUANTIZATIONS = (
    "nanoo_fp8",
    "fp8_gpu",
    "fp8_nanoo",
    "te_fp8_delayedscaling",
)
FP8_QUANTIZATIONS_WITHOUT_GRADIENT_ACCUMULATION = (
    "fp8",
    *DELAYED_SCALING_FP8_QUANTIZATIONS,
)


def is_fp8_without_gradient_accumulation(config: Config) -> bool:
  """Returns True when `config` uses stateful delayed-scaling FP8 incompatible with gradient accumulation."""
  return config.quantization in DELAYED_SCALING_FP8_QUANTIZATIONS or (
      config.quantization == "fp8" and not config.use_qwix_quantization
  )


# Models that use DeepSeek-V3-style routing: sigmoid scores plus a correction bias that only steers top-k
# selection, with the routing weights gathered from the pre-bias scores. `layers/moe.py` routes on it and
# `configs/types.py` validates against it.
DEEPSEEK_V3_ROUTING_MODEL_PREFIXES = ("deepseek3", "deepseek4", "kimi-k2", "ming", "hy4", "kimi-k3")


def _stop_gradient(leaf):
  """Stops the gradient of an array leaf; abstract leaves pass through."""
  if isinstance(leaf, jax.Array):
    return jax.lax.stop_gradient(leaf)
  return leaf


class UntrainableParam(nnx.Param):  # pylint: disable=abstract-method
  """A model weight saved and loaded like `nnx.Param`, with no gradient, optimizer update or weight decay."""

  @classmethod
  def from_param(cls, param: nnx.Param):
    """An untrainable weight with the value and metadata of `param`."""
    return cls(param.get_raw_value(), **param.get_metadata())

  def get_value(self, **kwargs):
    value = super().get_value(**kwargs)
    return jax.tree.map(_stop_gradient, value)


def freeze_module(module: nnx.Module):
  """A copy of `module` whose `nnx.Param` weights are `UntrainableParam`."""
  converted = {}

  def convert(variable):
    if variable.__class__ is not nnx.Param:
      return variable

    # A weight held in two places stays one weight.
    return converted.setdefault(id(variable), UntrainableParam.from_param(variable))

  return jax.tree.map(convert, module, is_leaf=lambda node: isinstance(node, nnx.Variable))


def variable_collection_name(variable_type: type[nnx.Variable]) -> str:
  """Returns the checkpoint collection of a Variable type; UntrainableParam is stored with the regular params."""
  if issubclass(variable_type, UntrainableParam):
    return "params"
  return variablelib.variable_name_from_type(variable_type, allow_register=True)


def is_fp8_dtype(dtype: Any) -> bool:
  """Checks whether a dtype is FP8."""
  return dtype in (
      "float8_e4m3fn",
      "float8_e5m2",
      jnp.float8_e4m3fn,
      jnp.float8_e5m2,
  )


def is_fp4_dtype(dtype: Any) -> bool:
  """Checks whether a dtype is 4-bit (FP4 or INT4)."""
  return dtype in (
      "float4_e2m1fn",
      "int4",
      jnp.float4_e2m1fn,
      jnp.int4,
  )


def is_quantized_weight_dtype(dtype: Any) -> bool:
  """Checks whether a dtype is a quantized weight dtype (FP8, FP4, or INT4)."""
  return is_fp8_dtype(dtype) or is_fp4_dtype(dtype)


def moe_dtype_is(config: Any, field: str, dtype: str) -> bool:
  """Whether `config.<field>` (`moe_quant_dtype`, `moe_fake_quant_dtype` or `rollout_moe_dtype`) is `dtype`.

  False when `config` is None or lacks the field.
  """
  return config is not None and getattr(config, field, "bf16") == dtype


# Modules that FP8 serving checkpoints keep in `dtype` (e.g. bfloat16): embeddings, logits, routers, norms and the
# small Qwen3-Next GDN projections/parameters. Used when FP8 weights are on and `unquantized_modules` is empty. An
# explicit `unquantized_modules` list replaces it (e.g. to quantize `logits_dense`), so list these there to keep them.
DEFAULT_FP8_UNQUANTIZED_MODULES = (
    "token_embedder",
    "logits_dense",
    "gate",
    "shared_expert_gate",
    "conv1d",
    "in_proj_ba",
    "A_log",
    "dt_bias",
    "norm",
)


def get_unquantized_modules(config: Config, fp8: bool = False) -> tuple[str, ...]:
  """Returns `config.unquantized_modules`, or DEFAULT_FP8_UNQUANTIZED_MODULES if it is empty and FP8 is used.

  FP8 is used when `fp8` is set, `weight_dtype` is FP8, or `fp8_dense_fake_quant` is on (so the trainer keeps the
  same modules unquantized as the FP8 rollout).
  """
  unquantized = getattr(config, "unquantized_modules", None) or ()
  if isinstance(unquantized, str):
    unquantized = (unquantized,)
  if not unquantized and (
      fp8 or is_fp8_dtype(getattr(config, "weight_dtype", None)) or getattr(config, "fp8_dense_fake_quant", False)
  ):
    return DEFAULT_FP8_UNQUANTIZED_MODULES
  return tuple(unquantized)


def is_module_unquantized(config: Config, module_name: str, fp8: bool = False) -> bool:
  """Checks whether module_name matches any pattern in `get_unquantized_modules(config, fp8)`."""
  leaf_name = module_name.rsplit(".", 1)[-1]
  return any(
      fnmatch.fnmatch(module_name, p) or fnmatch.fnmatch(leaf_name, p) for p in get_unquantized_modules(config, fp8)
  )


def get_weight_dtype(config: Config, module_name: str) -> DType:
  """Resolves parameter storage dtype for a submodule, honoring unquantized_modules."""
  if not is_fp8_dtype(config.weight_dtype):
    return config.weight_dtype
  if is_module_unquantized(config, module_name):
    return config.dtype
  return config.weight_dtype


def get_quant(config: Config, module_name: str, quant: Any) -> Any:
  """Resolves quantization object for a submodule, returning None if in unquantized_modules."""
  if is_module_unquantized(config, module_name):
    return None
  return quant


def moe_qwag_flag(config: Config, require_tokamax: bool = True) -> str | None:
  """Returns the flag whose routed-expert weights get the fp8 weight all-gather (QWAG), or None.

  QWAG runs in the tokamax sparse-matmul gmm (TPU only) under the Qwix fp8_full rule, the only one that covers the
  gmm, with fixed or exactly absmax weight calibration.
  """
  if not (config.shard_embed_moe_on_fsdp or config.shard_exp_on_fsdp):
    return None
  method = config.weight_quantization_calibration_method.lower()
  if not (
      config.quantization == "fp8_full"
      and config.use_qwix_quantization
      and config.sparse_matmul
      and config.hardware == "tpu"
      and (config.use_tokamax_gmm or not require_tokamax)
      and (method.startswith("fixed") or method == "absmax")
  ):
    return None
  return "shard_embed_moe_on_fsdp" if config.shard_embed_moe_on_fsdp else "shard_exp_on_fsdp"


AxisNames = tuple[str, ...]
AxisIdxes = tuple[int, ...]

SEGMENT_ID_BATCH = "segment_ids_batch"

BATCH = "activation_batch"
BATCH_ATTN = "activation_batch_attn"

ATTN_LENGTH = "activation_length_attn"
ATTN_INPUT_LENGTH = "activation_input_length_attn"

LENGTH = "activation_length"
PREFILL_LENGTH = "prefill_activation_length"
Q_LENGTH = "activation_q_length"
Q_LORA_UP_PROJ = "q_lora_up_proj"
KV_LENGTH = "activation_kv_length"
KV_LORA_UP_PROJ = "kv_lora_up_proj"
ATTN_EMBED = "activation_embed_attn"
EMBED = "activation_embed"
HEAD = "activation_heads"
PREFILL_KV_BATCH = "activation_prefill_kv_batch"
KV_BATCH = "activation_kv_batch"
KV_HEAD = "activation_kv_heads"
KV_HEAD_DIM = "activation_kv_head_dim"
D_KV = "activation_kv"
DECODE_BATCH = "decode_batch"
DECODE_LENGTH = "decode_length"
CACHE_BATCH_PREFILL = "cache_batch_prefill"
CACHE_BATCH = "cache_batch"
CACHE_SEQUENCE = "cache_sequence"
CACHE_HEADS = "cache_heads"
CACHE_HEADS_NONE = "cache_heads_none"
CACHE_KV = "cache_kv"
CACHE_SCALE_BATCH = "cache_scale_batch"
CACHE_SCALE_SEQUENCE = "cache_scale_sequence"
CACHE_SCALE_HEADS = "cache_scale_heads"
CACHE_SCALE_KV = "cache_scale_kv"

MODEL_MODE_AUTOREGRESSIVE = "autoregressive"
MODEL_MODE_PREFILL = "prefill"
MODEL_MODE_TRAIN = "train"

DECODING_ACTIVE_SEQUENCE_INDICATOR = 1

# A large negative mask value is used for masking to ensure that the
# softmax function assigns an extremely low probability to the masked positions.
DEFAULT_MASK_VALUE = -0.7 * float(np.finfo(np.dtype("float32")).max)

# Checkpoint name of an attention layer's load-balance-ordered positions and segment ids
# (Attention._to_load_balanced_order); remat_policy=custom saves it under
# context_parallel_attention_load_balance_hoist_ids.
ATTENTION_LB_IDS = "attention_lb_ids"


@struct.dataclass
class MultimodalInput:
  """Multimodal inputs for encoder processing."""

  image_embeddings: Array | None = None
  image_masks: Array | None = None
  image_grids: Array | None = None
  video_embeddings: Array | None = None
  video_masks: Array | None = None
  audio_embeddings: Array | None = None
  audio_masks: Array | None = None
  bidirectional_mask: Array | None = None
  bidirectional_mask_video: Array | None = None


class DecoderBlockType(enum.Enum):
  """Decoder block types."""

  DEFAULT = "default"
  LLAMA2 = "llama2"
  MISTRAL = "mistral"
  MIXTRAL = "mixtral"
  DEEPSEEK = "deepseek"
  GEMMA = "gemma"
  GEMMA2 = "gemma2"
  GEMMA3 = "gemma3"
  GEMMA4 = "gemma4"
  GEMMA4_SMALL = "gemma4_small"
  QWEN2 = "qwen2"
  QWEN3 = "qwen3"
  QWEN3_MOE = "qwen3_moe"
  QWEN3_CUSTOM_MOE = "qwen3_custom_moe"
  QWEN3_NEXT = "qwen3_next"
  QWEN3_5 = "qwen3_5"
  GPT3 = "gpt3"
  GPT_OSS = "gpt_oss"
  SIMPLE = "simple"
  SIMPLE_MLP = "simple_mlp"
  LLAMA4 = "llama4"
  OLMO3 = "olmo3"
  DEEPSEEK4 = "deepseek4"
  DEEPSEEK41 = "deepseek41"
  ENVY = "envy"
  WEAVER = "weaver"
  MING = "ming"
  HY4 = "hy4"
  KIMI_LINEAR = "kimi_linear"
  GLM5 = "glm5"
  MUSE_SPARK = "muse_spark"
  MUIR = "muir"


class VisionEncoderBlockType(enum.Enum):
  """Vision encoder block types."""

  NONE = "none"
  GEMMA3 = "gemma3"
  LLAMA4 = "llama4"
  QWEN3_OMNI = "qwen3_omni"
  GEMMA4 = "gemma4"
  QWEN3_5 = "qwen3_5"
  QWEN3_VL = "qwen3_vl"
  DEEPSEEK41 = "deepseek41"


class AudioDecoderBlockType(enum.Enum):
  """Audio decoder (speech generation head) block types."""

  NONE = "none"
  MING_TALKER = "ming_talker"


class AttentionType(enum.Enum):
  GLOBAL = "global"  # default, with causality
  LOCAL_SLIDING = "local_sliding"
  CHUNK = "chunk"
  MLA = "mla"
  COMPRESSED = "compressed"
  FULL = "full"  # non-causal, bidirectional full attention
  BLOCK_DIFFUSION = "block_diffusion"


class ShardMode(enum.Enum):
  AUTO = "auto"  # default
  EXPLICIT = "explicit"


class ReorderStrategy(enum.Enum):
  """Reorder strategies for load-balanced context parallelism.
  Maps to transformer_engine.jax.attention.ReorderStrategy at runtime.
  """

  AUTO = "auto"
  DUAL_CHUNK_SWAP = "dual_chunk_swap"
  STRIPED = "striped"


class HyperConnectionType(enum.Enum):
  ATTENTION = "attention"
  MLP_MOE = "mlp_moe"
  MLP_DENSE = "mlp_dense"


class CustomRule(enum.Enum):
  """Custom mesh and logical axis rule sets, each backed by a yml in configs/custom_mesh_and_rule."""

  DEFAULT = ""
  PURE_FSDP = "pure-fsdp"
  CP_AS_EP = "cp-as-ep"  # Support CP and EP together
  CP_AS_EP_DUALCORE = "cp-as-ep-dualcore"  # cp-as-ep with fsdp innermost for TPU7x dual-core mapping
  CP_AS_EP_DENSE_NO_CP = "cp-as-ep-dense-no-cp"  # cp-as-ep with the dense weights on fsdp x expert, not context
  CP_AS_EP_DENSE_FSDP = "cp-as-ep-dense-fsdp"  # cp-as-ep with the dense weights on fsdp only
  EP_AS_CP = "ep-as-cp"  # Support EP only
  PIPELINE_LARGE_MOE = "pipeline-large-moe"
  FSDP_2D = "2d-fsdp"
  EP_AS_DP = "ep-as-dp"
  SHARD_EXP_ON_FSDP = "shard-exp-on-fsdp"
  EXPERT_ON_FSDP_EP = "expert-on-fsdp-ep"
  FSDP_AS_DP_FOR_ATTN = "fsdp-as-dp-for-attn"
  FSDP_AS_DP_FOR_ATTN_RF = "fsdp-as-dp-for-attn-rf"  # fsdp-as-dp-for-attn with the router weight sharded on fsdp
  TP_AS_EP = "tp-as-ep"  # Tensor axis joins expert parallelism in the routed MoE


M3_SHARDING_PRESET_DEFAULT_ALIASES: frozenset[str] = frozenset({"", "default", "default_sharding"})
M3_SHARDING_PRESET_ALIASES: types.MappingProxyType[str, str] = types.MappingProxyType(
    {
        "ep_as_dp": "ep_as_dp",
        "epasdp": "ep_as_dp",
        "fsdp_x_ep": "fsdp_x_ep",
        "fsdpxep": "fsdp_x_ep",
        "expert_on_fsdp_ep": "fsdp_x_ep",
        "shard_exp_on_fsdp": "fsdp_x_ep",
        "ep_as_cp": "ep_as_cp",
        "epascp": "ep_as_cp",
    }
)


def normalize_m3_sharding_preset(preset: Any) -> str:
  """Normalizes an m3 `sharding_preset` name or enum value for alias lookup."""
  raw = getattr(preset, "value", preset)
  if raw is None:
    return ""
  if not isinstance(raw, str):
    raise TypeError(f"Expected str or None for sharding preset name, got {type(preset).__name__}.")
  return raw.strip().lower().replace("-", "_")


def validate_m3_sharding_preset_name(sharding_preset: Any, *, compound_fsdp_ep: bool = False) -> str:
  """Validates `sharding_preset` and `compound_fsdp_ep` compatibility, returning the normalized preset key."""
  key = normalize_m3_sharding_preset(sharding_preset)
  if key not in M3_SHARDING_PRESET_DEFAULT_ALIASES and key not in M3_SHARDING_PRESET_ALIASES:
    raise ValueError(f"Unknown m3 sharding preset {sharding_preset!r}.")
  if compound_fsdp_ep and key in ("default", "default_sharding"):
    raise ValueError(
        "compound_fsdp_ep=True cannot be combined with sharding_preset='default'; "
        "use sharding_preset='' or 'ep_as_dp' / 'fsdp_x_ep'."
    )
  return key
