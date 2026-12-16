# Copyright 2023–2026 Google LLC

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

"""Pydantic-based configuration system for MaxText, organized into modular classes."""

# pylint: disable=too-many-lines

import copy
import datetime
from enum import Enum
from jinja2 import Environment, TemplateSyntaxError
import logging
import math
from math import prod
import os
import pkgutil
from tempfile import gettempdir
import yaml
from typing import Any, Literal, NewType, Optional

import jax
from maxtext.common.common_types import (
    AttentionType,
    AudioDecoderBlockType,
    CustomRule,
    DEEPSEEK_V3_ROUTING_MODEL_PREFIXES,
    DecoderBlockType,
    M3_SHARDING_PRESET_DEFAULT_ALIASES,
    validate_m3_sharding_preset_name,
    FP8_QUANTIZATIONS_WITHOUT_GRADIENT_ACCUMULATION,
    ReorderStrategy,
    ShardMode,
    VisionEncoderBlockType,
    is_fp8_dtype,
    is_module_unquantized,
    is_quantized_weight_dtype,
    moe_qwag_flag,
)
from maxtext.utils import gcs_utils
from maxtext.utils import index_share_utils
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils import sparsity_utils
from maxtext.utils import elastic_utils
from maxtext.utils.globals import HF_IDS, MAXTEXT_ASSETS_ROOT
from maxtext.utils import accelerator_to_spec_map
from maxtext.configs.components import (
    AdamW,
    AOT,
    DatasetType,
    DType,
    LearningRateScheduleType,
    MatmulPrecision,
    OrbaxStorage,
    PathStr,
    ProfilerType,
    Profiling,
    QuantizationType,
    RematPolicy,
    WsdDecayStyle,
)
from pydantic.config import ConfigDict
from pydantic.fields import Field
from pydantic.functional_validators import field_validator, model_validator
from pydantic.main import BaseModel
from pydantic.types import NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt


logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------
# Reusable Enums and Type Aliases
# ----------------------------------------------------------------------------

AxisNames = NewType("AxisNames", str)


# The OCP MX recipes that run through jax.nn.scaled_dot_general.
JAX_MX_QUANTIZATIONS = (QuantizationType.JAX_MXFP8.value, QuantizationType.JAX_MXFP4.value)


class TEGroupedGemmQuantizationType(str, Enum):
  """Supported quantization schemes for TE grouped GEMM in MoE layers."""

  EMPTY = ""
  TE_NO_QUANT = "te_no_quant"  # Default precision, e.g. BF16, without quantization
  TE_MXFP8 = "te_mxfp8"


class MoEQuantDtype(str, Enum):
  """Quantized storage dtype of the routed-MoE expert weights (`wi_0` / `wi_1` / fused `wi`, `wo`)."""

  BF16 = "bf16"  # High precision, no MoE-specific quantization: the experts follow `weight_dtype` / `quantization`.
  FP8 = "fp8"  # float8_e4m3fn with a per-channel scale.
  FP4 = "fp4"  # float4_e2m1fn with a per-channel or `moe_weight_block_size` K-block scale.


def _moe_quant_dtype_or_bf16(value: Any) -> Any:
  """Maps an unset MoE quant dtype (None, as pyconfig parses "none", or "") to MoEQuantDtype.BF16."""
  return MoEQuantDtype.BF16 if value is None or value == "" else value


class TeCommGemmOverlapPolicy(str, Enum):
  """Transformer Engine collective GEMM overlap scope."""

  DISABLED = "disabled"
  MLP = "mlp"
  FULL = "full"


class KvQuantAxis(str, Enum):
  """Axes to quantize over for the Key-Value cache."""

  NONE = ""
  DKV = "dkv"
  HEADS_AND_DKV = "heads_and_dkv"


class SplashQuantMode(str, Enum):
  """Supported quantization strategies for Tokamax Splash Attention."""

  UNQUANTIZED = "unquantized"
  CAST = "cast"
  PER_TENSOR = "per_tensor"
  PER_AXIS = "per_axis"


_SA_QUANT_OVERRIDE_ATTRS = (
    "sa_fwd_qk_quant_mode",
    "sa_fwd_pv_quant_mode",
    "sa_bwd_dp_quant_mode",
    "sa_bwd_dv_quant_mode",
    "sa_bwd_dq_quant_mode",
    "sa_bwd_dk_quant_mode",
)


class RematLocation(str, Enum):
  """Specifies where to store activations for rematerialization."""

  REMAT = "remat"
  DEVICE = "device"
  OFFLOAD = "offload"


class OptimizerType(str, Enum):
  """Supported optimizer algorithms."""

  ADAMW = "adamw"
  ADAM_PAX = "adam_pax"
  ADAM_PAX_LOW_MEMORY = "adam_pax_low_memory"
  SGD = "sgd"
  MUON = "muon"


class RopeType(str, Enum):
  """Supported Rotary Positional Embedding (RoPE) implementations."""

  DEFAULT = "default"
  LLAMA3_1 = "llama3.1"
  YARN = "yarn"


class TokenizerType(str, Enum):
  """Supported tokenizer libraries."""

  SENTENCEPIECE = "sentencepiece"
  HUGGINGFACE = "huggingface"
  TIKTOKEN = "tiktoken"


class SamplingStrategy(str, Enum):
  """Supported decoding and sampling strategies."""

  GREEDY = "greedy"
  WEIGHTED = "weighted"
  NUCLEUS = "nucleus"
  TOPK = "topk"
  COMPOSITE = "composite"


class ElasticGlobalBatchSizeMode(str, Enum):
  """Global batch size strategies across elastic slice resizes."""

  SCALED = "scaled"
  CONSTANT_PADDED = "constant_padded"
  CONSTANT_GRAD_ACCUM = "constant_grad_accum"


# ----------------------------------------------------------------------------
# Pydantic models for configuration
# ----------------------------------------------------------------------------

ModelName = Literal[
    "default",
    "llama2-7b",
    "llama2-13b",
    "llama2-70b",
    "llama3-8b",
    "llama3.1-8b-Instruct",
    "llama3-70b",
    "llama3.1-70b-Instruct",
    "llama3.1-8b",
    "llama3.1-70b",
    "llama3.1-405b",
    "llama3.3-70b",
    "mistral-7b",
    "mixtral-8x7b",
    "mixtral-8x22b",
    "deepseek2-16b",
    "deepseek2-236b",
    "deepseek3-671b",
    "deepseek3-671b-2dfsdp",
    "deepseek3-671b-batchsplit",
    "deepseek3-671b-lineage",
    "deepseek3-test",
    "deepseek3-tiny",
    "deepseek3.2-671b",
    "deepseek4-tiny",
    "deepseek4-284b",
    "deepseek4-1600b",
    "deepseek4.1-flash",
    "deepseek4.1-flash-mini",
    "deepseek-custom",
    "glm5.1-744b",
    "glm5.2-744b",
    "kimi-k2-1t",
    "kimi-k3",
    "gemma-7b",
    "gemma-2b",
    "gemma2-2b",
    "gemma2-9b",
    "gemma2-27b",
    "gemma3-4b",
    "gemma3-12b",
    "gemma3-27b",
    "gemma4-12b",
    "gemma4-26b",
    "gemma4-31b",
    "gemma4-e2b",
    "gemma4-e4b",
    "maxtext-omni-gemma3-qwen3",
    "qwen2.5-1.5b",
    "qwen2.5-7b",
    "qwen2.5-14b",
    "qwen3-0.6b",
    "qwen3-1.7b",
    "qwen3-1.7b-base",
    "qwen3-4b",
    "qwen3-4b-base",
    "qwen3-4b-thinking-2507",
    "qwen3-8b",
    "qwen3-8b-base",
    "qwen3-14b",
    "qwen3-14b-base",
    "qwen3-32b",
    "qwen3-235b-a22b",
    "qwen3-30b-a3b",
    "qwen3-30b-a3b-base",
    "qwen3-480b-a35b",
    "qwen3-vl-2b",
    "qwen3-vl-4b",
    "qwen3-vl-30b-a3b",
    "weaver-mini",
    "weaver-max",
    "weaver-mini-diffuser",
    "qwen3-next-80b-a3b",
    "qwen3.8-flash-next",
    "qwen3.8-flash-next-mini",
    "qwen4-35b-a3b",
    "qwen3-omni-30b-a3b",
    "qwen3-custom-30b-a3b",
    "qwen3.5-9b",
    "qwen3.5-35b-a3b",
    "qwen3.5-35b-a3b-fp8",
    "qwen3.5-35b-fp8",
    "qwen3.5-397b-a17b",
    "qwen3.5-397b-a17b-fp8",
    "qwen3.8-2.4t-a95b",
    "gpt3-175b",
    "gpt3-22b",
    "gpt3-6b",
    "gpt3-52k",
    "gpt-oss-20b",
    "gpt-oss-120b",
    "llama4-17b-16e",
    "llama4-17b-128e",
    "olmo3-7b",
    "olmo3-7b-pt",
    "olmo3-32b",
    "envy-test",
    "envy-switch-base",
    "envy-switch-large",
    "envy-switch-xxl",
    "glm5.3-flash",
    "granite-3.0-1b-a400m",
    "ming-3.0-audio-tiny",
    "ming-3.0-audio-tiny-talker",
    "hy4-preview",
    "muse-spark-816b-a42b",
    "muir-1.3b",
]


class RunInfo(BaseModel):
  """Configuration for the overall run, model identity, and logging."""

  base_config: None | str = Field(
      None,
      description="Base config to inherit from. This is a meta-field and is consumed by the config loading system.",
  )
  run_name: str = Field(
      "",
      description="The name of the run. Checkpoints will be stored under this name.",
  )
  model_name: ModelName = Field("default", description="The name of the model configuration to use.")
  use_m3_model: bool = Field(False, description="Use the m3 backend for a registered model.")
  override_model_config: bool = Field(False, description="If True, allows overriding model parameters via CLI.")
  override_logical_axis_rules: bool = Field(
      False,
      description="If True, logical_axis_rules will be overridden instead of merged.",
  )
  log_config: bool = Field(
      True,
      description="If True, prints the final configuration after initialization.",
  )
  debug_sharding: bool = Field(False, description="If True, print model weight sharding details.")
  base_output_directory: PathStr = Field("", description="Base directory for all outputs, typically a GCS path.")
  enable_mllog: bool = Field(False, description="If True, enables MLPerf logging (mllog).")
  mllog_file: None | PathStr = Field(
      "",
      description="Optional filename or path for mllog export in base_output_directory "
      "(defaults to 'mllog_<data_shuffle_seed>.log').",
  )
  sharding_strategy: None | Literal["experimental"] = Field(
      None,
      description="Experimental sharding strategy used for some inference configs.",
  )


class Checkpointing(BaseModel):
  """Core configuration for checkpointing and run restoration."""

  convert_checkpoint_if_possible: bool = Field(
      False,
      description="Whether to convert checkpoint on the fly if not provided via\
        load_parameters_path or base_output_directory",
  )
  load_parameters_path: PathStr = Field("", description="Loads only model parameters from a specific checkpoint path.")
  load_scanned_parameters_path: PathStr = Field(
      "",
      description=(
          "Scanned Orbax checkpoint step or param item directory loaded by MaxTextForCausalLM.load_weights "
          "(vLLM adapter) into an unscanned serving model. Mutually exclusive with load_parameters_path and "
          "load_full_state_path."
      ),
  )
  lora_input_adapters_path: PathStr = Field("", description="Input GCS path for LoRA adapters.")
  hf_lora_adapter_path: PathStr = Field(
      "",
      description=(
          "HuggingFace LoRA adapter repo ID (e.g., 'username/adapter-repo') or local "
          "path to directory containing adapter_model.safetensors."
      ),
  )
  load_full_state_path: PathStr = Field("", description="Loads the complete training state from a checkpoint path.")
  enable_checkpointing: bool = Field(True, description="If True, enables saving checkpoints during training.")
  load_checkpoint_only_once: bool = Field(False, description="If True, deep copy the reference model to the actor model.")
  async_checkpointing: bool = Field(True, description="If True, uses an asynchronous checkpointer for performance.")
  async_checkpointing_timeout_secs: PositiveInt | None = Field(
      None,
      description=(
          "Deadline in seconds for the background half of an async checkpoint save (storage writes and"
          " finalization). A save that outlives it fails. None uses Orbax's default (or 3600s when"
          " enable_continuous_checkpointing is True)."
      ),
  )
  checkpoint_period: int = Field(10_000, description="The frequency (in steps) at which to save checkpoints.")
  max_num_checkpoints_to_keep: int | None = Field(None, description="Maximum number of checkpoints to keep.")
  enable_single_replica_ckpt_restoring: bool = Field(
      False, description="One replica reads and broadcasts the checkpoint."
  )
  checkpoint_todelete_subdir: str | None = Field(
      None,
      description="Subdirectory to move checkpoints to before deletion. (Ignored if directory is prefixed with gs://)",
  )
  checkpoint_todelete_full_path: str | None = Field(None, description="Full path to move checkpoints to before deletion.")
  standalone_checkpointer_per_step_interval: float = Field(
      0.0,
      description="Interval in seconds between iterations in standalone checkpointer benchmark loop.",
  )
  standalone_checkpointer_drop_page_cache_before_restore: bool = Field(
      False,
      description=(
          "Whether to execute sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches' before restoring a checkpoint in"
          " standalone_checkpointer loop (use for storage benchmarking only)."
      ),
  )
  standalone_checkpointer_enable_restore_in_loop: bool = Field(
      True,
      description=(
          "In standalone_checkpointer loop, whether to restore checkpoint after saving in each step (defaults to True"
          " for bidirectional storage read/write benchmarking)."
      ),
  )
  standalone_checkpointer_start_from_checkpoint: bool = Field(
      False,
      description=(
          "In standalone_checkpointer, whether to start by attempting to load an existing checkpoint before setting"
          " up training state (for checkpoint restore benchmarking)."
      ),
  )
  force_unroll: bool = Field(
      False,
      description="During param-only checkpoint generation, whether to unroll the loop.",
  )
  checkpoint_is_quantized: bool = Field(
      False,
      description="Set to True if reading from a saved AQT quantized checkpoint.",
  )
  save_quantized_params_path: PathStr = Field("", description="Path to save params quantized on the fly.")
  # TODO: b/529622681 - Remove deprecated settings.
  enable_orbax_v1: bool = Field(
      False, description="DEPRECATED: Orbax v1 is always used for checkpointing; this flag is ignored."
  )
  checkpoint_conversion_fn: None | str = Field(None, description="Function for processing loaded checkpoint dict.")
  source_checkpoint_layout: Literal["orbax", "safetensors", "safetensors_dynamic"] = Field(
      "orbax", description="The layout of the source checkpoint to load."
  )
  safetensors_dynamic_streaming: bool = Field(
      False,
      description=(
          "Experimental. With source_checkpoint_layout='safetensors_dynamic', stream the HF checkpoint a few"
          " decoder layers at a time instead of reading all of it into HBM before converting."
      ),
  )
  save_checkpoint_on_start: bool = Field(True, description="If True, saves an initial checkpoint upon training start.")
  save_checkpoint_on_completion: bool = Field(
      True, description="If True, saves a final checkpoint upon training completion."
  )
  enable_continuous_checkpointing: bool = Field(False, description="If True, enables continuous checkpointing.")
  colocated_python_checkpointing: bool = Field(
      False,
      description="If True, enables checkpointing from remote TPU VMs instead of head node on pathways.",
  )
  enable_autocheckpoint: bool = Field(
      False,
      description="If True, enables autocheckpoint or preemption induced checkpointing.",
  )


class EmergencyCheckpointing(BaseModel):
  """Configuration for emergency (local) checkpointing."""

  enable_multi_tier_checkpointing: bool = Field(
      False, description="Enables multi-tier checkpointing (local and persistent)."
  )
  local_checkpoint_directory: PathStr = Field("", description="Local directory for emergency checkpoints.")
  local_checkpoint_period: NonNegativeInt = Field(0, description="Frequency (in steps) for local emergency checkpoints.")
  multi_tier_checkpointing_backup_interval_minutes: PositiveInt | None = Field(
      None,
      description="Interval in minutes to back up local checkpoints to persistent storage.",
  )
  multi_tier_checkpointing_backup_interval_steps: PositiveInt | None = Field(
      None,
      description="Interval in steps to back up local checkpoints to persistent storage.",
  )
  mtc_data_parallelism: int = Field(
      0,
      description="Number of identical pipelines in the job for multi-tier checkpointing. 0 defaults to num_slices.",
  )
  enable_emergency_checkpoint: bool = Field(
      False,
      description="Legacy flag for enabling emergency checkpointing. Prefer `enable_multi_tier_checkpointing`.",
  )
  use_replicator_service: bool = Field(
      False,
      description="Whether to use emergency checkpointing with the replicator service.",
  )
  replicator_backup_interval_minutes: NonNegativeInt = Field(
      0, description="Interval in minutes to back up local checkpoints."
  )


class DataTypes(BaseModel):
  """Configuration for data types and precision."""

  dtype: DType = Field(DType.BFLOAT16, description="The data type for activations.")
  grad_dtype: DType = Field(DType.FLOAT32, description="The data type for gradients.")
  cast_grads_after_all_reduce: bool = Field(
      # NOMUTANTS: Default is False; overridden by base.yml and tested in OSS unit tests.
      False,
      description=(
          "MaxTextTrainingEngine only. Gradients that its forward/backward pass sums across devices by an all-reduce "
          "alone (parameters sharded over none of the axes a batch is split over, such as norm scales) leave that pass "
          "in the parameters' dtype and are cast to grad_dtype when they join the running sum, after the all-reduce."
      ),
  )
  weight_dtype: DType = Field(DType.FLOAT32, description="The data type for model weights.")
  matmul_precision: MatmulPrecision = Field(
      MatmulPrecision.DEFAULT,
      description="Precision level for matrix multiplications.",
  )
  gate_matmul_precision: Literal[""] | MatmulPrecision = Field(
      "",
      description="Precision level for MoE router gate matrix multiplications; empty follows matmul_precision.",
  )
  activations_in_float32: bool = Field(
      False,
      description="If True, sets activations to float32 before the nonlinearity.",
  )
  dtype_mm: str = Field("float32", description="Data type for multimodal model's vision encoder")


class Quantization(BaseModel):
  """Configuration for model quantization."""

  quantization: None | QuantizationType = Field(
      QuantizationType.NONE,
      description="Activates quantization for transformer layers.",
  )
  jax_mx_gradient_mode: Literal["", "mxfp8", "mxfp4"] = Field(
      "",
      description="Gradient format for jax_mxfp8 / jax_mxfp4: '' (same as the operands), 'mxfp8' or 'mxfp4'.",
  )
  unquantized_modules: list[str] = Field(
      default_factory=list,
      description=(
          "List of submodule names or name patterns to keep unquantized even when weight_dtype is FP8. "
          "Weights for modules specified here will use `dtype` (e.g. bfloat16). "
          "Accepted names include: 'token_embedder', 'logits_dense', 'gate', 'shared_expert_gate', "
          "'conv1d', 'in_proj_ba', 'norm'."
      ),
  )
  weight_block_size: None | int | list[int] = Field(
      None,
      description=(
          "Block size for block-scaled quantized weights (e.g. 128 for symmetric 128x128 block scaling, "
          "or a list/tuple like [128, 64] for asymmetric block scaling). "
          "None for per-tensor scaling."
      ),
  )
  replicate_quant_scale: bool = Field(
      False,
      description="Replicates quantization scale to avoid inefficient XLA fusion.",
  )
  quant_cfg_path: PathStr = Field("", description="Path to the configuration file for 'intmp' quantization.")
  quantize_kvcache: bool = Field(False, description="If True, quantizes the Key-Value cache.")
  quantize_mtp: bool = Field(
      False,
      description=(
          "If True, quantizes the Multi-Token Prediction (MTP) block. Only supported with"
          " `mtp_num_layers > 0` and `quantization=fp8_full`."
      ),
  )
  quantize_router_proj: bool = Field(
      True,
      description=(
          "If True, quantizes the MoE router (gate) projection matmul when quantization is enabled. Targets the"
          " `GateLogit` module (matching path regex r'.*/gate$'). Default is True for backward compatibility."
          " Applicable when use_qwix_quantization=True and quantization is set; ignored otherwise. Distinct from"
          " `float32_gate_logits`, which sets the gate module's compute dtype (operand casts, bias add, score"
          " function) and does not control quantization."
      ),
  )
  quantize_logits_proj: bool = Field(
      False,
      description=(
          "If True, quantizes the output logits (logits_dense) projection when quantization is enabled."
          " Targets the `logits_dense` module (matching path regex r'decoder/logits_dense.*'). Default is False."
          " Only supported with `quantization=fp8_full`, `logits_via_embedding=False`, and `num_vocab_tiling = 1`."
      ),
  )
  logits_proj_quant_calibration_method: str = Field(
      "",
      description=(
          "Calibration method for the output logits (logits_dense) projection when `quantize_logits_proj=True`."
          " If empty (default), inherits `weight_quantization_calibration_method` and"
          " `act_quantization_calibration_method`. Set to e.g. 'absmax' to force absmax calibration."
      ),
  )
  logits_proj_bwd_quant_calibration_method: str = Field(
      "",
      description=(
          "Backward (gradient) calibration method for the output logits (logits_dense) projection when"
          " `quantize_logits_proj=True`. Applies to both the activation-gradient and weight-gradient arms. If empty"
          " (default), inherits `bwd_quantization_calibration_method` and `drhs_grad_quantization_calibration_method`."
          " Set to e.g. 'absmax' to force absmax calibration."
      ),
  )
  sa_qproj_bwd_bf16: bool = Field(
      False,
      description=(
          "If True, keeps the backward pass in bfloat16 (unquantized) for self-attention query projection matmuls"
          " when `quantization=fp8_full`."
      ),
  )
  kv_quant_axis: KvQuantAxis = Field(KvQuantAxis.HEADS_AND_DKV, description="Axes to quantize over for the KV cache.")
  kv_quant_dtype: Literal["int8", "int4", "fp8"] = Field(
      "int8", description="Data type for KV cache quantization. 'fp8' stores the cache as float8_e4m3fn."
  )
  quantization_local_shard_count: int = Field(
      -1,
      description="AQT int8 only: number of local shards along the contraction axis of weight-gradient matmuls, each"
      " with its own scale. -1 means jax.local_device_count(); 0 leaves the weight-gradient matmul unquantized.",
  )
  qwix_bwd_weight_grad_tile_count: PositiveInt = Field(
      1,
      description="Qwix: split the contraction axis of each weight-gradient matmul into this many tiles, each with"
      " its own quantization scale. 1 disables tiling. Tiles are summed after the matmul, so under FSDP tiling"
      " makes XLA all-reduce the full weight gradient instead of reduce-scattering it. fp8_full ignores it.",
  )
  qwix_multipass_mode: str = Field(
      "",
      description=(
          "`quantization=multipass` only: Qwix multi-pass mode of the forward weight matmuls, e.g. 'three_pass_fp8',"
          " 'four_pass_int4', 'three_pass_fp8_fp4/fp4_fp4/fp4' (see Qwix's `multipass_dot.MultiPassMode`). Empty"
          " leaves the forward matmul unquantized."
      ),
  )
  qwix_dlhs_multipass_mode: str = Field(
      "",
      description=(
          "`quantization=multipass` only: multi-pass mode of the activation-gradient matmul (dX = dY @ W^T)."
          " Empty leaves it unquantized."
      ),
  )
  qwix_drhs_multipass_mode: str = Field(
      "",
      description=(
          "`quantization=multipass` only: multi-pass mode of the weight-gradient matmul (dW = X^T @ dY)."
          " Empty leaves it unquantized."
      ),
  )
  qwix_multipass_tile_size: PositiveInt | None = Field(
      None,
      description=(
          "`quantization=multipass` only: block size along the contraction axis of the forward matmul. None = one scale"
          " per channel."
      ),
  )
  use_qwix_quantization: bool = Field(False, description="Whether to use qwix for quantization.")
  qwix_disable_channelwise_axes: bool = Field(
      False,
      description="fp8_full only: quantize GMM activations and backward cotangents with one per-tensor scale instead"
      " of one scale per token row (Qwix QtRule.disable_channelwise_axes). With a dynamic"
      " bwd_quantization_calibration_method (e.g. absmax), per-row cotangent scales add a per-row rescale of"
      " the weight-gradient cotangent (and fall back to unfused DLHS wi_0/wi_1 scaling/addition when upstream"
      " Tokamax gmm_v2 lacks per-row lhs_scale support); per-tensor scales remove that rescale. Numerics change"
      " (coarser cotangent scaling): gate on a real-data loss comparison.",
  )
  use_manual_quantization: bool = Field(
      False,
      description="Whether to use manual quantization for batch split. Only used if `use_batch_split_schedule=True`.",
  )
  weight_quantization_calibration_method: str = Field(
      "absmax",
      description="Quantization calibration method used for weights.",
  )
  act_quantization_calibration_method: str = Field(
      "absmax",
      description="Quantization calibration method used for activations.",
  )
  fp8_dense_per_channel: bool = Field(
      False,
      description=(
          "quantization=serve_fp8_weight only: serve FP8 DenseGeneral layers with per-output-channel scales. "
          "Layers without weight_block_size get per-channel scales, and the vLLM adapter requantizes block-wise "
          "FP8 checkpoint weights to per-channel after loading, which avoids sub-channel tiling in the FP8 matmul."
      ),
  )
  fp8_kv_fake_quant: bool = Field(
      False,
      description=(
          "Apply FP8 (float8_e4m3fn) straight-through fake quantization to attention K/V in train mode, matching a "
          "rollout FP8 KV cache with unit k/v scales (k_scale = v_scale = 1.0, the vLLM default): K/V are clipped to "
          "+-448 and cast, with no scaling. Not valid for a rollout that uses calibrated KV scales."
      ),
  )
  fp8_dense_fake_quant: bool = Field(
      False,
      description=(
          "Train mode, unquantized (bf16/f32) trainer only: apply native FP8 (float8_e4m3fn) straight-through fake "
          "quantization to non-MoE DenseGeneral layers to align with ServeFp8WeightQuantization on the rollout. "
          "Layers with one contracted axis run the rollout's FP8 matmul; multi-axis contractions (e.g. Attention.out) "
          "fake-quantize only the weight, as the rollout dequantizes them. Routed experts use moe_fake_quant_dtype."
      ),
  )
  bwd_quantization_calibration_method: str = Field(
      "absmax",
      description="Quantization calibration method used for gradients.",
  )
  drhs_grad_quantization_calibration_method: str | None = Field(
      None,
      description=(
          "Calibration for the cotangent in the weight-gradient matmul only (qwix drhs_grad; dW = X^T dY). None "
          "inherits bwd_quantization_calibration_method. With absmax, this arm's per-channel scale reduces over the "
          "token axis and therefore across every data shard, including DCN slices; a fixed range (e.g. 'fixed,0.01') "
          "removes that reduction. The activation-gradient arm (dX = dY W^T) is unaffected."
      ),
  )
  weight_sparsity_n: int | None = Field(
      None,
      description=("The 'N' in N:M sparsity, representing the maximum number of non-zero" " values in each block."),
  )
  weight_sparsity_m: int | None = Field(
      None,
      description=("The 'M' in N:M sparsity, representing the number of values in each" " block."),
  )
  weight_sparsity_update_step: int = Field(10, description="The step size for updating weight sparsity masks.")
  weight_sparsity_start_step: int = Field(
      50,
      description=("The first number of steps before updating the sparsity masks."),
  )
  weight_sparsity_layers: str = Field(
      "",
      description=(
          "Comma-separated, ascending decoder layer indices or inclusive ranges to apply weight-only sparsity to, "
          "e.g. '0-13,24-31'. Empty means all decoder layers. Requires weight_sparsity_n/m, quantization='', "
          "use_qwix_quantization=True, and scan_layers=False."
      ),
  )
  weight_sparsity_mlp_layers: str = Field(
      "",
      description=(
          "Comma-separated, ascending decoder layer indices or inclusive ranges to apply weight sparsity to MLP "
          "modules only (mutually exclusive with weight_sparsity_layers). Requires weight_sparsity_n/m and "
          "scan_layers=False."
      ),
  )
  weight_sparsity_attn_layers: str = Field(
      "",
      description=(
          "Comma-separated, ascending decoder layer indices or inclusive ranges to apply weight sparsity to "
          "self-attention modules only (mutually exclusive with weight_sparsity_layers). Requires weight_sparsity_n/m "
          "and scan_layers=False."
      ),
  )
  weight_sparsity_experts_only: bool = Field(
      False,
      description=(
          "If True, only apply weight-only sparsity to routed MoE expert kernels, not dense matmuls. "
          "Requires weight_sparsity_n/m, quantization='', use_qwix_quantization=True, and num_experts > 1."
      ),
  )
  weight_sparsity_experts_only_layers: str = Field(
      "",
      description=(
          "Comma-separated, ascending decoder layer indices or inclusive ranges to apply weight sparsity to "
          "MoE routed expert kernels only (leaving shared experts and self-attention dense). Can be combined "
          "with disjoint weight_sparsity_layers for hybrid whole-layer + experts-only MoE sparsity. Requires "
          "weight_sparsity_n/m, scan_layers=False, and num_experts > 1."
      ),
  )
  weight_sparsity_fp8_qat: bool = Field(
      False,
      description=(
          "If True, weight-only sparsity training also fake-quantizes every decoder-layer mlp/self_attention "
          "matmul (incl. MoE experts) to W8A8 FP8 E4M3 with a straight-through gradient: weights per output "
          "channel after N:M masking (bf16 scale), activations per token, matching FP8_DYNAMIC inference. "
          "Requires weight_sparsity_n/m, quantization='', and moe_fake_quant_dtype='bf16'."
      ),
  )
  weight_sparsity_fp8_qat_rounding: Literal["emulated", "barrier", "convert"] = Field(
      "convert",
      description=(
          "FP8 E4M3 rounding implementation used by weight_sparsity_fp8_qat: 'convert' (default) casts "
          "directly to float8_e4m3fn and back without a barrier (under jit on TPU, XLA may fold the convert "
          "pair); 'emulated' uses bit-exact float32 emulation via jax.lax.reduce_precision and jnp.round that "
          "XLA can fuse and never folds; 'barrier' wraps the float8_e4m3fn cast in jax.lax.optimization_barrier."
      ),
  )

  @field_validator(
      "weight_sparsity_layers",
      "weight_sparsity_mlp_layers",
      "weight_sparsity_attn_layers",
      "weight_sparsity_experts_only_layers",
      mode="before",
  )
  @classmethod
  def _coerce_weight_sparsity_layers_to_str(cls, v: Any) -> Any:
    """Accepts empty CLI overrides (`weight_sparsity_layers=`) and single int indices (`weight_sparsity_layers=5`)."""
    if v is None:
      return ""
    return str(v) if isinstance(v, int) and not isinstance(v, bool) else v

  te_comm_gemm_overlap: str = Field(
      TeCommGemmOverlapPolicy.DISABLED.value,
      description=(
          "Transformer Engine collective GEMM overlap policy. "
          "'disabled' disables overlap; 'mlp' overlaps MLP up/down projections; "
          "'full' also overlaps attention QKV and output projections."
      ),
  )
  te_fp8_prefetch_dense: bool = Field(
      False,
      description=(
          "With quantization='te_fp8_currentscaling' on an auto-sharded GPU mesh, quantize and all-gather each "
          "TransformerEngine dense kernel once in FP8 and reduce its weight gradient once. Under enable_batch_split, "
          "the two microbatches' attention and shared-expert denses share that FP8 all-gather and reduce-scatter."
      ),
  )


class ModelArchitecture(BaseModel):
  """Core model architecture parameters."""

  decoder_block: DecoderBlockType = Field(
      "llama2",
      description="The style of DecoderBlock to use (e.g., 'llama2', 'gemma').",
  )
  global_parameter_scale: int = Field(1, description="A global scaling factor for model dimensions.")
  base_emb_dim: int = Field(2048, description="Base embedding dimension.")
  base_num_query_heads: int = Field(16, description="Base number of query heads.")
  base_num_kv_heads: int = Field(16, description="Base number of key/value heads.")
  base_mlp_dim: int = Field(7168, description="Base dimension of the MLP layer.")
  dense_init_scale: float = Field(1.0, description="Initialization scale for dense layers")
  base_num_decoder_layers: int = Field(16, description="Base number of decoder layers.")
  head_dim: int = Field(
      128,
      description="Model query and key head dimension.",
  )
  attention_output_dim: int = Field(
      -1,
      description="Override output dimension for attention block if set to a positive value.",
  )
  global_head_dim: int = Field(
      0,
      description="Model query and key head dimension for global attention layers.",
  )
  mlp_activations: list[str] = Field(["silu", "linear"], description="Activation functions in the MLP layer.")
  mlp_activations_limit: float = Field(
      -1.0,
      description="Upper bound to clip the MLP activation values. -1.0 means no clipping.",
  )

  normalization_layer_epsilon: float = Field(1.0e-05, description="Epsilon value for normalization layers.")
  fused_qkv: bool = Field(False, description="If supported, fuse the Q, K, and V projections.")
  attention_bias: bool = Field(
      False,
      description="If True, adds a learnable bias to the query, key, and value projections.",
  )
  fused_mlp: bool = Field(False, description="If supported, fuse the MLP layers.")
  qk_norm_with_scale: bool = Field(
      True,
      description="Whether to apply scale on query and key normalizations (default True).",
  )
  v_norm_with_scale: bool = Field(
      True,
      description="Whether to apply scale on value normalization (default True).",
  )


class MTP(BaseModel):
  """Multi-Token Prediction Configs."""

  mtp_num_layers: NonNegativeInt = Field(0, description="The number of auxiliary prediction layers to use for MTP.")
  mtp_loss_scaling_factor: NonNegativeFloat = Field(
      0.1,
      description="The scaling factor (lambda) for the MTP auxiliary loss.",
  )
  mtp_eval_target_module: NonNegativeInt = Field(
      0,
      description="Specifies which MTP layer is used to calculate metrics.",
  )
  mtp_reuse_input_embedding: bool = Field(
      False,
      description="Reuse the main decoder's token embeddings instead of a second lookup.",
  )
  mtp_norm_main_hidden_state: bool = Field(
      False,
      description=(
          "Apply the decoder's final norm to the main hidden state before passing it to MTP, as in"
          " Megatron-LM where `final_layernorm` precedes the MTP `hnorm`."
      ),
  )


class LogitsAndLoss(BaseModel):
  """Configuration for the final logits computation."""

  logits_via_embedding: bool = Field(False, description="If True, tie the embedding and unembedding matrices.")
  normalize_embedding_logits: bool = Field(
      True,
      description="If logits_via_embedding is true, normalize pre-softmax logits.",
  )
  logits_dot_in_fp32: bool = Field(False, description="Use fp32 for the logits dot product for stability.")
  cast_logits_to_fp32: bool = Field(True, description="Whether to cast the final logits to fp32.")
  ce_bf16_logits_residual: bool = Field(
      False,
      description=(
          "Main training loss (train.py loss_fn): save the logits in the model dtype (config.dtype) plus the fp32 "
          "per-token max / sum-exp for the cross-entropy backward and recompute exp(logits - max) there, instead of "
          "saving the fp32 exp_shifted [batch, length, vocab]. Loss and gradients are bitwise identical. "
          "Lowers peak memory where the loss backward is the peak. "
          "Requires cast_logits_to_fp32=True, logits_dot_in_fp32=False and num_vocab_tiling=1; also applies to MTP "
          "loss when lm_head_fsdp_as_vocab_tp=True, while other losses are unchanged."
      ),
  )
  tie_lm_head_cotangents: bool = Field(
      False,
      description=(
          "Release the LM head's input and weight cotangents together in the backward pass (an optimization "
          "barrier), so the [batch, length, vocab] dlogits is not kept alive until the weight-gradient matmul."
      ),
  )
  lm_head_weight_grad_in_kernel_order: bool | None = Field(
      None,
      description=(
          "Trace the untied LM head's dot inside a jax.sharding.auto_axes region so that XLA folds the "
          "transpose back into the gradient dot and the weight gradient comes out in the kernel's stored "
          "axis order. Recovers the weight-gradient reduce-scatter that shard_mode=explicit otherwise loses, "
          "leaving the stored kernel, its initialization and the arithmetic untouched. No effect under "
          "shard_mode=auto. None means on for an untied model under shard_mode=explicit and off everywhere else."
      ),
  )
  lm_head_fsdp_as_vocab_tp: bool = Field(
      False,
      description=(
          "Shard the untied LM head on its vocab dimension using the FSDP axes (vocab TP over FSDP) instead of "
          "sharding its embed dimension on FSDP, so that the per-step FSDP all-gather of the head kernel and the "
          "reduce-scatter of its gradient move onto the hidden state -- reducing collective traffic when "
          "fsdp*per_device_batch*length < vocab_size (small-batch regimes) -- and the weight gradient needs no "
          "collective at all. The logits come out sharded on vocab across FSDP, so the loss builds its one-hot "
          "targets against a vocab-sharded iota rather than gathering them. Requires an untied head without "
          "vocab tiling, fp8 head weights, or training_objective=block_diffusion, and a vocab size divisible by "
          "the combined tensor and FSDP axes. Defaults to False (opt-in)."
      ),
  )
  final_logits_soft_cap: None | NonNegativeFloat = Field(
      None,
      description="Soft-cap value for the final logits. None or 0.0 means no cap.",
  )
  z_loss_multiplier: float = Field(0.0, description="The multiplier for the z-loss (e.g., 1e-4). 0.0 to disable.")
  num_vocab_tiling: int = Field(
      1,
      description="Enables memory-saving optimization by tiling cross-entropy loss computation. >1 to enable.",
  )
  vocab_tiling_ag_once: bool = Field(
      False,
      description="All gather the output head weight once before the tiled loss so the backward reuses it.",
  )
  use_tokamax_linear_ce: bool = Field(
      False,
      description=(
          "Use Tokamax Pallas fused linear softmax cross-entropy loss in m3 models on TPU when eligible "
          "(TPU gen >= 5, unsharded vocab, z_loss_multiplier=0, num_vocab_tiling=1)."
      ),
  )


class Attention(BaseModel):
  """General configuration for the attention mechanism."""

  attention: str = Field(
      "autoselected",
      description="The attention algorithm to use (dot_product, flash, cudnn_flash_te, vllm_rpa, vllm_batched_rpa, etc).",
  )
  attention_type: Literal["global", "local_sliding", "chunk", "mla", "full", "compressed", "block_diffusion"] = Field(
      "global",
      description=(
          "The variant of attention to use. 'global' is global causal attention; "
          "'full' is non-causal bidirectional full attention (unlike HuggingFace 'full_attention')."
      ),
  )
  share_kv_projections: bool = Field(
      False,
      description="If True, for global attention, Key and Value projections share the same weights.",
  )
  global_num_kv_heads: int = Field(
      0,
      description="If greater than 0, sets the number of KV heads for global attention.",
  )
  hidden_size_per_layer_input: NonNegativeInt = Field(
      0,
      description=(
          "Per-Layer-Embedding (PLE) inner dim used by Gemma 4 small models. "
          "When > 0, each decoder layer adds an extra PLE sub-block at the end."
      ),
  )
  vocab_size_per_layer_input: NonNegativeInt = Field(
      0,
      description=(
          "Vocab size of the per-layer input embedding table used by Gemma 4 small models. "
          "Defaults to 0 (disabled); typically set equal to `vocab_size`."
      ),
  )
  num_kv_shared_layers: NonNegativeInt = Field(
      0,
      description=(
          "Number of trailing decoder layers that reuse K/V from the last non-shared layer "
          "of the same attention type (sliding↔sliding, full↔full). Used by Gemma 4 small."
      ),
  )
  use_double_wide_mlp: bool = Field(
      False,
      description=(
          "When True, KV-shared layers double their MLP intermediate size to compensate for "
          "the missing K/V projections. Used by Gemma 4 small."
      ),
  )
  attention_sink: bool = Field(False, description="If True, enables attention sinks.")
  float32_qk_product: bool = Field(False, description="In dot-product attention, cast query-key product to fp32.")
  float32_logits: bool = Field(
      False,
      description="In dot-product attention, cast logits to fp32 before softmax.",
  )
  sliding_window_size: NonNegativeInt = Field(0, description="The size of the sliding window for local attention.")
  chunk_attn_window_size: NonNegativeInt = Field(0, description="The window size for chunked attention.")
  causal_block_size: PositiveInt = Field(
      32,
      description="The number of token positions in each bidirectional block for block-causal attention.",
  )
  attn_logits_soft_cap: None | NonNegativeFloat = Field(
      None, description="Soft-cap value for attention logits. None means no cap."
  )
  use_post_attn_norm: bool = Field(False, description="Apply LayerNorm after the attention block.")
  use_post_ffw_norm: bool = Field(False, description="Apply LayerNorm after the feed-forward block.")
  use_ragged_attention: bool = Field(False, description="Whether to use ragged attention kernels.")
  ragged_block_size: int = Field(256, description="Block size for ragged attention.")
  enable_padding_causal_mask: bool = Field(True, description="Temporary flag for Transformer Engine padding.")
  use_tokamax_splash: bool = Field(False, description="Whether to use tokamax splash attention.")
  use_jax_splash: bool = Field(False, description="Whether to use jax splash attention.")
  force_q_layout: bool = Field(False, description="Force the Q layout")
  ulysses_pin_row_major_layout: Literal["auto", "always", "never"] = Field(
      "auto",
      description=(
          "Controls row-major XLA layout pinning on Attention inputs/outputs (and their cotangents) under train-mode"
          " Ulysses context parallelism: 'auto' enables it on MoE models (num_experts > 1) so tokens-minor backward"
          " layouts do not propagate into adjacent expert-parallel MoE layers, and skips it on dense models;"
          " 'always' and 'never' force it on or off."
      ),
  )
  use_qk_clip: bool = Field(False, description="Whether to use QK-Clip (MuonClip) for training stability.")
  qk_clip_threshold: float = Field(100.0, description="Threshold for QK-Clip (tau).")
  mla_qk_head_chunk_size: int = Field(
      0,
      ge=0,
      description=(
          "Chunk size over heads dimension for QK attention dot product in mla.  "
          "Default is 0 (no chunking). Reduces memory footprint at the cost of time."
      ),
  )
  csa_qk_head_chunk_size: int = Field(
      0,
      ge=0,
      description=(
          "Chunk size over heads dimension for QK attention dot product in CSA (DeepSeek-V4).  "
          "Default is 0 (no chunking). Reduces memory footprint at the cost of time."
      ),
  )
  query_proj_kernel_gather_once: bool = Field(
      False,
      description=(
          "Training: gather the attention query projection kernel (including Qwen3-Next / Qwen3.5's output gate,"
          " which shares it) once per attention layer in the backward pass instead of twice. The kernel is sharded"
          " on its embed dimension, so the partitioner inserts one all-gather for the remat replay of"
          " q = x @ wq and another for the input gradient dx = dq @ wq^T. With this on, the projection is a custom"
          " VJP (layers/linears.py _dot_general_reusing_gathered_kernel) that gathers the kernel with one explicit"
          " sharding constraint and computes the input gradient from that gathered value, which stays live from the"
          " replay to the input gradient; the kernel gradient is the stock transpose, reduce-scattered as before."
          " Same values in the same order, so the outputs and gradients are the same bits. Requires an unquantized"
          " (quantization='') and unfused (fused_qkv=False) query projection without LoRA (lora.enable_lora=False)"
          " of layers/attentions.py (not attention_type mla or compressed), shard_mode='auto', a kernel sharded on"
          " its embed dimension ('embed_attn' mapped to a mesh axis of size > 1,"
          " ici_context_autoregressive_parallelism=1) and replicated on the others (q_heads and kv on mesh axes of"
          " size 1: no tensor parallelism), and a remat policy that replays the projection in the backward: 'full',"
          " 'save_out_proj', or 'custom' with query_proj='remat'. Under any other policy the projection is saved or"
          " not rematerialized, and the backward already gathers the kernel once."
      ),
  )
  csa_teacher_two_pass: bool = Field(
      False,
      description=(
          "DeepSeek-V4 CSA indexer loss (unchunked teacher): two-pass [b,t,h,w] teacher (per-row logsumexp, then "
          "head-summed probabilities recomputed from the bf16 scores); avoids the 4-D f32 probability tensor and "
          "hoisted 4-D constant broadcasts."
      ),
  )


class MoBa(BaseModel):
  """Configuration for Mixture of Block Attention (MoBA)."""

  moba: bool = Field(False, description="If True, enables Mixture of Block Attention.")
  moba_chunk_size: int = Field(1024, description="The chunk size for MoBA.")
  moba_topk: int = Field(8, description="The number of top-k chunks to select in MoBA.")


class MlaAttention(BaseModel):
  """Configuration for Multi-Layer Attention (MLA)."""

  mla_naive_kvcache: bool = Field(True, description="Whether to use naive kvcache for MLA attention.")
  q_lora_rank: NonNegativeInt = Field(0, description="Query LoRA rank for MLA.")
  kv_lora_rank: NonNegativeInt = Field(512, description="Key/Value LoRA rank for MLA.")
  qk_nope_head_dim: NonNegativeInt = Field(128, description="Dimension for non-RoPE part of QK heads in MLA.")
  qk_rope_head_dim: NonNegativeInt = Field(64, description="Dimension for RoPE part of QK heads in MLA.")
  v_head_dim: NonNegativeInt = Field(128, description="Dimension of V heads in MLA.")
  use_sliced_mla_proj: bool = Field(
      False,
      description=(
          "Whether to slice projection kernel weights before contraction in MLA"
          " instead of running full projection + jnp.split."
      ),
  )
  mla_hybrid_ulysses: bool = Field(
      False,
      description=(
          "MLA-Aware Hybrid Ulysses CP: all-gather compressed [c_kv, k_rope] latents across the context axis, "
          "shard wkv_b/Q/K/V/O across heads on the context axis, and run local full-sequence attention "
          "(compatible with attention_sink, record_max_logits/QK-Clip, and segment_ids)."
      ),
  )
  mla_ulysses_quantize_out_a2a: bool = Field(
      False,
      description=(
          "When mla_hybrid_ulysses and static FP8 calibration are enabled, quantize attention output O (f8e4m3fn) "
          "and backward gradients dO/dQ (f8e5m2) before Hybrid Ulysses head<->seq All-to-All to halve ICI bytes."
      ),
  )
  use_mla_absorbed_mqa: bool = Field(
      False,
      description=(
          "Whether to use Absorbed-Query Latent MQA mode in MLA. Trades higher prefill/training FLOPs "
          "for 57x smaller KV cache footprint and memory bandwidth during autoregressive decode."
      ),
  )


class CompressedAttention(BaseModel):
  """Configuration for Compressed Attention."""

  o_lora_rank: NonNegativeInt = Field(0, description="Output LoRA rank for Compressed Attention.")
  o_groups: NonNegativeInt = Field(0, description="Output groups for Compressed Attention.")
  compress_ratios: list[int] = Field(
      default_factory=list,
      description="Per-layer compression ratios (0, 4, 128, etc).",
  )
  compressed_rope_max_timescale: int = Field(
      160000, description="If positive, used for Compressed Sparse/Heavy Attention."
  )
  use_csa_streamindex_kernel: bool = Field(
      False,
      description="Whether to use Pallas TPU kernel for CSA StreamIndex score computation.",
  )
  use_te_dsa: bool = Field(
      False,
      description=(
          "DeepSeek-V4 training on NVIDIA SM100 GPUs: run the inner math of the compressed attention with the "
          "TransformerEngine DeepSeek-V4 kernels (`transformer_engine.jax.deepseek`, cuDNN-frontend `cudnn.ops.dsa`):"
          " the CSA/HCA compressor pooling, the indexer scores (top-k stays `jax.lax.top_k`) and the attention core of "
          "the CSA (ratio 4), HCA (ratio 128) and sliding-window (ratio 0) layers. Projections, norms, RoPE, the sink "
          "and the output projection stay MaxText. Packed sequences are document-local (compressed blocks start at "
          "each document's first token), unlike the XLA path's row-aligned blocks. The indexer loss is computed in XLA "
          "(see `te_dsa_sparse_kl`) on the selected blocks and requires `indexer_sparse_training=True`. Requires 64 "
          "query heads per call (no tensor/context/sequence parallelism over heads) and `attention='dot_product'`. "
          "Training only; prefill and decode use the XLA path."
      ),
  )
  te_dsa_sparse_kl: bool = Field(
      False,
      description=(
          "With `use_te_dsa`: compute the student side of the sparse indexer KL loss with TransformerEngine "
          "`dsa_indexer_sparse_kl_loss` (native cuDNN backward to the indexer queries, keys and weights, bf16) instead "
          "of XLA; the teacher stays XLA. Requires `indexer_topk=512` and cuDNN-frontend with "
          "`indexer_backward_jax(..., clip_log=...)` (#2893; checked at trace time)."
      ),
  )
  use_csa_vmap_selection_mask: bool = Field(
      False,
      description=(
          "Build the CSA top-k selection mask with a vmapped scatter of the selected block ids instead of "
          "a [batch, seq, k, compressed_len] broadcast-compare. Slower on TPU, where XLA fuses the compare."
      ),
  )


def _resolve_prune_shared_indexers(cfg: Any) -> None:
  """Resolves `prune_shared_indexers` when left unset (`None`)."""
  if cfg.prune_shared_indexers is None:
    cfg.prune_shared_indexers = (not cfg.scan_layers) if cfg.use_index_share else False


def _validate_index_share(cfg: Any) -> None:
  """Validates GLM5 and IndexShare invariants without mutating `cfg`."""
  if cfg.prune_shared_indexers and cfg.scan_layers:
    raise ValueError(
        "`prune_shared_indexers=True` is incompatible with `scan_layers=True` because scanned layers require "
        "identical PyTree structures across all layers. Set `scan_layers=False` to prune Shared-layer indexers "
        "or `prune_shared_indexers=False` (or leave it unset) for scanned execution."
    )

  if cfg.prune_shared_indexers and cfg.stack_prefill_result_cache:
    raise ValueError(
        "`prune_shared_indexers=True` is incompatible with `stack_prefill_result_cache=True` because Shared layers "
        "omit `IndexerKVCache_0` (`IndexerKVCache_0=None`), producing non-uniform per-layer cache PyTrees that cannot "
        "be stacked across layers. Set `prune_shared_indexers=False` (or `stack_prefill_result_cache=False`) when "
        "stacking prefill result caches."
    )

  if (cfg.decoder_block == DecoderBlockType.GLM5 or cfg.use_index_share) and cfg.mhc_expansion_rate > 1:
    raise ValueError(
        f"`mhc_expansion_rate > 1` (got {cfg.mhc_expansion_rate}) is not supported with "
        "`decoder_block='glm5'` or `use_index_share=True`."
    )

  shard_mode_val = getattr(cfg.shard_mode, "value", cfg.shard_mode)
  decoder_block_val = getattr(cfg.decoder_block, "value", cfg.decoder_block)
  if (decoder_block_val == DecoderBlockType.GLM5.value or cfg.use_index_share) and (
      shard_mode_val == ShardMode.EXPLICIT.value
  ):
    raise ValueError("`shard_mode='explicit'` is not supported with `decoder_block='glm5'` or `use_index_share=True`.")

  if cfg.use_fast_index_share_mask and not cfg.use_index_share:
    raise ValueError(
        "`use_fast_index_share_mask=True` requires `use_index_share=True`. "
        "Set `use_fast_index_share_mask=False` when disabling `use_index_share`."
    )

  if cfg.use_index_share:
    if not cfg.use_indexer:
      raise ValueError("`use_index_share=True` requires `use_indexer=True`.")
    if cfg.decoder_block != DecoderBlockType.GLM5:
      decoder_block_val = getattr(cfg.decoder_block, "value", cfg.decoder_block)
      raise ValueError(
          f"`use_index_share=True` requires `decoder_block='{DecoderBlockType.GLM5.value}'`, "
          f"got `decoder_block='{decoder_block_val}'`."
      )
    if cfg.attention_type != AttentionType.MLA.value:
      raise ValueError(
          f"`use_index_share=True` requires `attention_type='{AttentionType.MLA.value}'`, "
          f"got `attention_type='{cfg.attention_type}'`."
      )
    if cfg.indexer_topk <= 0:
      raise ValueError(f"`use_index_share=True` requires `indexer_topk > 0`, got {cfg.indexer_topk}.")
    if cfg.attention in ("vllm_rpa", "vllm_batched_rpa"):
      raise ValueError(f"`use_index_share=True` is not supported with `attention='{cfg.attention}'`.")
    if cfg.ici_pipeline_parallelism > 1 or cfg.dcn_pipeline_parallelism > 1:
      raise ValueError(
          "`use_index_share=True` is not supported with pipeline parallelism "
          f"(`ici_pipeline_parallelism={cfg.ici_pipeline_parallelism}`, "
          f"`dcn_pipeline_parallelism={cfg.dcn_pipeline_parallelism}`), because cross-layer indexer state "
          "is not propagated across pipeline stages."
      )
    if cfg.engram_layers:
      raise ValueError("`use_index_share=True` is not supported with `engram_layers`.")
    if cfg.use_batch_split_schedule:
      raise ValueError("`use_index_share=True` is not supported with `use_batch_split_schedule=True`.")
    index_share_utils.parse_index_share_pattern(cfg.index_share_pattern, cfg.num_decoder_layers)


class DeepSeek41(BaseModel):
  """DeepSeek-V4.1 specific architecture settings (cross-layer KV / indexer sharing, engram, hyper-connections)."""

  ds41_kv_source_layers: list[int] = Field(
      default_factory=list,
      description="Layers that compress their own KV; later layers with the same compress ratio reuse it.",
  )
  ds41_index_source_layers: list[int] = Field(
      default_factory=list,
      description="Layers that run the indexer; the layers after them reuse the selected top-k positions.",
  )
  ds41_candidate_source_layer: int = Field(
      -1, description="Layer whose index scores pre-select candidate blocks for later index sources (-1: off)."
  )
  ds41_candidate_topk_blocks: NonNegativeInt = Field(0, description="Candidate blocks kept per query.")
  ds41_candidate_block_size: NonNegativeInt = Field(0, description="Compressed positions per candidate block.")
  ds41_compressed_rope_yarn: bool = Field(
      False,
      description="Apply YaRN (original_max_position_embeddings, rope_factor, beta_fast/slow) to the RoPE of"
      " compressed layers.",
  )
  ds41_hc_sinkhorn_iters: PositiveInt = Field(20, description="Sinkhorn iterations of the hyper-connection mixes.")
  ds41_hc_eps: float = Field(1e-6, description="Epsilon of the hyper-connection mixes.")
  ds41_activation_quant: bool = Field(
      False,
      description="Reproduce the reference's activation FP8 / FP4 quantize-dequantize round trips (straight-through"
      " gradients); only the non-dropping dense MoE path implements them.",
  )
  ds41_engram_layers: list[int] = Field(default_factory=list, description="Layers with an engram n-gram lookup.")
  ds41_engram_vocab_size: NonNegativeInt = Field(0, description="Base bucket size for the engram hash primes.")
  ds41_engram_max_ngram_size: PositiveInt = Field(1, description="Largest n-gram hashed by the engram.")
  ds41_engram_n_heads: NonNegativeInt = Field(0, description="Engram hash heads per n-gram size.")
  ds41_engram_head_dim: NonNegativeInt = Field(0, description="Engram table row size.")
  ds41_engram_pad_id: int = Field(2, description="Token filling n-gram slots that have no history.")
  ds41_engram_compressed_vocab_size: NonNegativeInt = Field(
      0, description="Expected size of the compressed (normalized) tokenizer vocab (0: unchecked)."
  )
  ds41_vision_downsample_ratio: PositiveInt = Field(
      3, description="Spatial downsample factor of the DeepSeek-V4.1 vision aligner (r x r ViT patches)."
  )
  ds41_vision_grid: list[int] = Field(
      default_factory=lambda: [39, 39],
      description=(
          "Default/synthetic [n_vit_h, n_vit_w] ViT patch grid used when per-image dynamic image_grids "
          "are not supplied (and for nominal static TFLOPs accounting)."
      ),
  )
  ds41_vision_min_pixels: NonNegativeInt = Field(
      544 * 544,
      description=("Minimum target pixel area (544 * 544) for DeepSeek-V4.1 aspect-preserving dynamic image resize."),
  )
  ds41_vision_max_n_token: PositiveInt = Field(
      1024,
      description=(
          "Maximum LLM token span budget (1 + n_llm_h * (n_llm_w + 1) + 1 <= max_n_token) per DeepSeek-V4.1 image."
      ),
  )
  ds41_vision_max_wh_ratio: float | None = Field(
      None,
      description="Optional maximum width-to-height aspect ratio cap for DeepSeek-V4.1 image preprocessing.",
  )
  ds41_dynamic_vision_grid: bool = Field(
      False,
      description=(
          "When True, synthetic data and AOT shape helpers emit max-padded P_max patches with per-image "
          "image_grids and image_masks (Grain/HF pipelines emit dynamic grids automatically)."
      ),
  )
  ds41_image_token_id: int = Field(
      129264,
      description="Placeholder token ID marking DeepSeek-V4.1 image span positions.",
  )
  ds41_routed_bias_vl_update_rate: float = Field(
      0.0,
      description=(
          "Update rate for multimodal MoE gate bias_vl (0.0 freezes bias_vl by default; "
          "< 0 inherits routed_bias_update_rate)."
      ),
  )
  ds41_dspark_num_layers: NonNegativeInt = Field(
      0,
      description=("Number of DeepSeek-V4.1 DSpark speculative draft stages (`mtp.*`; 0 disables DSpark, 3 in release)."),
  )
  ds41_dspark_block_size: NonNegativeInt = Field(
      0,
      description=(
          "Draft token block length for DeepSeek-V4.1 DSpark (0 disables DSpark; 5 in release: 1 seed + 4 noise)."
      ),
  )
  ds41_dspark_noise_token_id: NonNegativeInt = Field(
      0,
      description="Mask/noise token ID filling DeepSeek-V4.1 DSpark draft slots 1..block_size-1 (128799 in release).",
  )
  ds41_dspark_target_layer_ids: list[int] = Field(
      default_factory=list,
      description=(
          "Backbone decoder layer IDs whose post-engram, pre-attention hidden states feed DSpark stage 0 "
          "([37, 38, 39] in release)."
      ),
  )
  ds41_dspark_markov_rank: PositiveInt = Field(
      256,
      description="Low-rank bottleneck dimension of the final DSpark stage Markov head (256 in release).",
  )
  ds41_dspark_n_routed_experts: NonNegativeInt = Field(
      0,
      description=("Number of routed experts per DSpark stage (0 inherits num_experts; 128 in release)."),
  )
  ds41_dspark_num_experts_per_tok: NonNegativeInt = Field(
      0,
      description=(
          "Number of active routed experts per token in DSpark stages (0 inherits num_experts_per_tok; 3 in release)."
      ),
  )


class AttentionIndexer(BaseModel):
  """Configuration for DeepSeek Sparse Attention (DSA): MLA or Compressed Attention with indexer."""

  use_indexer: bool = Field(False, description="Whether to use sparse indexer for MLA or Compressed Attention.")
  indexer_head_dim: NonNegativeInt = Field(128, description="Head dim for indexer query and key.")
  indexer_n_heads: NonNegativeInt = Field(64, description="Number of query heads in indexer.")
  indexer_topk: NonNegativeInt = Field(2048, description="Number of tokens selected by the query token in indexer.")
  indexer_sparse_training: bool = Field(
      False,
      description="Determines the training strategy for the indexer: Dense Warm-up or Sparse Training stage.",
  )
  indexer_rope_interleave: bool = Field(
      False,
      description="Whether to interleave rotary embedding dimensions for the indexer. Defaults to False.",
  )
  indexer_loss_scaling_factor: float = Field(0.0, description="Multiplier for the indexer KL divergence loss.")
  indexer_use_approx_top_k: bool = Field(
      False, description="Whether to use approximate top-k selection for the indexer on TPU."
  )
  indexer_approx_top_k_recall: float = Field(0.95, description="Recall target for approximate top-k selection.")
  indexer_mask_exact_topk: bool = Field(
      True,
      description=(
          "When True, enforces that exactly k elements are unmasked by the indexer under boundary ties"
          " (using compare-and-cumsum when `indexer_cutoff_threshold` is rematted, or `scatter_topk_mask`"
          " on saved `int32[batch, seq_len, indexer_topk]` indices when `remat_policy='custom'` saves or"
          " offloads `indexer_cutoff_threshold`, which has higher TPU latency than compare-and-cumsum or"
          " raw thresholding). When False, uses raw thresholding (saving scalar `[batch, seq_len]` cutoffs)"
          " which is faster on TPU but may unmask > k elements during ties."
      ),
  )
  use_index_share: bool = Field(
      False,
      description=(
          "Whether to enable cross-layer index cache sharing (GLM-5.2 IndexShare). Note: with "
          "`indexer_loss_scaling_factor > 0`, the scanned training path carries the donor's f32 "
          "`[B, S, kv_len]` indexer score across layers and retains it per layer for the backward pass."
      ),
  )
  index_share_pattern: str = Field(
      "FSSS",
      description=(
          "Cross-layer pattern string of Full ('F') and Shared ('S') layers for IndexShare "
          "(e.g. 'FSSS', 'F,S,S,S', 'FFFSSSFSSS...'). The pattern is tiled, so its length must "
          "divide `num_decoder_layers`; a topology with a non-repeating prefix must be written out "
          "in full, e.g. GLM-5.2's 78-character `'FF' + 19 * 'FSSS'` (or `'FFF' + 18 * 'SSSF' + 'SSS'`)."
      ),
  )
  prune_shared_indexers: None | bool = Field(
      None,
      description=(
          "Whether to prune indexer parameters on Shared (S) layers when use_index_share is enabled. "
          "If None, resolves to (not scan_layers) when use_index_share=True, otherwise False."
      ),
  )
  use_fast_index_share_mask: bool = Field(
      False,
      description=(
          "Whether to reconstruct IndexShare sparse masks via a K-minor 2D base-128 radix MXU contraction "
          "instead of `scatter_topk_mask` (`jax.lax.scatter` with `GatherScatterMode.CLIP`), bit-exact on "
          "valid `[0, kv_len)` top-k indices. Merges device-local `(local_batch, local_q_len)` queries for "
          "chunking within an 8 MiB TPU VMEM budget while keeping sharded axes factored. Requires "
          "`use_index_share=True`. Falls back to `scatter_topk_mask` when a single query exceeds 8 MiB, "
          "when active sharding cannot be evenly factored without a local dim > 1, or when `hardware != 'tpu'`."
      ),
  )


class Llama4Attention(BaseModel):
  """Configuration specific to Llama4-style models."""

  use_qk_norm: bool = Field(
      False,
      description="Whether to apply L2 normalization to Query/Key vectors after RoPE.",
  )
  temperature_tuning: bool = Field(
      False,
      description="Dynamically scale attention temperature based on sequence length.",
  )


class SplashAttention(BaseModel):
  """Tunable block sizes for Splash Attention kernels."""

  sa_block_q: int = Field(512, description="Block size for Q in splash attention.")
  sa_block_kv: int = Field(512, description="Block size for KV in splash attention.")
  sa_block_kv_compute: int = Field(512, description="Block size for KV compute in splash attention.")
  eval_sa_block_q: int = Field(512, description="Block size for Q in splash attention during evaluation.")
  eval_sa_block_kv: int = Field(512, description="Block size for KV in splash attention during evaluation.")
  eval_sa_block_kv_compute: int = Field(
      512, description="Block size for KV compute in splash attention during evaluation."
  )
  sa_block_q_dkv: int = Field(512, description="Block size for Q_dkv in splash attention.")
  sa_block_kv_dkv: int = Field(512, description="Block size for KV_dkv in splash attention.")
  sa_block_kv_dkv_compute: int = Field(512, description="Block size for KV_dkv compute in splash attention.")
  sa_block_q_dq: int = Field(512, description="Block size for Q_dq in splash attention.")
  sa_block_kv_dq: int = Field(512, description="Block size for KV_dq in splash attention.")
  sa_use_fused_bwd_kernel: bool = Field(False, description="Use fused backward kernel in splash attention.")
  sa_bwd_dkv_megacore: bool = Field(
      False,
      description="Megacore-parallel kv-head groups in the static dkv grid. Needs >1 KV head; useful at local batch 1.",
  )
  sa_gqa_head_stacking: bool = Field(
      False,
      description="Fold pairs of head_dim=64 GQA query heads along sequence in m3 Splash attention.",
  )
  sa_q_layout: str = Field("HEAD_DIM_MINOR", description="Layout for Q in splash attention.")
  sa_k_layout: str = Field("HEAD_DIM_MINOR", description="Layout for K in splash attention.")
  sa_v_layout: str = Field("HEAD_DIM_MINOR", description="Layout for V in splash attention.")
  eval_sa_q_layout: str = Field("HEAD_DIM_MINOR", description="Layout for Q in splash attention during evaluation.")
  eval_sa_k_layout: str = Field("HEAD_DIM_MINOR", description="Layout for K in splash attention during evaluation.")
  eval_sa_v_layout: str = Field("HEAD_DIM_MINOR", description="Layout for V in splash attention during evaluation.")
  use_splash_scheduler: bool = Field(False, description="Use experimental splash attention scheduler.")
  ring_scan_unroll: NonNegativeInt = Field(
      1,
      description=(
          "Unroll factor for the Tokamax ring attention scan. 0 fully unrolls; values at or above the ring size are "
          "equivalent to full unrolling. Program size and compile time grow with the factor."
      ),
  )
  sa_fuse_reciprocal: bool = Field(True, description="Maps to fuse_reciprocal in SplashConfig.")
  sa_use_base2_exp: bool = Field(True, description="Maps to use_base2_exp in SplashConfig.")
  sa_qk_diag_skip: bool = Field(False, description="Maps to qk_diag_skip in SplashConfig.")
  sa_sv_diag_skip: bool = Field(False, description="Maps to sv_diag_skip in SplashConfig.")
  sa_qk_diag_grid: int = Field(2, description="Maps to qk_diag_grid in SplashConfig.")
  sa_num_stacked_q_heads: int = Field(
      1,
      description="Tokamax Splash forward only (maps to SplashConfig.num_stacked_q_heads): process this many query"
      " heads of the same KV group per grid step, so each K/V block is loaded once for the group and the QK/PV"
      " matmuls run with num_stacked_q_heads * block_q rows. Must divide num_query_heads // num_kv_heads."
      " Numerics-neutral (per-head math is unchanged); costs VMEM like a proportionally larger block_q.",
  )
  sa_dq_transposed: bool = Field(
      False,
      description="Tokamax Splash fused backward: accumulate dq^T = k^T * ds when k_layout=SEQ_MINOR.",
  )
  sa_bwd_fp8_ds: bool = Field(
      False,
      description="Tokamax Splash fused backward: quantize ds per-tile to float8_e4m3fn with power-of-2 scale so dk"
      " and dq run on FP8 MXU.",
  )
  sa_bwd_fp8_dov: bool = Field(
      False,
      description="Tokamax Splash fused backward: quantize do and p to float8_e4m3fn with power-of-2 scales so dv"
      " runs on FP8 MXU.",
  )
  sa_fwd_pv_fp8: bool = Field(
      False,
      description="Tokamax Splash forward: quantize s per-row and v per-tile to float8_e4m3fn with power-of-2 scales"
      " so s @ v runs on FP8 MXU.",
  )
  sa_compact_residuals: bool = Field(
      False,
      description="Tokamax Splash forward: write logsumexp directly in compact (num_q_heads, 8, q_seq_len) layout and"
      " skip dead max_logits.",
  )
  sa_bwd_vmem_dkv_gqa: bool = Field(
      False,
      description="Tokamax Splash backward: accumulate full-KV dk/dv in VMEM across q_heads_per_kv_head on dynamic"
      " grid when kv_steps <= 2.",
  )
  sa_context_split_device_heads: int = Field(
      0,
      description="Number of Splash Attention query heads kept on device HBM (`context_device`, plus logsumexp) while"
      " remaining heads are offloaded to pinned host (`context_offload`) under `remat_policy=custom`.",
  )
  sa_context_offload_fp8: bool = Field(
      False,
      description="Quantize offloaded Splash `out[dh:]` per 128-dim row to float8_e4m3fn + bf16 scale on device."
      " Not storage-only: the attention output itself becomes the dequantized value (so forward and backward see"
      " the same tensor), i.e. `out[dh:]` reaches the next layer fp8-rounded, in training and in eval.",
  )
  sa_context_device_fp8: bool = Field(
      False,
      description="Quantize the device-resident Splash `out[:dh]` (`context_device`) per 128-dim row to float8_e4m3fn"
      " + bf16 scale, halving its HBM footprint (same scheme as `sa_context_offload_fp8`, including the fp8-rounded"
      " attention output). With `sa_context_split_device_heads=0` there is no `out[:dh]`: if `sa_context_offload_fp8`"
      " is off, every head is quantized and kept on device as `context_device` (the `context` remat setting is not"
      " used); if it is on, every head is offloaded and this flag has no effect.",
  )
  sa_diag_band_skip: bool = Field(
      False,
      description="Tokamax Splash fused backward only (maps to SplashConfig.diag_band_skip): with sa_qk_diag_skip,"
      " run the dkv kernel's causal diagonal block as sa_qk_diag_grid kv row-bands, each over only the queries"
      " it attends to, so the softmax and dv/dp/dk/dq work also skip the strictly-above-diagonal tiles."
      " Bit-exact. Requires dq_reduction_steps=1 (dq accumulated in VMEM) and square dkv blocks; otherwise the"
      " kernel silently uses the stock path.",
  )
  # If None, each local_sa_* flag inherits from the corresponding sa_* flag.
  local_sa_block_q: int | None = Field(None, description="Block size for Q in local splash attention.")
  local_sa_block_kv: int | None = Field(None, description="Block size for KV in local splash attention.")
  local_sa_block_kv_compute: int | None = Field(None, description="Block size for KV compute in local splash attention.")
  eval_local_sa_block_q: int | None = Field(
      None, description="Block size for Q in local splash attention during evaluation."
  )
  eval_local_sa_block_kv: int | None = Field(
      None, description="Block size for KV in local splash attention during evaluation."
  )
  eval_local_sa_block_kv_compute: int | None = Field(
      None, description="Block size for KV compute in local splash attention during evaluation."
  )
  local_sa_block_q_dkv: int | None = Field(None, description="Block size for Q_dkv in local splash attention.")
  local_sa_block_kv_dkv: int | None = Field(None, description="Block size for KV_dkv in local splash attention.")
  local_sa_block_kv_dkv_compute: int | None = Field(
      None, description="Block size for KV_dkv compute in local splash attention."
  )
  local_sa_block_q_dq: int | None = Field(None, description="Block size for Q_dq in local splash attention.")
  local_sa_block_kv_dq: int | None = Field(None, description="Block size for KV_dq in local splash attention.")
  local_sa_use_fused_bwd_kernel: bool | None = Field(
      None, description="Use fused backward kernel in local splash attention."
  )
  local_sa_q_layout: str | None = Field(None, description="Layout for Q in local splash attention.")
  local_sa_k_layout: str | None = Field(None, description="Layout for K in local splash attention.")
  local_sa_v_layout: str | None = Field(None, description="Layout for V in local splash attention.")
  eval_local_sa_q_layout: str | None = Field(
      None, description="Layout for Q in local splash attention during evaluation."
  )
  eval_local_sa_k_layout: str | None = Field(
      None, description="Layout for K in local splash attention during evaluation."
  )
  eval_local_sa_v_layout: str | None = Field(
      None, description="Layout for V in local splash attention during evaluation."
  )
  local_use_splash_scheduler: bool | None = Field(None, description="Use experimental local splash attention scheduler.")
  local_sa_fuse_reciprocal: bool | None = Field(None, description="Maps to local fuse_reciprocal in SplashConfig.")
  local_sa_use_base2_exp: bool | None = Field(None, description="Maps to local use_base2_exp in SplashConfig.")
  sa_dkv_reuse_scaled_q: bool = Field(
      False,
      description=(
          "Experimental flag (maps to SplashConfig.dkv_reuse_scaled_q). With sa_use_base2_exp=True, the"
          " fused dkv backward kernel normally keeps two copies of q live (LOG2E-scaled q for logits and"
          " unscaled q for dK). When True, dkv reuses the LOG2E-scaled q for the dK matmul and divides dK"
          " by LOG2E, keeping only one live q copy. Subsumed by sa_q_prescaled_log2e / sa_fwd_qk_quant_mode."
      ),
  )
  sa_q_prescaled_log2e: bool = Field(
      False,
      description=(
          "Experimental flag (maps to SplashConfig.q_prescaled_log2e). With sa_use_base2_exp=True, prescales unquantized"
          " query by LOG2E in float32 in AttentionOp so the kernel skips internal q scaling and divides dq and dk by"
          " LOG2E. Incompatible with quantized sa_fwd_qk_quant_mode / sa_quant_mode, where apply_quantization"
          " handles LOG2E scaling."
      ),
  )
  sa_ignore_segment_ids: bool = Field(
      False,
      description=(
          "Do not pass decoder segment ids to splash attention, which skips the"
          " per-block segment mask. Only valid when every row is a single"
          " segment: dataset_type='c4_mlperf' with stream chunking for both"
          " train and eval, or dataset_type='synthetic' without packed"
          " segments (max_segments_per_seq < 2). Requires attention='flash' and"
          " attention_type in ('global', 'mla', 'local_sliding', 'chunk')."
      ),
  )
  use_max_logit_estimate: int = Field(
      -1,
      description="-1 means no estimate, any > 0 value will be used as max logit estimate",
  )
  cost_estimate_flops_fwd: int = Field(
      -1,
      description="-1 means using splash default cost estimation, any >= 0 value will be used as cost estimation for splash "
      "to overlap for communication (forward)",
  )
  cost_estimate_flops_bwd: int = Field(
      -1,
      description="-1 means using splash default cost estimation, any >= 0 value will be used as cost estimation for splash "
      "to overlap for communication (backward)",
  )
  dq_reduction_steps: int = Field(
      0,
      description="the number of reduction steps. For now, only 3 or all the kv steps are supported.",
  )
  sa_dq_accum_float32: bool = Field(
      False,
      description=(
          "Maps to Tokamax SplashConfig.dq_accum_float32. Accumulate Splash Attention HBM dQ reduction buffers in"
          " float32 across all reduction paths (dq_reduction_steps 1, 3, and None) before casting once back to query"
          " dtype. Requires use_tokamax_splash=True and attention='flash'."
      ),
  )
  sa_quant_mode: SplashQuantMode = Field(
      SplashQuantMode.UNQUANTIZED,
      description="Default Splash Attention quantization strategy (unquantized, cast, per_tensor, per_axis).",
  )
  sa_fwd_qk_quant_mode: Literal[""] | SplashQuantMode = Field(
      "",
      description="Optional per-matmul override for S = Q @ K^T (and bwd QK^T remat); empty inherits sa_quant_mode.",
  )
  sa_fwd_pv_quant_mode: Literal[""] | SplashQuantMode = Field(
      "",
      description="Optional per-matmul override for O = P @ V; empty inherits sa_quant_mode.",
  )
  sa_bwd_dp_quant_mode: Literal[""] | SplashQuantMode = Field(
      "",
      description="Optional per-matmul override for dP = dO @ V^T; empty inherits sa_quant_mode.",
  )
  sa_bwd_dv_quant_mode: Literal[""] | SplashQuantMode = Field(
      "",
      description="Optional per-matmul override for dV = P^T @ dO; empty inherits sa_quant_mode.",
  )
  sa_bwd_dq_quant_mode: Literal[""] | SplashQuantMode = Field(
      "",
      description="Optional per-matmul override for dQ = dS @ K; empty inherits sa_quant_mode.",
  )
  sa_bwd_dk_quant_mode: Literal[""] | SplashQuantMode = Field(
      "",
      description="Optional per-matmul override for dK = dS^T @ Q; empty inherits sa_quant_mode.",
  )

  @field_validator(
      "sa_quant_mode",
      *_SA_QUANT_OVERRIDE_ATTRS,
      mode="before",
  )
  @classmethod
  def _normalize_sa_quant_mode(cls, v: Any) -> Any:
    """Normalizes string Splash quantization strategies to lowercase."""
    return v.strip().lower() if isinstance(v, str) else v


def _reject_unless(setting: str, requirements: list[tuple[bool, str]]) -> None:
  """Raises a ValueError naming every requirement of `setting` that is not met."""
  unmet = [requirement for met, requirement in requirements if not met]
  if unmet:
    raise ValueError(f"{setting} requires: {'; '.join(unmet)}.")


class MoEGeneral(BaseModel):
  """General configuration for Mixture of Experts (MoE) layers."""

  moe_quant_dtype: MoEQuantDtype = Field(
      MoEQuantDtype.BF16,
      description=(
          "Storage dtype of the routed-MoE expert weights: 'bf16' (no MoE-specific quantization, follow weight_dtype), "
          "'fp8' (float8_e4m3fn, "
          "per-channel scale) or 'fp4' (float4_e2m1fn, per-channel or moe_weight_block_size K-block scale). "
          "Non-MoE layers keep weight_dtype."
      ),
  )
  moe_fake_quant_dtype: MoEQuantDtype = Field(
      MoEQuantDtype.BF16,
      description=(
          "Train high-precision routed-MoE expert weights with fake quantization to this dtype (straight-through "
          "gradients), so the trainer sees the weights a rollout with rollout_moe_dtype of the same value serves."
      ),
  )
  fp8_moe: bool = Field(False, description="Alias of moe_quant_dtype='fp8'.")
  fp8_moe_fake_quant: bool = Field(False, description="Alias of moe_fake_quant_dtype='fp8'.")
  moe_fp8_fake_quant_hoist: Literal["off", "absmax", "gather8", "gather8_vmem"] = Field(
      "off",
      description=(
          "fp8_moe_fake_quant inside the decoder's layer scan, bit-identical to 'off'. 'absmax': compute every"
          " routed-expert weight's per-channel absmax once for the layer stack (one FSDP max all-reduce instead of"
          " one per layer and pass). 'gather8': also all-gather the float8_e4m3fn codes instead of the bf16"
          " fake-quantized weights. 'gather8_vmem': also dequantize the gathered codes in VMEM inside Tokamax GMM v2."
      ),
  )
  _off_for_false_fp8_fake_quant_hoist = field_validator("moe_fp8_fake_quant_hoist", mode="before")(
      lambda v: "off" if v is False else v  # YAML and the command line read a bare `off` as False.
  )
  moe_fp8_native_fwd: bool = Field(
      False,
      description=(
          "Native float8_e4m3fn forward GMMs for routed experts on TPU Tokamax GMM v2. With moe_fp8_fake_quant_hoist"
          " in ('gather8', 'gather8_vmem'), quantizes activations in-kernel (defaults to dynamic full-K f32 scale per"
          " row and float32 accumulation; configurable via moe_fp8_native_fwd_lhs_block_size,"
          " moe_fp8_native_fwd_lhs_f32_scale, and moe_fp8_native_fwd_acc_dtype). 'gather8' uses XLA weight"
          " dequantization in backward DLHS; 'gather8_vmem' uses VMEM RHS dequantization (`rhs_contract_scale`)."
          " Requires hardware='tpu', moe_gmm_fusion_mode in ('swiglu_fwd_bwd', 'full'), and unsplit K >= 256 inside"
          " scan_layers."
      ),
  )
  moe_fp8_native_fwd_lhs_block_size: int = Field(
      0,
      description=(
          "Dynamic LHS activation quantization block size along K for moe_fp8_native_fwd. 0 uses full-K per-row"
          " quantization (requires a single K-tile unless deferred FP8 ring dispatch is active). A positive multiple"
          " of 128 (e.g. 512 to match vllm-torchtpu / Tokamax gmm_v2) enables block-wise scaling and multi-K forward"
          " tiles without FP8 token dispatch. Ignored when moe_fp8_native_fwd=False (and on wi when deferred FP8"
          " ring dispatch pre-quantizes tokens)."
      ),
  )
  moe_fp8_native_fwd_lhs_f32_scale: bool = Field(
      True,
      description=(
          "Whether moe_fp8_native_fwd computes dynamic LHS block scales in float32 (True) or in the input activation"
          " dtype such as bfloat16 (False, matching vllm-torchtpu / Tokamax gmm_v2 default). Ignored when"
          " moe_fp8_native_fwd=False (and on wi when deferred FP8 ring dispatch pre-quantizes tokens)."
      ),
  )
  moe_fp8_native_fwd_acc_dtype: Literal["float32", "bfloat16"] = Field(
      "float32",
      description=(
          "Accumulator dtype for moe_fp8_native_fwd forward GMMs ('float32' or 'bfloat16', matching vllm-torchtpu /"
          " Tokamax gmm_v2 default). Ignored when moe_fp8_native_fwd=False."
      ),
  )

  @classmethod
  def _check_moe_fp8_native_fwd_lhs_block_size(cls, v: Any) -> int:
    """Rejects bool coercion, non-integers, negative values, and positive sizes not divisible by 128."""
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
      raise ValueError(f"moe_fp8_native_fwd_lhs_block_size must be 0 or a positive multiple of 128; got {v!r}.")
    if v > 0 and v % 128 != 0:
      raise ValueError(f"Positive moe_fp8_native_fwd_lhs_block_size must be a multiple of 128; got {v}.")
    return v

  _validate_moe_fp8_native_fwd_lhs_block_size = field_validator("moe_fp8_native_fwd_lhs_block_size", mode="before")(
      _check_moe_fp8_native_fwd_lhs_block_size
  )
  _default_moe_quant_dtypes = field_validator("moe_quant_dtype", "moe_fake_quant_dtype", mode="before")(
      _moe_quant_dtype_or_bf16
  )
  moe_weight_block_size: None | PositiveInt = Field(
      None,
      description=(
          "Optional K-dimension block size for MoE weight quantization (e.g. 256, 512). "
          "When None, per-channel scaling is used for moe_quant_dtype / rollout_moe_dtype / moe_fake_quant_dtype."
      ),
  )
  fused_moe_quantize_lhs: bool = Field(
      True,
      description=(
          "Whether tpu-inference's fused MoE kernel quantizes the routed experts' activations (dynamic per-row "
          "FP8, i.e. W8A8 / W4A8). False keeps them unquantized with float32 accumulation (W8A16 / W4A16), "
          "matching a trainer that does not quantize activations; needs a fused_moe_func with quantize_lhs."
      ),
  )
  num_experts: PositiveInt = Field(1, description="The total number of experts in each MoE layer.")
  num_experts_per_tok: PositiveInt = Field(1, description="The number of experts to route each token to.")
  capacity_factor: float = Field(-1.0, description="Expert capacity factor. If < 0, no token dropping.")
  ragged_buffer_factor: float = Field(
      -1.0,
      description="Ragged buffer factor. If < 0, ragged buffer is worst case size.",
  )
  moe_dropless_buffer_factor: float = Field(
      -1.0,
      description=(
          "Receive-buffer sizing factor for m3 MoE EP ragged_all_to_all dispatch: -1.0 auto-selects 2.0 when "
          "ep_size >= 8 and single-round unbounded (ep_size * num_slots) when ep_size < 8; 0.0 (or >= ep_size) "
          "forces single-round unbounded buffer at any ep_size; any explicit 0.0 < factor < ep_size activates "
          "capacity-bounded multi-round overflow scan with zero token drops."
      ),
  )

  @classmethod
  def _check_moe_dropless_buffer_factor(cls, v: Any) -> float:
    """Rejects bool coercion, non-finite values, and negative values other than -1.0."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
      raise ValueError(f"moe_dropless_buffer_factor must be a float (-1.0, 0.0, or > 0.0); got {v!r}.")
    val = float(v)
    if not math.isfinite(val) or (val < 0.0 and val != -1.0):
      raise ValueError(f"moe_dropless_buffer_factor must be -1.0 (auto), 0.0, or > 0.0; got {v!r}.")
    return val

  _validate_moe_dropless_buffer_factor = field_validator("moe_dropless_buffer_factor", mode="before")(
      _check_moe_dropless_buffer_factor
  )

  @model_validator(mode="after")
  def validate_moe_dropless_buffer_exclusivity(self) -> "MoEGeneral":
    """Rejects positive moe_dropless_buffer_factor combined with token-dropping buffer caps."""
    if self.moe_dropless_buffer_factor > 0.0 and (self.ragged_buffer_factor > 0.0 or self.capacity_factor > 0.0):
      raise ValueError(
          "moe_dropless_buffer_factor > 0.0 cannot both be set with ragged_buffer_factor > 0.0 or "
          f"capacity_factor > 0.0 (got moe_dropless_buffer_factor={self.moe_dropless_buffer_factor}, "
          f"ragged_buffer_factor={self.ragged_buffer_factor}, capacity_factor={self.capacity_factor})."
      )
    return self

  eval_ragged_buffer_factor: float = Field(
      -1.0,
      description="Evaluation ragged buffer factor, applied under eval logical axis rules. If < 0, worst case size.",
  )
  moe_exclude_padding_from_routing: bool = Field(
      False,
      description=(
          "Training only. Keep padding tokens (decoder_segment_ids == 0) out of MoE routing: they take no expert"
          " capacity or ragged-buffer slot, add nothing to the load-balance loss or the routed-bias update, and get a"
          " zero routed output (see moe.routing_token_mask). For packed batches whose padding would otherwise be"
          " routed, such as Tunix RL micro-batches. The elastic constant-global-batch-size modes apply the same mask"
          " without this flag."
      ),
  )
  expert_replicas_per_device: int = Field(
      0,
      ge=0,
      description="Online hot-expert replication on the ragged all-to-all path: replica slots per EP device (0=off).",
  )
  expert_replica_max_send: int = Field(
      4,
      ge=1,
      le=8,
      description="Max replicas a single home device sends per layer (capped at 8).",
  )
  moe_dropless_fallback: Literal["step", "layer"] | None = Field(
      None,
      description=(
          "What to do when the ragged buffer (ragged_buffer_factor > 0) would drop tokens. None: drop them."
          " 'step': roll the step's update back in-graph and replay the whole train step with a dropless buffer."
          " 'layer': per MoE layer, calculate the overflow from the router's top-k and take a chunked dropless"
          " branch (lax.cond) for that layer only; no step replay. Requires sparse_matmul=True and"
          " te_moe_block=False. Both 'step' and 'layer' support ring of experts (requires use_ragged_sort=True)"
          " and the ragged all-to-all path ('layer' requires use_ragged_sort=True)."
      ),
  )
  retry_dropless_first_steps: int = Field(
      0,
      description=(
          "With moe_dropless_fallback='step', run the first N steps after the loop's start step (i.e. steps with "
          "step - start_step < N; equal to step < N when training starts at step 0) directly with the dropless "
          "program, skipping the attempt with the normal program. 0 = off."
      ),
  )
  first_phase_ragged_buffer_factor: float = Field(
      0.0,
      description=(
          "With retry_dropless_first_steps=N > 0, run the first N steps with a precompiled first-phase program whose "
          "RoutedMoE modules use this ragged buffer factor (instead of the dropless program); a first-phase step that "
          "still drops tokens is replayed with the dropless program. Must be >= ragged_buffer_factor. 0 = off."
      ),
  )
  log_required_ragged_buffer_factor: bool = Field(
      False,
      description=(
          "Probe: log per train step and per MoE layer the minimum ragged_buffer_factor that would have avoided drops "
          "(max over shards of the tokens routed to a shard / the per-shard buffer at factor 1). Adds one scalar "
          "max all-reduce per MoE layer and token chunk, and a device-to-host fetch per step."
      ),
  )
  log_moe_dropped_frac: bool = Field(
      False,
      description="Log the per-MoE-layer fraction of routed tokens dropped by the ragged buffer at the first step.",
  )
  warmup_programs_in_init: bool = Field(
      False,
      description=(
          "After the setup precompiles and before init_stop/run_start are logged, execute each precompiled train "
          "program (normal, first-phase, dropless) and eval program (eval, eval dropless) once through its jit on a "
          "synthetic batch (PRNG token ids, never the dataset), discard the outputs so parameters, optimizer state "
          "and routed biases are unchanged, block on completion and run a cross-host barrier. Moves the first "
          "execution (and the hosts' arrival skew) out of the scored window. Skipped when the programs are not "
          "precompiled (compiled_trainstep_file or AutoPGLE)."
      ),
  )
  warmup_skip_train_dropless: bool = Field(
      False,
      description=(
          "Requires warmup_programs_in_init=True. Skips the train_dropless program in that warmup (other programs are "
          "still warmed). Its warmup runs on a copy of the donated train state, so HBM holds two state copies plus "
          "the dropless program reservation, which can OOM. Use only when that warmup OOMs: skipping moves the "
          "dropless program's first load and execution cost into the first dropless replay, if any."
      ),
  )
  num_moe_token_chunks: PositiveInt = Field(
      1,
      description=(
          "Number of token chunks for the sparse_matmul MoE pipeline. 1"
          " disables chunking (identical to baseline). >1 splits the per-shard"
          " tokens along the sequence dimension so each chunk's EP communication"
          " (ring of experts: all-gather / reduce-scatter; use_ring_of_experts=False:"
          " ragged all-to-all) can overlap another chunk's GMM compute."
      ),
  )
  retry_num_moe_token_chunks: PositiveInt = Field(
      2,
      description=(
          "Number of token chunks used by train.build_dropless_graphdef for the"
          " moe_dropless_fallback='step' dropless retry program. Increase (e.g. 4)"
          " when larger per_device_batch_size exceeds the 16 GiB SparseCore tensor limit."
      ),
  )
  moe_accumulate_chunk_wgrad: bool = Field(
      False,
      description=(
          "With num_moe_token_chunks>1, chain the expert weights through the token chunks: chunk 0 gathers and"
          " quantizes them once and later chunks reuse the result. In the backward pass each chunk's weight-gradient"
          " tgmm accumulates in place onto the later chunks' gradient (tgmm_v2 partial_sum) instead of"
          " materializing and summing one gradient per chunk. Requires use_tokamax_gmm=True, use_gmm_v2=True,"
          " num_moe_emb_chunks=0 and prefuse_moe_weights=False."
      ),
  )
  moe_accumulate_wi_dlhs: bool = Field(
      False,
      description=(
          "Route the routed-MoE wi_1 GMM input through the wi_0 GMM so that in the backward pass the wi_1 DLHS"
          " is accumulated in place into the wi_0 DLHS (gmm_v2 partial_sum) instead of summed by a separate add."
          " Also folds per-tensor (and, when upstream Tokamax supports it, per-row) DLHS scales into the gmm_v2"
          " kernel for all MoE GMMs. Requires use_tokamax_gmm=True, use_gmm_v2=True and prefuse_moe_weights=False."
      ),
  )
  moe_flat_fsdp_weights: bool = Field(
      False,
      description=(
          "Store every routed-expert weight as a 2D [num_experts * rows, cols] matrix whose first dim is"
          " sharded over (expert, fsdp) instead of the 3D [E, rows, cols] layout sharded (expert | fsdp | -)."
          " The per-device FSDP shard is then a contiguous, tile-aligned row block at every FSDP size, the fp8"
          " weight all-gather / weight-grad reduce-scatter run on the major dim, and the gathered weight is a free"
          " bitcast of the [E, rows, cols] operand the gmm kernels expect (no relayout copies, no 7/8 sublane"
          " padding). Requires shard_embed_moe_on_fsdp with fixed or absmax weight calibration (explicit QAG) and the"
          " tokamax gmm_v2 custom-VJP path. 3D checkpoints loaded via load_parameters_path are converted to the flat"
          " layout on load; full-state resumes must come from a flat checkpoint."
      ),
  )
  moe_flat_restore_wo_on_embed: bool = Field(
      True,
      description=(
          "When restoring 3D/4D MoE `wo` checkpoints into `moe_flat_fsdp_weights`, shard FSDP on the last (`embed`)"
          " dim to match MaxText's standard 3D checkpoint layout and avoid read amplification. Set to False for"
          " checkpoints chunked along the `mlp` dim."
      ),
  )
  moe_gmm_v2_dlhs_transpose_rhs: bool = Field(
      False,
      description="Use native transpose_rhs in GMM v2 backward DLHS instead of an explicit RHS transpose.",
  )
  moe_gmm_v2_tail_chunks: bool = Field(
      False,
      description=(
          "On TPU7x, let the GMM v2 forward and backward DLHS kernels compute a tile whose rows fit in half of it"
          " in 128-row chunks (256-row with a transposed rhs) instead of one full-tile matmul, when at least 1/16"
          " of a call's tiles are that short. Bit-identical. Applies only to bf16 unquantized calls without bias"
          " with a single K step, tile_m 256, 512 or 1024 and tile_n >= 512; such calls compile both pipelines."
          " Requires use_tokamax_gmm=True and use_gmm_v2=True."
      ),
  )
  moe_bwd_prequant_before_unsort: bool = Field(
      False,
      description=(
          "Fuse the TC unsort-reduce into the wo GMM custom VJP so backward quantization runs on the smaller"
          " [N_tokens, D // 128, 128] cotangent before the TC unsort-gather into the expert buffer."
          " With quantization, needs fixed weight, act and bwd calibration (per-tensor scales applied in token order)."
      ),
  )
  moe_combine_bwd_direct_qarray: bool = Field(
      False,
      description=(
          "With moe_bwd_prequant_before_unsort=True, fuse the EP combine psum_scatter into the wo GMM custom VJP"
          " so backward quantizes the local cotangent once before the EP all-gather and TC unsort-gather."
          " Incompatible with moe_quantize_combine_bwd_method. Each EP shard scales its cotangent before the all-gather, so"
          " the fixed weight, act and bwd calibration required by moe_bwd_prequant_before_unsort must match across"
          " shards."
      ),
  )
  moe_3d_dlhs_partial_sum: bool = Field(
      False,
      description=(
          "Skip redundant zero-initialization in 3D DLHS gmm_v2 when accumulating onto an existing 3D partial_sum"
          " (e.g. wi_0 DLHS accumulating onto wi_1 DLHS)."
      ),
  )
  moe_chunk_barrier: bool = Field(
      False,
      description=(
          "Diagnostic (profiling, not production). When True, chain the chunked"
          " MoE loop so each chunk's input is fenced with"
          " jax.lax.optimization_barrier on the previous chunk's output,"
          " forcing XLA to run the chunks sequentially (no interleave/fusion)."
          " Math is unchanged (barrier is identity), so loss stays bit-exact."
          " Used to test whether the chunks' EP communication overlaps at all today."
          " Requires num_moe_token_chunks>1 to have any effect."
      ),
  )
  moe_log_max_load_ratio: bool = Field(
      False,
      description=(
          "Debug only. Log learning/moe_max_load_ratio{,_mean}: the max (mean) over MoE layers of"
          " the largest (tokens routed to an expert shard) / (perfectly balanced load) over token"
          " chunks and expert shards. A step overflows the ragged buffer iff the max exceeds"
          " ragged_buffer_factor (up to buffer rounding). Requires sparse_matmul=True and"
          " te_moe_block=False (plus use_ragged_sort=True when use_ring_of_experts=True)."
      ),
  )

  moe_expert_input_dim: int = Field(
      -1,
      description="Dimension of tokens entering the MoE layer. If < 0, defaults to emb_dim.",
  )
  moe_router_input_dim: int = Field(
      -1,
      description=(
          "Dimension of the router (gate) input when it differs from the expert input, e.g. a latent MoE that"
          " routes on the full hidden state but runs experts on a down-projected latent (pass the router input"
          " as `gate_inputs`). If < 0, defaults to the expert input dim."
      ),
  )
  base_moe_mlp_dim: int = Field(-1, description="Intermediate dimension at MoE layer.")
  padded_base_moe_mlp_dim: Optional[int] = Field(
      None,
      description="Padded intermediate dimension at MoE layer for efficient GMM_v2 kernel execution.",
  )
  load_balance_loss_weight: NonNegativeFloat = Field(0.0, description="Weight for the load balancing auxiliary loss.")
  moe_use_megatron_seq_aux_loss: bool = Field(
      False,
      description=(
          "When True, sigmoid and Sqrt(Softplus) routers (routed_score_func='sigmoid' or 'sqrtsoftplus', with"
          " te_moe_block=False) use Megatron-LM's sequence-wise auxiliary load-balancing loss (fp32 per-token"
          " normalized affinity scores,"
          " token fractions from an unbiased, ungrouped top-k over the full sequence, summed over MoE layers)."
          " When False (default), these routers use the Switch Transformer-style loss averaged over MoE layers."
      ),
  )
  use_custom_sort_vjp: bool = Field(
      True,
      description="Whether to use a custom VJP sort for efficient backward pass processing in sparse matmul.",
  )
  router_topk_matmul_vjp: bool = Field(
      False,
      description=(
          "DeepSeek routing: take the top-k routing weights with a custom VJP whose backward builds the dense"
          " [..., num_experts] gradient as a one-hot compare-select-sum over the k slots, instead of the scatter-add"
          " that jnp.take_along_axis transposes to. Forward and gradient values are unchanged."
      ),
  )
  moe_fallback_topk_capacity: int = Field(
      0,
      description=(
          "Router replay (forced_routed_experts): 0 (default) keeps standard slot-level forced routing where ids"
          " outside [0, num_experts) are unused slots. With a value > 0, tokens whose forced slots are not all valid"
          " and distinct (excluding tokens masked out by token_mask) fall back to the router's own top-k selection,"
          " computed on at most this many compacted rows via fallback_topk_indices_compacted (or on all rows via"
          " jax.lax.cond when more tokens need fallback)."
      ),
  )
  moe_roe_packed_routing_gather: bool = Field(
      False,
      description=(
          "Ring of experts with moe_topk_before_ep_all_gather=True: route all local tokens of the layer once and"
          " all-gather the top-k routing weights and expert ids over the expert-parallel axis as a single float32"
          " [batch, seq, 2 * top_k] array (tagged moe_routing_maps when moe_routing_maps != 'remat') instead of two"
          " all-gathers per token chunk. Requires sparse_matmul=True, te_moe_block=False, use_ring_of_experts=True,"
          " moe_topk_before_ep_all_gather=True, use_random_routing=False and num_moe_emb_chunks <= 0."
      ),
  )
  moe_topk_before_ep_all_gather: bool = Field(
      False,
      description=(
          "Ring of experts: run top-k on the local tokens and all-gather the top-k weights and expert ids"
          " instead of the full router logits. The token sort still runs after the all-gather."
          " Ignored with hash or random routing."
      ),
  )
  use_ring_of_experts: bool = Field(
      False,
      description="Whether to use Ring of Experts for sparse matmul expert parallelism.",
  )
  moe_ring_pipeline_mode: Literal["none", "combine_per_chunk", "software_pipeline"] = Field(
      "none",
      description=(
          "Chunked Ring-of-Experts execution schedule. 'none' runs the plain chunk loop."
          " 'combine_per_chunk' orders chunk c's unpermute after chunk c-1's combine reduce-scatter"
          " via a forward-only data dependency on the routing weights (saved under remat name"
          " 'moe_combine_order' so backward recomputation does not replay the reduce-scatter)."
          " 'software_pipeline' orders chunk c+1's token all-gather after chunk c's routed tokens,"
          " chunk c's combine after chunk c+1's routed tokens, chunk c+1's combine after chunk c's"
          " reduce-scatter, and chunk c's reduce-scatter after chunk c+1's first expert GEMM via"
          " forward-only optimization barriers (skipped with a warning when"
          " --xla_tpu_aggressive_opt_barrier_removal=true or ENABLED applies)."
          " Requires sparse_matmul=True, te_moe_block=False, use_ring_of_experts=True, and"
          " num_moe_token_chunks > 1 ('software_pipeline' also requires num_moe_emb_chunks <= 0)."
      ),
  )

  @classmethod
  def _moe_ring_pipeline_mode_none(cls, v: Any) -> Any:
    """pyconfig converts the string 'none' to None; map it back."""
    if v is None or (isinstance(v, str) and v.lower() == "none"):
      return "none"
    return v

  _validate_moe_ring_pipeline_mode = field_validator("moe_ring_pipeline_mode", mode="before")(
      _moe_ring_pipeline_mode_none
  )
  ring_of_experts_row_major_reduce_scatter: bool = Field(
      False,
      description=(
          "Ring of Experts only. Constrain the input of the expert-parallel combine reduce-scatter"
          " to row-major layout in the forward pass so XLA does not copy the combine output into"
          " a sequence-minor layout and copy the reduce-scatter result back. Forward-only layout"
          " constraint; backward cotangent layout is left unconstrained. Requires sparse_matmul=True,"
          " te_moe_block=False, and use_ring_of_experts=True."
      ),
  )
  te_moe_block: bool = Field(
      False,
      description="Whether to use TransformerEngine's fused EP MoEBlock for routing, dispatch, grouped GEMM, and combine.",
  )
  te_moe_disable_cudnn_gmm_fusion: bool = Field(
      False,
      description=(
          "Force te_moe.moe(..., use_cudnn_fusion=False). When false, MaxText does not pass use_cudnn_fusion "
          "and uses TransformerEngine's default."
      ),
  )
  te_moe_quantize_before_fsdp_all_gather: bool = Field(
      False,
      description="Quantize TE MoE weight shards before the FSDP all-gather; false quantizes after gathering.",
  )
  te_ep_overflow_check_every_n_steps: PositiveInt = Field(
      20,
      description=(
          "Number of training steps buffered between host-side TE EP receive-capacity overflow checks when "
          "ragged_buffer_factor limits the TE receive capacity. "
          "Overflowing steps still skip their optimizer update immediately on device."
      ),
  )
  te_gmm_quantization: None | TEGroupedGemmQuantizationType = Field(
      TEGroupedGemmQuantizationType.EMPTY,
      description="Quantization mode for TransformerEngine grouped GEMMs.",
  )
  moe_quantize_token_all_gather: bool = Field(
      False,
      description=(
          "Whether to quantize token activations before the All-Gather across EP"
          " shards in Ring of Experts, reducing inter-chip token traffic"
          " proportionally to the quantized width (2x for FP8 vs BF16)."
          " Pipeline: quantize token -> EP all-gather -> sort -> GMM, so tokens"
          " stay quantized end to end. Requires use_ring_of_experts=True,"
          " use_gmm_v2=True, and quantization with fixed or absmax act calibration."
      ),
  )

  moe_dispatch_no_expert_sharding: bool = Field(
      False,
      description=(
          "If true, shard the MoE dispatch/MLP batch dim without 'expert' so the expert GEMM "
          "stays expert-parallel (AllToAll); false keeps 'expert' on it (activation_batch_moe)."
      ),
  )
  use_ragged_sort: bool = Field(
      False,
      description="Whether to use ragged kernel for sorting, improve performance when EP is enabled.",
  )
  moe_routing_index_math: Literal["sort", "count"] = Field(
      "sort",
      description=(
          "How the ring-of-experts ragged sort computes its routing index maps. 'sort' (default): the expert"
          " permutation and its inverse by two stable argsorts. 'count': the permutation by one single-operand"
          " packed uint32 sort (XLA lowers the stable argsort with an extra, duplicated iota operand); the sorted"
          " token indices by division instead of a gather; the inverse permutation by counting, on this shard's"
          " slots only, instead of a second argsort; the router-weight gradient back to slot order by a gather"
          " instead of a scatter; the gather-reduce validity sort packed into one uint32 operand; and, for unforced"
          " router top-k selection, the router's top-k indices by k argmax passes instead of a sort. Exact: the same"
          " permutation, so the same outputs and gradients, dropped tokens included. With moe_tc_ragged_sort, which"
          " replaces the ragged sort of the dropping program, the ragged-sort index maps apply to the dropless"
          " program only; the router top-k selection applies to both."
          " Requires sparse_matmul=True, te_moe_block=False, use_ring_of_experts=True and use_ragged_sort=True."
      ),
  )
  moe_quantize_combine_bwd_method: str = Field(
      "",
      description=(
          "Quantization method for the Token Combine backward collective (leg 3): the EP all-gather with"
          " use_ring_of_experts=True, the EP ragged all-to-all otherwise. '' = unquantized BF16; 'rowwise' = dynamic"
          " FP8 scale per token; 'fixed,<bound>' = static per-tensor scale bound/qmax, values beyond +-bound saturate"
          " (e.g. 'fixed,1.0', 'fixed,57344'); with use_ring_of_experts=False also 'block,<size>' (dynamic f32 absmax"
          " scale per token and run of <size> contiguous features). Each takes an optional '@e4m3' / '@e5m2' suffix"
          " (default E5M2), or '@e4m3_sr' / '@e5m2_sr' for stochastic rounding (ragged all-to-all only). With"
          " enable_batch_split=True and use_ring_of_experts=False, the ragged wire carries unweighted output cotangents"
          " (g_out) rather than w * g_out, so a static 'fixed,<bound>' tuned on the regular path clips different values."
      ),
  )
  moe_quantize_dispatch_fwd_method: str = Field(
      "",
      description=(
          "Quantization of the Token Dispatch forward EP collective (leg 1, dequantized after the collective on"
          " EP ragged all-to-all or ring EP all-gather; kept deferred as Fp8SteTokens through 1-byte SparseCore"
          " ragged_gather into fused wi GMM when moe_fp8_native_fwd=True on ring): '' = unquantized;"
          " '<scaling>[@e4m3|@e5m2|@e4m3_sr|@e5m2_sr]' (default E4M3; '_sr' uses stochastic rounding, ragged all-to-all"
          " only) with scaling 'rowwise', 'block,<size>' (ragged all-to-all only; dynamic f32 absmax scale per token"
          " and run of <size> contiguous features; requires feature dim divisible by <size>), or 'fixed,<bound>' (ring"
          " supports 'rowwise' and 'rowwise@e4m3' only)."
      ),
  )
  moe_quantize_combine_fwd_method: str = Field(
      "",
      description=(
          "Quantization of the Token Combine forward EP collective (leg 2: dequantized EP ragged all-to-all when"
          " use_ring_of_experts=False, or FP8 all-to-all + f32 sum replacing reduce-scatter when"
          " use_ring_of_experts=True): '' = unquantized; '<scaling>[@e4m3|@e5m2|@e4m3_sr|@e5m2_sr]' (default E4M3; '_sr'"
          " uses stochastic rounding, ragged all-to-all only) with scaling 'rowwise', 'block,<size>' (ragged all-to-all"
          " only; dynamic f32 absmax scale per token and run of <size> contiguous features; requires feature shard dim"
          " divisible by <size>), or 'fixed,<bound>' (ring supports 'rowwise' and 'rowwise@e4m3' only). With"
          " enable_batch_split=True and use_ring_of_experts=False, the ragged wire carries router-weighted tokens"
          " (w * h) rather than unweighted h, so a static 'fixed,<bound>' tuned on the regular path clips different"
          " values."
      ),
  )
  moe_quantize_dispatch_bwd_method: str = Field(
      "",
      description=(
          "Quantization of the Token Dispatch backward EP ragged all-to-all (leg 4, use_ring_of_experts=False):"
          " '', 'rowwise', 'block,<size>' (dynamic f32 absmax scale per token and run of <size> contiguous features),"
          " or 'fixed,<bound>' (static scale bound/qmax, values beyond +-bound saturate), each with an optional"
          " '@e4m3' / '@e5m2' / '@e4m3_sr' / '@e5m2_sr' suffix (default E5M2; '_sr' uses stochastic rounding)."
      ),
  )
  moe_quantize_a2a_pack_scales: bool = Field(
      False,
      description=(
          "When True, packs FP8 values and f32 scales for quantized EP ragged all-to-all legs into a single uint8"
          " collective [rows, H + 4 * nb] instead of sending a separate f32 scale collective. Defaults to False because"
          " a separate f32 [rows, nb] collective avoids bitcast/pad HBM round-trips on TPU while keeping the same"
          " 512 B lane-tile width per row for nb <= 128."
      ),
  )
  moe_quantize_a2a_pallas_fallback: bool = Field(
      False,
      description=(
          "When True, bypasses the auto-selected fused Pallas TPU quantize/dequantize kernels for quantized EP ragged"
          " all-to-all legs and forces the pure-JAX reference (also uses deterministic software stochastic rounding for"
          " '_sr' suffixes). When False (default), uses the Pallas kernels on TPU whenever alignment and VMEM budget"
          " allow."
      ),
  )
  ragged_sort_use_single_sparsecore: bool = Field(
      False,
      description="Whether to run ragged sort kernels on 1 SparseCore instead of all SparseCores.",
  )
  ragged_unsort_spread_masked_indices: bool = Field(
      False,
      description=(
          "Ring-of-experts unsort backward with moe_routing_index_math='count' and a packed buffer: the slot-order"
          " gather of the routing-weight gradient gives masked slots distinct in-bounds indices instead of 0."
          " Bit-identical (masked lanes are discarded); avoids sending 7 of 8 SparseCore gather lookups to one address."
      ),
  )
  moe_tc_ragged_sort: bool = Field(
      False,
      description=(
          "Ring-of-experts ragged sort/unsort on TensorCore (DMA Pallas kernels ported from lineage)"
          " instead of the SparseCore ragged_gather / ragged_gather_reduce kernels. Requires"
          " use_ring_of_experts, use_ragged_sort and ragged_buffer_factor > 0."
      ),
  )
  moe_tc_ragged_gather_block_size: int = Field(1024, description="Rows per grid step of the TC ragged gather.")
  moe_tc_ragged_reduce_block_size: int = Field(896, description="VMEM rows per block of the TC ragged gather-reduce.")
  moe_tc_ragged_mask_padding: bool = Field(
      True, description="Zero TC ragged-gather buffer rows past the valid count (the kernel leaves them uninitialized)."
  )
  moe_tc_ragged_weights_on_activation: bool = Field(
      False,
      description=(
          "With moe_tc_ragged_sort: multiply routing weights into the expert activation (buffer, mlp)"
          " before the wo matmul instead of into the (buffer, emb) expert output before the unsort."
      ),
  )
  moe_fold_expert_scale_into_wo: bool = Field(
      False,
      description=(
          "Models with a per-expert router scale (Gemma 4), sparse_matmul training:"
          " multiply per_expert_scale into the (still FSDP-sharded) wo weight"
          " instead of gathering it per token into the top-k routing weights."
          " The routed output is linear in the scale, so only the rounding order"
          " changes. No effect on prefill/decode, or with mlp_bias, a quantized wo,"
          " prefetch_fsdp_weights, te_moe_block or vLLM."
      ),
  )
  moe_tc_ragged_flatten_block_size: NonNegativeInt = Field(
      0,
      description=(
          "If > 0, relayout (N, D/128, 128) <-> (N, D) around the TC ragged kernels with a Pallas kernel over"
          " only the valid rows (lineage ragged_flatten), this many rows per grid step. 0 uses XLA reshapes."
      ),
  )
  moe_tc_ragged_3d_gmm: bool = Field(
      False,
      description=(
          "With moe_tc_ragged_sort (tokamax gmm_v2): keep the sorted token buffer in the TC kernels' 3D layout"
          " (buffer, emb // 128, 128). The wi gmm_v2 / tgmm_v2 kernels consume it and the wo gmm_v2 produces it"
          " directly (relayout in VMEM), removing the (N, D/128, 128) <-> (N, D) relayouts around the sorted"
          " buffer. Embed-dim GMM tiles must be multiples of 128 that divide the embed dim; tiles that are not"
          " multiples of 1024 (e.g. 3584 / 1792) DMA whole (emb // 128, 128) slabs and relayout the window in VMEM."
      ),
  )
  moe_tc_ragged_3d_dispatch: bool = Field(
      False,
      description=(
          "With moe_tc_ragged_sort and moe_tc_ragged_3d_gmm under ring of experts: reshape the local tokens to"
          " (batch, seq, emb // 128, 128) before the expert-parallel all-gather, and keep the TC unsort output and"
          " the combine reduce-scatter in that layout (only the local result is reshaped back). This removes the"
          " full-size (N, D/128, 128) <-> (N, D) relayouts of the gathered tokens and of the combine output, in"
          " both the forward and the backward pass. Raises if it cannot apply (e.g. emb not a multiple of 128)."
      ),
  )
  moe_tc_window_routing: bool = Field(
      False,
      description=(
          "With moe_tc_ragged_sort: keep only this shard's [start, start + cap) window of the sorted slots (so the "
          "combine metadata sorts cap instead of N * topk slots), skip the unused inverse permutation, use uint32 "
          "bit-packed sorts, and gather buffer row weights with unique_indices=True (no backward scatter-sort)."
      ),
  )
  moe_bwd_wgrad_overlap: bool = Field(
      False,
      description="Fence m3 MoE dx with expert wgrads in backward to overlap FSDP weight-gradient reduce-scatter.",
  )
  moe_ep_allgather_tc: bool = Field(
      False,
      description=(
          "Use EP token all_gather + TensorCore ring_ragged_sort_tc + psum_scatter combine in m3 MoE. "
          "Kept separate from legacy `moe_tc_ragged_sort`, whose validator requires `use_ring_of_experts=True`, "
          "`use_ragged_sort=True`, and `ragged_buffer_factor > 0` (whereas m3 supports dropless execution and "
          "rejects `use_ring_of_experts`). Pair with existing `moe_tc_ragged_3d_gmm` and "
          "`moe_tc_ragged_flatten_block_size` for 3D layout / Pallas flatten."
      ),
  )
  moe_fp8: bool = Field(
      False,
      description="Enable per-token dynamic FP8 QArray dispatch and per-(expert, out_channel) STE weights in m3 MoE.",
  )
  moe_ep_combine_mode: Literal["auto", "tensorcore"] = Field(
      "auto",
      description="m3 MoE EP combine/backward-gather placement: 'auto' (SparseCore) or 'tensorcore'.",
  )
  moe_row_scale_placement: Literal["tc", "auto", "sc"] = Field(
      "tc",
      description="m3 MoE 1D row-weight/scale placement: 'tc', 'auto', or 'sc' (explicit SparseCore).",
  )
  moe_r2a_tc_sort: bool = Field(
      False,
      description=(
          "With use_ragged_sort and expert parallelism over ragged all-to-all (not ring of experts): sort and unsort"
          " the received rows with the TensorCore ragged kernels, reading/writing the all-to-all operands in the"
          " (rows, emb // 128, 128) layout so the full-capacity relayout copies and the capacity-sized tail select"
          " are skipped. Uses moe_tc_ragged_flatten_block_size (defaulting 0 to 256) on the 2D GMM path."
          " Requires emb % 1024 == 0 and tensor parallelism == 1 on TPU; otherwise falls back to SparseCore sort."
      ),
  )
  moe_use_direct_token_gather: bool = Field(
      False,
      description="Whether to gather tokens directly in expert order instead of materializing Top-K copies.",
  )
  moe_use_fused_gmm3d: bool = Field(
      False,
      description=(
          "EP=1 (pure FSDP) sparse_matmul only: run the routed experts with the Lineage fused 3D-layout GMMv2"
          " kernels (experimental/lineage/gmmv2). Stores gate weights as a single fused `wi` `[E*D, 2*F]` parameter"
          " rather than separate `(wi_0, wi_1)`, changing the parameter tree layout relative to standard checkpoints."
      ),
  )
  moe_fused_gmm3d_gate_tile_m: int = Field(
      768,
      description="tile_m of gather_gate_gmm under moe_use_fused_gmm3d.",
  )
  moe_fused_gmm3d_gate_tile_k: int = Field(
      1024,
      description="tile_k of gather_gate_gmm under moe_use_fused_gmm3d (multiple of 1024 dividing emb_dim).",
  )
  moe_fused_gmm3d_dgrad_tile_rows: int = Field(
      256,
      description="tile_rows of linear_bwd_dgrad under moe_use_fused_gmm3d.",
  )
  moe_fused_gmm3d_dgrad_bucket_rows: int = Field(
      128,
      description="bucket_rows of linear_bwd_dgrad under moe_use_fused_gmm3d.",
  )
  moe_fused_gmm3d_dgrad_tile_n: int = Field(
      512,
      description="tile_n of linear_bwd_dgrad under moe_use_fused_gmm3d.",
  )
  moe_fused_gmm3d_dx_tile_m: int = Field(
      512,
      description="tile_m of gmm_v2 gate_dx under moe_use_fused_gmm3d.",
  )
  moe_fused_gmm3d_dx_tile_k: int = Field(
      3072,
      description="tile_k of gmm_v2 gate_dx under moe_use_fused_gmm3d (<=0 or >=2*mlp_dim uses full 2*mlp_dim).",
  )
  moe_fused_gmm3d_dx_tile_n: int = Field(
      2048,
      description="tile_n of gmm_v2 gate_dx under moe_use_fused_gmm3d (multiple of 1024 dividing emb_dim).",
  )
  moe_fused_gmm3d_dw_tile_k: int = Field(
      1024,
      description="tile_k of tgmm_v2 gate wgrad under moe_use_fused_gmm3d.",
  )
  moe_fused_gmm3d_gmm_combine: bool = Field(
      True,
      description="Use linear_gmm_fp8 + ragged_gather_reduce_tc instead of linear_combine_fwd under"
      " moe_use_fused_gmm3d.",
  )
  moe_fused_gmm3d_split_gate_bwd: bool = Field(
      True,
      description="Decouple gmm_v2 dx from tgmm_v2 dw_gate instead of gate_bwd_fused under moe_use_fused_gmm3d.",
  )
  moe_fused_gmm3d_split_dw_gate: bool = Field(
      True,
      description="Split dw_gate into [E,D,F] halves with separate reduce-scatters for TC/SC pipelining.",
  )
  moe_fused_gmm3d_dgrad_tile_k: int = Field(
      1024,
      description="tile_k of linear_bwd_dgrad under moe_use_fused_gmm3d (1024 or emb_dim).",
  )
  moe_fused_gmm3d_prequant_dy: bool = Field(
      False,
      description="Pre-quantize dy [N, D] once per token to e5m2 with power-of-2 absmax scale before"
      " linear_bwd_dgrad.",
  )
  moe_fused_gmm3d_early_dwo_rs: bool = Field(
      False,
      description="Run linear_bwd_wgrad and dwo reduce-scatter immediately after linear_bwd_dgrad before gate_dx.",
  )
  moe_fused_gmm3d_sc_routed_gather: bool = Field(
      False,
      description="Issue 2D x_q[token_indices] gather at start of fused MoE bwd so XLA offloads asynchronously to"
      " SparseCore.",
  )
  moe_fused_gmm3d_exact_topk_combine: bool = Field(
      False,
      description="Use specialized exact-top_k TensorCore gather-reduce combine kernel in fused MoE fwd and bwd.",
  )
  moe_fused_gmm3d_exact_topk_out_2d: bool = Field(
      False,
      description="Flatten [block_tokens, D0, D1] -> [block_tokens, D] in VMEM inside exact_topk_gather_reduce_tc to"
      " avoid HBM reshape_reshape copies.",
  )
  moe_fused_gmm3d_wgrad_schedule_mode: int = Field(
      0,
      ge=0,
      le=17,
      description="Schedule MoE weight gradients and reduce-scatters (RS) earlier via zero-cost scalar NaN guards;"
      " only read with moe_fused_gmm3d_split_gate_bwd. 0=no guards, 1=dwo before gate_dx, 2=dwo+dwi before"
      " attention bwd, 3=also finish post-RS dwo+dwi_0 before attention bwd, 4=chained tgmm_v2 before gate_dx with"
      " the dwo and dwi RSs finished before attention bwd via a dx3d guard, 5=dwo->gate_dx->chained tgmm_v2 before"
      " attention bwd, 6=dwo_raw before gate_dx + tgmm_v2 after dx3d, 7=dwo RS before tgmm_v2, 8=dwo RS finished"
      " behind gate_dx before Splash bwd, 9=mode 8 + chained tgmm_v2, 10-12=tgmm_v2 before gate_dx with 0/1/2 RSs"
      " forced before gate_dx, 13=mode 12 + dwi_1 RS finished before the layer dx via a grad_coeffs guard, 14=mode"
      " 10 + all 3 RSs finished before the layer dx via grad_coeffs guards, 15=unguarded gate_dx (attention bwd not"
      " delayed) with dwo_raw before chained tgmm_v2, 16=mode 15 + dwo_raw guarded behind gate_dx + combine_dx,"
      " 17=mode 10 + all 3 RSs finished before attention bwd via a dx3d guard).",
  )
  moe_fused_gmm3d_inv_perm_combine: bool = Field(
      False,
      description="Use O(C) SparseCore inverse-permutation scatter instead of O(C log^2 C) TensorCore bitonic sort"
      " for exact_topk_gather_reduce_tc src_rows.",
  )
  moe_fused_gmm3d_relayout_x_2d_to_3d: bool = Field(
      False,
      description="Use Pallas VMEM strided-store relayout kernel for x_q [N, D] -> [N, D//128, 128] instead of XLA"
      " cross-sublane reshape.",
  )
  moe_fused_gmm3d_fused_quant_relayout: bool = Field(
      False,
      description="Fuse FP8 quantization + [N, D] -> [N, D//128, 128] relayout in VMEM for x2d to eliminate HBM"
      " clamp_convert_fusion and SparseCore data-format calls.",
  )
  moe_fused_gmm3d_overlap_dcoeffs_scatter: bool = Field(
      False,
      description="Issue unique-index dcoeffs SparseCore scatter immediately after linear_bwd_dgrad and overlap it"
      " behind MoE wgrad + gate_dx.",
  )
  moe_packed_routing_sort: bool = Field(
      False,
      description="Pack (expert_id << 20) | slot_idx into a single uint32 array for bit-exact single-operand routing"
      " argsort.",
  )
  moe_tc_routing_offload_free: bool = Field(
      False,
      description="Co-sort routing weights on TensorCore under `moe_packed_routing_sort` and reuse one-hot"
      " `summed_expert_mask` for `group_size`, eliminating SparseCore gather/scatter routing offloads.",
  )
  moe_wi_ag_latency_ns: int = Field(
      0,
      description="If > 0, stamps `latency_metadata` (in nanoseconds) onto MoE `wi` (`//2` on `wo`) FSDP"
      " all-gathers so XLA LHS starts them during `out_proj` + router `sort` instead of right before `gmm_v2`.",
  )
  use_fused_qkv_kernel: bool = Field(
      False,
      description="Fuse the QKV projection + per-head QK RMSNorm + RoPE + Splash layout in a Pallas kernel"
      " (self-attention with QK RMSNorm and standard RoPE, e.g. Qwen3).",
  )
  use_fused_out_kernel: bool = Field(
      False,
      description="Use custom-VJP FSDP Attention out projection with local absmax quantization and early overlapped"
      " weight-gradient reduce-scatter.",
  )
  fused_out_early_dw_rs: bool = Field(
      False,
      description="Guard `scale_dctx` on `dw_sharded_ehd` in `_fused_out_local_bwd` so the out-projection weight"
      " gradient and its SparseCore reduce-scatter start before `splash_mha_dkv` instead of at the layer tail.",
  )
  defer_norm_grad_allreduce: bool = Field(
      False,
      description="Defer per-layer RMSNorm and QK-norm scale gradient all-reduces across FSDP/data axes until after"
      " the decoder layer scan loop. Takes effect in the scanned layers of decoder blocks that support it"
      " (currently qwen3 / qwen3_moe / deepseek4); elsewhere it is a no-op with a warning.",
  )
  moe_tc_combine: bool = Field(
      False,
      description=(
          "Experimental: run the MoE combine (unpermute + Top-K weighted sum) on the TensorCore with the fused Pallas"
          " kernel (kernels/moe_combine_tc.py). Requires sparse_matmul=True, use_ring_of_experts=False,"
          " use_ragged_sort=False, moe_use_fused_gmm3d=False, bfloat16 activations, expert parallelism = 1 and tensor"
          " parallelism = 1. Not used when model_call_mode=inference."
      ),
  )
  moe_tc_combine_block_tokens: int = Field(
      256,
      description="Tokens per grid step for moe_tc_combine=True (power of two >= 128).",
  )
  moe_tc_combine_expert_chunks: int = Field(
      1,
      description="Number of expert chunks per token block for moe_tc_combine=True (1 = single pass).",
  )
  moe_tc_combine_col_chunks: int = Field(
      1,
      description="Number of hidden-dimension column chunks for moe_tc_combine=True (1 = single pass).",
  )
  moe_tc_permute: bool = Field(
      False,
      description=(
          "Experimental: run the MoE token permute (gather into expert-sorted order) on the TensorCore with the fused"
          " Pallas kernel (kernels/moe_combine_tc.py). Requires sparse_matmul=True,"
          " moe_use_direct_token_gather=True, use_ring_of_experts=False, use_ragged_sort=False,"
          " moe_use_fused_gmm3d=False, bfloat16 activations, expert parallelism = 1 and tensor parallelism = 1. Not used"
          " when model_call_mode=inference."
      ),
  )
  moe_tc_permute_block_tokens: int = Field(
      512,
      description="Tokens per grid step for moe_tc_permute=True (power of two >= 128).",
  )
  moe_tc_permute_expert_chunks: int = Field(
      1,
      description="Number of expert chunks per token block for moe_tc_permute=True (1 = single pass).",
  )
  moe_tc_permute_col_chunks: int = Field(
      1,
      description="Number of hidden-dimension column chunks for moe_tc_permute=True (1 = single pass).",
  )
  use_gather_mosaic_kernel: bool = Field(
      False,
      description="Whether to use a custom mosaic kernel for token gather ops.",
  )
  moe_sc_gather_reduce: bool = Field(
      False,
      description=(
          "sparse_matmul without the ring-of-experts ragged sort, moe_use_fused_gmm3d, moe_tc_permute or"
          " moe_tc_combine: gather tokens straight into expert order (no top-k repeat) and run the top-k sums (dispatch"
          " backward, and the combine when it is a plain sum) on the SparseCore gather-reduce kernel on TPU7x, with an"
          " f32 TensorCore sum for shapes it cannot take and other chips. The kernel takes num_experts_per_tok 1, 2, 4"
          " or 8; other top-k values always use the TensorCore sum. With expert parallelism 1 and a non-Llama4 model"
          " (and no mlp_bias with use_te_grouped_gemm), the routing weights are applied to the (rows, mlp) activation"
          " before wo, and to the wo bias, so the combine is a plain sum (not bit-identical)."
      ),
  )
  ragged_gather_fallback: bool = Field(
      False,
      description="When true, unconditionally use the JAX reference implementation instead of the ragged gather "
      "SparseCore kernel. When false (default), use the SparseCore kernel.",
  )
  ragged_gather_reduce_fallback: bool = Field(
      False,
      description="When true, unconditionally use the JAX reference implementation instead of the ragged gather "
      "reduce SparseCore kernel. When false (default), use the SparseCore kernel.",
  )
  ragged_gather_cost_estimate_flops: int = Field(
      -1,
      description="Flop cost estimate override for the ragged gather kernel. "
      "-1 means auto-compute, any > 0 value overrides the flop cost estimate.",
  )
  ragged_gather_reduce_cost_estimate_flops: int = Field(
      -1,
      description="Flop cost estimate override for the ragged gather reduce kernel. "
      "-1 means auto-compute, any > 0 value overrides the flop cost estimate.",
  )
  ragged_gather_cost_estimate_bytes_accessed: int = Field(
      -1,
      description="Bytes-accessed cost estimate override for the ragged gather kernel. "
      "-1 means auto-compute, any > 0 value overrides the bytes_accessed cost estimate.",
  )
  ragged_gather_reduce_cost_estimate_bytes_accessed: int = Field(
      -1,
      description="Bytes-accessed cost estimate override for the ragged gather reduce kernel. "
      "-1 means auto-compute, any > 0 value overrides the bytes_accessed cost estimate.",
  )
  moe_pin_sparse_core_all_gathers: bool = Field(
      False,
      description="Pin FSDP and EP all-gathers in MoE to dedicated SparseCores using compute_on.",
  )
  gather_scanned_kernels_once: bool = Field(
      False,
      description=(
          "Training: hoist FSDP all-gathers of small scanned kernels (<= 16 MiB per layer and <= 512 MiB per stacked"
          " tensor per device, including GateLogit router kernels, small GQA K/V kernels, and GDN beta/alpha kernels)"
          " out of the layer scan so each stack is gathered once over its FSDP axes (preserving tensor and other"
          " non-FSDP sharding) instead of in every layer's forward and backward pass, while per-layer gradients still"
          " reduce-scatter back to their FSDP sharding via _identity_with_grad_sharding. Hoisted stacks stay live"
          " across the whole training step; larger kernels (such as Attention.query on 70B+ models) stay inside the"
          " scan and can pair with query_proj_kernel_gather_once=True so only one layer's query kernel is live at a"
          " time. Requires shard_mode='auto', scan_layers=True, prefetch_fsdp_weights=False,"
          " parameter_memory_host_offload=False, and lora.enable_lora=False."
      ),
  )
  moe_pin_sparse_core_ep_all_gathers: bool = Field(
      False,
      description="Pin only the ring-of-experts EP all-gathers (dispatch tokens and routing inputs) to a SparseCore"
      " (OR-ed with moe_pin_sparse_core_all_gathers).",
  )
  moe_pin_sparse_core_fsdp_all_gathers: bool = Field(
      False,
      description="Pin only the MoE FSDP weight all-gathers to a SparseCore (OR-ed with"
      " moe_pin_sparse_core_all_gathers).",
  )
  moe_pin_sparse_core_fsdp_all_gathers_fwd_only: bool = Field(
      False,
      description="When the MoE FSDP weight all-gathers are pinned, pin only the forward all-gather; its transpose"
      " (the weight-gradient reshard) runs outside compute_on, as with the pin off.",
  )
  moe_fsdp_all_gather_sparse_core_id: int = Field(
      0,
      description="SparseCore ID to pin MoE FSDP all-gathers to when moe_pin_sparse_core_all_gathers is True.",
  )
  moe_ep_all_gather_sparse_core_id: int = Field(
      1,
      description="SparseCore ID to pin MoE EP all-gathers to when moe_pin_sparse_core_all_gathers is True.",
  )
  use_random_routing: bool = Field(False, description="Whether to use random routing for debugging.")
  interleave_moe_layer_step: int = Field(1, description="Frequency of MoE layers, e.g., 2 means every 2nd layer is MoE.")
  moe_fsdp_use_two_stage_all_gather: bool = Field(
      False,
      description="Use two separate All-Gather calls for MoE weights sharded on both FSDP and FSDP-transpose.",
  )
  shard_exp_on_fsdp: bool = Field(
      False,
      description="Shard the expert dimension of the MLP weights on the FSDP axis, "
      "and recommended only when num_experts is a multiple of fsdp_parallelism. With fp8_full (Qwix) and fixed or"
      " absmax weight calibration, all-gathers the experts in fp8 (QWAG); without use_tokamax_gmm, falls back to the"
      " XLA all-gather.",
  )
  shard_embed_moe_on_fsdp: bool = Field(
      False,
      description="Keep embed_moe sharded so we can manually QAG it over FSDP. Requires quantization with fixed or"
      " absmax weight calibration; without use_tokamax_gmm, falls back to the XLA all-gather.",
  )
  moe_weight_quantization_granularity: Literal["per_channel", "per_tensor", "per_expert_channel"] = Field(
      "per_channel",
      description="QWAG weight scale for an [E, K, N] weight, used only with absmax weight calibration (fixed is"
      " always per-tensor): per_channel [1, 1, N], per_tensor [1, 1, 1], per_expert_channel [E, 1, N] (needs"
      " use_gmm_v2; not with moe_flat_fsdp_weights or use_ring_of_experts).",
  )
  moe_wo_fsdp_on_mlp: bool = Field(
      False,
      description=(
          "Shard RoutedMoE.wo ([experts, mlp, embed]) over FSDP on its intermediate mlp dimension instead of its"
          " embed dimension by using ('exp', 'mlp_moe_out', 'embed_moe_out') from logical_axis_rules (such as"
          " cp-as-ep, cp-as-ep-dense-no-cp, and cp-as-ep-dense-fsdp), so its backward weight-gradient"
          " reduce-scatter scatters the middle dimension like wi's. Requires logical_axis_rules that define both"
          " 'mlp_moe_out' and 'embed_moe_out', and moe_mlp_dim divisible by the 'mlp_moe_out' shard count."
      ),
  )
  moe_fsdp_grad_reduce_scatter: bool = Field(
      True,
      description=(
          "TPU only. When the per-shard FSDP slice of a RoutedMoE expert weight (wi_0, wi_1, wo) is not aligned to"
          " the TPU tile (dtype-scaled on dimension 1: 8 for float32, 16 for bfloat16/float16, 32 for 8-bit; 128 on"
          " dimension 2), all-gather the weight over FSDP inside the sparse_matmul shard_map and reduce-scatter its"
          " gradient with the FSDP dimension laid out major-most, instead of an all-reduce plus dynamic-slice of the"
          " full gathered gradient. No effect on tile-aligned weights, on GPU/CPU, or when QWAG,"
          " moe_fsdp_use_two_stage_all_gather, moe_pin_sparse_core_all_gathers or"
          " moe_pin_sparse_core_fsdp_all_gathers own the FSDP all-gather. Set False to restore the all-gather at the"
          " shard_map boundary."
      ),
  )
  use_2d_fsdp_sharding: bool = Field(
      False,
      description="Use `fsdp` and `fsdp_transpose` axes for 2D FSDP sharding.",
  )
  norm_topk_prob: bool = Field(
      False,
      description="Enable top-k probability normalization for router weights (Qwen3-specific).",
  )
  return_routed_experts: bool = Field(
      False,
      description=(
          "Record each MoE layer's routing as a `selected_experts` intermediate, returned by the "
          "decoder as `expert_indices`. Required to capture routing from inference for router replay."
      ),
  )
  float32_weight_sum: bool = Field(
      True,
      description=(
          "Controls the accumulation precision of the MoE combine reduction after GMM (the weighted sum of expert"
          " outputs by their routing weights). When True, casts operands to float32 before the combine"
          " einsum and accumulates in float32 before casting back to the model dtype."
      ),
  )
  float32_gate_logits: bool = Field(
      False,
      description=(
          "Whether to run the MoE gate (router) module before GMM in fp32 for numerical stability and routing precision."
          " This is a compute dtype, not a storage dtype: the gate kernel is still stored in `weight_dtype` and"
          " is cast at use. When True it sets the `GateLogit` compute dtype, which (1) casts the gate input"
          " activations and kernel before the projection matmul, (2) makes the emitted logits fp32, so downstream"
          " consumers such as top-k selection and the load balance loss see fp32 values, and (3) applies to the"
          " routed bias add and the score function. If a decoder block supplies separate gate inputs, those are"
          " cast as well; for gemma4 it additionally sets the router norm dtype and the router scale cast. It"
          " does not control quantization -- see `quantize_router_proj`, which governs whether the gate"
          " projection matmul is quantized. Setting both is rejected at config init, because quantizing the"
          " projection discards the fp32 operand precision."
      ),
  )
  prefuse_moe_weights: bool = Field(
      False,
      description="Whether to pre-fuse MoE weights (w0 and w1) during initialization. "
      "This enables a single FFN1 grouped GEMM in sparse MoE paths and passes fused weights directly in vllm_rpa mode.",
  )
  moe_unsliced_prefused_wi: bool = Field(
      False,
      description="When True (with prefuse_moe_weights=True and sparse_matmul=True), pass the fused wi [E, emb, 2*mlp] "
      "across shard_map as a single operand (w1_kernel=None) instead of slicing into w0/w1 and re-concatenating "
      "inside gmm_up. Requires the MLP dim of wi to be unsharded (tensor parallelism = 1).",
  )
  moe_gmm_fusion_mode: Literal["none", "swiglu_fwd", "swiglu_fwd_bwd", "full"] = Field(
      "none",
      description=(
          "TPU Tokamax GMM v2 MoE fusion mode: 'none' (disabled), 'swiglu_fwd' (fuse SwiGLU into the prefused wi "
          "forward GMM), 'swiglu_fwd_bwd' (also fuse dSwiGLU into the wo DLHS GMM via multi-output epilogue), or "
          "'full' (also compute router-weight gradients from wo's input in ring_ragged_unsort_down_projection so "
          "wo's output is never saved or recomputed in backward). Fused modes use symbolic_zeros=True custom VJPs "
          "inside shard_map and require jax.jit."
      ),
  )

  @classmethod
  def _moe_gmm_fusion_mode_none(cls, v: Any) -> Any:
    """pyconfig converts the string 'none' to None; map it back."""
    if v is None or (isinstance(v, str) and v.lower() == "none"):
      return "none"
    return v

  _validate_moe_gmm_fusion_mode_none = field_validator("moe_gmm_fusion_mode", mode="before")(_moe_gmm_fusion_mode_none)
  fuse_expert_scales: bool = Field(
      False,
      description="Whether to fuse the expert scaling factors into the expert weights. "
      "This can improve inference performance.",
  )

  @model_validator(mode="after")
  def validate_moe_fallback_topk_capacity(self) -> "MoEGeneral":
    """moe_fallback_topk_capacity is a row count: 0 (off) or positive."""
    if self.moe_fallback_topk_capacity < 0:
      raise ValueError(f"moe_fallback_topk_capacity must be >= 0, got {self.moe_fallback_topk_capacity}.")
    if self.moe_fallback_topk_capacity > 0:
      MoEGeneral._reject_unless(
          f"moe_fallback_topk_capacity={self.moe_fallback_topk_capacity}",
          [
              (not self.te_moe_block, "te_moe_block=False"),
              (not self.use_random_routing, "use_random_routing=False"),
          ],
      )
    return self

  @model_validator(mode="after")
  def validate_moe_sharding_strategy(self) -> "MoEGeneral":
    """Ensure that only one MoE FSDP sharding strategy is active at a time."""
    if (
        self.moe_pin_sparse_core_all_gathers
        or self.moe_pin_sparse_core_ep_all_gathers
        or self.moe_pin_sparse_core_fsdp_all_gathers
        or self.moe_pin_sparse_core_fsdp_all_gathers_fwd_only
    ) and getattr(self, "hardware", None) in ("gpu", "gpu_multiprocess"):
      raise ValueError(
          "SparseCore pinning for MoE all-gathers (`moe_pin_sparse_core_*`) "
          f"is not supported on GPU (got hardware={self.hardware!r})."
      )
    if (
        self.moe_pin_sparse_core_all_gathers or self.moe_pin_sparse_core_fsdp_all_gathers
    ) and self.moe_fsdp_use_two_stage_all_gather:
      raise ValueError(
          "SparseCore pinning for MoE all-gathers (`moe_pin_sparse_core_all_gathers=True`) "
          "is not supported with `moe_fsdp_use_two_stage_all_gather=True`."
      )
    active_sharding_flags = sum([self.shard_exp_on_fsdp, self.use_2d_fsdp_sharding, self.shard_embed_moe_on_fsdp])
    if active_sharding_flags > 1:
      raise ValueError(
          "Only one of shard_exp_on_fsdp, use_2d_fsdp_sharding, or "
          "shard_embed_moe_on_fsdp can be True at the same time."
      )
    return self

  # The validators of the MoE performance keys below share one form: each lists (met, requirement) pairs and
  # _reject_unless raises naming every unmet one. They read the fields of the other config mixins (sparse_matmul,
  # mlp_bias, remat_policy, the parallelism degrees, ...) directly: they run on the combined configs (MaxTextConfig
  # and RLConfig), which have all of them, so a renamed field fails loudly instead of passing the check.

  _reject_unless = staticmethod(_reject_unless)

  def _ring_of_experts_ragged_sort_requirements(self) -> list[tuple[bool, str]]:
    """What the MoE layer needs to run the ring-of-experts ragged sort."""
    return [
        (self.sparse_matmul, "sparse_matmul=True"),
        (not self.te_moe_block, "te_moe_block=False"),
        (self.use_ring_of_experts, "use_ring_of_experts=True"),
        (self.use_ragged_sort, "use_ragged_sort=True"),
    ]

  @model_validator(mode="after")
  def validate_moe_routing_index_math(self) -> "MoEGeneral":
    """moe_routing_index_math='count' needs the ring-of-experts ragged sort, the only user of these index maps."""
    if self.moe_routing_index_math != "sort":
      MoEGeneral._reject_unless(
          f"moe_routing_index_math={self.moe_routing_index_math!r}",
          self._ring_of_experts_ragged_sort_requirements(),
      )
    return self

  @model_validator(mode="after")
  def validate_ragged_unsort_spread_masked_indices(self) -> "MoEGeneral":
    """The spread only changes the count-index unsort gather of a packed SparseCore buffer; elsewhere it is a no-op."""
    if self.ragged_unsort_spread_masked_indices:
      MoEGeneral._reject_unless(
          "ragged_unsort_spread_masked_indices=True",
          MoEGeneral._ring_of_experts_ragged_sort_requirements(self)
          + [
              (self.moe_routing_index_math == "count", "moe_routing_index_math='count'"),
              (self.ragged_buffer_factor > 0, "ragged_buffer_factor > 0 (a packed buffer)"),
              (not self.moe_tc_ragged_sort, "moe_tc_ragged_sort=False (the SparseCore unsort)"),
          ],
      )
    return self


class MoEKernels(BaseModel):
  """Configuration for MoE-specific kernels like Megablox."""

  megablox: bool = Field(
      True,
      description="Whether to use Megablox kernels for MoE. Automatically disabled when hardware='cpu'.",
  )
  sparse_matmul: bool = Field(True, description="Whether to use sparse matmul kernels for MoE.")

  wi_tile_fwd_batch_seq: int = Field(
      512,
      description="forward pass tiling dimension for batch/sequence in GMM for wi.",
  )
  wi_tile_fwd_embed_dim: int = Field(1024, description="forward pass tiling dimension for embedding in GMM for wi.")
  wi_tile_fwd_mlp_dim: int = Field(1024, description="forward pass tiling dimension for MLP in GMM for wi.")
  wi_tile_fwd_rhs_buffer_count: int = Field(
      0,
      description=(
          "VMEM pipeline buffer count for RHS weights in the Tokamax GMM v2 wi forward kernel. "
          "0 leaves the default dispatch route and kernel buffer count (3) untouched. Any value >= 2 "
          "(including 3) routes wi forward through upstream Tokamax gmm_v2 with that explicit "
          "TileSizes.rhs_buffer_count (e.g., 2 for double-buffering so full-width wi_tile_fwd_mlp_dim fits in VMEM). "
          "Requires non-GPU hardware, sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True, "
          "use_gmm_v2_heuristic_tiling=False, num_moe_emb_chunks=0, and moe_use_fused_gmm3d=False."
      ),
  )
  moe_transpose_wo_drhs: bool = Field(
      False,
      description=(
          "Emit dW_o^T [E_local, emb, mlp] directly from upstream Tokamax tgmm_v2(..., transpose_out=True) "
          "in the RoutedMoE down-projection backward pass so FSDP reduce-scatter runs along axis 1 (emb) "
          "without a full-size pre-scatter HBM transpose copy, then swaps axes (1, 2) only on the 1/FSDP shard. "
          "Activates when the per-FSDP-shard embed size is sublane-aligned (multiple of 16 for bf16/fp16, "
          "8 for fp32) and falls back to the default FSDP reduce-scatter path otherwise. Requires non-GPU hardware, "
          "sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True, use_gmm_v2_heuristic_tiling=False, "
          "use_qwix_quantization=True when quantization is enabled, quantization != 'serve_fp8_weight', "
          "and standard 3D wo sharding without QWAG on embed_moe."
      ),
  )
  eval_wi_tile_fwd_batch_seq: int = Field(
      512,
      description="evaluation forward pass tiling dimension for batch/sequence in GMM for wi.",
  )
  eval_wi_tile_fwd_embed_dim: int = Field(
      1024, description="evaluation forward pass tiling dimension for embedding in GMM for wi."
  )
  eval_wi_tile_fwd_mlp_dim: int = Field(
      1024, description="evaluation forward pass tiling dimension for MLP in GMM for wi."
  )
  wi_tile_dlhs_batch_seq: int = Field(
      512,
      description="bwd pass dlhs tiling dimension for batch/sequence in GMM for wi.",
  )
  wi_tile_dlhs_embed_dim: int = Field(1024, description="bwd pass dlhs tiling dimension for embedding in GMM for wi.")
  wi_tile_dlhs_mlp_dim: int = Field(1024, description="bwd pass dlhs tiling dimension for MLP in GMM for wi.")
  wi_tile_drhs_batch_seq: int = Field(
      512,
      description="bwd pass drhs tiling dimension for batch/sequence in GMM for wi.",
  )
  wi_tile_drhs_embed_dim: int = Field(1024, description="bwd pass drhs tiling dimension for embedding in GMM for wi.")
  wi_tile_drhs_mlp_dim: int = Field(1024, description="bwd pass drhs tiling dimension for MLP in GMM for wi.")
  wo_tile_fwd_batch_seq: int = Field(
      512,
      description="forward pass tiling dimension for batch/sequence in GMM for wo.",
  )
  wo_tile_fwd_embed_dim: int = Field(1024, description="forward pass tiling dimension for embedding in GMM for wo.")
  wo_tile_fwd_mlp_dim: int = Field(1024, description="forward pass tiling dimension for MLP in GMM for wo.")
  eval_wo_tile_fwd_batch_seq: int = Field(
      512,
      description="evaluation forward pass tiling dimension for batch/sequence in GMM for wo.",
  )
  eval_wo_tile_fwd_embed_dim: int = Field(
      1024, description="evaluation forward pass tiling dimension for embedding in GMM for wo."
  )
  eval_wo_tile_fwd_mlp_dim: int = Field(
      1024, description="evaluation forward pass tiling dimension for MLP in GMM for wo."
  )
  wo_tile_dlhs_batch_seq: int = Field(
      512,
      description="bwd pass dlhs tiling dimension for batch/sequence in GMM for wo.",
  )
  wo_tile_dlhs_embed_dim: int = Field(1024, description="bwd pass dlhs tiling dimension for embedding in GMM for wo.")
  wo_tile_dlhs_mlp_dim: int = Field(1024, description="bwd pass dlhs tiling dimension for MLP in GMM for wo.")
  wo_tile_drhs_batch_seq: int = Field(
      512,
      description="bwd pass drhs tiling dimension for batch/sequence in GMM for wo.",
  )
  wo_tile_drhs_embed_dim: int = Field(1024, description="bwd pass drhs tiling dimension for embedding in GMM for wo.")
  wo_tile_drhs_mlp_dim: int = Field(1024, description="bwd pass drhs tiling dimension for MLP in GMM for wo.")

  merge_gating_gmm: bool = Field(False, description="whether to merge the two gating gmm kernels into one.")

  num_moe_emb_chunks: int = Field(
      0, description="Number of chunks for overlapping token all-gather and GMM computation along embedding dimension."
  )

  # tokamax gmm
  use_tokamax_gmm: bool = Field(
      False,
      description="Whether to use the Tokamax library for GMM kernel implementation.",
  )

  use_gmm_v2: bool = Field(
      False,
      description="Whether to use Tokamax GMM v2 for MoE kernel.",
  )

  use_te_grouped_gemm: bool = Field(
      False,
      description=(
          "Whether to use TransformerEngine grouped_dense for sparse MoE grouped GEMM on GPU. "
          "Incompatible with megablox and use_tokamax_gmm; quantization is not supported yet. "
          "Supports multiple local GPUs per process when TE v2 grouped GEMM is available "
          "(unquantized bfloat16 on SM90-SM110 with cuBLAS 13.3+, or 13.4+ on SM90); otherwise "
          "TE v1 requires one local device per process because it copies group_sizes D2H and "
          "deadlocks in single-process multi-device shard_map."
      ),
  )

  use_gmm_v2_heuristic_tiling: bool = Field(
      False,
      description="Whether to use the heuristic tiling from Tokamax GMM v2, when use_gmm_v2=true.",
  )

  @model_validator(mode="after")
  def validate_wi_tile_fwd_rhs_buffer_count(self) -> "MoEKernels":
    """Validates wi_tile_fwd_rhs_buffer_count range and GMM v2 prerequisites."""
    buf = self.wi_tile_fwd_rhs_buffer_count
    if buf < 0 or buf == 1:
      raise ValueError(f"wi_tile_fwd_rhs_buffer_count must be 0 (kernel default) or >= 2, got {buf}.")
    if buf >= 2:
      _reject_unless(
          f"wi_tile_fwd_rhs_buffer_count={buf}",
          [
              (self.hardware not in ("gpu", "gpu_multiprocess"), "hardware not in ('gpu', 'gpu_multiprocess')"),
              (self.sparse_matmul, "sparse_matmul=True"),
              (self.use_tokamax_gmm, "use_tokamax_gmm=True"),
              (self.use_gmm_v2, "use_gmm_v2=True"),
              (not self.use_gmm_v2_heuristic_tiling, "use_gmm_v2_heuristic_tiling=False"),
              (not self.use_te_grouped_gemm, "use_te_grouped_gemm=False"),
              (not self.te_moe_block, "te_moe_block=False"),
              (not self.moe_use_fused_gmm3d, "moe_use_fused_gmm3d=False"),
              (not self.moe_gmm_v2_tail_chunks, "moe_gmm_v2_tail_chunks=False"),
              (self.num_moe_emb_chunks == 0, "num_moe_emb_chunks=0"),
              (not self.use_batch_split_schedule, "use_batch_split_schedule=False"),
              (
                  self.attention not in ("vllm_rpa", "vllm_batched_rpa"),
                  "attention not in ('vllm_rpa', 'vllm_batched_rpa')",
              ),
          ],
      )
    return self

  @model_validator(mode="after")
  def validate_moe_transpose_wo_drhs(self) -> "MoEKernels":
    """Validates moe_transpose_wo_drhs prerequisites (standard 3D wo on Tokamax GMM v2 without QWAG)."""
    if self.moe_transpose_wo_drhs:
      _reject_unless(
          "moe_transpose_wo_drhs=True",
          [
              (self.hardware not in ("gpu", "gpu_multiprocess"), "hardware not in ('gpu', 'gpu_multiprocess')"),
              (self.sparse_matmul, "sparse_matmul=True"),
              (self.use_tokamax_gmm, "use_tokamax_gmm=True"),
              (self.use_gmm_v2, "use_gmm_v2=True"),
              (not self.use_gmm_v2_heuristic_tiling, "use_gmm_v2_heuristic_tiling=False"),
              (not self.use_te_grouped_gemm, "use_te_grouped_gemm=False"),
              (not self.te_moe_block, "te_moe_block=False"),
              (not self.moe_wo_fsdp_on_mlp, "moe_wo_fsdp_on_mlp=False"),
              (not self.shard_exp_on_fsdp, "shard_exp_on_fsdp=False"),
              (not self.use_2d_fsdp_sharding, "use_2d_fsdp_sharding=False"),
              (not self.moe_flat_fsdp_weights, "moe_flat_fsdp_weights=False"),
              (not self.moe_accumulate_chunk_wgrad, "moe_accumulate_chunk_wgrad=False"),
              (not self.moe_fsdp_use_two_stage_all_gather, "moe_fsdp_use_two_stage_all_gather=False"),
              (not self.moe_use_fused_gmm3d, "moe_use_fused_gmm3d=False"),
              (not self.prefetch_fsdp_weights, "prefetch_fsdp_weights=False"),
              (not self.use_batch_split_schedule, "use_batch_split_schedule=False"),
              (not self.fp8_moe, "fp8_moe=False"),
              (self.expert_replicas_per_device == 0, "expert_replicas_per_device=0"),
              (
                  self.attention not in ("vllm_rpa", "vllm_batched_rpa"),
                  "attention not in ('vllm_rpa', 'vllm_batched_rpa')",
              ),
              (
                  not self.quantization or self.use_qwix_quantization,
                  (
                      "use_qwix_quantization=True when quantization is enabled"
                      " (non-Qwix quantization builds a GMM rule without bwd_qtype)"
                  ),
              ),
              (self.quantization != QuantizationType.SERVE_FP8_WEIGHT, "quantization != 'serve_fp8_weight'"),
              (
                  not (self.quantization and self.use_qwix_quantization and self.shard_embed_moe_on_fsdp),
                  "no Qwix QWAG gather on embed_moe (disable shard_embed_moe_on_fsdp or Qwix quantization)",
              ),
          ],
      )
    return self


class DeepSeekMoE(BaseModel):
  """Configuration specific to DeepSeek-style MoE layers."""

  first_num_dense_layers: NonNegativeInt = Field(0, description="Number of initial dense layers in the model.")
  shared_experts: NonNegativeInt = Field(0, description="Number of shared experts.")
  routed_scaling_factor: float = Field(1.0, description="Scaling factor for routing scores.")
  routed_score_func: str = Field("", description="Scoring function for routing (e.g., 'softmax', 'sigmoid').")
  routed_bias: bool = Field(False, description="Whether to add a bias term for routing.")
  routed_bias_update_rate: float = Field(0.0, description="Update rate applied to the router bias term.")
  defer_small_all_reduces: bool = Field(
      False,
      description="Ring-of-experts sparse_matmul only: drop the per-layer all-reduces of the routed-bias expert counts"
      " from the scanned layer. Each MoE layer emits its local partial counts, the scan stacks them, and loss_fn"
      " reduces the stacked array once after the layer loop (one all-reduce). Same sums as the per-layer path. (The"
      " token-overflow flag of moe_dropless_fallback='step' is already reduced once per step without this flag.)",
  )
  log_moe_bias_norms: bool = Field(False, description="Whether to log the norms of MoE router biases.")
  log_step_diagnostics: bool = Field(
      False,
      description="Append to every training step's log line: pre-clip and post-clip global grad norm, param norm,"
      " max |grad|, the routed-bias checksum (sum over MoE layers of sum(bias)), the number of nonzero routed-bias"
      " update entries and the MoE overflow flag.",
  )
  mlp_bias: bool = Field(
      False,
      description="Whether to add a learnable bias for MLP matmul, "
      "and originally implemented to support the GPT-OSS model architecture",
  )
  n_routing_groups: int = Field(-1, description="Number of groups for routing, disabled by default.")
  first_num_hash_layers: int = Field(
      0,
      description="Number of hash routing layers, used in DeepSeek V4 (0 means disabled).",
  )
  topk_routing_group: int = Field(-1, description="Number of top groups to route inputs to.")
  use_batch_split_schedule: bool = Field(
      False,
      description="Whether to split batch into micro-batches to hide communications that yields performance benefits.",
  )
  batch_split_factor: int = Field(
      1,
      description="Factor by which to split the batch into micro-batches. Only used if use_batch_split_schedule is True.",
  )
  use_lineage: bool = Field(
      False,
      description="Whether to use Lineage DeepSeek-V3 execution.",
  )
  lineage_quantization: Literal[
      "none",
      "fp8_full",
      "fp8_full_splash_qk",
      "fp8_full_splash_qk_e3",
      "fp8_full_combine_per_hop",
      "fp8_full_splash_qk_e3_combine_per_hop",
  ] = Field(
      "none",
      description="Quantization of the Lineage sparse-layer routed experts and MLA. Only used if use_lineage is True.",
  )

  @classmethod
  def _lineage_quantization_none(cls, v: Any) -> Any:
    """pyconfig converts the string "none" to None; map it back."""
    return "none" if v is None else v

  # Manually apply the field_validator decorator outside of the class definition to avoid pytype issues
  _validate_lineage_quantization = field_validator("lineage_quantization", mode="before")(_lineage_quantization_none)
  lineage_expert_permutation: None | Literal["lpt"] = Field(
      None,
      description=(
          "Per-layer expert permutation algorithm for the Lineage sparse and MTP layers (see `dsv3.dsv3`'s"
          " `expert_permutation`). None disables expert shuffling. 'lpt' computes each step's permutation on device"
          " from the previous step's per-expert token counts with `dsv3_expert_shuffle.lpt_expert_permutation`; the"
          " first step uses the identity."
      ),
  )
  lineage_diag_band_skip: bool = Field(
      True,
      description="Enable row-band diagonal skip in Lineage Splash attention.",
  )
  lineage_dq_reduction_steps: int = Field(
      1,
      description=("Lineage dkv dq reduction steps: 1 for VMEM reduction, 0 for None."),
  )


class Ming(BaseModel):
  """Configuration specific to inclusionAI Ming (BailingMoeV3) models with Kimi Delta Attention."""

  kda_lower_bound: float = Field(
      -5.0,
      description="Lower bound of the KDA forget gate in log space: g = lower_bound * sigmoid(exp(A_log) * (f + dt_bias)).",
  )
  ming_audio_chunk_size: int = Field(
      3000, description="Number of mel frames per independent whisper audio-encoder chunk (30 s at 100 frames/s)."
  )
  ming_norm_audio_embeds: bool = Field(
      True, description="L2-normalize the projected audio embeddings (norm_query_embeds)."
  )
  # Talker (text -> speech, `audio_decoder_block: ming_talker`): Qwen2 LLM (decoder) + `MingTalker` in `maxtext.models.ming`.
  ming_talker_latent_dim: int = Field(64, description="AudioVAE latent channels predicted per talker step.")
  ming_talker_patch_size: int = Field(1, description="Latents generated per talker step (`patch_size`).")
  ming_talker_history_patch_size: int = Field(1, description="Previous latents fed to the CFM DiT.")
  ming_talker_speaker_dim: int = Field(192, description="CAM++ speaker embedding size (`spk_head` input).")
  ming_talker_dit_hidden_size: int = Field(1024, description="CFM DiT hidden size (`flowmodel.hidden_size`).")
  ming_talker_dit_num_layers: int = Field(8, description="CFM DiT depth.")
  ming_talker_dit_num_heads: int = Field(16, description="CFM DiT attention heads.")
  ming_talker_dit_mlp_ratio: int = Field(4, description="CFM DiT MLP expansion ratio.")
  ming_talker_aggregator_hidden_size: int = Field(1024, description="Aggregator hidden size.")
  ming_talker_aggregator_num_layers: int = Field(8, description="Aggregator depth.")
  ming_talker_aggregator_num_heads: int = Field(16, description="Aggregator attention heads.")
  ming_talker_aggregator_mlp_ratio: int = Field(4, description="Aggregator MLP expansion ratio.")
  ming_talker_cfm_steps: int = Field(10, description="Euler steps of the flow-matching sampler (`steps`).")
  ming_talker_cfg_strength: float = Field(2.0, description="Classifier-free guidance scale (`cfg`).")
  ming_talker_sigma: float = Field(0.25, description="SDE noise scale of the sampler (`sigma`).")
  ming_talker_temperature: float = Field(0.0, description="SDE temperature of the sampler; 0 = deterministic ODE.")
  ming_talker_min_steps: int = Field(4, description="Talker steps before the stop head may end a fragment.")
  ming_talker_stop_threshold: float = Field(0.5, description="Stop when the stop-head probability exceeds this.")
  ming_talker_ip_name: str = Field("灵小柔", description="Voice (`IP`) name of the assistant-side instruction.")
  ming_talker_language: str = Field("", description="Optional target language id; empty/zh/en add no prompt line.")
  ming_talker_max_fragment_length: int = Field(50, description="Approximate characters per synthesized fragment.")
  ming_vae_hidden_size: int = Field(896, description="AudioVAE decoder backbone hidden size.")
  ming_vae_num_layers: int = Field(24, description="AudioVAE decoder backbone layers.")
  ming_vae_num_heads: int = Field(14, description="AudioVAE decoder attention heads.")
  ming_vae_num_kv_heads: int = Field(2, description="AudioVAE decoder key/value heads.")
  ming_vae_mlp_dim: int = Field(4864, description="AudioVAE decoder SwiGLU intermediate size.")
  ming_vae_sliding_window: int = Field(64, description="AudioVAE decoder causal sliding-window size.")
  ming_vae_rope_theta: float = Field(1_000_000.0, description="AudioVAE decoder RoPE theta.")
  ming_vae_rms_norm_eps: float = Field(1e-6, description="AudioVAE decoder RMSNorm epsilon.")
  ming_vae_patch_size: int = Field(4, description="Linear upsampling factor from latents to ISTFT frames.")
  ming_vae_hop_length: int = Field(882, description="ISTFT hop length (n_fft = 4 * hop).")
  ming_vae_sample_rate: int = Field(44100, description="Output waveform sample rate.")


class MuseSpark(BaseModel):
  """Configuration specific to Meta Muse-Spark models."""

  muse_spark_post_norm_eps: float = Field(
      1.0e-8,
      description="Epsilon for Muse-Spark post-attention, post-expert, and post-feedforward RMSNorm layers.",
  )
  muse_spark_qk_scale_factor: float = Field(
      5.4730064863875,
      description="Multiplicative scale factor applied to query after scaleless QK RMSNorm.",
  )
  muse_spark_output_multiplier: float = Field(
      0.17677669529663687,
      description="Multiplicative scale factor applied to MoE router logits and final output head logits.",
  )
  muse_spark_residual_gate_temperature: float = Field(
      0.3,
      description="Temperature scaling factor for learnable Muse-Spark residual gates.",
  )
  muse_spark_moe_num_token_chunks: PositiveInt = Field(
      1,
      description=(
          "With expert parallelism, split each device's tokens into this many sequential chunks so the expert-parallel"
          " collectives of one chunk overlap the grouped matmuls of the previous one. Must divide the per-device token"
          " count. 1 disables chunking."
      ),
  )


class Qwen3Next(BaseModel):
  """Configuration specific to Qwen3-Next models with Gated Delta Net."""

  gdn_conv_kernel_dim: int = Field(4, description="Kernel size for the 1D convolution in the Gated Delta Net.")
  gdn_key_head_dim: int = Field(128, description="Head dimension for the key/query in the Gated Delta Net.")
  gdn_value_head_dim: int = Field(128, description="Head dimension for the value in the Gated Delta Net.")
  gdn_num_key_heads: int = Field(16, description="Number of key/query heads in the Gated Delta Net.")
  gdn_num_value_heads: int = Field(32, description="Number of value heads in the Gated Delta Net.")
  gdn_chunk_size: int = Field(
      64,
      description="Chunk size for the parallel scan algorithm in the Gated Delta Net.",
  )
  use_qk_norm_in_gdn: bool = Field(
      True,
      description="Whether to apply L2 normalization to query and key tensors inside the Gated Delta Rule kernel.",
  )
  gdn_cp_mode: Literal["auto", "head", "seq"] = Field(
      "auto",
      description=(
          "Context parallelism mode for Gated Delta Net: 'seq' shards the sequence with cross-rank state "
          "composition, 'head' transposes via all-to-all to shard key/value head groups across context ranks, "
          "and 'auto' selects automatically."
      ),
  )
  gdn_float32_compute: bool = Field(
      False,
      description=(
          "Train mode, jax (non-Tokamax) Gated Delta Net only: compute beta and the chunked delta rule (L2 norm, "
          "query scaling, WY recurrence) in float32 instead of `dtype`, matching the HF reference and the "
          "tpu_inference Pallas GDN kernel for trainer/rollout logprob parity. Uses more activation memory."
      ),
  )
  use_tokamax_gdn: bool = Field(
      False,
      description="Whether to use the Tokamax Gated Delta Net kernel for GDN layers.",
  )
  gdn_two_pass_bf16: bool = Field(
      False,
      description=(
          "Whether to refine the bfloat16 triangular inverse with one Newton-Schulz residual step and keep "
          "chunk WY/state intermediates in float32 in the Tokamax Mosaic TPU Gated Delta Net kernel."
      ),
  )
  gdn_pin_in_proj_output_layout: bool = Field(
      True,
      description=(
          "Whether to pin the GatedDeltaNet in_proj_qkvz output to row-major XLA layout under paged-state serving "
          "to avoid materializing a transposed copy of the projection kernel."
      ),
  )
  gdn_in_proj_kernel_order: bool = Field(
      False,
      description=(
          "Whether to permute GatedDeltaNet in_proj_qkvz columns to flat [q | k | v | z] order in training so qkv "
          "and z share one kernel gather and skip per-head splitting."
      ),
  )
  gdn_out_proj_token_minor: bool = Field(
      False,
      description="Whether to constrain the GatedDeltaNet out_proj input to token-minor (0, 2, 1) layout in training.",
  )
  gdn_gated_norm_layout: Literal["auto", "natural", "natural_fwd_bwd", "token_minor"] = Field(
      "auto",
      description=(
          "Memory layout constraint around Qwen3NextRMSNormGated when gdn_out_proj_token_minor=True: "
          "'auto', 'natural', 'natural_fwd_bwd', or 'token_minor'."
      ),
  )
  gdn_fp8_projections: bool = Field(
      False,
      description="Whether to run GatedDeltaNet in_proj_qkvz and out_proj as dynamic-absmax FP8 matmuls in training.",
  )
  gdn_mamba_block_size: int = Field(
      0,
      description=(
          "Tokens per mamba block when serving under vLLM with mamba prefix caching "
          '("align" mode). Set by the vLLM adapter from cache_config.mamba_block_size; '
          "0 means the recurrent state is addressed by a resident per-request slot "
          "instead of by block id."
      ),
  )
  partial_rotary_factor: float = Field(1.0, description="The ratio of dimension to apply ROPE on")


class Qwen3_8FlashNext(BaseModel):
  """Configuration specific to Qwen3.8-Flash-Next models."""

  hc_count: int = Field(4, description="Number of streams in hyper-connections.")
  hc_lowrank: int = Field(320, description="Bottleneck dimension in hyper-connections.")
  index_n_heads: int = Field(4, description="Number of query heads in QSA Indexer.")
  index_kv_heads: int = Field(1, description="Number of key/value heads in QSA Indexer.")
  index_head_dim: int = Field(128, description="Head dimension for QSA Indexer.")
  index_select_block_size: int = Field(4, description="Block compression size for QSA Indexer.")
  index_select_budget: int = Field(2048, description="Token budget for QSA Indexer.")
  gdn_output_gate_activation: str = Field(
      "sigmoid", description="Output gate activation function for GDN linear attention."
  )
  gdn_chunk_inverse: Literal["solve", "block_doubling"] = Field(
      "block_doubling",
      description=(
          "GDN chunk-matrix inverse (Qwen3-Next, Qwen3.5, Qwen3.8). 'block_doubling' (default) builds the exact"
          " inverse from MXU matmuls via bottom-up block doubling (TPU-friendly; stable in float32 even for"
          " correlated keys with weak decay); 'solve' uses jax.scipy.linalg.solve_triangular as the reference path."
      ),
  )
  gdn_kernel_backend: Literal["auto", "tokamax", "jax"] = Field(
      "auto",
      description=(
          "Qwen3.8 GDN training-prefill execution backend (single-step decode and stateful calls always use the"
          " JAX path): 'auto' (default) dispatches to Tokamax Mosaic TPU on TPU gen >= 6 when"
          " tokamax.ops.gated_delta_net is available and falls back to pure-JAX chunked GDN elsewhere;"
          " 'tokamax' fails closed if Tokamax TPU GDN cannot run; 'jax' forces the pure-JAX chunked GDN path."
      ),
  )
  qsa_indexer_mask: Literal["gather", "reshape"] = Field(
      "gather",
      description=(
          "Qwen3.8 QSA indexer mask construction: 'gather' uses per-token take_along_axis, 'reshape' uses"
          " broadcast/reshape expansion plus a gather-free one-hot contraction when segment ids are present."
      ),
  )
  qsa_attention_kernel: Literal["dense", "flash"] = Field(
      "dense",
      description=(
          "Qwen3.8 QSA attention kernel: 'dense' materializes the full score matrix; 'flash' dispatches through"
          " Tokamax Splash Attention when s <= index_select_budget and tiled block-sparse FlashAttention with a"
          " 32-bit packed block bitmap when s > index_select_budget."
      ),
  )
  use_ple_layer: bool = Field(False, description="Whether to use Per-Layer Embedding (PLE).")
  ple_layer_id: int = Field(
      1, description="0-indexed layer where PLE is applied (corresponds to HF 1-indexed ple_layer_ids=[2])."
  )
  ple_embed_dim: int = Field(
      2560, description="Embedding dimension of the PLE layer (HF ple_embed_dim; HF defaults it to hidden_size)."
  )
  ple_conv_kernel_size: int = Field(4, description="Kernel size for PLE 1D convolution.")
  ngram_size: int = Field(3, description="N-gram window size for PLE.")
  heads_per_ngram: int = Field(8, description="Number of hash heads per n-gram in PLE.")
  ngram_vocab_size_base: int = Field(20_000_000, description="Base n-gram vocabulary size for PLE.")
  make_ngram_vocab_size_divisible_by: int = Field(
      128, description="Alignment divisor for per-head n-gram vocab sizes in PLE."
  )
  split_ngram_parts: int = Field(128, description="Number of embedding shards for PLE.")
  ple_seed: int = Field(1234, description="Hash seed for PLE n-gram hashing.")
  ple_eos_token_id: int = Field(248044, description="EOS token ID used for PLE n-gram boundary resets (HF eos_token_id).")


class KimiK3(BaseModel):
  """Configuration specific to Kimi-K3 models.

  `moe_intermediate_size` / `num_shared_experts` mirror the HF names the Kimi-K3 layers read;
  the generic MoE code reads `base_moe_mlp_dim` / `shared_experts`. When set (not None), each
  must equal its generic twin, so overriding only one of a pair fails loudly instead of
  leaving the other stale. Unset is `None` (so an explicit 0 is still validated), and
  `shared_intermediate_size`, when set, must equal `moe_intermediate_size * num_shared_experts`.
  """

  attn_res_block_size: PositiveInt = Field(12, description="Attention residual block interval.")
  full_attn_layers: list[NonNegativeInt] = Field(
      default_factory=list,
      description="0-indexed decoder layers that use full (MLA) attention; all others use KDA linear attention.",
  )
  routed_expert_hidden_size: NonNegativeInt = Field(0, description="Routed expert projection size for latent MoE.")
  shared_intermediate_size: NonNegativeInt | None = Field(
      None,
      description="Shared expert intermediate size for latent MoE; must equal moe_intermediate_size * num_shared_experts.",
  )
  moe_intermediate_size: NonNegativeInt | None = Field(
      None, description="Routed expert intermediate size read by the Kimi-K3 layers; must equal base_moe_mlp_dim if set."
  )
  num_shared_experts: NonNegativeInt | None = Field(
      None, description="Shared expert count read by the Kimi-K3 layers; must equal shared_experts if set."
  )
  short_conv_kernel_size: PositiveInt = Field(4, description="Kernel size for the KDA short convolution.")
  kda_gate_lower_bound: Optional[float] = Field(
      -5.0,
      lt=0.0,
      description=(
          "KDA decay-gate lower bound (must be negative). When set, the gate is the bounded sigmoid "
          "`lb * sigmoid(exp(A_log) * (g + dt_bias))` (as in fla); None selects the softplus gate."
      ),
  )
  kda_chunk_size: int = Field(64, gt=0, description="Chunk size of the KDA chunked (WY) prefill/train core.")
  kda_compute_dtype: Literal["float32", "bfloat16"] = Field(
      "float32",
      description=(
          "Precision of the KDA q/k/v inputs to the core (and of the q/k L2-norm). The decay gate, its "
          "cumsum, the chunked WY solve and the recurrent state are always float32, as in fla. The output "
          "is cast back to `dtype`."
      ),
  )
  kda_kernel: Literal["jax", "tokamax"] = Field(
      "jax",
      description=(
          "KDA chunked core for train/prefill. 'jax' is the in-tree chunked WY scan; 'tokamax' calls "
          "`tokamax.ops.kimi_delta_attention` (fused gate + q/k L2-norm, custom VJP, varlen segments)."
      ),
  )
  kda_tokamax_implementation: Literal["auto", "mosaic", "xla_chunked", "xla"] = Field(
      "auto",
      description=(
          "tokamax KDA backend when kda_kernel='tokamax'. 'auto' tries the Pallas Mosaic kernel (TPU v6+) "
          "and falls back to the pure-JAX chunked kernel ('xla_chunked'); 'xla' is the recurrent reference."
      ),
  )
  kda_tokamax_remat_safe: bool = Field(
      True,
      description=(
          "With kda_kernel='tokamax', disable the kernel's debug-only `checkify` input check (process-wide). "
          "The check is an effect, and JAX never rematerializes effectful ops, so with it every KDA layer "
          "saves its f32 kernel residuals/output regardless of remat_policy (and lax.scan stacks them)."
      ),
  )
  kda_max_num_segments: int = Field(
      0,
      description=(
          "With kda_kernel='tokamax' in training, a positive value passes `decoder_segment_ids` to the "
          "kernel so the recurrent state resets at packed-document boundaries; it is the static upper "
          "bound on documents per sequence (each costs up to chunk_size-1 padded tokens). 0 ignores "
          "segment ids (state carries across packed documents, like kda_kernel='jax')."
      ),
  )

  @model_validator(mode="after")
  def validate_kimi_k3_alias_pairs(self):
    """Rejects a Kimi-K3 HF-named field that disagrees with its generic MaxText twin."""
    for kimi_name, generic_name in (
        ("moe_intermediate_size", "base_moe_mlp_dim"),
        ("num_shared_experts", "shared_experts"),
    ):
      kimi_value = getattr(self, kimi_name)
      generic_value = getattr(self, generic_name, None)
      if kimi_value is not None and generic_value is not None and kimi_value != generic_value:
        raise ValueError(f"{kimi_name}={kimi_value} must equal {generic_name}={generic_value}; override both together.")
    if self.shared_intermediate_size is not None:
      if self.moe_intermediate_size is None or self.num_shared_experts is None:
        raise ValueError("shared_intermediate_size requires moe_intermediate_size and num_shared_experts to be set.")
      expected = self.moe_intermediate_size * self.num_shared_experts
      if self.shared_intermediate_size != expected:
        raise ValueError(
            f"shared_intermediate_size={self.shared_intermediate_size} must equal moe_intermediate_size * "
            f"num_shared_experts = {self.moe_intermediate_size} * {self.num_shared_experts} = {expected}."
        )
    return self


class Muir(BaseModel):
  """Configuration specific to Muir linear attention models."""

  muir_chunk_size: PositiveInt = Field(
      256,
      description="Chunk size C for the chunkwise Muir recurrence (128 or 256 for the Pallas/Mosaic TPU backend).",
  )
  muir_conv_kernel_size: PositiveInt = Field(
      4,
      description="Causal depthwise 1D short convolution window size on fused QKV.",
  )
  muir_rank_fb: PositiveInt = Field(
      64,
      description="Per-gate low-rank bottleneck dimension for retention (f) and erase (b) gates.",
  )
  muir_rank_gwq: PositiveInt = Field(
      128,
      description="Per-gate low-rank bottleneck dimension for output (g), write (w), and query-gain (q) gates.",
  )
  muir_backend: Literal["auto", "mosaic_tpu", "xla_chunked", "xla"] = Field(
      "auto",
      description=(
          "Muir recurrence backend: 'auto' selects VMEM-fused 'mosaic_tpu' on TPU and 'xla_chunked' on CPU/GPU."
      ),
  )
  muir_rematerialize_in_kernel: bool = Field(
      False,
      description=(
          "When True under mosaic_tpu, recompute intra-chunk inverse blocks and inter-chunk carries in backward "
          "instead of saving forward HBM residuals."
      ),
  )


# ----------------------------------------------------------------------------
# Default Mesh Axes, Data Sharding, and Logical Axis Rules
# ----------------------------------------------------------------------------

DEFAULT_MESH_AXES: list[str] = [
    "diloco",
    "data",
    "stage",
    "fsdp",
    "fsdp_transpose",
    "context",
    "context_usp_ulysses",
    "context_autoregressive",
    "tensor",
    "tensor_sequence",
    "expert",
    "autoregressive",
]

DEFAULT_DATA_SHARDING: list[list[str]] = [
    [
        "data",
        "stage",
        "fsdp",
        "fsdp_transpose",
        "context",
        "context_usp_ulysses",
        "context_autoregressive",
        "tensor",
        "tensor_sequence",
        "expert",
        "autoregressive",
    ]
]

DEFAULT_LOGICAL_AXIS_RULES: list[list] = [
    ["circular_repeats", []],
    # ==========================================
    # Vocabulary Embedding
    # ==========================================
    # Vocab Activations
    ["activation_embed_and_logits_batch", ["data", "stage", "fsdp", "fsdp_transpose", "expert"]],
    [
        "activation_embed_and_logits_batch_sequence",
        ["data", "stage", "fsdp", "fsdp_transpose", "context", "context_usp_ulysses", "expert"],
    ],
    ["activation_vocab", ["tensor", "tensor_sequence"]],
    ["activation_vocab", ["tensor"]],
    ["activation_vocab", "tensor_sequence"],
    # Vocab Weights
    ["vocab", ["tensor", "tensor_sequence", "autoregressive"]],
    ["embed_vocab", ["fsdp", "fsdp_transpose", "context", "context_usp_ulysses", "expert"]],
    # The four rules below are only used when lm_head_fsdp_as_vocab_tp is on; they rotate the
    # untied LM head off its embed dimension and onto its vocab dimension, so the FSDP axes
    # gather the hidden state (batch x length x embed) instead of the kernel (embed x vocab).
    ["activation_embed_and_logits_batch_no_fsdp", ["data", "stage", "expert"]],
    ["activation_vocab_fsdp", ["tensor", "tensor_sequence", "fsdp", "fsdp_transpose"]],
    ["vocab_fsdp", ["tensor", "tensor_sequence", "autoregressive", "fsdp", "fsdp_transpose"]],
    ["embed_vocab_replicated", []],
    # ==========================================
    # Attention
    # ==========================================
    # Attention Activations
    ["activation_batch_attn", ["data", "fsdp", "fsdp_transpose", "expert"]],
    ["activation_input_length_attn", ["tensor_sequence", "context"]],
    ["activation_heads", ["tensor", "tensor_sequence", "autoregressive"]],
    ["activation_kv_heads", ["tensor", "tensor_sequence"]],
    ["activation_length_attn", ["context", "context_usp_ulysses"]],
    ["activation_q_length", ["context", "context_usp_ulysses"]],
    ["activation_kv_length", []],
    ["activation_embed_attn", ["tensor"]],
    ["activation_kv", ["tensor", "tensor_sequence"]],
    ["activation_kv_batch", ["data", "fsdp", "fsdp_transpose", "expert"]],
    ["activation_kv_head_dim", ["tensor", "tensor_sequence"]],
    # Attention Weights
    ["heads", ["tensor", "tensor_sequence", "autoregressive"]],
    ["q_heads", ["tensor", "tensor_sequence", "autoregressive"]],
    ["kv_heads", ["tensor", "tensor_sequence", "autoregressive"]],
    ["qkv", []],
    ["kv", []],
    ["kv_head_dim", []],
    ["q_lora", ["fsdp", "fsdp_transpose", "context", "context_usp_ulysses", "expert"]],
    ["q_lora", ["fsdp", "context", "context_usp_ulysses", "expert"]],
    ["q_lora_up_proj", []],
    ["kv_lora", ["fsdp", "fsdp_transpose", "context", "context_usp_ulysses", "expert"]],
    ["kv_lora", ["fsdp", "context", "context_usp_ulysses", "expert"]],
    ["kv_lora_up_proj", []],
    ["o_lora_up_proj", ["fsdp", "fsdp_transpose", "context", "context_usp_ulysses", "expert"]],
    ["o_lora_up_proj", ["fsdp", "context", "context_usp_ulysses", "expert"]],
    ["embed_attn", ["fsdp", "fsdp_transpose", "context", "context_usp_ulysses", "expert"]],
    # ==========================================
    # Mixture of Experts (MoE)
    # ==========================================
    # MoE Activations
    ["activation_batch_moe", ["data", "fsdp", "fsdp_transpose", "expert"]],
    ["activation_length_moe", ["context", "context_usp_ulysses"]],
    ["activation_norm_length_moe", ["tensor_sequence", "context", "context_usp_ulysses"]],
    ["activation_embed_moe", ["tensor"]],
    ["activation_mlp_moe", ["tensor", "tensor_sequence"]],
    ["activation_exp", ["expert"]],
    # MoE Weights
    ["exp", "expert"],
    ["mlp_moe", ["fsdp_transpose", "tensor", "tensor_sequence", "autoregressive"]],
    ["embed_moe", ["fsdp", "fsdp_transpose", "context", "context_usp_ulysses"]],
    ["embed_moe", ["fsdp", "context", "context_usp_ulysses"]],
    ["embed_router", ["fsdp", "fsdp_transpose", "context", "context_usp_ulysses"]],
    ["embed_router", ["fsdp", "context", "context_usp_ulysses"]],
    # ==========================================
    # Standard MLP / Dense Layers / Model Structure
    # ==========================================
    # Dense Activations
    ["segment_ids_batch", ["data", "fsdp", "fsdp_transpose", "expert"]],
    ["activation_mlp", ["tensor", "tensor_sequence"]],
    # Note activation batch and length also get used in vocab
    ["activation_batch", ["data", "fsdp", "fsdp_transpose", "expert"]],
    ["activation_length", ["context", "context_usp_ulysses"]],
    ["activation_norm_length", ["tensor_sequence", "context", "context_usp_ulysses"]],
    # `*_routed` rules lay out the routed MoE's shard_map inputs/output and mirror the rule above them.
    ["activation_norm_length_routed", ["tensor_sequence", "context", "context_usp_ulysses"]],
    ["activation_embed", ["tensor"]],
    ["activation_embed_routed", ["tensor"]],
    ["activation_stage", "stage"],
    # General Weights
    ["mlp", ["fsdp_transpose", "tensor", "tensor_sequence", "autoregressive"]],
    ["gdn_head", ["fsdp_transpose", "tensor", "tensor_sequence", "autoregressive"]],
    ["embed", ["fsdp", "fsdp_transpose", "context", "context_usp_ulysses", "expert"]],
    ["embed", ["fsdp", "context", "context_usp_ulysses", "expert"]],
    ["norm", ["tensor"]],
    ["layers", "stage"],
    ["diloco", "diloco"],
    ["engram_dim", ["tensor"]],
    [
        "engram_vocab",
        [
            "fsdp",
            "fsdp_transpose",
            "context",
            "context_usp_ulysses",
            "context_autoregressive",
            "tensor",
            "tensor_sequence",
            "expert",
            "autoregressive",
        ],
    ],
    ["dense_layers", []],
    ["moe_layers", []],
    ["local_layers", []],
    ["mhc", []],
    # ==========================================
    # Inference (Prefill, Decode, Cache)
    # ==========================================
    ["prefill_activation_length", ["context", "context_usp_ulysses"]],
    ["prefill_activation_norm_length", ["tensor_sequence", "context", "context_usp_ulysses"]],
    ["activation_prefill_kv_batch", ["data", "fsdp", "fsdp_transpose", "expert"]],
    ["decode_batch", ["data", "fsdp", "fsdp_transpose", "expert"]],
    ["decode_length", []],
    ["cache_heads", ["autoregressive", "tensor", "tensor_sequence"]],
    ["paged_kv_heads", ["tensor"]],
    ["cache_batch_prefill", []],
    ["cache_batch", []],
    ["cache_heads_none", []],
    ["cache_kv", []],
    ["cache_sequence", []],
    ["num_pages", []],
    ["tokens_per_page", []],
    ["paged_kv_head_dim_size", []],
    # ==========================================
    # Deprecated / Scheduled for Removal
    # ==========================================
    ["mlp_no_fsdp", ["tensor", "tensor_sequence", "autoregressive"]],
    ["exp_with_fsdp", "fsdp"],
]


TORUS_MESH_PRESET_NAMES = frozenset({"ep8_z_fsdp64_xycore"})


class HardwareAndMesh(BaseModel):
  """Configuration for hardware and parallelism mesh."""

  hardware: Literal["tpu", "gpu", "gpu_multiprocess", "cpu"] = Field("tpu", description="The type of hardware to run on.")
  num_slices: int = Field(-1, description="Number of TPU slices. Automatically determined.")
  mesh_axes: list[str] = Field(
      default_factory=lambda: copy.deepcopy(DEFAULT_MESH_AXES),
      description="The names of the axes in the logical device mesh.",
  )
  shard_mode: ShardMode = Field("auto", description="can be either auto or explicit")
  sharding_preset: str = Field(
      "",
      description="Optional m3 sharding preset name (e.g. ep_as_dp, ep_as_cp, fsdp_x_ep).",
  )
  compound_fsdp_ep: bool = Field(
      False,
      description="Shard m3 routed-expert weights across compound FSDP x EP axes with expert_embed unsharded.",
  )

  @model_validator(mode="after")
  def validate_m3_sharding_preset(self) -> "HardwareAndMesh":
    """Validates `sharding_preset` and `compound_fsdp_ep` against `use_m3_model=True`."""
    raw_preset = validate_m3_sharding_preset_name(
        self.sharding_preset,
        compound_fsdp_ep=bool(self.compound_fsdp_ep),
    )
    if hasattr(self, "use_m3_model") and not bool(self.use_m3_model):
      if raw_preset not in M3_SHARDING_PRESET_DEFAULT_ALIASES:
        raise ValueError("sharding_preset requires use_m3_model=True.")
      if bool(self.compound_fsdp_ep):
        raise ValueError("compound_fsdp_ep requires use_m3_model=True.")
    return self

  inhomogeneous_layer_cycle_interval: int = Field(1, description="The interval of repeated inhomogeneous layer patterns.")
  scan_layers: bool = Field(
      True,
      description=(
          "Whether to use jax.lax.scan over layers (stacked/unstacked checkpoint). "
          "When resuming from a checkpoint, this flag is auto-determined from metadata."
      ),
  )
  param_scan_axis: int = Field(1, description="Axis to scan over for parameters.")
  context_parallel_load_balance: bool = Field(True, description="Whether to use load balancing for context parallelism.")
  context_parallel_attention_load_balance: bool = Field(
      False,
      description=(
          "Load-balance causal attention under context parallelism inside each attention layer only. The layer "
          "input, positions and segment ids are permuted into DUAL_CHUNK_SWAP order on entry and the output is "
          "permuted back on exit, so every other layer and the input pipeline keep natural token order. Only "
          "causal (global) attention layers are balanced. Requires context_parallel_load_balance=False and "
          "use_multimodal=False."
      ),
  )
  context_parallel_attention_load_balance_hoist_ids: bool = Field(
      False,
      description=(
          "Under context_parallel_attention_load_balance, name each attention layer's DUAL_CHUNK_SWAP-ordered"
          " positions and segment ids (Attention._to_load_balanced_order) so that remat_policy=custom saves them"
          " (maxtext_utils.get_save_and_offload_names). They depend only on the batch, so the saved value is a loop"
          " invariant of the layer scan, which jax.lax.scan hoists out of the loop: the forward computes it once,"
          " and the remat replay of the attention layers reads that copy instead of reordering the positions and"
          " segment ids again (two collective-permutes per array, then a per-rank select between the received"
          " halves and their concatenation). The reordered values are the same, so outputs and gradients do not"
          " change. Requires context_parallel_attention_load_balance=True with an even context parallelism of at"
          " least 2, remat_policy='custom' and scan_layers=True."
      ),
  )
  context_parallel_attention_load_balance_order: Literal["dual_chunk_swap", "dual_chunk_swap_local_self"] = Field(
      "dual_chunk_swap",
      description=(
          "How context_parallel_attention_load_balance moves each attention layer's tokens between natural and"
          " DUAL_CHUNK_SWAP order (tokamax_ring_attention.reorder_for_load_balance). 'dual_chunk_swap' (default):"
          " two collective-permutes of half a shard per reorder, where a rank whose half stays on it is a (r, r)"
          " pair, i.e. a local copy inside the permute. 'dual_chunk_swap_local_self': the same token order and"
          " values, with the (r, r) pairs dropped from both permutes and the self rank's own half taken by a select."
          " Requires context_parallel_attention_load_balance=True with an even context parallelism of at least 2."
      ),
  )
  context_parallel_strategy: str = Field(
      "all_gather",
      description="Strategy for context parallelism ('all_gather', 'ring', 'ulysses', or 'usp').",
  )
  local_context_parallel_strategy: str = Field(
      "",
      description=(
          "Optional context parallel strategy override for LOCAL_SLIDING attention layers "
          "('' or 'halo'). 'halo' is TPU-only and requires attention=flash with use_tokamax_splash=True."
      ),
  )
  context_parallel_reorder_strategy: ReorderStrategy = Field(
      ReorderStrategy.AUTO,
      description="Reorder strategy for load-balanced context parallelism.",
  )
  custom_mesh: str = Field(
      "",
      description=(
          "Available options: ['hybrid_ring_64x4', 'hybrid_ring_32x8', 'tpu7x_torus_yx_zcore', 'ep8_z_fsdp64_xycore']"
      ),
  )
  custom_mesh_and_rule: CustomRule = Field(
      CustomRule.DEFAULT,
      description="Customized mesh and logical rules for granularity.",
  )
  custom_mesh_and_rule_for_eval: CustomRule = Field(
      CustomRule.DEFAULT,
      description="Customized mesh and logical rules for evaluation.",
  )
  dense_grad_reduce: Literal["reduce_scatter", "all_reduce"] = Field(
      "reduce_scatter",
      description=(
          "How the gradients of the dense weights that a custom_mesh_and_rule replicates over context are reduced"
          " (the rule sets that map 'embed_grad': cp-as-ep-dense-no-cp, cp-as-ep-dense-fsdp). 'reduce_scatter':"
          " linears.route_dense_weight_grad reduce-scatters each such gradient over every token axis and, across an"
          " optimization barrier, all-gathers the shard over the axes the weight is replicated on. 'all_reduce': the"
          " 'embed_grad' rule is dropped from logical_axis_rules and logical_axis_rules_for_eval, so"
          " route_dense_weight_grad returns the kernel unchanged; GSPMD emits a reduction+slice over the weight's"
          " sharded token axes plus an all-reduce over the replicated token axes, which XLA:TPU folds into a combined"
          " full-weight all-reduce across all token axes without optimization barriers. The forward is unchanged and"
          " the gradients differ by summation order only."
      ),
  )
  allow_split_physical_axes: bool = Field(False, description="Allow splitting physical axes for device mesh creation.")
  optimize_mesh_for_tpu_v6e: bool = Field(False, description="Apply transformations to the mesh for TPU v6e.")
  mesh_ring_axis: str = Field(
      "",
      description=(
          "Logical mesh axis to lay out as physical TPU rings of (size/2)x2 chips; empty disables. TPU only: a"
          " single 2D slice with one device per chip and an even axis size whose blocks tile the slice."
          " Not compatible with custom_mesh, allow_split_physical_axes or optimize_mesh_for_tpu_v6e. The other mesh axes"
          " lose locality and any wraparound, so use it only when the ring axis would otherwise lack wraparound"
          " (e.g. v6e-128); it is counterproductive on full-torus slices such as v6e-256."
      ),
  )
  shardy: bool = Field(True, description="Whether to use shardy XLA backend.")
  prng_impl: Literal["unsafe_rbg", "rbg", "threefry2x32"] = Field(
      "unsafe_rbg", description="JAX default PRNG implementation used for training."
  )
  remove_size_one_mesh_axis_from_type: bool = Field(
      True,
      description="Whether to remove size one mesh axis from type through jax.config.",
  )

  @staticmethod
  def _reject_unless(setting: str, requirements: list[tuple[bool, str]]) -> None:
    """Raises a ValueError naming every requirement of `setting` that is not met."""
    unmet = [requirement for met, requirement in requirements if not met]
    if unmet:
      raise ValueError(f"{setting} requires: {'; '.join(unmet)}.")

  @staticmethod
  def attention_load_balance_context_size(cfg: Any) -> int:
    """ici x dcn parallelism of `cfg.context_sharding`, or -1 unless both factors are set (positive).

    Read after `custom_mesh_and_rule` has resolved `context_sharding` (e.g. 'expert' under ep-as-cp).
    """
    ici = getattr(cfg, f"ici_{cfg.context_sharding}_parallelism", 1)
    dcn = getattr(cfg, f"dcn_{cfg.context_sharding}_parallelism", 1)
    return ici * dcn if ici > 0 and dcn > 0 else -1

  def validate_context_parallel_attention_load_balance_hoist_ids(
      self,
  ) -> "HardwareAndMesh":
    """The ids are reordered only on the attention load-balance path, and only a scanned custom remat hoists them.

    Called from `MaxTextConfig._validate_context_parallel_attention_load_balance` (MaxTextConfig and RLConfig), after
    `context_sharding` is resolved; not a model validator, which would run before that.
    """
    if self.context_parallel_attention_load_balance_hoist_ids:
      # The degree is the one AttentionOp.attention_load_balance_context_size balances over.
      context_parallel_size = HardwareAndMesh.attention_load_balance_context_size(self)
      HardwareAndMesh._reject_unless(
          "context_parallel_attention_load_balance_hoist_ids=True",
          [
              (
                  self.context_parallel_attention_load_balance,
                  "context_parallel_attention_load_balance=True (the only path that reorders them)",
              ),
              (
                  context_parallel_size >= 2 and context_parallel_size % 2 == 0,
                  f"an even context parallelism of at least 2 (got {context_parallel_size}; attention keeps natural"
                  " order otherwise)",
              ),
              (
                  self.remat_policy == "custom",
                  "remat_policy='custom' (the only policy whose save list takes the name)",
              ),
              (
                  self.scan_layers,
                  "scan_layers=True (the hoist out of the layer loop is jax.lax.scan's)",
              ),
          ],
      )
    return self

  def validate_context_parallel_attention_load_balance_order(
      self,
  ) -> "HardwareAndMesh":
    """A non-default order changes how the attention load-balance path moves tokens, so it needs that path.

    Called like `validate_context_parallel_attention_load_balance_hoist_ids`.
    """
    if self.context_parallel_attention_load_balance_order == "dual_chunk_swap":
      return self
    context_parallel_size = HardwareAndMesh.attention_load_balance_context_size(self)
    HardwareAndMesh._reject_unless(
        f"context_parallel_attention_load_balance_order={self.context_parallel_attention_load_balance_order!r}",
        [
            (
                self.context_parallel_attention_load_balance,
                "context_parallel_attention_load_balance=True (the only path that reorders the attention tokens)",
            ),
            (
                context_parallel_size >= 2 and context_parallel_size % 2 == 0,
                f"an even context parallelism of at least 2 (got {context_parallel_size})",
            ),
        ],
    )
    return self

  @model_validator(mode="after")
  def validate_mesh_ring_axis(self):
    """Rejects options that mesh_ring_axis cannot honor."""
    if not self.mesh_ring_axis:
      return self
    if self.hardware != "tpu":
      raise ValueError(f"mesh_ring_axis is TPU only, got hardware={self.hardware}.")
    if self.mesh_ring_axis not in self.mesh_axes:
      raise ValueError(f"mesh_ring_axis={self.mesh_ring_axis} is not one of the mesh axes {self.mesh_axes}.")
    for name in ("custom_mesh", "allow_split_physical_axes", "optimize_mesh_for_tpu_v6e"):
      if getattr(self, name):
        raise ValueError(f"mesh_ring_axis is not compatible with {name}.")
    return self

  @model_validator(mode="after")
  def validate_custom_mesh_preset(self):
    """Rejects HardwareAndMesh options incompatible with torus custom_mesh presets."""
    if self.custom_mesh not in TORUS_MESH_PRESET_NAMES:
      return self
    for name in ("allow_split_physical_axes", "optimize_mesh_for_tpu_v6e", "mesh_ring_axis"):
      if getattr(self, name):
        raise ValueError(f"custom_mesh={self.custom_mesh!r} is incompatible with {name}.")
    return self


class LayoutAndSharding(BaseModel):
  """Configuration for data and model sharding rules."""

  logical_axis_rules: Any = Field(
      default_factory=lambda: copy.deepcopy(DEFAULT_LOGICAL_AXIS_RULES),
      description="Rules for mapping logical axes to physical mesh axes.",
  )
  logical_axis_rules_for_eval: Any = Field(
      default_factory=list,
      description="Rules for mapping logical axes to physical mesh axes during evaluation.",
  )
  data_sharding: Any = Field(
      default_factory=lambda: copy.deepcopy(DEFAULT_DATA_SHARDING),
      description="Sharding for input data.",
  )
  context_sharding: str = Field("context", description="Physical axis name for context parallelism.")
  ulysses_context_sharding: str = Field(
      "context_usp_ulysses",
      description=(
          "Physical axis name for the Ulysses head exchange under context_parallel_strategy='usp'. "
          "context_sharding names the ring dimension; this names the all-to-all dimension."
      ),
  )
  input_data_sharding_logical_axes: list[str] = Field(
      ["activation_embed_and_logits_batch", "activation_norm_length"],
      description="Logical axes for sharding input data.",
  )
  sharding_tolerance: float = Field(
      0.02,
      ge=0.0,
      le=1.0,
      description="Allowed percentage of non-sharded parameters.",
  )
  check_vma: bool = Field(
      False,
      description="Enabled check_vma flag in shard_map calls. Recommended for improved performance but only supported "
      "with auto sharding, megablox kernel, and EP / FSDP parallelisms.",
  )
  shard_optimizer_over_data: bool = Field(False, description="Enable ZeRO-1 optimizer sharding over the data axis.")
  dense_fsdp_use_two_stage_all_gather: bool = Field(
      False,
      description="Use two separate All-Gather calls for dense MLP weights sharded on both FSDP and FSDP-transpose.",
  )
  dense_weight_grad_in_kernel_order: bool | None = Field(
      None,
      description=(
          "Trace the per-layer attention and MLP projection dots inside a jax.sharding.auto_axes region so that "
          "XLA folds the transpose back into the gradient dot and each weight gradient comes out in its kernel's "
          "stored axis order. This is the in-loop counterpart of lm_head_weight_grad_in_kernel_order and, like it, "
          "None means on wherever it can act: shard_mode=explicit, where the Sharding custom-call on every dot "
          "output blocks that fold. Without it explicit is 0.33%-1.48% slower than auto at every measured layer "
          "count that is not a multiple of 8; with it explicit lands within 0.2% of auto everywhere "
          "(docs/guides/optimization/shard_mode_performance.md section 4.8). Stored kernels, their initialization "
          "and the arithmetic are untouched, so gradients are bit-identical to the default rule. No effect under "
          "shard_mode=auto, where XLA folds the transpose itself, or on quantized layers."
      ),
  )
  save_fsdp_gathered_weights: bool = Field(
      False,
      description=(
          "Gather each FSDP-sharded layer kernel once at the top of the scan body, in config.dtype, and keep the "
          "gathered value as a remat residual so the backward pass reads it instead of re-gathering. Mode-neutral: "
          "auto and explicit get the same answer to within half a point. Whether it is a win depends on how much of "
          "the backward pass is FSDP all-gather rather than activation traffic, so it has a sign condition: measured "
          "on v5p with the production SparseCore libtpu flags it is worth -3% to -8% at up to 2,048 tokens per "
          "device-step (mixtral-8x7b -8.3%, llama2-7b -5.2%, qwen3-8b -4.7%, and -6.3% at base_emb_dim 4096), but it "
          "costs +0.5% to +1.0% above ~4,096 tokens per device-step and regresses the gemma2/gemma3 family at any "
          "size, whose 256K-vocab logits dominate the step. See "
          "docs/guides/optimization/shard_mode_performance.md section 4.11 for the full table and the rule. Off by "
          "default for that reason and because the residuals grow HLO temporaries by 25%-75% (deepseek2-16b runs "
          "without it and OOMs with it); measure both step time and peak HBM before enabling. Numerics are "
          "unchanged -- only kernels are touched, and every consumer already casts them to config.dtype."
      ),
  )
  internal_compile: bool = Field(
      False,
      description="Use internal_compile to bypass open-source topology mappings.",
  )
  internal_compile_num_devices: int = Field(-1, description="Number of devices when using internal_compile.")
  compile_xla_flags: str = Field("", description="Compiler options for compilation only.")
  prefetch_fsdp_weights: bool = Field(
      False,
      description=(
          "Prefetch (all-gather) the next scanned layer's FSDP-sharded weights while the current layer runs, in"
          " both the forward and backward pass. Requires scan_layers=True and is not supported with"
          " remat_policy='none'. remat_policy applies to each layer; gathered weights are never saved and are"
          " re-gathered for the backward pass. Has no effect when no FSDP mesh axis spans more than one device. See"
          " docs/guides/optimization/fsdp_prefetch.md."
      ),
  )
  prefetch_fsdp_defer_grad_reduce_scatter: bool = Field(
      False,
      description=(
          "With prefetch_fsdp_weights and shard_mode=explicit, issue each layer's weight-gradient"
          " reduce-scatters at the start of the next layer's backward step so they overlap with that layer's"
          " backward."
          " Keeps one extra layer of unreduced weight gradients live (more HBM). When False, they complete"
          " within their own layer's backward step. For inhomogeneous"
          " blocks prefetched per sub-layer, the reduce-scatters are deferred to the next sub-layer's step."
      ),
  )
  prefetch_fsdp_two_stage_dcn: bool = Field(
      True,
      description=(
          "With prefetch_fsdp_defer_grad_reduce_scatter=True and shard_mode=explicit on a multi-slice mesh"
          " where a batch axis spans slices, pipeline each weight gradient's cross-slice DCN all-reduce one"
          " backward step behind its intra-slice FSDP reduce-scatter. Set to False to fall back to the"
          " single-stage reduction path."
      ),
  )
  prefetch_fsdp_fp8_weights: bool = Field(
      False,
      description=(
          "With prefetch_fsdp_weights=True, shard_mode='explicit', quantization='fp8_full',"
          " use_qwix_quantization=True, and static ('fixed,...') weight_quantization_calibration_method,"
          " quantize FSDP-sharded 2D+ floating-point weights to float8_e4m3fn before the cross-layer all-gather"
          " and carry them in float8_e4m3fn across the scan loop, unpacking inside each layer so ICI all-gather"
          " bytes are halved and original gradient dtypes are preserved."
      ),
  )
  enable_batch_split: bool = Field(
      False,
      description=(
          "Enable generalized 2-microbatch interleaved batch-split scheduling on supported scanned MoE decoder"
          " layers. Splits each device's local batch into two microbatches and overlaps EP dispatch/combine"
          " collectives (all-gather/reduce-scatter with ring of experts, TE NCCL EP with te_moe_block=True,"
          " or ragged all-to-all otherwise) with"
          " attention and expert compute, while overlapping FSDP weight all-gathers and deferred weight-gradient"
          " reduce-scatters across full layers when prefetch_fsdp_weights=True. Requires scan_layers=True,"
          " remat_policy!='none', and sparse_matmul=True for MoE layers. Mutually exclusive with legacy"
          " use_batch_split_schedule and use_lineage."
      ),
  )
  batch_split_ep_sparse_core_id: int = Field(
      -1,
      ge=-1,
      le=1,
      description=(
          "SparseCore that enable_batch_split pins its EP token dispatch/combine collectives to. -1 (auto) uses the"
          " SparseCore not used by FSDP prefetch (SC0 on chips with two SparseCores, such as TPU7x). 0 or 1 pins to"
          " that SparseCore. Ignored (collectives stay unpinned) on chips without two SparseCores."
      ),
  )
  batch_split_recompute_moe_input: bool = Field(
      False,
      description=(
          "GPU TransformerEngine MoE (te_moe_block=True) under enable_batch_split: do not keep the two microbatches'"
          " MoE inputs or the attention residuals from the forward. The backward reruns each layer's attention"
          " forward one layer early (when the layer above needs those MoE inputs) and keeps its Q/K/V, fused"
          " attention output and output projection until the layer's attention backward. This saves about two"
          " microbatch activations per layer of HBM for a small attention-projection recompute. Ignored elsewhere."
      ),
  )


class DcnParallelism(BaseModel):
  """Parallelism dimensions across the DCN (Data Center Network)."""

  dcn_diloco_parallelism: int = Field(1, description="DCN axis for Diloco parallelism.")
  dcn_data_parallelism: int = Field(-1, description="DCN axis for data parallelism.")
  dcn_fsdp_parallelism: int = Field(1, description="DCN axis for FSDP.")
  dcn_fsdp_transpose_parallelism: int = Field(1, description="DCN axis for FSDP transpose.")
  dcn_sequence_parallelism: int = Field(1, description="DCN axis for sequence parallelism (not recommended).")
  dcn_context_parallelism: int = Field(1, description="DCN axis for context parallelism.")
  dcn_context_usp_ulysses_parallelism: int = Field(
      1, description="DCN axis for the Ulysses dimension of USP context parallelism."
  )
  dcn_context_autoregressive_parallelism: int = Field(1, description="DCN axis for context autoregressive parallelism.")
  dcn_tensor_parallelism: int = Field(1, description="DCN axis for tensor parallelism (not recommended).")
  dcn_tensor_sequence_parallelism: int = Field(
      1, description="DCN axis for tensor sequence parallelism (not recommended)."
  )
  dcn_pipeline_parallelism: int = Field(1, description="DCN axis for pipeline parallelism.")
  dcn_expert_parallelism: int = Field(1, description="DCN axis for expert parallelism.")
  dcn_autoregressive_parallelism: int = Field(1, description="DCN axis for autoregressive parallelism (not recommended).")


class IciParallelism(BaseModel):
  """Parallelism dimensions within the ICI (Inter-Chip Interconnect)."""

  ici_diloco_parallelism: int = Field(1, description="ICI axis for Diloco parallelism.")
  ici_data_parallelism: int = Field(1, description="ICI axis for data parallelism.")
  ici_fsdp_parallelism: int = Field(-1, description="ICI axis for FSDP.")
  ici_fsdp_transpose_parallelism: int = Field(1, description="ICI axis for FSDP transpose.")
  ici_sequence_parallelism: int = Field(1, description="ICI axis for sequence parallelism.")
  ici_context_parallelism: int = Field(1, description="ICI axis for context parallelism.")
  ici_context_usp_ulysses_parallelism: int = Field(
      1, description="ICI axis for the Ulysses dimension of USP context parallelism."
  )
  ici_context_autoregressive_parallelism: int = Field(1, description="ICI axis for context autoregressive parallelism.")
  ici_tensor_parallelism: int = Field(1, description="ICI axis for tensor parallelism.")
  ici_tensor_sequence_parallelism: int = Field(1, description="ICI axis for tensor sequence parallelism.")
  ici_autoregressive_parallelism: int = Field(1, description="ICI axis for autoregressive parallelism.")
  ici_pipeline_parallelism: int = Field(1, description="ICI axis for pipeline parallelism.")
  ici_expert_parallelism: int = Field(1, description="ICI axis for expert parallelism.")


class PipelineParallelism(BaseModel):
  """Configuration for pipeline parallelism."""

  pipeline_fsdp_ag_per_repeat: bool = Field(
      False,
      description="Enable weight prefetching for circular pipeline parallelism.",
  )
  pipeline_bsw_no_carry: bool = Field(
      True,
      description=(
          "With pipeline_fsdp_ag_per_repeat: re-gather the previous repeat's weights in every repeat instead of"
          " carrying the gathered buffer across repeats (saves num_repeats x one repeat of gathered weights in HBM,"
          " costs one extra FSDP all-gather / reduce-scatter per repeat). Numerically identical. False carries the"
          " buffer."
      ),
  )
  pipeline_bsw_phase_split: bool = Field(
      False,
      description=(
          "With pipeline_fsdp_ag_per_repeat: run the iterations in which all stages read the current repeat's weights"
          " without the per-iteration buffer-slot select (no weight copy, one gradient accumulator). Helps when"
          " num_pipeline_microbatches >> num_stages. Numerically identical up to summation order."
      ),
  )
  pipeline_bsw_in_compute_dtype: bool = Field(
      False,
      description=(
          "With pipeline_fsdp_ag_per_repeat: hold the prefetched weights and their per-repeat gradient accumulation in"
          " `dtype` instead of `weight_dtype`. Changes numerics; halves the prefetch all-gather bytes and memory."
      ),
  )
  pipeline_unreduced_weight_grads: bool = Field(
      False,
      description=(
          "With pipeline_fsdp_ag_per_repeat and shard_mode=explicit: tag the gathered stage weights `reduced` over the"
          " activation batch axes, so each microbatch's weight gradient is an `unreduced` partial sum and the"
          " cross-device reduction runs once per repeat, at the transpose of the weight prefetch, instead of being"
          " emitted in every microbatch iteration and left to XLA to move out of the loop. Numerically identical."
      ),
  )
  # Maintainer note: New pipeline schedule options or loop-splitting flags should register with
  # src/maxtext/utils/pipeline_trace_lens.py (register_pipeline_schedule) and update
  # docs/guides/optimization/pipeline_parallelism_profiling.md.
  num_layers_per_pipeline_stage: int = Field(1, description="Number of layers to place on each pipeline stage.")
  num_pipeline_repeats: int = Field(
      -1,
      description="Number of pipeline repeats. Calculated from other params if -1.",
  )
  pipeline_parallel_layers: int = Field(-1, description="Number of layers to pipeline. -1 pipelines all decoder layers.")
  num_pipeline_microbatches: int = Field(
      -1,
      description="Number of microbatches for the pipeline. -1 defaults to num_stages.",
  )
  pipeline_delay_activation_forwarding: bool = Field(
      False, description="Delays activation forwarding to aid XLA optimization."
  )
  pipeline_fsdp_ag_once: bool = Field(False, description="If True, all-gather FSDP weights once per pipeline repeat.")
  scan_pipeline_iterations: bool = Field(True, description="Use jax.lax.scan over pipeline iterations.")
  scan_pipeline_repeats: bool = Field(False, description="Use jax.lax.scan over pipeline repeats.")
  scan_layers_per_stage: bool = Field(False, description="Use jax.lax.scan over layers within a stage.")
  set_remat_policy_on_pipeline_iterations: bool = Field(True, description="Set remat policy on the pipeline scan.")
  set_remat_policy_on_layers_per_stage: bool = Field(False, description="Set remat policy on the inner layer scan.")


class RematAndOffload(BaseModel):
  """Configuration for gradient checkpointing (rematerialization) and offloading."""

  remat_policy: str | None = Field(
      RematPolicy.FULL.value,
      description="The rematerialization policy, trading off speed and memory.",
  )
  scan_remat_prevent_cse: bool = Field(
      False,
      description=(
          "Pass prevent_cse=True to the jax.checkpoint of the scanned decoder layer stack (the lax.scan body of "
          "_run_layers_sequentially and the prefetch_fsdp_weights scan); by default scanned layers use "
          "prevent_cse=False. Requires scan_layers=True. Other remat call sites (unscanned layers, nested or "
          "per-sublayer remats) keep should_prevent_cse_in_remat. Values are unchanged (it only adds optimization "
          "barriers). With while-loop double buffering XLA peels layer iterations out of the loop and can CSE their "
          "backward recompute with the forward values, keeping those alive from the forward to the backward; this "
          "flag stops that. Can lower peak memory; may change step time."
      ),
  )
  remat_unscanned_layers_with_scan: bool = Field(
      False,
      description=(
          "With scan_layers=False and remat, run each rematerialized decoder layer as a length-1 jax.lax.scan "
          "when no KV cache is used (e.g. training). XLA then keeps every layer in its own loop and does not CSE or "
          "fuse recomputation across layers, so the remat memory profile matches scan_layers=True."
      ),
  )
  remat_policy_for_vit: str | None = Field("minimal", description="Remat policy for multimodal model's vision encoder.")
  decoder_layer_input: RematLocation = Field(
      RematLocation.DEVICE, description="Remat policy for the decoder layer's input."
  )
  decoder_layer_input_unalias: bool = Field(
      False,
      description="Materialize a single-layer HBM copy of `decoder_layer_input` right after checkpointing so"
      " backward host prefetch (`dynamic-slice-start`) has no end-of-layer WAR hazard.",
  )
  indexer_cutoff_threshold: RematLocation = Field(
      RematLocation.REMAT,
      description=(
          "Remat policy for the indexer top-k selection residual. Under `remat_policy='custom'`, setting"
          " `'device'` or `'offload'` saves `int32` `topk_indices` of shape [batch, seq_len, indexer_topk]"
          " when `indexer_mask_exact_topk=True` or `use_index_share=True` (`indexer_topk`x larger than the"
          " scalar `[batch, seq_len]` cutoff used when both are False) and enables scatter-based exact-k"
          " masking in `Indexer.generate_mask` (higher TPU latency than compare-and-cumsum under `'remat'`"
          " or raw thresholding under `indexer_mask_exact_topk=False`)."
      ),
  )
  context: RematLocation = Field(RematLocation.REMAT, description="Remat policy for the attention context.")
  ulysses_qkv: RematLocation = Field(
      RematLocation.REMAT,
      description=(
          "Remat policy for Q/K/V after the Ulysses all-to-all (context_parallel_strategy='ulysses'). Saving them"
          " (device or offload) keeps the backward from replaying the all-to-all; costs the exchanged Q/K/V per"
          " attention layer. Under KV-head replication (ulysses_size > local_kv_heads), the saved post-exchange K and"
          " V have shape [B, 1, S, D] vs. pre-exchange [B, H_kv_local, S/U, D] (U / H_kv_local times larger, e.g. 2x"
          " at CP=4 and 4x at CP=8 for 2 KV heads)."
      ),
  )
  mlpwi: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the first MLP layer's intermediate output.",
  )
  mlpwi_0: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the first part of a gated MLP's output.",
  )
  mlpwi_1: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the second part of a gated MLP's output.",
  )
  moe_x_sorted: RematLocation = Field(
      RematLocation.REMAT,
      description=(
          "Remat policy for the routed (post-dispatch, expert-sorted) MoE input plus its small "
          "routing/metadata bundle. 'device' saves them across the remat boundary so the backward "
          "does not re-run the dispatch token all-gather and ragged sort; the expert GMMs re-run "
          "from the saved tensor. Default 'remat' recomputes (existing behavior)."
      ),
  )
  moe_routed_output: RematLocation = Field(
      RematLocation.REMAT,
      description=(
          "Remat policy for the routed MoE output after unpermute and the top-k combine (RoutedMoE sparse and"
          " dense training paths). 'device' saves it where a consumer's backward needs it (e.g. Gemma4's"
          " post-feedforward norm), so the backward does not replay the combine; with moe_sc_gather_reduce (weights"
          " applied before wo) it also skips the wo matmul and unpermute, which the weighted combine still replays"
          " for the routing-weight gradient. Default 'remat' recomputes (existing behavior). Not supported with"
          " te_moe_block."
      ),
  )
  moe_routing_maps: RematLocation = Field(
      RematLocation.REMAT,
      description=(
          "Remat policy for the MoE routing maps (top-k expert ids, ragged-sort permutations, sorted token indices "
          "and group sizes)."
      ),
  )
  moe_packed_routing_maps: RematLocation = Field(
      RematLocation.REMAT,
      description=(
          "Remat policy for the routing state of the default top-k router and the packed routing sort (requires"
          " router_topk_matmul_vjp=True and moe_packed_routing_sort=True): the top-k values and ids, the sorted"
          " routing ids and weights, the group sizes and the load-balance density, plus the exact-top_k combine"
          " `src_rows` on the fused gmm3d exact-top_k combine path (moe_use_fused_gmm3d with"
          " moe_fused_gmm3d_gmm_combine and moe_fused_gmm3d_exact_topk_combine, without"
          " moe_fused_gmm3d_inv_perm_combine). 'device' keeps them in HBM and 'offload' on pinned host, so the backward"
          " re-runs neither top-k nor the routing sorts; they are small, so 'device' is usually the better choice."
          " Not supported with use_ring_of_experts=True and"
          " use_ragged_sort=True or with DeepSeek-V3-style, Gemma 4 or random routing (moe_routing_maps covers the"
          " DeepSeek-V3 router and the ragged sorts). Only the routing computed in `RoutedMoE.permute` is saved: the"
          " inverse-permutation argsorts in `unpermute` and in the expert-parallel `local_permute` /"
          " `unsort_output_and_ra2a` paths are still recomputed."
      ),
  )
  moe_combined: RematLocation = Field(
      RematLocation.REMAT,
      description=(
          "Remat policy for the combined MoE output before post_expert_proj. 'device' saves the [B, S, D] tensor so the"
          " backward pass does not recompute the expert combine."
      ),
  )
  # TODO: Update to moe_tc_routing_weights.
  moe_tc_routing_checkpoint: RematLocation = Field(
      RematLocation.REMAT,
      description=(
          "Remat policy for the TC per-buffer-row routing weights (moe_tc_ragged_sort with "
          "moe_tc_ragged_weights_on_activation); 'device' saves them so the backward skips the weight gather."
      ),
  )
  mlpwo: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the second MLP layer's output.",
  )
  te_moe_dispatch_remat_location: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for TE EP dispatch outputs: recompute, save on device, or offload.",
  )
  moe_mlpwi_0: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the first part of a gated MoE's output.",
  )
  moe_mlpwi_1: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the second part of a gated MoE's output.",
  )
  moe_mlpwo: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the second MoE layer's output.",
  )
  query_proj: RematLocation = Field(RematLocation.REMAT, description="Remat policy for the query projection.")
  key_proj: RematLocation = Field(RematLocation.REMAT, description="Remat policy for the key projection.")
  value_proj: RematLocation = Field(RematLocation.REMAT, description="Remat policy for the value projection.")
  kv_proj: RematLocation = Field(RematLocation.REMAT, description="Remat policy for the unified KV projection.")
  query_wa_proj: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the MLA query weighted attention projection.",
  )
  kv_wa_proj: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the MLA key and value weighted attention projection.",
  )
  qkv_proj: RematLocation = Field(RematLocation.REMAT, description="Remat policy for fused QKV projection.")
  indexer_teacher: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the DeepSeek-V4 CSA indexer loss teacher distribution.",
  )
  out_proj: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the attention output projection.",
  )
  mla_q: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the mla's query projectiont.",
  )
  mla_kv: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the mla's key and value projection.",
  )
  attention_out: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the attention output.",
  )
  pre_expert_norm: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for the input of the pre-expert norm (the pre_expert_proj output).",
  )
  engram: RematLocation = Field(RematLocation.REMAT, description="Remat policy for the engram output.")
  gdn: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for Gated Delta Net inputs, intra/inter-chunk states, and core output.",
  )
  gdn_states: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for Gated Delta Net intra/inter-chunk states and core output.",
  )
  gdn_cp_state: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for Gated Delta Net sequence-CP halo and cross-rank affine state tensors.",
  )
  te_quantized_operands: RematLocation = Field(
      RematLocation.REMAT,
      description="Remat policy for TransformerEngine's quantized GEMM operands (activations and kernels, "
      "including their scales). Requires a TE quantization recipe other than te_no_quant.",
  )

  optimizer_memory_host_offload: bool = Field(
      False,
      description=(
          "Offload optimizer state to host memory. Composes cleanly with `selective_host_offload=True` "
          "(offloads optimizer states for unselected device parameters while matched parameters and "
          "their optimizer states stay on `pinned_host` under the selective path)."
      ),
  )
  parameter_memory_host_offload: bool = Field(
      False,
      description="Offload parameters to host memory. Mutually exclusive with `selective_host_offload=True`.",
  )
  selective_host_offload: bool = Field(
      False,
      description=(
          "Offload only parameters matching `host_offload_param_patterns` and their matching optimizer "
          "state to `pinned_host` memory. Mutually exclusive with `parameter_memory_host_offload=True` "
          "(raises `ValueError`); composes cleanly with `optimizer_memory_host_offload=True` without "
          "overwriting (unselected device-parameter optimizer states are also offloaded to "
          "`pinned_host`, while unselected parameters remain on device). Saves HBM at the cost of "
          "synchronous host-CPU optimizer latency (e.g., ~1.5-1.9 s/step on v5p-8 for a 2.5M x 160 "
          "table/chip under default 'host_compute'; ~24 -> 632 ms/step on v5p-8 mini)."
      ),
  )
  host_offload_param_patterns: list[str] = Field(
      default_factory=list,
      description=(
          "Regex patterns matching '/'-joined parameter paths to offload to `pinned_host` memory when "
          "`selective_host_offload=True` (for example, ['(?:^|/)ple_embedding/ngram_embedding/embedding$'])."
      ),
  )
  selective_host_offload_optimizer_mode: Literal["host_compute", "streamed_chunks", "lazy_sparse"] = Field(
      "host_compute",
      description=(
          "Optimizer update mode for selectively host-offloaded embedding tables: "
          "'host_compute' (default) runs exact dense AdamW on host CPU with zero full-table HBM transfer, "
          "but scans all offloaded rows and moments in host DRAM synchronously each step (~1.5-1.9 s/step "
          "measured on v5p-8 at 2.5M x 160 rows/chip; ~24 -> 632 ms/step on v5p-8 mini); "
          "'streamed_chunks' streams `selective_host_offload_num_chunks` row chunks through device compute "
          "for exact dense AdamW with zero host temp DRAM but is ~150x slower on live TPU (~284 s/step at "
          "2.5M x 160 on v5p-8, diagnostic use only); "
          "'lazy_sparse' (opt-in approximation) updates only touched rows, skipping weight and moment decay "
          "on untouched rows, and fails closed with dense host gradients (such as MaxTextTrainingEngine)."
      ),
  )
  selective_host_offload_num_chunks: int = Field(
      16,
      ge=1,
      description="Number of row chunks used when `selective_host_offload_optimizer_mode` is 'streamed_chunks'.",
  )

  @model_validator(mode="after")
  def validate_selective_host_offload(self) -> "RematAndOffload":
    """Reject invalid selective pinned-host offload flag combinations."""
    if self.selective_host_offload:
      if self.parameter_memory_host_offload:
        raise ValueError("selective_host_offload=True cannot be combined with parameter_memory_host_offload=True.")
      if not self.host_offload_param_patterns:
        raise ValueError("selective_host_offload=True requires non-empty host_offload_param_patterns.")
    return self


class Tokenizer(BaseModel):
  """Configuration for the tokenizer."""

  vocab_size: int = Field(32_000, description="The size of the vocabulary.")
  tokenizer_path: None | PathStr = Field(
      None,
      description="Path to the tokenizer model file.",
  )
  tokenizer_type: TokenizerType = Field(TokenizerType.SENTENCEPIECE, description="The type of tokenizer.")
  tokenizer_trust_remote_code: bool = Field(
      False,
      description=(
          "Passes `trust_remote_code=True` to `transformers.AutoTokenizer` (tokenizer_type 'huggingface' and the "
          "hf pipeline). Needed for tokenizers that ship their own Python code (e.g. Kimi-K3). This runs code "
          "from `tokenizer_path`, so only enable it for a trusted tokenizer."
      ),
  )
  use_chat_template: bool = Field(False, description="Whether to use the chat template for tokenization.")
  chat_template_path: str = Field("", description="Path to chat template json file.")
  chat_template: str = Field(
      "",
      description="Chat template to use with HF tokenizers. It should be a valid Jinja2-formatted template.",
  )
  data_template_path: str = Field(
      "",
      description="Path to a chat template file to be used when tokenizing the dataset.",
  )
  tokenize_train_data: bool = Field(True, description="If False, assumes the training dataset is pre-tokenized.")
  tokenize_eval_data: bool = Field(True, description="If False, assumes the evaluation dataset is pre-tokenized.")
  add_bos: bool = Field(True, description="Whether to add a beginning-of-sentence token.")
  add_eos: bool = Field(True, description="Whether to add an end-of-sentence token.")
  use_truncation: bool = Field(
      True,
      description="If False, use chunking for long sequences instead of truncation.",
  )


class DatasetGeneral(BaseModel):
  """General configuration for dataset and data loading."""

  dataset_type: DatasetType = Field(DatasetType.SYNTHETIC, description="The type of the data loading pipeline.")
  per_device_batch_size: int | float = Field(12, description="The batch size per device.")
  eval_per_device_batch_size: int | float = Field(
      0.0,
      description="The batch size per device for evaluation. Defaults to per_device_batch_size.",
  )
  max_corpus_chars: int = Field(10_000_000, description="Maximum number of characters to use from the corpus.")
  train_data_columns: list[str] = Field(["text"], description="Column(s) to use from the training data.")
  train_image_column: str | list[str] = Field("image", description="Column name(s) for images in the training data.")
  eval_data_columns: list[str] = Field(["text"], description="Column(s) to use from the evaluation data.")
  eval_image_column: str | list[str] = Field("image", description="Column name(s) for images in evaluation data.")
  train_audio_column: str = Field(
      "audio", description="Column holding the audio clip (HF Audio dict / bytes / path) for audio SFT."
  )
  eval_audio_column: str = Field("audio", description="Column holding the audio clip for audio SFT evaluation data.")
  default_prompt: str = Field(
      "",
      description="Default prompt injected into the dataset when the prompt column is missing.",
  )
  packing: bool = Field(
      True,
      description="Whether to pack multiple short examples into a single sequence.",
  )
  grain_packing_type: Literal["first_fit", "best_fit", "concat_then_split"] = Field(
      "first_fit",
      description="Packing type when using Grain pipeline. 'first_fit', 'best_fit' or 'concat_then_split'.",
  )
  max_segments_per_seq: int = Field(
      -1,
      description="Maximum number of segments that can be packed into a single sequence. -1 or None for no limit.",
  )
  use_stream_chunking: bool | None = Field(
      None,
      description=(
          "Whether to use continuous stream chunking (unpacked monolithic token stream with 0% padding, "
          "monotonic positions, and uniform cross-document attention) for c4_mlperf datasets. "
          "If None, defaults to True for pre-tokenized datasets and False for raw text."
      ),
  )
  num_epoch: int = Field(1, description="Number of epochs to train for.")
  expansion_factor_real_data: float = Field(-1.0, description="Factor for partial data loading on hosts.")
  num_data_replicas_per_process: PositiveInt = Field(
      1,
      description=(
          "Number of independent data-parallel replicas fed by each data-loading process, each with its own input"
          " pipeline and a `global_batch_size_to_load` of its own. Each replica loads its own slice of the process's"
          " data shard, so per-host file sharding (e.g. the grain tfrecord/parquet `grain_worker_count` limit) sees"
          " this many times as many shards. Not supported by colocated_python_data_input, c4_mlperf or olmo_grain."
      ),
  )
  data_replica_index: NonNegativeInt = Field(
      0, description="Which of the `num_data_replicas_per_process` replicas this input pipeline feeds."
  )
  reuse_example_batch: int = Field(0, description="For performance testing, repeatedly uses the same batch.")
  generate_padding_batch_train: bool = Field(
      False,
      description="Whether to generate a padding batch for training to ensure divisibility.",
  )
  generate_padding_batch_eval: bool = Field(
      False,
      description="Whether to generate a padding batch for evaluation to ensure divisibility.",
  )
  enable_rampup_batch_size: bool = Field(False, description="Enable rampup batch size.")
  per_device_batch_size_start: float = Field(4.0, description="Start per device batch size for rampup.")
  per_device_batch_size_increment: float = Field(2.0, description="Increment for per device batch size for rampup.")
  global_rampup_samples: int = Field(500, description="Target number of training samples for rampup.")
  colocated_python_data_input: bool = Field(False, description="Experimental feature for Pathways.")

  @model_validator(mode="after")
  def validate_data_replica_index(self) -> "DatasetGeneral":
    """Checks the data-replica fields; `HyperParameters.replace` re-runs this check."""
    if self.data_replica_index >= self.num_data_replicas_per_process:
      raise ValueError(
          f"data_replica_index ({self.data_replica_index}) must be < num_data_replicas_per_process"
          f" ({self.num_data_replicas_per_process})."
      )
    if self.num_data_replicas_per_process > 1:
      # These pipelines shard by process only, so every replica would read the same data.
      if self.colocated_python_data_input:
        raise ValueError("num_data_replicas_per_process > 1 does not support colocated_python_data_input.")
      dataset_type = DatasetType(self.dataset_type)  # `HyperParameters.replace` does not coerce strings.
      if dataset_type in (DatasetType.C4MLPERF, DatasetType.OLMO_GRAIN):
        raise ValueError(f"num_data_replicas_per_process > 1 does not support dataset_type={dataset_type.value}.")
    return self

  @model_validator(mode="after")
  def validate_rampup_batch_size(self) -> "DatasetGeneral":
    """Rejects rampup settings that would otherwise misconfigure or skip rampup.

    Without validation, non-positive parameters or `per_device_batch_size <=
    per_device_batch_size_start` leave rampup unusable, and a non-multiple
    increment truncates the floor division so the schedule ends at a batch size
    the user never asked for. These are the checks the legacy config performed
    in `pyconfig_deprecated.validate_rampup_batch_size`.
    """
    if not self.enable_rampup_batch_size:
      return self
    if self.per_device_batch_size_start <= 0:
      raise ValueError(
          f"per_device_batch_size_start must be positive when enable_rampup_batch_size=True, "
          f"got {self.per_device_batch_size_start}."
      )
    if self.per_device_batch_size_increment <= 0:
      raise ValueError(
          f"per_device_batch_size_increment must be positive when enable_rampup_batch_size=True, "
          f"got {self.per_device_batch_size_increment}."
      )
    if self.global_rampup_samples <= 0:
      raise ValueError(
          f"global_rampup_samples must be positive when enable_rampup_batch_size=True, "
          f"got {self.global_rampup_samples}."
      )
    diff_batch_size = self.per_device_batch_size - self.per_device_batch_size_start
    if diff_batch_size <= 0:
      raise ValueError(
          f"per_device_batch_size must be greater than per_device_batch_size_start when "
          f"enable_rampup_batch_size=True, got per_device_batch_size={self.per_device_batch_size} "
          f"and per_device_batch_size_start={self.per_device_batch_size_start}."
      )
    if diff_batch_size % self.per_device_batch_size_increment != 0:
      raise ValueError(
          f"Rampup batch size change must be divisible by per_device_batch_size_increment, got "
          f"per_device_batch_size={self.per_device_batch_size}, "
          f"per_device_batch_size_start={self.per_device_batch_size_start} and "
          f"per_device_batch_size_increment={self.per_device_batch_size_increment}."
      )
    return self


class TfdsDataset(BaseModel):
  """Configuration specific to TFDS datasets."""

  dataset_path: PathStr = Field("", description="Path to the TFDS dataset.")
  dataset_name: str = Field("c4/en:3.1.0", description="Name of the TFDS dataset.")
  eval_dataset_name: str = Field("c4/en:3.1.0", description="Name of the TFDS eval dataset.")
  train_split: str = Field("train", description="Dataset split for training.")
  eval_split: str = Field("validation", description="Dataset split for evaluation.")


class HfDataset(BaseModel):
  """Configuration specific to HuggingFace datasets."""

  hf_path: str = Field("", description="Path of the Hugging Face dataset.")
  hf_name: None | str = Field(None, description="Name of the Hugging Face dataset.")
  hf_data_dir: None | PathStr = Field(None, description="Data directory for the HF dataset.")
  hf_train_files: None | str = Field(None, description="Files for the HF training split.")
  hf_eval_split: None | str = Field(None, description="Name of the HF evaluation split.")
  hf_eval_files: None | str = Field(None, description="Files for the HF evaluation split.")
  hf_access_token: None | str = Field(None, description="Hugging Face API access token.")


def is_grain_train_mixture(config: Any) -> bool:
  """Whether `config` specifies a Grain training dataset mixture (JSON file or `;`-separated patterns)."""
  return bool(config.grain_train_mixture_config_path) or ";" in (config.grain_train_files or "")


class GrainDataset(BaseModel):
  """Configuration specific to Grain datasets."""

  grain_train_files: PathStr = Field("", description="Training source specification for the selected Grain file type.")
  grain_eval_files: PathStr = Field("", description="Evaluation source specification for the selected Grain file type.")
  grain_train_mixture_config_path: PathStr = Field(
      "",
      description="Path to an ArrayRecord JSON file specifying Grain training mixture weights.",
  )
  grain_file_type: str = Field(
      "arrayrecord",
      description=(
          "File type for Grain data. Supported: arrayrecord, tfrecord, parquet, hf, mmap, mmap_npy. "
          "`hf` streams any `datasets.load_dataset` source configured by the `hf_*` fields."
      ),
  )
  grain_use_elastic_iterator: bool = Field(
      False,
      description=(
          "Whether to use grain's `ElasticIterator` for training data loading. When True, the iterator "
          "checkpoint can be restored after a change in the number of data-loading shards. "
          "Applies to training only; eval always uses a standard (non-elastic) iterator."
      ),
  )
  grain_elastic_num_shards: NonNegativeInt = Field(
      0,
      description=(
          "Virtual shards (`K`) for Grain's `IterDataset` `ElasticIterator` (packing or mixtures; unused otherwise)."
          " Checkpoints restore onto at most `K` data-loading hosts (`chips / chips_per_host` for McJAX and colocated"
          " Pathways, `1` for head-node Pathways). `0` (auto) uses the JobSet's full host count on Pathways elastic"
          " runs or current hosts otherwise; set `K >= max hosts` when starting small and resuming later on more"
          " hosts/slices. Keep `K` near max hosts: each host runs `ceil(K / hosts)` threads per mixture dataset."
      ),
  )
  grain_worker_count: int = Field(1, description="Number of workers for Grain data loading.")
  grain_per_worker_buffer_size: int = Field(1, description="Per-worker buffer size for Grain train data loading.")
  grain_worker_count_eval: int = Field(1, description="Number of workers for Grain eval data loading.")
  grain_per_worker_buffer_size_eval: int = Field(1, description="Per-worker buffer size for Grain eval data loading.")
  grain_ram_budget_mb: int = Field(1024, description="RAM budget (MB) for auto-tuning worker count.")
  grain_num_threads: int = Field(16, ge=0, description="Number of threads for Grain ReadOptions during training.")
  grain_prefetch_buffer_size: int = Field(
      500, ge=0, description="Prefetch buffer size for Grain ReadOptions during training."
  )
  grain_num_threads_eval: int = Field(16, ge=0, description="Number of threads for Grain ReadOptions during evaluation.")
  grain_prefetch_buffer_size_eval: int = Field(
      500, ge=0, description="Prefetch buffer size for Grain ReadOptions during evaluation."
  )
  grain_data_source_max_workers: int = Field(
      16,
      description="Max workers for ThreadPoolExecutor when mixing multiple Grain data sources.",
  )
  grain_index_storage_option: None | Literal["in_memory", "offloaded"] = Field(
      None,
      description=(
          "ArrayRecord reader index storage. None uses the ArrayRecord reader default. Do not use 'offloaded' with "
          "direct gs:// paths because it can significantly degrade input performance. For Cloud Storage, use a "
          "filesystem with metadata caching, such as GCSFUSE."
      ),
  )
  grain_train_file_manifest_path: PathStr = Field(
      "",
      description=(
          "Optional JSON manifest mapping training ArrayRecord shard paths to record counts; startup resolves "
          "patterns against it without listing or opening shards."
      ),
  )
  grain_eval_file_manifest_path: PathStr = Field(
      "", description="Optional JSON manifest mapping eval ArrayRecord shard paths to record counts."
  )
  grain_write_file_manifest: bool = Field(
      False,
      description=(
          "If True and grain_train_file_manifest_path or grain_eval_file_manifest_path does not exist yet, count "
          "shards normally and write the resolved {shard_path: num_records} JSON manifest from loading host 0 for "
          "reuse in subsequent runs. Existing manifest files are kept unchanged and never overwritten."
      ),
  )
  grain_shuffle_buffer_size: int = Field(100, description="Shuffle buffer size when using Parquet or TFRecord.")

  @model_validator(mode="after")
  def validate_grain_file_manifest(self) -> "GrainDataset":
    """Validates ArrayRecord file manifest config fields."""
    has_manifest_path = bool(self.grain_train_file_manifest_path or self.grain_eval_file_manifest_path)
    if has_manifest_path and self.grain_file_type != "arrayrecord":
      raise ValueError(
          "grain_train_file_manifest_path and grain_eval_file_manifest_path only support "
          f"grain_file_type='arrayrecord', got {self.grain_file_type!r}."
      )
    if self.grain_write_file_manifest:
      if not has_manifest_path:
        raise ValueError(
            "grain_write_file_manifest=True requires grain_train_file_manifest_path or "
            "grain_eval_file_manifest_path to be set."
        )
      if (
          self.grain_train_file_manifest_path
          and self.grain_eval_file_manifest_path
          and self.grain_train_file_manifest_path == self.grain_eval_file_manifest_path
      ):
        raise ValueError(
            "grain_write_file_manifest=True requires distinct grain_train_file_manifest_path and "
            "grain_eval_file_manifest_path when both are configured."
        )
    return self


class MMapDataset(BaseModel):
  """Configuration for ``grain_file_type='mmap'`` and ``'mmap_npy'``."""

  mmap_eod_id: int = Field(0, description="EOD token ID already present in the preprocessed Megatron data.")
  blend_cache_dir: PathStr = Field(
      "", description="Optional runtime cache for multi-dataset mmap_npy global blend dispatch indices."
  )
  blend_index_dir: PathStr = Field(
      "", description="Optional directory containing pre-generated dataset_index.npy and dataset_sample_index.npy."
  )
  reset_attention_mask: bool = Field(
      True, description="Start a new attention segment and reset positions after every retained EOD boundary."
  )
  eod_mask_loss: bool = Field(False, description="Exclude positions whose input token is EOD from the loss.")
  packing_max_segments_per_sample: int = Field(
      25,
      description=(
          "Short-segment merge divisor: max_target_length // value. Only used with reset_attention_mask=True; "
          "set <=0 to retain every EOD boundary."
      ),
  )
  mmap_split_sentences: bool = Field(
      False, description="Whether preprocessing used --split-sentences; enables document-level indexing when true."
  )
  mmap_npy_split: str = Field(
      "", description="mmap_npy split ratio, e.g. '99,1'; training uses split 0 and evaluation uses split 1."
  )


class OlmoGrainDataset(BaseModel):
  """Configuration for the OLMo numpy fixed-seq-length input pipeline (dataset_type=olmo_grain).

  Separate from the standard grain config because this pipeline reads
  pre-tokenized fixed-length sequences from raw npy files (one ``int32``
  token per element, ``sequence_length`` from an index JSON), not
  arrayrecord/tfds shards — so flags like ``grain_train_files`` /
  ``packing`` don't apply.

  Worker count, per-worker buffer size, and shuffle seed reuse the standard
  grain flags (``grain_worker_count``, ``grain_per_worker_buffer_size``,
  ``data_shuffle_seed``); only OLMo-specific fields are listed here.
  """

  olmo_index_path: PathStr = Field(
      "",
      description="Path or gs:// URI to the JSON index from build_olmo_npy_index.py.",
  )
  olmo_path_remap_from: PathStr = Field(
      "",
      description="If set, rewrite index file paths starting with this prefix to olmo_path_remap_to.",
  )
  olmo_path_remap_to: PathStr = Field(
      "",
      description="Replacement prefix used together with olmo_path_remap_from (e.g. /mnt/disks/.../).",
  )
  olmo_apply_ngram_filter: bool = Field(True, description="Mask repetitive instances per OLMo-core's repetition filter.")


class DPO(BaseModel):
  """Configuration for DPO and ORPO preference optimization algorithms."""

  algo: Literal["dpo", "orpo"] = Field("dpo", description="Alignment algorithm to use.")
  dpo_beta: float = Field(0.1, description="Beta parameter for DPO.")
  orpo_lambda: float = Field(0.1, description="Weight for preference loss in ORPO.")
  dpo_label_smoothing: float = Field(0.0, ge=0.0, le=1.0, description="Label smoothing for DPO.")
  max_prompt_length: int | None = Field(
      None,
      gt=0,
      description="Maximum length for prompt. If None, defaults to half of max_target_length.",
  )


class FineTuning(BaseModel):
  """Configuration for fine-tuning methods like DPO, SFT, and GRPO."""

  use_dpo: bool = Field(False, description="If True, enables Direct Preference Optimization training.")
  use_sft: bool = Field(False, description="If True, enables Supervised Fine-Tuning.")
  sft_train_on_completion_only: bool = Field(
      False, description="If True, trains only on the completion part of the text."
  )
  sft_label_mode: Literal["generation_blocks", "prefix"] = Field(
      "generation_blocks",
      description=(
          "Strategy for computing SFT completion loss spans: 'generation_blocks' uses chat template "
          "{% generation %} blocks when available; 'prefix' derives spans from prefix comparisons and "
          "boundary probes."
      ),
  )
  formatting_func_path: str = Field(
      "",
      description="Path to the custom data formatting function for SFT.",
  )
  formatting_func_kwargs: dict = Field(
      default_factory=dict,
      description="Keyword arguments to pass to the custom data formatting function for SFT.",
  )
  use_grpo: None | bool = Field(None, description="If True, enables Group Relative Policy Optimization.")
  use_dp_sft: bool = Field(
      False,
      description=(
          "If True, enforces record-level Differentially Private LoRA SFT config invariants "
          "for per-example DP-SFT primitives. Existing non-DP training entrypoints fail closed "
          "when this flag is enabled."
      ),
  )
  dp_loss_normalization: Literal["per_example_tokens", "fixed_sequence_length"] = Field(
      "per_example_tokens",
      description="Per-example SFT loss denominator used before per-example gradient clipping.",
  )
  dp_epsilon: float = Field(
      4.0,
      description="Target privacy budget epsilon (> 0) for record-level DP-SFT calibration.",
  )
  dp_delta: float = Field(
      1e-5,
      description="Target privacy failure probability delta in (0, 1) for DP-SFT calibration.",
  )
  dp_clip_norm: float = Field(
      1.0,
      description="Maximum global L2 norm (> 0) applied to each per-example gradient before aggregation.",
  )
  dp_num_bands: int = Field(
      1,
      description="Number of correlation bands (>= 1) for BandMF noise addition (1 = i.i.d. Gaussian DP-SGD).",
  )
  dp_expected_participations: float = Field(
      1.0,
      description="Expected number of times each training record participates across all DP-SFT steps.",
  )
  dp_microbatch_size: None | int = Field(
      None,
      description="Optional sequential microbatch size (>= 1) inside per-example clipped gradient computation.",
  )
  dp_expected_batch_size: int = Field(
      0,
      description=(
          "Public expected logical batch size used to normalize summed clipped gradients; "
          "0 defaults to global_batch_size_to_train_on."
      ),
  )
  dp_noise_seed: None | int = Field(
      None,
      description="Optional integer PRNG seed for DP noise addition; None draws a fresh seed.",
  )


class LoRA(BaseModel):
  """Configuration for LoRA / QLoRA adapters."""

  model_config = ConfigDict(extra="forbid")

  enable_lora: bool = Field(False, description="If True, enables LoRA/QLoRA during fine-tuning.")
  lora_rank: NonNegativeInt = Field(0, description="LoRA rank. Set >0 when LoRA is enabled.")
  lora_alpha: NonNegativeFloat = Field(0.0, description="LoRA alpha scaling factor.")
  lora_module_path: str = Field(
      "",
      description=(
          "Regex identifying target NNX modules for LoRA. "
          "Example for standard models: 'decoder/layers/.*(self_attention/(query|out)|mlp/(wi_0|wo))'. "
          "Example for MoE: 'decoder/scanned_blocks/layers.*/.*(MoeBlock_0|shared_experts)/(wi_0|wo)'."
      ),
  )
  lora_weight_qtype: str | None = Field(
      None,
      description=("Optional quantization type for QLoRA (e.g., 'nf4'). If set, QLoRA is applied."),
  )
  lora_tile_size: NonNegativeInt | None = Field(
      None,
      description=("Tile size for block-wise quantization. Typically 32 or 64."),
  )
  lora_restore_path: PathStr = Field(
      "",
      description=("Optional path to LoRA weights to load before training. Ignored if the current run is resumed."),
  )


class Distillation(BaseModel):
  """Configuration for Knowledge Distillation."""

  # --- Overrides ---
  # These dictionaries allow flexible configuration injection for Student/Teacher
  # without needing to duplicate the entire MaxText schema here.
  student_overrides: dict[str, Any] = Field(
      default_factory=dict,
      description="Overrides specific to the Student model (e.g., {'num_query_heads': 16}).",
  )
  teacher_overrides: dict[str, Any] = Field(
      default_factory=dict,
      description="Overrides specific to the Teacher model (e.g., {'num_query_heads': 64}).",
  )

  # --- Offline Distillation Field ---
  offline_data_dir: Optional[str] = Field(
      None,
      description="GCS or local path to the pre-generated ArrayRecord teacher data.",
  )

  # --- Loss Params ---
  distill_alpha: float = Field(0.5, description="Weight for the distillation loss component.")
  distill_temperature: float = Field(1.0, description="Temperature for distillation softening.")
  distill_beta: float = Field(0.0, description="Weight for the feature loss component. Use 0.0 to disable")
  distill_feature_loss_type: Literal["cosine", "l2"] = Field(
      "cosine",
      description="The type of loss to use for feature distillation ('cosine' or 'l2').",
  )
  distill_layer_indices: None | list = Field(None, description="Feature indices for feature loss.")
  distill_fused_lm_head: bool = Field(
      False,
      description=(
          "If True, the model returns (hidden_states, embedding_table) instead of logits in training mode and the "
          "distillation losses project to logits in sequence chunks (distill_lm_head_chunks), so full-vocabulary "
          "logits are never materialized for the whole sequence. Each model's normalize_embedding_logits, "
          "final_logits_soft_cap and logits_dot_in_fp32 are applied. Requires logits_via_embedding=True."
      ),
  )
  distill_share_frozen_teacher_weights: bool = Field(
      False,
      description=(
          "If True (online distillation with student_params_to_update), frozen student params whose shape, dtype, "
          "sharding and values equal the teacher param at the same path reference the teacher's array, so they are "
          "stored once in device memory."
      ),
  )
  distill_save_trainable_params_only: bool = Field(
      False,
      description=(
          "If True, distillation checkpoints contain only the student params matching student_params_to_update "
          "(plus optimizer state unless distill_skip_optimizer_checkpoint), and restore loads them onto the "
          "student initialized from load_parameters_path."
      ),
  )
  distill_skip_optimizer_checkpoint: bool = Field(
      False,
      description=(
          "If True, distillation checkpoints do not contain the optimizer state. On resume the optimizer starts "
          "fresh, with its step counters set to the restored step so the learning-rate schedule continues."
      ),
  )
  distill_offload_unshared_teacher_params: bool = Field(
      False,
      description=(
          "If True (online distillation only), after optional frozen-weight sharing, unshared teacher parameters "
          "are moved to pinned host memory and staged to device per layer during the teacher forward pass."
      ),
  )
  distill_donate_model: bool = Field(
      False,
      description=(
          "If True, the jitted distillation train step donates the model buffers alongside optimizer and "
          "gradient-accumulator buffers so updated student parameters reuse their HBM buffers."
      ),
  )
  distill_skip_grad_norm: bool = Field(
      False,
      description=(
          "If True, skip computing `optax.global_norm(grads)` in the distillation train step (reporting 0.0) "
          "to avoid keeping full gradients live across the norm reduction."
      ),
  )
  distill_checkpoint_steps: list[int] = Field(
      default_factory=list,
      description=(
          "Optional explicit list of non-negative training steps at which to save distillation checkpoints "
          "(via Orbax SpecificStepsPolicy); empty falls back to checkpoint_period."
      ),
  )
  distill_lm_head_chunks: PositiveInt = Field(
      8,
      description=(
          "Number of sequence chunks used by distill_fused_lm_head (training and eval). Must divide max_target_length."
      ),
  )
  distill_alpha_end: Optional[float] = Field(None, description="Target alpha at end of training. None keeps alpha fixed.")
  distill_alpha_schedule: Literal["constant", "linear", "cosine"] = Field(
      "constant",
      description="Schedule type for alpha annealing ('constant', 'linear', or 'cosine').",
  )
  distill_temperature_end: Optional[float] = Field(
      None,
      description="Target temperature at end of training. None keeps temperature fixed.",
  )
  distill_temperature_schedule: Literal["constant", "linear", "cosine"] = Field(
      "constant",
      description="Schedule type for temperature annealing ('constant', 'linear', or 'cosine').",
  )
  distill_beta_end: Optional[float] = Field(
      None,
      description="Target beta_feature at end of training. None keeps beta fixed.",
  )
  distill_beta_schedule: Literal["constant", "linear", "cosine"] = Field(
      "constant",
      description="Schedule type for beta annealing ('constant', 'linear', or 'cosine').",
  )
  distill_reverse_kl_weight: float = Field(
      0.0,
      ge=0.0,
      le=1.0,
      allow_inf_nan=False,
      description=(
          "Weight w of the reverse KL(student || teacher) in the soft distillation loss "
          "(1 - w) * KL(teacher || student) + w * KL(student || teacher). 0.0 (default) is the forward KL. "
          "Requires online distillation (offline_data_dir unset)."
      ),
  )
  distill_offline_grpo_advantages_path: str = Field(
      "",
      description=(
          "If set, path to a .npy vector with one advantage per training sequence (in input pipeline order). "
          "Enables offline GRPO: the first len(advantages) // global_batch_size_to_load batches are cached with the "
          "initial student's target log-probs and replayed, and the logit loss becomes the PPO-clip policy loss plus "
          "distill_grpo_kl_weight times the teacher KL. Requires online distillation, packing=False, and "
          "enable_data_shuffling=False."
      ),
  )
  distill_grpo_clip_eps: float = Field(0.2, gt=0.0, description="PPO clip range of the offline GRPO policy loss.")
  distill_grpo_kl_weight: NonNegativeFloat = Field(
      0.25, description="Weight of the teacher KL anchor (soft loss) added to the offline GRPO policy loss."
  )
  distill_grpo_pos_only_kl: bool = Field(
      True,
      description=(
          "When offline GRPO is active, apply the teacher KL anchor only to positive-advantage tokens "
          "(advantages > 0) and normalize soft_loss_mean by the positive KL token count."
      ),
  )
  distill_grpo_seq_norm: bool = Field(
      True,
      description=(
          "When offline GRPO is active, normalize the PPO policy loss per sequence (inverse to effective sequence "
          "length across active sequences) and restrict negative-advantage penalties to non-stop tokens within the "
          "last distill_grpo_neg_tail_tokens valid tokens."
      ),
  )
  distill_grpo_neg_tail_tokens: PositiveInt = Field(
      128,
      description=(
          "Trailing valid-token window length on negative-advantage trajectories when distill_grpo_seq_norm=True "
          "(non-stop tokens within this trailing window are penalized)."
      ),
  )
  distill_grpo_stop_token_ids: list[int] = Field(
      default_factory=list,
      description=(
          "Token IDs excluded from negative-advantage tail penalties when distill_grpo_seq_norm=True "
          "(empty by default; e.g. set [1, 106] for Gemma EOS/turn stop tokens)."
      ),
  )
  distill_kl_early_stop_enable: bool = Field(
      False,
      description=(
          "If True, stop distillation training early once the windowed KL(T=1) divergence stops improving "
          "(see distill_kl_early_stop_*). The window summaries are logged and written to "
          "<base_output_directory>/<run_name>/kl_soft_stop_history.jsonl."
      ),
  )
  distill_kl_early_stop_metric: Literal["norm_kl", "raw_kl"] = Field(
      "norm_kl",
      description=(
          "KL soft-stop indicator: 'raw_kl' (window mean KL) or 'norm_kl' (window mean KL divided by the window "
          "mean teacher NLL, log of the teacher perplexity)."
      ),
  )
  distill_kl_early_stop_window: PositiveInt = Field(500, description="KL soft-stop window length in training steps.")
  distill_kl_early_stop_patience: PositiveInt = Field(
      2, description="Number of non-improving KL soft-stop windows after which training stops."
  )
  distill_kl_early_stop_rel_tol: NonNegativeFloat = Field(
      0.0075,
      allow_inf_nan=False,
      description=(
          "Minimum relative improvement of the KL soft-stop indicator over its best value for a window to count as "
          "improving."
      ),
  )
  distill_kl_early_stop_min_step: NonNegativeInt = Field(
      2500, description="Non-improving KL soft-stop windows only count (and training only stops) from this step on."
  )

  # --- Learn to init related parameters --
  learn_to_init_mode: bool = Field(False, description="Runs in the learn-to-init mode only")

  lti_use_general_linear_map: bool = Field(
      False,
      description="enable general map (i.e. single learnable projection instead of the bi-linear mapping. "
      "Needs much more HBM.",
  )

  distill_weights_copy_map: dict[str, Any] = Field(
      default_factory=dict,
      description="Dictionary of copying original teacher weights to the student model.",
  )

  distill_student_weights_share_map: dict[str, Any] = Field(
      default_factory=dict,
      description="Experimental weight sharing map inside the student model for learn-to-init phase",
  )

  attn_module_name: Optional[str] = Field(
      None,
      description="Attention nnx module attribute name to augment with LTI logic",
  )

  lti_layer_indices: Optional[list[int]] = Field(
      None,
      description="List of layer indices to apply LTI modifications. If None, applied to all layers.",
  )
  # ---------------------------------------

  # --- Distillation freezing filter --
  student_params_to_update: None | list = Field(
      None,
      description="a list of model param name templates to finetune in the student model. "
      "The other parameters will be frozen if this attribute is non empty)",
  )

  @model_validator(mode="after")
  def _validate_distillation_kl_early_stop(self) -> "Distillation":
    """Validates `distill_kl_early_stop_*` across both `MaxTextConfig` and `RLConfig`."""
    if self.distill_kl_early_stop_enable and self.offline_data_dir:
      raise ValueError("distill_kl_early_stop_enable requires online distillation (offline_data_dir unset).")
    return self

  @model_validator(mode="after")
  def _validate_distillation_options(self) -> "Distillation":
    """Validates distillation options across both `MaxTextConfig` and `RLConfig`."""
    if self.distill_reverse_kl_weight > 0.0 and self.offline_data_dir:
      raise ValueError("distill_reverse_kl_weight > 0 requires online distillation (offline_data_dir unset).")
    student_overrides = self.student_overrides or {}
    if self.distill_share_frozen_teacher_weights:
      if not (self.student_params_to_update or student_overrides.get("student_params_to_update")):
        raise ValueError(
            "distill_share_frozen_teacher_weights requires student_params_to_update (only frozen params are shared)."
        )
      if self.offline_data_dir:
        raise ValueError("distill_share_frozen_teacher_weights requires online distillation (offline_data_dir unset).")
    if self.distill_save_trainable_params_only and not (
        self.student_params_to_update or student_overrides.get("student_params_to_update")
    ):
      raise ValueError("distill_save_trainable_params_only requires student_params_to_update.")
    if self.distill_offload_unshared_teacher_params and self.offline_data_dir:
      raise ValueError("distill_offload_unshared_teacher_params requires online distillation (offline_data_dir unset).")
    if any(step < 0 for step in self.distill_checkpoint_steps):
      raise ValueError(f"distill_checkpoint_steps entries must be non-negative, got {self.distill_checkpoint_steps}.")
    return self


class TrainingLoop(BaseModel):
  """Configuration for the main training loop, evaluation, and reproducibility."""

  training_objective: Literal["causal_lm", "block_diffusion"] = Field(
      "causal_lm",
      description="The token-prediction objective used to prepare targets and compute loss.",
  )
  block_diffusion_mask_id: int = Field(
      -1,
      description="The tokenizer mask-token id required by the block-diffusion training objective.",
  )
  block_diffusion_min_noise: float = Field(
      1.0e-3,
      gt=0.0,
      le=1.0,
      description="The minimum corruption probability sampled independently for each block.",
  )
  block_diffusion_logit_alignment: Literal["same_position", "shifted"] = Field(
      "same_position",
      description="How model logits align to clean target-token positions.",
  )
  block_diffusion_canvas_policy: Literal["all_masked", "seed_and_mask"] = Field(
      "all_masked",
      description="Whether every block is fully maskable or begins with a clean anchor token.",
  )
  steps: int = Field(
      150_001,
      ge=-1,
      description="Total number of training steps. -1 defaults to learning_rate_schedule_steps.",
  )
  log_period: int = Field(100, description="Frequency (in steps) to log metrics and flush Tensorboard.")
  eval_start_step: int = Field(
      0,
      ge=0,
      description="Start evaluation when training step is >= eval_start_step.",
  )
  eval_interval: int = Field(
      -1,
      description="Run evaluation every N training steps. -1 disables interval-based evaluation.",
  )
  eval_steps: int = Field(
      -1,
      description="Number of steps to run for each evaluation. -1 runs on entire eval split.",
  )
  target_eval_loss: float = Field(
      0.0,
      description="If set, training will stop early when this evaluation loss is reached.",
  )
  abort_on_nan_loss: bool = Field(True, description="Check for NaN values and abort training.")
  abort_on_inf_loss: bool = Field(True, description="Check for Inf values and abort training.")
  enable_dropout: bool = Field(True, description="Enables dropout in the model.")
  dropout_rate: float = Field(0.0, ge=0.0, le=1.0, description="The dropout rate.")
  enable_data_shuffling: bool = Field(True, description="Enables shuffling of the training data.")
  data_shuffle_seed: int = Field(0, description="Seed for data shuffling.")
  init_weights_seed: int = Field(0, description="Seed for model weight initialization.")
  max_inflight_computations: int = Field(2, description="Maximum number of inflight computations on device.")
  block_state_before_run_start: bool = Field(
      False,
      description=(
          "Before init_stop/run_start: jax.block_until_ready(state), evaluate the learning-rate schedule once "
          "(compiles its small eager ops) and run a cross-host barrier. Does not touch the dataset."
      ),
  )
  warm_input_reshard_before_run_start: bool = Field(
      False,
      description=(
          "Before init_stop/run_start: reshard an all-zero synthetic batch through the same host->global->input "
          "sharding path as the data loader (sharding.device_put_batch), so the reshard program is compiled outside "
          "the timer. No dataset access."
      ),
  )
  warm_eval_input_reshard_before_run_start: bool = Field(
      False,
      description=(
          "Before init_stop/run_start: reshard an all-zero synthetic eval batch through the eval loop's "
          "host->global->eval-input sharding path (the same sharding.device_put_batch call the eval loop makes), so "
          "the eval reshard program is compiled outside the timer. No dataset access."
      ),
  )
  eval_cache_prefill_in_background: bool = Field(
      False,
      description=(
          "Right after run_start (inside the timed region): a daemon thread iterates the eval tf.data pipeline once "
          "so its in-memory cache() is complete before the first eval; the eval file reads then overlap training "
          "steps instead of being paid serially inside the first eval. tf.data (c4_mlperf) eval loaders only."
      ),
  )
  train_shard_in_read: bool = Field(
      False,
      description=(
          "c4_mlperf train split: shard by file in tfds (host i opens files i, i+n, ...) instead of reading the full "
          "stream and keeping every n-th example. Needs at least as many files as data-loading hosts."
      ),
  )
  train_interleave_cycle_length: int = Field(
      -1,
      description=(
          "c4_mlperf train split: tfds interleave_cycle_length, i.e. number of files read concurrently per host "
          "(-1 = tfds default of 16). With train_shard_in_read, keep this below the files per host so that "
          "data_shuffle_seed changes which files are read first."
      ),
  )


class ManifoldConstrainedHyperConnections(BaseModel):
  """Configuration for DeepSeek Manifold-Constrained Hyper Connections (mHC)."""

  mhc_expansion_rate: PositiveInt = Field(1, description="The number of parallel streams in Hyper Connection.")
  sinkhorn_iterations: PositiveInt = Field(20, description="The number of iterations for the Sinkhorn-Knopp algorithm.")
  enable_mhc_lite: bool = Field(
      False,
      description=(
          "Whether to generate the MHC doubly stochastic matrix via "
          "permutation-based convex combination rather than Sinkhorn-Knopp. "
          "Practical only for a small mhc_expansion_rate (e.g., k=4)."
      ),
  )
  use_mhc_pallas_kernel: bool = Field(
      False,
      description=(
          "Whether to use the Pallas TPU kernel implementation for"
          " mHC-lite when running on TPU. Requires enable_mhc_lite=True."
      ),
  )
  mhc_pallas_kernel_fwd_block_size: int = Field(
      256,
      description="Block size for forward pass of MHC Pallas kernel.",
  )
  mhc_pallas_kernel_bwd_block_size: int = Field(
      128,
      description=(
          "Block size for backward pass of MHC Pallas kernel. Default of 128 is"
          " optimal for TPU v7 memory constraints; 256 is optimal for TPU v6."
      ),
  )
  mhc_pallas_kernel_bwd_feature_block_size: int = Field(
      1024,
      description=("Feature block size for backward pass of MHC Pallas kernel."),
  )
  te_mhc: bool = Field(
      False,
      description=(
          "Use Transformer Engine's fused Triton kernels for Sinkhorn mHC on NVIDIA GPUs."
          " Requires mhc_expansion_rate=4 and enable_mhc_lite=False."
      ),
  )

  mhc_split_axis_contraction: bool = Field(
      False,
      description=(
          "Whether to contract the mHC rate and embed axes separately instead of flattening them, "
          "so the activation's TP-sharded embed dim is never all-gathered. Changes the checkpoint layout of "
          "mhc_norm.scale and pre/post/res_alpha; see base.yml."
      ),
  )

  @model_validator(mode="after")
  def validate_mhc_kernel(self) -> "ManifoldConstrainedHyperConnections":
    """Validates mHC / HY4 iHC Pallas and TE kernel compatibility."""
    if (
        self.use_mhc_pallas_kernel
        and not self.enable_mhc_lite
        and getattr(self, "decoder_block", None) != DecoderBlockType.HY4
    ):
      raise ValueError("use_mhc_pallas_kernel=True requires enable_mhc_lite=True (or decoder_block='hy4').")
    if self.te_mhc:
      if self.mhc_expansion_rate != 4:
        raise ValueError(f"`te_mhc=True` requires `mhc_expansion_rate=4`, got {self.mhc_expansion_rate}.")
      if self.enable_mhc_lite or self.use_mhc_pallas_kernel:
        raise ValueError("`te_mhc=True` requires `enable_mhc_lite=False` and `use_mhc_pallas_kernel=False`.")
    if self.use_mhc_pallas_kernel and self.mhc_split_axis_contraction:
      raise ValueError("use_mhc_pallas_kernel=True is not supported with mhc_split_axis_contraction=True.")
    if self.te_mhc and self.mhc_split_axis_contraction:
      raise ValueError("te_mhc=True is not supported with mhc_split_axis_contraction=True.")
    return self


class DilocoParams(BaseModel):
  """Diloco Hyperparameters"""

  enable_diloco: bool = Field(False, description="Enable Diloco parallelism")
  diloco_sync_period: PositiveInt = Field(36, description="Diloco sync period.")

  @model_validator(mode="after")
  def validate_streaming_diloco_params(self) -> "DilocoParams":
    """Validates streaming DiLoCo parameters."""
    if self.enable_streaming_diloco:
      if not self.enable_diloco:
        raise ValueError("enable_diloco must be True when enable_streaming_diloco is True.")
      if self.num_diloco_fragments is None:
        raise ValueError("num_diloco_fragments must be specified when enable_streaming_diloco is True.")
      if self.num_diloco_fragments < 2:
        raise ValueError(
            f"num_diloco_fragments ({self.num_diloco_fragments}) must be at least 2 when enable_streaming_diloco "
            "is True (1 for non-scanned parameters, at least 1 for scanned layers)."
        )
      # Mirrors fragmenter.get_streaming_schedule, which rounds the per-fragment interval.
      steps_between_syncs = max(1, int(round(self.diloco_sync_period / self.num_diloco_fragments)))
      effective_sync_period = steps_between_syncs * self.num_diloco_fragments
      if self.diloco_sync_period % self.num_diloco_fragments != 0:
        max_logging.warning(
            f"diloco_sync_period ({self.diloco_sync_period}) is not a multiple of num_diloco_fragments"
            f" ({self.num_diloco_fragments}): streaming DiLoCo syncs a fragment every {steps_between_syncs} steps, so"
            f" each fragment is synced every {effective_sync_period} steps."
        )
      # Outer state.params stores one synced copy per fragment, so delaying apply by a full
      # sync period or more would overwrite a fragment before its prior sync is applied.
      if self.num_communication_overlapping_steps >= effective_sync_period:
        raise ValueError(
            f"num_communication_overlapping_steps ({self.num_communication_overlapping_steps}) must be less than the"
            f" effective streaming sync period ({effective_sync_period})."
        )
    if self.diloco_bucketize_non_scanned and not self.enable_streaming_diloco:
      raise ValueError("diloco_bucketize_non_scanned requires enable_streaming_diloco=True.")
    if self.diloco_bucketize_non_scanned and self.num_diloco_fragments < 3:
      raise ValueError(
          f"diloco_bucketize_non_scanned requires num_diloco_fragments >= 3, got {self.num_diloco_fragments}: with a"
          " single layer fragment, bucketized matrices would move whole into it."
      )
    return self

  diloco_outer_lr: float = Field(0.3, description="learning rate for outer optimizer.")
  diloco_outer_momentum: float = Field(0.9, description="momentum for outer optimizer.")
  dcn_bandwidth_limit: str = Field(
      "", description="Programmatic DCN egress bandwidth limit per VM (e.g., '28gbit'). Empty means no limit."
  )
  dcn_bandwidth_burst: str = Field("10mb", description="Burst size for Token Bucket Filter (TBF) traffic shaping.")
  dcn_bandwidth_latency: str = Field(
      "50ms",
      description="Latency threshold for Token Bucket Filter (TBF) traffic shaping.",
  )
  dcn_bandwidth_interface: str = Field("eth0", description="Network interface to apply bandwidth limits on.")

  # Streaming DiLoCo parameters
  enable_streaming_diloco: bool = Field(
      False,
      description=(
          "Enable streaming DiLoCo parallelism (https://arxiv.org/abs/2501.18512). Streaming DiLoCo partitions"
          " model parameters into fragments and pipelines cross-island synchronization one fragment per inner step,"
          " overlapping inter-cluster communication with accelerator computation."
      ),
  )
  num_diloco_fragments: int | None = Field(
      None,
      description=(
          "Total number of fragments to partition the model layers into (including 1 fragment for non-scanned"
          " parameters). Required when enable_streaming_diloco is True."
      ),
  )
  use_sequential_layers: bool = Field(False, description="Whether to sync layers sequentially (or interleaved).")
  diloco_bucketize_non_scanned: bool = Field(
      False,
      description=(
          "Split non-scanned matrices (ndim >= 2, e.g. embedding table, output projection) across the layer"
          " fragments instead of syncing them whole in fragment 0, so every streaming DiLoCo step moves a similar"
          " number of bytes. Each matrix is split along its longest unsharded axis with at least"
          " num_diloco_fragments - 1 indices (vocab under FSDP), whatever its size; a matrix whose long axes are all"
          " sharded (e.g. vocab under tensor parallelism) stays whole in fragment 0. Requires"
          " num_diloco_fragments >= 3."
      ),
  )
  num_communication_overlapping_steps: NonNegativeInt = Field(
      0, description="Steps of communication overlap with computation. \\tau from the paper."
  )
  communication_overlapping_alpha: float = Field(
      0.0,
      ge=0.0,
      le=1.0,
      description=(
          "Interpolation factor between local and global parameters. alpha=1"
          " means no communication between islands, alpha=0 means discards any"
          " updates done in the inner optimizer in the first"
          " `num_communication_overlapping_steps` steps. alpha=0.5 does a"
          " uniform average between the local fragment parameters and the"
          " globally shared one."
      ),
  )

  # Threaded (non-SPMD) streaming DiLoCo parameters
  enable_threaded_diloco: bool = Field(
      False,
      description=(
          "Run streaming DiLoCo with one host thread per learner and an outer optimizer on colocated CPU devices"
          " (trainers/diloco/threaded_diloco.py) instead of one SPMD program. Requires a single controller."
          " Does not checkpoint or export the outer parameters, and eval uses each learner's inner parameters."
      ),
  )
  threaded_diloco_replicate_outer_step: bool = Field(
      True,
      description=(
          "Stack all learners' colocated CPU submeshes along `diloco` into one syncer mesh so outer averaging uses an"
          " XLA all-reduce and each learner gets its updated fragment locally. If False, only learner 0's CPU devices"
          " hold the outer state and run the outer step, and the result is copied to the other learners."
      ),
  )
  threaded_diloco_transport_timeout_seconds: PositiveFloat = Field(
      3600.0,
      description=(
          "Progress-based deadlock guard for learner <-> syncer messages. Starts only after every learner completes"
          " setup, the layout check, and its first compiled step, and resets whenever any mailbox receives a message."
          " Must exceed the longest legitimate quiet interval between sync messages (roughly"
          " `steps_between_syncs * step_time` plus any inline eval or profiler queue drain)."
      ),
  )


class Optimizer(BaseModel):
  """Configuration for the optimizer and learning rate schedule."""

  opt_type: OptimizerType = Field(OptimizerType.ADAMW, description="The type of optimizer to use.")
  param_update_stochastic_rounding: bool = Field(
      False,
      description=(
          "Apply optimizer updates to low-precision (bf16) params with stochastic rounding instead of"
          " round-to-nearest. Without an fp32 master copy, updates far below the bf16 ulp of a weight"
          " (e.g. Muon's ~lr/sqrt(d) per-element updates) are otherwise rounded away."
      ),
  )
  optimizer_device_resident_gib: float = Field(
      0.0,
      description=(
          "With optimizer_memory_host_offload=True: keep the largest non-scalar optimizer state leaves, up to this"
          " many GiB per device, in device memory (HBM) between updates instead of pinned host memory. 0.0 (default)"
          " offloads every optimizer leaf."
      ),
  )
  skip_step_on_spikes: bool = Field(
      False,
      description="If True, skip the training step when loss or gradient spike is detected.",
  )
  skip_step_interval: PositiveInt = Field(
      128,
      description="The rolling interval to calculate the mean and standard deviation.",
  )
  skip_step_scaling_factor: float = Field(6.0, description="The scaling factor to determine if a spike occurred.")
  skip_step_on_nan: bool = Field(
      False,
      description=(
          "MaxTextTrainingEngine only. If True, skip the training step and preserve weights/optimizer state when the"
          " gradient norm is NaN/Inf."
      ),
  )
  gradient_accumulation_steps: PositiveInt = Field(
      1, description="Number of steps to accumulate gradients before updating."
  )
  use_tunix_gradient_accumulation: bool = Field(
      False,
      description="Whether to use the Tunix implementation for gradient accumulation.",
  )
  gradient_clipping_threshold: NonNegativeFloat = Field(
      1.0, description="The threshold for gradient clipping. 0 disables clipping."
  )
  learning_rate: NonNegativeFloat = Field(3.0e-5, description="The peak learning rate.")
  lr_schedule_type: LearningRateScheduleType = Field(
      LearningRateScheduleType.COSINE,
      description="The type of learning rate schedule to use.",
  )
  learning_rate_final_fraction: float = Field(
      0.1,
      description="Final LR as a fraction of peak LR (applies to both cosine and WSD schedules).",
  )
  wsd_decay_steps_fraction: float = Field(
      0.1,
      ge=0.0,
      le=1.0,
      description="Fraction of total steps for decay phase in WSD schedule.",
  )
  wsd_decay_style: WsdDecayStyle = Field(
      WsdDecayStyle.LINEAR,
      description="The decay style for WSD schedule ('linear' or 'cosine').",
  )
  warmup_steps_fraction: float = Field(0.1, ge=0.0, le=1.0, description="Fraction of total steps for LR warmup.")
  learning_rate_schedule_steps: int = Field(
      -1,
      ge=-1,
      description="Total steps for the LR schedule. -1 defaults to `steps`.",
  )
  trainable_parameters_mask: list[str] = Field(
      default_factory=list,
      description=(
          "List of parameter names/patterns to train. If non-empty, all other parameters will be frozen, "
          "example: ['.*indexer.*']. If empty (default), all parameters are trained."
      ),
  )

  @model_validator(mode="after")
  def validate_optimizer_device_resident_gib(self) -> "Optimizer":
    """Validates optimizer_device_resident_gib is finite and non-negative."""
    gib = self.optimizer_device_resident_gib
    if not math.isfinite(gib) or gib < 0:
      raise ValueError(f"optimizer_device_resident_gib must be a finite number >= 0, got {gib}.")
    return self


class AdamPaxLowMemory(BaseModel):
  """Configuration specific to the `adam_pax_low_memory` optimizer (shares `adam_*` settings with AdamW)."""

  bf16_update_rounding: Literal["nearest", "kahan", "stochastic"] = Field(
      "nearest",
      description=(
          "Rounding of bf16 parameter updates for opt_type='adam_pax_low_memory': 'nearest' (round to nearest), "
          "'kahan' (deterministic Kahan-compensated summation; keeps a residual with the bf16 params' shape "
          "and dtype in optimizer state), or 'stochastic' (unbiased stochastic rounding). Non-default values require "
          "opt_type='adam_pax_low_memory'. The rounding happens inside the optimizer built by "
          "optimizers.get_optimizer, independently of the training loop. With scan_layers=True, get_optimizer needs "
          "the NNX model, which the distillation trainer doesn't pass (so distillation needs scan_layers=False); the "
          "RL trainer builds its own AdamW optimizer, so RLConfig only validates this option. "
          "param_update_stochastic_rounding instead stochastically rounds at apply time, for any optimizer, on the "
          "pre-training and training-engine paths. The two cannot be combined."
      ),
  )
  stochastic_rounding_seed: int = Field(
      0,
      description=(
          "PRNG seed for bf16_update_rounding='stochastic' (param_update_stochastic_rounding is seeded from "
          "init_weights_seed instead)."
      ),
  )
  moe_expert_lr_multiplier: float = Field(
      1.0,
      gt=0.0,
      description=(
          "Learning-rate multiplier for routed MoE expert weights (wi/wi_0/wi_1/wo in a MoE block, excluding "
          "shared experts) with opt_type='adam_pax_low_memory'. 1.0 (default) leaves updates unchanged; other "
          "values require opt_type='adam_pax_low_memory'."
      ),
  )
  moe_expert_idle_aware_update: bool = Field(
      False,
      description=(
          "With opt_type='adam_pax_low_memory' and 3D routed MoE expert weights ([experts, in, out]), normalize "
          "routed MoE expert gradients by a blend of row and tensor-wide RMS, zero the first moment of "
          "zero-gradient entries, and keep the first moment (with a zero update, skipping weight decay) of experts "
          "that received no tokens in a step. Requires opt_type='adam_pax_low_memory', scan_layers=False, "
          "moe_flat_fsdp_weights=False, moe_use_fused_gmm3d=False, and no pipeline parallelism; the RL trainer "
          "builds its own AdamW optimizer, so RLConfig only validates this option."
      ),
  )


class Muon(BaseModel):
  """Configuration specific to the Muon optimizer."""

  muon_type: str = Field(
      "optax_muon",
      description=("Type of Muon optimizer: 'optax_muon' (or 'optax'), 'maxtext_muon' (or 'maxtext'), or 'split_muon'."),
  )
  muon_beta: float = Field(0.95, description="Decay rate for the exponentially weighted average of grads.")
  muon_weight_decay: float = Field(
      0.0,
      description=("Strength of the weight decay regularization. This is multiplied with" " the learning rate."),
  )
  muon_consistent_rms: float | None = Field(
      None,
      description="If None, apply width scaling to updates. If float, apply consistent rms scaling (recommend 0.2).",
  )
  muon_include_routers: bool = Field(
      True,
      description=(
          "Whether to apply Muon updates to MoE router matrices. If False," " routers are optimized with AdamW."
      ),
  )
  muon_use_all_to_all: bool = Field(
      False,
      description=(
          "Whether to use all-to-all communication during Newton-Schulz" " iterations in the maxtext_muon optimizer."
      ),
  )
  muon_ns_fp8_steps: int = Field(
      0,
      ge=0,
      description=(
          "Number of leading Newton-Schulz iterations to run in float8_e4m3fn with float32 hollow-diagonal "
          "splitting in maxtext_muon; remaining iterations run in the input dtype (0 disables FP8)."
      ),
  )

  @field_validator("muon_ns_fp8_steps", mode="before")
  @classmethod
  def _reject_bool_muon_ns_fp8_steps(cls, value: Any) -> Any:
    """Rejects bool coercion while preserving integer and numeric CLI inputs."""
    if isinstance(value, bool):
      raise ValueError("muon_ns_fp8_steps must be an int >= 0, not a bool.")
    return value

  muon_per_head_qkv: bool = Field(
      False,
      description=(
          "Whether to orthogonalize head-expanded (3D+) attention QKV"
          " projections independently per head (leaves `out` flattened;"
          " splits MLA `wkv_b` into separate K and V blocks per head;"
          " flat KDA `q_proj`/`k_proj`/`v_proj` head splitting is scoped to"
          " `decoder_block=kimi_linear`; changes QKV update direction and"
          " scaling, so enabling `use_qk_norm` is recommended)."
      ),
  )
  muon_adam_nesterov: bool = Field(True, description="Use Nesterov momentum in the AdamW branch of split_muon.")
  muon_adam_eps_placement: Literal["optax", "megatron"] = Field(
      "optax",
      description=(
          "Where the AdamW branch of split_muon adds adam_eps. 'optax': m_hat / (sqrt(v_hat) + eps). 'megatron': "
          "Megatron-LM's Muon, m / (sqrt(v) + eps) before the bias corrections, "
          "i.e. eps / sqrt(1 - adam_b2^t) in place of eps."
      ),
  )
  muon_use_adamw_mask: bool = Field(
      False,
      description="Apply `adamw_mask` (parameters excluded from weight decay) to both branches of split_muon.",
  )
  muon_momentum_style: Literal["optax", "megatron"] = Field(
      "optax",
      description=(
          "'optax': EMA momentum with bias correction. 'megatron': Megatron-LM's buf = muon_beta * buf + grad, "
          "orthogonalizing grad + muon_beta * buf."
      ),
  )
  muon_ns_dtype: Literal["", "float32", "bfloat16"] = Field(
      "",
      description="Newton-Schulz compute dtype for split_muon, e.g. 'bfloat16'. Empty: the momentum dtype.",
  )
  muon_ns_eps: float | None = Field(
      None,
      description="Newton-Schulz normalization eps for split_muon, X / (||X||_F + eps). None: adam_eps.",
  )
  muon_ns_eps_in_float32: bool = Field(
      False,
      description=(
          "Add muon_ns_eps to the Newton-Schulz norm in float32 and round the sum to muon_ns_dtype once, as torch "
          "adds a Python float to a bfloat16 tensor. False: eps is a muon_ns_dtype constant."
      ),
  )
  muon_ns_shard_batch: bool = Field(
      True,
      description=(
          "Shard the stacked matrices of a parameter (layers, experts, heads) over the whole mesh during "
          "split_muon Newton-Schulz instead of replicating their Gram matrices."
      ),
  )
  muon_batch_orthogonalize: bool = Field(
      False,
      description="Stack identically shaped split_muon momentum leaves into batched Newton-Schulz orthogonalization.",
  )
  muon_batch_max_merged: int = Field(
      65536,
      ge=1,
      description="Maximum stacked batch dimension when merging split_muon leaves for Newton-Schulz.",
  )

  @model_validator(mode="after")
  def _validate_split_muon_options(self) -> "Muon":
    """Validates muon_type-specific configuration flags."""
    if self.muon_ns_fp8_steps > 0 and self.muon_type not in ("maxtext", "maxtext_muon"):
      raise ValueError(f"muon_ns_fp8_steps > 0 requires muon_type='maxtext_muon', got muon_type={self.muon_type!r}.")
    if self.muon_type == "split_muon":
      if self.muon_use_all_to_all:
        raise ValueError("split_muon does not support muon_use_all_to_all.")
      return self
    split_only_defaults = {
        "muon_adam_nesterov": True,
        "muon_adam_eps_placement": "optax",
        "muon_use_adamw_mask": False,
        "muon_momentum_style": "optax",
        "muon_ns_dtype": "",
        "muon_ns_eps": None,
        "muon_ns_eps_in_float32": False,
        "muon_ns_shard_batch": True,
        "muon_batch_orthogonalize": False,
        "muon_batch_max_merged": 65536,
    }
    non_default = [name for name, default in split_only_defaults.items() if getattr(self, name) != default]
    if non_default:
      raise ValueError(f"{', '.join(non_default)} require muon_type='split_muon', got muon_type={self.muon_type!r}.")
    return self


class PositionalEmbedding(BaseModel):
  """General configuration for positional embeddings."""

  use_iota_embed: bool = Field(
      False,
      description="Use iota operator in Embed, an efficient way to represent positions.",
  )
  use_untrainable_positional_embedding: bool = Field(
      False, description="Use untrainable sinusoidal positional embeddings."
  )
  trainable_position_size: int = Field(
      -1,
      description="Enables GPT-3 style trainable positional embeddings if positive.",
  )
  nope_layer_interval: int = Field(-1, description="If positive, every N-th layer will NOT use RoPE (Llama4).")


class Rope(BaseModel):
  """Configuration for Rotary Positional Embedding (RoPE)."""

  rope_type: RopeType = Field(RopeType.DEFAULT, description="The type of RoPE to use.")
  rope_use_scale: bool = Field(True, description="Apply RoPE scaling for Llama3.1 style.")
  rope_min_timescale: int = Field(1, description="The minimum timescale for RoPE.")
  rope_max_timescale: int = Field(10_000, description="The maximum timescale for RoPE.")
  rope_linear_scaling_factor: float = Field(1.0, description="Linear scaling factor for 'default' RoPE implementation.")
  local_rope_max_timescale: int = Field(-1, description="If positive, used for local window attention RoPE.")
  global_rope_max_timescale: int = Field(-1, description="If positive, used for global attention RoPE.")
  global_rope_proportion: float = Field(0.25, description="Proportion of dimension to apply RoPE on in global layers.")
  local_rope_proportion: float = Field(1.0, description="Proportion of dimension to apply RoPE on in local layers.")


class YarnRope(BaseModel):
  """Configuration specific to YaRN (Yet another RoPE) scaling."""

  max_position_embeddings: int = Field(163840, description="The maximum position embeddings for YaRN scaling.")
  original_max_position_embeddings: int = Field(4096, description="The original max position embeddings before scaling.")
  rope_factor: int = Field(40, description="The scaling factor for YaRN.")
  beta_fast: int = Field(32, description="The 'beta_fast' parameter for YaRN.")
  beta_slow: int = Field(1, description="The 'beta_slow' parameter for YaRN.")
  mscale: float = Field(1.0, description="The 'mscale' parameter for YaRN.")
  rope_interleave: bool = Field(True, description="Whether RoPE sin/cos are interleaved vs concatenated.")
  rope_truncate: bool = Field(True, description="Whether to floor/ceil the correction range for YaRN.")
  rope_attention_scaling: bool = Field(
      False,
      description="Scale the rotary embedding output. Used by some models like gpt-oss.",
  )
  rope_pairwise: bool = Field(
      False,
      description=(
          "Keep rank-5 pair tensor intact "
          "[batch_size, sequence_length, num_heads, half_dim, 2] "
          "where half_dim represents the independent 2D rotation planes "
          "and 2 represents the real/imag coordinates, returning interleaved RoPE."
      ),
  )
  rope_direct_position_freqs: bool = Field(
      False,
      description=(
          "Compute YaRN RoPE angles directly from position * inv_freqs "
          "instead of indexing a [max_position_embeddings, half_dim] lookup table. "
          "Outputs differ for positions >= max_position_embeddings: the table lookup clamps them "
          "to the last row, while the direct computation uses the true angle."
      ),
  )
  rope_dot_pairwise: bool = Field(
      False,
      description=(
          "Keep rank-4 [batch, seq, heads, dim] tensor intact during pairwise RoPE "
          "via a block-skew matmul on the minor dimension instead of reshaping to rank-5."
      ),
  )

  @model_validator(mode="after")
  def validate_rope_pairwise(self) -> "YarnRope":
    if self.rope_pairwise and not self.rope_interleave:
      raise ValueError("rope_pairwise=True requires rope_interleave=True.")
    if self.rope_dot_pairwise and not self.rope_pairwise:
      raise ValueError("rope_dot_pairwise=True requires rope_pairwise=True.")
    return self


class InferenceGeneral(BaseModel):
  """General configuration for inference."""

  max_target_length: int = Field(2048, description="Maximum sequence length for the model.")
  max_prefill_predict_length: int = Field(64, description="Maximum length for the prefill stage in decoding.")
  prompt: str = Field("I love to", description="The default prompt for sampling.")
  system_prompt: str = Field(
      "",
      description=(
          "Optional system prompt prepended to the chat message list when "
          "use_chat_template=True. Required for the gemma4-e2b / gemma4-e4b -it "
          "checkpoints which need a system role to produce coherent output."
      ),
  )
  load_from_prefill_dir: bool = Field(False, description="Reads prefill cache from directory instead of computing it.")
  prefill_cache_dir: PathStr = Field("", description="Directory for the prefill cache.")
  autoregressive_decode_assert: str = Field(
      "",
      description="Value to assert against during autoregressive decoding, for testing.",
  )
  model_call_mode: str = Field("", description="Mode for model call, e.g., 'inference'.")
  use_chunked_prefill: bool = Field(False, description="Use chunked prefilling for long sequences.")
  prefill_chunk_size: int = Field(256, description="The chunk size for chunked prefilling.")
  enable_model_warmup: bool = Field(False, description="Run a warmup cycle before starting the server.")
  enable_llm_inference_pool: bool = Field(False, description="Launch inference server for llm_inference_gateway.")
  multi_sampling: bool = Field(False, description="Enable multiple sampling configurations.")
  return_log_prob: bool = Field(False, description="Return log probabilities during inference.")


class Decoding(BaseModel):
  """Configuration for decoding and sampling strategies."""

  decode_sampling_strategy: SamplingStrategy = Field(SamplingStrategy.GREEDY, description="The strategy for decoding.")
  decode_sampling_nucleus_p: int | float = Field(-1.0, description="Nucleus (top-p) sampling probability. -1 to disable.")
  decode_sampling_top_k: int = Field(0, description="Top-k sampling value. 0 to disable.")
  decode_sampling_temperature: float = Field(1.0, description="Sampling temperature.")


class InferenceLayout(BaseModel):
  """Configuration for KV cache and compute layouts during inference."""

  stack_prefill_result_cache: bool = Field(False, description="Stack prefill cache across layers to reduce latency.")
  prefill_cache_axis_order: str = Field("1,2,0,3", description="Axis order for the prefill KV cache.")
  ar_cache_axis_order: str = Field("1,2,0,3", description="Axis order for the autoregressive KV cache.")
  compute_axis_order: str = Field("0,1,2,3", description="Axis order for compute operations.")
  reshape_q: bool = Field(False, description="Reshape Q tensor in attention.")


class InferenceServer(BaseModel):
  """Configuration for running as an inference server."""

  inference_server: str = Field("MaxtextInterleavedServer", description="Inference server to start.")
  prefill_slice: str = Field("v5e-16", description="Slice to use for prefill in disaggregation mode.")
  generate_slice: str = Field("v5e-16", description="Slice to use for generatation in disaggregation mode.")


class InferenceBenchmark(BaseModel):
  """Configuration for running inference microbenchmarks."""

  inference_microbenchmark_prefill_lengths: str = Field(
      "64,128,256,512,1024", description="Prefill lengths to benchmark."
  )
  inference_microbenchmark_stages: str = Field("prefill,generate", description="Stages to benchmark.")
  inference_microbenchmark_loop_iters: int = Field(10, description="Number of iterations for the benchmark loop.")
  inference_microbenchmark_log_file_path: PathStr = Field("", description="Path to log benchmark results.")
  inference_microbenchmark_num_samples: list[int] = Field([1, 2, 3, 4, 5], description="Number of samples to benchmark.")
  inference_metadata_file: PathStr = Field("", description="Path to a JSON file with inference metadata.")
  inference_benchmark_test: bool = Field(False, description="Flag to indicate a benchmark test run.")


class PrefixCaching(BaseModel):
  """Configuration for Prefix Caching in JetStream."""

  enable_prefix_caching: bool = Field(False, description="Enable prefix caching.")
  prefix_caching_hbm_byte: int = Field(10_000_000_000, description="HBM memory allocation for prefix caching in bytes.")
  prefix_caching_dram_byte: int = Field(
      100_000_000_000,
      description="DRAM memory allocation for prefix caching in bytes.",
  )


class DevelopmentAndDebugging(BaseModel):
  """General settings for development and debugging."""

  constant_bound_config: list = Field([], description="Legacy configuration for constant bounds.")
  jax_cache_dir: PathStr | None = Field(
      "~/jax_cache",
      description="Directory for JAX compilation cache.",
  )
  jax_distributed_initialization_timeout: int = Field(300, description="Timeout for jax.distributed.initialize.")
  jax_debug_log_modules: str = Field("", description="Set to 'jax' for verbose JAX logging.")
  skip_jax_distributed_system: bool = Field(False, description="If True, do not initialize the jax distributed system.")
  enable_single_controller: bool = Field(False, description="Enable single-controller mode (Pathways).")
  subslice_shape: str = Field("", description="Subslice shape in the form of 'x,y,z' for Pathways.")
  max_checkify: bool = Field(
      False,
      description="If True, perform extra checks using jax.checkify, affecting performance.",
  )

  @classmethod
  def _clean_empty_string_for_list(cls, v: Any) -> Any:
    """Coerces an empty string from YAML into an empty list before validation."""
    if v == "":
      return []
    elif isinstance(v, str):
      return list(map(float, v.split(",")))
    return v

  # Manually apply the field_validator decorator outside of the class definition to avoid pytype issues
  _validate_config = field_validator("constant_bound_config", mode="before")(_clean_empty_string_for_list)


class HloDump(BaseModel):
  """Configuration for dumping HLO modules for debugging."""

  dump_hlo: bool = Field(False, description="Enable HLO dumping.")
  dump_step: int = Field(-1, description="Dump HLO at a specific step. -1 disables step-specific dump.")
  dump_hlo_local_dir: PathStr = Field(
      os.path.join(gettempdir(), "xla_dump", ""),
      description="Local directory to dump HLO.",
  )
  dump_hlo_delete_local_after: bool = Field(True, description="Delete local HLO dump after uploading to GCS.")
  dump_hlo_gcs_dir: PathStr = Field("", description="GCS directory to upload HLO dumps.")
  dump_hlo_module_name: str = Field("jit_train_step", description="Filter modules to dump by this name.")
  dump_hlo_local_module_name: str = Field("jit_train_step", description="Filter modules to save locally by this name.")
  dump_hlo_xla_flags: str = Field("", description="Pass custom XLA flags for HLO dumping.")
  dump_hlo_upload_all: bool = Field(False, description="Upload HLO from all hosts.")
  dump_jaxpr: bool = Field(False, description="Enable jaxpr dumping.")
  dump_jaxpr_local_dir: PathStr = Field(
      os.path.join(gettempdir(), "jaxpr_dump", ""),
      description="Local directory to dump jaxpr.",
  )
  dump_jaxpr_delete_local_after: bool = Field(True, description="Delete local jaxpr dump after uploading to GCS.")
  dump_jaxpr_gcs_dir: PathStr = Field("", description="GCS directory to upload jaxpr dumps.")


class Metrics(BaseModel):
  """General configuration for metrics and monitoring."""

  metrics_file: None | PathStr = Field(None, description="Local file to store scalar metrics for testing.")
  gcs_metrics: bool = Field(False, description="If True, save metrics to GCS.")
  save_config_to_gcs: bool = Field(False, description="If True, save config to GCS.")
  record_internal_nn_metrics: int = Field(0, description="Record internal neural network metrics.")
  prometheus_port: int = Field(0, description="Port for Prometheus metrics server. 0 disables it.")
  enable_checkpoint_cloud_logger: bool = Field(False, description="Enables structured logging for checkpointing.")
  enable_wandb: bool = Field(False, description="Enable Weights & Biases logging.")
  wandb_project_name: str = Field("maxtext", description="Weights & Biases project name.")
  wandb_run_name: str = Field("", description="Weights & Biases run name. If empty, a default name is generated.")


class ManagedMLDiagnostics(BaseModel):
  """Configuration for managed mldiagnostics."""

  managed_mldiagnostics: bool = Field(False, description="Enable managed mldiagnostics.")
  managed_mldiagnostics_on_demand_profiling: bool = Field(
      True,
      description=("Enable on-demand profiling server when managed mldiagnostics is" " enabled."),
  )
  managed_mldiagnostics_run_group: str = Field("", description="Name used to group multiple runs.")
  managed_mldiagnostics_region: str = Field("", description="GCP region for managed mldiagnostics.")
  managed_mldiagnostics_storage_path: str = Field("", description="Storage path for mldiagnostics (profiles, metrics)")
  managed_mldiagnostics_metric_only_run: bool = Field(
      False,
      description="Whether to create a metric-only run.",
  )


class Goodput(BaseModel):
  """Configuration for goodput monitoring."""

  enable_goodput_recording: bool = Field(True, description="Enable goodput recording.")
  goodput_job_name: str = Field(
      "", description="Optional job name override for goodput recording and monitoring. Defaults to run_name when empty."
  )
  monitor_goodput: bool = Field(True, description="Monitor goodput.")
  goodput_upload_interval_seconds: int = Field(30, description="Interval to upload goodput metrics.")
  enable_pathways_goodput: bool = Field(False, description="Enable goodput monitoring for Pathways.")
  monitor_step_time_deviation: bool = Field(True, description="Monitor step time deviation.")
  step_deviation_interval_seconds: int = Field(30, description="Interval to check step time deviation.")
  enable_gcp_goodput_metrics: bool = Field(True, description="Enable GCP goodput metrics.")
  enable_gcp_step_deviation_metrics: bool = Field(True, description="Enable GCP step deviation metrics.")
  rolling_windows_seconds: list[PositiveInt] = Field(
      [3600, 86400, 259200, 432000],
      min_length=1,
      description="Rolling window intervals in seconds. Must contain at least one window.",
  )
  enable_rolling_window_goodput: bool = Field(True, description="Enable rolling window goodput.")


class ElasticTraining(BaseModel):
  """Configuration for elastic training and fault tolerance.

  Elastic training is Pathways-specific and does not work on McJAX.
  """

  elastic_enabled: bool = Field(False, description="Whether to enable elastic training.")
  elastic_backup_kind: str = Field(
      "snapshot",
      description=(
          "How an attempt after an elastic event gets its train state back. 'snapshot' keeps a copy of the train"
          " state and the data iterator position in pinned host memory every `elastic_snapshot_interval` steps, and"
          " restores that copy when it is at least as recent as the latest checkpoint; it needs grain's"
          " ElasticIterator (or synthetic data) and is not supported with DiLoCo or rampup batch size,"
          " which must set 'checkpoint'. 'checkpoint' only restores the latest persistent"
          " checkpoint. The snapshot only survives the loss of a slice for state that is replicated across slices, so"
          " with `shard_optimizer_over_data` it falls back to the checkpoint."
      ),
  )
  elastic_snapshot_interval: PositiveInt = Field(
      10,
      description="In snapshot mode, how often (in steps) to copy the train state to pinned host memory.",
  )
  elastic_timeout_seconds: int = Field(
      300,
      description=(
          "The maximum number of seconds to wait for `elastic_minimum_slice_count` slices to become active. If this"
          " timeout is reached during any retry attempt, a `TimeoutError` is raised and training fails."
      ),
  )
  elastic_max_retries: int = Field(
      10,
      description="The maximum number of times to retry training when a slice failure occurs or when scaling up.",
  )
  elastic_min_slice_count: int = Field(
      -1,
      description="The minimum number of slices to wait for before starting training. -1 means wait for all slices.",
  )
  elastic_global_batch_size_mode: ElasticGlobalBatchSizeMode = Field(
      ElasticGlobalBatchSizeMode.SCALED,
      description=(
          "How the global batch size behaves when some slices of the job are down. 'scaled' keeps"
          " `per_device_batch_size` fixed so the global batch scales with the live slice count. 'constant_grad_accum'"
          " keeps the global batch size of all slices of the job and the per-device batch: only"
          " `gradient_accumulation_steps` grows, to `ceil(global_batch / (live_devices * per_device_batch_size))`, so"
          " the activation memory and the compiled microbatch shapes never change on a resize (recommended)."
          " 'constant_padded' also keeps the global batch size of all slices but, by default, rounds"
          " `per_device_batch_size` up instead; `elastic_max_per_device_batch_size` lets it search the per-device"
          " batches up to a bound for the factoring with the least padding (advanced). Both constant modes pad the"
          " extra rows with zero segmentation, which the loss masks out."
      ),
  )
  elastic_max_per_device_batch_size: int = Field(
      -1,
      description=(
          "With `elastic_global_batch_size_mode='constant_padded'`, how the constant global batch is covered on fewer"
          " slices. -1 keeps `gradient_accumulation_steps` and rounds `per_device_batch_size` up, growing activation"
          " memory by the same factor. A value >= `per_device_batch_size` bounds the per-device batch instead and"
          " grows `gradient_accumulation_steps` to cover the rest, choosing the factoring with the least padding among"
          " the per-device batches in `[per_device_batch_size, bound]` (ties go to the smaller per-device batch); the"
          " per-device batch is never lowered below `per_device_batch_size`, so a resize never adds scan iterations"
          " beyond those needed to cover the logical batch. With `elastic_global_batch_size_mode='constant_grad_accum'`"
          " the bound is implied to be `per_device_batch_size` and this must stay -1."
      ),
  )
  elastic_hbm_budget_fraction: float = Field(
      0.9,
      ge=0.0,
      le=1.0,
      description=(
          "With `elastic_global_batch_size_mode='constant_padded'`, the fraction of device HBM the compiled train step"
          " may use when a resize raised `per_device_batch_size` above its nominal value. If the compiled step needs"
          " more, the attempt is restarted with `elastic_max_per_device_batch_size` set to the nominal per-device batch,"
          " so only the gradient accumulation steps grow. 0 disables the check. A no-op with"
          " `elastic_global_batch_size_mode='constant_grad_accum'`, whose per-device batch never grows."
      ),
  )
  elastic_simulate_job_devices: int = Field(
      0,
      description=(
          "Testing only. With a constant-global-batch `elastic_global_batch_size_mode` (`constant_padded`,"
          " `constant_grad_accum`), pretend the job has this many devices while running on the devices actually"
          " present, without Pathways or `elastic_enabled`. The logical global batch is sized for the pretended devices"
          " and the physical batch is planned and padded for the present ones, exactly as after a replica resize."
          " 0 disables the simulation. Not in base.yml; pass it on the command line (tests only)."
      ),
  )

  @property
  def constant_global_batch_active(self) -> bool:
    """Whether a constant-global-batch elastic mode is in effect, i.e. the logical global batch covers all job devices.

    True for `elastic_global_batch_size_mode` in (`constant_padded`, `constant_grad_accum`) when elastic training is
    enabled or a larger job is simulated (`elastic_simulate_job_devices`); the two modes differ only in how the planner
    factors the constant batch over the live devices.
    """
    return (self.elastic_enabled or self.elastic_simulate_job_devices > 0) and self.elastic_global_batch_size_mode in (
        ElasticGlobalBatchSizeMode.CONSTANT_PADDED,
        ElasticGlobalBatchSizeMode.CONSTANT_GRAD_ACCUM,
    )


class GcpMonitoring(BaseModel):
  """Configuration for GCP-specific workload monitoring."""

  report_heartbeat_metric_for_gcp_monitoring: bool = Field(
      False, description="Report heartbeat metric for GCP monitoring."
  )
  heartbeat_reporting_interval_in_seconds: int = Field(5, description="Interval for heartbeat metric.")
  report_performance_metric_for_gcp_monitoring: bool = Field(
      False, description="Report performance metric for GCP monitoring."
  )


class Tensorboard(BaseModel):
  """Configuration for Tensorboard logging."""

  enable_tensorboard: bool = Field(True, description="Enable Tensorboard logging.")
  use_vertex_tensorboard: bool = Field(
      False,
      description=(
          "Set to True to have MaxText create (or reuse) the Vertex AI Tensorboard instance and Experiment and upload"
          " logs. Leave False if they are created outside MaxText and UPLOAD_DATA_TO_TENSORBOARD is set in the"
          " environment."
      ),
  )
  vertex_tensorboard_project: Optional[str] = Field("", description="GCP project for Vertex AI Tensorboard.")
  vertex_tensorboard_region: Optional[str] = Field("", description="Region for Vertex AI Tensorboard.")


class MultimodalGeneral(BaseModel):
  """General configuration for Multimodal models."""

  use_multimodal: bool = Field(False, description="Enable multimodal capabilities.")
  attention_for_vit: str = Field("dot_product", description="The attention algorithm to use for vision encoder.")
  use_clipped_linears_for_vit: bool = Field(
      False,
      description="Gemma 4 E2B/E4B: clamp the vision projections with the clip bounds of the checkpoint.",
  )
  vision_encoder_block: VisionEncoderBlockType = Field(
      VisionEncoderBlockType.NONE,
      description="The style of VisionEncoderBlock to use (e.g., 'gemma3', 'llama4').",
  )
  freeze_vision_encoder_params: bool = Field(True, description="Freeze the parameters of the vision encoder.")
  freeze_audio_encoder_params: bool = Field(True, description="Freeze the parameters of the audio encoder.")
  use_audio: bool = Field(False, description="Enable audio encoder for multimodal models.")
  audio_decoder_block: AudioDecoderBlockType = Field(
      AudioDecoderBlockType.NONE,
      description="Speech generation head (e.g. 'ming_talker'); see `audio_decode.py`.",
  )
  audio_output_path: PathStr = Field("audio_output.wav", description="Output WAV path of `audio_decode.py`.")
  audio_decoder_seed: int = Field(0, description="Seed of the audio decoder sampling noise in `audio_decode.py`.")
  audio_decoder_stop_check_interval: int = Field(
      8,
      description="Steps `audio_decode.py` dispatches between host reads of the stop flags (>= 1); the latents"
      " after the first stop are discarded, so the output does not depend on it.",
  )
  image_size_for_vit: int | list[int] | None = Field(896, description="Input image size for the Vision Transformer.")
  image_path: PathStr = Field("", description="Path to an image for decoding.")
  image_placeholder: str = Field("<|image|>", description="Placeholder string for images in text prompts.")
  posemb_type_for_vit: str = Field("learn", description="Positional embedding type for the vision encoder.")
  max_num_images_per_example: int = Field(
      -1,
      description="Maximum number of images per example for training with image lists. -1 means no limit.",
  )
  synthetic_image_height_range: list[int] = Field(
      [224, 2160],
      description="Inclusive [min, max] source height in pixels of synthetic images (synthetic multimodal data).",
  )
  synthetic_image_width_range: list[int] = Field(
      [224, 3840],
      description="Inclusive [min, max] source width in pixels of synthetic images (synthetic multimodal data).",
  )
  synthetic_num_images_per_example_range: list[int] = Field(
      [1, 1],
      description="Inclusive [min, max] number of synthetic images per example (synthetic multimodal data).",
  )
  video_path: PathStr = Field("", description="Path to a video for decoding.")
  audio_path: PathStr = Field("", description="Path to an audio file for decoding.")
  video_placeholder: str = Field("<|video|>", description="Placeholder string for video in text prompts.")
  audio_placeholder: str = Field("<|audio|>", description="Placeholder string for audio in text prompts.")
  use_audio_in_video: bool = Field(False, description="Extract and use audio from video files.")
  audio_max_mel_frames: int = Field(
      3000,
      gt=0,
      description=(
          "Static number of log-mel frames per audio clip in training batches (whisper-style frontends: 100 frames/s,"
          " 3000 = 30 s). Clips are zero-padded / truncated to this length so every batch has one compiled shape;"
          " the number of audio placeholder tokens still follows the clip's true length."
      ),
  )
  use_mrope: bool = Field(False, description="Enable Multi-dimensional RoPE for Qwen3-Omni models.")
  mrope_section: list[int] = Field([24, 20, 20], description="Dimensions for temporal, height, width in MRoPE.")
  position_id_per_seconds: int = Field(25, description="Temporal granularity for MRoPE (tokens per second).")
  video_max_grid_t: Optional[int] = Field(
      None,
      description="Maximum Qwen3-Omni/3.5 video grid size in temporal patches, before spatial merge.",
  )
  video_max_grid_h: Optional[int] = Field(
      None,
      description="Maximum Qwen3-Omni/3.5 video grid size in height patches, before spatial merge.",
  )
  video_max_grid_w: Optional[int] = Field(
      None,
      description="Maximum Qwen3-Omni/3.5 video grid size in width patches, before spatial merge.",
  )

  @model_validator(mode="after")
  def validate_video_max_grid(self) -> "MultimodalGeneral":
    max_grid = (self.video_max_grid_t, self.video_max_grid_h, self.video_max_grid_w)
    if any(dim is None for dim in max_grid) and not all(dim is None for dim in max_grid):
      raise ValueError("video_max_grid_t, video_max_grid_h, and video_max_grid_w must be set together.")
    return self

  @model_validator(mode="after")
  def validate_synthetic_image_ranges(self) -> "MultimodalGeneral":
    """The synthetic image ranges are inclusive `[min, max]` pairs: positive sizes, a count >= 0."""
    for name, bounds, lowest in (
        ("synthetic_image_height_range", self.synthetic_image_height_range, 1),
        ("synthetic_image_width_range", self.synthetic_image_width_range, 1),
        ("synthetic_num_images_per_example_range", self.synthetic_num_images_per_example_range, 0),
    ):
      if len(bounds) != 2 or not lowest <= bounds[0] <= bounds[1]:
        raise ValueError(f"{name} must be [min, max] with {lowest} <= min <= max, got {bounds}.")
    return self


class VisionTower(BaseModel):
  """Configuration for the Vision Tower (Encoder) in a multimodal model."""

  hidden_size_for_vit: int = Field(1408, description="Hidden size for the Vision Transformer.")
  intermediate_size_for_vit: int = Field(5632, description="Intermediate size for the Vision Transformer's MLP.")
  num_attention_heads_for_vit: int = Field(16, description="Number of attention heads in the Vision Transformer.")
  num_channels_for_vit: int = Field(
      3,
      description="Number of input channels for the Vision Transformer (e.g., 3 for RGB).",
  )
  tile_size_for_vit: int = Field(336, description="Tile size for the Vision Transformer.")
  patch_size_for_vit: int = Field(14, description="Patch size for the Vision Transformer.")
  conv_stride_for_vit: int = Field(
      14,
      description="Convolutional stride for the Vision Transformer's patch embedding.",
  )
  num_hidden_layers_for_vit: int = Field(34, description="Number of hidden layers in the Vision Transformer.")
  rope_theta_for_vit: int = Field(10000, description="RoPE theta value for the Vision Transformer.")
  vision_output_dim_for_vit: int = Field(4096, description="Final output dimension of the vision-to-language projection.")
  spatial_merge_size_for_vit: int = Field(2, description="Spatial merge factor for vision patches.")
  out_hidden_size_for_vit: int = Field(512, description="Output dimension of ViT.")
  temporal_patch_size_for_vit: int = Field(2, description="Temporal patch size for video inputs.")
  num_position_embeddings_for_vit: int = Field(1024, description="Number of position embeddings for ViT.")
  deepstack_visual_indexes_for_vit: list[int] = Field([], description="Layer indices to extract deep visual features.")
  vision_output_length: int = Field(
      -1,
      description="The output length (number of soft tokens) from the vision encoder.",
  )


class VisionProjector(BaseModel):
  """Configuration for the Vision Projector in a multimodal model."""

  projector_input_dim_for_vit: int = Field(4096, description="Input dimension for the vision projector.")
  projector_output_dim_for_vit: int = Field(4096, description="Output dimension for the vision projector.")
  pixel_shuffle_ratio_for_vit: float = Field(0.5, description="Pixel shuffle ratio for the Vision Transformer.")
  projector_dropout_for_vit: float = Field(0.0, description="Dropout rate for the vision projector.")
  vision_projector_type: str = Field(
      "default", description="Type of the vision projector to use. Supported: 'default', 'customized_vision_projector'."
  )
  vision_connector_num_layers: int = Field(2, description="Number of layers in custom vision projector.")
  vision_connector_hidden_size: int = Field(
      0,
      description=("Hidden size for custom vision projector intermediate layers. 0 defaults to LLM hidden size."),
  )
  vision_connector_activation: str = Field("gelu", description="Activation function for custom vision projector.")
  vision_connector_use_bias: bool = Field(True, description="Whether to use bias in custom vision projector.")


class AudioEncoder(BaseModel):
  """Configuration for the Audio Encoder in a multimodal model."""

  d_model_for_audio: int = Field(256, description="Model dimension for the audio encoder.")
  encoder_attention_heads_for_audio: int = Field(4, description="Number of attention heads in the audio encoder.")
  encoder_ffn_dim_for_audio: int = Field(512, description="Feed-forward network dimension for the audio encoder.")
  encoder_layers_for_audio: int = Field(2, description="Number of encoder layers for audio.")
  attention_dropout_for_audio: float = Field(0.0, description="Attention dropout rate for audio encoder.")
  activation_dropout_for_audio: float = Field(0.0, description="Activation dropout rate for audio encoder.")
  activation_function_for_audio: str = Field("gelu", description="Activation function for audio encoder.")
  num_mel_bins_for_audio: int = Field(128, description="Number of mel-frequency bins for audio input.")
  max_source_positions_for_audio: int = Field(1500, description="Maximum source positions for audio encoder.")
  scale_embedding_for_audio: bool = Field(True, description="Whether to scale embeddings in audio encoder.")
  n_window_for_audio: int = Field(50, description="Window size for audio processing.")
  n_window_infer_for_audio: int = Field(800, description="Window size for audio inference.")
  conv_chunksize_for_audio: int = Field(500, description="Chunk size for convolutional layers in audio encoder.")
  downsample_hidden_size_for_audio: int = Field(256, description="Hidden size for downsampling in audio encoder.")
  output_dim_for_audio: int = Field(512, description="Output dimension for audio encoder.")
  num_conv_layers_for_audio: int = Field(3, description="Number of convolutional layers in audio encoder.")
  max_timescale_for_audio: float = Field(10000.0, description="Maximum timescale for audio positional encoding.")
  max_sample_len_for_audio: int = Field(10000, description="Maximum sample length for audio input.")


class Multimodal(MultimodalGeneral, VisionTower, VisionProjector, AudioEncoder):
  """Configurations for multimodal"""


class RLCluster(BaseModel):
  """Cluster configurations specific to RL training."""

  trainer_devices_fraction: float = Field(0.5, gt=0.0, le=1.0, description="Fraction of devices to use for the trainer.")
  sampler_devices_fraction: float = Field(0.5, gt=0.0, le=1.0, description="Fraction of devices to use for the sampler.")
  chips_per_vm: int = Field(4, description="Number of accelerator chips per VM.")
  use_pathways: bool = Field(True, description="Whether to use Pathways for multihost orchestration.")
  num_trainer_slices: int = Field(-1, description="Number of slices for the trainer.")
  num_samplers_slices: int = Field(-1, description="Number of slices for the samplers.")
  rollout_data_parallelism: int = Field(
      -1,
      description="Total model replicas for rollout. It should only be specified when you would like to use more "
      "than one model replica in rollout.",
  )
  rollout_tensor_parallelism: int = Field(
      -1,
      description="Tensor parallelism per replica for rollout. If not specified, it will be auto-determined.",
  )
  rollout_expert_parallelism: int = Field(1, description="Expert parallelism per replica for rollout")
  inference_replicas: int = Field(1, description="Legacy experimental GRPO: number of inference (sampler) replicas.")
  inference_devices_per_replica: int = Field(
      4, description="Legacy experimental GRPO: devices per inference replica (single-controller device split)."
  )
  inference_rollouts: int = Field(
      1, description="Legacy experimental GRPO: refresh rollouts every N steps (step % inference_rollouts)."
  )
  use_pathways_reshard: bool = Field(
      True, description="Legacy experimental GRPO: use Pathways resharding to move policy params to the sampler."
  )
  gc_collect_after_weight_sync: bool = Field(
      True,
      description=(
          "Run a full host gc.collect() after every trainer->sampler weight sync "
          "(tunix ClusterConfig.gc_collect_after_weight_sync). Each sync leaves another copy of the weights on "
          "HBM until Python's garbage collector releases it; with this disabled the copies accumulate and the "
          "run can OOM over time. The collection costs about one second per step on a colocated setup, so "
          "disable it only when there is enough HBM headroom."
      ),
  )


class VLLM(BaseModel):
  """vLLM-specific configuration for rollouts."""

  rollout_moe_dtype: MoEQuantDtype = Field(
      MoEQuantDtype.BF16,
      description=(
          "Dtype the WeightConverter quantizes the routed-MoE expert weights to for the rollout: 'bf16' (none), 'fp8' or "
          "'fp4' (see moe_quant_dtype)."
      ),
  )
  rollout_fp8_moe: bool = Field(False, description="Alias of rollout_moe_dtype='fp8'.")
  rollout_fused_mlp: bool = Field(
      False,
      description=(
          "Opt-in: the vLLM rollout fuses each gated MlpBlock's wi_0/wi_1 into one wi after loading "
          "(linears.fuse_model_mlp_wi), and the target-free WeightConverter emits the fused wi. Not supported with "
          "LoRA."
      ),
  )
  _default_rollout_moe_dtype = field_validator("rollout_moe_dtype", mode="before")(_moe_quant_dtype_or_bf16)
  kv_cache_buffer: int = Field(256, gt=0, description="Buffer for KV cache.")
  hbm_utilization_vllm: float = Field(0.72, gt=0.0, le=1.0, description="Target HBM utilization for vLLM.")
  swap_space_vllm_gb: int = Field(2, ge=0, description="Swap space in GB for vLLM.")
  free_kv_cache_during_weight_sync: bool = Field(
      True,
      description=(
          "Maps to tunix RolloutConfig.rollout_vllm_free_kv_cache_during_weight_sync -> "
          "VllmConfig.free_kv_cache_during_weight_sync (ignored, with a log line, while the installed tunix "
          "predates it). The weight sync materializes a second copy of the sampler weights on HBM; freeing the KV "
          "cache first makes room for it. False keeps the pool (hbm_utilization_vllm of each chip) allocated across "
          "the sync and only resets its prefix-cache entries, saving the free + re-allocation (about 2 s per step "
          "on a colocated Qwen3-0.6B run at hbm_utilization_vllm=0.3). With False the sync runs out of HBM when "
          "that second copy does not fit next to the pool: check the headroom before disabling, colocated setups "
          "and a large hbm_utilization_vllm have the least."
      ),
  )
  enable_dp_attention: bool = Field(False, description="Enable the attn_dp mesh axis in vLLM.")
  enable_expert_parallel: bool = Field(False, description="Enable expert parallelism in vLLM.")
  async_scheduling: bool = Field(False, description="Enable asynchronous scheduling in vLLM.")
  max_num_batched_tokens: Optional[int] = Field(None, description="Max number of batched tokens in vLLM.")
  max_num_seqs: Optional[int] = Field(None, description="Max number of sequences in vLLM.")
  vllm_block_size: Optional[int] = Field(
      None,
      gt=0,
      description="KV-cache block (page) size for vLLM. None lets the backend pick it from the engine shape.",
  )
  stop_strings: Optional[list[str]] = Field(None, description="List of stop strings for vLLM decoding.")
  vllm_additional_config: dict[str, Any] = Field(default_factory=dict, description="Additional vLLM config options.")
  vllm_num_spec_tokens: int = Field(
      0,
      ge=0,
      description=(
          "Number of speculative draft tokens configured in vLLM (`speculative_config.num_speculative_tokens`). "
          "Set by the vLLM adapter so GDN and batched RPA layers size verify windows accordingly."
      ),
  )
  mtp_hf_checkpoint_path: str = Field(
      "",
      description=(
          "Optional HuggingFace checkpoint path (local dir, HF repo ID, or gs:// URI) containing `mtp.*` "
          "safetensors weights for standalone MaxText MTP drafting when the target model uses a dummy or "
          "separate checkpoint."
      ),
  )
  vllm_hf_overrides: dict[str, Any] = Field(
      default_factory=dict,
      description="Overrides for HuggingFace model config for MaxText model.",
  )
  vllm_hf_config_path: str = Field("", description="Path to HuggingFace model config for MaxText model.")
  use_standalone_converter: bool = Field(False, description="Use the standalone MaxText->torchax vLLM converter")
  use_weight_converter: bool = Field(
      True,
      description=(
          "Use an explicit weight converter for trainer->rollout weight sync instead of "
          "the legacy transfer_state_directly / transfer_state_with_mappings paths."
      ),
  )
  use_weight_planner: bool = Field(
      False,
      description=(
          "Route trainer->rollout weight sync through the consolidated weight planner "
          "(maxtext.weights). Takes precedence over use_weight_converter."
      ),
  )
  weight_sync_manifest_check: bool = Field(
      False,
      description=(
          "Before staging a weight sync, compare the converted weights' names, shapes and dtypes "
          "with the state the rollout published, and raise on any difference."
      ),
  )
  use_raiden_ffi: Optional[bool] = Field(
      None,
      description="Use Raiden FFI transport for weight sync.",
  )
  rollout_tensor_parallelism: int = Field(
      -1,
      description="Tensor parallelism per replica for rollout. If not specified, it will be auto-determined.",
  )
  rollout_backend: Literal["maxtext", "vllm_torchax"] = Field(
      "maxtext",
      description="Rollout backend for trainer-side weight converter ('maxtext' or 'vllm_torchax').",
  )
  rollout_weight_dtype: str = Field(
      "",
      description="Target weight dtype for trainer->rollout weight conversion. When empty, defaults to weight_dtype.",
  )
  weight_sync_debug: bool = Field(
      False,
      description=(
          "Log the device placement of every operand during trainer->rollout weight "
          "conversion, and barrier between conversion steps so a device or sharding "
          "failure names the parameter that caused it. Serializes the sync; use only "
          "when debugging a weight-sync crash."
      ),
  )
  log_weight_sync_time: bool = Field(
      False,
      description=(
          "Log the wall time of every trainer->rollout weight sync, blocking on the "
          "rollout state so the number is execution rather than dispatch. Sync 0 is the "
          "initial load_checkpoint and pays XLA compilation; syncs 1+ reuse those "
          "executables, so the gap between them is how much of a sync is compilation "
          "rather than data movement. Adds one barrier per sync."
      ),
  )
  kv_tp_size: int = Field(
      1,
      ge=1,
      description="Degree of tensor parallelism for KV cache / attention heads in rollout.",
  )
  moe_mlp_tp_size: int = Field(
      1,
      ge=1,
      description="Degree of tensor parallelism for MoE MLP dimension in rollout.",
  )
  vllm_load_format: str = Field(
      "dummy",
      description="Weight load format for vLLM in converter validation. Options:'auto', 'dummy'.",
  )
  debug_converter: bool = Field(
      False,
      description="If True, run key coverage check, weight stats, and GCS upload.",
  )
  gcs_debug_path: str = Field(
      "",
      description="If set and debug_converter=True, upload converted layer-0 and global tensors as .npy files to GCS",
  )


class RL(BaseModel):
  """Configuration for RL algorithms like Group Relative Policy Optimization (GRPO) among others."""

  # Targeted profiling of the Tunix RL roles (tunix `RLProfileConfig`). Active
  # only with `profiler=xplane`.
  profiler_start_invocation: int = Field(
      2,
      ge=0,
      description=(
          "Zero-based invocation index at which tracing starts for each RL"
          " role: `update_actor` for the actor and `generate` for the rollout"
          " engine (tunix `RLProfileConfig.start_invocation`). This counts role"
          " function calls, not global training steps: `update_actor` runs once"
          " per micro-batch (mini-batch x gradient accumulation x"
          " num_iterations per step) and eval actor passes share the actor"
          " counter. Default 2 skips JIT compilation and warm-up."
      ),
  )
  profiler_num_invocations: int = Field(
      1,
      ge=1,
      description=(
          "Number of consecutive invocations traced per role once"
          " `profiler_start_invocation` is reached (tunix"
          " `RLProfileConfig.num_invocations`). One session is written per"
          " invocation as `<role>_invocation_<n>`."
      ),
  )
  profiler_timeout_secs: float = Field(
      60.0,
      gt=0,
      description=(
          "Seconds to wait for tunix's background trace stop and upload thread"
          " before starting the next trace or closing the cluster (tunix"
          " `RLProfileConfig.timeout_secs`)."
      ),
  )
  profiler_max_num_hosts: PositiveInt = Field(
      1,
      description=(
          "Pathways only: maximum number of worker hosts to trace with the"
          " xplane profiler across all RL roles (trainer and sampler). Defaults"
          " to 1 (worker 0 only). Values > 1 trace worker hosts across all"
          " slices on the Pathways backend."
      ),
  )

  num_generations: int = Field(2, description="Number of responses to generate per prompt (G in GRPO paper).")
  num_iterations: int = Field(1, ge=1, description="Number of iterations per batch (μ in GRPO paper).")
  grpo_beta: float = Field(0.08, description="Coefficient for the KL divergence penalty (β).")
  grpo_epsilon: float = Field(0.2, description="Epsilon value for clipping in the GRPO loss.")
  loss_algo: Literal["grpo", "gspo-token"] = Field("grpo", description="Loss algorithm, i.e., 'grpo' or 'gspo-token'.")
  loss_agg_mode: Literal["token-mean", "sequence-mean", "sequence-mean-token-mean"] = Field(
      "sequence-mean-token-mean",
      description="Specifies the method for aggregating loss across the batch.",
  )
  use_agentic_rollout: bool = Field(
      False,
      description="If True, uses the asynchronous AgenticGRPOLearner for online vLLM rollouts.",
  )
  max_concurrency: int = Field(
      256,
      description="Maximum number of concurrent rollout requests (agentic rollout only).",
  )
  off_policy_steps: int = Field(
      0,
      description="Number of off-policy steps tolerated before requiring a policy update (agentic only).",
  )
  system_prompt: str = Field(
      "",
      description="System prompt injected into the agent at rollout time (agentic only).",
  )
  epsilon_high: Optional[float] = Field(
      None,
      description="Upper-bound clipping epsilon for GRPO loss. Defaults to epsilon when None (agentic only).",
  )
  reshard_chunk_size: Optional[int] = Field(
      None,
      description=(
          "Number of model keys to chunk for resharding tensors between trainer and rollout devices."
          "If None, no chunking is applied, which may lead to OOM errors if tensors are too large."
      ),
  )
  use_rollout_logps: bool = Field(
      True,
      description=(
          "Use rollout engine's logprobs as old_per_token_logps. "
          "False selects the step-0 re-forward path (trainer recomputes them)"
      ),
  )


def resolve_max_seq_tokens_per_device_alias(data: Any) -> Any:
  """Maps deprecated `max_seq_token_per_tpu` to `max_seq_tokens_per_device` with a warning."""
  if not isinstance(data, dict) or data.get("max_seq_token_per_tpu") is None:
    return data
  updated = dict(data)
  old_val = updated.pop("max_seq_token_per_tpu")
  new_val = updated.get("max_seq_tokens_per_device")
  if new_val is not None and new_val != 0 and old_val != 0 and new_val != old_val:
    raise ValueError(
        f"Conflicting values for max_seq_tokens_per_device ({new_val!r}) and deprecated alias "
        f"max_seq_token_per_tpu ({old_val!r}). Use only max_seq_tokens_per_device."
    )
  max_logging.warning(
      "WARNING: `max_seq_token_per_tpu` is deprecated and will be removed in a future release. "
      "Use `max_seq_tokens_per_device` instead."
  )
  if new_val is None or new_val == 0:
    updated["max_seq_tokens_per_device"] = old_val
  return updated


class RLDataset(BaseModel):
  """Dataset settings for RL training."""

  dataset_name: str = Field("openai/gsm8k", description="Name of the training dataset.")
  eval_dataset_name: str = Field("openai/gsm8k", description="Name of the evaluation dataset.")
  train_split: str = Field("train", description="Dataset split for training.")
  eval_split: str = Field("test", description="Dataset split for evaluation.")
  hf_subset: None | str = Field(None, description="Subset name of the Hugging Face dataset.")
  hf_train_files: None | str = Field(None, description="Files for the HF training split.")
  hf_eval_files: None | str = Field(None, description="Files for the HF evaluation split.")
  data_shuffle_seed: int = Field(42, description="Seed for shuffling the dataset.")
  batch_size: int = Field(1, description="Global batch size for the dataset loader in RL.")
  num_batches: int = Field(4, ge=1, description="Number of batches for RL training.")
  num_test_batches: int = Field(5, description="Number of batches for RL evaluation.")
  eval_batch_size: int = Field(-1, description="Batch size for RL evaluation.")
  test_batch_start_index: int = Field(0, description="Start index for the test dataset")
  train_fraction: float = Field(1.0, gt=0.0, le=1.0, description="Fraction of the dataset to be used for training.")
  train_micro_batch_size: int = Field(-1, description="Micro batch size for training.")
  rollout_micro_batch_size: int = Field(-1, description="Micro batch size for rollout.")
  max_seq_tokens_per_device: int = Field(
      0,
      ge=0,
      description=(
          "Token budget per packed training row (Tunix `max_seq_tokens_per_device`). When > 0, rollout sequences are "
          "packed into rows of this many tokens for the actor/reference passes instead of one padded row per sequence; "
          "a maximal sequence (max_prefill_predict_length + generation length) must fit in one row. 0 disables packing."
      ),
  )
  max_seq_token_per_tpu: int | None = Field(
      None,
      ge=0,
      exclude=True,
      description="Deprecated alias for `max_seq_tokens_per_device`.",
  )
  dataset_processor_path: str = Field(
      "",
      description=(
          "Optional path to a user-provided Python file with a `process_data` function. "
          "When set, replaces the built-in dataset processor for custom datasets."
      ),
  )

  @model_validator(mode="before")
  @classmethod
  def resolve_deprecated_aliases(cls, data: Any) -> Any:
    return resolve_max_seq_tokens_per_device_alias(data)


class RLEvaluation(BaseModel):
  """Settings for RL evaluation."""

  eval_sampling_strategy: str = Field("greedy", description="Sampling strategy for evaluation.")
  generation_configs: dict[str, Any] = Field(
      default_factory=dict,
      description="Configurations for different generation strategies.",
  )
  num_eval_passes: int = Field(1, description="Number of generation passes during evaluation.")
  eval_corr_lst: bool = Field(
      False,
      description="If True, only include correct responses in the list during evaluation.",
  )
  eval_make_lst: bool = Field(
      False,
      description="If True, return a list of (question, answer, responses) during evaluation.",
  )
  eval_mode: Literal["pass", "maj", "pass_at_1"] = Field(
      "pass",
      description="Evaluation mode to use ('pass' for pass@K, 'maj' for maj@K, 'pass_at_1' for pass@1 estimation).",
  )


class RLReward(BaseModel):
  """Configuration for the reward/penalty model in RL."""

  reward_exact_answer: float = Field(5.0, description="Reward for an exact answer match.")
  reward_exact_format_match: float = Field(3.0, description="Reward for an exact format match.")
  reward_white_space_format_match: float = Field(1.5, description="Reward for a format match ignoring whitespace.")
  reward_partial_format_match: float = Field(0.5, description="Reward for a partial format match.")
  reward_ratio_guess_to_answer_high: float = Field(
      0.5, description="Reward when guess/answer ratio is within a high threshold."
  )
  reward_ratio_guess_to_answer_low: float = Field(
      0.25, description="Reward when guess/answer ratio is within a low threshold."
  )
  penalty_incorrect_format: float = Field(-0.5, description="Penalty for an incorrect format.")
  penalty_incorrect_answer: float = Field(-1.0, description="Penalty for an incorrect answer.")
  math_verify_timeout: int = Field(300, description="Global timeout (seconds) for math_verify calls per batch.")
  math_verify_num_procs: int | None = Field(
      None,
      description=("Max worker processes for the math_verify pool. None ⇒ " "min(batch_size, cpu_count())."),
  )
  reward_num_workers: int = Field(
      0,
      description=(
          "Worker processes tunix uses to evaluate the reward functions over the batch "
          "(GrpoConfig.reward_num_workers). 0 = serial (default), -1 = one worker per CPU."
      ),
  )
  reward_worker_timeout_seconds: float = Field(
      180.0,
      description="Seconds to wait for one reward-function chunk in a worker before falling back to the parent process.",
  )
  reward_functions_path: str = Field(
      "",
      description=(
          "Optional path to a user Python file containing custom reward functions. "
          "Used with `reward_functions` to fully replace the built-in reward stack."
      ),
  )
  reward_functions: str = Field(
      "",
      description=(
          "Comma-separated names of reward functions to import from `reward_functions_path`. "
          "Each function signature: (prompts, completions, tmvp_config, **kwargs) -> list[float]."
      ),
  )


class RLSpecialTokens(BaseModel):
  """Special tokens used for formatting prompts and responses in RL."""

  reasoning_start_token: str = Field("<reasoning>", description="Token to mark the beginning of a reasoning section.")
  reasoning_end_token: str = Field("</reasoning>", description="Token to mark the end of a reasoning section.")
  reasoning_start_token_in_prompt: bool = Field(
      False,
      description="Whether the chat template prefilled the reasoning start token, so it is absent from the completion.",
  )
  solution_start_token: str = Field("<answer>", description="Token to mark the beginning of a solution section.")
  solution_end_token: str = Field("</answer>", description="Token to mark the end of a solution section.")


class Engram(BaseModel):
  """Configuration for DeepSeek Engram (https://www.arxiv.org/pdf/2601.07372)."""

  engram_layers: list[int] = Field(
      default_factory=list,
      description="Indices of transformer layers where Engram are integrated.",
  )
  engram_num_heads: int = Field(8, description="Number of heads dedicated to the Engram.")
  engram_head_dim: int = Field(1280, description="Head dimension for heads.")
  engram_vocab_bases: list[int] = Field(
      default_factory=list,
      description="List of minimum head vocab sizes for each n-gram order.",
  )
  engram_max_ngram_size: int = Field(3, description="The max 'n' in N-gram.")
  engram_kernel_size: int = Field(4, description="Temporal window size for Engram convolution.")
  engram_seed: int = Field(0, description="The seed for Engram hash mapping.")


class DerivedValues(BaseModel):
  """Holds all fields that are derived from other config values for perfect legacy compatibility."""

  emb_dim: None | int = Field(
      None,
      description="Effective embedding dimension, scaled by `global_parameter_scale`.",
  )
  mlp_dim: None | int = Field(None, description="Effective MLP dimension, scaled by `global_parameter_scale`.")
  moe_mlp_dim: None | int = Field(
      None,
      description="Effective MLP dimension for MoE layers, scaled by `global_parameter_scale`.",
  )
  num_decoder_layers: None | int = Field(
      None,
      description="Effective number of decoder layers, scaled by `global_parameter_scale`.",
  )
  num_kv_heads: None | int = Field(
      None,
      description="Effective number of key/value heads, scaled by `global_parameter_scale`.",
  )
  num_query_heads: None | int = Field(
      None,
      description="Effective number of query heads, scaled by `global_parameter_scale`.",
  )

  num_diloco_replicas: None | int = Field(
      None,
      description="The number of diloco replicas, derived from ICI and DCN values.",
  )

  ici_parallelism: None | list[int] = Field(
      None,
      description="Aggregated list of all ICI parallelism values for legacy compatibility.",
  )
  dcn_parallelism: None | list[int] = Field(
      None,
      description="Aggregated list of all DCN parallelism values for legacy compatibility.",
  )

  using_pipeline_parallelism: None | bool = Field(
      None,
      description="Boolean flag indicating if pipeline parallelism is active across ICI or DCN.",
  )

  num_target_devices: None | int = Field(
      None,
      description="The number of devices computed from topology in train_compile or jax.devices() in train",
  )

  global_batch_size_to_train_on: None | int = Field(
      None,
      description="The total batch size for training across all devices. Derived from `per_device_batch_size` and data"
      "parallelism.",
  )
  global_batch_size_to_eval_on: None | int = Field(
      None,
      description="The total batch size for evaluation across all devices. Derived from `eval_per_device_batch_size` and"
      " data parallelism.",
  )
  global_batch_size_to_load: None | int = Field(
      None,
      description="The global batch size for the training dataloader, potentially scaled by `expansion_factor_real_data`.",
  )
  logical_global_batch_size_to_train_on: None | int = Field(
      None,
      description="Unpadded global training batch size across all job devices in `constant_padded` elastic mode.",
  )
  logical_global_batch_size_to_load: None | int = Field(
      None,
      description="Unpadded global dataloader batch size across all job devices in `constant_padded` elastic mode.",
  )
  elastic_nominal_per_device_batch_size: int | None = Field(
      None,
      description=(
          "In `constant_padded` elastic mode, the configured `per_device_batch_size` when a resize raised it above that"
          " value; None when it is unchanged. The HBM budget check falls back to this value."
      ),
  )
  global_batch_size_to_load_eval: None | int = Field(
      None,
      description="The global batch size for the evaluation dataloader, potentially scaled by `expansion_factor_real_data`.",
  )
  micro_batch_size_to_train_on: None | int = Field(
      None,
      description="The size of each micro-batch for training, used in pipeline parallelism. Derived from "
      "`global_batch_size_to_train_on`.",
  )
  micro_batch_size_to_eval_on: None | int = Field(
      None,
      description="The size of each micro-batch for evaluation, used in pipeline parallelism. Derived from "
      "`global_batch_size_to_eval_on`.",
  )

  checkpoint_dir: None | str = Field(
      None,
      description="The full path to the checkpoint directory. Derived from `base_output_directory` and"
      " `run_name` unless set explicitly, e.g. to a GCSFuse mount of a Rapid bucket that only checkpoints use.",
  )
  metrics_dir: None | str = Field(
      None,
      description="The full path to the metrics directory, derived from `run_name`.",
  )
  tensorboard_dir: None | str = Field(
      None,
      description="The full path to the tensorboard directory, derived from `run_name`.",
  )
  managed_mldiagnostics_dir: None | str = Field(
      None,
      description="The full path to the managed mldiagnostics directory, derived from `run_name`.",
  )

  tensors_on_device: None | list[str] = Field(
      None, description="List of tensors to keep on device memory for custom remat."
  )
  tensors_to_offload: None | list[str] = Field(
      None, description="List of tensors to offload to host memory for custom remat."
  )


# ----------------------------------------------------------------------------
# Helper Functions
# ----------------------------------------------------------------------------


def derive_managed_mldiagnostics_dir(
    base_output_directory: str | None,
    run_name: str | None,
    managed_mldiagnostics_storage_path: str | None,
) -> str | None:
  """Returns the managed ML Diagnostics root for a run, or None if it cannot be derived.

  Layout: `<managed_mldiagnostics_storage_path or base_output_directory>/<run_name>/managed-mldiagnostics`,
  without a trailing slash (the SDK mis-joins paths that end in one, b/454725283). The SDK appends its
  own run identifier below this directory for profiles.

  Args:
    base_output_directory: The run's base output directory; used when no dedicated storage path is set.
    run_name: The run name; the directory cannot be derived without it.
    managed_mldiagnostics_storage_path: Optional dedicated storage root that takes priority over
      `base_output_directory`.

  Returns:
    The derived directory, or None when `run_name` or both base paths are empty.
  """
  telemetry_base = managed_mldiagnostics_storage_path or base_output_directory
  if telemetry_base and run_name:
    return os.path.join(telemetry_base, run_name, "managed-mldiagnostics")
  return None


_ASSET_TOKENIZER_PREFIXES = (
    "src/maxtext/assets/",
    "maxtext/src/maxtext/assets/",
    "assets/",
    "tokenizers/",
)


def resolve_tokenizer_path(tokenizer_path: str) -> str:
  """Resolves a tokenizer path relative to the current process's cwd or MAXTEXT_ASSETS_ROOT."""
  if (
      not tokenizer_path
      or tokenizer_path.startswith("gs://")
      or os.path.exists(tokenizer_path)
      or os.path.isabs(tokenizer_path)
  ):
    return tokenizer_path
  stripped_path = tokenizer_path.rstrip("/")
  if not stripped_path:
    return tokenizer_path
  assets_root = os.environ.get("MAXTEXT_ASSETS_ROOT") or MAXTEXT_ASSETS_ROOT
  normalized = stripped_path.replace("\\", "/")
  candidates = []
  if "/" not in normalized:
    candidates.append(os.path.join(assets_root, "tokenizers", normalized))
    candidates.append(os.path.join(assets_root, normalized))
  else:
    for prefix in _ASSET_TOKENIZER_PREFIXES:
      if normalized.startswith(prefix):
        rel_in_assets = normalized.removeprefix(prefix)
        if prefix == "tokenizers/":
          candidates.append(os.path.join(assets_root, "tokenizers", rel_in_assets))
        else:
          candidates.append(os.path.join(assets_root, rel_in_assets))
          if "/" not in rel_in_assets:
            candidates.append(os.path.join(assets_root, "tokenizers", rel_in_assets))
        break
  return next(filter(os.path.exists, candidates), tokenizer_path)


# Decoder blocks that support router replay (`forced_routed_experts`). All are
# homogeneous-MoE, so a 4D layer axis is just the decoder layer index;
# interleaved architectures (Llama4/Envy) would need a MoE-only counter.
# Requires the pure-NNX decoder. GEMMA4 is unscanned-only (see nnx_decoders.py).
FORCED_ROUTING_SUPPORTED_DECODER_BLOCKS = (
    DecoderBlockType.QWEN3_5,
    DecoderBlockType.MIXTRAL,
    DecoderBlockType.GEMMA4,
    DecoderBlockType.MUSE_SPARK,
    DecoderBlockType.DEEPSEEK41,
)


def check_forced_routing_support(decoder_block: DecoderBlockType) -> None:
  """Raises NotImplementedError if `decoder_block` does not support router replay."""
  if decoder_block not in FORCED_ROUTING_SUPPORTED_DECODER_BLOCKS:
    raise NotImplementedError(
        "Forced routing (router replay) is only supported for decoder_block in"
        f" {FORCED_ROUTING_SUPPORTED_DECODER_BLOCKS}; got"
        f" decoder_block={decoder_block!r}."
    )


_DEEPSEEK_ROUTING_BLOCKS = (
    DecoderBlockType.DEEPSEEK,
    DecoderBlockType.DEEPSEEK4,
    DecoderBlockType.DEEPSEEK41,
    DecoderBlockType.GLM5,
)


def _rewrite_m3_ep_as_cp_axis_rules(rules: Any) -> list[Any]:
  """Moves `'expert'` from batch rules onto sequence-length rules for `sharding_preset='ep_as_cp'`."""
  updated_rules = []
  for rule in rules:
    if not rule or len(rule) < 2 or not isinstance(rule[1], (list, tuple)):
      updated_rules.append(rule)
      continue
    logical_name, mesh_axes = rule[0], list(rule[1])
    if logical_name in (
        "activation_embed_and_logits_batch",
        "activation_batch",
        "activation_batch_attn",
        "activation_kv_batch",
        "activation_batch_moe",
        "segment_ids_batch",
        "activation_prefill_kv_batch",
        "decode_batch",
    ):
      mesh_axes = [a for a in mesh_axes if a != "expert"]
    elif logical_name in (
        "activation_length",
        "activation_norm_length",
        "activation_norm_length_routed",
        "activation_length_attn",
        "activation_q_length",
        "activation_length_moe",
        "activation_norm_length_moe",
        "prefill_activation_length",
        "prefill_activation_norm_length",
    ):
      if "expert" not in mesh_axes:
        mesh_axes = [*mesh_axes, "expert"]
    updated_rules.append([logical_name, mesh_axes, *rule[2:]])
  return updated_rules


def _apply_m3_ep_as_cp_logical_axis_rules(cfg: Any) -> None:
  """Rewrites legacy `logical_axis_rules` (and matching eval rules) for `sharding_preset='ep_as_cp'` on m3 models."""
  raw_sharding_preset = "" if cfg.sharding_preset is None else str(cfg.sharding_preset).strip().lower().replace("-", "_")
  if not (
      bool(getattr(cfg, "use_m3_model", False))
      and raw_sharding_preset in ("ep_as_cp", "epascp")
      and cfg.custom_mesh_and_rule is CustomRule.DEFAULT
      and not cfg.override_logical_axis_rules
  ):
    return
  cfg.logical_axis_rules = _rewrite_m3_ep_as_cp_axis_rules(cfg.logical_axis_rules)
  if cfg.logical_axis_rules_for_eval and cfg.custom_mesh_and_rule_for_eval is CustomRule.DEFAULT:
    cfg.logical_axis_rules_for_eval = _rewrite_m3_ep_as_cp_axis_rules(cfg.logical_axis_rules_for_eval)


def validate_loss_free_load_balancing(cfg) -> None:
  """Loss-free load balancing (routing bias updates) is implemented by the DeepSeek/GLM decoder blocks only."""
  has_active_rate = cfg.routed_bias_update_rate > 0.0 or cfg.ds41_routed_bias_vl_update_rate > 0.0
  if cfg.routed_bias and has_active_rate and cfg.decoder_block not in _DEEPSEEK_ROUTING_BLOCKS:
    raise ValueError("Loss-free load balancing is only supported for the DeepSeek/GLM decoder block.")


def validate_muon_ns_fp8_steps(cfg) -> None:
  """Validates `muon_ns_fp8_steps` against the decoder block's Newton-Schulz step count."""
  if cfg.muon_ns_fp8_steps <= 0:
    return
  decoder_block = DecoderBlockType(cfg.decoder_block.lower()) if isinstance(cfg.decoder_block, str) else cfg.decoder_block
  max_ns_steps = 10 if decoder_block == DecoderBlockType.DEEPSEEK4 else 5
  if cfg.muon_ns_fp8_steps > max_ns_steps:
    raise ValueError(
        f"muon_ns_fp8_steps ({cfg.muon_ns_fp8_steps}) exceeds total Newton-Schulz steps ({max_ns_steps}) "
        f"for decoder_block={decoder_block.value!r}."
    )


def validate_compress_ratios(cfg) -> None:
  """Compressed attention ratios: 0 (off) or >= 4, except DeepSeek-V4.1 (also 2-to-1 and 1-to-1)."""
  for val in cfg.compress_ratios:
    # DeepSeek-V4.1 compresses 2-to-1 and 1-to-1 (a per-token projection selected by its indexer).
    if cfg.decoder_block != DecoderBlockType.DEEPSEEK41 and val != 0 and val < 4:
      raise ValueError(f"compress_ratio must be 0 (disabled) or >= 4, got {val}")


def validate_te_dsa(cfg) -> None:
  """Checks the constraints of `use_te_dsa` (TransformerEngine DeepSeek-V4 kernels)."""
  if cfg.hardware not in ("gpu", "gpu_multiprocess"):
    raise ValueError("`use_te_dsa=True` requires NVIDIA GPU hardware.")
  if cfg.decoder_block != DecoderBlockType.DEEPSEEK4:
    raise ValueError("`use_te_dsa=True` requires `decoder_block='deepseek4'`.")
  if cfg.attention != "dot_product":
    raise ValueError("`use_te_dsa=True` requires `attention='dot_product'`.")
  if cfg.num_query_heads != 64 or cfg.num_kv_heads != 1 or cfg.head_dim != 512:
    raise ValueError(
        "`use_te_dsa=True` requires 64 query heads per attention call, 1 KV head and head_dim 512 (the cuDNN "
        f"sparse-attention kernel is H64/D512), got num_query_heads={cfg.num_query_heads}, "
        f"num_kv_heads={cfg.num_kv_heads}, head_dim={cfg.head_dim}. DeepSeek-V4-Pro (128 heads) is not supported."
    )
  head_split = {
      "tensor": cfg.ici_tensor_parallelism * cfg.dcn_tensor_parallelism,
      "tensor_sequence": cfg.ici_tensor_sequence_parallelism * cfg.dcn_tensor_sequence_parallelism,
      "context": cfg.ici_context_parallelism * cfg.dcn_context_parallelism,
      "context_usp_ulysses": cfg.ici_context_usp_ulysses_parallelism * cfg.dcn_context_usp_ulysses_parallelism,
      "context_autoregressive": cfg.ici_context_autoregressive_parallelism * cfg.dcn_context_autoregressive_parallelism,
      "sequence": cfg.ici_sequence_parallelism * cfg.dcn_sequence_parallelism,
      "autoregressive": cfg.ici_autoregressive_parallelism * cfg.dcn_autoregressive_parallelism,
  }
  if any(size != 1 for size in head_split.values()):
    raise ValueError(
        "`use_te_dsa=True` runs every TE call on whole batch rows with all 64 heads: tensor, context and sequence "
        f"parallelism must be 1, got {head_split}."
    )
  if cfg.sliding_window_size <= 0:
    raise ValueError("`use_te_dsa=True` requires `sliding_window_size > 0`.")
  ratios = {r for r in cfg.compress_ratios if r > 0}
  if ratios - {4, 128}:
    raise ValueError(f"`use_te_dsa=True` supports compress ratios 0, 4 and 128, got {sorted(ratios)}.")
  if 4 in ratios:
    if not cfg.use_indexer:
      raise ValueError("`use_te_dsa=True` requires `use_indexer=True` for the CSA (ratio 4) layers.")
    if (cfg.indexer_n_heads, cfg.indexer_head_dim) != (64, 128) or cfg.indexer_topk not in (512, 1024, 2048):
      raise ValueError(
          "`use_te_dsa=True` requires indexer_n_heads=64, indexer_head_dim=128, indexer_topk in 512/1024/2048."
      )
    if cfg.indexer_loss_scaling_factor > 0.0 and not cfg.indexer_sparse_training:
      raise ValueError(
          "`use_te_dsa=True` requires `indexer_sparse_training=True` when the indexer loss is on; the dense warm-up "
          "stays on the XLA path (`use_te_dsa=False`)."
      )
  if cfg.te_dsa_sparse_kl and cfg.indexer_topk != 512:
    raise ValueError(f"`te_dsa_sparse_kl=True` requires `indexer_topk=512` (TE's sparse KL), got {cfg.indexer_topk}.")


def validate_deepseek4_packing(cfg) -> None:
  """Rejects unsupported packed configurations for DeepSeek-V4."""
  if cfg.decoder_block != DecoderBlockType.DEEPSEEK4:
    return
  # RLConfig omits MMapDataset; MaxTextConfig omits RLDataset.
  is_mmap_packed = (
      cfg.dataset_type == DatasetType.GRAIN
      and cfg.grain_file_type in ("mmap", "mmap_npy")
      and bool(getattr(cfg, "reset_attention_mask", False))
  )
  is_rl_packed = getattr(cfg, "max_seq_tokens_per_device", 0) > 0
  # `create_data_iterator` asserts `config.packing` for all `c4_mlperf` configs (even when stream-chunked).
  is_c4_mlperf = cfg.dataset_type == DatasetType.C4MLPERF
  reasons = []
  disable = []
  if cfg.packing:
    reasons.append("packing=True")
    disable.append("packing=False")
  if is_mmap_packed:
    reasons.append("grain_file_type in ('mmap', 'mmap_npy') with reset_attention_mask=True")
    disable.append("reset_attention_mask=False")
  if is_rl_packed:
    reasons.append("max_seq_tokens_per_device > 0")
    disable.append("max_seq_tokens_per_device=0")
  if is_c4_mlperf:
    reasons.append("dataset_type='c4_mlperf'")
    disable.append("dataset_type='tfds'")
  if not reasons:
    return
  if cfg.use_te_dsa:
    if not cfg.packing:
      raise ValueError(
          f"deepseek4 with use_te_dsa=True and {', '.join(reasons)} requires "
          "packing=True (with override_model_config=True)."
      )
    return
  # Unaligned packed document offsets shift CSA/HCA compression blocks and
  # RoPE positions on the XLA path.
  raise ValueError(
      f"deepseek4 does not support packed sequences yet: set {', '.join(disable)} (or enable use_te_dsa=True on GPU)."
  )


def validate_deepseek41(cfg) -> None:
  """Checks the DeepSeek-V4.1 layer layout the decoder relies on (see `maxtext.models.deepseek41`).

  Shared attention state holds one compressed KV / index-key / top-k / candidate entry at a time, so every layer
  that reuses one must find a source with the same compression ratio before it.
  """
  if cfg.ds41_activation_quant and (cfg.sparse_matmul or cfg.capacity_factor > 0):
    raise ValueError(
        "ds41_activation_quant is only implemented in the dense, non-dropping MoE path: set sparse_matmul=false and"
        " capacity_factor=-1 (or ds41_activation_quant=false)."
    )
  if len(cfg.ds41_vision_grid) != 2 or any(dim <= 0 for dim in cfg.ds41_vision_grid):
    raise ValueError(f"ds41_vision_grid must be [n_vit_h, n_vit_w] of positive ints, got {cfg.ds41_vision_grid!r}.")
  if cfg.ds41_vision_max_n_token < 4:
    raise ValueError(f"ds41_vision_max_n_token must be >= 4, got {cfg.ds41_vision_max_n_token!r}.")
  if cfg.ds41_vision_max_wh_ratio is not None and cfg.ds41_vision_max_wh_ratio <= 0:
    raise ValueError(f"ds41_vision_max_wh_ratio must be positive when set, got {cfg.ds41_vision_max_wh_ratio!r}.")
  is_ds41_cfg = cfg.decoder_block == DecoderBlockType.DEEPSEEK41 or cfg.model_name.startswith("deepseek4.1")
  if cfg.use_multimodal and is_ds41_cfg:
    if cfg.vision_encoder_block != VisionEncoderBlockType.DEEPSEEK41:
      raise ValueError(
          "Multimodal DeepSeek-V4.1 requires vision_encoder_block='deepseek41', "
          f"got {cfg.vision_encoder_block.value!r}."
      )
    if cfg.ds41_image_token_id <= 0 or cfg.ds41_image_token_id >= cfg.vocab_size:
      raise ValueError(
          "Multimodal DeepSeek-V4.1 requires 0 < ds41_image_token_id < vocab_size "
          f"({cfg.vocab_size}), got {cfg.ds41_image_token_id!r}."
      )
  if cfg.decoder_block != DecoderBlockType.DEEPSEEK41:
    return
  num_layers = getattr(cfg, "num_decoder_layers", None) or cfg.base_num_decoder_layers
  ratios = list(cfg.compress_ratios)
  if len(ratios) != num_layers:
    raise ValueError(f"deepseek41: compress_ratios has {len(ratios)} entries for {num_layers} decoder layers.")
  if any(r < 0 for r in ratios):
    raise ValueError(f"deepseek41: compress_ratios must be >= 0, got {ratios}.")
  if cfg.mhc_expansion_rate < 2:
    raise ValueError("deepseek41 requires hyper-connections (mhc_expansion_rate >= 2).")
  if getattr(cfg, "packing", False):
    # Unaligned packed document offsets shift the 2-to-1 compression grid and RoPE positions.
    raise ValueError("deepseek41 does not support packed sequences yet: set packing=False.")
  if cfg.routed_bias_update_rate < 0.0:
    raise ValueError(f"deepseek41: routed_bias_update_rate must be >= 0, got {cfg.routed_bias_update_rate}.")
  if getattr(cfg, "prefetch_fsdp_weights", False):
    raise ValueError("deepseek41 does not support prefetch_fsdp_weights=True yet.")
  if cfg.ds41_engram_layers and cfg.ds41_engram_max_ngram_size < 2:
    raise ValueError("deepseek41: ds41_engram_max_ngram_size must be >= 2 when ds41_engram_layers is set.")

  kv_sources, index_sources = set(cfg.ds41_kv_source_layers), set(cfg.ds41_index_source_layers)
  for name, layers in (
      ("ds41_kv_source_layers", kv_sources),
      ("ds41_index_source_layers", index_sources),
      ("ds41_engram_layers", set(cfg.ds41_engram_layers)),
  ):
    if any(not 0 <= i < num_layers for i in layers):
      raise ValueError(f"deepseek41: {name} {sorted(layers)} must be layer ids in [0, {num_layers}).")
  for name, layers in (("ds41_kv_source_layers", kv_sources), ("ds41_index_source_layers", index_sources)):
    if any(ratios[i] == 0 for i in layers):
      raise ValueError(f"deepseek41: every layer in {name} must have compress_ratio > 0.")

  kv_ratio = index_ratio = None  # Ratio of the latest KV / index source.
  kv_has_index_k = False  # Whether the latest KV source also published index keys.
  for i, ratio in enumerate(ratios):
    if ratio == 0:
      continue
    if i in kv_sources:
      kv_ratio, kv_has_index_k = ratio, i in index_sources
    elif kv_ratio != ratio:
      raise ValueError(
          f"deepseek41: layer {i} (compress ratio {ratio}) reuses compressed KV, but the latest earlier"
          f" ds41_kv_source_layers layer has ratio {kv_ratio}."
      )
    if i in index_sources:
      if i not in kv_sources and not kv_has_index_k:
        raise ValueError(f"deepseek41: index source {i} reuses index keys its KV source does not compute.")
      index_ratio = ratio
    elif index_ratio != ratio:
      raise ValueError(
          f"deepseek41: layer {i} (compress ratio {ratio}) reuses top-k selections, but the latest earlier"
          f" ds41_index_source_layers layer has ratio {index_ratio}."
      )

  candidate_source = cfg.ds41_candidate_source_layer
  if candidate_source >= 0:
    if candidate_source not in index_sources:
      raise ValueError("deepseek41: ds41_candidate_source_layer must be one of ds41_index_source_layers.")
    if cfg.ds41_candidate_topk_blocks <= 0 or cfg.ds41_candidate_block_size <= 0:
      raise ValueError("deepseek41: ds41_candidate_topk_blocks and ds41_candidate_block_size must be positive.")
    if cfg.ds41_candidate_topk_blocks * cfg.ds41_candidate_block_size < cfg.indexer_topk:
      # Otherwise the top-k could pick (and keep) reachable positions outside the candidate blocks.
      raise ValueError(
          "deepseek41: ds41_candidate_topk_blocks * ds41_candidate_block_size must be >= indexer_topk, got"
          f" {cfg.ds41_candidate_topk_blocks} * {cfg.ds41_candidate_block_size} < {cfg.indexer_topk}."
      )
    later = [i for i in index_sources if i > candidate_source and ratios[i] != ratios[candidate_source]]
    if later:
      raise ValueError(
          f"deepseek41: index sources {sorted(later)} use the candidates of layer {candidate_source}, which has a"
          " different compress ratio."
      )

  if cfg.ds41_dspark_num_layers > 0 or cfg.ds41_dspark_block_size > 0:
    if cfg.ds41_dspark_num_layers <= 0 or cfg.ds41_dspark_block_size <= 0:
      raise ValueError(
          "deepseek41: ds41_dspark_num_layers and ds41_dspark_block_size must both be positive when enabling DSpark, "
          f"got ds41_dspark_num_layers={cfg.ds41_dspark_num_layers}, "
          f"ds41_dspark_block_size={cfg.ds41_dspark_block_size}."
      )
    if cfg.ds41_dspark_block_size > cfg.sliding_window_size:
      raise ValueError(
          f"deepseek41: ds41_dspark_block_size ({cfg.ds41_dspark_block_size}) must not exceed "
          f"sliding_window_size ({cfg.sliding_window_size})."
      )
    if cfg.mtp_num_layers > 0:
      raise ValueError("deepseek41: ds41_dspark_num_layers cannot be combined with legacy mtp_num_layers > 0.")
    target_ids = list(cfg.ds41_dspark_target_layer_ids)
    if not target_ids:
      raise ValueError("deepseek41: ds41_dspark_target_layer_ids must be non-empty when DSpark is enabled.")
    if any(not 0 <= i < num_layers for i in target_ids):
      raise ValueError(f"deepseek41: ds41_dspark_target_layer_ids {target_ids} must be layer ids in [0, {num_layers}).")
    if any(a >= b for a, b in zip(target_ids, target_ids[1:])):
      raise ValueError(f"deepseek41: ds41_dspark_target_layer_ids {target_ids} must be unique and strictly increasing.")
    if not 0 <= cfg.ds41_dspark_noise_token_id < cfg.vocab_size:
      raise ValueError(
          f"deepseek41: ds41_dspark_noise_token_id ({cfg.ds41_dspark_noise_token_id}) must be in [0, {cfg.vocab_size})."
      )
    dspark_experts = cfg.ds41_dspark_n_routed_experts or cfg.num_experts
    dspark_topk = cfg.ds41_dspark_num_experts_per_tok or cfg.num_experts_per_tok
    if dspark_experts <= 0 or not 1 <= dspark_topk <= dspark_experts:
      raise ValueError(
          f"deepseek41: DSpark requires 1 <= topk <= experts, got topk={dspark_topk}, experts={dspark_experts}."
      )
    validate_deepseek41_dspark_parallelism(cfg)


def validate_deepseek41_dspark_parallelism(cfg) -> None:
  """Checks DSpark expert divisibility across all mapped `exp` physical axes and `-1` resolution."""
  if cfg.decoder_block != DecoderBlockType.DEEPSEEK41 or cfg.ds41_dspark_num_layers <= 0:
    return
  dspark_experts = cfg.ds41_dspark_n_routed_experts or cfg.num_experts
  exp_axes = infer_ep_axes(cfg.logical_axis_rules)
  if not exp_axes:
    return
  if getattr(cfg, "ici_parallelism", None) and getattr(cfg, "dcn_parallelism", None):
    num_devices = getattr(cfg, "num_target_devices", None) or 0
    num_slices = max(getattr(cfg, "num_slices", 1) or 1, 1)
    ici_per_slice = num_devices // num_slices if num_devices > 0 else 0
    exp_shards = _resolved_axis_product(
        cfg.mesh_axes, cfg.ici_parallelism, ici_per_slice, exp_axes
    ) * _resolved_axis_product(cfg.mesh_axes, cfg.dcn_parallelism, num_slices, exp_axes)
  else:
    axis_parallelism = {
        "diloco": (cfg.ici_diloco_parallelism, cfg.dcn_diloco_parallelism),
        "data": (cfg.ici_data_parallelism, cfg.dcn_data_parallelism),
        "stage": (cfg.ici_pipeline_parallelism, cfg.dcn_pipeline_parallelism),
        "fsdp": (cfg.ici_fsdp_parallelism, cfg.dcn_fsdp_parallelism),
        "fsdp_transpose": (cfg.ici_fsdp_transpose_parallelism, cfg.dcn_fsdp_transpose_parallelism),
        "sequence": (cfg.ici_sequence_parallelism, cfg.dcn_sequence_parallelism),
        "context": (cfg.ici_context_parallelism, cfg.dcn_context_parallelism),
        "context_usp_ulysses": (cfg.ici_context_usp_ulysses_parallelism, cfg.dcn_context_usp_ulysses_parallelism),
        "context_autoregressive": (
            cfg.ici_context_autoregressive_parallelism,
            cfg.dcn_context_autoregressive_parallelism,
        ),
        "tensor": (cfg.ici_tensor_parallelism, cfg.dcn_tensor_parallelism),
        "tensor_sequence": (cfg.ici_tensor_sequence_parallelism, cfg.dcn_tensor_sequence_parallelism),
        "model": (cfg.ici_tensor_parallelism, cfg.dcn_tensor_parallelism),
        "expert": (cfg.ici_expert_parallelism, cfg.dcn_expert_parallelism),
        "autoregressive": (cfg.ici_autoregressive_parallelism, cfg.dcn_autoregressive_parallelism),
    }
    exp_shards = 1
    for ax in exp_axes:
      ici_val, dcn_val = axis_parallelism.get(ax, (1, 1))
      if ici_val > 0 and dcn_val > 0:
        exp_shards *= ici_val * dcn_val
  if exp_shards > 1 and dspark_experts % exp_shards != 0:
    raise ValueError(
        f"deepseek41: DSpark n_routed_experts ({dspark_experts}) must be divisible by resolved expert "
        f"parallelism ({exp_shards}) over axes {exp_axes}."
    )


def _normalize_axes(axes: Any) -> tuple[str, ...]:
  """Normalize a logical-rule mapping value to a tuple of axis name strings.

  Args:
    axes: The right-hand side of a logical axis rule entry.  Can be a single
      string, a list/tuple of strings, or an empty list.

  Returns:
    A (possibly empty) tuple of physical axis name strings.
  """
  if axes is None:
    return ()
  if isinstance(axes, str):
    return (axes,)
  if isinstance(axes, (list, tuple)):
    return tuple(a for a in axes if isinstance(a, str))
  return ()


def axes_for_logical(logical_axis_rules: list, logical_axis: str) -> tuple[str, ...]:
  """Return the physical axes *logical_axis* is mapped to by *logical_axis_rules*.

  Args:
    logical_axis_rules: The list of ``[logical_name, physical_axes]`` pairs.
    logical_axis: The logical axis name to look up.

  Returns:
    A (possibly empty) tuple of physical axis name strings.
  """
  for rule in logical_axis_rules:
    if rule and len(rule) >= 2 and rule[0] == logical_axis:
      return _normalize_axes(rule[1])
  return ()


def _resolve_logical_spec(logical_names: tuple[str, ...], rules: Any) -> tuple[tuple[str, ...], ...]:
  """Resolves logical names to mesh-axis tuples matching `sharding.logical_to_spec`."""
  assigned: list[tuple[str, ...] | None] = [None] * len(logical_names)
  used: set[str] = set()
  for rule in rules:
    if not rule or len(rule) < 2 or rule[0] not in logical_names:
      continue
    pos = logical_names.index(rule[0])
    axes = _normalize_axes(rule[1])
    if assigned[pos] is None and used.isdisjoint(axes):
      assigned[pos] = axes
      used.update(axes)
  return tuple(() if item is None else item for item in assigned)


def infer_cp_axes(logical_axis_rules: list) -> tuple[str, ...]:
  """Infer which physical mesh axis/axes serve as Context Parallelism (CP).

  Scans *logical_axis_rules* for the ``activation_length`` logical axis and
  returns the physical axis/axes it is mapped to.

  Args:
    logical_axis_rules: The list of ``[logical_name, physical_axes]`` pairs
      (the ``logical_axis_rules`` config field).

  Returns:
    A tuple of physical axis name strings that act as CP.  Empty if the
    ``activation_length`` logical axis is not found in the rules.
  """
  return axes_for_logical(logical_axis_rules, "activation_length")


def infer_ep_axes(logical_axis_rules: list) -> tuple[str, ...]:
  """Infer which physical mesh axis/axes serve as Expert Parallelism (EP).

  Scans *logical_axis_rules* for the ``exp`` logical axis and returns the
  physical axis/axes it is mapped to.

  Args:
    logical_axis_rules: The list of ``[logical_name, physical_axes]`` pairs
      (the ``logical_axis_rules`` config field).

  Returns:
    A tuple of physical axis name strings that act as EP.  Empty if the
    ``exp`` logical axis is not found in the rules.
  """
  for rule in logical_axis_rules:
    if rule and len(rule) >= 2 and rule[0] == "exp":
      return _normalize_axes(rule[1])
  return ()


def ep_enabled(config):
  """Determine if Expert Parallelism (EP) is enabled based on the config."""
  # Infer EP rank from logical_axis_rules and disable incompatible flags when EP rank > 1.
  ep_axes = infer_ep_axes(config.logical_axis_rules)
  ep_rank = 1
  for axis_name in ep_axes:
    ici_val = getattr(config, f"ici_{axis_name}_parallelism", 1)
    dcn_val = getattr(config, f"dcn_{axis_name}_parallelism", 1)
    if ici_val == -1 or dcn_val == -1:
      ep_rank = -1
      break
    ep_rank *= ici_val * max(dcn_val, 1)
  return ep_rank != 1


def get_individual_scales(scale: int) -> tuple[int, int, int, int]:
  """Choose appropriate scales for individual dimensions based on global scale."""
  if scale == 0:
    raise ValueError("Global parameter scale cannot be zero.")
  log_2_scale = math.floor(math.log2(scale))
  if 2**log_2_scale != scale:
    raise ValueError(
        "Global parameter scale should be a power of two. If you want finer grained control of the model sizes "
        "then you can explicitly set base_embed_dim, base_num_query_heads, base_num_kv_heads, "
        "base_mlp_dim, base_num_decoder_layers and/or head_dim."
    )
  base_scale, rem = divmod(log_2_scale, 3)
  num_head_scale = base_scale + int(rem > 0)
  mlp_dim_scale = num_head_scale
  emb_scale = base_scale + int(rem > 1)
  layer_scale = base_scale
  return emb_scale, num_head_scale, mlp_dim_scale, layer_scale


def _resolve_parallelism(configured: list[int] | None, axis_map: dict[str, int], mesh_axes: list[str]) -> list[int]:
  """Per-axis parallelism list for `mesh_axes` (preserves explicit list for custom physical mesh axes)."""
  if configured and len(configured) == len(mesh_axes) and any(axis not in axis_map for axis in mesh_axes):
    return list(configured)
  return [axis_map.get(axis, 1) for axis in mesh_axes]


def _resolved_axis_product(
    mesh_axes: list[str],
    parallelism: list[int],
    num_devices: int,
    target_axes: tuple[str, ...] | list[str],
) -> int:
  """Combined size of `target_axes`, resolving a `-1` entry the way mesh creation will."""
  specified = prod(size for size in parallelism if size != -1)
  leftover = num_devices // specified if specified > 0 and num_devices > 0 and num_devices % specified == 0 else 1
  sizes = {axis: leftover if size == -1 else size for axis, size in zip(mesh_axes, parallelism)}
  target_set = set(target_axes)
  return prod(max(sizes.get(axis, 1), 1) for axis in mesh_axes if axis in target_set)


def _resolved_fsdp_size(mesh_axes: list[str], parallelism: list[int], num_devices: int) -> int:
  """Combined size of the fsdp mesh axes, resolving a `-1` the way mesh creation will.

  `maxtext_utils.fill_unspecified_mesh_axes` hands the single -1 entry whatever devices the
  other axes leave over, so config validation has to do the same to see the sizes a run will
  really get. A -1 that cannot be resolved here (an unknown device count, say) counts as 1;
  mesh creation raises on its own if it is still unresolvable there.
  """
  return _resolved_axis_product(mesh_axes, parallelism, num_devices, ("fsdp", "fsdp_transpose"))


def resolve_mesh_axes_size(
    config: Any,
    axes: tuple[str, ...],
    num_devices: int | None = None,
    num_slices: int | None = None,
) -> int:
  """Returns combined size of `axes`, resolving `-1` and DCN slices."""
  if not axes:
    return 1
  alias = {"stage": "pipeline", "model": "tensor"}
  mesh_axes = getattr(config, "mesh_axes", None)
  if not mesh_axes:
    size = 1
    for ax in axes:
      attr_ax = alias.get(ax, ax)
      ici_val = getattr(config, f"ici_{attr_ax}_parallelism", 1)
      dcn_val = getattr(config, f"dcn_{attr_ax}_parallelism", 1)
      if ici_val == -1 or dcn_val == -1:
        return 1
      size *= max(int(ici_val), 1) * max(int(dcn_val), 1)
    return size

  def _axis_parallelism(prefix: str) -> list[int]:
    axis_map = {"attn_dp": 1, "attn_dp_expert": 1, "dcp": 1, "pcp": 1}
    for axis in mesh_axes:
      attr = f"{prefix}_{alias.get(axis, axis)}_parallelism"
      if hasattr(config, attr):
        axis_map[axis] = getattr(config, attr)
    return _resolve_parallelism(getattr(config, f"{prefix}_parallelism", None), axis_map, mesh_axes)

  target_devices = (getattr(config, "num_target_devices", None) or 0) if num_devices is None else num_devices
  raw_slices = getattr(config, "num_slices", 1) if num_slices is None else num_slices
  raw_slices = 1 if raw_slices is None else raw_slices
  slices = raw_slices if raw_slices > 1 and target_devices % raw_slices == 0 else 1
  size = _resolved_axis_product(mesh_axes, _axis_parallelism("ici"), max(target_devices // slices, 1), axes)
  if slices > 1:
    size *= _resolved_axis_product(mesh_axes, _axis_parallelism("dcn"), slices, axes)
  return size


def _is_remat_disabled(remat_policy: str | None) -> bool:
  """Returns whether gradient checkpointing is disabled (`remat_policy=none`)."""
  return not remat_policy or remat_policy.lower() == "none"


def _qwix_supports_explicit_sharding() -> bool:
  """Returns whether the installed `qwix` package includes explicit sharding support (google/qwix#455)."""
  try:
    from qwix._src.core import dot_general_qt  # pylint: disable=import-outside-toplevel
  except ImportError:
    return False
  return hasattr(dot_general_qt.DotGeneralQtConfig, "out_sharding")


def _validate_weight_sparsity(config: "MaxTextConfig | RLConfig") -> None:
  """Validates weight-only N:M sparsity options across MaxTextConfig and RLConfig."""
  n, m = config.weight_sparsity_n, config.weight_sparsity_m
  if (n is None) != (m is None):
    raise ValueError("weight_sparsity_n and weight_sparsity_m must either both be set or both be None.")
  has_weight_sparsity = n is not None and m is not None
  if has_weight_sparsity and not 0 < n < m:
    raise ValueError(f"Expected 0 < weight_sparsity_n < weight_sparsity_m, got {n}:{m}.")
  has_submodule_layers = bool(config.weight_sparsity_mlp_layers.strip() or config.weight_sparsity_attn_layers.strip())
  has_experts_only_layers = bool(config.weight_sparsity_experts_only_layers.strip())
  if (
      config.weight_sparsity_layers.strip()
      or has_submodule_layers
      or config.weight_sparsity_experts_only
      or has_experts_only_layers
  ):
    if not has_weight_sparsity:
      raise ValueError(
          "weight_sparsity_layers, weight_sparsity_mlp_layers, weight_sparsity_attn_layers, "
          "weight_sparsity_experts_only, and weight_sparsity_experts_only_layers require "
          "weight_sparsity_n and weight_sparsity_m."
      )
    if config.quantization:
      raise ValueError(
          "weight_sparsity_layers, weight_sparsity_mlp_layers, weight_sparsity_attn_layers, "
          "weight_sparsity_experts_only, and weight_sparsity_experts_only_layers are only supported for "
          f"weight-only sparsity (quantization=''), got quantization={config.quantization!r}."
      )
  if config.weight_sparsity_layers.strip() and has_submodule_layers:
    raise ValueError(
        "Cannot set weight_sparsity_layers together with weight_sparsity_mlp_layers or weight_sparsity_attn_layers."
    )
  if has_experts_only_layers and has_submodule_layers:
    raise ValueError(
        "Cannot set weight_sparsity_experts_only_layers together with weight_sparsity_mlp_layers or "
        "weight_sparsity_attn_layers."
    )
  if config.weight_sparsity_attn_layers.strip() and config.weight_sparsity_experts_only:
    raise ValueError("Cannot set weight_sparsity_attn_layers when weight_sparsity_experts_only=True.")
  if has_experts_only_layers and config.weight_sparsity_experts_only:
    raise ValueError("Cannot set weight_sparsity_experts_only_layers when weight_sparsity_experts_only=True.")
  for spec_name, spec_val in (
      ("weight_sparsity_layers", config.weight_sparsity_layers),
      ("weight_sparsity_mlp_layers", config.weight_sparsity_mlp_layers),
      ("weight_sparsity_attn_layers", config.weight_sparsity_attn_layers),
      ("weight_sparsity_experts_only_layers", config.weight_sparsity_experts_only_layers),
  ):
    if spec_val.strip():
      if config.scan_layers:
        raise ValueError(f"{spec_name} requires scan_layers=False to select individual decoder layers.")
      sparsity_utils.parse_layer_spec(spec_val, config.num_decoder_layers)
  if config.weight_sparsity_layers.strip() and has_experts_only_layers:
    whole_layers = set(sparsity_utils.parse_layer_spec(config.weight_sparsity_layers, config.num_decoder_layers))
    eo_layers = set(
        sparsity_utils.parse_layer_spec(config.weight_sparsity_experts_only_layers, config.num_decoder_layers)
    )
    overlap = sorted(whole_layers & eo_layers)
    if overlap:
      raise ValueError(
          "weight_sparsity_layers and weight_sparsity_experts_only_layers must be disjoint, "
          f"got overlapping layers: {overlap}."
      )
  if (config.weight_sparsity_experts_only or has_experts_only_layers) and config.num_experts <= 1:
    raise ValueError(
        "weight_sparsity_experts_only and weight_sparsity_experts_only_layers require an MoE model (num_experts > 1)."
    )
  if config.weight_sparsity_fp8_qat and (config.quantization or not has_weight_sparsity):
    raise ValueError("weight_sparsity_fp8_qat requires weight_sparsity_n/m and quantization=''.")
  if config.weight_sparsity_fp8_qat and config.moe_fake_quant_dtype != MoEQuantDtype.BF16:
    raise ValueError(
        "weight_sparsity_fp8_qat cannot be combined with moe_fake_quant_dtype!='bf16' / fp8_moe_fake_quant=True "
        "(would double fake-quantize routed MoE experts)."
    )
  if has_weight_sparsity and not config.quantization:
    if not config.use_qwix_quantization:
      raise ValueError(
          "weight_sparsity_n/m without quantization is applied through Qwix and requires use_qwix_quantization=True."
      )
    if config.moe_use_fused_gmm3d:
      raise ValueError("weight_sparsity_n/m without quantization is not supported with moe_use_fused_gmm3d=True.")
    if config.moe_unsliced_prefused_wi:
      raise ValueError("weight_sparsity_n/m without quantization is not supported with moe_unsliced_prefused_wi=True.")
    if config.moe_flat_fsdp_weights:
      raise ValueError("weight_sparsity_n/m without quantization is not supported with moe_flat_fsdp_weights=True.")
    if config.use_batch_split_schedule:
      raise ValueError("weight_sparsity_n/m without quantization is not supported with use_batch_split_schedule=True.")


def _validate_distill_remat_and_features(config: "MaxTextConfig | RLConfig") -> None:
  """Validates `remat_unscanned_layers_with_scan` and `distill_layer_indices` across MaxTextConfig and RLConfig."""
  if config.remat_unscanned_layers_with_scan:
    if config.scan_layers:
      raise ValueError("remat_unscanned_layers_with_scan=True requires scan_layers=False.")
    if _is_remat_disabled(config.remat_policy):
      raise ValueError("remat_unscanned_layers_with_scan=True requires remat_policy != 'none'.")
  if config.distill_layer_indices is not None:
    if config.distill_beta > 0.0 and not config.distill_layer_indices:
      raise ValueError("distill_layer_indices must be non-empty when distill_beta > 0 (use None to select all layers).")
    has_deferred_layer_override = config.model_name == "default" and any(
        any(k in ov for k in ("model_name", "base_num_decoder_layers", "global_parameter_scale"))
        for ov in (config.student_overrides, config.teacher_overrides)
        if ov
    )
    for idx in config.distill_layer_indices:
      if idx < 0 or (not has_deferred_layer_override and idx >= config.num_decoder_layers):
        raise ValueError(f"distill_layer_indices entry {idx} is out of range for {config.num_decoder_layers} layers.")


def _validate_offline_grpo(config: "MaxTextConfig | RLConfig") -> None:
  """Validates offline GRPO distillation options across MaxTextConfig and RLConfig."""
  if not config.distill_offline_grpo_advantages_path:
    return
  if config.offline_data_dir:
    raise ValueError("distill_offline_grpo_advantages_path requires online distillation (offline_data_dir unset).")
  student_overrides = getattr(config, "student_overrides", None) or {}
  effective_packing = student_overrides.get("packing", config.packing)
  if effective_packing:
    raise ValueError("distill_offline_grpo_advantages_path requires packing=False.")
  effective_shuffling = student_overrides.get("enable_data_shuffling", config.enable_data_shuffling)
  if effective_shuffling:
    raise ValueError(
        "distill_offline_grpo_advantages_path requires enable_data_shuffling=False so input sequences stay aligned "
        "with the advantages vector."
    )
  if config.num_experts > 1 and not config.float32_gate_logits:
    if config.quantization and config.use_qwix_quantization and config.quantize_router_proj:
      raise ValueError(
          "Offline GRPO with MoE requires float32_gate_logits=True, which is incompatible with "
          "quantize_router_proj=True. Set quantize_router_proj=False."
      )
    # Offline GRPO caches step-0 log-probs in a separately compiled forward. With bf16 router logits, tiny numeric
    # differences between that program and the train step can flip top-k expert choices on near-tied tokens.
    max_logging.warning(
        "Offline GRPO with MoE: enabling float32_gate_logits so cached old_logprobs match the train step."
    )
    config.float32_gate_logits = True


def _validate_distill_fused_lm_head(config: "MaxTextConfig | RLConfig") -> None:
  """Validates `distill_fused_lm_head` across MaxTextConfig and RLConfig."""
  if not config.distill_fused_lm_head:
    return
  if not config.logits_via_embedding:
    raise ValueError("distill_fused_lm_head requires logits_via_embedding=True (tied embedding LM head).")
  if config.use_m3_model:
    raise ValueError("distill_fused_lm_head is not supported with use_m3_model=True.")
  if config.num_vocab_tiling > 1:
    raise ValueError("distill_fused_lm_head is incompatible with num_vocab_tiling > 1.")
  if config.shard_mode == ShardMode.EXPLICIT:
    raise ValueError("distill_fused_lm_head does not support shard_mode='explicit'.")
  if config.parameter_memory_host_offload:
    raise ValueError(
        "distill_fused_lm_head does not support parameter_memory_host_offload: the fused head reads the "
        "embedding table directly instead of moving it to device."
    )
  if config.mtp_num_layers > 0:
    raise ValueError("distill_fused_lm_head does not support multi-token prediction (mtp_num_layers > 0).")
  if config.offline_data_dir:
    raise ValueError("distill_fused_lm_head is only supported for online distillation (offline_data_dir unset).")
  if config.max_target_length % config.distill_lm_head_chunks != 0:
    raise ValueError(
        f"max_target_length ({config.max_target_length}) must be divisible by distill_lm_head_chunks "
        f"({config.distill_lm_head_chunks})."
    )


def _validate_moe_packed_routing_maps(config: "MaxTextConfig | RLConfig") -> None:
  """Validates `moe_packed_routing_maps`; the custom remat `tensors` list places its checkpoint name.

  Shared by `MaxTextConfig` and `RLConfig`.
  """
  if config.moe_packed_routing_maps == RematLocation.REMAT:
    return
  if config.remat_policy != "custom":
    raise ValueError(f"moe_packed_routing_maps requires remat_policy='custom', got remat_policy={config.remat_policy!r}.")
  # The saved top-k selection and sorted routing come from the custom VJPs that these two options enable;
  # without them the backward pass would silently recompute the routing sorts.
  if not (config.router_topk_matmul_vjp and config.moe_packed_routing_sort):
    raise ValueError(
        "moe_packed_routing_maps requires router_topk_matmul_vjp=True and moe_packed_routing_sort=True, got"
        f" router_topk_matmul_vjp={config.router_topk_matmul_vjp!r} and"
        f" moe_packed_routing_sort={config.moe_packed_routing_sort!r}."
    )
  # The ring-of-experts ragged sort (`RoutedMoE.permute`'s `use_ragged_in_permute` path) bypasses the packed routing
  # sort and does not tag its routing state; `moe_routing_maps` / `moe_tc_routing_checkpoint` save that path instead.
  if config.use_ring_of_experts and config.use_ragged_sort:
    raise ValueError(
        "moe_packed_routing_maps does not support use_ring_of_experts=True with use_ragged_sort=True; save that path's"
        " routing with moe_routing_maps / moe_tc_routing_checkpoint instead."
    )
  # Only the default router's `top_k_dense_vjp` (`RoutedMoE.get_topk`) saves the top-k selection; these routers
  # would silently recompute it in the backward pass. (`moe_routing_index_math='count'` needs the ring-of-experts
  # ragged sort, rejected above.)
  if config.model_name.startswith(DEEPSEEK_V3_ROUTING_MODEL_PREFIXES) or config.decoder_block in (
      DecoderBlockType.GEMMA4,
      DecoderBlockType.DEEPSEEK41,
      DecoderBlockType.GLM5,
  ):
    raise ValueError(
        "moe_packed_routing_maps does not support DeepSeek-V3-style or Gemma 4 routing, got"
        f" model_name={config.model_name!r}, decoder_block={config.decoder_block!r}."
    )
  if config.use_random_routing:
    raise ValueError("moe_packed_routing_maps does not support use_random_routing=True.")


def _resolve_custom_remat_tensor_lists(cfg: Any, tensors: list[str]) -> None:
  """Resolves `tensors_on_device` and `tensors_to_offload` for `remat_policy='custom'`.

  When either explicit list is passed, defaults the other to `[]` and rejects overlapping entries
  or mixed per-tensor flags (exempting `base.yml`'s default `decoder_layer_input='device'`, because
  `pyconfig.initialize` passes all merged YAML defaults before populating `__pydantic_fields_set__`).
  """
  explicit_dev = cfg.tensors_on_device
  explicit_off = cfg.tensors_to_offload
  derived_dev = [t for t in tensors if getattr(cfg, t) == "device"]
  derived_off = [t for t in tensors if getattr(cfg, t) == "offload"]
  if explicit_dev is None and explicit_off is None:
    cfg.tensors_on_device = derived_dev
    cfg.tensors_to_offload = derived_off
    return
  dev_list = [] if explicit_dev is None else list(explicit_dev)
  off_list = [] if explicit_off is None else list(explicit_off)
  overlap = sorted(set(dev_list) & set(off_list))
  if overlap:
    raise ValueError(f"Tensors cannot appear in both tensors_on_device and tensors_to_offload: {overlap}.")
  # Allow idempotent `Config(**cfg.model_dump())` round-trips (e.g. RLConfig offload defaults or sa_context_* options).
  has_sa_context = bool(cfg.sa_context_split_device_heads > 0 or cfg.sa_context_offload_fp8 or cfg.sa_context_device_fp8)
  expected_dev = (
      [*derived_dev, "context_device"] if has_sa_context and "context_device" not in derived_dev else derived_dev
  )
  expected_off = (
      [*derived_off, "context_offload"] if has_sa_context and "context_offload" not in derived_off else derived_off
  )
  if explicit_dev is not None and explicit_off is not None and dev_list == expected_dev and off_list == expected_off:
    cfg.tensors_on_device = dev_list
    cfg.tensors_to_offload = off_list
    return
  mixed = [
      f"{t}={getattr(cfg, t)!r}"
      for t in tensors
      if getattr(cfg, t) in ("device", "offload") and not (t == "decoder_layer_input" and getattr(cfg, t) == "device")
  ]
  if mixed:
    raise ValueError(
        "Cannot mix explicit tensors_on_device/tensors_to_offload lists with per-tensor remat flags: " + ", ".join(mixed)
    )
  cfg.tensors_on_device = dev_list
  cfg.tensors_to_offload = off_list


def _validate_remat_policy(
    remat_policy: str | None,
    *,
    prefetch_fsdp_weights: bool,
    using_pipeline_parallelism: bool,
    enable_batch_split: bool = False,
) -> None:
  """Rejects `remat_policy=none` with execution paths that require checkpointing."""
  if not _is_remat_disabled(remat_policy):
    return
  if prefetch_fsdp_weights:
    raise ValueError(
        "remat_policy='none' is not supported with prefetch_fsdp_weights=True; the FSDP weight-prefetch"
        " custom_vjp pipeline requires per-layer gradient checkpointing so gathered weights are not"
        " retained between the forward and backward pass."
    )
  if enable_batch_split:
    raise ValueError(
        "remat_policy='none' is not supported with enable_batch_split=True; the batch-split"
        " custom_vjp pipeline requires per-layer gradient checkpointing."
    )
  if using_pipeline_parallelism:
    raise ValueError(
        "remat_policy='none' is not supported with pipeline parallelism"
        " (ici_pipeline_parallelism > 1 or dcn_pipeline_parallelism > 1)."
    )


def _validate_batch_split(config: Any) -> None:
  """Validates `enable_batch_split=True` invariants and logs fallback compatibility warnings."""
  if not config.enable_batch_split:
    return
  if not config.scan_layers:
    raise ValueError("enable_batch_split=True requires scan_layers=True.")
  if config.use_batch_split_schedule:
    raise ValueError("enable_batch_split=True is mutually exclusive with legacy use_batch_split_schedule=True.")
  if getattr(config, "use_lineage", False):
    raise ValueError("enable_batch_split=True is mutually exclusive with use_lineage=True.")
  # Configs the engine cannot split warn instead of failing, so the flag can be set on any recipe; the decoder
  # also logs the reason for every stack that falls back.
  if config.num_experts <= 1:
    max_logging.warning("enable_batch_split=True has no effect on dense models (num_experts <= 1).")
  else:
    rbf = getattr(config, "ragged_buffer_factor", -1.0)
    if (
        not config.use_ring_of_experts
        and not getattr(config, "te_moe_block", False)
        and getattr(config, "sparse_matmul", False)
        and rbf <= 0
    ):
      rules = getattr(config, "logical_axis_rules", None)
      exp_axes = infer_ep_axes(rules) if rules else ("expert",)
      ep_size = resolve_mesh_axes_size(config, exp_axes)
      if ep_size > 1:
        top_k = max(int(getattr(config, "num_experts_per_tok", 1)), 1)
        worst_case_factor = min(ep_size, config.num_experts / top_k)
        max_logging.warning(
            f"enable_batch_split=True with ragged all-to-all (use_ring_of_experts=False) and"
            f" ragged_buffer_factor={rbf} <= 0 uses a dropless receive buffer of"
            f" min(EP, E/k)x={worst_case_factor:g}x balanced per microbatch"
            f" (EP={ep_size}, num_experts={config.num_experts}, num_experts_per_tok={top_k});"
            " set ragged_buffer_factor > 0 (e.g. 1.25-2.0) to cap HBM usage."
        )
  using_pp = bool(
      getattr(config, "using_pipeline_parallelism", False)
      or config.ici_pipeline_parallelism > 1
      or config.dcn_pipeline_parallelism > 1
  )
  if using_pp:
    max_logging.warning("enable_batch_split=True does not batch-split the pipeline-parallel stages.")
  if config.prefetch_fsdp_weights and getattr(config, "prefetch_fsdp_fp8_weights", False):
    max_logging.warning(
        "enable_batch_split=True does not support prefetch_fsdp_fp8_weights=True yet;"
        " the MoE layers will fall back to the regular/prefetch scan."
    )


def plan_constant_global_batch(
    per_device_batch_size: int,
    gradient_accumulation_steps: int,
    job_devices: int,
    live_devices: int,
    alignment: int,
    max_per_device_batch_size: int,
) -> tuple[int, int]:
  """Factors the logical global batch of all job devices into a per-device batch and accumulation steps on live devices.

  The logical global batch size is `per_device_batch_size * job_devices * gradient_accumulation_steps`. On fewer live
  devices it is covered by a physical batch `B' * live_devices * K'`, whose excess rows are padded with zero
  segmentation (see `elastic_global_batch_size_mode`). Two ways of factoring exist:

  *   `max_per_device_batch_size == -1`: keep `gradient_accumulation_steps` and round the per-device batch up to
      `ceil(per_device_batch_size * job_devices / live_devices)`. Activations grow by the same factor, and with
      several accumulation steps every microbatch is padded (`constant_padded` without a bound).
  *   `max_per_device_batch_size >= per_device_batch_size`: search every aligned per-device batch `B'` in
      `[per_device_batch_size, max_per_device_batch_size]` with `K' = ceil(logical / (B' * live_devices))` and
      return the pair with the least padding; ties go to the smaller `B'` (less HBM). With the bound equal to
      `per_device_batch_size` (`constant_grad_accum`) the per-device batch, and hence the activation memory and the
      per-microbatch program shapes, never change: only the accumulation steps grow, and fewer than
      `B' * live_devices` rows are padded (less than one microbatch; the microbatch reshape spreads them over the
      microbatches).

  Args:
    per_device_batch_size: Per-device batch size of the full job (an integer >= 1).
    gradient_accumulation_steps: Accumulation steps of the full job.
    job_devices: Number of devices in the whole job.
    live_devices: Number of live devices, fewer than `job_devices`.
    alignment: `B'` must be a multiple of this (vocab tiling and pipeline microbatch divisibility).
    max_per_device_batch_size: Upper bound on `B'`, or -1 to keep the accumulation steps instead.

  Returns:
    The per-device batch size `B'` and the gradient accumulation steps `K'` for the live devices.
  """

  def _align_up(value: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment

  logical_batch = per_device_batch_size * job_devices * gradient_accumulation_steps
  if max_per_device_batch_size == -1:
    return _align_up(math.ceil(per_device_batch_size * job_devices / live_devices)), gradient_accumulation_steps

  def _padding_and_steps(candidate: int) -> tuple[int, int]:
    micro_batch = candidate * live_devices
    steps = math.ceil(logical_batch / micro_batch)
    return steps * micro_batch - logical_batch, steps

  # The alignment may force B' above the bound; the first aligned value is always a candidate.
  best_batch = _align_up(per_device_batch_size)
  best_padding, best_steps = _padding_and_steps(best_batch)
  upper = max(max_per_device_batch_size, best_batch)
  for candidate in range(best_batch + alignment, upper + 1, alignment):
    padding, steps = _padding_and_steps(candidate)
    # Strictly less padding only: ties keep the smaller per-device batch.
    if padding < best_padding:
      best_batch, best_padding, best_steps = candidate, padding, steps
  return best_batch, best_steps


# FP8 quantization methods of the MoE EP ragged all-to-all (`moe_quantize_*_method`), parsed once for the config
# validation below and for layers/moe.py.
A2A_QUANT_FORMATS = ("e4m3", "e5m2", "e4m3_sr", "e5m2_sr")
A2A_QUANT_SUPPORTED = (
    "'', 'rowwise[@e4m3|@e5m2|@e4m3_sr|@e5m2_sr]', 'block,<size>[@e4m3|@e5m2|@e4m3_sr|@e5m2_sr]',"
    " 'fixed,<bound>[@e4m3|@e5m2|@e4m3_sr|@e5m2_sr]'"
)
_ROE_COMBINE_BWD_SUPPORTED = "'', 'rowwise[@e4m3|@e5m2]', 'fixed,<bound>[@e4m3|@e5m2]'"


class A2aQuantMethodNotImplementedError(ValueError):
  """A scaling the EP ragged all-to-all does not implement."""


def parse_a2a_quant_method(method: str) -> tuple[str, float | int | None, str | None]:
  """Parses a non-empty method `<scaling>[,<arg>][@<format>]`.

  Args:
    method: 'rowwise', 'block,<size>' (a positive base-10 integer block size), or 'fixed,<bound>' (a positive finite
      bound), each with an optional '@e4m3' / '@e5m2' / '@e4m3_sr' / '@e5m2_sr' suffix.

  Returns:
    (scaling, param, fmt): 'rowwise', 'block', or 'fixed'; the integer block size for 'block', the float bound for
    'fixed', else None; and one of `A2A_QUANT_FORMATS`, or None when '@<format>' is omitted.

  Raises:
    A2aQuantMethodNotImplementedError: For 'tensor' scaling.
    ValueError: For any other method.
  """
  name, sep, fmt = method.partition("@")
  scaling, comma, arg = name.partition(",")
  if scaling == "tensor":
    raise A2aQuantMethodNotImplementedError(
        f"{method!r}: scaling {scaling!r} is not implemented. Supported: {A2A_QUANT_SUPPORTED}."
    )
  if not sep or fmt in A2A_QUANT_FORMATS:
    if name == "rowwise":
      return name, None, fmt or None
    if scaling == "block" and comma and arg.isascii() and arg.isdigit():
      block_size = int(arg)
      if block_size > 0:
        return scaling, block_size, fmt or None
    if scaling == "fixed" and comma:
      try:
        value = float(arg)
      except ValueError:
        value = None
      if value is not None and math.isfinite(value) and value > 0:
        return scaling, value, fmt or None
  raise ValueError(f"Unsupported method {method!r}. Supported: {A2A_QUANT_SUPPORTED}.")


def _resolve_moe_quant_dtype_aliases(config: Any) -> None:
  """Maps the legacy fp8 MoE bools onto their dtype enums and keeps the bools in sync with the enums.

  `fp8_moe`, `fp8_moe_fake_quant` and `rollout_fp8_moe` are aliases of `moe_quant_dtype='fp8'`,
  `moe_fake_quant_dtype='fp8'` and `rollout_moe_dtype='fp8'`; setting an alias next to a different
  non-'bf16' dtype is rejected. Shared by MaxTextConfig and RLConfig.
  """
  for alias, field in (
      ("fp8_moe", "moe_quant_dtype"),
      ("fp8_moe_fake_quant", "moe_fake_quant_dtype"),
      ("rollout_fp8_moe", "rollout_moe_dtype"),
  ):
    dtype = MoEQuantDtype(getattr(config, field))
    if getattr(config, alias):
      if dtype not in (MoEQuantDtype.BF16, MoEQuantDtype.FP8):
        raise ValueError(f"{alias}=True conflicts with {field}={dtype.value!r}; set only {field}.")
      dtype = MoEQuantDtype.FP8
    setattr(config, field, dtype)
    setattr(config, alias, dtype == MoEQuantDtype.FP8)


def _validate_moe_quant_dtypes(config: Any) -> None:
  """Cross-field checks of the MoE quant / fake-quant / rollout dtypes and block sizes (after alias resolution)."""
  if config.moe_fake_quant_dtype == MoEQuantDtype.FP8:
    if (
        config.moe_quant_dtype != MoEQuantDtype.BF16
        or config.weight_block_size is not None
        or config.moe_weight_block_size is not None
    ):
      raise ValueError(
          "fp8_moe_fake_quant / moe_fake_quant_dtype='fp8' applies rollout quantize_weight_per_channel directly in "
          "bf16 forward; requires moe_quant_dtype='bf16' (fp8_moe=False), weight_block_size=None, and "
          "moe_weight_block_size=None."
      )
  if config.moe_fake_quant_dtype == MoEQuantDtype.FP4 and config.moe_quant_dtype != MoEQuantDtype.BF16:
    raise ValueError(
        "moe_fake_quant_dtype='fp4' applies rollout fp4 fake-quantization directly in bf16 forward; "
        "requires moe_quant_dtype='bf16' (fp8_moe=False)."
    )
  if (config.fp8_moe or config.rollout_fp8_moe) and (
      config.weight_block_size is not None or config.moe_weight_block_size is not None
  ):
    raise ValueError(
        "fp8_moe / rollout_fp8_moe requires weight_block_size=None and moe_weight_block_size=None "
        "(per-channel scaling)."
    )


def _validate_serve_fp8_dense(config: Any) -> None:
  """Cross-field checks of the serve_fp8_weight DenseGeneral options. Shared by MaxTextConfig and RLConfig."""
  w8a16 = config.act_quantization_calibration_method.lower() in ("none", "w8a16", "bf16")
  if config.quantization == "serve_fp8_weight" and w8a16 and config.weight_block_size is not None:
    if not config.fp8_dense_per_channel:
      raise ValueError(
          f"act_quantization_calibration_method={config.act_quantization_calibration_method!r} (W8A16) needs "
          "per-tensor or per-channel FP8 weight scales, but weight_block_size gives block-wise scales. Set "
          "fp8_dense_per_channel=true to requantize them to per-channel after loading."
      )


def _validate_fp8_fake_quant(config: Any) -> None:
  """Checks the trainer-side FP8 parity options. Shared by MaxTextConfig and RLConfig.

  `fp8_dense_fake_quant` replaces the dense layers' quantization with straight-through FP8 fake quantization of a
  bf16/f32 trainer, so it cannot be combined with another quantization, quantized weights, or the options whose
  dot_general paths it does not implement.
  """
  if config.fp8_dense_fake_quant:
    lora = getattr(config, "lora", None)
    conflicts = {
        f"quantization={config.quantization!r}": bool(config.quantization),
        "use_qwix_quantization=True": config.use_qwix_quantization,
        f"weight_dtype={config.weight_dtype!r}": is_quantized_weight_dtype(config.weight_dtype),
        f"weight_block_size={config.weight_block_size!r}": config.weight_block_size is not None,
        "shard_mode='explicit'": config.shard_mode == ShardMode.EXPLICIT,
        "gdn_in_proj_kernel_order=True": getattr(config, "gdn_in_proj_kernel_order", False),
        "gdn_fp8_projections=True": getattr(config, "gdn_fp8_projections", False),
        "query_proj_kernel_gather_once=True": getattr(config, "query_proj_kernel_gather_once", False),
        "lora.enable_lora=True": bool(lora is not None and lora.enable_lora),
        "model_call_mode='inference'": getattr(config, "model_call_mode", "") == "inference",
    }
    bad = [name for name, conflict in conflicts.items() if conflict]
    if bad:
      raise ValueError(
          "fp8_dense_fake_quant=True is a train-mode option for an unquantized (bf16/f32) trainer and does not "
          f"support: {', '.join(bad)}."
      )
  if config.gdn_float32_compute:
    if config.decoder_block not in (DecoderBlockType.QWEN3_NEXT, DecoderBlockType.QWEN3_5):
      raise ValueError(
          f"gdn_float32_compute=True requires a Gated Delta Net decoder_block ('qwen3_next' or 'qwen3_5'), got "
          f"{config.decoder_block!r}."
      )
    if config.use_tokamax_gdn:
      raise ValueError("gdn_float32_compute=True applies to the jax GDN kernel and requires use_tokamax_gdn=False.")


def _validate_weight_planner(config: Any) -> None:
  """Rejects `use_weight_planner=True` with the rollout setups the planner does not cover yet."""
  if not config.use_weight_planner:
    return
  unsupported = {
      "rollout_backend != 'maxtext'": config.rollout_backend != "maxtext",
      "fp8_moe": config.fp8_moe,
      "rollout_fp8_moe": config.rollout_fp8_moe,
      "moe_quant_dtype='fp4'": config.moe_quant_dtype == MoEQuantDtype.FP4,
      "rollout_moe_dtype='fp4'": config.rollout_moe_dtype == MoEQuantDtype.FP4,
      "weight_dtype='float8_e4m3fn'": config.weight_dtype == DType.FLOAT8_E4M3FN,
  }
  rejected = [name for name, is_set in unsupported.items() if is_set]
  if rejected:
    raise ValueError(f"use_weight_planner=True does not yet support: {', '.join(rejected)}.")


# ----------------------------------------------------------------------------
# Main Config Class
# ----------------------------------------------------------------------------


_TE_GROUPED_GEMM_V2_BAD_CUBLAS_MIN = 130700
_TE_GROUPED_GEMM_V2_BAD_CUBLAS_MAX_EXCL = 130801


def te_grouped_gemm_compute_dtype(*dtypes: Any) -> jax.numpy.dtype:
  """Returns the narrowest dtype shared across TransformerEngine grouped_dense operands."""
  return min((jax.numpy.dtype(dt) for dt in dtypes), key=lambda dt: dt.itemsize)


def is_te_grouped_gemm_v2_supported(dtype: Any) -> bool:
  """Returns True when TE's sync-free v2 grouped GEMM supports `dtype` on local GPUs.

  Probes unquantized bfloat16 with `has_bias=False` (TE v2 does not fuse bias; callers apply
  bias after `grouped_dense`). Callers that must avoid eager GPU initialization should check
  `jax.distributed.is_initialized()` or `xla_bridge.backends_are_initialized()` first.
  """
  dt = jax.numpy.dtype(dtype)
  if dt != jax.numpy.bfloat16:
    return False
  try:
    local_devs = jax.local_devices()
  except (RuntimeError, OSError, jax.errors.JaxRuntimeError):
    return False
  if not local_devs or any(d.platform != "gpu" for d in local_devs):
    return False
  try:
    # pylint: disable=import-outside-toplevel  # pytype: disable=import-error
    from transformer_engine.jax import cpp_extensions as tex
    from transformer_engine.jax.quantize import ScalingMode
  except (ImportError, OSError, jax.errors.JaxRuntimeError):
    return False
  check_fn = getattr(tex, "is_v2_grouped_gemm_supported", None)
  if check_fn is None:
    return False
  try:
    # Raises RuntimeError when NVTE_JAX_ENFORCE_V2_GROUPED_GEMM=1 and v2 is unsupported.
    supported, _ = check_fn(ScalingMode.NO_SCALING, dt, has_bias=False)
  except (RuntimeError, OSError, ValueError):
    return False
  if not supported:
    return False
  try:
    # pylint: disable=import-outside-toplevel  # pytype: disable=import-error
    import transformer_engine_jax
  except (ImportError, OSError):
    return True
  try:
    get_cc = getattr(transformer_engine_jax, "get_device_compute_capability", None)
    ccs = [get_cc(i) for i in range(len(local_devs))] if get_cc is not None else []
    if ccs and (min(ccs) < 90 or max(ccs) > 110):
      return False
    get_cublas = getattr(transformer_engine_jax, "get_cublasLt_version", None)
    if get_cublas is not None:
      min_cublas = 130400 if (ccs and min(ccs) < 100) else 130300
      if get_cublas() < min_cublas:
        return False
  except (RuntimeError, OSError):
    return False
  return True


def validate_te_grouped_gemm_v2_runtime() -> None:
  """Rejects cuBLASLt versions with known grouped GEMM correctness bugs when TE v2 is active."""
  try:
    # pylint: disable=import-outside-toplevel  # pytype: disable=import-error
    import transformer_engine_jax
  except (ImportError, OSError):
    return
  get_cublas = getattr(transformer_engine_jax, "get_cublasLt_version", None)
  if get_cublas is None:
    return
  cublas_ver = get_cublas()
  if _TE_GROUPED_GEMM_V2_BAD_CUBLAS_MIN <= cublas_ver < _TE_GROUPED_GEMM_V2_BAD_CUBLAS_MAX_EXCL:
    raise ValueError(
        "use_te_grouped_gemm=True selects TransformerEngine v2 grouped GEMM, which is affected by a "
        f"known cuBLASLt correctness bug in cuBLAS {cublas_ver} (13.7.0 through 13.8.0; fixed in 13.8.1+). "
        "Upgrade cuBLAS to 13.8.1+ or set use_te_grouped_gemm=False."
    )


def _validate_moe_unsliced_prefused_wi(config) -> None:
  """moe_unsliced_prefused_wi is only wired through the plain prefused sparse_matmul path; reject it elsewhere."""
  if not config.moe_unsliced_prefused_wi:
    return
  unmet = [
      requirement
      for requirement, ok in (
          ("prefuse_moe_weights=True", config.prefuse_moe_weights),
          ("sparse_matmul=True", config.sparse_matmul),
          ("num_moe_emb_chunks=0", config.num_moe_emb_chunks == 0),
          ("moe_fsdp_use_two_stage_all_gather=False", not config.moe_fsdp_use_two_stage_all_gather),
          ("te_moe_block=False", not config.te_moe_block),
      )
      if not ok
  ]
  if unmet:
    raise ValueError(f"moe_unsliced_prefused_wi=True requires {', '.join(unmet)}.")


# Keep in sync with Decoder.minimal_policy / Decoder.get_remat_policy in layers/nnx_decoders.py
# and maxtext_utils.get_save_and_offload_names in utils/maxtext_utils.py.
_REMAT_PRESET_MLP_NAMES: dict[str, tuple[str, ...]] = {
    "minimal": ("mlpwi_0", "mlpwi_1", "mlpwi", "mlpwo"),
    "minimal_with_context": ("mlpwi_0", "mlpwi_1", "mlpwi", "mlpwo"),
    "minimal_flash": ("mlpwi_0", "mlpwi_1", "mlpwi", "mlpwo"),
    "minimal_with_quantization": ("mlpwi_0", "mlpwi_1", "mlpwi", "mlpwo"),
    "minimal_with_context_and_quantization": ("mlpwi_0", "mlpwi_1", "mlpwi", "mlpwo"),
    "minimal_offloaded": ("mlpwi_0", "mlpwi_1", "mlpwi", "mlpwo"),
    "save_dot_except_mlpwi": ("mlpwo",),
}
_MOE_UP_PROJECTION_REMAT_NAMES: tuple[str, ...] = ("mlpwi_0", "moe_mlpwi_0", "moe_mlpwi_1")
_MOE_DOWN_PROJECTION_REMAT_NAMES: tuple[str, ...] = ("mlpwo", "moe_mlpwo")


def _remat_keeps_moe_tensor_requirement(
    config: Any,
    tensor_label: str,
    names: tuple[str, ...],
) -> tuple[bool, str]:
  """Returns `(ok, requirement_msg)` ensuring remat does not save/offload any tensor in `names`."""
  remat_policy = config.remat_policy
  if remat_policy == "custom":
    kept = (set(config.tensors_on_device or ()) | set(config.tensors_to_offload or ())) & set(names)
    if kept:
      kept_str = ", ".join(sorted(kept))
      return (
          False,
          f"custom remat must not save or offload MoE {tensor_label} ({kept_str} must be 'remat')",
      )
    return True, f"remat_policy not saving MoE {tensor_label}"
  if remat_policy in _REMAT_PRESET_MLP_NAMES:
    kept = set(_REMAT_PRESET_MLP_NAMES[remat_policy]) & set(names)
    if kept:
      kept_str = ", ".join(sorted(kept))
      return (
          False,
          f"remat_policy={remat_policy!r} saves/offloads MoE {tensor_label} ({kept_str}); "
          "use 'full', 'save_dot_except_mlp', or 'custom' with those targets set to 'remat'",
      )
  return True, f"remat_policy not saving MoE {tensor_label}"


def _expert_mlp_dim_shards(config: Any, rules: Any = None) -> int | None:
  """Returns total mesh shard count along `mlp_moe`, or None if any mapped axis uses `-1` auto-fill."""
  mesh_axes = tuple(config.mesh_axes or ())
  ici = tuple(config.ici_parallelism or ())
  dcn = tuple(config.dcn_parallelism or ())
  axis_to_idx = {ax: i for i, ax in enumerate(mesh_axes)}
  active_rules = config.logical_axis_rules if rules is None else rules
  shards = 1
  for ax in axes_for_logical(active_rules, "mlp_moe"):
    idx = axis_to_idx.get(ax)
    if idx is None:
      continue
    ici_val = int(ici[idx]) if idx < len(ici) else 1
    dcn_val = int(dcn[idx]) if idx < len(dcn) else 1
    if ici_val < 0 or dcn_val < 0:
      return None
    shards *= ici_val * dcn_val
  return shards


def _validate_fp8_fake_quant_hoist(config: Any) -> None:
  """Validates `moe_fp8_fake_quant_hoist` across MaxTextConfig and RLConfig."""
  mode = config.moe_fp8_fake_quant_hoist
  if mode == "off":
    return
  requirements: list[tuple[bool, str]] = [
      (config.fp8_moe_fake_quant, "fp8_moe_fake_quant=True (or moe_fake_quant_dtype='fp8')"),
      # The absmax is hoisted out of the decoder's main layer scan only.
      (config.scan_layers, "scan_layers=True"),
      (
          config.ici_pipeline_parallelism == 1 and config.dcn_pipeline_parallelism == 1,
          "no pipeline parallelism",
      ),
      (
          config.attention not in ("vllm_rpa", "vllm_batched_rpa", "vllm_batched_rpa_long_ctx"),
          "a training attention (not vllm_rpa*)",
      ),
      (not config.parameter_memory_host_offload, "parameter_memory_host_offload=False"),
      (not config.moe_flat_fsdp_weights, "moe_flat_fsdp_weights=False"),
      (not config.prefetch_fsdp_weights, "prefetch_fsdp_weights=False"),
      (not config.moe_fold_expert_scale_into_wo, "moe_fold_expert_scale_into_wo=False"),
      (not config.enable_batch_split, "enable_batch_split=False"),
      (not config.use_batch_split_schedule, "use_batch_split_schedule=False"),
      (not config.save_fsdp_gathered_weights, "save_fsdp_gathered_weights=False"),
      (not config.te_moe_block, "te_moe_block=False"),
      (not config.moe_use_fused_gmm3d, "moe_use_fused_gmm3d=False"),
      (not (config.weight_sparsity_n and config.weight_sparsity_m), "weight_sparsity_n/m unset"),
      (
          not (
              config.quantization
              and not config.use_qwix_quantization
              and not is_module_unquantized(config, "routed_experts")
          ),
          "unquantized routed_experts (quantization='' or routed_experts in unquantized_modules)",
      ),
  ]
  if mode in ("gather8", "gather8_vmem"):
    requirements += [
        (config.sparse_matmul, "sparse_matmul=True"),
        (not config.moe_fsdp_use_two_stage_all_gather, "moe_fsdp_use_two_stage_all_gather=False"),
        (
            not (config.shard_exp_on_fsdp or config.use_2d_fsdp_sharding or config.shard_embed_moe_on_fsdp),
            "the default expert-weight sharding (shard_exp_on_fsdp, use_2d_fsdp_sharding, shard_embed_moe_on_fsdp off)",
        ),
        (not config.moe_wo_fsdp_on_mlp, "moe_wo_fsdp_on_mlp=False"),
        (
            not (
                config.moe_pin_sparse_core_all_gathers
                or (
                    config.moe_pin_sparse_core_fsdp_all_gathers
                    and not config.moe_pin_sparse_core_fsdp_all_gathers_fwd_only
                )
            ),
            "no SparseCore-pinned expert-weight gathers in the backward (fwd_only pinning is fine)",
        ),
        (not config.gather_scanned_kernels_once, "gather_scanned_kernels_once=False"),
        (config.expert_replicas_per_device == 0, "expert_replicas_per_device=0"),
    ]
  if mode == "gather8_vmem":
    # hardware='cpu' falls back to 'gather8' (bit-identical) since its jax.lax.ragged_dot path takes dense weights.
    requirements += [
        (config.hardware not in ("gpu", "gpu_multiprocess"), "TPU or CPU hardware (Tokamax GMM v2)"),
        (config.use_tokamax_gmm and config.use_gmm_v2, "use_tokamax_gmm=True and use_gmm_v2=True"),
        (not config.use_gmm_v2_heuristic_tiling, "use_gmm_v2_heuristic_tiling=False"),
        (not config.moe_gmm_v2_tail_chunks, "moe_gmm_v2_tail_chunks=False"),
        (config.num_moe_emb_chunks == 0, "num_moe_emb_chunks=0"),
        (not config.use_te_grouped_gemm, "use_te_grouped_gemm=False"),
        (
            not config.quantization and not config.use_qwix_quantization,
            "unquantized MoE (quantization='' and use_qwix_quantization=False)",
        ),
        (not config.moe_tc_ragged_3d_gmm, "moe_tc_ragged_3d_gmm=False"),
        (not config.moe_tc_ragged_3d_dispatch, "moe_tc_ragged_3d_dispatch=False"),
        (not config.moe_accumulate_chunk_wgrad, "moe_accumulate_chunk_wgrad=False"),
    ]
  _reject_unless(f"moe_fp8_fake_quant_hoist={mode!r}", requirements)


def _mesh_axis_parallelism(config: Any, axis: str) -> tuple[int, int]:
  """Returns `(ici, dcn)` parallelism for `axis`, preferring `mesh_axes` + `ici/dcn_parallelism`."""
  mesh_axes = tuple(config.mesh_axes or ())
  if axis in mesh_axes:
    idx = mesh_axes.index(axis)
    ici = tuple(config.ici_parallelism or ())
    dcn = tuple(config.dcn_parallelism or ())
    ici_val = int(ici[idx]) if idx < len(ici) else getattr(config, f"ici_{axis}_parallelism", 1)
    dcn_val = int(dcn[idx]) if idx < len(dcn) else getattr(config, f"dcn_{axis}_parallelism", 1)
  else:
    ici_val = getattr(config, f"ici_{axis}_parallelism", 1)
    dcn_val = getattr(config, f"dcn_{axis}_parallelism", 1)
  return (1 if ici_val is None else int(ici_val)), (1 if dcn_val is None else int(dcn_val))


def _k_axis_splits(config: Any, axes: set[str]) -> list[str]:
  """Lists non-unit ICI/DCN parallelism entries for `axes` (including `-1` auto-fill)."""
  splits: list[str] = []
  for axis in sorted(axes):
    ici_val, dcn_val = _mesh_axis_parallelism(config, axis)
    if ici_val != 1:
      splits.append(f"ici_{axis}_parallelism={ici_val}")
    if dcn_val != 1:
      splits.append(f"dcn_{axis}_parallelism={dcn_val}")
  return splits


def _moe_k_axes(config: Any, logical: str, *, include_eval: bool = False) -> set[str]:
  """Returns physical mesh axes that can shard a routed-expert K dim (`activation_embed_moe` or `mlp_no_fsdp`)."""
  is_tp_as_ep = config.custom_mesh_and_rule in (CustomRule.TP_AS_EP, CustomRule.TP_AS_EP.value)
  if logical == "activation_embed_moe":
    axes = set() if is_tp_as_ep else {"tensor"}
  else:
    axes = {"tensor_sequence", "autoregressive"} if is_tp_as_ep else {"tensor", "tensor_sequence", "autoregressive"}
  axes.update(axes_for_logical(config.logical_axis_rules or [], logical))
  if include_eval and config.logical_axis_rules_for_eval:
    axes.update(axes_for_logical(config.logical_axis_rules_for_eval, logical))
  return axes


def _moe_emb_dim_if_unsharded(config: Any) -> int | None:
  """Returns the routed experts' input dim (wi's K dim) if no mesh axis shards it in sparse_matmul GMMs, else None."""
  if config.use_2d_fsdp_sharding or config.num_moe_emb_chunks > 0:
    return None
  if _k_axis_splits(config, _moe_k_axes(config, "activation_embed_moe")):
    return None
  if config.moe_expert_input_dim > 0:
    return int(config.moe_expert_input_dim)
  if config.emb_dim is not None and config.emb_dim > 0:
    return int(config.emb_dim)
  base, scale = config.base_emb_dim, config.global_parameter_scale
  if base <= 0 or scale <= 0 or scale & (scale - 1):
    return None
  return int(2 ** get_individual_scales(scale)[0] * base)


def _moe_mlp_dim_if_unsharded(config: Any) -> int | None:
  """Returns the routed experts' MLP dim (wo's K dim) if no mesh axis shards it in sparse_matmul GMMs, else None."""
  if config.use_2d_fsdp_sharding:
    return None
  if _k_axis_splits(config, _moe_k_axes(config, "mlp_no_fsdp")):
    return None
  if config.padded_base_moe_mlp_dim is not None and config.padded_base_moe_mlp_dim > 0:
    return int(config.padded_base_moe_mlp_dim)
  if config.moe_mlp_dim is not None and config.moe_mlp_dim > 0:
    return int(config.moe_mlp_dim)
  if config.mlp_dim is not None and config.mlp_dim > 0:
    return int(config.mlp_dim)
  base = config.base_moe_mlp_dim if config.base_moe_mlp_dim > 0 else config.base_mlp_dim
  scale = config.global_parameter_scale
  if base <= 0 or scale <= 0 or scale & (scale - 1):
    return None
  return int(2 ** get_individual_scales(scale)[2] * base)


def _fp8_moe_native_fwd_unsplit_k_requirements(config: Any) -> list[tuple[bool, str]]:
  """Validates that neither wi's K (embed) nor wo's K (MoE MLP) is split by mesh axes or embedding chunks."""
  emb_split = _k_axis_splits(config, _moe_k_axes(config, "activation_embed_moe", include_eval=True))
  mlp_split = _k_axis_splits(config, _moe_k_axes(config, "mlp_no_fsdp", include_eval=True))
  emb_chunks = config.num_moe_emb_chunks
  return [
      (not emb_split, f"an unsplit embed dim, wi's K (got {', '.join(emb_split)})"),
      (not mlp_split, f"an unsplit MoE MLP dim, wo's K (got {', '.join(mlp_split)})"),
      (emb_chunks <= 0, f"num_moe_emb_chunks=0, an unchunked wi K (got {emb_chunks})"),
  ]


def uses_deferred_fp8_token_dispatch(config: Any) -> bool:
  """Returns whether `moe_fp8_native_fwd` consumes ring FP8 dispatch (`Fp8SteTokens`) directly in fused wi GMM."""
  return (
      bool(config.moe_fp8_native_fwd)
      and bool(config.moe_quantize_dispatch_fwd_method)
      and config.moe_gmm_fusion_mode in ("swiglu_fwd_bwd", "full")
      and bool(config.use_ring_of_experts)
      and bool(config.use_ragged_sort)
      and not config.moe_tc_ragged_sort
      and not config.moe_tc_ragged_3d_dispatch
      and config.num_moe_emb_chunks <= 0
      and config.decoder_block != DecoderBlockType.LLAMA4
  )


def _fp8_moe_native_fwd_tile_requirements(config: Any) -> list[tuple[bool, str]]:
  """Tile and MXU column-size rules for `moe_fp8_native_fwd` (multi-K allowed on deferred FP8 or block LHS)."""
  if config.use_gmm_v2_heuristic_tiling:
    return []
  eval_rule = config.custom_mesh_and_rule_for_eval
  eval_axis_rules = config.logical_axis_rules_for_eval
  separate_eval_rules = eval_rule not in (
      None,
      CustomRule.DEFAULT,
      CustomRule.DEFAULT.value,
      config.custom_mesh_and_rule,
  ) or bool(eval_axis_rules and eval_axis_rules != config.logical_axis_rules)
  deferred_wi = uses_deferred_fp8_token_dispatch(config)
  lhs_block_size = int(config.moe_fp8_native_fwd_lhs_block_size)
  reqs: list[tuple[bool, str]] = []
  for dim_name, dim_val, logical, tile_attr, eval_tile_attr, is_deferred in (
      (
          "embed dim",
          _moe_emb_dim_if_unsharded(config),
          "activation_embed_moe",
          "wi_tile_fwd_embed_dim",
          "eval_wi_tile_fwd_embed_dim",
          deferred_wi,
      ),
      (
          "MoE MLP dim",
          _moe_mlp_dim_if_unsharded(config),
          "mlp_no_fsdp",
          "wo_tile_fwd_mlp_dim",
          "eval_wo_tile_fwd_mlp_dim",
          False,
      ),
  ):
    if dim_val is None:
      continue
    # Upstream gmm_v2 dequantizes before matmul (skipping LHS quantization) whenever size_k < mxu_column_size (256).
    reqs.append((dim_val >= 256, f"{dim_name} >= 256 (TPU MXU column size; got {dim_val})"))

    multi_k_align = 128 if is_deferred else lhs_block_size

    def _tile_ok(t: int, dv: int = dim_val, align: int = multi_k_align) -> bool:
      if align > 0:
        return t > 0 and dv % t == 0 and (t == dv or t % align == 0)
      return t == dv

    def _tile_desc(
        attr: str,
        val: int,
        context: str,
        dv: int = dim_val,
        deferred: bool = is_deferred,
        name: str = dim_name,
    ) -> str:
      if deferred:
        return f"{attr} dividing {dv} (and a multiple of 128) for pre-quantized FP8 token dispatch{context} (got {val})"
      if lhs_block_size > 0:
        return (
            f"{attr}={dv} or dividing {dv} as a multiple of moe_fp8_native_fwd_lhs_block_size={lhs_block_size}"
            f"{context} (got {val})"
        )
      return f"{attr}={dv}, the {name} (one K tile){context} (got {val})"

    tile = getattr(config, tile_attr)
    reqs.append((_tile_ok(tile), _tile_desc(tile_attr, tile, "")))
    if separate_eval_rules and not _k_axis_splits(config, set(axes_for_logical(eval_axis_rules or [], logical))):
      eval_tile = getattr(config, eval_tile_attr)
      eval_ctx = " when evaluation uses separate logical axis rules"
      reqs.append((_tile_ok(eval_tile), _tile_desc(eval_tile_attr, eval_tile, eval_ctx)))
  return reqs


def _validate_fp8_moe_native_fwd(config: Any) -> None:
  """Validates `moe_fp8_native_fwd` across MaxTextConfig and RLConfig."""
  if not config.moe_fp8_native_fwd:
    return
  _reject_unless(
      "moe_fp8_native_fwd=True",
      [
          (config.hardware == "tpu", "hardware='tpu' (native FP8 matmuls on TPU Tokamax GMM v2 only)"),
          (config.fp8_moe_fake_quant, "fp8_moe_fake_quant=True (or moe_fake_quant_dtype='fp8')"),
          (
              not is_quantized_weight_dtype(config.weight_dtype),
              f"an unquantized weight_dtype (got {config.weight_dtype!r})",
          ),
          (
              config.moe_fp8_fake_quant_hoist in ("gather8", "gather8_vmem"),
              "moe_fp8_fake_quant_hoist in ('gather8', 'gather8_vmem')",
          ),
          (config.sparse_matmul, "sparse_matmul=True"),
          (config.use_tokamax_gmm and config.use_gmm_v2, "use_tokamax_gmm=True and use_gmm_v2=True"),
          (
              config.moe_gmm_fusion_mode in ("swiglu_fwd_bwd", "full"),
              "moe_gmm_fusion_mode in ('swiglu_fwd_bwd', 'full')",
          ),
          # gmm_v2 heuristic tiling budgets bf16 accumulation for quantized lhs, whereas native forward uses f32.
          (not config.use_gmm_v2_heuristic_tiling, "use_gmm_v2_heuristic_tiling=False"),
          (
              config.mtp_num_layers == 0,
              "mtp_num_layers=0 (MTP layers run outside the decoder's layer scan and lack hoisted gather8 absmax)",
          ),
      ]
      + _fp8_moe_native_fwd_unsplit_k_requirements(config)
      + _fp8_moe_native_fwd_tile_requirements(config),
  )


def _validate_moe_gmm_fusion_mode(config: Any) -> None:
  """Validates `moe_gmm_fusion_mode` prerequisites across MaxTextConfig and RLConfig."""
  mode = config.moe_gmm_fusion_mode
  if mode == "none":
    return
  effective_mlp = (
      config.padded_base_moe_mlp_dim if config.padded_base_moe_mlp_dim is not None else config.moe_mlp_dim
  ) or 0
  mlp_shards = _expert_mlp_dim_shards(config)
  requirements: list[tuple[bool, str]] = [
      (
          config.hardware not in ("gpu", "gpu_multiprocess"),
          "hardware not in ('gpu', 'gpu_multiprocess') (TPU Tokamax GMM v2 only)",
      ),
      (config.prefuse_moe_weights, "prefuse_moe_weights=True"),
      (config.moe_unsliced_prefused_wi, "moe_unsliced_prefused_wi=True"),
      (config.sparse_matmul, "sparse_matmul=True"),
      (config.use_tokamax_gmm, "use_tokamax_gmm=True"),
      (config.use_gmm_v2, "use_gmm_v2=True"),
      (not config.use_gmm_v2_heuristic_tiling, "use_gmm_v2_heuristic_tiling=False"),
      (not config.use_te_grouped_gemm, "use_te_grouped_gemm=False"),
      (not config.te_moe_block, "te_moe_block=False"),
      (not config.mlp_bias, "mlp_bias=False"),
      (config.num_moe_emb_chunks == 0, "num_moe_emb_chunks=0"),
      (
          not config.quantization and not config.use_qwix_quantization,
          "unquantized MoE (quantization='' and use_qwix_quantization=False)",
      ),
      (not config.fp8_moe, "fp8_moe=False"),
      (tuple(config.mlp_activations) == ("silu", "linear"), "mlp_activations=('silu', 'linear')"),
      (config.mlp_activations_limit <= 0.0, "mlp_activations_limit <= 0.0"),
      (
          config.decoder_block not in (DecoderBlockType.GPT_OSS, DecoderBlockType.LLAMA4),
          "decoder_block not in (gpt_oss, llama4)",
      ),
      (not config.moe_use_fused_gmm3d, "moe_use_fused_gmm3d=False"),
      (not config.shard_exp_on_fsdp, "shard_exp_on_fsdp=False"),
      (not config.use_2d_fsdp_sharding, "use_2d_fsdp_sharding=False"),
      (not config.use_batch_split_schedule, "use_batch_split_schedule=False"),
      (not config.moe_flat_fsdp_weights, "moe_flat_fsdp_weights=False"),
      (not config.moe_tc_ragged_3d_gmm, "moe_tc_ragged_3d_gmm=False"),
      (not config.moe_tc_ragged_3d_dispatch, "moe_tc_ragged_3d_dispatch=False"),
      (not config.moe_accumulate_chunk_wgrad, "moe_accumulate_chunk_wgrad=False"),
      (not config.moe_gmm_v2_tail_chunks, "moe_gmm_v2_tail_chunks=False"),
      (config.expert_replicas_per_device == 0, "expert_replicas_per_device=0"),
      (
          config.attention not in ("vllm_rpa", "vllm_batched_rpa", "vllm_batched_rpa_long_ctx"),
          "non-vllm_rpa attention",
      ),
      (mlp_shards == 1, f"unsharded mlp_moe (tensor parallelism = 1, got shards={mlp_shards})"),
      (effective_mlp > 0 and effective_mlp % 128 == 0, f"positive moe_mlp_dim divisible by 128 (got {effective_mlp})"),
      (
          effective_mlp > 0 and config.wi_tile_fwd_mlp_dim >= 2 * effective_mlp,
          f"wi_tile_fwd_mlp_dim >= 2 * moe_mlp_dim ({2 * effective_mlp}; got {config.wi_tile_fwd_mlp_dim}, "
          "set wi_tile_fwd_rhs_buffer_count=2 if needed for VMEM)",
      ),
      _remat_keeps_moe_tensor_requirement(config, "up-projection outputs", _MOE_UP_PROJECTION_REMAT_NAMES),
  ]
  uses_eval_rules = (
      bool(config.logical_axis_rules_for_eval) and config.logical_axis_rules_for_eval != config.logical_axis_rules
  ) or (
      config.custom_mesh_and_rule_for_eval not in (None, CustomRule.DEFAULT, CustomRule.DEFAULT.value)
      and config.custom_mesh_and_rule_for_eval != config.custom_mesh_and_rule
  )
  if uses_eval_rules:
    if config.logical_axis_rules_for_eval:
      eval_mlp_shards = _expert_mlp_dim_shards(config, rules=config.logical_axis_rules_for_eval)
      requirements.append(
          (
              eval_mlp_shards == 1,
              f"unsharded mlp_moe in logical_axis_rules_for_eval (got shards={eval_mlp_shards})",
          )
      )
    requirements.append(
        (
            effective_mlp > 0 and config.eval_wi_tile_fwd_mlp_dim >= 2 * effective_mlp,
            f"eval_wi_tile_fwd_mlp_dim >= 2 * moe_mlp_dim ({2 * effective_mlp}; got "
            f"{config.eval_wi_tile_fwd_mlp_dim}) when custom eval axis rules are active",
        )
    )
  if mode in ("swiglu_fwd_bwd", "full"):
    requirements.extend(
        [
            (
                0 < effective_mlp <= config.wo_tile_dlhs_mlp_dim,
                f"wo_tile_dlhs_mlp_dim >= moe_mlp_dim ({effective_mlp}; got {config.wo_tile_dlhs_mlp_dim})",
            ),
            (not config.moe_tc_ragged_weights_on_activation, "moe_tc_ragged_weights_on_activation=False"),
            (not config.moe_sc_gather_reduce, "moe_sc_gather_reduce=False"),
        ]
    )
  if mode == "full":
    requirements.extend(
        [
            (config.use_ring_of_experts, "use_ring_of_experts=True"),
            (config.use_ragged_sort, "use_ragged_sort=True"),
            (not config.moe_tc_ragged_sort, "moe_tc_ragged_sort=False"),
            _remat_keeps_moe_tensor_requirement(config, "down-projection output", _MOE_DOWN_PROJECTION_REMAT_NAMES),
        ]
    )
  unmet = [req for ok, req in requirements if not ok]
  if unmet:
    raise ValueError(f"moe_gmm_fusion_mode={mode!r} requires: {'; '.join(unmet)}.")


def _validate_moe_tc_kernels(config) -> None:
  """moe_tc_combine / moe_tc_permute only replace the plain sparse_matmul unsort / token gather; reject them elsewhere."""
  for block_field in ("moe_tc_combine_block_tokens", "moe_tc_permute_block_tokens"):
    block_tokens = getattr(config, block_field)
    if block_tokens < 128 or (block_tokens & (block_tokens - 1)) != 0:
      raise ValueError(f"`{block_field}` must be a power of two >= 128, got {block_tokens}.")
  for chunk_field in (
      "moe_tc_combine_expert_chunks",
      "moe_tc_combine_col_chunks",
      "moe_tc_permute_expert_chunks",
      "moe_tc_permute_col_chunks",
  ):
    if getattr(config, chunk_field) < 1:
      raise ValueError(f"`{chunk_field}` must be >= 1, got {getattr(config, chunk_field)}.")
  if (config.moe_tc_combine or config.moe_tc_permute) and config.hardware != "tpu":
    raise ValueError("`moe_tc_combine` and `moe_tc_permute` are only supported on TPU (`hardware=tpu`).")
  for flag, extra in (("moe_tc_combine", ()), ("moe_tc_permute", ("moe_use_direct_token_gather",))):
    if not getattr(config, flag, False):
      continue
    if not getattr(config, "sparse_matmul", False):
      raise ValueError(f"`{flag}=True` requires `sparse_matmul=True`.")
    for required in extra:
      if not getattr(config, required, False):
        raise ValueError(f"`{flag}=True` requires `{required}=True`.")
    if getattr(config, "use_ring_of_experts", False) or getattr(config, "use_ragged_sort", False):
      raise ValueError(f"`{flag}=True` requires `use_ring_of_experts=False` and `use_ragged_sort=False`.")
    if getattr(config, "moe_use_fused_gmm3d", False):
      raise ValueError(f"`{flag}=True` requires `moe_use_fused_gmm3d=False`.")


def _validate_adam_pax_low_memory_options(config: "MaxTextConfig | RLConfig") -> None:
  """Validates the options that only `opt_type=adam_pax_low_memory` honors.

  Also rejects combining `bf16_update_rounding` with `param_update_stochastic_rounding`.
  Shared by `MaxTextConfig` and `RLConfig`.
  """
  if config.bf16_update_rounding != "nearest" and config.opt_type != OptimizerType.ADAM_PAX_LOW_MEMORY:
    raise ValueError(
        f"bf16_update_rounding={config.bf16_update_rounding!r} requires opt_type='adam_pax_low_memory', "
        f"got opt_type={config.opt_type!r}."
    )
  if config.param_update_stochastic_rounding and config.bf16_update_rounding != "nearest":
    raise ValueError(
        f"param_update_stochastic_rounding=True cannot be combined with bf16_update_rounding="
        f"{config.bf16_update_rounding!r}: the update would be rounded twice, and apply-time rounding breaks the "
        "Kahan residual's record of the weight actually reached. Use bf16_update_rounding='stochastic' (in-optimizer "
        "rounding) or param_update_stochastic_rounding=True with bf16_update_rounding='nearest'."
    )
  if config.moe_expert_lr_multiplier != 1.0 and config.opt_type != OptimizerType.ADAM_PAX_LOW_MEMORY:
    raise ValueError(
        f"moe_expert_lr_multiplier={config.moe_expert_lr_multiplier} requires opt_type='adam_pax_low_memory', "
        f"got opt_type={config.opt_type!r}."
    )
  if config.moe_expert_idle_aware_update:
    if config.opt_type != OptimizerType.ADAM_PAX_LOW_MEMORY:
      raise ValueError(f"moe_expert_idle_aware_update requires opt_type='adam_pax_low_memory', got {config.opt_type!r}.")
    if config.scan_layers:
      raise ValueError("moe_expert_idle_aware_update requires scan_layers=False (routed experts must be 3D).")
    if config.moe_flat_fsdp_weights:
      raise ValueError("moe_expert_idle_aware_update requires moe_flat_fsdp_weights=False (routed experts must be 3D).")
    if config.moe_use_fused_gmm3d:
      raise ValueError("moe_expert_idle_aware_update requires moe_use_fused_gmm3d=False (routed experts must be 3D).")
    if config.ici_pipeline_parallelism > 1 or config.dcn_pipeline_parallelism > 1:
      raise ValueError(
          "moe_expert_idle_aware_update is not supported with pipeline parallelism (routed experts must be 3D)."
      )


class MaxTextConfig(
    # Run and Checkpointing
    RunInfo,
    Checkpointing,
    OrbaxStorage,
    EmergencyCheckpointing,
    ElasticTraining,
    # Data Types and Quantization
    DataTypes,
    Quantization,
    # Core Model Architecture
    ModelArchitecture,
    Engram,
    MTP,
    LogitsAndLoss,
    # Attention Mechanisms
    Attention,
    MlaAttention,
    CompressedAttention,
    DeepSeek41,
    MoBa,
    AttentionIndexer,
    Llama4Attention,
    SplashAttention,
    # Mixture of Experts
    MoEGeneral,
    MoEKernels,
    DeepSeekMoE,
    Qwen3Next,
    Qwen3_8FlashNext,
    Ming,
    KimiK3,
    MuseSpark,
    Muir,
    # Parallelism and Layout
    HardwareAndMesh,
    LayoutAndSharding,
    DcnParallelism,
    IciParallelism,
    PipelineParallelism,
    # Training, Optimization, and Fine-Tuning
    RematAndOffload,
    TrainingLoop,
    ManifoldConstrainedHyperConnections,
    DilocoParams,
    Optimizer,
    AdamW,
    AdamPaxLowMemory,
    Muon,
    FineTuning,
    Distillation,
    VLLM,
    # Positional Embeddings
    PositionalEmbedding,
    Rope,
    YarnRope,
    # Dataset Loading and Tokenization
    DatasetGeneral,
    TfdsDataset,
    HfDataset,
    GrainDataset,
    MMapDataset,
    OlmoGrainDataset,
    Tokenizer,
    # Inference
    InferenceGeneral,
    Decoding,
    InferenceLayout,
    InferenceServer,
    InferenceBenchmark,
    PrefixCaching,
    # Development and Debugging
    AOT,
    DevelopmentAndDebugging,
    Profiling,
    HloDump,
    # Metrics and Monitoring
    Metrics,
    Goodput,
    GcpMonitoring,
    Tensorboard,
    ManagedMLDiagnostics,
    # Multimodal
    MultimodalGeneral,
    VisionTower,
    VisionProjector,
    AudioEncoder,
    # Derived
    DerivedValues,
):
  """
  The main configuration object for MaxText.

  This class aggregates all configuration options from modular `BaseModel` classes
  into a single, validated object. It is populated by the `initialize` function.
  Every field is explicitly defined to prevent misconfigurations (`extra='forbid'`).
  """

  dpo: DPO = Field(
      default_factory=DPO,
      description="Configuration for DPO and ORPO alignment algorithms.",
  )
  lora: LoRA = Field(
      default_factory=LoRA,
      description="Configuration for LoRA / QLoRA adapters.",
  )
  model_config = ConfigDict(extra="forbid", protected_namespaces=())

  @model_validator(mode="before")
  @classmethod
  def load_model_specific_defaults(cls, values: dict[str, Any]) -> dict[str, Any]:
    """This method is a no-op because `pyconfig` handles model-specific config loading."""
    return values

  def _validate_check_vma_is_supported(self):
    """Validates that check_vma is used with supported settings."""
    if not self.check_vma:
      return
    if self.shard_mode != ShardMode.AUTO:
      raise ValueError(f"check_vma requires shard_mode='auto', got shard_mode='{self.shard_mode.value}'.")
    if self.use_tokamax_gmm:
      raise ValueError("check_vma is not yet supported with tokamax gmm kernel.")
    if self.use_te_grouped_gemm:
      raise ValueError("check_vma is not yet supported with use_te_grouped_gemm.")
    if self.use_ragged_sort:
      raise ValueError("check_vma is not yet supported with ragged sort kernel.")
    if self.use_ring_of_experts:
      raise ValueError("check_vma is not yet supported with ring of experts.")
    _allowed = {"ici_expert_parallelism", "ici_fsdp_parallelism"}
    active = [name for name in IciParallelism.model_fields if name not in _allowed and getattr(self, name) != 1]
    if active:
      raise ValueError(
          f"check_vma=True only supports ici_expert_parallelism and ici_fsdp_parallelism. "
          f"Found other ICI axes enabled: {active}."
      )

  def validate_moe_dropless_fallback(self):
    """Validates prerequisites for the step-level ('step') and in-layer ('layer') dropless fallback."""
    mode = self.moe_dropless_fallback
    if mode is None:
      return
    prefix = f"moe_dropless_fallback='{mode}'"
    if self.num_experts <= 1:
      raise ValueError(f"{prefix} requires num_experts > 1.")
    if self.te_moe_block or not self.sparse_matmul:
      raise ValueError(f"{prefix} requires sparse_matmul=True and te_moe_block=False.")
    if self.ragged_buffer_factor <= 0:
      raise ValueError(f"{prefix} requires ragged_buffer_factor > 0.0.")
    if (mode == "layer" or self.use_ring_of_experts) and not self.use_ragged_sort:
      raise ValueError(f"{prefix} requires use_ragged_sort=True.")
    if self.num_moe_emb_chunks > 0:
      raise ValueError(f"{prefix} does not support num_moe_emb_chunks > 0.")
    if mode == "layer" and self.use_random_routing:
      # The overflow check re-derives top-k outside permute(); random routing would not reproduce it.
      raise ValueError(f"{prefix} does not support use_random_routing=True.")
    if mode == "step":
      if self.enable_diloco:
        raise ValueError(f"{prefix} is not supported with enable_diloco=True.")
      if self.compiled_trainstep_file:
        raise ValueError(f"{prefix} is not supported with compiled_trainstep_file.")
      if self.selective_host_offload:
        raise ValueError(f"{prefix} is not supported with selective_host_offload=True.")

  def validate_retry_dropless_first_steps_and_first_phase_buffer(self):
    """Validates retry_dropless_first_steps, first_phase_ragged_buffer_factor and the REQUIRED_RBF probe."""
    if self.retry_dropless_first_steps < 0:
      raise ValueError(f"retry_dropless_first_steps must be >= 0 (got {self.retry_dropless_first_steps}).")
    if self.retry_dropless_first_steps > 0 and self.moe_dropless_fallback != "step":
      raise ValueError("retry_dropless_first_steps > 0 requires moe_dropless_fallback='step'.")
    if self.first_phase_ragged_buffer_factor < 0:
      raise ValueError(
          f"first_phase_ragged_buffer_factor must be 0 (off) or > 0 (got {self.first_phase_ragged_buffer_factor})."
      )
    if self.first_phase_ragged_buffer_factor > 0:
      if self.retry_dropless_first_steps <= 0:
        raise ValueError("first_phase_ragged_buffer_factor > 0 requires retry_dropless_first_steps > 0.")
      if self.moe_dropless_fallback != "step":
        raise ValueError("first_phase_ragged_buffer_factor > 0 requires moe_dropless_fallback='step'.")
      if self.ragged_buffer_factor <= 0:
        raise ValueError("first_phase_ragged_buffer_factor > 0 requires ragged_buffer_factor > 0.")
      if self.first_phase_ragged_buffer_factor < self.ragged_buffer_factor:
        raise ValueError(
            f"first_phase_ragged_buffer_factor ({self.first_phase_ragged_buffer_factor}) must be >= "
            f"ragged_buffer_factor ({self.ragged_buffer_factor})."
        )
      if self.te_moe_block:
        raise ValueError("first_phase_ragged_buffer_factor > 0 is not supported with te_moe_block=True.")
    if self.log_required_ragged_buffer_factor:
      if self.te_moe_block:
        raise ValueError("log_required_ragged_buffer_factor=True is not supported with te_moe_block=True.")
      if not self.sparse_matmul:
        raise ValueError("log_required_ragged_buffer_factor=True requires sparse_matmul=True.")
      if self.use_ring_of_experts and not self.use_ragged_sort:
        raise ValueError(
            "log_required_ragged_buffer_factor=True with use_ring_of_experts=True requires use_ragged_sort=True."
        )
      if self.num_moe_emb_chunks > 0:
        raise ValueError("log_required_ragged_buffer_factor=True does not support num_moe_emb_chunks > 0.")

  def validate_expert_replication(self):
    """Validates prerequisites for online hot-expert replication (expert_replicas_per_device > 0)."""
    if self.expert_replicas_per_device <= 0:
      return
    if self.num_experts <= 1:
      raise ValueError("expert_replicas_per_device > 0 requires num_experts > 1.")
    if not self.sparse_matmul:
      raise ValueError("expert_replicas_per_device > 0 requires sparse_matmul=True.")
    if self.te_moe_block:
      raise ValueError("expert_replicas_per_device > 0 is not supported with te_moe_block=True.")
    if self.moe_use_fused_gmm3d:
      raise ValueError("expert_replicas_per_device > 0 is not supported with moe_use_fused_gmm3d=True.")
    if self.use_ring_of_experts:
      raise ValueError(
          "expert_replicas_per_device > 0 is only supported on the ragged all-to-all path (use_ring_of_experts=False)."
      )
    if self.num_moe_emb_chunks > 0:
      raise ValueError("expert_replicas_per_device > 0 does not support num_moe_emb_chunks > 0.")
    if self.mlp_bias:
      raise ValueError("expert_replicas_per_device > 0 does not support mlp_bias=True.")
    if self.moe_accumulate_chunk_wgrad:
      raise ValueError("expert_replicas_per_device > 0 does not support moe_accumulate_chunk_wgrad=True.")
    if self.moe_dropless_fallback is not None:
      raise ValueError(
          "expert_replicas_per_device > 0 does not support moe_dropless_fallback "
          "(the overflow check uses pre-replication logical shard counts)."
      )
    if self.attention in ("vllm_rpa", "vllm_batched_rpa"):
      raise ValueError(f"expert_replicas_per_device > 0 does not support attention={self.attention!r}.")
    for flag_name in (
        "use_batch_split_schedule",
        "shard_exp_on_fsdp",
        "use_2d_fsdp_sharding",
        "moe_flat_fsdp_weights",
    ):
      if getattr(self, flag_name):
        raise ValueError(f"expert_replicas_per_device > 0 does not support {flag_name}=True.")
    te_gmm_quantized = self.te_gmm_quantization not in (
        None,
        TEGroupedGemmQuantizationType.EMPTY,
        TEGroupedGemmQuantizationType.TE_NO_QUANT,
    )
    if self.moe_quant_dtype != MoEQuantDtype.BF16 or te_gmm_quantized:
      raise ValueError(
          f"expert_replicas_per_device > 0 does not support fp8_moe={self.fp8_moe}, "
          f"moe_quant_dtype={self.moe_quant_dtype.value!r} or "
          f"te_gmm_quantization={self.te_gmm_quantization!r}."
      )
    if self.quantization not in (None, QuantizationType.NONE, QuantizationType.TE_NO_QUANT):
      # fp8_moe_fake_quant arrives at sparse_matmul as dense fake-dequantized weights; fp8_full
      # replicates home-quantized codes and per-group scales for tokamax gmm_v2.
      if not (self.quantization == QuantizationType.FP8_FULL and self.use_qwix_quantization):
        raise ValueError(
            "expert_replicas_per_device > 0 only supports quantization='fp8_full' with "
            f"use_qwix_quantization=True, got quantization={self.quantization!r}, "
            f"use_qwix_quantization={self.use_qwix_quantization}."
        )
      if not (self.use_tokamax_gmm and self.use_gmm_v2):
        raise ValueError(
            "expert_replicas_per_device > 0 with quantization='fp8_full' requires "
            "use_tokamax_gmm=True and use_gmm_v2=True (per-group replica weight scales)."
        )
      if self.prefuse_moe_weights:
        raise ValueError(
            "expert_replicas_per_device > 0 with quantization='fp8_full' does not support prefuse_moe_weights."
        )
      if self.weight_sparsity_n and self.weight_sparsity_m:
        raise ValueError("expert_replicas_per_device > 0 with quantization='fp8_full' does not support weight sparsity.")
    if not self.override_logical_axis_rules and not ep_enabled(self):
      raise ValueError("expert_replicas_per_device > 0 requires expert parallelism > 1.")

  def validate_moe_exclude_padding_from_routing(self):
    """Validates that moe_exclude_padding_from_routing is used with an MoE implementation that takes a token mask."""
    if not self.moe_exclude_padding_from_routing:
      return
    if self.num_experts <= 1:
      raise ValueError("moe_exclude_padding_from_routing=True requires num_experts > 1.")
    # These MoE implementations bypass RoutedMoE's routing and take no `token_mask`.
    for setting, unsupported in (
        ("te_moe_block=True", self.te_moe_block),
        ("use_batch_split_schedule=True", self.use_batch_split_schedule),
        ("use_lineage=True", self.use_lineage),
        ("use_m3_model=True", self.use_m3_model),
        ("decoder_block=kimi_linear", self.decoder_block == DecoderBlockType.KIMI_LINEAR),
    ):
      if unsupported:
        raise ValueError(f"moe_exclude_padding_from_routing=True is not supported with {setting}.")

  def validate_moe_log_max_load_ratio(self):
    """Validates that moe_log_max_load_ratio is used with sparse_matmul MoE (RoE ragged or A2A)."""
    if not self.moe_log_max_load_ratio:
      return
    if self.te_moe_block or not self.sparse_matmul:
      raise ValueError("moe_log_max_load_ratio=True requires sparse_matmul=True and te_moe_block=False.")
    if self.use_ring_of_experts and not self.use_ragged_sort:
      raise ValueError("moe_log_max_load_ratio=True with use_ring_of_experts=True requires use_ragged_sort=True.")

  def validate_moe_tc_ragged_sort(self):
    """Validates that moe_tc_ragged_sort is used with the truncated-buffer ring-of-experts ragged sort."""
    if self.moe_tc_ragged_3d_dispatch and not (self.moe_tc_ragged_sort and self.moe_tc_ragged_3d_gmm):
      # The remaining requirements of the 3D dispatch are those of moe_tc_ragged_sort / moe_tc_ragged_3d_gmm below.
      raise ValueError("moe_tc_ragged_3d_dispatch=True requires moe_tc_ragged_sort=True and moe_tc_ragged_3d_gmm=True.")
    # The per-buffer-row routing weights only exist (and are only tagged) on the TC path with weights on activation;
    # otherwise a non-remat moe_tc_routing_checkpoint would be silently ignored.
    if self.moe_tc_routing_checkpoint != RematLocation.REMAT and not (
        self.moe_tc_ragged_sort and self.moe_tc_ragged_weights_on_activation
    ):
      raise ValueError(
          f"moe_tc_routing_checkpoint={RematLocation(self.moe_tc_routing_checkpoint).value} requires"
          " moe_tc_ragged_sort=True and moe_tc_ragged_weights_on_activation=True; use moe_tc_routing_checkpoint=remat."
      )
    if self.moe_tc_window_routing and not self.moe_tc_ragged_sort:
      raise ValueError("moe_tc_window_routing=True requires moe_tc_ragged_sort=True.")
    if not self.moe_tc_ragged_sort:
      return
    if self.hardware in ("gpu", "gpu_multiprocess"):
      raise ValueError(f"moe_tc_ragged_sort=True is not supported on GPU (got hardware={self.hardware!r}).")
    if not self.use_ring_of_experts:
      raise ValueError("moe_tc_ragged_sort=True requires use_ring_of_experts=True.")
    if not self.use_ragged_sort:
      raise ValueError("moe_tc_ragged_sort=True requires use_ragged_sort=True.")
    if self.ragged_buffer_factor <= 0:
      raise ValueError("moe_tc_ragged_sort=True requires ragged_buffer_factor > 0.0.")
    if self.moe_tc_ragged_3d_gmm:
      self._validate_moe_tc_ragged_3d_gmm()

  def _validate_moe_tc_ragged_3d_gmm(self):
    """Validates common prerequisites for keeping the TC-sorted token buffer in 3D for gmm_v2."""
    if not (self.use_tokamax_gmm and self.use_gmm_v2):
      raise ValueError("moe_tc_ragged_3d_gmm=True requires use_tokamax_gmm=True and use_gmm_v2=True.")
    unsupported = ["mlp_bias"] if self.mlp_bias else []
    if self.ici_tensor_parallelism > 1 or self.dcn_tensor_parallelism > 1:
      unsupported.append("tensor parallelism")
    if self.num_moe_emb_chunks > 0:
      unsupported.append("num_moe_emb_chunks > 0")
    if unsupported:
      raise ValueError(f"moe_tc_ragged_3d_gmm=True does not support: {', '.join(unsupported)}.")

  def validate_moe_r2a_tc_sort(self):
    """Validates that moe_r2a_tc_sort is paired with ragged all-to-all and ragged sort."""
    if not self.moe_r2a_tc_sort:
      return
    if not self.use_ragged_sort:
      raise ValueError("moe_r2a_tc_sort=True requires use_ragged_sort=True.")
    if self.use_ring_of_experts:
      raise ValueError("moe_r2a_tc_sort=True requires use_ring_of_experts=False.")
    if self.use_te_grouped_gemm:
      raise ValueError("moe_r2a_tc_sort=True is not supported with use_te_grouped_gemm=True.")
    if self.moe_tc_ragged_3d_gmm:
      self._validate_moe_tc_ragged_3d_gmm()

  def validate_moe_tc_routing_offload_free(self):
    """Validates that moe_tc_routing_offload_free is used where `RoutedMoE.permute` applies it."""
    if not self.moe_tc_routing_offload_free:
      return
    # The routing weights are co-sorted with the packed (expert_id << 20) | slot_idx keys; without the packed
    # sort the TensorCore co-sort never runs and SparseCore still gathers the weights.
    if not self.moe_packed_routing_sort:
      raise ValueError("moe_tc_routing_offload_free=True requires moe_packed_routing_sort=True.")
    if self.use_ring_of_experts and self.use_ragged_sort:
      raise ValueError(
          "moe_tc_routing_offload_free=True does not support use_ring_of_experts=True with use_ragged_sort=True."
      )

  def validate_moe_topk_before_ep_all_gather(self):
    """Validates that moe_topk_before_ep_all_gather is used with ring of experts."""
    if self.moe_topk_before_ep_all_gather and not (self.sparse_matmul and self.use_ring_of_experts):
      raise ValueError("moe_topk_before_ep_all_gather=True requires sparse_matmul=True and use_ring_of_experts=True.")

  def validate_ragged_buffer_factor(self):
    """Validates that ragged_buffer_factor and eval_ragged_buffer_factor are used with supported settings."""
    if self.te_moe_block:
      if 0 < self.ragged_buffer_factor < 1.0 or self.eval_ragged_buffer_factor > 0:
        raise ValueError(
            "te_moe_block=True requires ragged_buffer_factor >= 1.0, or <= 0 for worst-case capacity, "
            "and does not support eval_ragged_buffer_factor > 0."
        )
      return

    if self.ragged_buffer_factor <= 0 and self.eval_ragged_buffer_factor <= 0:
      return  # Not using a ragged buffer factor

    if self.use_ring_of_experts and not self.use_ragged_sort:
      raise ValueError(
          "Ragged buffer factor is currently only supported with:\n"
          "  1. Ragged A2A approach (use_ring_of_experts=False)\n"
          "  2. Ragged sort with ring of experts (use_ring_of_experts=True AND use_ragged_sort=True)"
      )

  def _validate_te_grouped_gemm(self):
    """Validates that use_te_grouped_gemm is not combined with unsupported backends."""
    if not self.use_te_grouped_gemm:
      return
    if not self.sparse_matmul:
      raise ValueError(
          "use_te_grouped_gemm=True requires sparse_matmul=True; the TransformerEngine "
          "grouped GEMM backend is only reachable from the sparse MoE path, so it would "
          "otherwise be silently ignored. Note that some GPU model configs "
          "(e.g. gpu/models/gpt-oss-20b.yml) set sparse_matmul=false."
      )
    if self.megablox:
      raise ValueError(
          "use_te_grouped_gemm=True is not compatible with megablox=True. "
          "Set megablox=False to use the TransformerEngine grouped GEMM backend."
      )
    if self.use_tokamax_gmm:
      raise ValueError(
          "use_te_grouped_gemm=True is not compatible with use_tokamax_gmm=True. "
          "Disable Tokamax GMM to use the TransformerEngine grouped GEMM backend."
      )
    if self.quantization:
      raise ValueError(
          "use_te_grouped_gemm=True does not support quantization yet "
          f"(got quantization={self.quantization!r}). Set quantization=''."
      )
    if self.moe_tc_ragged_sort:
      raise ValueError(
          "use_te_grouped_gemm=True is not compatible with moe_tc_ragged_sort=True: the TensorCore ragged sort "
          "applies routing weights per buffer row, which TE's per-expert grouped GEMM bias cannot carry."
      )
    if self.moe_flat_fsdp_weights:
      raise ValueError(
          "use_te_grouped_gemm=True is not compatible with moe_flat_fsdp_weights=True: the TransformerEngine "
          "grouped GEMM takes 3D [experts, rows, cols] expert weights, not the flat 2D layout."
      )
    # TE v1 grouped GEMM copies group_sizes D2H and stream-syncs inside the FFI.
    # Under a single-process multi-device shard_map that host thread never
    # reaches the collective rendezvous, so the job hangs instead of failing.
    # TE v2 is device-side and safe across multiple local GPUs. Avoid touching
    # JAX devices until a backend is initialized so config parsing does not
    # eagerly initialize CUDA; RoutedMoE.__init__ re-checks once a mesh exists.
    from jax._src import xla_bridge  # pylint: disable=import-outside-toplevel,protected-access

    dist_init = jax.distributed.is_initialized()
    backends_init = dist_init or xla_bridge.backends_are_initialized()
    if backends_init and not self.compile_topology and not self.internal_compile:
      local_count = jax.local_device_count()
      has_gpu = any(d.platform == "gpu" for d in jax.local_devices())
      effective_dtype = te_grouped_gemm_compute_dtype(self.weight_dtype, self.dtype)
      if local_count > 1 and (dist_init or has_gpu):
        if is_te_grouped_gemm_v2_supported(effective_dtype):
          validate_te_grouped_gemm_v2_runtime()
        else:
          raise ValueError(
              "use_te_grouped_gemm=True requires one local device per process "
              f"(got jax.local_device_count()={local_count}) unless TransformerEngine v2 grouped GEMM "
              "is available (unquantized bfloat16 on SM90-SM110 GPUs with cuBLAS 13.3+, or 13.4+ on SM90; "
              f"got effective compute dtype {effective_dtype}). "
              "Launch with one GPU per rank (e.g. SLURM_STEP_GPUS / tools/orchestration/gpu_per_device_run.sh); "
              "do not pass several devices to a single process."
          )
      elif has_gpu and is_te_grouped_gemm_v2_supported(effective_dtype):
        validate_te_grouped_gemm_v2_runtime()

  def _validate_kvcache_quantization(self):
    """Validates that quantize_kvcache is not combined with unsupported attention or cache settings."""
    if not self.kv_quant_axis:
      raise ValueError("`kv_quant_axis` cannot be empty when quantize_kvcache is True.")
    unsupported = []
    if self.use_chunked_prefill:
      unsupported.append("use_chunked_prefill=True")
    if self.use_ragged_attention:
      unsupported.append("use_ragged_attention=True")
    if self.attention_type == "mla" and not self.mla_naive_kvcache:
      unsupported.append("attention_type='mla' with mla_naive_kvcache=False (latent KV cache)")
    if self.moba:
      unsupported.append("moba=True")
    if self.attention_type == "compressed":
      unsupported.append("attention_type='compressed'")
    if self.dtype == DType.FLOAT16:
      # Qwix computes K/V scales and QK^T in the activation dtype; in float16, small scales clamp to 1 and QK^T overflows.
      unsupported.append("dtype='float16'")
    if unsupported:
      raise ValueError(f"quantize_kvcache=True does not support: {', '.join(unsupported)}.")
    if self.attention in ("vllm_rpa", "vllm_batched_rpa"):
      logger.warning(
          "quantize_kvcache=True has no effect with attention=%s, which manages its own KV cache.",
          self.attention,
      )

  def _validate_te_comm_gemm_overlap(self):
    """Validates that te_comm_gemm_overlap is used with supported settings to enable TE Collective GEMM ops."""
    te_has_distributed_env = jax.local_device_count() == 1 and jax.distributed.is_initialized()

    if self.hardware != "gpu_multiprocess" or not te_has_distributed_env:
      raise ValueError(
          "TE Collective GEMM operations are only supported for hardware=gpu_multiprocess with rank per GPU."
      )

    tsp_size = self.ici_tensor_sequence_parallelism * self.dcn_tensor_sequence_parallelism
    tp_size = self.ici_tensor_parallelism * self.dcn_tensor_parallelism

    if tsp_size == 1 or tp_size > 1:
      raise ValueError("TE Collective GEMM operations are only supported for TSP size > 1 and TP size == 1.")

    if not self.quantization.startswith("te_"):
      raise ValueError(
          "TE Collective GEMM operations are only supported for TE quantization recipes (i.e. starting with 'te_')."
      )

  @staticmethod
  def _validate_te_quantized_operands(cfg: Any) -> None:
    """Rejects saving/offloading te_quantized_operands when no TE quantizer emits that checkpoint name."""
    if cfg.te_quantized_operands != "remat" and (
        not cfg.quantization or not cfg.quantization.startswith("te_") or cfg.quantization == "te_no_quant"
    ):
      raise ValueError(
          f"te_quantized_operands={cfg.te_quantized_operands.value!r} requires a TE quantization recipe "
          f"(te_* other than te_no_quant), got quantization={cfg.quantization!r}."
      )

  @staticmethod
  def _validate_gdn_projection_quantization(cfg: Any) -> None:
    """Rejects gdn_in_proj_kernel_order=True without gdn_fp8_projections=True when in_proj_qkvz is quantized."""
    if (
        cfg.gdn_in_proj_kernel_order
        and not cfg.gdn_fp8_projections
        and bool(cfg.quantization)
        and (cfg.use_qwix_quantization or not is_module_unquantized(cfg, "in_proj_qkvz"))
    ):
      raise ValueError(
          "gdn_in_proj_kernel_order=True with gdn_fp8_projections=False is incompatible with quantized "
          "in_proj_qkvz; enable gdn_fp8_projections=True, set quantization='', or exclude 'in_proj_qkvz' "
          "via unquantized_modules with use_qwix_quantization=False."
      )

  def _validate_context_parallel_attention_load_balance(self):
    """Validates attention-local causal load balancing (`context_parallel_attention_load_balance`).

    Unlike `context_parallel_load_balance`, this is legal with GatedDeltaNet context parallelism. The
    DUAL_CHUNK_SWAP permutation is applied to the attention layer's input and undone on its output inside
    `Attention.__call__`, so the GatedDeltaNet recurrence, which needs device order to equal sequence order,
    never sees a reordered tensor.
    """
    HardwareAndMesh.validate_context_parallel_attention_load_balance_order(self)
    HardwareAndMesh.validate_context_parallel_attention_load_balance_hoist_ids(self)
    if not self.context_parallel_attention_load_balance:
      return
    context_parallel_size = HardwareAndMesh.attention_load_balance_context_size(self)
    prefix = "context_parallel_attention_load_balance=True"
    if self.context_parallel_load_balance:
      raise ValueError(
          f"{prefix} requires context_parallel_load_balance=False: the input pipeline would already have "
          "reordered the batch, and the attention layer would reorder it a second time."
      )
    if self.context_parallel_strategy not in ("ring", "all_gather"):
      raise ValueError(
          f"{prefix} supports context_parallel_strategy='ring' or 'all_gather', got "
          f"{self.context_parallel_strategy!r}."
      )
    if context_parallel_size <= 1 or context_parallel_size % 2 != 0:
      raise ValueError(
          f"{prefix} requires an even context parallelism of at least 2, got {context_parallel_size}. Set the "
          "ici/dcn context parallelism sizes explicitly."
      )
    if self.max_target_length % (2 * context_parallel_size) != 0:
      raise ValueError(
          f"{prefix} requires max_target_length ({self.max_target_length}) to be divisible by "
          f"2 * context_parallel_size ({2 * context_parallel_size})."
      )
    if self.attention_type != AttentionType.GLOBAL.value:
      raise ValueError(f"{prefix} supports only attention_type='global', got {self.attention_type!r}.")
    if self.use_indexer:
      raise ValueError(f"{prefix} does not support the sparse indexer mask.")
    # MoBA pools KV chunks and masks them by natural-order positions, which the permuted tokens break.
    if self.moba:
      raise ValueError(f"{prefix} does not support MoBA.")
    # Vision encoder layers (bidirectional, rotary angles from the image grid) keep natural order, but the
    # multimodal decoder inputs (image-token masks, 3D positions) have not been checked under the permutation.
    if self.use_multimodal:
      raise ValueError(f"{prefix} does not support use_multimodal=True.")
    # Only these two kernels build their causal mask from the permutation (the TPU Splash/ring masks) or
    # from positions (dot product). The GPU kernels would apply a plain causal mask to permuted tokens.
    if self.attention not in ("flash", "dot_product"):
      raise ValueError(f"{prefix} supports attention='flash' (TPU) or 'dot_product', got {self.attention!r}.")
    if "gpu" in self.hardware:
      raise ValueError(f"{prefix} is not supported on GPU.")
    if self.shard_mode == ShardMode.EXPLICIT:
      raise ValueError(f"{prefix} does not support shard_mode='explicit'.")

  @staticmethod
  def _validate_tokamax_gdn(
      cfg: Any,
      gdn_context_parallel_size: int,
      *,
      is_packed: bool | None = None,
  ) -> None:
    """Validates Tokamax GatedDeltaNet (`use_tokamax_gdn` / `gdn_two_pass_bf16`) configuration constraints."""
    if cfg.decoder_block not in (DecoderBlockType.QWEN3_NEXT, DecoderBlockType.QWEN3_5):
      if cfg.use_tokamax_gdn:
        raise ValueError("use_tokamax_gdn=True requires a GatedDeltaNet decoder_block ('qwen3_next' or 'qwen3_5').")
      if cfg.gdn_two_pass_bf16:
        raise ValueError("gdn_two_pass_bf16=True requires a GatedDeltaNet decoder_block ('qwen3_next' or 'qwen3_5').")
      return
    if not cfg.use_tokamax_gdn:
      if cfg.gdn_two_pass_bf16:
        raise ValueError("gdn_two_pass_bf16=True requires use_tokamax_gdn=True.")
      return
    if jax.numpy.dtype(cfg.dtype) not in (jax.numpy.bfloat16, jax.numpy.float32):
      raise ValueError(f"use_tokamax_gdn=True requires dtype in ('bfloat16', 'float32'), got {cfg.dtype!r}.")
    if int(cfg.gdn_key_head_dim) < 1 or int(cfg.gdn_key_head_dim) > 256 or int(cfg.gdn_value_head_dim) < 1:
      raise ValueError(
          "use_tokamax_gdn=True requires gdn_key_head_dim in [1, 256] and gdn_value_head_dim >= 1, "
          f"got gdn_key_head_dim={cfg.gdn_key_head_dim}, gdn_value_head_dim={cfg.gdn_value_head_dim}."
      )

    cp_size = int(gdn_context_parallel_size)
    num_k_heads = int(cfg.gdn_num_key_heads)
    if cp_size > 1:
      if cfg.gdn_cp_mode == "head":
        use_head_cp, use_seq_cp = True, False
      elif cfg.gdn_cp_mode == "seq":
        use_head_cp, use_seq_cp = False, True
      else:
        use_head_cp = 1 < cp_size <= min(2, num_k_heads) and (num_k_heads % cp_size == 0)
        use_seq_cp = not use_head_cp
    else:
      use_head_cp, use_seq_cp = False, False

    packed_cfg = bool(cfg.packing) if is_packed is None else bool(is_packed)
    allowed_chunk_sizes = (16, 32, 64, 128) if (packed_cfg or use_seq_cp) else (16, 32, 64, 128, 256, 512)
    if cfg.gdn_chunk_size not in allowed_chunk_sizes:
      mode_suffix = " when sequence packing or sequence-sharded CP is enabled" if (packed_cfg or use_seq_cp) else ""
      raise ValueError(
          f"use_tokamax_gdn=True requires gdn_chunk_size in {allowed_chunk_sizes}{mode_suffix}, "
          f"got {cfg.gdn_chunk_size}."
      )
    if cfg.max_target_length > 0 and int(cfg.max_target_length) % int(cfg.gdn_chunk_size) != 0:
      raise ValueError(
          f"use_tokamax_gdn=True requires max_target_length ({cfg.max_target_length}) to be divisible by "
          f"gdn_chunk_size ({cfg.gdn_chunk_size})."
      )
    if (
        cfg.remat_policy == "custom"
        and (cfg.scan_layers or cfg.scan_layers_per_stage)
        and (
            cfg.gdn == "offload"
            or cfg.gdn_states == "offload"
            or bool({"gdn", "gdn_states", "gdn_chunk_states"} & set(cfg.tensors_to_offload or ()))
        )
    ):
      raise ValueError(
          "use_tokamax_gdn=True does not yet support gdn='offload' or gdn_states='offload' when "
          "remat_policy='custom' and scan_layers=True (or scan_layers_per_stage=True); "
          "use 'remat' or 'device', or set scan_layers=False."
      )
    if use_head_cp:
      if num_k_heads % cp_size != 0:
        raise ValueError(
            f"use_tokamax_gdn=True with head-sharded context parallelism requires gdn_num_key_heads "
            f"({cfg.gdn_num_key_heads}) to be divisible by the GatedDeltaNet context-parallel size ({cp_size})."
        )
      tp_shards = (
          max(1, int(cfg.ici_tensor_parallelism))
          * max(1, int(cfg.dcn_tensor_parallelism))
          * max(1, int(cfg.ici_tensor_sequence_parallelism))
          * max(1, int(cfg.dcn_tensor_sequence_parallelism))
      )
      total_head_shards = tp_shards * cp_size
      if num_k_heads % total_head_shards != 0:
        raise ValueError(
            f"use_tokamax_gdn=True with head-sharded context parallelism requires gdn_num_key_heads "
            f"({cfg.gdn_num_key_heads}) to be divisible by total GatedDeltaNet head shards "
            f"({total_head_shards} = tensor_parallelism {tp_shards} * context_parallelism {cp_size})."
        )
      if cfg.max_target_length > 0 and int(cfg.max_target_length) % cp_size != 0:
        raise ValueError(
            f"use_tokamax_gdn=True with head-sharded context parallelism requires max_target_length "
            f"({cfg.max_target_length}) to be divisible by the GatedDeltaNet context-parallel size ({cp_size})."
        )
      if cfg.gdn_in_proj_kernel_order:
        raise ValueError(
            "gdn_in_proj_kernel_order=True is incompatible with head-sharded GDN context parallelism "
            "(active when use_tokamax_gdn=True resolves to head-sharded CP)."
        )
    elif use_seq_cp:
      active_cp_knobs = sum(
          int(int(x) > 1)
          for x in (
              cfg.ici_context_parallelism,
              cfg.dcn_context_parallelism,
              cfg.ici_context_usp_ulysses_parallelism,
              cfg.dcn_context_usp_ulysses_parallelism,
          )
      )
      if active_cp_knobs > 1:
        raise ValueError(
            "use_tokamax_gdn=True with sequence-sharded context parallelism supports at most one active "
            "context-parallel mesh axis among (ici_context_parallelism, dcn_context_parallelism, "
            "ici_context_usp_ulysses_parallelism, dcn_context_usp_ulysses_parallelism), got "
            f"({cfg.ici_context_parallelism}, {cfg.dcn_context_parallelism}, "
            f"{cfg.ici_context_usp_ulysses_parallelism}, {cfg.dcn_context_usp_ulysses_parallelism})."
        )
      if int(cfg.gdn_key_head_dim) % 128 != 0 or int(cfg.gdn_value_head_dim) % 128 != 0:
        raise ValueError(
            "use_tokamax_gdn=True with sequence-sharded context parallelism requires gdn_key_head_dim and "
            "gdn_value_head_dim to be multiples of 128, got "
            f"gdn_key_head_dim={cfg.gdn_key_head_dim}, gdn_value_head_dim={cfg.gdn_value_head_dim}."
        )
      min_seq_multiple = cp_size * int(cfg.gdn_chunk_size)
      if cfg.max_target_length > 0 and int(cfg.max_target_length) % min_seq_multiple != 0:
        raise ValueError(
            f"use_tokamax_gdn=True with sequence-sharded context parallelism requires max_target_length "
            f"({cfg.max_target_length}) to be divisible by context_parallel_size * gdn_chunk_size "
            f"({cp_size} * {cfg.gdn_chunk_size} = {min_seq_multiple})."
        )

  def _validate_usp_context_parallelism(self):
    """Validates the USP (Ulysses over ring) context parallelism configuration."""
    if self.context_parallel_strategy != "usp":
      if self.ici_context_usp_ulysses_parallelism != 1 or self.dcn_context_usp_ulysses_parallelism != 1:
        raise ValueError(
            "ici/dcn_context_usp_ulysses_parallelism was specified, but is only supported when "
            "context_parallel_strategy='usp'."
        )
      return
    if self.hardware != "tpu":
      raise ValueError("USP context parallelism (context_parallel_strategy='usp') is only supported on TPU.")
    if self.context_sharding != "context":
      raise ValueError("TPU USP attention requires context_sharding='context'.")
    usp_sequence_axes = (self.context_sharding, self.ulysses_context_sharding)
    for usp_axis in usp_sequence_axes:
      if usp_axis not in self.mesh_axes:
        raise ValueError(f"TPU USP attention requires mesh axis '{usp_axis}' in mesh_axes.")
    if infer_cp_axes(self.logical_axis_rules) != usp_sequence_axes:
      raise ValueError(
          f"TPU USP attention requires activation_length to map to {usp_sequence_axes} in logical_axis_rules."
      )
    if infer_cp_axes(self.logical_axis_rules_for_eval) != usp_sequence_axes:
      raise ValueError(
          f"TPU USP attention requires activation_length to map to {usp_sequence_axes} in logical_axis_rules_for_eval."
      )
    usp_ring_size = self.ici_context_parallelism
    usp_ulysses_size = self.ici_context_usp_ulysses_parallelism
    if (
        usp_ring_size <= 0
        or usp_ulysses_size <= 0
        or self.dcn_context_parallelism <= 0
        or self.dcn_context_usp_ulysses_parallelism <= 0
    ):
      raise ValueError(
          "TPU USP attention requires explicit positive ici/dcn context parallelism values; "
          "inferred (-1) sizes are not supported."
      )
    if usp_ring_size <= 1:
      raise ValueError("TPU USP attention requires ici_context_parallelism > 1 for the ring dimension.")
    if usp_ulysses_size <= 1:
      raise ValueError("TPU USP attention requires ici_context_usp_ulysses_parallelism > 1 for the Ulysses dimension.")
    if self.dcn_context_parallelism != 1 or self.dcn_context_usp_ulysses_parallelism != 1:
      raise ValueError("TPU USP attention does not support dcn context parallelism yet.")
    if self.attention != "flash":
      raise ValueError("TPU USP attention requires attention=flash.")
    if not self.use_tokamax_splash:
      raise ValueError("TPU USP attention requires use_tokamax_splash=True.")
    if self.use_jax_splash:
      raise ValueError("TPU USP attention requires use_jax_splash=False.")
    if self.use_indexer:
      raise ValueError("TPU USP attention does not support sparse indexer masks.")
    if self.attention_type != "global":
      raise ValueError("TPU USP attention is initially supported only for global causal attention.")
    if self.context_parallel_load_balance and usp_ring_size % 2 != 0:
      raise ValueError(
          "TPU USP attention with context_parallel_load_balance=True requires an even ici_context_parallelism."
      )
    if self.use_ragged_attention:
      raise ValueError("TPU USP attention does not support ragged attention.")
    if self.attention_sink:
      raise ValueError("TPU USP attention does not support attention sinks.")
    if self.use_chunked_prefill:
      raise ValueError("TPU USP attention does not support chunked prefill yet.")
    if self.use_multimodal:
      raise ValueError("TPU USP attention does not support multimodal attention.")
    if self.enable_dropout and self.dropout_rate > 0.0:
      raise ValueError("TPU USP attention does not support dropout yet.")
    if self.dq_reduction_steps not in (0, 3):
      raise ValueError("TPU USP attention requires dq_reduction_steps to be 0 or 3.")
    if self.use_qk_clip:
      raise ValueError("TPU USP attention does not support QK-Clip statistics yet.")
    if self.mtp_num_layers > 0:
      raise ValueError("TPU USP attention does not support multi-token prediction (mtp_num_layers > 0) yet.")
    if self.sa_bwd_dkv_megacore:
      raise ValueError("TPU USP attention does not support sa_bwd_dkv_megacore yet.")
    if self.max_target_length % (usp_ring_size * usp_ulysses_size) != 0:
      raise ValueError(
          "TPU USP attention requires max_target_length "
          f"({self.max_target_length}) to be divisible by the total context parallelism "
          f"({usp_ring_size * usp_ulysses_size})."
      )
    if self.max_target_length % (usp_ring_size * usp_ring_size) != 0:
      raise ValueError("TPU USP attention requires max_target_length to be divisible by ici_context_parallelism squared.")
    if self.num_query_heads % usp_ulysses_size != 0:
      raise ValueError(
          "TPU USP attention requires num_query_heads "
          f"({self.num_query_heads}) to be divisible by ici_context_usp_ulysses_parallelism ({usp_ulysses_size})."
      )
    if self.num_kv_heads == 1:
      raise ValueError("TPU USP attention does not support MQA with ici_context_usp_ulysses_parallelism > 1.")
    if self.num_kv_heads % usp_ulysses_size != 0:
      raise ValueError(
          "TPU USP attention requires num_kv_heads "
          f"({self.num_kv_heads}) to be divisible by ici_context_usp_ulysses_parallelism ({usp_ulysses_size})."
      )

  def validate_mllog(self):
    """
    Warns when MLPerf logging is enabled without evaluation.

    The compliance checker requires at least one eval_accuracy event (REQ: AT_LEAST_ONE in
    common.yaml), so a no-eval run is useful for measuring evaluation overhead on end-to-end
    time but will not pass MLPerf compliance checking.
    """
    if self.enable_mllog and self.eval_interval <= 0:
      max_logging.warning(
          f"enable_mllog=True with eval_interval={self.eval_interval} (<= 0): running without "
          "evaluation. The resulting log will not pass MLPerf compliance (which requires "
          "at least one eval_accuracy event)."
      )

  def validate_splash_diag_skip(self):
    """Validates Tokamax Splash diagonal sub-tile skipping and warns when it cannot take effect."""
    if self.sa_qk_diag_grid < 2 or (self.sa_qk_diag_grid & (self.sa_qk_diag_grid - 1)) != 0:
      raise ValueError(f"sa_qk_diag_grid must be a power of 2 and >= 2, got {self.sa_qk_diag_grid}.")
    if not (self.use_tokamax_splash and (self.sa_qk_diag_skip or self.sa_sv_diag_skip)):
      return
    # Tokamax checks square training blocks when the kernel is built at startup, but `eval_sa_*` blocks are
    # only used under custom eval rules and first traced at the first eval step, so check them here.
    uses_eval_sa_blocks = bool(self.logical_axis_rules_for_eval) and (
        self.logical_axis_rules_for_eval != self.logical_axis_rules
    )
    if uses_eval_sa_blocks and not self.eval_sa_block_q == self.eval_sa_block_kv == self.eval_sa_block_kv_compute:
      raise ValueError(
          "sa_qk_diag_skip/sa_sv_diag_skip with custom eval logical axis rules require square eval blocks "
          "(eval_sa_block_q == eval_sa_block_kv == eval_sa_block_kv_compute); got "
          f"{self.eval_sa_block_q}/{self.eval_sa_block_kv}/{self.eval_sa_block_kv_compute}."
      )
    # The skip only runs when the Splash kernel gets a pure `CausalMask`; otherwise it is silently disabled.
    cp_size = self.ici_context_parallelism * self.dcn_context_parallelism
    strategy = self.context_parallel_strategy.lower()
    if self.attention_type not in (AttentionType.GLOBAL.value, AttentionType.MLA.value):
      reason = f"attention_type={self.attention_type!r} (only 'global' and 'mla' are supported)"
    elif cp_size > 1 and strategy in ("ring", "usp"):
      reason = f"context_parallel_strategy={strategy!r} (ring/USP attention does not use the flags)"
    elif (
        cp_size > 1
        and strategy == "all_gather"
        and (self.context_parallel_load_balance or self.context_parallel_attention_load_balance)
    ):
      reason = "load-balanced all_gather context parallelism (it uses LoadBalancedCausalMask)"
    else:
      return
    max_logging.warning(
        f"sa_qk_diag_skip={self.sa_qk_diag_skip}, sa_sv_diag_skip={self.sa_sv_diag_skip} have no effect with "
        f"{reason}. Diagonal sub-tile skipping requires a pure causal mask."
    )

  def validate_num_moe_emb_chunks(self):
    """
    Validates that num_moe_emb_chunks is used with supported settings.
    """
    if self.num_moe_emb_chunks > 0:
      if not self.use_gmm_v2 or not self.use_ring_of_experts:
        raise ValueError(
            f"num_moe_emb_chunks > 0 requires use_gmm_v2=True and use_ring_of_experts=True. "
            f"Got use_gmm_v2={self.use_gmm_v2}, use_ring_of_experts={self.use_ring_of_experts}."
        )
      # The emb-chunking path (moe_emb_chunking in moe.py) routes per chunk and does not tag its routed input with
      # checkpoint_name("moe_x_sorted"), so a non-remat moe_x_sorted would be silently ignored there.
      if self.moe_x_sorted != RematLocation.REMAT:
        raise ValueError(
            f"moe_x_sorted={RematLocation(self.moe_x_sorted).value} is not supported with num_moe_emb_chunks > 0; "
            "use moe_x_sorted=remat."
        )

  def validate_moe_sc_gather_reduce(self):
    """Rejects moe_sc_gather_reduce on the MoE paths where it would have no effect."""
    if self.moe_sc_gather_reduce:
      if not self.sparse_matmul:
        raise ValueError("moe_sc_gather_reduce=True requires sparse_matmul=True.")
      if self.use_ring_of_experts and self.use_ragged_sort:
        raise ValueError(
            "moe_sc_gather_reduce=True has no effect with use_ring_of_experts=True and use_ragged_sort=True."
        )
      if self.moe_use_fused_gmm3d:
        raise ValueError("moe_sc_gather_reduce=True has no effect with moe_use_fused_gmm3d=True.")
      # moe.py takes the moe_sc_gather_reduce token gather and plain-sum combine before the TensorCore kernels.
      if self.moe_tc_permute or self.moe_tc_combine:
        raise ValueError("moe_sc_gather_reduce=True cannot be combined with moe_tc_permute or moe_tc_combine.")
      # The kernel needs 2 * k to divide the SparseCore lane count (16 on TPU7x).
      if self.num_experts_per_tok not in (1, 2, 4, 8):
        max_logging.warning(
            f"moe_sc_gather_reduce: num_experts_per_tok={self.num_experts_per_tok} is not supported by the SparseCore"
            " gather-reduce kernel (top-k 1, 2, 4 or 8), so both top-k sums run on the TensorCore."
        )

  def validate_moe_quantize_token_all_gather(self):
    """Validates that moe_quantize_token_all_gather is used with supported settings."""
    if self.moe_quantize_token_all_gather:
      if not self.sparse_matmul:
        raise ValueError("moe_quantize_token_all_gather=True requires sparse_matmul=True.")
      # Token quantized AG is implemented in Ring of Experts (roe_ag_and_route);
      # standard EP uses ragged all-to-all where no token all-gather occurs.
      if not self.use_ring_of_experts:
        raise ValueError("moe_quantize_token_all_gather=True requires use_ring_of_experts=True.")
      # Only Tokamax GMM v2 accepts QArray lhs (unwraps .qvalue and rescales
      # output with .scale); other backends crash or drop activation scales.
      if not self.use_gmm_v2:
        raise ValueError("moe_quantize_token_all_gather=True requires use_gmm_v2=True.")
      # Embedding chunking slices along the contracting dimension and re-executes
      # routing collectives per chunk; not supported with token quantization.
      if self.num_moe_emb_chunks > 0:
        raise ValueError("moe_quantize_token_all_gather=True does not support num_moe_emb_chunks > 0.")
      # Both static (fixed) per-tensor scaling and dynamic (absmax) per-token
      # scaling are supported: dynamic scales are gathered alongside token payloads.
      act_cal_method, *act_cal_args = self.act_quantization_calibration_method.lower().split(",")
      if self.quantization == "" or act_cal_method not in ("fixed", "absmax"):
        raise ValueError(
            "moe_quantize_token_all_gather=True requires quantization to be"
            " specified and act_quantization_calibration_method to be fixed"
            f" or absmax, got {self.act_quantization_calibration_method!r}."
        )
      # The absmax STE backward passes the gradient of every element through, which is exact only
      # when nothing is clipped, i.e. the absmax scale factor is >= 1.
      if act_cal_method == "absmax" and act_cal_args and float(act_cal_args[0]) < 1.0:
        raise ValueError(
            "moe_quantize_token_all_gather=True with absmax calibration requires a scale"
            f" factor >= 1.0 (no clipping), got {self.act_quantization_calibration_method!r}."
        )

  def validate_moe_quantize_combine_bwd_method(self):
    """Validates moe_quantize_combine_bwd_method on the ring of experts EP all-gather.

    Without ring of experts the knob quantizes the EP ragged all-to-all and is validated by
    validate_moe_quantize_a2a_methods.
    """
    if self.moe_quantize_combine_bwd_method and self.use_ring_of_experts:
      method = self.moe_quantize_combine_bwd_method
      try:
        scaling, _, fmt = parse_a2a_quant_method(method)
        # The ring's quantized all-gather (moe._all_gather_quantized_payload) implements these two scalings only
        # (round-to-nearest-even; stochastic rounding `_sr` is ragged all-to-all only).
        if scaling not in ("rowwise", "fixed") or (fmt is not None and fmt.endswith("_sr")):
          raise ValueError(f"method {method!r} is not implemented on the ring of experts all-gather")
      except ValueError as e:
        raise ValueError(
            f"Unsupported moe_quantize_combine_bwd_method: '{method}' with use_ring_of_experts=True. "
            f"Supported options: {_ROE_COMBINE_BWD_SUPPORTED}."
        ) from e
      MaxTextConfig._warn_fixed_bwd_with_manual_gradient_accumulation(  # pylint: disable=protected-access
          self, {"moe_quantize_combine_bwd_method": method}
      )

  def _warn_fixed_bwd_with_manual_gradient_accumulation(self, bwd_knobs: dict[str, str]):
    """Warns when a backward-leg knob uses a static 'fixed' scale under manual gradient accumulation."""
    if self.gradient_accumulation_steps <= 1 or self.use_tunix_gradient_accumulation:
      return
    fixed = [f"{k}={v!r}" for k, v in bwd_knobs.items() if v and parse_a2a_quant_method(v)[0] == "fixed"]
    if fixed:
      max_logging.warning(
          f"{', '.join(fixed)}: with manual gradient accumulation (gradient_accumulation_steps="
          f"{self.gradient_accumulation_steps} > 1, use_tunix_gradient_accumulation=False) loss_fn differentiates the"
          " unnormalized xent_sum, so the backward cotangents scale up by the token count per step (~total_weights)"
          " and a tight 'fixed,<bound>' silently saturates the gradients. Scale the bound accordingly or use 'rowwise'."
      )

  @staticmethod
  def _validate_a2a_quant_method(knob: str, method: str) -> tuple[str, float | int | None, str | None]:
    """Validates one EP ragged all-to-all quantization method, on any leg, with the parser layers/moe.py uses.

    Returns:
      (scaling, param, fmt): ('rowwise', None, fmt), ('block', block_size, fmt), or ('fixed', bound, fmt).
    """
    try:
      return parse_a2a_quant_method(method)
    except A2aQuantMethodNotImplementedError as e:
      raise ValueError(
          f"{knob}={method!r} is not implemented on the EP ragged all-to-all. Supported: {A2A_QUANT_SUPPORTED}."
      ) from e
    except ValueError as e:
      raise ValueError(
          f"Unsupported {knob}={method!r} on the EP ragged all-to-all. Supported: {A2A_QUANT_SUPPORTED}."
      ) from e

  def validate_moe_quantize_a2a_methods(self):
    """Validates per-leg FP8 collective quantization knobs on EP ragged all-to-all and ring-of-experts."""
    if self.moe_quantize_a2a_pack_scales and self.use_ring_of_experts:
      raise ValueError(
          "moe_quantize_a2a_pack_scales=True applies only to the EP ragged all-to-all and requires"
          " use_ring_of_experts=False."
      )
    if self.use_ring_of_experts:
      if self.moe_quantize_dispatch_bwd_method:
        raise ValueError(
            f"moe_quantize_dispatch_bwd_method={self.moe_quantize_dispatch_bwd_method!r} quantizes the EP ragged"
            " all-to-all and requires use_ring_of_experts=False. With ring of experts use"
            " moe_quantize_dispatch_fwd_method, moe_quantize_combine_fwd_method, moe_quantize_token_all_gather,"
            " or moe_quantize_combine_bwd_method."
        )
      ring_fwd_knobs = {
          name: getattr(self, name)
          for name in ("moe_quantize_dispatch_fwd_method", "moe_quantize_combine_fwd_method")
          if getattr(self, name)
      }
      if not ring_fwd_knobs:
        return
      for knob, method in ring_fwd_knobs.items():
        MaxTextConfig._validate_a2a_quant_method(knob, method)
        scaling, _, fmt = parse_a2a_quant_method(method)
        if scaling != "rowwise" or fmt not in (None, "e4m3"):
          raise ValueError(f"{knob}={method!r} with use_ring_of_experts=True only supports 'rowwise' or 'rowwise@e4m3'.")
      reqs = [
          (self.sparse_matmul, "sparse_matmul=True"),
          (not self.te_moe_block, "te_moe_block=False"),
          (not self.moe_use_fused_gmm3d, "moe_use_fused_gmm3d=False"),
          (not self.enable_batch_split, "enable_batch_split=False"),
          (not self.use_batch_split_schedule, "use_batch_split_schedule=False"),
      ]
      if "moe_quantize_dispatch_fwd_method" in ring_fwd_knobs:
        reqs += [
            (not self.moe_quantize_token_all_gather, "moe_quantize_token_all_gather=False"),
            (not self.moe_tc_ragged_3d_dispatch, "moe_tc_ragged_3d_dispatch=False"),
            (self.num_moe_emb_chunks <= 0, "num_moe_emb_chunks=0"),
            (not self.moe_pin_sparse_core_all_gathers, "moe_pin_sparse_core_all_gathers=False"),
            (not self.moe_pin_sparse_core_ep_all_gathers, "moe_pin_sparse_core_ep_all_gathers=False"),
        ]
      if "moe_quantize_combine_fwd_method" in ring_fwd_knobs:
        reqs.append((not self.moe_combine_bwd_direct_qarray, "moe_combine_bwd_direct_qarray=False"))
      MoEGeneral._reject_unless(", ".join(f"{k}={v!r}" for k, v in ring_fwd_knobs.items()), reqs)
      return

    if self.moe_quantize_a2a_pack_scales and (self.enable_batch_split or self.use_batch_split_schedule):
      raise ValueError(
          "moe_quantize_a2a_pack_scales=True is not supported with enable_batch_split=True or"
          " use_batch_split_schedule=True."
      )
    a2a_knobs = {
        name: getattr(self, name)
        for name in (
            "moe_quantize_dispatch_fwd_method",
            "moe_quantize_combine_fwd_method",
            "moe_quantize_dispatch_bwd_method",
            "moe_quantize_combine_bwd_method",
        )
        if getattr(self, name)
    }
    if not a2a_knobs:
      return
    # Feature dim of each wire: dispatch sends full expert-input rows, combine sends the tensor-parallel shard of them.
    expert_input_dim = self.moe_expert_input_dim if self.moe_expert_input_dim > 0 else self.emb_dim
    if self.custom_mesh_and_rule is CustomRule.TP_AS_EP:
      tp = 1
    elif self.ici_tensor_parallelism == 0 or self.dcn_tensor_parallelism == 0:
      tp = 0
    else:
      tp = resolve_mesh_axes_size(self, ("tensor",))
    for knob, method in a2a_knobs.items():
      scaling, param, fmt = MaxTextConfig._validate_a2a_quant_method(knob, method)
      is_sr = fmt is not None and fmt.endswith("_sr")
      if (scaling == "block" or is_sr) and (self.enable_batch_split or self.use_batch_split_schedule):
        raise ValueError(
            f"{knob}={method!r} is not supported with enable_batch_split=True or use_batch_split_schedule=True."
        )
      if scaling == "block":
        assert isinstance(param, int)
        block_size = param
        if "dispatch" in knob:
          features = expert_input_dim
        elif expert_input_dim is None or tp <= 0 or expert_input_dim % tp != 0:
          features = None
        else:
          features = expert_input_dim // tp
        if features is None or features % block_size != 0:
          raise ValueError(
              f"{knob}={method!r} needs the ragged all-to-all feature dim divisible by {block_size}, got {features}"
              f" (expert input dim {expert_input_dim}"
              f"{'' if 'dispatch' in knob else f' / tensor parallelism {tp}'})."
          )
    # The wire is dequantized right after the collective, so any gmm backend consumes it; te_moe_block has its own EP
    # path that never reaches these collectives.
    requirements = {
        "sparse_matmul=True": self.sparse_matmul,
        "te_moe_block=False": not self.te_moe_block,
    }
    if missing := [req for req, ok in requirements.items() if not ok]:
      raise ValueError(f"{', '.join(f'{k}={v!r}' for k, v in a2a_knobs.items())} requires {', '.join(missing)}.")
    if not self.quantization:
      max_logging.log(
          f"WARNING: {', '.join(a2a_knobs)} quantizes the EP ragged all-to-all payloads to FP8 while"
          " quantization='' (BF16 expert matmuls)."
      )
    if self.ici_expert_parallelism * self.dcn_expert_parallelism == 1:
      max_logging.log(
          f"WARNING: {', '.join(a2a_knobs)} has no effect with expert parallelism 1 (no EP ragged all-to-all)."
      )
    MaxTextConfig._warn_fixed_bwd_with_manual_gradient_accumulation(  # pylint: disable=protected-access
        self,
        {
            k: v
            for k, v in a2a_knobs.items()
            if k in ("moe_quantize_combine_bwd_method", "moe_quantize_dispatch_bwd_method")
        },
    )

  def validate_moe_roe_packed_routing_gather(self: "MaxTextConfig | RLConfig"):
    """Packed routing gather replaces the per-chunk local-routing all-gathers in Ring of Experts."""
    if self.moe_roe_packed_routing_gather:
      MoEGeneral._reject_unless(  # pylint: disable=protected-access
          "moe_roe_packed_routing_gather=True",
          [
              (self.sparse_matmul, "sparse_matmul=True"),
              (not self.te_moe_block, "te_moe_block=False"),
              (self.use_ring_of_experts, "use_ring_of_experts=True"),
              (self.moe_topk_before_ep_all_gather, "moe_topk_before_ep_all_gather=True"),
              (not self.use_random_routing, "use_random_routing=False"),
              (self.num_moe_emb_chunks <= 0, "num_moe_emb_chunks <= 0"),
          ],
      )

  def validate_moe_ring_pipeline_and_row_major_rs(self: "MaxTextConfig | RLConfig"):
    """Validates Ring-of-Experts chunk pipeline mode and row-major combine reduce-scatter options."""
    if self.ring_of_experts_row_major_reduce_scatter:
      MoEGeneral._reject_unless(  # pylint: disable=protected-access
          "ring_of_experts_row_major_reduce_scatter=True",
          [
              (self.sparse_matmul, "sparse_matmul=True"),
              (not self.te_moe_block, "te_moe_block=False"),
              (self.use_ring_of_experts, "use_ring_of_experts=True"),
              (not self.moe_combine_bwd_direct_qarray, "moe_combine_bwd_direct_qarray=False"),
          ],
      )
    if self.moe_ring_pipeline_mode != "none":
      reqs = [
          (self.sparse_matmul, "sparse_matmul=True"),
          (not self.te_moe_block, "te_moe_block=False"),
          (self.use_ring_of_experts, "use_ring_of_experts=True"),
          (self.num_moe_token_chunks > 1, "num_moe_token_chunks > 1"),
          (not self.moe_chunk_barrier, "moe_chunk_barrier=False"),
          (not self.moe_tc_ragged_weights_on_activation, "moe_tc_ragged_weights_on_activation=False"),
          (not self.moe_bwd_prequant_before_unsort, "moe_bwd_prequant_before_unsort=False"),
      ]
      if self.moe_ring_pipeline_mode == "software_pipeline":
        reqs.append((self.num_moe_emb_chunks <= 0, "num_moe_emb_chunks <= 0"))
      MoEGeneral._reject_unless(  # pylint: disable=protected-access
          f"moe_ring_pipeline_mode={self.moe_ring_pipeline_mode!r}", reqs
      )

  @staticmethod
  def _apply_dense_grad_reduce(cfg: Any, *, require_rule: bool) -> None:
    """When dense_grad_reduce='all_reduce', drops the 'embed_grad' rule from logical_axis_rules (and _for_eval).

    linears.route_dense_weight_grad routes a dense weight's gradient through a reduce-scatter only under rules that map
    'embed_grad'; without the rule it returns the kernel as is and XLA reduces the gradient without routing barriers.

    Args:
      cfg: the config, edited in place.
      require_rule: refuse 'all_reduce' when logical_axis_rules do not map 'embed_grad' (the key would be a no-op).
    """
    if cfg.dense_grad_reduce == "reduce_scatter":
      if cfg.shard_mode == ShardMode.EXPLICIT and any(
          rule and rule[0] == "embed_grad"
          for attr in ("logical_axis_rules", "logical_axis_rules_for_eval")
          for rule in (getattr(cfg, attr, None) or ())
      ):
        raise ValueError(
            "logical_axis_rules that map 'embed_grad' (cp-as-ep-dense-no-cp, cp-as-ep-dense-fsdp with"
            " dense_grad_reduce='reduce_scatter') require shard_mode='auto'."
        )
      return
    if require_rule and not any(rule and rule[0] == "embed_grad" for rule in (cfg.logical_axis_rules or ())):
      raise ValueError(
          "dense_grad_reduce='all_reduce' requires logical_axis_rules that map 'embed_grad' (custom_mesh_and_rule"
          " cp-as-ep-dense-no-cp or cp-as-ep-dense-fsdp); under other rules the dense-weight gradients are already"
          " reduced without 'embed_grad' routing and the key would change nothing."
      )
    for attr in ("logical_axis_rules", "logical_axis_rules_for_eval"):
      rules = getattr(cfg, attr, None)
      if not rules:
        continue
      setattr(
          cfg,
          attr,
          [rule for rule in rules if not (rule and rule[0] == "embed_grad")],
      )

  @staticmethod
  def _validate_moe_wo_fsdp_on_mlp(cfg: Any, *, require_rule: bool) -> None:
    """Validates `moe_wo_fsdp_on_mlp=True` against incompatible MoE sharding modes, axis rules, and dimensions."""
    if not getattr(cfg, "moe_wo_fsdp_on_mlp", False):
      return
    for flag_name in ("shard_exp_on_fsdp", "use_2d_fsdp_sharding", "use_batch_split_schedule", "moe_flat_fsdp_weights"):
      if getattr(cfg, flag_name, False):
        raise ValueError(f"moe_wo_fsdp_on_mlp=True is incompatible with {flag_name}=True.")
    rules = getattr(cfg, "logical_axis_rules", None) or ()
    if not {"mlp_moe_out", "embed_moe_out"} <= {rule[0] for rule in rules if rule}:
      if require_rule:
        raise ValueError(
            "moe_wo_fsdp_on_mlp=True requires logical_axis_rules that map both 'mlp_moe_out' and 'embed_moe_out'"
            " (e.g. custom_mesh_and_rule='cp-as-ep', 'cp-as-ep-dense-no-cp', or 'cp-as-ep-dense-fsdp')."
        )
      return

    def _axis_shards(mesh_axis: str) -> int | None:
      attr = {"stage": "pipeline", "model": "tensor"}.get(mesh_axis, mesh_axis)
      ici = getattr(cfg, f"ici_{attr}_parallelism", 1)
      dcn = getattr(cfg, f"dcn_{attr}_parallelism", 1)
      if ici <= 0 or dcn <= 0:
        return None
      return int(ici) * int(dcn)

    if getattr(cfg, "num_experts", 1) > 1:
      moe_in_dim = cfg.emb_dim if getattr(cfg, "moe_expert_input_dim", 0) <= 0 else cfg.moe_expert_input_dim
      mesh_axes = set(getattr(cfg, "mesh_axes", ()) or ())
      for dim_name, dim_val, logical_axis in (
          ("moe_mlp_dim", cfg.moe_mlp_dim, "mlp_moe_out"),
          ("moe_expert_input_dim", moe_in_dim, "embed_moe_out"),
      ):
        sizes = [_axis_shards(ax) for ax in axes_for_logical(rules, logical_axis) if ax in mesh_axes]
        if all(s is not None for s in sizes):
          shards = prod(sizes) if sizes else 1
          if dim_val % shards != 0:
            raise ValueError(
                f"moe_wo_fsdp_on_mlp=True requires {dim_name} ({dim_val}) to be divisible by the"
                f" {logical_axis!r} shard count ({shards})."
            )

  @staticmethod
  def _load_mesh_config_from_yaml(rule_value: str) -> dict:
    """Helper to load and parse custom mesh YAML configurations."""
    custom_mesh_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "custom_mesh_and_rule",
        f"{rule_value}.yml",
    )

    if not os.path.exists(custom_mesh_path):
      if __package__:
        try:
          data = pkgutil.get_data(__package__, f"custom_mesh_and_rule/{rule_value}.yml")
        except OSError:
          data = None
        if data is not None:
          return yaml.safe_load(data.decode("utf-8")) or {}
      # ValueError is more semantically correct for validation errors than NotImplementedError
      raise ValueError(f"Custom mesh config file not found at {custom_mesh_path}")

    # Explicitly setting encoding removes the need for the pylint disable comment
    with open(custom_mesh_path, "r", encoding="utf-8") as f:
      return yaml.safe_load(f) or {}

  @model_validator(mode="after")
  def validate_moe_tier2_routing_options(self) -> "MaxTextConfig":
    """Validates cross-mixin requirements for Ring-of-Experts and Tier-2 MoE routing options."""
    self.validate_moe_roe_packed_routing_gather()
    self.validate_moe_ring_pipeline_and_row_major_rs()
    return self

  @model_validator(mode="after")
  def validate_optimizer_device_resident_budget(self) -> "MaxTextConfig":
    """Validates cross-field compatibility of optimizer_device_resident_gib."""
    if self.optimizer_device_resident_gib > 0:
      if not self.optimizer_memory_host_offload:
        raise ValueError(
            "optimizer_device_resident_gib > 0 requires optimizer_memory_host_offload=True (without it every optimizer"
            " leaf is already in device memory)."
        )
      if self.lora.enable_lora:
        raise ValueError("optimizer_device_resident_gib > 0 is not supported with LoRA (lora.enable_lora=True).")
      if self.enable_diloco:
        raise ValueError("optimizer_device_resident_gib > 0 is not supported with DiLoCo (enable_diloco=True).")
      if self.selective_host_offload:
        raise ValueError("optimizer_device_resident_gib > 0 is not supported with selective_host_offload=True.")
      for post_train_name, post_train_enabled in (
          ("use_sft", self.use_sft),
          ("use_dpo", self.use_dpo),
          ("use_grpo", self.use_grpo),
      ):
        if post_train_enabled:
          raise ValueError(f"optimizer_device_resident_gib > 0 is not supported with {post_train_name}=True.")
    return self

  @model_validator(mode="after")
  def validate_dp_sft(self) -> "MaxTextConfig":
    """Fails closed on MaxText settings that violate or are unsupported by record-level DP-SFT."""
    if not self.use_dp_sft:
      return self
    if not self.use_sft:
      raise ValueError("use_dp_sft=True requires use_sft=True.")
    if self.packing:
      raise ValueError(
          "packing=True packs multiple user records into one sequence slot and breaks record-level DP; "
          "set packing=False when use_dp_sft=True."
      )
    if self.use_tunix_gradient_accumulation:
      raise ValueError(
          "use_tunix_gradient_accumulation=True is not supported when use_dp_sft=True; "
          "DP-SFT manages microbatch clipping and accumulation explicitly."
      )
    if not self.lora.enable_lora or self.lora.lora_rank <= 0:
      raise ValueError("use_dp_sft=True requires LoRA enabled (lora.enable_lora=True and lora.lora_rank > 0).")
    if self.optimizer_memory_host_offload:
      raise ValueError("optimizer_memory_host_offload=True is not supported when use_dp_sft=True.")
    if self.training_objective != "causal_lm":
      raise ValueError(
          f"training_objective={self.training_objective!r} is not supported when use_dp_sft=True; "
          "only 'causal_lm' is supported."
      )
    if self.enable_diloco:
      raise ValueError("enable_diloco=True is not supported when use_dp_sft=True.")
    if self.ici_pipeline_parallelism > 1 or self.dcn_pipeline_parallelism > 1:
      raise ValueError("Pipeline parallelism is not supported when use_dp_sft=True.")
    if self.num_vocab_tiling > 1:
      raise ValueError("num_vocab_tiling > 1 is not supported when use_dp_sft=True.")
    if self.use_indexer and self.indexer_loss_scaling_factor > 0.0:
      raise ValueError(
          "Indexer auxiliary loss (use_indexer=True with indexer_loss_scaling_factor > 0) "
          "is not supported when use_dp_sft=True."
      )
    if self.attention != "dot_product":
      raise ValueError(
          f"attention={self.attention!r} is not supported when use_dp_sft=True; set attention='dot_product'."
      )
    if self.shard_mode == ShardMode.EXPLICIT:
      raise ValueError("shard_mode='explicit' is not supported when use_dp_sft=True; use shard_mode='auto'.")
    if self.fused_qkv or self.use_fused_qkv_kernel or self.use_fused_out_kernel:
      raise ValueError(
          "fused_qkv, use_fused_qkv_kernel, and use_fused_out_kernel are not supported when use_dp_sft=True."
      )
    if self.use_m3_model:
      raise ValueError("use_m3_model=True is not supported when use_dp_sft=True.")
    if self.enable_batch_split or self.use_batch_split_schedule:
      raise ValueError(
          "enable_batch_split=True and use_batch_split_schedule=True are not supported when use_dp_sft=True."
      )
    if self.te_moe_block:
      raise ValueError("te_moe_block=True is not supported when use_dp_sft=True.")
    if self.quantization in FP8_QUANTIZATIONS_WITHOUT_GRADIENT_ACCUMULATION:
      raise ValueError(
          f"Stateful delayed-scaling quantization={self.quantization!r} is not supported when use_dp_sft=True."
      )
    if self.z_loss_multiplier != 0.0 or self.mtp_num_layers > 0:
      raise ValueError("z_loss_multiplier != 0 and mtp_num_layers > 0 are not supported when use_dp_sft=True.")
    if self.use_multimodal or self.use_audio:
      raise ValueError("use_multimodal=True and use_audio=True are not supported when use_dp_sft=True.")
    if self.num_experts > 1:
      if self.load_balance_loss_weight != 0.0:
        raise ValueError(
            "Batch-coupled MoE load_balance_loss_weight != 0 violates record-level DP; "
            "set load_balance_loss_weight=0.0 when use_dp_sft=True."
        )
      if self.capacity_factor > 0.0:
        raise ValueError(
            "Token-dropping MoE capacity_factor > 0 couples routing across examples; "
            "use dropless routing (capacity_factor <= 0) when use_dp_sft=True."
        )
      if (
          self.ragged_buffer_factor > 0.0
          or self.eval_ragged_buffer_factor > 0.0
          or self.first_phase_ragged_buffer_factor > 0.0
      ):
        raise ValueError(
            "Token-dropping MoE ragged_buffer_factor > 0 couples routing across examples; "
            "set ragged_buffer_factor, eval_ragged_buffer_factor, and "
            "first_phase_ragged_buffer_factor to <= 0 when use_dp_sft=True."
        )
      if self.routed_bias and self.routed_bias_update_rate > 0.0:
        raise ValueError(
            "Batch-coupled MoE routed_bias updates (routed_bias_update_rate > 0) violate record-level DP; "
            "set routed_bias_update_rate=0.0 when use_dp_sft=True."
        )
    if not math.isfinite(self.dp_epsilon) or self.dp_epsilon <= 0.0:
      raise ValueError(f"dp_epsilon must be finite and > 0 when use_dp_sft=True, got {self.dp_epsilon}.")
    if not math.isfinite(self.dp_delta) or not 0.0 < self.dp_delta < 1.0:
      raise ValueError(f"dp_delta must lie in (0, 1) when use_dp_sft=True, got {self.dp_delta}.")
    if not math.isfinite(self.dp_clip_norm) or self.dp_clip_norm <= 0.0:
      raise ValueError(f"dp_clip_norm must be finite and > 0 when use_dp_sft=True, got {self.dp_clip_norm}.")
    if self.dp_num_bands < 1:
      raise ValueError(f"dp_num_bands must be >= 1 when use_dp_sft=True, got {self.dp_num_bands}.")
    if not math.isfinite(self.dp_expected_participations) or self.dp_expected_participations <= 0.0:
      raise ValueError(
          "dp_expected_participations must be finite and > 0 when use_dp_sft=True, "
          f"got {self.dp_expected_participations}."
      )
    if self.dp_microbatch_size is not None and self.dp_microbatch_size < 1:
      raise ValueError(f"dp_microbatch_size must be >= 1 or None when use_dp_sft=True, got {self.dp_microbatch_size}.")
    if self.dp_expected_batch_size < 0:
      raise ValueError(f"dp_expected_batch_size must be >= 0 when use_dp_sft=True, got {self.dp_expected_batch_size}.")
    if self.dp_noise_seed is not None and self.dp_noise_seed < 0:
      raise ValueError(f"dp_noise_seed must be >= 0 or None when use_dp_sft=True, got {self.dp_noise_seed}.")
    effective_steps = self.learning_rate_schedule_steps if self.steps == -1 else self.steps
    if effective_steps < 1:
      raise ValueError(f"Effective steps must be >= 1 when use_dp_sft=True, got {effective_steps}.")
    if self.dp_num_bands > effective_steps:
      raise ValueError(
          f"dp_num_bands ({self.dp_num_bands}) must be <= effective steps ({effective_steps}) when use_dp_sft=True."
      )
    max_participations = effective_steps // self.dp_num_bands
    if self.dp_expected_participations > max_participations:
      raise ValueError(
          f"dp_expected_participations ({self.dp_expected_participations}) exceeds "
          f"steps // dp_num_bands ({max_participations}) when use_dp_sft=True."
      )
    return self

  @model_validator(mode="after")
  def validate_moe_qwag_sharding(self) -> "MaxTextConfig":
    """Validates the QWAG flags shard_embed_moe_on_fsdp / shard_exp_on_fsdp."""
    method = self.weight_quantization_calibration_method
    if self.shard_embed_moe_on_fsdp and (
        not self.quantization or not (method.lower().startswith("fixed") or method.lower() == "absmax")
    ):
      raise ValueError(
          "shard_embed_moe_on_fsdp requires quantization to be specified and "
          "weight_quantization_calibration_method to be fixed or absmax."
      )
    qwag_flag = moe_qwag_flag(self)
    no_tokamax_flag = moe_qwag_flag(self, require_tokamax=False)
    if no_tokamax_flag and not qwag_flag:
      max_logging.warning(f"{no_tokamax_flag} QWAG needs use_tokamax_gmm=True; using the XLA all-gather.")
    if qwag_flag and self.prefetch_fsdp_weights:
      raise ValueError(f"{qwag_flag} QWAG (fp8_full, {method!r}) does not support prefetch_fsdp_weights.")
    if qwag_flag and method.lower() == "absmax":
      unsupported = []
      if self.use_batch_split_schedule:
        unsupported.append("use_batch_split_schedule")
      if self.num_moe_emb_chunks > 0:
        unsupported.append("num_moe_emb_chunks > 0")
      if self.moe_use_fused_gmm3d:
        # The fused gmm3d kernels take only a static weight scale.
        unsupported.append("moe_use_fused_gmm3d")
      if self.expert_replicas_per_device > 0:
        unsupported.append("expert_replicas_per_device > 0")
      if self.moe_weight_quantization_granularity == "per_expert_channel":
        # Flat shards split experts; the gmm v1 dlhs takes only [1, 1, N] rhs scales, and with ring of experts the
        # gmm can get group sizes for all E experts, which the per-expert dlhs scaling does not handle.
        if self.moe_flat_fsdp_weights:
          unsupported.append("per_expert_channel with moe_flat_fsdp_weights")
        if not self.use_gmm_v2:
          unsupported.append("per_expert_channel with use_gmm_v2=False")
        if self.use_ring_of_experts:
          unsupported.append("per_expert_channel with use_ring_of_experts")
      if unsupported:
        raise ValueError(f"{qwag_flag} with absmax weight calibration does not support {', '.join(unsupported)}.")
    return self

  @model_validator(mode="after")
  def validate_fused_attention_kernels(self) -> "MaxTextConfig":
    """Checks the fused attention kernel flags and the deferred norm reduction against static config.

    `use_fused_qkv_kernel` / `use_fused_out_kernel` fail fast on configs their `Attention` paths reject at trace
    time. `defer_norm_grad_allreduce` is a no-op by design where the post-scan all-reduce does not run
    (unscanned layers, FSDP prefetch, pipeline stages, explicit sharding); it then keeps the regular per-layer
    all-reduce, so this only warns instead of leaving it silent. Sharding-dependent checks (tensor parallelism
    on heads/embed) stay at trace time because they depend on the logical axis rules.
    """
    deferred_norm_blocks = (DecoderBlockType.QWEN3, DecoderBlockType.QWEN3_MOE, DecoderBlockType.DEEPSEEK4)
    # The fused kernels are model-agnostic: they take every model-dependent value (heads, head_dim, QK-norm eps,
    # RoPE timescales, query_pre_attn_scalar) from the `Attention` layer, which rejects unsupported structure
    # (non-RMSNorm QK norm, non-standard RoPE, projection bias, mRoPE / NoPE / vision, TP > 1) at trace time.
    # Only the statically known requirements are checked here.
    for flag in ("use_fused_qkv_kernel", "use_fused_out_kernel"):
      if getattr(self, flag) and self.attention_type in ("mla", "compressed"):
        raise ValueError(f"{flag}=True does not support attention_type={self.attention_type!r}.")
    if self.use_fused_qkv_kernel:
      if not self.use_qk_norm:
        raise ValueError("use_fused_qkv_kernel=True requires use_qk_norm=True (per-head QK RMSNorm).")
      for name in ("fused_qkv", "share_kv_projections", "sa_qproj_bwd_bf16"):
        if getattr(self, name):
          raise ValueError(f"use_fused_qkv_kernel=True does not support {name}=True.")
    if self.defer_norm_grad_allreduce:
      unsupported = []
      if self.decoder_block not in deferred_norm_blocks:
        unsupported.append(f"decoder_block={self.decoder_block!r}")
      if not self.scan_layers:
        unsupported.append("scan_layers=False")
      if self.prefetch_fsdp_weights:
        unsupported.append("prefetch_fsdp_weights=True")
      if self.ici_pipeline_parallelism > 1 or self.dcn_pipeline_parallelism > 1:
        unsupported.append("pipeline parallelism")
      if self.shard_mode != ShardMode.AUTO:
        unsupported.append(f"shard_mode={self.shard_mode!r}")
      if unsupported:
        max_logging.warning(
            "defer_norm_grad_allreduce=True has no effect with "
            + ", ".join(unsupported)
            + "; the norm scale gradients keep the regular per-layer all-reduce (the deferred all-reduce only runs"
            " in the scanned layers of the supported decoder blocks: qwen3, qwen3_moe, deepseek4)."
        )
    return self

  @model_validator(mode="after")
  def validate_qwix_multipass_quantization(self) -> "MaxTextConfig":
    """Validates `quantization=multipass` and its `qwix_*multipass_mode` / `qwix_multipass_tile_size` knobs."""
    modes = (self.qwix_multipass_mode, self.qwix_dlhs_multipass_mode, self.qwix_drhs_multipass_mode)
    if self.quantization != QuantizationType.MULTIPASS:
      if any(modes) or self.qwix_multipass_tile_size is not None:
        raise ValueError(
            "qwix_multipass_mode, qwix_dlhs_multipass_mode, qwix_drhs_multipass_mode and qwix_multipass_tile_size"
            " require quantization='multipass'."
        )
      return self
    if not self.use_qwix_quantization:
      raise ValueError("quantization='multipass' requires use_qwix_quantization=True.")
    if not any(modes):
      raise ValueError(
          "quantization='multipass' requires at least one of qwix_multipass_mode, qwix_dlhs_multipass_mode or"
          " qwix_drhs_multipass_mode."
      )
    # The residual passes already recover the precision that weight-gradient tiling buys single-pass recipes.
    if self.qwix_bwd_weight_grad_tile_count > 1:
      raise ValueError("quantization='multipass' does not support qwix_bwd_weight_grad_tile_count > 1.")
    return self

  def _validate_jax_mx_quantization(self) -> None:
    """Rejects jax_mxfp8 and jax_mxfp4 settings that would silently leave GEMMs unquantized or fail obscurely in JAX."""
    name = QuantizationType(self.quantization).value
    if self.use_qwix_quantization:
      raise ValueError(f"quantization='{name}' does not support use_qwix_quantization=True.")
    if self.shard_mode == ShardMode.EXPLICIT:
      raise ValueError(f"quantization='{name}' does not support shard_mode='explicit'.")
    if self.num_experts > 1:
      raise ValueError(f"quantization='{name}' does not support MoE models (num_experts > 1).")
    if is_fp8_dtype(self.weight_dtype):
      raise ValueError(
          f"quantization='{name}' quantizes the weights itself; weight_dtype must not be fp8, got"
          f" '{DType(self.weight_dtype).value}'."
      )
    if self.hardware not in ("gpu", "gpu_multiprocess"):
      logger.warning(
          "quantization='%s' has native MX kernels on GPU only; on hardware='%s' JAX dequantizes before "
          "each GEMM, so steps are slower than bf16.",
          name,
          self.hardware,
      )

  @model_validator(mode="after")
  def resolve_lm_head_weight_grad_in_kernel_order(self) -> "MaxTextConfig":
    """Resolve the tri-state flag, and reject it where it cannot be honored.

    The transpose it removes only exists under explicit sharding, and on an untied
    model removing it has been a win or a wash on every configuration measured
    (docs/guides/optimization/shard_mode_performance.md section 5) -- on qwen3-8b it
    is the difference between +3.25% and -0.41% against `auto`. So the default is
    "on wherever it can do anything", and writing the flag out is only needed to
    reproduce a measurement.
    """
    if self.lm_head_weight_grad_in_kernel_order is None:
      self.lm_head_weight_grad_in_kernel_order = self.shard_mode == ShardMode.EXPLICIT and not self.logits_via_embedding
    elif self.lm_head_weight_grad_in_kernel_order and self.logits_via_embedding:
      raise ValueError(
          "lm_head_weight_grad_in_kernel_order only applies to the untied LM head, but logits_via_embedding is True."
      )
    return self

  @model_validator(mode="after")
  def resolve_dense_weight_grad_in_kernel_order(self) -> "MaxTextConfig":
    """Resolve the in-loop counterpart of the LM-head flag.

    Same barrier, same shape of fix, same default rule: on wherever it can act.
    The two are independent and additive -- on llama2 at 18 layers, explicit
    costs +1.098% against auto with neither flag, +0.621% with this one alone,
    +0.429% with the LM-head flag alone and +0.005% with both
    (docs/guides/optimization/shard_mode_performance.md section 4.8).
    """
    if self.dense_weight_grad_in_kernel_order is None:
      self.dense_weight_grad_in_kernel_order = self.shard_mode == ShardMode.EXPLICIT
    return self

  @model_validator(mode="after")
  def validate_save_fsdp_gathered_weights(self) -> "MaxTextConfig":
    """Reject the three configurations the gathered-weight residual cannot serve."""
    if self.save_fsdp_gathered_weights and self.quantization:
      raise ValueError("save_fsdp_gathered_weights casts kernels to config.dtype, which is not valid when quantizing.")
    if self.save_fsdp_gathered_weights and is_fp8_dtype(self.weight_dtype):
      # Weight-only fp8 leaves `quantization` unset, so the check above misses it. The hoisted
      # gather casts to config.dtype, which would upcast the kernel before the all-gather -- the
      # opposite of what fp8 weights are for -- and separate it from its kernel_scale.
      raise ValueError(
          "save_fsdp_gathered_weights casts kernels to config.dtype, which discards the fp8 encoding "
          f"of weight_dtype={self.weight_dtype}."
      )
    if self.save_fsdp_gathered_weights and self.parameter_memory_host_offload:
      raise ValueError(
          "save_fsdp_gathered_weights keeps gathered kernels in HBM, which defeats parameter_memory_host_offload."
      )
    return self

  @staticmethod
  def _is_lora_enabled(cfg: Any) -> bool:
    """Returns True when LoRA/QLoRA is enabled on `cfg` (via `cfg.lora.enable_lora` or flat `enable_lora`)."""
    lora = getattr(cfg, "lora", None)
    if isinstance(lora, dict):
      return bool(lora.get("enable_lora", False))
    return bool(getattr(lora, "enable_lora", False) or getattr(cfg, "enable_lora", False))

  @staticmethod
  def validate_ce_bf16_logits_residual(cfg: Any) -> None:
    """Fails a config where `ce_bf16_logits_residual=True` would be inexact or silently do nothing."""
    if not cfg.ce_bf16_logits_residual:
      return
    if not cfg.cast_logits_to_fp32:
      raise ValueError("ce_bf16_logits_residual=True requires cast_logits_to_fp32=True.")
    elif cfg.logits_dot_in_fp32:
      raise ValueError("ce_bf16_logits_residual=True requires logits_dot_in_fp32=False.")
    elif cfg.num_vocab_tiling != 1:
      raise ValueError("ce_bf16_logits_residual=True requires num_vocab_tiling=1.")

  @staticmethod
  def validate_lm_head_fsdp_as_vocab_tp(cfg: Any) -> None:
    """Fails a config where `lm_head_fsdp_as_vocab_tp=True` would replicate untied LM-head/MTP logits."""
    if not cfg.lm_head_fsdp_as_vocab_tp:
      return
    rule_sets = [("logical_axis_rules", cfg.logical_axis_rules or ())]
    if cfg.logical_axis_rules_for_eval and cfg.logical_axis_rules_for_eval != cfg.logical_axis_rules:
      rule_sets.append(("logical_axis_rules_for_eval", cfg.logical_axis_rules_for_eval))

    mesh_axes_list = list(cfg.mesh_axes or ())
    axis_to_idx = {ax: idx for idx, ax in enumerate(mesh_axes_list)}
    num_slices = cfg.num_slices if cfg.num_slices is not None and cfg.num_slices > 0 else 0
    total_devices = cfg.num_target_devices if cfg.num_target_devices is not None and cfg.num_target_devices > 0 else 0
    ici_devices = (
        total_devices // num_slices if total_devices > 0 and num_slices > 0 and total_devices % num_slices == 0 else 0
    )
    if cfg.num_target_devices is None and cfg.compile_topology and cfg.compile_topology_num_slices > 0:
      try:
        spec = accelerator_to_spec_map.get_system_characteristics(cfg.compile_topology)
        ici_devices = int(spec.devices_per_slice)
        num_slices = int(cfg.compile_topology_num_slices)
      except ValueError:
        pass

    def _resolve_vals(vals: Any, target: int) -> tuple[int, ...]:
      seq = tuple(vals or ())
      if len(seq) != len(mesh_axes_list):
        return ()
      if target <= 0 or seq.count(-1) != 1 or any(v <= 0 for v in seq if v != -1):
        return seq
      specified = prod(v for v in seq if v != -1)
      return (
          tuple(target // specified if v == -1 else v for v in seq) if specified > 0 and target % specified == 0 else seq
      )

    ici = _resolve_vals(cfg.ici_parallelism, ici_devices)
    dcn = _resolve_vals(cfg.dcn_parallelism, num_slices)

    def _is_active(axis: str) -> bool:
      idx = axis_to_idx.get(axis)
      if idx is None:
        return False
      ici_val = ici[idx] if ici else 1
      dcn_val = dcn[idx] if dcn else 1
      return ici_val not in (0, 1) or dcn_val not in (0, 1)

    active_fsdp = tuple(ax for ax in ("fsdp", "fsdp_transpose") if _is_active(ax))
    required = ("activation_embed_and_logits_batch_no_fsdp", "activation_vocab_fsdp", "vocab_fsdp")
    tp_axes = ("tensor", "tensor_sequence", "autoregressive")
    for rule_field, rules in rule_sets:
      rule_keys = {rule[0] for rule in rules if rule}
      missing = [name for name in required if name not in rule_keys]
      if missing:
        raise ValueError(
            f"lm_head_fsdp_as_vocab_tp=True requires {rule_field} to define {missing}; custom or overridden "
            "axis rule sets must define them so untied LM-head/MTP logits and dense one-hot targets are not replicated."
        )
      logits_batch, logits_length, logits_vocab = _resolve_logical_spec(
          ("activation_embed_and_logits_batch_no_fsdp", "activation_length", "activation_vocab_fsdp"), rules
      )
      kernel_embed, kernel_vocab = _resolve_logical_spec(("embed_vocab_replicated", "vocab_fsdp"), rules)
      base_batch, _, base_vocab = _resolve_logical_spec(
          ("activation_embed_and_logits_batch", "activation_length", "activation_vocab"), rules
      )
      _, base_kernel_vocab = _resolve_logical_spec(("embed_vocab", "vocab"), rules)
      for name, mapped in (
          ("activation_embed_and_logits_batch_no_fsdp", logits_batch),
          ("embed_vocab_replicated", kernel_embed),
      ):
        conflicting = [ax for ax in active_fsdp if ax in mapped]
        if conflicting:
          raise ValueError(
              f"lm_head_fsdp_as_vocab_tp=True forbids active FSDP mesh axes {conflicting} in {rule_field} "
              f"{name} because they conflict with vocab-parallel sharding."
          )
      for name, mapped in (("activation_vocab_fsdp", logits_vocab), ("vocab_fsdp", kernel_vocab)):
        uncovered = [ax for ax in active_fsdp if ax not in mapped]
        if uncovered:
          raise ValueError(
              f"lm_head_fsdp_as_vocab_tp=True requires {rule_field} {name} to cover active FSDP "
              f"mesh axes {uncovered}, got {list(mapped)}."
          )
      for base_mapped, name, mapped in (
          (base_vocab, "activation_vocab_fsdp", logits_vocab),
          (base_kernel_vocab, "vocab_fsdp", kernel_vocab),
      ):
        dropped_tp = [ax for ax in base_mapped if ax in tp_axes and _is_active(ax) and ax not in mapped]
        if dropped_tp:
          raise ValueError(
              f"lm_head_fsdp_as_vocab_tp=True requires {rule_field} {name} to preserve active TP "
              f"mesh axes {dropped_tp}, got {list(mapped)}."
          )
      dropped_batch = [
          ax
          for ax in base_batch
          if ax not in ("fsdp", "fsdp_transpose")
          and ax not in logits_length
          and ax not in logits_vocab
          and _is_active(ax)
          and ax not in logits_batch
      ]
      if dropped_batch:
        raise ValueError(
            f"lm_head_fsdp_as_vocab_tp=True requires {rule_field} activation_embed_and_logits_batch_no_fsdp to "
            f"preserve active non-FSDP batch axes {dropped_batch} from activation_embed_and_logits_batch."
        )

  @staticmethod
  def validate_query_proj_kernel_gather_once(cfg: Any) -> None:
    """Fails a config on which query_proj_kernel_gather_once would not remove an all-gather from the backward.

    The option makes the attention query projection reuse the remat replay's gathered kernel for its input gradient.
    That saves an all-gather only if the projection is the unquantized, unfused query DenseGeneral of
    layers/attentions.py, its kernel is sharded on the embed dimension, and the backward replays it; the program is
    verified to change in nothing else only with the kernel's other dimensions replicated. Shared by MaxTextConfig and
    RLConfig (RLConfig does not inherit MaxTextConfig's validators). A parallelism left at -1 (filled in when the mesh
    is built) counts as possibly sharded.
    """
    if not getattr(cfg, "query_proj_kernel_gather_once", False):
      return
    prefix = "query_proj_kernel_gather_once=True"

    def sharded(mesh_axes):
      return any(
          getattr(cfg, f"{mesh}_{axis}_parallelism", 1) not in (0, 1) for axis in mesh_axes for mesh in ("ici", "dcn")
      )

    if cfg.attention_type in (
        AttentionType.MLA.value,
        AttentionType.COMPRESSED.value,
    ):
      raise ValueError(
          f"{prefix} applies to the query projection of layers/attentions.py; attention_type={cfg.attention_type!r}"
          " builds its own query projections, which it does not change."
      )
    if cfg.fused_qkv:
      raise ValueError(f"{prefix} requires fused_qkv=False: the fused qkv projection has no separate query kernel.")
    if getattr(cfg, "use_fused_qkv_kernel", False):
      raise ValueError(
          f"{prefix} requires use_fused_qkv_kernel=False: the fused qkv kernel runs its own query projection."
      )
    if cfg.quantization is not None and cfg.quantization != QuantizationType.NONE:
      raise ValueError(
          f"{prefix} requires quantization='': a quantized projection runs its own dot_general, got"
          f" quantization={cfg.quantization!r}."
      )
    if MaxTextConfig._is_lora_enabled(cfg):
      raise ValueError(
          f"{prefix} is not supported with LoRA (lora.enable_lora=True): Qwix LoRA intercepts dot_general with"
          " closed-over adapter parameters that cannot differentiate through _dot_general_reusing_gathered_kernel's"
          " custom VJP."
      )
    if cfg.shard_mode == ShardMode.EXPLICIT:
      raise ValueError(f"{prefix} requires shard_mode='auto'.")
    if cfg.ici_context_autoregressive_parallelism > 1:
      raise ValueError(
          f"{prefix} has nothing to gather with ici_context_autoregressive_parallelism > 1: the query kernel is"
          " replicated."
      )
    embed_axes = axes_for_logical(cfg.logical_axis_rules, "embed_attn")
    if not sharded(embed_axes):
      raise ValueError(
          f"{prefix} has nothing to gather: the kernel's embed dimension (logical axis 'embed_attn') maps to mesh"
          f" axes {list(embed_axes)}, none of which has a parallelism other than 1."
      )
    other_mesh_axes = {name: axes_for_logical(cfg.logical_axis_rules, name) for name in ("q_heads", "kv")}
    if any(sharded(axes) for axes in other_mesh_axes.values()):
      raise ValueError(
          f"{prefix} requires the kernel's other dimensions to be replicated, i.e. logical axes {other_mesh_axes}"
          " mapped to mesh axes of parallelism 1 (no tensor parallelism on the query kernel): the gathered kernel"
          " would keep that sharding, and the partitioner may then re-plan the collectives around the projection,"
          " which is not verified to be exact."
      )
    if not (
        cfg.remat_policy in (RematPolicy.FULL.value, RematPolicy.SAVE_OUT_PROJ.value)
        or (cfg.remat_policy == RematPolicy.CUSTOM.value and cfg.query_proj == RematLocation.REMAT.value)
    ):
      raise ValueError(
          f"{prefix} requires a remat policy that replays the query projection in the backward ('full',"
          f" 'save_out_proj', or 'custom' with query_proj='remat'), got remat_policy={cfg.remat_policy!r}"
          f" (query_proj={cfg.query_proj!r}): when the projection is saved or not rematerialized the backward already"
          " gathers the kernel once, and the option would only keep the gathered kernel alive longer."
      )

  @staticmethod
  def validate_scan_remat_prevent_cse(cfg: Any) -> None:
    """Fails a config where `scan_remat_prevent_cse=True` would silently do nothing."""
    if cfg.scan_remat_prevent_cse and not cfg.scan_layers:
      raise ValueError(
          "scan_remat_prevent_cse=True requires scan_layers=True: it only applies to the remat of the scanned decoder"
          " layer stack (unscanned layers already follow should_prevent_cse_in_remat)."
      )

  @staticmethod
  def validate_gather_scanned_kernels_once(cfg: Any) -> None:
    """Fails a config where `gather_scanned_kernels_once=True` is unsupported or would silently do nothing."""
    if not getattr(cfg, "gather_scanned_kernels_once", False):
      return
    prefix = "gather_scanned_kernels_once=True"
    if cfg.shard_mode == ShardMode.EXPLICIT:
      raise ValueError(
          f"{prefix} requires shard_mode='auto': "
          "gather_scanned_kernels_once and _identity_with_grad_sharding use jax.lax.with_sharding_constraint, "
          "which is incompatible with Explicit mesh axes."
      )
    if not cfg.scan_layers:
      raise ValueError(
          f"{prefix} requires scan_layers=True: unscanned decoder layers have no layer-scan loop to hoist kernel"
          " all-gathers out of."
      )
    if cfg.prefetch_fsdp_weights:
      raise ValueError(
          f"{prefix} is incompatible with prefetch_fsdp_weights=True: _apply_layers_sequentially routes to"
          " _apply_layers_sequentially_prefetch, bypassing gather_scanned_kernels_once."
      )
    if cfg.parameter_memory_host_offload:
      raise ValueError(
          f"{prefix} is incompatible with parameter_memory_host_offload=True: host-offloaded parameters are moved to"
          " device per layer inside the scan rather than gathered up front."
      )
    if MaxTextConfig._is_lora_enabled(cfg):
      raise ValueError(
          f"{prefix} is not supported with LoRA (lora.enable_lora=True): LoRA freezes base Param kernels and"
          " differentiates LoRAParam adapters only, which has not been verified with gather_scanned_kernels_once."
      )

  @model_validator(mode="after")
  def set_derived_and_validate_values(self) -> "MaxTextConfig":
    """
    Computes all derived values and runs all cross-field validations after initial parsing.
    This logic is ported from the legacy pyconfig_deprecated.py system and adapted for Pydantic.
    """
    _resolve_moe_quant_dtype_aliases(self)
    # Handle primary custom mesh and rule
    if self.custom_mesh_and_rule is not CustomRule.DEFAULT:
      mesh_config = self._load_mesh_config_from_yaml(self.custom_mesh_and_rule.value)

      # Use setattr to dynamically apply attributes, keeping code compact
      for field in ("mesh_axes", "logical_axis_rules", "data_sharding"):
        if field in mesh_config:
          setattr(self, field, mesh_config[field])

      # Infer context_sharding from logical_axis_rules when using custom mesh rules.
      # Falls back to the default ("context") when no activation_length rule is found.
      cp_axes = infer_cp_axes(self.logical_axis_rules)
      if cp_axes:
        self.context_sharding = cp_axes[0]

    _apply_m3_ep_as_cp_logical_axis_rules(self)

    if self.custom_mesh_and_rule is CustomRule.TP_AS_EP:
      # tp-as-ep only rewires the sparse routed-MoE path; reject paths that ignore or override its shardings.
      if not self.sparse_matmul:
        raise ValueError("custom_mesh_and_rule=tp-as-ep requires sparse_matmul=True.")
      if self.attention in ("vllm_rpa", "vllm_batched_rpa"):
        raise ValueError("custom_mesh_and_rule=tp-as-ep is not supported with vLLM attention.")
      for flag_name in ("shard_exp_on_fsdp", "use_2d_fsdp_sharding", "use_batch_split_schedule", "mlp_bias"):
        if getattr(self, flag_name):
          raise ValueError(f"custom_mesh_and_rule=tp-as-ep is not compatible with {flag_name}=True.")
      tp_size = self.ici_tensor_parallelism * self.dcn_tensor_parallelism
      if tp_size == 1:
        raise ValueError("custom_mesh_and_rule=tp-as-ep requires tensor parallelism > 1.")
      ep_size = self.ici_expert_parallelism * self.dcn_expert_parallelism
      # Routed experts are sharded over expert x tensor. Sizes of -1 are resolved at mesh creation, so skip them here.
      if ep_size > 0 and tp_size > 0 and self.num_experts % (ep_size * tp_size) != 0:
        raise ValueError(
            f"custom_mesh_and_rule=tp-as-ep needs num_experts ({self.num_experts}) divisible by "
            f"expert*tensor parallelism ({ep_size * tp_size})."
        )

    # Skip EP check if logical rule is overridden by user. Otherwise, ensure that EP rank is 1 when EP is disabled.
    if not self.override_logical_axis_rules:
      ep_is_enabled = ep_enabled(self)
      if not ep_is_enabled:
        _ep_disabled_flags = {
            "use_random_routing": False,
            "use_ragged_sort": False,
            "moe_dropless_fallback": None,
            "use_ring_of_experts": False,
            "num_moe_emb_chunks": 0,
        }
        if not self.te_moe_block:
          _ep_disabled_flags["ragged_buffer_factor"] = -1.0
          _ep_disabled_flags["eval_ragged_buffer_factor"] = -1.0
        for flag_name, disabled_value in _ep_disabled_flags.items():
          current = getattr(self, flag_name)
          if current != disabled_value:
            raise ValueError(f"When EP rank is 1, {flag_name} must be {disabled_value} (was {current}).")

    self._apply_dense_grad_reduce(self, require_rule=True)

    # Handle eval custom mesh and rule
    if self.custom_mesh_and_rule_for_eval is CustomRule.DEFAULT:
      # Fallback to primary rule if eval is DEFAULT
      self.custom_mesh_and_rule_for_eval = self.custom_mesh_and_rule
      self.logical_axis_rules_for_eval = self.logical_axis_rules
    else:
      eval_config = self._load_mesh_config_from_yaml(self.custom_mesh_and_rule_for_eval.value)
      self.logical_axis_rules_for_eval = eval_config.get("logical_axis_rules", self.logical_axis_rules)
      self._apply_dense_grad_reduce(self, require_rule=False)

      # Only the logical rules are swapped for eval; the mesh itself is built once from
      # the primary rule. Axes the eval rule names but the mesh lacks silently resolve to
      # "replicated", which is only harmless while those axes would have been size 1.
      dropped_axes = [axis for axis in eval_config.get("mesh_axes", ()) if axis not in self.mesh_axes]
      if dropped_axes:
        logger.warning(
            "custom_mesh_and_rule_for_eval=%s declares mesh axes %s that are absent from the mesh built for "
            "custom_mesh_and_rule=%s; they are ignored and any eval rule referencing them is treated as replicated.",
            self.custom_mesh_and_rule_for_eval.value,
            dropped_axes,
            self.custom_mesh_and_rule.value,
        )

      # The input pipeline reorders the batch once, for the CP extent of the
      # *train* rules. When the eval rule shards the query differently the
      # permutation no longer matches, so `AttentionOp` falls back to the plain
      # causal path at eval. Correct, but a silent loss of load balancing.
      train_q_axes = axes_for_logical(self.logical_axis_rules, "activation_q_length")
      eval_q_axes = axes_for_logical(self.logical_axis_rules_for_eval, "activation_q_length")
      if self.context_parallel_load_balance and train_q_axes != eval_q_axes:
        logger.warning(
            "context_parallel_load_balance=True but activation_q_length maps to %s under "
            "custom_mesh_and_rule=%s and to %s under custom_mesh_and_rule_for_eval=%s. The input pipeline "
            "reorders for the train extent only, so load balancing is disabled at eval; eval attention runs "
            "unbalanced (the last CP shard does ~2*cp/(cp+1) of the average work). Everything outside the "
            "sequence-quadratic term stays balanced.",
            list(train_q_axes),
            self.custom_mesh_and_rule.value,
            list(eval_q_axes),
            self.custom_mesh_and_rule_for_eval.value,
        )

    # A. SET RUN NAME AND PATHS
    # If run_name is not set, generate one from the JOBSET_NAME environment variable (if available)
    # or create one from the model name and a timestamp.
    if not self.run_name:
      if os.environ.get("JOBSET_NAME"):
        self.run_name = os.environ.get("JOBSET_NAME")
      else:
        self.run_name = f'{self.model_name}_{datetime.datetime.now().strftime("%Y-%m-%d-%H-%M")}'

    # Construct full paths for output directories based on the base directory and run name.
    if self.run_name and self.base_output_directory:
      output_dir = os.path.join(self.base_output_directory, self.run_name)
      if not self.checkpoint_dir:  # pylint: disable=access-member-before-definition
        self.checkpoint_dir = os.path.join(output_dir, "checkpoints", "")
      self.metrics_dir = os.path.join(output_dir, "metrics", "")
      self.tensorboard_dir = os.path.join(output_dir, "tensorboard", "")
      self.managed_mldiagnostics_dir = derive_managed_mldiagnostics_dir(
          self.base_output_directory,
          self.run_name,
          self.managed_mldiagnostics_storage_path,
      )
      if self.enable_mllog:
        if not self.mllog_file:
          self.mllog_file = os.path.join(output_dir, f"mllog_{self.data_shuffle_seed}.log")
        elif not self.mllog_file.startswith("gs://") and not os.path.isabs(self.mllog_file):
          self.mllog_file = os.path.join(output_dir, self.mllog_file)
      else:
        self.mllog_file = ""
    else:
      self.checkpoint_dir, self.metrics_dir, self.tensorboard_dir = (
          self.checkpoint_dir or None,
          None,
          None,
      )

    # B. RESOLVE TOKENIZER PATH
    # When colocated_python_data_input is enabled, defer path resolution to the worker/sidecar process
    # where the tokenizer is loaded so controller-local paths are not baked into the config.
    tokenizer_path = getattr(self, "tokenizer_path", "")
    if tokenizer_path and not self.colocated_python_data_input:
      self.tokenizer_path = resolve_tokenizer_path(tokenizer_path)

    # validate chat_template format if defined
    chat_template = getattr(self, "chat_template", "")
    if chat_template:
      try:
        env = Environment()
        env.parse(chat_template)
      except TemplateSyntaxError as e:
        raise ValueError(f"Specified chat_template is invalid: {e}") from e

    # C. SET PRIMARY DEPENDENCIES & DEFAULTS
    # If learning_rate_schedule_steps is -1, it defaults to the total number of training steps.
    # pylint's MRO walk does not always reach `learning_rate_schedule_steps` on the `Optimizer` mixin (a
    # nondeterministic false positive, as in RLConfig below).
    if self.learning_rate_schedule_steps == -1:  # pylint: disable=access-member-before-definition
      self.learning_rate_schedule_steps = self.steps
    # If steps is -1, it defaults to the length of the learning rate schedule.
    if self.steps == -1:
      self.steps = self.learning_rate_schedule_steps

    # Validate deepstack + scan_layers incompatibility
    if self.deepstack_visual_indexes_for_vit and self.scan_layers:
      raise ValueError(
          "Deepstack visual embedding injection requires scan_layers=False. "
          "Set scan_layers=False in your config to use deepstack features."
      )

    # Validate WSD learning rate schedule fractions
    if self.lr_schedule_type == LearningRateScheduleType.WSD:
      total_fraction = self.warmup_steps_fraction + self.wsd_decay_steps_fraction
      if total_fraction > 1.0:
        raise ValueError(
            f"Invalid WSD schedule: warmup_steps_fraction ({self.warmup_steps_fraction}) + "
            f"wsd_decay_steps_fraction ({self.wsd_decay_steps_fraction}) must not exceed 1.0. "
            f"Current sum: {total_fraction}"
        )

    # If eval_per_device_batch_size is not set, it defaults to the training per_device_batch_size.
    if getattr(self, "eval_per_device_batch_size", 0.0) == 0.0:
      self.eval_per_device_batch_size = self.per_device_batch_size  # pylint: disable=access-member-before-definition
    # The mu_dtype for the AdamW optimizer defaults to the weight_dtype if not specified.
    if not self.mu_dtype:  # pylint: disable=access-member-before-definition
      self.mu_dtype = self.weight_dtype
    # A soft-cap value of 0.0 is treated as disabling the cap.
    if self.attn_logits_soft_cap == 0.0:
      self.attn_logits_soft_cap = None
    if self.final_logits_soft_cap == 0.0:
      self.final_logits_soft_cap = None

    # This must be invoked before initializing the backend
    # pylint: disable=access-member-before-definition
    def validate_and_set_hlo_dump_defaults():
      if os.environ.get("XLA_FLAGS") and self.dump_hlo_xla_flags:
        raise ValueError("You must set either XLA_FLAGS or dump_hlo_xla_flags to dump HLO, but not both.")
      if not os.environ.get("XLA_FLAGS") and not self.dump_hlo_xla_flags:
        self.dump_hlo_xla_flags = f"--xla_dump_to={self.dump_hlo_local_dir} --xla_dump_large_constants"
        if self.dump_hlo_local_module_name:
          self.dump_hlo_xla_flags = (
              f"{self.dump_hlo_xla_flags} --xla_dump_hlo_module_re={self.dump_hlo_local_module_name}"
          )
      if not self.dump_hlo_gcs_dir:
        self.dump_hlo_gcs_dir = os.path.join(self.base_output_directory, self.run_name, "xla_dump")
      else:
        self.dump_hlo_gcs_dir = gcs_utils.add_trailing_slash(self.dump_hlo_gcs_dir)
      if not self.dump_jaxpr_gcs_dir:
        self.dump_jaxpr_gcs_dir = os.path.join(self.base_output_directory, self.run_name, "jaxpr_dump")
      else:
        self.dump_jaxpr_gcs_dir = gcs_utils.add_trailing_slash(self.dump_jaxpr_gcs_dir)
      if not os.environ.get("XLA_FLAGS"):
        os.environ["XLA_FLAGS"] = self.dump_hlo_xla_flags

    # pylint: enable=access-member-before-definition

    # Validate and initiate hlo dump related configs
    validate_and_set_hlo_dump_defaults()

    _validate_adam_pax_low_memory_options(self)
    _validate_offline_grpo(self)

    # Validate distillation schedule parameters
    if self.distill_alpha_end is not None and not 0.0 <= self.distill_alpha_end <= 1.0:
      raise ValueError(f"distill_alpha_end must be in [0, 1], got {self.distill_alpha_end}")
    if self.distill_temperature_end is not None and self.distill_temperature_end <= 0.0:
      raise ValueError(f"distill_temperature_end must be > 0, got {self.distill_temperature_end}")
    if self.distill_beta_end is not None and self.distill_beta_end < 0.0:
      raise ValueError(f"distill_beta_end must be >= 0, got {self.distill_beta_end}")
    if self.distill_beta == 0.0 and self.distill_beta_end is not None and self.distill_beta_end > 0.0:
      raise ValueError(
          f"distill_beta=0.0 but distill_beta_end={self.distill_beta_end}. "
          "Feature extraction is disabled when distill_beta starts at 0.0. "
          "Set distill_beta to a small positive value (e.g., 1e-6) to enable feature extraction."
      )
    for param_name, schedule, end_value in [
        ("distill_alpha", self.distill_alpha_schedule, self.distill_alpha_end),
        (
            "distill_temperature",
            self.distill_temperature_schedule,
            self.distill_temperature_end,
        ),
        ("distill_beta", self.distill_beta_schedule, self.distill_beta_end),
    ]:
      if schedule != "constant" and end_value is None:
        raise ValueError(
            f"{param_name}_schedule is '{schedule}' but {param_name}_end is None. "
            f"Set {param_name}_end to a target value or use schedule='constant'."
        )

    # D. CALCULATE MODEL DIMENSIONS from global_parameter_scale
    # This allows scaling the model size up or down easily with a single power-of-two factor.
    emb_scale, num_head_scale, mlp_dim_scale, layer_scale = get_individual_scales(self.global_parameter_scale)
    self.emb_dim = (2**emb_scale) * self.base_emb_dim
    self.num_query_heads = (2**num_head_scale) * self.base_num_query_heads
    self.num_kv_heads = (2**num_head_scale) * self.base_num_kv_heads
    self.mlp_dim = (2**mlp_dim_scale) * self.base_mlp_dim
    self.moe_mlp_dim = (2**mlp_dim_scale) * self.base_moe_mlp_dim
    self.num_decoder_layers = (2**layer_scale) * self.base_num_decoder_layers

    # Validate selective weight sparsity
    _validate_weight_sparsity(self)
    _validate_distill_remat_and_features(self)
    # Validate the fused distillation LM head.
    _validate_distill_fused_lm_head(self)

    # E. HARDWARE-DEPENDENT CALCULATIONS
    if self.elastic_enabled:
      elastic_utils.ensure_elastic_manager_initialized(self)

    def get_num_target_devices():
      """Get the number of devices for the target topology, handling AOT compilation and single-controller modes."""
      if self.internal_compile:
        if self.internal_compile_num_devices <= 0:
          raise ValueError("Set internal_compile_num_devices to a positive integer.")
        # User bypassing topology mappings should supply explicit device count
        return self.internal_compile_num_devices
      if self.compile_topology:
        spec = accelerator_to_spec_map.get_system_characteristics(self.compile_topology)
        return int(spec.devices_per_slice * self.compile_topology_num_slices)
      elif self.subslice_shape and self.enable_single_controller:
        shape_tuple = tuple(int(x) for x in self.subslice_shape.split(","))
        return prod(shape_tuple)
      elif self.elastic_enabled:
        return len(elastic_utils.live_devices(config=self))
      else:
        return len(jax.devices())

    try:
      self.num_target_devices = get_num_target_devices()
    except (RuntimeError, IndexError) as e:
      # Global batch sizes are derived from this count, so don't guess it.
      raise ValueError(
          f"Could not determine the number of devices, which is needed to derive the global batch size: {e}. "
          "On multi-host runs, this usually means the JAX distributed system isn't initialized yet."
      ) from e

    # Automatically determine number of slices if not specified.
    raw_keys_for_num_slices = {
        "num_slices": self.num_slices,
        "hardware": self.hardware,
        "compile_topology_num_slices": self.compile_topology_num_slices,
    }
    self.num_slices = max_utils.get_num_slices(raw_keys_for_num_slices)

    # Megablox Pallas Mosaic kernels are TPU-specific; automatically fall back to jax.lax.ragged_dot on CPU.
    if self.hardware == "cpu" and self.megablox:
      self.megablox = False

    # Check for AQT deprecation warning
    if self.quantization and not self.use_qwix_quantization:
      if self.quantization not in (
          "fp8",
          "nanoo_fp8",
          *JAX_MX_QUANTIZATIONS,
      ) and not self.quantization.startswith("te_"):
        logger.warning(
            "WARNING: AQT quantization is deprecated and will be removed in a future release. "
            "Please migrate to Qwix by setting use_qwix_quantization=True."
        )

    # Deprecated no-op: Orbax v1 is now the only checkpointing path.
    if self.enable_orbax_v1:
      max_logging.log(
          "WARNING: enable_orbax_v1 is deprecated and ignored — Orbax v1 is now always used for "
          "checkpointing. Remove the flag from your config; it will be deleted in a future release."
      )

    # Default quantization sharding count to number of local devices if not set.
    if self.quantization_local_shard_count == -1:
      try:
        self.quantization_local_shard_count = jax.local_device_count()
      except RuntimeError:
        self.quantization_local_shard_count = 1

    # F. CALCULATE BATCH SIZES
    def _mesh_axes_size(axes: tuple[str, ...], num_devices: int, num_slices: int | None = None) -> int:
      """Returns combined size of `axes`, resolving `-1` and DCN slices."""
      return resolve_mesh_axes_size(self, axes, num_devices, num_slices)

    def _input_batch_axes() -> tuple[str, ...]:
      """Returns mesh axes that split input batch rows (empty if unknown).

      Mirrors `sharding.logical_to_spec` (in rule order, first rule for a
      dimension whose mesh axes no other dimension uses yet) because `types.py`
      cannot import `sharding` (`sharding` imports `pyconfig`, which imports
      `types`). By default rows split over data, stage, fsdp, fsdp_transpose,
      and expert; context, context_usp_ulysses, and tensor_sequence split
      positions inside each row; tensor holds a copy of each row.

      Returns:
        Tuple of physical mesh axis names for the input batch dimension.
      """
      names = list(self.input_data_sharding_logical_axes or [])
      assigned: dict[str, tuple[str, ...]] = {}
      used: set[str] = set()
      for rule in self.logical_axis_rules:
        if rule and len(rule) >= 2 and rule[0] in names and rule[0] not in assigned:
          axes = _normalize_axes(rule[1])
          if used.isdisjoint(axes):
            assigned[rule[0]] = axes
            used.update(axes)
      return assigned.get(names[0], ()) if names else ()

    def calculate_global_batch_sizes(per_device_batch_size, expansion_factor, num_devices, grad_accum_steps):
      """Helper to calculate global and micro batch sizes for training and loading."""
      scale = expansion_factor if expansion_factor > 0 else 1
      micro_batch_to_train = int(num_devices * per_device_batch_size)
      if per_device_batch_size < 1.0:
        micro_batch_to_load = num_devices * scale
        in_step_accumulation = grad_accum_steps > 1 and not (
            self.use_tunix_gradient_accumulation
            or self.enable_diloco
            or self.te_moe_block
            or self.enable_rampup_batch_size
            or self.ici_pipeline_parallelism > 1
            or self.dcn_pipeline_parallelism > 1
        )
        batch_axes = _input_batch_axes() if in_step_accumulation else ()
        if batch_axes and num_devices > 0 and micro_batch_to_train >= 1 and float(scale).is_integer():
          step_rows = num_devices * int(scale)
          step_unit = step_rows // math.gcd(step_rows, int(grad_accum_steps))
          micro_unit = math.lcm(_mesh_axes_size(batch_axes, num_devices) * int(scale), step_unit)
          padded = -(-(micro_batch_to_train * int(scale)) // micro_unit) * micro_unit
          # Trained rows must end on a `get_process_loading_real_data` block
          # boundary (over `data_sharding[0]`), or a host holding trained rows
          # can receive a `PlaceHolderDataIterator`.
          row_blocks = num_devices
          if self.data_sharding:
            row_blocks = _mesh_axes_size(_normalize_axes(self.data_sharding[0]), num_devices)
          while padded < step_rows and (micro_batch_to_train * row_blocks) % padded:
            padded += micro_unit
          micro_batch_to_load = min(padded, step_rows)  # Never more rows than before.
      else:
        micro_batch_to_load = int(num_devices * per_device_batch_size * scale)
      global_batch_to_load = int(micro_batch_to_load * grad_accum_steps)
      global_batch_to_train = int(micro_batch_to_train * grad_accum_steps)
      return global_batch_to_load, global_batch_to_train, micro_batch_to_train

    # With a constant-global-batch `elastic_global_batch_size_mode` (`constant_padded`, `constant_grad_accum`), keep the
    # logical global batch sized for all job devices and factor it over the live devices (preserving vocab-tiling and
    # pipeline divisibility).
    # pylint: disable=access-member-before-definition
    eval_tracks_train_batch = self.eval_per_device_batch_size == self.per_device_batch_size
    mode_label = f"`elastic_global_batch_size_mode='{self.elastic_global_batch_size_mode.value}'`"
    grad_accum_mode = self.elastic_global_batch_size_mode == ElasticGlobalBatchSizeMode.CONSTANT_GRAD_ACCUM
    if (
        self.constant_global_batch_active
        and self.per_device_batch_size >= 1.0
        and float(self.per_device_batch_size).is_integer()
    ):

      def _devices_and_slices(get_devs):
        try:
          devs = [d for d in get_devs() if d is not None]
          return len(devs), max(len({getattr(d, "slice_index", 0) for d in devs}), 1)
        except (RuntimeError, IndexError):
          return self.num_target_devices, max(self.num_slices, 1)

      if self.elastic_simulate_job_devices > 0:
        # Testing without Pathways: the present devices stand in for the live ones of a larger job.
        job_devices, job_slices = self.elastic_simulate_job_devices, max(self.num_slices, 1)
        live_slices = job_slices
      elif self.internal_compile or self.compile_topology or self.subslice_shape:
        job_devices, job_slices = self.num_target_devices, max(self.num_slices, 1)
        live_slices = job_slices
      else:
        job_devices, job_slices = _devices_and_slices(jax.devices)
        _, live_slices = _devices_and_slices(lambda: elastic_utils.live_devices(config=self))
      if (self.per_device_batch_size * self.max_target_length) % self.num_vocab_tiling != 0:
        raise ValueError("Per device batch size times sequence length should be divisible by the number of vocab tiles.")
      if grad_accum_mode:
        # The per-device batch never changes: the planner bound is the configured per-device batch.
        if self.elastic_max_per_device_batch_size != -1:
          raise ValueError(
              f"{mode_label} keeps `per_device_batch_size` fixed and only grows `gradient_accumulation_steps` on a"
              " resize, so `elastic_max_per_device_batch_size` is implied and must stay -1 (got"
              f" {self.elastic_max_per_device_batch_size}); use `elastic_global_batch_size_mode='constant_padded'` to"
              " bound the per-device batch explicitly."
          )
        max_per_device_batch_size = int(self.per_device_batch_size)
      else:
        if (
            self.elastic_max_per_device_batch_size != -1
            and self.elastic_max_per_device_batch_size < self.per_device_batch_size
        ):
          raise ValueError(
              f"{mode_label} requires `elastic_max_per_device_batch_size` to be -1"
              f" or >= `per_device_batch_size` ({int(self.per_device_batch_size)}), got"
              f" {self.elastic_max_per_device_batch_size}."
          )
        max_per_device_batch_size = self.elastic_max_per_device_batch_size
      pipeline_microbatches, live_non_batch_devices = 0, 1
      if self.ici_pipeline_parallelism > 1 or self.dcn_pipeline_parallelism > 1:
        num_stages = int(self.ici_pipeline_parallelism * self.dcn_pipeline_parallelism)
        pipeline_microbatches = self.num_pipeline_microbatches
        if pipeline_microbatches == -1:
          pipeline_microbatches = 2 * num_stages if self.pipeline_delay_activation_forwarding else num_stages
        batch_axes = axes_for_logical(self.logical_axis_rules, "activation_batch") or (
            "data",
            "fsdp",
            "fsdp_transpose",
            "expert",
        )

        def _non_batch_devices(num_devices: int, num_slices: int) -> int:
          batch_devs = _mesh_axes_size(batch_axes, num_devices, num_slices)
          return max(num_devices // max(batch_devs, 1), 1)

        job_non_batch_devices = _non_batch_devices(job_devices, job_slices)
        if (
            pipeline_microbatches > 0
            and job_devices > 0
            and (job_non_batch_devices * int(self.per_device_batch_size)) % pipeline_microbatches != 0
        ):
          raise ValueError(
              f"Pipeline batch size ({int(job_devices * self.per_device_batch_size)}) on {job_devices} job devices "
              f"with {pipeline_microbatches} microbatches must be divisible by the activation_batch sharding size "
              f"({max(job_devices // job_non_batch_devices, 1)})."
          )
        if self.num_target_devices > 0:
          live_non_batch_devices = _non_batch_devices(self.num_target_devices, live_slices)
      (
          self.logical_global_batch_size_to_load,
          self.logical_global_batch_size_to_train_on,
          _,
      ) = calculate_global_batch_sizes(
          self.per_device_batch_size, self.expansion_factor_real_data, job_devices, self.gradient_accumulation_steps
      )
      # No slice may be live yet in the first `initialize`, before `elastic_retry` waits for them.
      if job_devices > self.num_target_devices > 0:
        vocab_step = self.num_vocab_tiling // math.gcd(self.max_target_length, self.num_vocab_tiling)
        pipeline_step = (
            pipeline_microbatches // math.gcd(live_non_batch_devices, pipeline_microbatches)
            if pipeline_microbatches > 0
            else 1
        )
        planned_batch, planned_steps = plan_constant_global_batch(
            per_device_batch_size=int(self.per_device_batch_size),
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            job_devices=job_devices,
            live_devices=self.num_target_devices,
            alignment=math.lcm(vocab_step, pipeline_step),
            max_per_device_batch_size=max_per_device_batch_size,
        )
        logger.info(
            "%s: %d of %d devices live; per_device_batch_size %s -> %d, gradient_accumulation_steps"
            " %d -> %d, physical batch %d for logical batch %d (%d padded rows).",
            self.elastic_global_batch_size_mode.value,
            self.num_target_devices,
            job_devices,
            self.per_device_batch_size,
            planned_batch,
            self.gradient_accumulation_steps,
            planned_steps,
            planned_batch * self.num_target_devices * planned_steps,
            self.logical_global_batch_size_to_train_on,
            planned_batch * self.num_target_devices * planned_steps - self.logical_global_batch_size_to_train_on,
        )
        if planned_batch > int(self.per_device_batch_size):
          self.elastic_nominal_per_device_batch_size = int(self.per_device_batch_size)
        self.per_device_batch_size = float(planned_batch)
        self.gradient_accumulation_steps = planned_steps
        if pipeline_microbatches > 0 and eval_tracks_train_batch:
          self.eval_per_device_batch_size = self.per_device_batch_size
    # pylint: enable=access-member-before-definition

    # Calculate final training batch sizes.
    (
        self.global_batch_size_to_load,
        self.global_batch_size_to_train_on,
        self.micro_batch_size_to_train_on,
    ) = calculate_global_batch_sizes(
        self.per_device_batch_size,
        self.expansion_factor_real_data,
        self.num_target_devices,
        self.gradient_accumulation_steps,
    )

    # Calculate final evaluation batch sizes.
    (
        self.global_batch_size_to_load_eval,
        self.global_batch_size_to_eval_on,
        self.micro_batch_size_to_eval_on,
    ) = calculate_global_batch_sizes(
        self.eval_per_device_batch_size,
        self.expansion_factor_real_data,
        self.num_target_devices,
        1,
    )

    # Validate ramp-up batch size parameters against target devices if enabled.
    if self.enable_rampup_batch_size and self.num_target_devices > 0:
      raw_global_start = self.num_target_devices * self.per_device_batch_size_start
      raw_global_increment = self.num_target_devices * self.per_device_batch_size_increment
      global_start = int(round(raw_global_start))
      global_increment = int(round(raw_global_increment))
      global_end = int(round(self.num_target_devices * self.per_device_batch_size))
      if global_start < 1 or not math.isclose(raw_global_start, global_start, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            "num_target_devices * per_device_batch_size_start must be a positive integer when "
            f"enable_rampup_batch_size=True, got {self.num_target_devices} * "
            f"{self.per_device_batch_size_start} = {raw_global_start}."
        )
      if global_increment < 1 or not math.isclose(raw_global_increment, global_increment, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            "num_target_devices * per_device_batch_size_increment must be a positive integer when "
            f"enable_rampup_batch_size=True, got {self.num_target_devices} * "
            f"{self.per_device_batch_size_increment} = {raw_global_increment}."
        )
      if self.gradient_accumulation_steps > 1:
        stage_batch_size = global_start
        while stage_batch_size < global_end:
          if stage_batch_size % self.gradient_accumulation_steps != 0:
            raise ValueError(
                f"Rampup stage global batch size ({stage_batch_size}) on {self.num_target_devices} "
                f"target devices must be divisible by gradient_accumulation_steps "
                f"({self.gradient_accumulation_steps}) when enable_rampup_batch_size=True."
            )
          stage_batch_size = min(stage_batch_size + global_increment, global_end)

    # G. CALCULATE/SET OTHER DERIVED VALUES, E.G. PIPELINE CONFIG
    self._validate_te_quantized_operands(self)
    if self.remat_policy == "custom":
      tensors = [
          "decoder_layer_input",
          "indexer_cutoff_threshold",
          "context",
          "ulysses_qkv",
          "mlpwi",
          "moe_mlpwi_0",
          "moe_x_sorted",
          "moe_routed_output",
          "moe_routing_maps",
          "moe_packed_routing_maps",
          "moe_combined",
          "moe_tc_routing_checkpoint",
          "moe_mlpwi_1",
          "moe_mlpwo",
          "te_moe_dispatch_remat_location",
          "mlpwi_0",
          "mlpwi_1",
          "mlpwo",
          "query_proj",
          "key_proj",
          "value_proj",
          "kv_proj",
          "query_wa_proj",
          "kv_wa_proj",
          "mla_kv",
          "mla_q",
          "qkv_proj",
          "indexer_teacher",
          "attention_out",
          "out_proj",
          "gdn",
          "gdn_states",
          "gdn_cp_state",
          "pre_expert_norm",
          "te_quantized_operands",
      ]
      if self.gdn in ("device", "offload") and self.gdn_states in ("device", "offload") and self.gdn != self.gdn_states:
        raise ValueError(
            "GDN custom remat settings cannot place 'gdn' and 'gdn_states' in different storage tiers "
            f"(got gdn={self.gdn!r}, gdn_states={self.gdn_states!r}) because both include "
            "['gdn_core_attn_out', 'gdn_t_inv', 'gdn_chunk_states']."
        )
      _resolve_custom_remat_tensor_lists(self, tensors)
    if self.sa_context_split_device_heads > 0 or self.sa_context_offload_fp8 or self.sa_context_device_fp8:
      if self.remat_policy != "custom":
        raise ValueError(
            "sa_context_split_device_heads, sa_context_offload_fp8, and sa_context_device_fp8 require"
            f" remat_policy='custom', got remat_policy={self.remat_policy!r}."
        )
      if "context_device" not in self.tensors_on_device:
        self.tensors_on_device.append("context_device")
      if "context_offload" not in self.tensors_to_offload:
        self.tensors_to_offload.append("context_offload")
    _validate_moe_packed_routing_maps(self)
    if self.sa_num_stacked_q_heads < 1:
      raise ValueError(f"sa_num_stacked_q_heads must be >= 1, got {self.sa_num_stacked_q_heads}.")
    if self.sa_num_stacked_q_heads > 1 and self.num_kv_heads > 0:
      gqa_group = self.num_query_heads // self.num_kv_heads
      if gqa_group % self.sa_num_stacked_q_heads != 0:
        raise ValueError(
            f"sa_num_stacked_q_heads ({self.sa_num_stacked_q_heads}) must divide"
            f" num_query_heads // num_kv_heads ({gqa_group})."
        )
    if self.qwix_disable_channelwise_axes:
      if self.quantization != "fp8_full" or not self.use_qwix_quantization:
        raise ValueError(
            "qwix_disable_channelwise_axes=True requires quantization='fp8_full' and use_qwix_quantization=True."
        )
      if not str(self.weight_quantization_calibration_method).lower().startswith("fixed,"):
        raise ValueError(
            "qwix_disable_channelwise_axes=True requires fixed weight_quantization_calibration_method,"
            f" got {self.weight_quantization_calibration_method!r}."
        )
    if self.prefetch_fsdp_fp8_weights:
      w_calib = str(self.weight_quantization_calibration_method)
      if w_calib.lower().startswith("fixed"):
        parts = [p.strip() for p in w_calib.split(",")]
        try:
          if len(parts) == 2:
            max_val = float(parts[1])
            valid = math.isfinite(max_val) and max_val > 0.0
          elif len(parts) == 3:
            min_val, max_val = float(parts[1]), float(parts[2])
            valid = math.isfinite(max_val) and max_val > 0.0 and min_val == -max_val
          else:
            valid = False
        except ValueError:
          valid = False
        if not valid:
          raise ValueError(
              "prefetch_fsdp_fp8_weights=True requires symmetric positive 'fixed,max' or 'fixed,-max,max'"
              f" weight_quantization_calibration_method, got {w_calib!r}."
          )

    if self.pipeline_parallel_layers == -1:
      if self.decoder_block in (DecoderBlockType.DEEPSEEK, DecoderBlockType.GLM5):
        moe_layers = self.num_decoder_layers - self.first_num_dense_layers
        self.pipeline_parallel_layers = moe_layers
      else:
        self.pipeline_parallel_layers = self.num_decoder_layers

    self.using_pipeline_parallelism = self.ici_pipeline_parallelism > 1 or self.dcn_pipeline_parallelism > 1
    _validate_remat_policy(
        self.remat_policy,
        prefetch_fsdp_weights=self.prefetch_fsdp_weights,
        using_pipeline_parallelism=bool(self.using_pipeline_parallelism),
        enable_batch_split=self.enable_batch_split,
    )
    _resolve_prune_shared_indexers(self)
    _validate_index_share(self)
    _validate_batch_split(self)
    _validate_serve_fp8_dense(self)
    _validate_fp8_fake_quant(self)
    if self.using_pipeline_parallelism:
      if self.decoder_block == DecoderBlockType.MUSE_SPARK:
        raise ValueError("muse_spark does not support pipeline parallelism; do not enable pipeline parallelism.")
      num_stages = int(self.ici_pipeline_parallelism * self.dcn_pipeline_parallelism)
      if self.num_pipeline_repeats == -1:
        num_pipeline_repeats, remainder = divmod(
            self.pipeline_parallel_layers,
            num_stages * self.num_layers_per_pipeline_stage,
        )
        assert not remainder, (
            f"The number of layers per stage ({self.num_layers_per_pipeline_stage}) times the number of stages "
            f"({num_stages}) must divide the number of pipeline_parallel_layers which defaults to decoder layers "
            f"({self.pipeline_parallel_layers}) "
        )
        self.num_pipeline_repeats = num_pipeline_repeats

      if self.pipeline_fsdp_ag_per_repeat:
        if self.pipeline_unreduced_weight_grads:
          # pylint: disable-next=import-outside-toplevel
          from maxtext.utils import jax_reduced_compat

          assert (
              self.shard_mode == ShardMode.EXPLICIT
          ), "pipeline_unreduced_weight_grads tags PartitionSpecs `reduced`, which needs shard_mode=explicit."
          assert (
              jax_reduced_compat.jax_supports_reduced_stage_weights()
          ), f"pipeline_unreduced_weight_grads needs jax>={jax_reduced_compat.MIN_JAX_VERSION}, got {jax.__version__}."
        assert self.num_pipeline_repeats > 1, "Pipeline weight prefetching only supports circular pipeline."
        assert (
            self.num_layers_per_pipeline_stage == 1
        ), "Pipeline weight prefetching currently only supports one layer per pipeline stage."
        assert (
            not self.pipeline_delay_activation_forwarding
        ), "Pipeline weight prefetching does not support pipeline delay."
        assert not self.scan_layers_per_stage, "Pipeline weight prefetching currently does not support scan."
        # Qwix quantized training (qwix.QtProvider) keeps no per-layer quantization state: weights are staged through
        # the BSW in their original dtype and quantized inside every matmul/GMM, exactly as without pipelining (verified
        # for fp8_full). AQT and the fp8_gpu/fp8_nanoo delayed-scaling providers instead carry amax-history
        # `_overwrite_with_gradient` variables whose "gradient" is the new history, and the BSW scan would sum it over
        # all microbatches of a repeat, so they stay unsupported.
        qwix_qt_types = ("int4", "int8", "fp4", "fp4_e2m1", "fp8", "fp8_e4m3", "fp8_e5m2", "fp8_full")
        assert not self.quantization or (self.use_qwix_quantization and self.quantization in qwix_qt_types), (
            "Pipeline weight prefetching (pipeline_fsdp_ag_per_repeat) only supports Qwix quantized training: "
            f"use_qwix_quantization=True and quantization in {qwix_qt_types}."
        )
      else:
        # pipeline_bsw_no_carry is on by default and has nothing to do without weight prefetching.
        bsw_options = ("pipeline_bsw_phase_split", "pipeline_bsw_in_compute_dtype", "pipeline_unreduced_weight_grads")
        enabled = [name for name in bsw_options if getattr(self, name)]
        assert not enabled, f"{enabled} only apply to pipeline weight prefetching: set pipeline_fsdp_ag_per_repeat=True."

      assert (num_stages * self.num_pipeline_repeats * self.num_layers_per_pipeline_stage) == (
          self.pipeline_parallel_layers
      ), (
          f"The product of pipeline stages ({num_stages}), repeats ({self.num_pipeline_repeats}), and layers "
          f"per stage ({self.num_layers_per_pipeline_stage}) must be equal to pipeline_parallel_layers "
          f"which defaults to decoder layers ({self.pipeline_parallel_layers})"
      )
      if self.num_pipeline_microbatches == -1:
        if self.pipeline_delay_activation_forwarding:
          self.num_pipeline_microbatches = 2 * num_stages
        else:
          self.num_pipeline_microbatches = num_stages

      assert self.num_pipeline_microbatches > 0, "num_pipeline_microbatches must be positive"
      assert self.num_pipeline_microbatches % num_stages == 0, (
          f"The number of microbatches ({self.num_pipeline_microbatches}) must be divisible by the number of "
          f"stages ({num_stages})"
      )
      if self.micro_batch_size_to_train_on > 0:
        assert self.micro_batch_size_to_train_on % self.num_pipeline_microbatches == 0, (
            f"The batch size for a single forward pass ({self.micro_batch_size_to_train_on}) must be divisible "
            f"by the number of microbatches ({self.num_pipeline_microbatches})"
        )
      if self.pipeline_delay_activation_forwarding:
        assert self.num_pipeline_microbatches >= 2 * num_stages, (
            f"Delayed activation forwarding requires at least 2 * num_stages microbatches, but {num_stages} stages "
            f"are used with {self.num_pipeline_microbatches} microbatches"
        )

      # For AOT compilation and correctness, always prioritize the 'stage' axis for sharding when pipelining.
      for rule in self.logical_axis_rules:
        if rule and rule[0] == "activation_embed_and_logits_batch":
          rule[1] = ["stage", "data", "fsdp", "fsdp_transpose", "expert"]
          break

      if "stage" in self.mesh_axes:
        stage_idx = self.mesh_axes.index("stage")
        data_idx = self.mesh_axes.index("data")
        if stage_idx > data_idx:  # Ensure 'stage' comes before 'data' for correct sharding logic.
          self.mesh_axes[stage_idx], self.mesh_axes[data_idx] = (
              self.mesh_axes[data_idx],
              self.mesh_axes[stage_idx],
          )

      # Adjust data_sharding to also prioritize 'stage'.
      if (
          isinstance(self.data_sharding, list)
          and len(self.data_sharding) > 0
          and self.data_sharding[0]
          and "stage" in self.data_sharding[0]
      ):
        self.data_sharding[0].remove("stage")
        self.data_sharding[0].insert(0, "stage")

      # Add sharding for FP8 amax history when using pipeline parallelism.
      if self.quantization and self.quantization in (
          "fp8",
          "nanoo_fp8",
          "fp8_gpu",
          "te_fp8_delayedscaling",
      ):
        self.logical_axis_rules.append(["aqt_amax_history", ("stage",)])

    # H. RESOLVE local_sa_* and eval_local_sa_* FLAGS: inherit from global sa_* / eval_sa_* if not explicitly set.
    if self.local_sa_block_q is None:
      self.local_sa_block_q = self.sa_block_q
    if self.local_sa_block_kv is None:
      self.local_sa_block_kv = self.sa_block_kv
    if self.local_sa_block_kv_compute is None:
      self.local_sa_block_kv_compute = self.sa_block_kv_compute
    if self.eval_local_sa_block_q is None:
      self.eval_local_sa_block_q = self.eval_sa_block_q
    if self.eval_local_sa_block_kv is None:
      self.eval_local_sa_block_kv = self.eval_sa_block_kv
    if self.eval_local_sa_block_kv_compute is None:
      self.eval_local_sa_block_kv_compute = self.eval_sa_block_kv_compute
    if self.local_sa_block_q_dkv is None:
      self.local_sa_block_q_dkv = self.sa_block_q_dkv
    if self.local_sa_block_kv_dkv is None:
      self.local_sa_block_kv_dkv = self.sa_block_kv_dkv
    if self.local_sa_block_kv_dkv_compute is None:
      self.local_sa_block_kv_dkv_compute = self.sa_block_kv_dkv_compute
    if self.local_sa_block_q_dq is None:
      self.local_sa_block_q_dq = self.sa_block_q_dq
    if self.local_sa_block_kv_dq is None:
      self.local_sa_block_kv_dq = self.sa_block_kv_dq
    if self.local_sa_use_fused_bwd_kernel is None:
      self.local_sa_use_fused_bwd_kernel = self.sa_use_fused_bwd_kernel
    if self.local_sa_q_layout is None:
      self.local_sa_q_layout = self.sa_q_layout
    if self.local_sa_k_layout is None:
      self.local_sa_k_layout = self.sa_k_layout
    if self.local_sa_v_layout is None:
      self.local_sa_v_layout = self.sa_v_layout
    if self.eval_local_sa_q_layout is None:
      self.eval_local_sa_q_layout = self.eval_sa_q_layout
    if self.eval_local_sa_k_layout is None:
      self.eval_local_sa_k_layout = self.eval_sa_k_layout
    if self.eval_local_sa_v_layout is None:
      self.eval_local_sa_v_layout = self.eval_sa_v_layout
    if self.local_use_splash_scheduler is None:
      self.local_use_splash_scheduler = self.use_splash_scheduler
    if self.local_sa_fuse_reciprocal is None:
      self.local_sa_fuse_reciprocal = self.sa_fuse_reciprocal
    if self.local_sa_use_base2_exp is None:
      self.local_sa_use_base2_exp = self.sa_use_base2_exp

    # I. RUN ALL CROSS-FIELD VALIDATIONS
    if self.load_parameters_path and self.load_full_state_path:
      raise ValueError("At most one of `load_parameters_path` or `load_full_state_path` should be set.")
    if self.load_scanned_parameters_path and (self.load_parameters_path or self.load_full_state_path):
      raise ValueError(
          "`load_scanned_parameters_path` cannot be combined with `load_parameters_path` or `load_full_state_path`."
      )
    if self.source_checkpoint_layout == "safetensors_dynamic" and self.enable_single_controller:
      raise ValueError(
          "`source_checkpoint_layout='safetensors_dynamic'` is not supported"
          " on the Pathways backend (`enable_single_controller=True`)."
      )
    if self.elastic_enabled and not self.enable_single_controller:
      raise ValueError("Elastic training is only supported with Pathways (`enable_single_controller=True`).")
    if self.elastic_simulate_job_devices < 0:
      raise ValueError(f"`elastic_simulate_job_devices` must be >= 0, got {self.elastic_simulate_job_devices}.")
    if 0 < self.elastic_simulate_job_devices < self.num_target_devices:
      raise ValueError(
          f"`elastic_simulate_job_devices` ({self.elastic_simulate_job_devices}) must be >= the number of present"
          f" devices ({self.num_target_devices}); it simulates a larger job."
      )
    if self.constant_global_batch_active:
      uses_elastic_iterator = self.dataset_type == DatasetType.GRAIN and self.grain_use_elastic_iterator
      # `constant_grad_accum`, and `constant_padded` with a per-device bound, may grow the accumulation steps on a
      # resize; the legacy `constant_padded` default keeps them.
      steps_may_change = grad_accum_mode or self.elastic_max_per_device_batch_size != -1
      for invalid, reason in (
          (
              self.per_device_batch_size < 1.0 or not float(self.per_device_batch_size).is_integer(),
              f"requires an integer `per_device_batch_size >= 1`, got {self.per_device_batch_size}",
          ),
          (
              self.dataset_type != DatasetType.SYNTHETIC and not uses_elastic_iterator,
              "requires synthetic data, or grain's `ElasticIterator` (`grain_use_elastic_iterator=True`)",
          ),
          (bool(self.subslice_shape), "is not supported with `subslice_shape`"),
          (
              self.expansion_factor_real_data > 0 and self.expansion_factor_real_data != 1,
              f"requires `expansion_factor_real_data` to be -1 or 1, got {self.expansion_factor_real_data}",
          ),
          (
              self.using_pipeline_parallelism and self.eval_interval > 0 and not eval_tracks_train_batch,
              "requires `eval_per_device_batch_size` to match `per_device_batch_size` when pipeline parallelism and"
              " evaluation are enabled",
          ),
          (self.enable_rampup_batch_size, "is not supported with `enable_rampup_batch_size=True`"),
          (self.enable_diloco, "is not supported with DiLoCo (`enable_diloco=True`)"),
          (self.use_dpo, "is not supported with DPO (`use_dpo=True`)"),
          # MoE: RoutedMoE keeps the padded rows out of routing, expert capacity, the load-balance loss and the
          # routed-bias update through its `token_mask` (see `moe.routing_token_mask`). The MoE implementations
          # below bypass RoutedMoE's routing and take no mask, so the padded rows would be routed and counted.
          (
              self.num_experts > 1 and self.te_moe_block,
              "is not supported with MoE and `te_moe_block=True` (TransformerEngine routes the padded rows)",
          ),
          (
              self.num_experts > 1 and self.use_batch_split_schedule,
              "is not supported with MoE and `use_batch_split_schedule=True`",
          ),
          (self.num_experts > 1 and self.use_lineage, "is not supported with MoE and `use_lineage=True`"),
          (self.num_experts > 1 and self.use_m3_model, "is not supported with MoE and `use_m3_model=True`"),
          (
              self.num_experts > 1 and self.decoder_block == DecoderBlockType.KIMI_LINEAR,
              "is not supported with MoE and `decoder_block=kimi_linear` (its latent MoE block takes no `token_mask`)",
          ),
          (
              self.num_experts > 1 and self.decoder_block == DecoderBlockType.MUSE_SPARK,
              "is not supported with MoE and `decoder_block=muse_spark` (its custom MoE block takes no `token_mask`)",
          ),
          (self.indexer_loss_scaling_factor > 0.0, "is not supported with `indexer_loss_scaling_factor > 0`"),
          (self.use_qk_clip, "is not supported with QK-Clip (`use_qk_clip=True`)"),
          (
              self.use_tunix_gradient_accumulation and self.gradient_accumulation_steps > 1,
              "is not supported with `use_tunix_gradient_accumulation=True` when `gradient_accumulation_steps > 1`",
          ),
          (
              steps_may_change and self.use_tunix_gradient_accumulation,
              "may change `gradient_accumulation_steps` on a resize (`constant_grad_accum`, or"
              " `elastic_max_per_device_batch_size` set), which `use_tunix_gradient_accumulation=True` does not support",
          ),
          (
              steps_may_change and self.quantization in FP8_QUANTIZATIONS_WITHOUT_GRADIENT_ACCUMULATION,
              "may change `gradient_accumulation_steps` on a resize (`constant_grad_accum`, or"
              " `elastic_max_per_device_batch_size` set), which FP8 quantization does not support",
          ),
      ):
        if invalid:
          raise ValueError(f"{mode_label} {reason}.")
    if self.elastic_backup_kind not in ("snapshot", "checkpoint"):
      raise ValueError(
          "elastic_backup_kind must be one of 'snapshot' or 'checkpoint', got" f" '{self.elastic_backup_kind}'."
      )
    if self.elastic_enabled and self.elastic_backup_kind == "snapshot":
      if self.enable_diloco:
        raise ValueError("elastic_backup_kind='snapshot' is not supported with DiLoCo (`enable_diloco=True`).")
      if self.enable_rampup_batch_size:
        # The rampup manager derives its progress from the latest checkpoint step before the state is restored,
        # so a restore from a newer snapshot would leave it behind.
        raise ValueError("elastic_backup_kind='snapshot' is not supported with `enable_rampup_batch_size=True`.")
      if self.dataset_type != DatasetType.SYNTHETIC:
        # The snapshot carries the data iterator position as the global example index of grain's ElasticIterator,
        # which is the only iterator whose position is valid for any number of hosts.
        if self.dataset_type != DatasetType.GRAIN or not self.grain_use_elastic_iterator:
          raise ValueError(
              "elastic_backup_kind='snapshot' requires `dataset_type=grain` with `grain_use_elastic_iterator=True`"
              " (or synthetic data), so that the data iterator position can be snapshotted with the train state."
          )
    if self.colocated_python_data_input and not self.enable_single_controller:
      raise ValueError(
          "Colocated python data input is only supported with Pathways (single"
          " controller) enabled (`enable_single_controller=True`)."
      )
    if self.grain_use_elastic_iterator and self.grain_file_type != "arrayrecord":
      raise ValueError(
          "`grain_use_elastic_iterator=True` only supports `grain_file_type=arrayrecord`. "
          "tfrecord and parquet pipelines use `InterleaveIterDataset` (a many-to-one "
          "IterDataset transform), which `ElasticIterator` forbids. "
          f"Got grain_file_type={self.grain_file_type}."
      )
    # Packing or a dataset mixture makes grain's `ElasticIterator` wrap an IterDataset, checkpointed per virtual data
    # shard without a global position (`grain_data_processing.uses_elastic_iter_dataset`).
    if (
        self.dataset_type == DatasetType.GRAIN
        and self.grain_use_elastic_iterator
        and (self.packing or is_grain_train_mixture(self))
    ):
      for invalid, reason in (
          (
              self.grain_worker_count != 0,
              f"requires `grain_worker_count=0` (grain runs no worker processes for it), got {self.grain_worker_count}",
          ),
          (
              self.elastic_enabled and self.elastic_backup_kind != "checkpoint",
              "requires `elastic_backup_kind='checkpoint'`: a snapshot needs one global data position",
          ),
          (
              self.expansion_factor_real_data not in (-1, 1),
              f"requires `expansion_factor_real_data` to be -1 or 1, got {self.expansion_factor_real_data}",
          ),
          (
              self.num_data_replicas_per_process != 1,
              "requires `num_data_replicas_per_process=1`: the shard states of several replicas per process would share"
              " one checkpoint directory",
          ),
      ):
        if invalid:
          raise ValueError(f"`grain_use_elastic_iterator=True` with packing or a dataset mixture {reason}.")
    if self.use_dpo and self.packing:
      raise ValueError("DPO does not support packing. Set `packing=False`.")
    if (
        self.decoder_block == DecoderBlockType.KIMI_LINEAR
        and self.packing
        and not (self.kda_kernel == "tokamax" and self.kda_max_num_segments > 0)
    ):
      # The JAX KDA core ignores `decoder_segment_ids`, so packed documents would leak recurrent
      # state into each other in 69 of the 93 layers. The tokamax kernel resets state per segment.
      raise ValueError(
          "decoder_block=kimi_linear (Kimi-K3) packs sequences only with the tokamax KDA kernel: set "
          "`packing=False`, or `kda_kernel=tokamax` with `kda_max_num_segments > 0`."
      )
    elif self.decoder_block == DecoderBlockType.KIMI_LINEAR and self.packing:
      # Segments past `kda_max_num_segments` are silently zeroed by `_segment_ids_to_cu_seqlens`, so
      # the input packer must bound segments per sequence to `<= kda_max_num_segments`. TFDS / C4MLPERF
      # `pack_dataset` has no segment cap.
      if self.dataset_type in (DatasetType.TFDS, DatasetType.C4MLPERF):
        dataset_type_str = getattr(self.dataset_type, "value", self.dataset_type)
        raise ValueError(
            "decoder_block=kimi_linear (Kimi-K3) with packing=True and kda_kernel=tokamax does not support "
            f"dataset_type={dataset_type_str!r} because TFDS packing does not bound segments per sequence "
            f"(`kda_max_num_segments={self.kda_max_num_segments}`). Use dataset_type='grain' or 'hf' with "
            "`0 < max_segments_per_seq <= kda_max_num_segments`, or set `packing=False`."
        )
      if self.max_segments_per_seq is None or not 0 < self.max_segments_per_seq <= self.kda_max_num_segments:
        raise ValueError(
            "decoder_block=kimi_linear (Kimi-K3) with packing=True and kda_kernel=tokamax requires "
            "`0 < max_segments_per_seq <= kda_max_num_segments` (got "
            f"max_segments_per_seq={self.max_segments_per_seq}, kda_max_num_segments={self.kda_max_num_segments})."
        )
    if self.grain_use_elastic_iterator and not self.use_truncation:
      raise ValueError(
          "`grain_use_elastic_iterator=True` requires `use_truncation=True`. "
          "`TokenizeAndChunk` uses `apply`, which produces a many-to-one "
          "IterDataset transform that `ElasticIterator` forbids."
      )
    # Only a full-state resume needs the CheckpointManager, which `enable_checkpointing`
    # gates. `load_parameters_path` is a warm start: it restores through its own
    # `ocp.Checkpointer` in `model_creation_utils.from_pretrained`, before the manager is
    # ever consulted, so it stays legal with saving turned off.
    if self.load_full_state_path and not self.enable_checkpointing:
      raise ValueError("You must set enable_checkpointing=True to resume from load_full_state_path.")
    if self.enable_multi_tier_checkpointing:
      if not self.local_checkpoint_directory:
        raise ValueError("`local_checkpoint_directory` must be set for multi-tier checkpointing.")
      if self.local_checkpoint_period <= 0:
        raise ValueError("`local_checkpoint_period` must be > 0 for multi-tier checkpointing.")
      if (self.multi_tier_checkpointing_backup_interval_minutes is None) == (
          self.multi_tier_checkpointing_backup_interval_steps is None
      ):
        raise ValueError(
            "Exactly one of `multi_tier_checkpointing_backup_interval_minutes`"
            " or `multi_tier_checkpointing_backup_interval_steps` must be"
            " specified."
        )
      if (
          self.multi_tier_checkpointing_backup_interval_steps is not None
          and self.multi_tier_checkpointing_backup_interval_steps < self.local_checkpoint_period
      ):
        raise ValueError(
            "`multi_tier_checkpointing_backup_interval_steps`"
            f" ({self.multi_tier_checkpointing_backup_interval_steps}) must be"
            f" >= `local_checkpoint_period` ({self.local_checkpoint_period})."
        )
    if self.colocated_python_checkpointing and not self.enable_single_controller:
      raise ValueError("`colocated_python_checkpointing` is only supported with `enable_single_controller` set to True.")
    if self.enable_emergency_checkpoint:
      if not self.local_checkpoint_directory:
        raise ValueError("`local_checkpoint_directory` must be set for emergency checkpointing.")
      if self.local_checkpoint_period <= 0:
        raise ValueError("`local_checkpoint_period` must be > 0 for emergency checkpointing.")
    if self.moba and self.attention not in ("dot_product"):
      raise ValueError("MoBA is only supported with dot_product attention.")
    if self.decoder_block == DecoderBlockType.DEEPSEEK4:
      match (self.attention, self.use_tokamax_splash):
        case ("dot_product", _):
          pass
        case ("flash", True):
          pass
        case _:
          raise ValueError(
              "DeepSeek4 is only supported with `dot_product` attention or `flash` attention "
              "with `use_tokamax_splash=True`."
          )
    if self.use_te_dsa:
      validate_te_dsa(self)
    elif self.te_dsa_sparse_kl:
      raise ValueError("`te_dsa_sparse_kl=True` requires `use_te_dsa=True`.")
    validate_deepseek4_packing(self)
    if self.te_mhc and self.hardware not in ("gpu", "gpu_multiprocess"):
      raise ValueError("`te_mhc=True` requires NVIDIA GPU hardware.")
    if self.mla_qk_head_chunk_size > 0:
      if self.mla_qk_head_chunk_size > self.num_query_heads or self.num_query_heads % self.mla_qk_head_chunk_size != 0:
        raise ValueError(
            f"`mla_qk_head_chunk_size` ({self.mla_qk_head_chunk_size}) must cleanly divide exactly into "
            f"`num_query_heads` ({self.num_query_heads})."
        )
      if self.use_indexer and (
          self.mla_qk_head_chunk_size > self.indexer_n_heads or self.indexer_n_heads % self.mla_qk_head_chunk_size != 0
      ):
        raise ValueError(
            f"`mla_qk_head_chunk_size` ({self.mla_qk_head_chunk_size}) must cleanly divide exactly into "
            f"`indexer_n_heads` ({self.indexer_n_heads})."
        )
    if self.csa_qk_head_chunk_size > 0:
      if self.csa_qk_head_chunk_size > self.num_query_heads or self.num_query_heads % self.csa_qk_head_chunk_size != 0:
        raise ValueError(
            f"`csa_qk_head_chunk_size` ({self.csa_qk_head_chunk_size}) must cleanly divide exactly into "
            f"`num_query_heads` ({self.num_query_heads})."
        )
      if self.use_indexer and (
          self.csa_qk_head_chunk_size > self.indexer_n_heads or self.indexer_n_heads % self.csa_qk_head_chunk_size != 0
      ):
        raise ValueError(
            f"`csa_qk_head_chunk_size` ({self.csa_qk_head_chunk_size}) must cleanly divide exactly into "
            f"`indexer_n_heads` ({self.indexer_n_heads})."
        )

    if self.use_indexer:
      if self.attention_type not in (AttentionType.MLA.value, AttentionType.COMPRESSED.value):
        raise ValueError(
            f"`use_indexer=True` requires `attention_type='{AttentionType.MLA.value}'` or "
            f"`attention_type='{AttentionType.COMPRESSED.value}'`, since only MLA and "
            "Compressed Attention indexers produce this mask."
        )
      if self.q_lora_rank == 0:
        raise NotImplementedError("Sparse indexer has not implemented for q_lora_rank = 0.")
      supports_dot_product = self.attention == "dot_product"
      supports_flash_splash = self.attention == "flash" and self.use_tokamax_splash
      if not (supports_dot_product or supports_flash_splash):
        raise ValueError(
            f"Sparse indexer with {self.attention_type} is only supported with dot_product attention or flash "
            "attention with tokamax splash."
        )
      if self.attention_type == AttentionType.MLA.value:
        if self.indexer_loss_scaling_factor > 0.0 and self.indexer_topk >= self.max_target_length:
          raise ValueError(
              f"`indexer_topk` ({self.indexer_topk}) must be < `max_target_length` ({self.max_target_length}) "
              "when indexer loss is enabled (`indexer_loss_scaling_factor > 0.0`); otherwise the indexer "
              "short-circuits to select all tokens and no indexer loss is produced."
          )
      elif self.attention_type == AttentionType.COMPRESSED.value:
        # DeepSeek-V4 CSA natively uses a compression rate of 4 for the indexer blocks.
        compress_rate = 4
        max_blocks = self.max_target_length // compress_rate
        if self.indexer_loss_scaling_factor > 0.0 and self.indexer_topk >= max_blocks:
          raise ValueError(
              f"`indexer_topk` ({self.indexer_topk}) must be < total compressed blocks ({max_blocks}) "
              f"(max_target_length={self.max_target_length} // compress_rate={compress_rate}) "
              "when indexer loss is enabled (`indexer_loss_scaling_factor > 0.0`); otherwise the indexer "
              "short-circuits to select all compressed blocks and no indexer loss is produced."
          )
    if not self.use_indexer and self.indexer_cutoff_threshold != RematLocation.REMAT:
      raise ValueError(
          f"Setting `indexer_cutoff_threshold='{self.indexer_cutoff_threshold}'` is only valid when "
          "`use_indexer=True` (DeepSeek Sparse Attention / MLA Indexer)."
      )
    if self.use_mla_absorbed_mqa:
      if self.attention_type != AttentionType.MLA.value:
        raise ValueError(
            f"`use_mla_absorbed_mqa=True` requires `attention_type='{AttentionType.MLA.value}'`, "
            f"but found attention_type='{self.attention_type}'."
        )
      if self.attention not in ("dot_product", "autoselected"):
        raise ValueError(
            f"`use_mla_absorbed_mqa=True` requires `attention` to be 'dot_product' or 'autoselected', "
            f"but found attention='{self.attention}'."
        )
      if self.mla_naive_kvcache:
        raise ValueError("`use_mla_absorbed_mqa=True` is incompatible with `mla_naive_kvcache=True`.")
      has_sa_quant = any(
          (getattr(self, attr) or self.sa_quant_mode) != SplashQuantMode.UNQUANTIZED for attr in _SA_QUANT_OVERRIDE_ATTRS
      )
      has_quant = (
          self.quantize_kvcache
          or self.use_qwix_quantization
          or self.use_manual_quantization
          or has_sa_quant
          or (self.quantization and self.quantization not in (QuantizationType.NONE, QuantizationType.TE_NO_QUANT))
      )
      if has_quant:
        raise ValueError("`use_mla_absorbed_mqa=True` is incompatible with quantization or FP8 options.")
    if self.mla_hybrid_ulysses:
      if self.attention_type != AttentionType.MLA.value:
        raise ValueError(
            f"`mla_hybrid_ulysses=True` requires `attention_type='{AttentionType.MLA.value}'`, "
            f"but found attention_type='{self.attention_type}'."
        )
      if self.attention not in ("flash", "dot_product", "autoselected"):
        raise ValueError(
            "`mla_hybrid_ulysses=True` requires `attention` to be 'flash', 'dot_product', or 'autoselected', "
            f"got {self.attention!r}."
        )
      uses_tpu_flash = self.attention == "flash" or (self.attention == "autoselected" and self.hardware == "tpu")
      if uses_tpu_flash and (not self.use_tokamax_splash or self.use_jax_splash):
        raise ValueError(
            "`mla_hybrid_ulysses=True` with TPU flash attention requires `use_tokamax_splash=True` and "
            "`use_jax_splash=False`."
        )
      if self.use_mla_absorbed_mqa:
        raise ValueError("`mla_hybrid_ulysses=True` is incompatible with `use_mla_absorbed_mqa=True`.")
      if self.use_indexer:
        raise ValueError("`mla_hybrid_ulysses=True` is not supported with `use_indexer=True`.")
      if self.context_parallel_strategy != "all_gather":
        raise ValueError(
            "`mla_hybrid_ulysses=True` requires `context_parallel_strategy='all_gather'`, "
            f"got {self.context_parallel_strategy!r}."
        )
      cp_size = HardwareAndMesh.attention_load_balance_context_size(self)
      tp_size = (
          self.ici_tensor_parallelism * self.dcn_tensor_parallelism
          if self.ici_tensor_parallelism > 0 and self.dcn_tensor_parallelism > 0
          else -1
      )
      if cp_size != 1 and self.context_parallel_load_balance:
        raise ValueError(
            "`mla_hybrid_ulysses=True` requires `context_parallel_load_balance=False`: each device attends over the "
            "full sequence for its local heads in natural order, so load-balancing token reorder would corrupt "
            "sequence ordering."
        )
      if cp_size > 1:
        head_div = cp_size * tp_size if tp_size > 0 else cp_size
        if self.num_query_heads % head_div != 0:
          raise ValueError(
              f"`mla_hybrid_ulysses=True` requires `num_query_heads` ({self.num_query_heads}) to be divisible "
              f"by context_parallelism * tensor_parallelism ({head_div})."
          )
    if self.mla_ulysses_quantize_out_a2a:
      if not self.mla_hybrid_ulysses:
        raise ValueError("`mla_ulysses_quantize_out_a2a=True` requires `mla_hybrid_ulysses=True`.")
      for field_name in ("act_quantization_calibration_method", "bwd_quantization_calibration_method"):
        calib = str(getattr(self, field_name, ""))
        valid_fixed = False
        if calib.lower().startswith("fixed"):
          parts = [p.strip() for p in calib.split(",")]
          try:
            if len(parts) == 2:
              max_val = float(parts[1])
              valid_fixed = math.isfinite(max_val) and max_val > 0.0
            elif len(parts) == 3:
              min_val, max_val = float(parts[1]), float(parts[2])
              valid_fixed = math.isfinite(max_val) and max_val > 0.0 and min_val == -max_val
          except ValueError:
            valid_fixed = False
        if not valid_fixed:
          raise ValueError(
              f"`mla_ulysses_quantize_out_a2a=True` requires `{field_name}` to use symmetric positive finite "
              f"static calibration ('fixed,<max>' or 'fixed,-<max>,<max>'), got {calib!r}."
          )
    if self.attention_type == AttentionType.CHUNK.value and (
        not isinstance(self.chunk_attn_window_size, int) or self.chunk_attn_window_size <= 0
    ):
      raise ValueError("`chunk_attn_window_size` must be an integer > 0 for 'chunk' attention.")
    if self.attention_type == AttentionType.LOCAL_SLIDING.value and (
        not isinstance(self.sliding_window_size, int) or self.sliding_window_size <= 0
    ):
      raise ValueError("`sliding_window_size` must be an integer > 0 for 'local_sliding' attention.")
    if self.attention_type == AttentionType.FULL.value and self.attention == "cudnn_flash_te":
      raise ValueError(
          "attention_type='full' (bidirectional non-causal attention) is not supported with "
          "attention='cudnn_flash_te', which always applies a causal mask. "
          "Use attention='dot_product', attention='flash', or attention='cudnn_flash_jax' "
          "(or attention_type='global' for causal attention)."
      )
    if self.attention_type == AttentionType.BLOCK_DIFFUSION.value:
      if self.packing:
        # Document-local block origins inside a packed sequence are not tracked
        # in attention metadata; packing without realignment would cause
        # cross-document block-attention leakage.
        raise ValueError("Block-diffusion attention does not support packing; set `packing=False`.")
      if self.attention not in ("autoselected", "dot_product", "flash"):
        raise ValueError("Block-diffusion attention is supported only by dot_product attention and TPU Splash attention.")
      if self.attention in ("autoselected", "flash") and self.hardware != "tpu":
        raise ValueError(
            "Block-diffusion attention with attention='autoselected' or attention='flash' requires hardware='tpu'; "
            "use attention='dot_product' on other hardware."
        )
    if self.training_objective == "block_diffusion":
      if self.attention_type != AttentionType.BLOCK_DIFFUSION.value:
        raise ValueError("`training_objective='block_diffusion'` requires `attention_type='block_diffusion'`.")
      if self.block_diffusion_mask_id < 0 or self.block_diffusion_mask_id >= self.vocab_size:
        raise ValueError(
            f"`block_diffusion_mask_id` ({self.block_diffusion_mask_id}) must satisfy "
            f"0 <= block_diffusion_mask_id < vocab_size ({self.vocab_size})."
        )
      # Block-diffusion attention validation above rejects packing first.
      if self.packing:  # pragma: no cover
        raise ValueError("`training_objective='block_diffusion'` requires `packing=False`.")
      if self.mtp_num_layers > 0:
        raise ValueError("`training_objective='block_diffusion'` is not compatible with MTP.")
      if self.num_vocab_tiling > 1:
        raise ValueError("`training_objective='block_diffusion'` is not compatible with vocabulary tiling.")
      if self.dataset_type not in ("hf", "grain"):
        raise ValueError("`training_objective='block_diffusion'` currently requires `dataset_type='hf'` or 'grain'.")
      if self.dataset_type == "grain" and self.grain_use_elastic_iterator:
        raise ValueError("`training_objective='block_diffusion'` is not supported with `grain_use_elastic_iterator`.")
      if self.dataset_type == "grain" and self.grain_file_type in ("mmap", "mmap_npy"):
        raise ValueError(
            "`training_objective='block_diffusion'` is not supported with `grain_file_type='mmap'` or `'mmap_npy'`."
        )
      if self.use_dpo:
        raise ValueError("`training_objective='block_diffusion'` is not compatible with DPO.")
      if self.use_multimodal or self.use_audio:
        raise ValueError("`training_objective='block_diffusion'` currently supports text-only training.")
      valid_model_contracts = {
          ("same_position", "all_masked"),
          ("shifted", "seed_and_mask"),
      }
      model_contract = (self.block_diffusion_logit_alignment, self.block_diffusion_canvas_policy)
      if model_contract not in valid_model_contracts:
        raise ValueError(
            "Block-diffusion training supports only `same_position/all_masked` or `shifted/seed_and_mask`; "
            f"received `{model_contract[0]}/{model_contract[1]}`."
        )
      if self.block_diffusion_canvas_policy == "seed_and_mask" and self.causal_block_size < 2:
        raise ValueError("`block_diffusion_canvas_policy='seed_and_mask'` requires `causal_block_size >= 2`.")
    _validate_weight_planner(self)
    if self.quantize_kvcache:
      self._validate_kvcache_quantization()
    if self.mtp_reuse_input_embedding and self.use_multimodal:
      raise ValueError("`mtp_reuse_input_embedding` does not support multimodal inputs.")
    if self.mtp_norm_main_hidden_state:
      if self.num_vocab_tiling > 1:
        raise ValueError(
            "`mtp_norm_main_hidden_state` is not supported with `num_vocab_tiling > 1`: under vocab tiling the"
            " decoder skips `apply_output_head` in train mode and `decoder_norm` runs later inside"
            " `vocab_tiling_nnx_loss`, so the MTP block would still receive the un-normalized hidden state."
        )
      if self.mhc_expansion_rate > 1:
        raise ValueError(
            "`mtp_norm_main_hidden_state` is not supported with `mhc_expansion_rate > 1`: the MTP layers expect"
            " the expanded 4D hyper-connection state, which the decoder's final norm collapses to 3D."
        )
    if self.quantize_mtp:
      if self.mtp_num_layers <= 0:
        raise ValueError("`quantize_mtp` can only be enabled when `mtp_num_layers > 0`.")
      if self.quantization != "fp8_full":
        raise ValueError("`quantize_mtp` can only be enabled when `quantization='fp8_full'`.")
    if self.quantize_logits_proj:
      if self.logits_via_embedding:
        raise ValueError(
            "`quantize_logits_proj` cannot be enabled when input and output embeddings are tied"
            " (`logits_via_embedding=True`)."
        )
      if self.quantization != "fp8_full":
        raise ValueError("`quantize_logits_proj` can only be enabled when `quantization='fp8_full'`.")
      if self.num_vocab_tiling > 1:
        raise ValueError(
            "`quantize_logits_proj` is not supported with `num_vocab_tiling > 1`: under vocab tiling the"
            " decoder skips `apply_output_head` in train mode, so `logits_dense` is absent from the forward"
            " pass that `qwix.quantize_model` traces, and the projection runs later inside"
            " `vocab_tiling_nnx_loss` on a merged model copy. Whether interception survives that path is"
            " unverified; this combination is rejected until it is tested."
        )
      if self.logits_dot_in_fp32:
        raise ValueError(
            "`logits_dot_in_fp32=True` is rejected with `quantize_logits_proj=True`: the fp32 cast on"
            " the logits operands is undone by requantization at the projection matmul, so the projection"
            " remains quantized while believing you configured fp32. Set `quantize_logits_proj=False` to keep"
            " the projection in fp32."
        )
    if self.quantization and self.use_qwix_quantization and self.quantize_router_proj and self.float32_gate_logits:
      raise ValueError(
          "`float32_gate_logits=True` is rejected with `quantize_router_proj=True`: the fp32 cast on"
          " the gate operands is undone by requantization at the projection matmul, so the projection"
          " remains quantized while believing you configured fp32. The flag's remaining effects (bias"
          " add, score function, gemma4 router norm) are second-order next to the quantization error."
          " Set `quantize_router_proj=False` to keep the projection in fp32."
      )
    if self.quantization in FP8_QUANTIZATIONS_WITHOUT_GRADIENT_ACCUMULATION and self.gradient_accumulation_steps > 1:
      raise ValueError("FP8 quantization is not compatible with gradient accumulation.")
    if self.engram_layers:
      if not self.hf_access_token or not self.tokenizer_path:
        raise ValueError(
            "Engram requires both 'hf_access_token' and 'tokenizer_path' " "to load the Hugging Face tokenizer."
        )
      if len(self.engram_vocab_bases) != (self.engram_max_ngram_size - 1):
        raise ValueError(
            f"Engram vocab size mismatch: expected {self.engram_max_ngram_size - 1} (max_ngram_size - 1), "
            f"but got {self.engram_vocab_bases}."
        )
    if self.moe_use_direct_token_gather and self.use_gather_mosaic_kernel:
      raise ValueError("`moe_use_direct_token_gather=True` currently requires `use_gather_mosaic_kernel=False`.")
    if self.moe_use_fused_gmm3d:
      ep_size = self.ici_expert_parallelism * self.dcn_expert_parallelism
      fused_gmm3d_requirements = {
          "sparse_matmul=True": self.sparse_matmul,
          "use_tokamax_gmm=True": self.use_tokamax_gmm,
          (
              "expert_parallelism > 1 (with use_ring_of_experts=True)"
              if self.use_ring_of_experts
              else "expert_parallelism == 1"
          ): (ep_size > 1 if self.use_ring_of_experts else ep_size == 1),
          "tensor_parallelism == 1": self.ici_tensor_parallelism * self.dcn_tensor_parallelism == 1,
          "moe_flat_fsdp_weights=True": self.moe_flat_fsdp_weights,
          "mlp_bias=False": not self.mlp_bias,
          "prefuse_moe_weights=False": not self.prefuse_moe_weights,
          "num_moe_emb_chunks <= 0": self.num_moe_emb_chunks <= 0,
          "num_moe_token_chunks <= 1": self.num_moe_token_chunks <= 1,
          "moe_dropless_fallback=None": self.moe_dropless_fallback is None,
          "use_te_grouped_gemm=False": not self.use_te_grouped_gemm,
          "mlp_activations=['silu','linear']": list(self.mlp_activations) == ["silu", "linear"],
          "shard_exp_on_fsdp=False": not self.shard_exp_on_fsdp,
          "use_2d_fsdp_sharding=False": not self.use_2d_fsdp_sharding,
          "capacity_factor < 0 (dropless)": self.capacity_factor < 0,
          "moe_fake_quant_dtype='bf16' (fp8_moe_fake_quant=False)": self.moe_fake_quant_dtype == MoEQuantDtype.BF16,
          "use_batch_split_schedule=False": not self.use_batch_split_schedule,
          "no weight sparsity": not (self.weight_sparsity_n and self.weight_sparsity_m),
      }
      if self.use_ring_of_experts:
        fused_gmm3d_requirements.update(
            {
                "use_ragged_sort=True": self.use_ragged_sort,
                "moe_tc_ragged_sort=True": self.moe_tc_ragged_sort,
                "moe_tc_window_routing=True": self.moe_tc_window_routing,
                "moe_fused_gmm3d_gmm_combine=True": self.moe_fused_gmm3d_gmm_combine,
                "0 < ragged_buffer_factor < ep_size": 0 < self.ragged_buffer_factor < ep_size,
            }
        )
        if self.eval_interval > 0:
          fused_gmm3d_requirements["0 < eval_ragged_buffer_factor < ep_size (when eval_interval > 0)"] = (
              0 < self.eval_ragged_buffer_factor < ep_size
          )
      unmet = [name for name, ok in fused_gmm3d_requirements.items() if not ok]
      if unmet:
        raise ValueError(f"moe_use_fused_gmm3d=True requires: {', '.join(unmet)}.")
    if self.te_moe_disable_cudnn_gmm_fusion and not self.te_moe_block:
      raise ValueError("te_moe_disable_cudnn_gmm_fusion=True requires te_moe_block=True.")
    if self.num_experts > 1:
      if self.moe_mlp_dim <= 0:
        raise ValueError("moe_mlp_dim must be positive for MoE models (num_experts > 1)")
      is_fully_moe = (
          self.interleave_moe_layer_step == 1
          and self.first_num_dense_layers == 0
          and self.inhomogeneous_layer_cycle_interval == 1
      )
      if is_fully_moe and self.base_mlp_dim != self.base_moe_mlp_dim:
        if self.decoder_block == DecoderBlockType.QWEN3_MOE:
          self.base_mlp_dim = self.base_moe_mlp_dim
          _, _, mlp_dim_scale, _ = get_individual_scales(self.global_parameter_scale)
          self.mlp_dim = (2**mlp_dim_scale) * self.base_mlp_dim
        elif self.decoder_block != DecoderBlockType.GEMMA4:
          # Allow Gemma 4 to keep distinct shared and routed MLP dimensions
          raise ValueError(
              "For a fully MoE model, base_mlp_dim must equal base_moe_mlp_dim. "
              f"Got base_mlp_dim={self.base_mlp_dim}, base_moe_mlp_dim={self.base_moe_mlp_dim}."
          )
      if self.decoder_block == DecoderBlockType.GPT_OSS and not self.sparse_matmul and self.capacity_factor != -1:
        raise ValueError("GPT-OSS MoE only supports dropless (capacity_factor=-1) with dense matmul.")
      validate_loss_free_load_balancing(self)
      if self.te_moe_block and not self.sparse_matmul:
        raise ValueError("te_moe_block=True requires sparse_matmul=True.")
      # te_moe_block returns from RoutedMoE.__call__ before the checkpoint_name("moe_routed_output") tag, so a
      # non-remat moe_routed_output would be silently ignored there.
      if self.te_moe_block and self.moe_routed_output != RematLocation.REMAT:
        raise ValueError(
            f"moe_routed_output={RematLocation(self.moe_routed_output).value} is not supported with te_moe_block=True,"
            " whose output is not tagged; use moe_routed_output=remat."
        )
      if self.te_moe_quantize_before_fsdp_all_gather:
        if not self.te_moe_block or self.te_gmm_quantization != TEGroupedGemmQuantizationType.TE_MXFP8:
          raise ValueError(
              "te_moe_quantize_before_fsdp_all_gather=True requires te_moe_block=True and te_gmm_quantization=te_mxfp8."
          )
        if self.use_2d_fsdp_sharding:
          raise ValueError("te_moe_quantize_before_fsdp_all_gather=True does not support 2D FSDP weight sharding.")
      if self.te_moe_block and not self.prefuse_moe_weights:
        raise ValueError("te_moe_block=True requires prefuse_moe_weights=True.")
      if (
          self.te_moe_block
          and self.norm_topk_prob
          and self.routed_score_func not in ("", "softmax", "sqrtsoftplus", "sigmoid")
      ):
        raise ValueError(
            "te_moe_block=True does not currently support norm_topk_prob=True "
            "when routed_score_func is not '', 'softmax', 'sqrtsoftplus', or 'sigmoid'."
        )
      _validate_moe_quant_dtypes(self)
      if self.te_moe_block and self.decoder_block == DecoderBlockType.LLAMA4:
        raise ValueError("te_moe_block=True does not currently support Llama4 routing semantics.")
      if self.te_moe_block and self.decoder_block == DecoderBlockType.GEMMA4:
        raise ValueError("te_moe_block=True does not currently support Gemma4 routing semantics (per_expert_scale).")
      if self.te_moe_block and not self.te_gmm_quantization:
        raise ValueError(
            "te_gmm_quantization must be specified when te_moe_block=True. "
            "te_gmm_quantization=te_no_quant is supported for BF16."
        )
      # The TE MoE block takes plain (BF16) expert weights and quantizes them itself via te_gmm_quantization, so
      # settings that quantize or rescale the experts elsewhere are rejected instead of being silently ignored.
      if self.te_moe_block and self.fp8_moe_fake_quant:
        raise ValueError("te_moe_block=True does not support fp8_moe_fake_quant.")
      if self.te_moe_block and self.use_qwix_quantization and self.quantization:
        raise ValueError(
            "te_moe_block=True does not support use_qwix_quantization=True with quantization set. Qwix runs its "
            "dummy forward pass before the TE MoE EP bootstrap; set use_qwix_quantization=False or quantization=''."
        )
      if (
          self.te_moe_block
          and self.te_gmm_quantization == TEGroupedGemmQuantizationType.TE_MXFP8
          and is_module_unquantized(self, "routed_experts")
      ):
        raise ValueError(
            "te_moe_block=True with te_gmm_quantization=te_mxfp8 quantizes the routed experts, which conflicts "
            "with routed_experts in unquantized_modules. Remove routed_experts from unquantized_modules or use "
            "te_gmm_quantization=te_no_quant."
        )
      if self.model_name.startswith("deepseek4") and self.first_num_hash_layers > 0 and self.use_ring_of_experts:
        raise ValueError("DeepSeek V4 hash routing is currently not supported with ring of experts.")
      self.validate_ragged_buffer_factor()
      self.validate_moe_tc_ragged_sort()
      self.validate_moe_r2a_tc_sort()
    self.validate_moe_dropless_fallback()
    self.validate_moe_log_max_load_ratio()
    self.validate_moe_exclude_padding_from_routing()
    _validate_moe_unsliced_prefused_wi(self)
    self.validate_num_moe_emb_chunks()
    self.validate_moe_quantize_token_all_gather()
    self.validate_moe_sc_gather_reduce()
    self.validate_moe_topk_before_ep_all_gather()
    self.validate_moe_tc_routing_offload_free()
    self.validate_moe_quantize_combine_bwd_method()
    self.validate_moe_quantize_a2a_methods()
    self.validate_mllog()
    self.validate_splash_diag_skip()
    self.validate_retry_dropless_first_steps_and_first_phase_buffer()
    self.validate_expert_replication()
    if self.warmup_skip_train_dropless and not self.warmup_programs_in_init:
      raise ValueError("warmup_skip_train_dropless=True requires warmup_programs_in_init=True.")

    if self.enable_streaming_diloco:
      if not self.scan_layers:
        raise ValueError("enable_streaming_diloco=True requires scan_layers=True.")
      if self.num_diloco_fragments is not None and self.num_diloco_fragments > 1:
        num_transformer_fragments = self.num_diloco_fragments - 1
        if self.num_decoder_layers % num_transformer_fragments != 0:
          raise ValueError(
              f"The number of decoder layers ({self.num_decoder_layers}) must be divisible by "
              f"(num_diloco_fragments - 1) ({num_transformer_fragments}) when enable_streaming_diloco is True."
          )
      if self.diloco_bucketize_non_scanned and self.shard_optimizer_over_data:
        # train_compile.py derives the outer param shardings after the Zero-1 overlay, the runtime path before it,
        # so the bucket split axes could differ between AOT and training.
        raise ValueError("diloco_bucketize_non_scanned does not support shard_optimizer_over_data (Zero-1).")

    # Gemma 4 small (E2B / E4B) uses per-layer KV sharing, which is incompatible with scanned layers.
    if self.model_name in ("gemma4-e2b", "gemma4-e4b") and self.scan_layers:
      raise ValueError(
          f"{self.model_name} requires scan_layers=False (per-layer KV sharing is incompatible with scanned layers)."
      )
    if self.use_multimodal:
      if self.model_name in ("gemma4-e2b", "gemma4-e4b"):
        if not self.use_clipped_linears_for_vit:
          raise ValueError(f"Multimodal for {self.model_name} requires use_clipped_linears_for_vit=True.")

        # Every projection has its own clip bounds, so projections cannot be fused.
        if self.fused_qkv:
          raise ValueError(f"Multimodal for {self.model_name} requires fused_qkv=False.")
        if self.fused_mlp:
          raise ValueError(f"Multimodal for {self.model_name} requires fused_mlp=False.")

      if self.model_name == "gemma4-12b":
        raise ValueError("Multimodal is not yet supported for gemma4-12b; only text inputs are supported.")
      valid_mm_models = (
          "gemma3-4b",
          "gemma3-12b",
          "gemma3-27b",
          "gemma4-26b",
          "gemma4-31b",
          "gemma4-e2b",
          "gemma4-e4b",
          "llama4-17b-16e",
          "llama4-17b-128e",
          "qwen3-omni-30b-a3b",
          "qwen3-vl-2b",
          "qwen3-vl-4b",
          "qwen3-vl-30b-a3b",
          "qwen3.5-9b",
          "qwen3.5-35b-a3b",
          "qwen3.5-397b-a17b",
          "maxtext-omni-gemma3-qwen3",
          "weaver-mini",
          "weaver-max",
          "weaver-mini-diffuser",
          "ming-3.0-audio-tiny",
          "deepseek4.1-flash",
          "deepseek4.1-flash-mini",
      )
      if self.model_name not in valid_mm_models and self.model_name != "default":
        raise ValueError(f"Multimodal is only supported for {valid_mm_models}, not {self.model_name}")
      if self.use_sft:
        if not self.sft_train_on_completion_only:
          raise ValueError("For multimodal SFT, `sft_train_on_completion_only` must be True.")
        if self.packing:
          raise ValueError("For multimodal SFT, `packing` is not yet supported.")
    if self.use_dpo:
      if self.packing:
        raise ValueError("For DPO/ORPO, `packing` is not supported.")
      if self.gradient_accumulation_steps > 1 and not self.use_tunix_gradient_accumulation:
        raise ValueError(
            "DPO/ORPO with `gradient_accumulation_steps > 1` requires `use_tunix_gradient_accumulation=True` "
            f"(got gradient_accumulation_steps={self.gradient_accumulation_steps}, "
            "use_tunix_gradient_accumulation=False)."
        )
      if self.dpo.max_prompt_length is None:
        self.dpo.max_prompt_length = self.max_target_length // 2
      if self.dpo.max_prompt_length >= self.max_target_length:
        raise ValueError(
            f"dpo.max_prompt_length ({self.dpo.max_prompt_length}) must be less than max_target_length"
            f" ({self.max_target_length})."
        )
    if self.use_sft and self.use_dpo:
      raise ValueError("Only one of `use_sft` or `use_dpo` can be True.")
    if self.shard_mode == ShardMode.EXPLICIT:
      supported_decoders = {
          "simple",
          "simple_mlp",
          "llama2",
          "llama4",
          "deepseek",
          "gpt3",
          "gpt_oss",
          "mistral",
          "mixtral",
          "qwen2",
          "qwen3",
          "qwen3_moe",
          "qwen3_custom_moe",
          "qwen3_5",
          "qwen3_next",
          "gemma",
          "gemma2",
          "gemma3",
          "gemma4",
          "gemma4_small",
          "hy4",
          "muir",
      }
      if self.decoder_block.value not in supported_decoders:
        raise ValueError(
            f"Decoder '{self.decoder_block.value}' is not supported with 'explicit' sharding. "
            f"Supported options are: {sorted(supported_decoders)}."
        )
      if self.use_multimodal:
        raise ValueError(
            "'explicit' sharding is not supported with `use_multimodal`; the vision and audio encoders "
            "have not been onboarded to explicit sharding yet."
        )
      # Both hybrid decoders share the same GatedDeltaNet sublayers, so the same gaps.
      if self.decoder_block in (
          DecoderBlockType.QWEN3_5,
          DecoderBlockType.QWEN3_NEXT,
      ):
        decoder_name = self.decoder_block.value
        if self.num_experts > 1 and not self.sparse_matmul:
          raise ValueError(
              f"'explicit' sharding with the '{decoder_name}' decoder requires"
              " `sparse_matmul=True`; the dense matmul MoE path has not been"
              " onboarded to explicit sharding yet."
          )
        gdn_context_parallel_size = (
            self.ici_context_parallelism
            * self.dcn_context_parallelism
            * self.ici_context_usp_ulysses_parallelism
            * self.dcn_context_usp_ulysses_parallelism
        )
        if gdn_context_parallel_size > 1:
          raise ValueError(
              f"'explicit' sharding with the '{decoder_name}' decoder does not"
              " support context parallelism yet. The GatedDeltaNet short"
              " convolution left-pads the sequence by `gdn_conv_kernel_dim -"
              " 1` and slices the result back, which explicit sharding cannot"
              " express on a sharded sequence axis. Use `shard_mode=auto` when"
              " `ici_context_parallelism` or"
              " `ici_context_usp_ulysses_parallelism` is set."
          )
    if self.context_sharding not in ("context", "expert"):
      raise ValueError(f"Assigned context_sharding f{self.context_sharding} is not supported.")
    if self.ulysses_context_sharding != "context_usp_ulysses":
      raise ValueError(f"Assigned ulysses_context_sharding {self.ulysses_context_sharding} is not supported.")
    if (
        self.per_device_batch_size > 0
        and (self.per_device_batch_size * self.max_target_length) % self.num_vocab_tiling != 0
    ):
      raise ValueError("Per device batch size times sequence length should be divisible by the number of vocab tiles.")
    context_parallel_size = getattr(self, f"ici_{self.context_sharding}_parallelism", 1) * getattr(
        self, f"dcn_{self.context_sharding}_parallelism", 1
    )
    if self.decoder_block == DecoderBlockType.KIMI_LINEAR and any(
        deg > 1
        for deg in (
            context_parallel_size,
            self.ici_context_parallelism,
            self.dcn_context_parallelism,
            self.ici_context_usp_ulysses_parallelism,
            self.dcn_context_usp_ulysses_parallelism,
            self.ici_context_autoregressive_parallelism,
            self.dcn_context_autoregressive_parallelism,
        )
    ):
      raise ValueError(
          "decoder_block=kimi_linear (Kimi-K3) does not support context parallelism yet: "
          "KDA layers do not propagate recurrent/conv state across sequence shards or unpermute "
          "load-balanced (DUAL_CHUNK_SWAP) batches."
      )
    if self.decoder_block == DecoderBlockType.MUIR:
      if any(
          deg > 1
          for deg in (
              context_parallel_size,
              self.ici_context_parallelism,
              self.dcn_context_parallelism,
              self.ici_context_usp_ulysses_parallelism,
              self.dcn_context_usp_ulysses_parallelism,
              self.ici_context_autoregressive_parallelism,
              self.dcn_context_autoregressive_parallelism,
          )
      ):
        raise ValueError(
            "decoder_block=muir does not support context parallelism yet: Muir "
            "layers run unsharded along the sequence axis within each head."
        )
      if self.base_num_kv_heads != self.base_num_query_heads:
        raise ValueError(
            "decoder_block=muir uses multi-head linear attention and requires "
            "base_num_kv_heads == base_num_query_heads, got "
            f"{self.base_num_kv_heads} vs {self.base_num_query_heads}."
        )
      effective_backend = (
          ("mosaic_tpu" if self.hardware == "tpu" else "xla_chunked")
          if self.muir_backend == "auto"
          else self.muir_backend
      )
      if effective_backend == "mosaic_tpu":
        if self.muir_chunk_size not in (128, 256):
          raise ValueError(
              f"decoder_block=muir with mosaic_tpu requires muir_chunk_size in (128, 256), got {self.muir_chunk_size}."
          )
        if self.dtype not in ("bfloat16", "float32"):
          raise ValueError(
              f"decoder_block=muir with mosaic_tpu requires dtype in ('bfloat16', 'float32'), got {self.dtype!r}."
          )
      elif effective_backend == "xla_chunked":
        if self.muir_chunk_size < 8 or (self.muir_chunk_size & (self.muir_chunk_size - 1)) != 0:
          raise ValueError(
              "decoder_block=muir with xla_chunked requires muir_chunk_size "
              f"to be a power of two >= 8, got {self.muir_chunk_size}."
          )
    if self.attention_type == AttentionType.COMPRESSED.value:
      # `compress_ratios` is per-layer and a ratio of 0 downgrades that layer to local sliding
      # attention (see CompressedAttention.__init__), so context parallelism stays legal when no
      # layer is actually compressed. `compress_ratios` defaults to [] for every other model.
      if any(ratio > 0 for ratio in self.compress_ratios) and context_parallel_size > 1:
        raise ValueError(
            f"Context parallelism (context_parallel_size={context_parallel_size}) is not supported with "
            "attention_type='compressed' and a non-zero compress_ratio. Set every entry of compress_ratios "
            "to 0, or disable context parallelism."
        )
      # The Tokamax Splash backward kernel only accepts dq_reduction_steps of 3 or None; 0 means
      # "unset" here and is mapped to the kernel default downstream.
      if self.dq_reduction_steps not in (0, 3):
        raise ValueError(
            f"attention_type='compressed' requires dq_reduction_steps to be 0 or 3, got {self.dq_reduction_steps}."
        )
    context_parallel_strategy = self.context_parallel_strategy.lower()
    if context_parallel_strategy not in ("all_gather", "ring", "ulysses", "usp"):
      raise ValueError("context_parallel_strategy must be one of 'all_gather', 'ring', 'ulysses', or 'usp'.")
    self.context_parallel_strategy = context_parallel_strategy
    local_context_parallel_strategy = self.local_context_parallel_strategy.lower()
    if local_context_parallel_strategy not in ("", "halo"):
      raise ValueError("local_context_parallel_strategy must be one of '' or 'halo'.")
    self.local_context_parallel_strategy = local_context_parallel_strategy
    if local_context_parallel_strategy == "halo":
      if "tpu" not in self.hardware:
        raise ValueError(
            "Halo context parallelism (local_context_parallel_strategy='halo') is only supported on TPU "
            "with attention=flash and use_tokamax_splash=True."
        )
      if self.sliding_window_size is None or self.sliding_window_size <= 0:
        raise ValueError("Halo context parallelism requires sliding_window_size > 0.")
      if not self.use_tokamax_splash:
        raise ValueError("Halo context parallelism requires use_tokamax_splash=True.")
      if context_parallel_strategy == "usp":
        raise ValueError(
            "Halo context parallelism (local_context_parallel_strategy='halo') is not supported "
            "with 2D USP context parallelism (context_parallel_strategy='usp')."
        )
    if (
        context_parallel_strategy == "ring"
        and "gpu" not in self.hardware
        and "tpu" not in self.hardware
        and context_parallel_size > 1
    ):
      raise ValueError(
          "Ring context parallelism strategy (context_parallel_strategy='ring') is only supported on GPUs "
          "or TPU with attention=flash and use_tokamax_splash=True."
      )
    if context_parallel_strategy == "ring" and "gpu" not in self.hardware and "tpu" in self.hardware:
      if context_parallel_size <= 1:
        raise ValueError("TPU Tokamax ring attention requires context_parallel_size > 1.")
      if self.context_sharding != "context":
        raise ValueError("TPU Tokamax ring attention requires context_sharding='context'.")
      if self.use_indexer and self.dq_reduction_steps != 0:
        raise ValueError("TPU Tokamax ring attention with sparse indexer mask only supports dq_reduction_steps=0.")
      if self.dq_reduction_steps not in (0, 3):
        raise ValueError("TPU Tokamax ring attention requires dq_reduction_steps to be 0 or 3.")
      if self.max_target_length % (context_parallel_size * context_parallel_size) != 0:
        raise ValueError(
            "TPU Tokamax ring attention requires max_target_length to be divisible by context_parallel_size squared."
        )
      if self.attention != "flash":
        raise ValueError("TPU ring context parallelism requires attention=flash.")
      if not self.use_tokamax_splash:
        raise ValueError("TPU ring context parallelism requires use_tokamax_splash=True.")
      if self.use_jax_splash:
        raise ValueError("TPU ring context parallelism requires use_jax_splash=False.")
      if self.attention_type not in ("global", "mla"):
        raise ValueError("TPU Tokamax ring attention supports only attention_type='global' or 'mla'.")
      if self.attention_type == "mla":
        if self.packing:
          raise ValueError("TPU Tokamax ring attention with MLA does not support packing yet.")
        if self.use_batch_split_schedule:
          raise ValueError("TPU Tokamax ring attention with MLA does not support the DeepSeek batch-split schedule.")
      if self.context_parallel_load_balance:
        if context_parallel_size % 2 != 0:
          raise ValueError("TPU Tokamax ring load balancing requires an even context_parallel_size.")
        if self.mtp_num_layers > 0:
          raise ValueError("TPU Tokamax ring attention with context_parallel_load_balance=True does not support MTP.")
      if self.use_ragged_attention:
        raise ValueError("TPU Tokamax ring attention does not support ragged attention.")
      if self.attention_sink:
        raise ValueError("TPU Tokamax ring attention does not support attention sinks.")
      if self.use_chunked_prefill:
        raise ValueError("TPU Tokamax ring attention does not support chunked prefill yet.")
      if self.moba:
        raise ValueError("TPU Tokamax ring attention does not support MoBA.")
      if self.use_multimodal:
        raise ValueError("TPU Tokamax ring attention does not support multimodal attention.")
      if self.use_qk_clip:
        raise ValueError("TPU Tokamax ring attention does not support QK-Clip statistics yet.")
      if self.enable_dropout and self.dropout_rate > 0.0:
        raise ValueError("TPU Tokamax ring attention does not support dropout yet.")
    if context_parallel_strategy not in ("ring", "usp") and self.ring_scan_unroll != 1:
      raise ValueError(
          f"ring_scan_unroll={self.ring_scan_unroll} was specified, but is only supported when "
          "context_parallel_strategy='ring' or 'usp'."
      )
    if context_parallel_strategy == "ulysses":
      if self.hardware != "tpu":
        raise ValueError("Ulysses context parallelism (context_parallel_strategy='ulysses') is only supported on TPU.")
      if self.context_sharding != "context":
        raise ValueError("TPU Ulysses attention requires context_sharding='context'.")
      ici_context_parallel_size = self.ici_context_parallelism
      dcn_context_parallel_size = self.dcn_context_parallelism
      if ici_context_parallel_size <= 0 or dcn_context_parallel_size <= 0:
        raise ValueError(
            "TPU Ulysses attention requires explicit positive ici/dcn context parallelism values; "
            "inferred (-1) sizes are not supported."
        )
      if context_parallel_size <= 1:
        raise ValueError("TPU Ulysses attention requires context_parallel_size > 1.")
      if dcn_context_parallel_size != 1:
        raise ValueError("TPU Ulysses attention does not support dcn context parallelism yet.")
      if self.attention != "flash":
        raise ValueError("TPU Ulysses attention requires attention=flash.")
      if not self.use_tokamax_splash:
        raise ValueError("TPU Ulysses attention requires use_tokamax_splash=True.")
      if self.use_jax_splash:
        raise ValueError("TPU Ulysses attention requires use_jax_splash=False.")
      if self.use_indexer:
        raise ValueError("TPU Ulysses attention does not support sparse indexer masks.")
      if self.attention_type not in ("global", "full"):
        raise ValueError("TPU Ulysses attention supports only global causal or full attention.")
      if self.context_parallel_load_balance:
        raise ValueError(
            "TPU Ulysses attention requires context_parallel_load_balance=False: after the all-to-all every device "
            "attends over the full sequence in natural order, so the load-balancing reorder is unnecessary and "
            "would corrupt sequence ordering."
        )
      if self.use_ragged_attention:
        raise ValueError("TPU Ulysses attention does not support ragged attention.")
      if self.attention_sink:
        raise ValueError("TPU Ulysses attention does not support attention sinks.")
      if self.use_chunked_prefill:
        raise ValueError("TPU Ulysses attention does not support chunked prefill yet.")
      if self.use_multimodal:
        raise ValueError("TPU Ulysses attention does not support multimodal attention.")
      if self.enable_dropout and self.dropout_rate > 0.0:
        raise ValueError("TPU Ulysses attention does not support dropout yet.")
      if self.dq_reduction_steps not in (0, 3):
        raise ValueError("TPU Ulysses attention requires dq_reduction_steps to be 0 or 3.")
      if self.use_qk_clip:
        raise ValueError("TPU Ulysses attention does not support QK-Clip statistics yet.")
      if self.max_target_length % context_parallel_size != 0:
        raise ValueError(
            "TPU Ulysses attention requires max_target_length "
            f"({self.max_target_length}) to be divisible by context_parallel_size ({context_parallel_size})."
        )
      if self.num_query_heads % context_parallel_size != 0:
        raise ValueError(
            "TPU Ulysses attention requires num_query_heads "
            f"({self.num_query_heads}) to be divisible by context_parallel_size ({context_parallel_size})."
        )
      # With a local_context_parallel_strategy override, Ulysses only runs on the global
      # layers, so the head-divisibility constraint applies to their KV head count
      # (global_num_kv_heads, when the model distinguishes it) rather than num_kv_heads.
      ulysses_num_kv_heads = (
          self.global_num_kv_heads
          if self.global_num_kv_heads > 0 and local_context_parallel_strategy
          else self.num_kv_heads
      )
      # Fewer KV heads than context ranks (including MQA with 1 KV head) is fine when the ranks are a multiple of
      # them: each KV head is then repeated across the ranks whose query heads use it
      # (ulysses_attention.repeat_kv_heads_for_ulysses).
      if ulysses_num_kv_heads <= 0 or (
          ulysses_num_kv_heads % context_parallel_size != 0 and context_parallel_size % ulysses_num_kv_heads != 0
      ):
        raise ValueError(
            "TPU Ulysses attention requires num_kv_heads "
            f"({ulysses_num_kv_heads}) to be divisible by context_parallel_size ({context_parallel_size}) or to "
            "divide it."
        )
    self._validate_usp_context_parallelism()
    self._validate_context_parallel_attention_load_balance()
    # STRIPED reorder strategy is a Transformer Engine feature and is GPU-only.
    # AUTO is resolved in training because test code paths may load the same
    # config but use a different reorder path.
    if (
        context_parallel_size > 1
        and "gpu" not in self.hardware
        and self.context_parallel_load_balance
        and self.context_parallel_reorder_strategy == ReorderStrategy.STRIPED
    ):
      raise ValueError(
          "STRIPED reorder strategy requires Transformer Engine and is only supported on GPUs. "
          f"Got hardware={self.hardware!r}."
      )
    if (
        self.hardware in ("gpu", "gpu_multiprocess")
        and self.packing
        and self.attention == "cudnn_flash_te"
        and self.max_segments_per_seq <= 0
    ):
      raise ValueError("max_segments_per_seq must be set when using TransformerEngine attention and packing")
    dcn_product = (
        self.dcn_data_parallelism
        * self.dcn_pipeline_parallelism
        * self.dcn_fsdp_parallelism
        * self.dcn_fsdp_transpose_parallelism
        * self.dcn_sequence_parallelism
        * self.dcn_context_parallelism
        * self.dcn_context_usp_ulysses_parallelism
        * self.dcn_tensor_parallelism
        * self.dcn_tensor_sequence_parallelism
        * self.dcn_expert_parallelism
        * self.dcn_context_autoregressive_parallelism
        * self.dcn_autoregressive_parallelism
    )
    if abs(dcn_product) > 1:
      if not self.num_slices > 1:
        raise ValueError("DCN parallelism requested but only one slice available.")
    if self.decoder_block == DecoderBlockType.LLAMA4:
      if self.capacity_factor >= 0:
        raise ValueError(
            "Llama4 decoder has not been tested with capacity_factor >= 0 -- please set that value to -1 for now!"
        )
      if self.num_experts_per_tok > 1:
        raise ValueError("Only top-1 routing is supported for Llama4 for now!")
      if self.base_num_decoder_layers % self.interleave_moe_layer_step != 0:
        raise ValueError(
            f"The number of decoder layers ({self.base_num_decoder_layers}) must be divisible by interleave moe layer step "
            f"({self.interleave_moe_layer_step})"
        )
    if self.decoder_block == DecoderBlockType.ENVY:
      if self.base_num_decoder_layers % self.interleave_moe_layer_step != 0:
        raise ValueError(
            f"The number of decoder layers ({self.base_num_decoder_layers}) must be divisible by interleave moe layer step "
            f"({self.interleave_moe_layer_step})"
        )
    if self.decoder_block in (
        DecoderBlockType.QWEN3_NEXT,
        DecoderBlockType.QWEN3_5,
    ):
      if int(self.gdn_num_value_heads) % int(self.gdn_num_key_heads) != 0:
        raise ValueError("gdn_num_value_heads must be divisible by gdn_num_key_heads")
      rotary_dim = int(self.head_dim * self.partial_rotary_factor)
      if rotary_dim % 2 != 0:
        raise ValueError(f"Calculated rotary dimension ({rotary_dim}) must be a multiple of 2.")
      gdn_context_parallel_size = (
          self.ici_context_parallelism
          * self.dcn_context_parallelism
          * self.ici_context_usp_ulysses_parallelism
          * self.dcn_context_usp_ulysses_parallelism
      )
      if gdn_context_parallel_size > 1 and self.context_parallel_load_balance:
        raise ValueError(
            "GatedDeltaNet context parallelism requires context_parallel_load_balance=False. The GatedDeltaNet "
            "layers carry a recurrence, so device order is sequence order: device i composes the state left by "
            "device i-1. DUAL_CHUNK_SWAP hands device 0 the first and last chunks, device 1 the second and "
            "second-to-last, and so on, which composes the segments out of order. Softmax attention tolerates the "
            "reorder because it rebuilds the causal mask from positions; a recurrence cannot. The run still trains "
            "and the loss still falls, so set this explicitly rather than relying on the failure being visible."
        )
      self._validate_tokamax_gdn(self, gdn_context_parallel_size)
      if self.gdn_cp_mode == "head" and gdn_context_parallel_size > 1:
        if int(self.gdn_num_key_heads) % int(gdn_context_parallel_size) != 0:
          raise ValueError(
              f"gdn_cp_mode='head' requires gdn_num_key_heads ({self.gdn_num_key_heads}) to be divisible by "
              f"the GatedDeltaNet context-parallel size ({gdn_context_parallel_size})."
          )
      if self.gdn_gated_norm_layout != "auto" and not self.gdn_out_proj_token_minor:
        raise ValueError("gdn_gated_norm_layout != 'auto' requires gdn_out_proj_token_minor=True.")
      if (self.gdn_in_proj_kernel_order or self.gdn_fp8_projections) and self.shard_mode == ShardMode.EXPLICIT:
        raise ValueError("gdn_in_proj_kernel_order and gdn_fp8_projections require shard_mode='auto'.")
      if self.gdn_in_proj_kernel_order and self.gdn_cp_mode == "head" and gdn_context_parallel_size > 1:
        raise ValueError(
            "gdn_in_proj_kernel_order=True is incompatible with gdn_cp_mode='head' when context parallelism > 1."
        )
      self._validate_gdn_projection_quantization(self)
      if (
          not self.packing
          and self.dataset_type == DatasetType.GRAIN
          and self.grain_file_type in ("mmap", "mmap_npy")
          and self.reset_attention_mask
      ):
        raise ValueError(
            f"GatedDeltaNet ({self.decoder_block.value}) with grain_file_type={self.grain_file_type!r} and "
            "reset_attention_mask=True requires packing=True: those rows hold several documents split at EOD, "
            "and with packing=False GatedDeltaNet ignores their segment IDs in training."
        )
    else:
      self._validate_tokamax_gdn(self, 1)
      if self.partial_rotary_factor is not None and self.partial_rotary_factor != 1.0:
        raise ValueError("`partial_rotary_factor` is only effective when `decoder_block` is set to 'qwen3_next'.")
      if (
          self.gdn_in_proj_kernel_order
          or self.gdn_out_proj_token_minor
          or self.gdn_gated_norm_layout != "auto"
          or self.gdn_fp8_projections
          or not self.gdn_pin_in_proj_output_layout
      ):
        raise ValueError(
            "GatedDeltaNet projection/norm layout options (gdn_in_proj_kernel_order, gdn_out_proj_token_minor, "
            "gdn_gated_norm_layout, gdn_fp8_projections, gdn_pin_in_proj_output_layout) require a GatedDeltaNet "
            "decoder_block ('qwen3_next' or 'qwen3_5')."
        )

    tokenizer_path = getattr(self, "tokenizer_path", None)
    if (
        tokenizer_path
        and "tokenizer_llama3.tiktoken" in tokenizer_path
        and getattr(self, "tokenizer_type", None) != "tiktoken"
    ):
      logger.warning("`tokenizer_type` is not 'tiktoken' when using llama3 tokenizer. Overriding to 'tiktoken'.")
      self.tokenizer_type = TokenizerType.TIKTOKEN
    # Data input validations
    if self.dataset_type == DatasetType.HF:
      if not self.hf_path:
        raise ValueError("hf_path can't be empty when dataset_type=hf")
      if self.hf_eval_files:
        self.hf_eval_split = "train"
      if self.eval_interval > 0 and not self.hf_eval_split:
        raise ValueError("Please specify hf_eval_split or set eval_interval to <=0.")
      if self.grain_worker_count > 1:
        raise ValueError("Only supports <= 1 for now, more workers results in duplicated data")
    elif self.dataset_type == DatasetType.GRAIN:
      use_hf_parquet = self.hf_path and self.grain_file_type == "parquet"
      use_hf_stream = self.hf_path and self.grain_file_type == "hf"
      if self.grain_file_type == "hf":
        if not self.hf_path:
          raise ValueError("hf_path can't be empty when dataset_type=grain and grain_file_type=hf.")
        if self.hf_eval_files:
          self.hf_eval_split = "train"
        if self.eval_interval > 0 and not self.hf_eval_split:
          raise ValueError("Please specify hf_eval_split or hf_eval_files, or set eval_interval to <=0.")
        if self.grain_worker_count < 0:
          raise ValueError(
              "`grain_worker_count` must be >= 0 when `grain_file_type='hf'` "
              f"(auto-tuning with -1 can exceed the dataset shard count), got {self.grain_worker_count}."
          )
        if self.eval_interval > 0:
          if self.grain_worker_count_eval < 0:
            raise ValueError(
                "`grain_worker_count_eval` must be >= 0 when `grain_file_type='hf'` "
                f"(auto-tuning with -1 can exceed the dataset shard count), got {self.grain_worker_count_eval}."
            )
      use_tfds_tfrecord_train = (
          self.grain_file_type == "tfrecord" and self.dataset_path and self.dataset_name and self.train_split
      )
      use_tfds_tfrecord_eval = (
          self.grain_file_type == "tfrecord" and self.dataset_path and self.eval_dataset_name and self.eval_split
      )

      if (
          not self.grain_train_files
          and not self.grain_train_mixture_config_path
          and not use_hf_parquet
          and not use_hf_stream
          and not use_tfds_tfrecord_train
      ):
        raise ValueError(
            "When dataset_type=grain, set grain_train_files, "
            "grain_train_mixture_config_path, use hf_path with grain_file_type=parquet or hf, or use dataset_path, "
            "dataset_name, and train_split with grain_file_type=tfrecord."
        )
      if (
          self.eval_interval > 0
          and not self.grain_eval_files
          and not use_hf_parquet
          and not use_hf_stream
          and not use_tfds_tfrecord_eval
      ):
        raise ValueError(
            "Please specify grain_eval_files, use hf_path with grain_file_type=parquet or hf, or use dataset_path, "
            "eval_dataset_name, and eval_split with grain_file_type=tfrecord; otherwise set eval_interval to <=0."
        )
      if self.grain_file_type in ("parquet", "tfrecord"):
        if self.grain_num_threads < 1:
          raise ValueError(
              f"`grain_num_threads` must be > 0 when `grain_file_type={self.grain_file_type!r}`, "
              f"got {self.grain_num_threads}."
          )
        if self.eval_interval > 0 and self.grain_num_threads_eval < 1:
          raise ValueError(
              f"`grain_num_threads_eval` must be > 0 when `grain_file_type={self.grain_file_type!r}` "
              f"and `eval_interval > 0`, got {self.grain_num_threads_eval}."
          )
    elif self.dataset_type == DatasetType.TFDS:
      logger.warning(
          "tfds pipeline is deprecated. Use dataset_type=grain and grain_file_type=tfrecord. You can keep the same "
          "dataset_path, dataset_name, train_split, eval_dataset_name, and eval_split settings to automatically construct "
          "the file paths. Alternatively, provide grain_train_files or grain_eval_files for custom file paths."
      )
      if self.use_dpo:
        raise ValueError(
            "TFDS dataset_type=tfds is not supported for DPO training"
            " (config.use_dpo=True). Please use dataset_type=grain or"
            " dataset_type=hf instead."
        )
      if not self.dataset_name:
        raise ValueError("dataset_name can't be empty when dataset_type=tfds")
      if self.eval_interval > 0 and not self.eval_split:
        raise ValueError("Please specify eval_split or set eval_interval to <=0.")

    if self.sharding_tolerance > 1.0 or self.sharding_tolerance < 0.0:
      logger.warning("'sharding_tolerance: allowed percentage of non-sharded parameters' should be between 0.0 and 1.0")

    if self.eval_interval > 0 >= self.eval_steps and self.generate_padding_batch_eval:
      raise ValueError("`eval_steps` must be > 0 when `generate_padding_batch_eval` is True.")
    if self.use_batch_split_schedule:
      if self.quantization and not self.quantization == "fp8_full":
        raise ValueError("Batch split quantization only supports `quantization=fp8_full`")

    if self.opt_type == "muon" and self.decoder_block not in [
        DecoderBlockType.DEEPSEEK,
        DecoderBlockType.DEEPSEEK4,
        DecoderBlockType.DEEPSEEK41,
        DecoderBlockType.QWEN3,
        DecoderBlockType.QWEN3_MOE,
        DecoderBlockType.QWEN3_CUSTOM_MOE,
        DecoderBlockType.QWEN3_NEXT,
        DecoderBlockType.GPT_OSS,
        DecoderBlockType.GEMMA3,
        DecoderBlockType.LLAMA2,
        DecoderBlockType.MUSE_SPARK,
        DecoderBlockType.KIMI_LINEAR,
        DecoderBlockType.MUIR,
        DecoderBlockType.GLM5,
    ]:
      raise ValueError(
          "Muon dimension numbers haven't been tested for this model. Run this command first: "
          f"`python3 -m maxtext.utils.muon_utils {self.model_name} True`"
      )
    if self.opt_type == "muon" and self.moe_flat_fsdp_weights:
      raise ValueError(
          "opt_type='muon' is not yet supported with moe_flat_fsdp_weights=True: flattened 2D expert kernels"
          " [num_experts * in_dim, out_dim] would be orthogonalized across all experts jointly instead of per expert."
      )
    if (
        self.opt_type == "muon"
        and self.muon_per_head_qkv
        and self.attention_type == "mla"
        and self.qk_nope_head_dim != self.v_head_dim
    ):
      raise ValueError(
          "muon_per_head_qkv=True with attention_type='mla' currently requires qk_nope_head_dim == v_head_dim"
          f" so wkv_b can be split evenly into K and V blocks, got qk_nope_head_dim={self.qk_nope_head_dim}"
          f" and v_head_dim={self.v_head_dim}."
      )
    validate_muon_ns_fp8_steps(self)
    if self.force_q_layout and not self.use_jax_splash:
      raise ValueError("`force_q_layout` can only be true if `use_jax_splash` is also true.")

    if self.use_qk_clip and self.attention_type != "mla":
      raise ValueError(
          f"QK-Clip is only supported when attention_type='mla', but found attention_type='{self.attention_type}'."
      )

    if self.use_qk_clip and self.prefetch_fsdp_weights:
      raise ValueError(
          "use_qk_clip=True is not supported with prefetch_fsdp_weights=True because FSDP weight prefetching"
          " does not propagate sown nnx.Intermediate stats (max_logits) from scanned layers."
      )

    if self.use_qk_clip and self.attn_logits_soft_cap is not None:
      raise ValueError(
          "QK-Clip monitors raw dot products, but attn_logits_soft_cap is enabled. "
          "Recording pre-cap max_logits is not fully supported yet. "
          "Please disable attn_logits_soft_cap when using use_qk_clip."
      )

    resolved_sa_quant_modes = {
        sa_mode_attr: getattr(self, sa_mode_attr) or self.sa_quant_mode for sa_mode_attr in _SA_QUANT_OVERRIDE_ATTRS
    }
    if any(mode != SplashQuantMode.UNQUANTIZED for mode in resolved_sa_quant_modes.values()):
      if not (self.use_tokamax_splash and self.attention == "flash"):
        raise ValueError("Splash Attention sa_*_quant_mode flags require use_tokamax_splash=True and attention='flash'.")
      if self.context_parallel_strategy.lower() in ("ring", "usp", "ulysses"):
        raise ValueError(
            "Splash Attention sa_*_quant_mode flags are not supported with context_parallel_strategy"
            f" '{self.context_parallel_strategy}'; use 'all_gather'."
        )
      if self.local_context_parallel_strategy.lower() == "halo":
        raise ValueError(
            "Splash Attention sa_*_quant_mode flags are not supported with local_context_parallel_strategy='halo'."
        )
      if self.use_indexer:
        raise ValueError("Splash Attention sa_*_quant_mode flags are not supported with use_indexer=True.")
    if self.sa_diag_band_skip:
      if not (self.use_tokamax_splash and self.attention == "flash" and self.sa_qk_diag_skip):
        raise ValueError(
            "sa_diag_band_skip requires use_tokamax_splash=True, attention='flash' and sa_qk_diag_skip=True."
        )
      if self.dq_reduction_steps != 1:
        raise ValueError(
            "sa_diag_band_skip only takes effect with dq_reduction_steps=1 (dq accumulated in VMEM); got"
            f" dq_reduction_steps={self.dq_reduction_steps}."
        )
    if self.sa_qproj_bwd_bf16 and not (
        self.quantization == "fp8_full" and self.use_qwix_quantization and not self.use_batch_split_schedule
    ):
      raise ValueError(
          "sa_qproj_bwd_bf16=True only takes effect with quantization='fp8_full', use_qwix_quantization=True and"
          " use_batch_split_schedule=False."
      )
    if self.sa_q_prescaled_log2e:
      if not (self.sa_use_base2_exp and self.use_tokamax_splash and self.attention == "flash"):
        raise ValueError(
            "sa_q_prescaled_log2e requires sa_use_base2_exp=True, use_tokamax_splash=True and attention='flash'."
        )
      if resolved_sa_quant_modes["sa_fwd_qk_quant_mode"] != SplashQuantMode.UNQUANTIZED:
        raise ValueError(
            "sa_q_prescaled_log2e cannot be combined with sa_fwd_qk_quant_mode / sa_quant_mode; "
            "apply_quantization handles LOG2E scaling."
        )
      # Keep validation scoped to attention_type in ('mla', 'global'); LOG2E prescaling happens in AttentionOp.
      if self.attention_type not in ("mla", "global"):
        raise ValueError(
            f"sa_q_prescaled_log2e only supports attention_type in ('mla', 'global'); got '{self.attention_type}'."
        )
      if self.use_mla_absorbed_mqa:
        raise ValueError("sa_q_prescaled_log2e is not supported with use_mla_absorbed_mqa=True.")
      # Ring and USP context parallelism use MaxText's vendored splash kernel (natural exp, no
      # q_prescaled_log2e), which would apply the LOG2E-scaled q as natural-exp logits.
      if self.context_parallel_strategy.lower() in ("ring", "usp"):
        raise ValueError(
            "sa_q_prescaled_log2e is not supported with context_parallel_strategy"
            f" '{self.context_parallel_strategy}'; use 'all_gather' or 'ulysses'."
        )
      if self.sa_dkv_reuse_scaled_q:
        raise ValueError("sa_q_prescaled_log2e subsumes sa_dkv_reuse_scaled_q; set only one of them.")
    if self.sa_dkv_reuse_scaled_q:
      if not (self.sa_use_base2_exp and self.use_tokamax_splash and self.attention == "flash"):
        raise ValueError(
            "sa_dkv_reuse_scaled_q only takes effect with sa_use_base2_exp=True, use_tokamax_splash=True and"
            " attention='flash'."
        )
      if self.context_parallel_strategy.lower() in ("ring", "usp"):
        raise ValueError(
            "sa_dkv_reuse_scaled_q is not supported with context_parallel_strategy"
            f" '{self.context_parallel_strategy}'; use 'all_gather' or 'ulysses'."
        )
    if self.sa_dq_accum_float32:
      if not (self.use_tokamax_splash and self.attention == "flash"):
        raise ValueError("sa_dq_accum_float32 requires use_tokamax_splash=True and attention='flash'.")
      if self.context_parallel_strategy.lower() in ("ring", "usp"):
        raise ValueError(
            "sa_dq_accum_float32 is not supported with context_parallel_strategy"
            f" '{self.context_parallel_strategy}'; use 'all_gather' or 'ulysses'."
        )
    if self.sa_ignore_segment_ids:
      # Mirrors the use_stream_chunking=None resolution in tfds_data_processing_c4_mlperf.py: stream
      # chunking (uniform segment ids per row) is the default for pre-tokenized data.
      def _stream_chunked(tokenize_data: bool) -> bool:
        return self.use_stream_chunking is True or (self.use_stream_chunking is None and not tokenize_data)

      # Synthetic data emits all-ones segment ids unless packing with max_segments_per_seq >= 2
      # (see input_pipeline/synthetic_data_processing.py), so ignoring them is exact there too.
      _synthetic_single_segment = self.dataset_type == DatasetType.SYNTHETIC and not (
          self.packing and self.max_segments_per_seq >= 2
      )
      if not (
          _synthetic_single_segment
          or (
              self.dataset_type == DatasetType.C4MLPERF
              and _stream_chunked(self.tokenize_train_data)
              and (self.eval_interval <= 0 or _stream_chunked(self.tokenize_eval_data))
          )
      ):
        raise ValueError(
            "sa_ignore_segment_ids requires dataset_type='c4_mlperf' with"
            " stream chunking for train and eval (use_stream_chunking=True, or"
            " None with pre-tokenized data) or dataset_type='synthetic' without"
            " packed segments (max_segments_per_seq < 2); packed sequences need"
            " the segment mask."
        )
      if self.attention != "flash":
        raise ValueError("sa_ignore_segment_ids only applies to attention='flash'; got" f" attention='{self.attention}'.")
      # Types whose masks come from positions only. COMPRESSED also uses segment ids (-1) to mask block padding.
      if self.attention_type not in ("global", "mla", "local_sliding", "chunk"):
        raise ValueError(
            "sa_ignore_segment_ids supports attention_type in ('global',"
            " 'mla', 'local_sliding', 'chunk'); got"
            f" attention_type='{self.attention_type}'."
        )
      if self.use_lineage:
        raise ValueError("sa_ignore_segment_ids is not supported with use_lineage=True.")
    if self.share_kv_projections and self.fused_qkv:
      raise ValueError("`share_kv_projections` is not compatible with `fused_qkv`.")
    if self.share_kv_projections and self.attention_type == "mla":
      raise ValueError("`share_kv_projections` is not compatible with `attention_type='mla'`.")
    if self.use_sliced_mla_proj and self.quantization:
      # Qwix interception still quantizes the sliced dot_general; module-level quant
      # (AQT / Fp8 / TE / batch split) would silently fall back to the unsliced path.
      if not self.use_qwix_quantization or self.use_batch_split_schedule:
        raise ValueError(
            "`use_sliced_mla_proj` with quantization is only supported via Qwix interception "
            "(use_qwix_quantization=True, use_batch_split_schedule=False)."
        )

    if self.use_manual_quantization and not self.use_batch_split_schedule:
      raise ValueError("manual quantization is only used when `use_batch_split_schedule=True`.")

    # Validation for serve_fp8_weight (native FP8 compute without dequantization).
    if self.quantization == QuantizationType.SERVE_FP8_WEIGHT:
      if self.weight_dtype not in (DType.FLOAT8_E4M3FN, DType.FLOAT8_E5M2):
        raise ValueError(
            "quantization='serve_fp8_weight' requires weight_dtype to be an FP8 dtype "
            f"('float8_e4m3fn' or 'float8_e5m2'), got weight_dtype={self.weight_dtype!r}."
        )
      if self.use_qwix_quantization:
        raise ValueError("quantization='serve_fp8_weight' is not supported with use_qwix_quantization=True.")

    # Validation for GMM v2
    if self.use_gmm_v2:
      if not self.use_tokamax_gmm:
        raise ValueError("GMM v2 requires `use_tokamax_gmm=True`.")
      if self.use_batch_split_schedule:
        raise ValueError("GMM v2 is not supported with a batch split schedule.")

    self._validate_te_grouped_gemm()

    if self.use_gmm_v2_heuristic_tiling and not self.use_gmm_v2:
      raise ValueError("`use_gmm_v2_heuristic_tiling=True` requires `use_gmm_v2=True`.")

    _validate_moe_tc_kernels(self)

    validate_compress_ratios(self)
    validate_deepseek41(self)

    if self.num_kv_shared_layers > 0:
      if self.fused_qkv:
        raise ValueError("`num_kv_shared_layers > 0` is not compatible with `fused_qkv`.")
      if self.share_kv_projections:
        raise ValueError("`num_kv_shared_layers > 0` is not compatible with `share_kv_projections`.")

    if self.num_moe_token_chunks > 1:
      if self.max_target_length % self.num_moe_token_chunks != 0:
        raise ValueError(
            f"num_moe_token_chunks={self.num_moe_token_chunks} must evenly divide "
            f"max_target_length={self.max_target_length}."
        )

    if self.moe_dropless_fallback == "step" and self.retry_num_moe_token_chunks > 1:
      if self.max_target_length % self.retry_num_moe_token_chunks != 0:
        raise ValueError(
            f"retry_num_moe_token_chunks={self.retry_num_moe_token_chunks} must evenly divide "
            f"max_target_length={self.max_target_length}."
        )

    if self.moe_accumulate_chunk_wgrad and not (
        self.use_tokamax_gmm and self.use_gmm_v2 and self.num_moe_emb_chunks == 0 and not self.prefuse_moe_weights
    ):
      raise ValueError(
          "moe_accumulate_chunk_wgrad=True requires use_tokamax_gmm=True, use_gmm_v2=True, num_moe_emb_chunks=0"
          " and prefuse_moe_weights=False."
      )

    if self.moe_accumulate_wi_dlhs and not (self.use_tokamax_gmm and self.use_gmm_v2 and not self.prefuse_moe_weights):
      raise ValueError(
          "moe_accumulate_wi_dlhs=True requires use_tokamax_gmm=True, use_gmm_v2=True and prefuse_moe_weights=False."
      )

    if self.moe_bwd_prequant_before_unsort and not (
        self.moe_tc_ragged_3d_dispatch and self.moe_tc_ragged_weights_on_activation
    ):
      raise ValueError(
          "moe_bwd_prequant_before_unsort=True requires moe_tc_ragged_3d_dispatch=True and"
          " moe_tc_ragged_weights_on_activation=True."
      )
    if self.moe_fold_expert_scale_into_wo and not self.sparse_matmul:
      raise ValueError("moe_fold_expert_scale_into_wo=True requires sparse_matmul=True.")
    if self.moe_combine_bwd_direct_qarray and not self.moe_bwd_prequant_before_unsort:
      raise ValueError("moe_combine_bwd_direct_qarray=True requires moe_bwd_prequant_before_unsort=True.")
    if self.moe_bwd_prequant_before_unsort and self.quantization:
      # The fused unsort applies the weight / act / bwd scales to the token-order cotangent, so they must be
      # per-tensor; the config's qwix rule keeps channelwise axes, so only fixed calibration gives that. With
      # moe_combine_bwd_direct_qarray, each EP shard also scales its cotangent before the all-gather, so a dynamic
      # (shard-local) scale would differ across shards.
      dynamic = [
          f"{name}_quantization_calibration_method={method!r}"
          for name in ("weight", "act", "bwd")
          if not (method := getattr(self, f"{name}_quantization_calibration_method")).lower().startswith("fixed")
      ]
      if dynamic:
        raise ValueError(
            "moe_bwd_prequant_before_unsort=True with quantization requires fixed weight, act and bwd calibration,"
            f" got {', '.join(dynamic)}."
        )
    if self.moe_combine_bwd_direct_qarray and self.moe_quantize_combine_bwd_method:
      raise ValueError(
          f"moe_quantize_combine_bwd_method={self.moe_quantize_combine_bwd_method!r} has no effect with"
          " moe_combine_bwd_direct_qarray=True: the fused EP combine quantizes the cotangent with the gmm bwd rule."
          " Unset moe_quantize_combine_bwd_method."
      )
    if self.moe_3d_dlhs_partial_sum and not (self.moe_accumulate_wi_dlhs and self.moe_tc_ragged_3d_gmm):
      raise ValueError("moe_3d_dlhs_partial_sum=True requires moe_accumulate_wi_dlhs=True and moe_tc_ragged_3d_gmm=True.")

    if self.moe_flat_fsdp_weights:
      if not (
          self.sparse_matmul
          and (self.shard_embed_moe_on_fsdp or not self.quantization or self.prefetch_fsdp_weights)
          and ((self.use_tokamax_gmm and self.use_gmm_v2) or self.prefetch_fsdp_weights)
          and not self.prefuse_moe_weights
      ):
        raise ValueError(
            "moe_flat_fsdp_weights=True requires sparse_matmul=True, (shard_embed_moe_on_fsdp=True,"
            " prefetch_fsdp_weights=True, or unquantized),"
            " ((use_tokamax_gmm=True and use_gmm_v2=True) or prefetch_fsdp_weights=True) and prefuse_moe_weights=False."
        )
      # These either pick their own 3D expert weight layout or carry per-expert params that assume it.
      if (
          self.shard_exp_on_fsdp
          or self.use_2d_fsdp_sharding
          or self.use_batch_split_schedule
          or self.weight_dtype in (DType.FLOAT8_E4M3FN, DType.FLOAT8_E5M2)
          or self.decoder_block == DecoderBlockType.GEMMA4
      ):
        raise ValueError(
            "moe_flat_fsdp_weights=True is incompatible with shard_exp_on_fsdp, use_2d_fsdp_sharding,"
            " use_batch_split_schedule, fp8 weight_dtype and the gemma4 decoder block."
        )
    self._validate_moe_wo_fsdp_on_mlp(self, require_rule=True)

    if self.use_lineage and self.custom_mesh in TORUS_MESH_PRESET_NAMES:
      raise ValueError(
          f"custom_mesh={self.custom_mesh!r} is incompatible with use_lineage, which builds its own device mesh."
      )

    if self.use_lineage:
      if not self.scan_layers:
        raise ValueError("use_lineage=True requires scan_layers=True.")
      if self.decoder_block != DecoderBlockType.DEEPSEEK:
        raise ValueError(f"use_lineage=True requires decoder_block='deepseek', got decoder_block={self.decoder_block!r}.")
      if self.attention_type != "mla":
        raise ValueError(f"use_lineage=True requires attention_type='mla', got attention_type={self.attention_type!r}.")
      if self.rope_type != RopeType.YARN:
        raise ValueError(f"use_lineage=True requires rope_type='yarn', got rope_type={self.rope_type!r}.")
      if self.capacity_factor <= 0:
        raise ValueError(f"use_lineage=True requires capacity_factor > 0, got capacity_factor={self.capacity_factor}.")
      if self.mesh_ring_axis:
        raise ValueError("mesh_ring_axis is not supported with use_lineage, which builds its own device mesh.")

    # The freqs_cis table lookup clamps positions >= max_position_embeddings to the last row, while
    # rope_direct_position_freqs uses the true angle; keep positions in range so both settings agree.
    if self.rope_direct_position_freqs and self.max_target_length > self.max_position_embeddings:
      raise ValueError(
          "rope_direct_position_freqs=True requires max_target_length <= max_position_embeddings, got "
          f"max_target_length={self.max_target_length}, max_position_embeddings={self.max_position_embeddings}."
      )

    # I. FINAL TYPE CONVERSIONS AND DERIVED LISTS
    ici_map = {
        "diloco": self.ici_diloco_parallelism,
        "data": self.ici_data_parallelism,
        "stage": self.ici_pipeline_parallelism,
        "fsdp": self.ici_fsdp_parallelism,
        "fsdp_transpose": self.ici_fsdp_transpose_parallelism,
        "sequence": self.ici_sequence_parallelism,
        "context": self.ici_context_parallelism,
        "context_usp_ulysses": self.ici_context_usp_ulysses_parallelism,
        "context_autoregressive": self.ici_context_autoregressive_parallelism,
        "tensor": self.ici_tensor_parallelism,
        "tensor_sequence": self.ici_tensor_sequence_parallelism,
        "model": self.ici_tensor_parallelism,
        "expert": self.ici_expert_parallelism,
        "autoregressive": self.ici_autoregressive_parallelism,
        "attn_dp": (1),  # initialized to 1, vLLM will auto calculate this value based on TP and num_kv_heads
        "attn_dp_expert": (1),  # initialized to 1, vLLM will auto calculate this value based on EP
        "dcp": (1),
        "pcp": (1),
    }
    self.ici_parallelism = _resolve_parallelism(self.ici_parallelism, ici_map, self.mesh_axes)

    dcn_map = {
        "diloco": self.dcn_diloco_parallelism,
        "data": self.dcn_data_parallelism,
        "stage": self.dcn_pipeline_parallelism,
        "fsdp": self.dcn_fsdp_parallelism,
        "fsdp_transpose": self.dcn_fsdp_transpose_parallelism,
        "sequence": self.dcn_sequence_parallelism,
        "context": self.dcn_context_parallelism,
        "context_usp_ulysses": self.dcn_context_usp_ulysses_parallelism,
        "context_autoregressive": self.dcn_context_autoregressive_parallelism,
        "tensor": self.dcn_tensor_parallelism,
        "tensor_sequence": self.dcn_tensor_sequence_parallelism,
        "model": self.dcn_tensor_parallelism,
        "expert": self.dcn_expert_parallelism,
        "autoregressive": self.dcn_autoregressive_parallelism,
        "attn_dp": (1),  # initialized to 1, vLLM will auto calculate this value based on TP and num_kv_heads
        "attn_dp_expert": (1),  # initialized to 1, vLLM will auto calculate this value based on EP
        "dcp": (1),
        "pcp": (1),
    }
    self.dcn_parallelism = _resolve_parallelism(self.dcn_parallelism, dcn_map, self.mesh_axes)
    validate_deepseek41_dspark_parallelism(self)

    # Zero-1 (`shard_optimizer_over_data`) shards the optimizer moments over the "data"
    # axis on top of whatever layout the parameters already have. FSDP shards the
    # parameters over "fsdp", so combining the two leaves the gradients sharded
    # P('fsdp', ...) while the moments they are added to are sharded P(('data', 'fsdp'), ...).
    # Under `shard_mode=explicit` that add is a hard type error, and under `auto` GSPMD
    # only papers over it with an extra collective. Keep the two mutually exclusive.
    if self.shard_optimizer_over_data:
      fsdp_size = _resolved_fsdp_size(
          self.mesh_axes, self.ici_parallelism, self.num_target_devices // max(self.num_slices, 1)
      ) * _resolved_fsdp_size(self.mesh_axes, self.dcn_parallelism, self.num_slices)
      if fsdp_size > 1:
        raise ValueError(
            "`shard_optimizer_over_data` (Zero-1) cannot be combined with FSDP: the resolved "
            f"fsdp/fsdp_transpose mesh axes have a combined size of {fsdp_size}. Set "
            "`ici_fsdp_parallelism` and `ici_fsdp_transpose_parallelism` (and their `dcn_` "
            "counterparts) to 1, or turn off `shard_optimizer_over_data`."
        )

    if self.num_moe_token_chunks > 1:
      routed_seq_axes = axes_for_logical(self.logical_axis_rules, "activation_norm_length_routed")
      routed_seq_shards = _resolved_axis_product(
          self.mesh_axes, self.ici_parallelism, self.num_target_devices // max(self.num_slices, 1), routed_seq_axes
      ) * _resolved_axis_product(self.mesh_axes, self.dcn_parallelism, self.num_slices, routed_seq_axes)
      if self.max_target_length % (routed_seq_shards * self.num_moe_token_chunks) != 0:
        raise ValueError(
            f"num_moe_token_chunks={self.num_moe_token_chunks} must evenly divide the per-shard sequence length "
            f"(max_target_length={self.max_target_length}, activation_norm_length_routed sharding={routed_seq_shards})."
        )

    if self.moe_dropless_fallback == "step" and self.retry_num_moe_token_chunks > 1:
      rules_to_check = [("logical_axis_rules", self.logical_axis_rules)]
      if (
          self.eval_interval > 0
          and self.logical_axis_rules_for_eval
          and self.logical_axis_rules_for_eval != self.logical_axis_rules
      ):
        rules_to_check.append(("logical_axis_rules_for_eval", self.logical_axis_rules_for_eval))
      for rules_name, rules in rules_to_check:
        routed_seq_axes = axes_for_logical(rules, "activation_norm_length_routed")
        routed_seq_shards = _resolved_axis_product(
            self.mesh_axes, self.ici_parallelism, self.num_target_devices // max(self.num_slices, 1), routed_seq_axes
        ) * _resolved_axis_product(self.mesh_axes, self.dcn_parallelism, self.num_slices, routed_seq_axes)
        if self.max_target_length % (routed_seq_shards * self.retry_num_moe_token_chunks) != 0:
          raise ValueError(
              f"retry_num_moe_token_chunks={self.retry_num_moe_token_chunks} must evenly divide the per-shard "
              f"sequence length under {rules_name} (max_target_length={self.max_target_length}, "
              f"activation_norm_length_routed sharding={routed_seq_shards})."
          )

    if self.quantization in JAX_MX_QUANTIZATIONS:
      self._validate_jax_mx_quantization()

    # Diloco params
    # Resolve dcn_diloco_parallelism=-1 if left unspecified, using the same convention as dcn_data_parallelism.
    # num_diloco_replicas must be computed after this resolution, so we resolve it here rather than
    # relying on fill_unspecified_mesh_axes (which runs later during mesh creation).
    if self.dcn_diloco_parallelism == -1:
      other_dcn_product = prod(v for v in self.dcn_parallelism if v != -1)
      assert other_dcn_product > 0 and self.num_slices % other_dcn_product == 0, (
          f"Cannot resolve dcn_diloco_parallelism=-1: num_slices={self.num_slices} is not divisible "
          f"by the product of other DCN parallelism values ({other_dcn_product})."
      )
      self.dcn_diloco_parallelism = self.num_slices // other_dcn_product
      # Keep dcn_parallelism list consistent with the resolved value.
      diloco_idx = self.dcn_parallelism.index(-1)
      self.dcn_parallelism[diloco_idx] = self.dcn_diloco_parallelism
    self.num_diloco_replicas = int(self.ici_diloco_parallelism * self.dcn_diloco_parallelism)
    if self.enable_threaded_diloco:
      if not (self.enable_diloco and self.enable_streaming_diloco):
        raise ValueError("enable_threaded_diloco=True requires enable_diloco=True and enable_streaming_diloco=True.")
      if self.num_diloco_replicas < 2:
        raise ValueError(
            f"enable_threaded_diloco=True requires at least 2 DiLoCo replicas, got {self.num_diloco_replicas}."
        )
      if self.enable_checkpointing or self.enable_multi_tier_checkpointing or self.enable_emergency_checkpoint:
        raise ValueError(
            "enable_threaded_diloco=True does not support checkpointing yet; set enable_checkpointing=False,"
            " enable_multi_tier_checkpointing=False and enable_emergency_checkpoint=False."
        )
      if self.colocated_python_data_input:
        raise ValueError("enable_threaded_diloco=True does not support colocated_python_data_input.")
      if self.dataset_type not in (DatasetType.SYNTHETIC, DatasetType.GRAIN, DatasetType.TFDS, DatasetType.HF):
        raise ValueError(
            f"enable_threaded_diloco=True supports dataset_type synthetic, grain, tfds or hf, got {self.dataset_type}."
        )
      if "diloco" not in self.mesh_axes:
        raise ValueError(f"enable_threaded_diloco=True requires a 'diloco' axis in mesh_axes, got {self.mesh_axes}.")
      # Same schedule as fragmenter.get_streaming_schedule. A learner applies the outer value of the sync it sent;
      # SPMD streaming DiLoCo applies the latest one, which differs once the fragment is re-synced before the apply.
      steps_between_syncs = max(1, int(round(self.diloco_sync_period / max(1, self.num_diloco_fragments))))
      period = self.num_diloco_fragments * steps_between_syncs
      if self.num_communication_overlapping_steps >= period:
        raise ValueError(
            "enable_threaded_diloco=True requires num_communication_overlapping_steps"
            f" ({self.num_communication_overlapping_steps}) to be smaller than the streaming period"
            f" (num_diloco_fragments * steps between syncs = {period})."
        )
      # train_loop features that the threaded learners do not implement. (moe_dropless_fallback='step', which replays
      # the train step from train_loop, is already rejected with enable_diloco=True.)
      for flag in ("enable_rampup_batch_size", "enable_mllog", "elastic_enabled"):
        if getattr(self, flag):
          raise ValueError(f"enable_threaded_diloco=True does not support {flag}=True.")

    # (b/496973624) use_tokamax_gmm is incompatible with enable_diloco: drjax.map_fn wraps
    # the train step in jax.vmap over the diloco axis, which causes JAX to batch through
    # lax.scan (layer scan).
    # Tokamax's vmap_rule then tries to reconstruct GroupSizes with a batched 2-D value, but
    # GroupSizes.__post_init__ requires exactly a 1-D shape.
    # Threaded DiLoCo learners run the plain train step without drjax, so they are not affected.
    if self.enable_diloco and self.use_tokamax_gmm and not self.enable_threaded_diloco:
      raise ValueError(
          "use_tokamax_gmm=True is not compatible with enable_diloco=True due to a known "
          "incompatibility between tokamax's GroupSizes vmap_rule and JAX's scan batching. "
          "Please set use_tokamax_gmm=False."
      )

    self._validate_check_vma_is_supported()
    if self.defer_small_all_reduces:
      if not (self.use_ring_of_experts and self.sparse_matmul):
        raise ValueError(
            "defer_small_all_reduces requires use_ring_of_experts=True and sparse_matmul=True (the deferral is"
            " implemented on the ring-of-experts sparse_matmul path only)."
        )
      if self.moe_dropless_fallback == "layer":
        raise ValueError(
            "defer_small_all_reduces does not support moe_dropless_fallback='layer' (the in-layer fallback's two"
            " branches would emit per-chunk counts of different chunkings)."
        )

    # Final string-to-enum conversions if they haven't been coerced by pydantic yet.
    if isinstance(self.decoder_block, str):
      self.decoder_block = DecoderBlockType(self.decoder_block.lower())
    if isinstance(self.shard_mode, str):
      self.shard_mode = ShardMode(self.shard_mode.lower())
    if (
        self.prefetch_fsdp_weights
        and self.shard_mode == ShardMode.EXPLICIT
        and self.quantization
        and self.use_qwix_quantization
        and not _qwix_supports_explicit_sharding()
    ):
      raise ValueError(
          "prefetch_fsdp_weights=True with shard_mode='explicit' and use_qwix_quantization=True requires a qwix"
          " version that includes google/qwix#455 (explicit sharding support)."
      )
    if isinstance(self.te_comm_gemm_overlap, str):
      self.te_comm_gemm_overlap = TeCommGemmOverlapPolicy(self.te_comm_gemm_overlap.lower())

      if self.te_comm_gemm_overlap != TeCommGemmOverlapPolicy.DISABLED:
        self._validate_te_comm_gemm_overlap()
    if self.te_fp8_prefetch_dense:
      if self.quantization != "te_fp8_currentscaling":
        raise ValueError("te_fp8_prefetch_dense=True requires quantization='te_fp8_currentscaling'.")
      if self.te_comm_gemm_overlap != TeCommGemmOverlapPolicy.DISABLED:
        raise ValueError("te_fp8_prefetch_dense=True requires te_comm_gemm_overlap='disabled'.")
      if self.prefetch_fsdp_weights:
        raise ValueError(
            "te_fp8_prefetch_dense=True already all-gathers each dense kernel once per layer in FP8; use"
            " prefetch_fsdp_weights=False."
        )
      if self.shard_mode != ShardMode.AUTO:
        raise ValueError("te_fp8_prefetch_dense=True requires shard_mode='auto'.")

    constant_bound_config = getattr(self, "constant_bound_config", None)
    if isinstance(constant_bound_config, str):
      if constant_bound_config:
        self.constant_bound_config = [float(v.strip()) for v in constant_bound_config.split(",")]
      else:
        self.constant_bound_config = []

    if self.decoder_block == DecoderBlockType.QWEN3_CUSTOM_MOE:
      if self.moe_expert_input_dim != self.attention_output_dim:
        raise ValueError(
            f"For qwen3_custom_moe, moe_expert_input_dim ({self.moe_expert_input_dim}) "
            f"must be equal to attention_output_dim ({self.attention_output_dim})"
        )
    if self.model_name == "glm5.3-flash" and not self.use_m3_model:
      raise ValueError(
          "glm5.3-flash requires use_m3_model=True; legacy decoder_block is not" " supported for GLM-5.3-Flash."
      )
    if self.model_name == "granite-3.0-1b-a400m" and not self.use_m3_model:
      raise ValueError(
          "granite-3.0-1b-a400m requires use_m3_model=True; legacy decoder_block is not supported for GraniteMoe."
      )
    if self.model_name == "qwen4-35b-a3b" and not self.use_m3_model:
      raise ValueError(
          "qwen4-35b-a3b requires use_m3_model=True; legacy decoder_block is not supported for Qwen4-35B-A3B."
      )
    self.validate_ce_bf16_logits_residual(self)
    self.validate_lm_head_fsdp_as_vocab_tp(self)
    self.validate_query_proj_kernel_gather_once(self)
    self.validate_gather_scanned_kernels_once(self)
    self.validate_scan_remat_prevent_cse(self)
    _validate_fp8_fake_quant_hoist(self)
    _validate_fp8_moe_native_fwd(self)
    _validate_moe_gmm_fusion_mode(self)
    if self.selective_host_offload and not self.use_m3_model:
      raise ValueError("selective_host_offload=True requires use_m3_model=True; legacy decoder_block is not supported.")
    if self.selective_host_offload and self.lora.enable_lora:
      raise ValueError("selective_host_offload=True is not supported with lora.enable_lora=True.")
    if self.selective_host_offload and self.opt_type == "muon":
      raise ValueError("selective_host_offload=True is not supported with opt_type='muon'.")
    if self.selective_host_offload and self.param_update_stochastic_rounding:
      raise ValueError("selective_host_offload=True is not supported with param_update_stochastic_rounding=True.")
    if self.selective_host_offload and self.bf16_update_rounding != "nearest":
      raise ValueError(
          f"selective_host_offload=True is not supported with bf16_update_rounding={self.bf16_update_rounding!r}; "
          "only bf16_update_rounding='nearest' is supported."
      )
    return self


class RLConfig(
    LogitsAndLoss,
    Engram,
    ManifoldConstrainedHyperConnections,
    RematAndOffload,
    Attention,
    Llama4Attention,
    LayoutAndSharding,
    InferenceLayout,
    InferenceGeneral,
    PrefixCaching,
    Decoding,
    IciParallelism,
    DcnParallelism,
    PipelineParallelism,
    DilocoParams,
    HardwareAndMesh,
    ModelArchitecture,
    MTP,
    MoBa,
    MlaAttention,
    CompressedAttention,
    DeepSeek41,
    AttentionIndexer,
    SplashAttention,
    Qwen3Next,
    Qwen3_8FlashNext,
    Ming,
    MuseSpark,
    Muir,
    MultimodalGeneral,
    Muon,
    FineTuning,
    Distillation,
    DatasetGeneral,
    TfdsDataset,
    HfDataset,
    GrainDataset,
    OlmoGrainDataset,
    EmergencyCheckpointing,
    ElasticTraining,
    InferenceServer,
    InferenceBenchmark,
    HloDump,
    Goodput,
    GcpMonitoring,
    ManagedMLDiagnostics,
    PositionalEmbedding,
    Rope,
    YarnRope,
    MoEGeneral,
    MoEKernels,
    DeepSeekMoE,
    RunInfo,
    Checkpointing,
    OrbaxStorage,
    DataTypes,
    Tokenizer,
    AdamW,
    AdamPaxLowMemory,
    Optimizer,
    TrainingLoop,
    Quantization,
    VisionTower,
    VisionProjector,
    AudioEncoder,
    DevelopmentAndDebugging,
    Profiling,
    AOT,
    Metrics,
    Tensorboard,
    DerivedValues,
    RL,
    RLCluster,
    RLDataset,
    RLEvaluation,
    RLReward,
    RLSpecialTokens,
    VLLM,
):
  """
  Configuration for Reinforcement Learning in MaxText.
  """

  num_epoch: int = Field(1, ge=1, description="Number of epochs to train for.")
  eval_interval: int = Field(
      -1,
      description="Run evaluation every N training steps. -1 disables interval-based evaluation.",
  )
  enable_dropout: bool = Field(True, description="Enables dropout in the model.")
  dropout_rate: float = Field(0.0, ge=0.0, le=1.0, description="The dropout rate.")
  init_weights_seed: int = Field(0, description="Seed for model weight initialization.")
  log_period: int = Field(100, description="Frequency (in steps) to log metrics and flush to Tensorboard.")
  hf_access_token: None | str = Field(None, description="Hugging Face API access token.")
  enable_tunix_perf_metrics: bool = Field(
      False,
      description="Whether to enable Tunix-managed metrics measurement. The metrics will be uploaded to tensorboard.",
  )
  max_target_length: int = Field(2048, description="Maximum sequence length for the model.")
  max_prefill_predict_length: int = Field(64, description="Maximum length for the prefill stage in decoding.")
  train_steps: int = Field(
      -1,
      description=(
          "Total number of RL training steps. Automatically derived as"
          " dataset.num_batches * rl.num_iterations * dataset.train_fraction * num_epoch;"
          " any provided value is overwritten."
      ),
  )

  debug: bool = Field(False, description="Enable debug mode for RL.")

  cluster: RLCluster = Field(
      default_factory=RLCluster,
      description="Configuration for RL cluster.",
  )

  rl: RL = Field(
      default_factory=RL,
      description="Configuration for RL algorithms like Group Relative Policy Optimization (GRPO).",
  )

  dataset: RLDataset = Field(
      default_factory=RLDataset,
      description="Configuration for RL datasets.",
  )

  reward: RLReward = Field(
      default_factory=RLReward,
      description="Configuration for RL rewards.",
  )

  special_tokens: RLSpecialTokens = Field(
      default_factory=RLSpecialTokens,
      description="Configuration for RL special tokens.",
  )

  evaluation: RLEvaluation = Field(
      default_factory=RLEvaluation,
      description="Configuration for RL evaluation.",
  )

  vllm: VLLM = Field(
      default_factory=VLLM,
      description="Configuration for rollouts.",
  )

  @model_validator(mode="before")
  @classmethod
  def map_flat_fields_to_nested_models(cls, data: Any) -> Any:
    """Route flat top-level overrides into their matching nested model fields.

    Runs as a pydantic "before" validator so that flat keys in YAML configs or
    CLI overrides can populate a field of the same name inside a nested model
    without callers having to nest the override themselves.

    Args:
      data: The raw input to the model, as passed to pydantic's constructor.
        Only dicts are processed; anything else is returned unchanged.

    Returns:
      `data`, mutated in place so nested model dicts are pre-populated with
      the matching flat overrides. s
    """
    if not isinstance(data, dict):
      return data
    data = resolve_max_seq_tokens_per_device_alias(data)

    # Loop over every field declared in RLConfig
    for field_name, field_info in cls.model_fields.items():
      annotation = getattr(field_info, "annotation", None)

      # If the field is a nested Pydantic model
      if hasattr(annotation, "model_fields"):
        nested_dict = data.setdefault(field_name, {})
        if not isinstance(nested_dict, dict):
          nested_dict = {}
          data[field_name] = nested_dict

        # Check if any parameter of the nested model was passed as a flat key in `data`
        for inner_key in annotation.model_fields.keys():
          if inner_key in data:
            nested_dict[inner_key] = data[inner_key]

    # Map legacy step-based profiling flags to RL role-invocation profiling fields
    # when the invocation fields were not explicitly overridden. Because `pyconfig`
    # merges `post_train/rl.yml` into `data["rl"]` before constructing `RLConfig`,
    # `rl_dict` may already contain the `RL` model defaults; query `RL.model_fields`
    # dynamically rather than hardcoding default values.
    rl_dict = data.get("rl")
    if isinstance(rl_dict, dict):
      rl_fields = getattr(RL, "model_fields")
      default_start = rl_fields["profiler_start_invocation"].default
      if (
          "skip_first_n_steps_for_profiler" in data
          and "profiler_start_invocation" not in data
          and rl_dict.get("profiler_start_invocation", default_start) == default_start
      ):
        try:
          skip_steps = int(data["skip_first_n_steps_for_profiler"])
        except (TypeError, ValueError):
          skip_steps = -1
        if skip_steps >= 0:
          rl_dict["profiler_start_invocation"] = skip_steps
          data["profiler_start_invocation"] = skip_steps

      default_num = rl_fields["profiler_num_invocations"].default
      if (
          "profiler_steps" in data
          and "profiler_num_invocations" not in data
          and rl_dict.get("profiler_num_invocations", default_num) == default_num
      ):
        try:
          prof_steps = int(data["profiler_steps"])
        except (TypeError, ValueError):
          prof_steps = 0
        if prof_steps >= 1:
          rl_dict["profiler_num_invocations"] = prof_steps
          data["profiler_num_invocations"] = prof_steps

    return data

  @model_validator(mode="after")
  def set_derived_values_and_validate(self) -> "RLConfig":
    """Validate required RL config fields and fill in values derived from them.

    Runs as a post-init model validator: checks constraints and computes fields
    that depend on other fields so callers don't have to derive them by hand.

    Returns:
      This RLConfig instance, with derived fields populated in place.

    Raises:
      ValueError: If a required field is missing or a cross-field constraint
        is violated.
    """
    # Validate that model_name is set.
    model_name = getattr(self, "model_name", None)
    if model_name is None:
      raise ValueError("model_name is not set. Please pass model_name in your command.")
    _validate_moe_unsliced_prefused_wi(self)
    _validate_adam_pax_low_memory_options(self)
    _validate_moe_tc_kernels(self)
    MaxTextConfig.validate_moe_roe_packed_routing_gather(self)
    MaxTextConfig.validate_moe_ring_pipeline_and_row_major_rs(self)

    # With sequence packing on, a maximal sequence (prompt cap + generation
    # cap = max_target_length) must fit in one packed row. Tunix checks this
    # too, but only in the learner, after the models are already on the
    # accelerators; fail here, before any of that work.
    if 0 < self.max_seq_tokens_per_device < self.max_target_length:
      raise ValueError(
          f"max_seq_tokens_per_device ({self.max_seq_tokens_per_device}) must be at least "
          f"max_target_length ({self.max_target_length}) when sequence packing is enabled."
      )
    if self.decoder_block in (DecoderBlockType.QWEN3_NEXT, DecoderBlockType.QWEN3_5):
      gdn_context_parallel_size = (
          self.ici_context_parallelism
          * self.dcn_context_parallelism
          * self.ici_context_usp_ulysses_parallelism
          * self.dcn_context_usp_ulysses_parallelism
      )
      MaxTextConfig._validate_tokamax_gdn(  # pylint: disable=protected-access
          self,
          gdn_context_parallel_size,
          is_packed=bool(self.packing or self.max_seq_tokens_per_device > 0),
      )
      if not self.packing and self.max_seq_tokens_per_device > 0:
        raise ValueError(
            f"GatedDeltaNet ({self.decoder_block.value}) with max_seq_tokens_per_device > 0 requires packing=True: "
            "packed rows hold several sequences, and with packing=False GatedDeltaNet ignores their segment IDs "
            "in training."
        )
      if self.gdn_cp_mode == "head" and gdn_context_parallel_size > 1:
        if int(self.gdn_num_key_heads) % int(gdn_context_parallel_size) != 0:
          raise ValueError(
              f"gdn_cp_mode='head' requires gdn_num_key_heads ({self.gdn_num_key_heads}) to be divisible by "
              f"the GatedDeltaNet context-parallel size ({gdn_context_parallel_size})."
          )
      if self.gdn_gated_norm_layout != "auto" and not self.gdn_out_proj_token_minor:
        raise ValueError("gdn_gated_norm_layout != 'auto' requires gdn_out_proj_token_minor=True.")
      if (self.gdn_in_proj_kernel_order or self.gdn_fp8_projections) and self.shard_mode == ShardMode.EXPLICIT:
        raise ValueError("gdn_in_proj_kernel_order and gdn_fp8_projections require shard_mode='auto'.")
      if self.gdn_in_proj_kernel_order and self.gdn_cp_mode == "head" and gdn_context_parallel_size > 1:
        raise ValueError(
            "gdn_in_proj_kernel_order=True is incompatible with gdn_cp_mode='head' when context parallelism > 1."
        )
      MaxTextConfig._validate_gdn_projection_quantization(self)  # pylint: disable=protected-access
    else:
      MaxTextConfig._validate_tokamax_gdn(  # pylint: disable=protected-access
          self,
          1,
          is_packed=bool(self.packing or self.max_seq_tokens_per_device > 0),
      )
      if (
          self.gdn_in_proj_kernel_order
          or self.gdn_out_proj_token_minor
          or self.gdn_gated_norm_layout != "auto"
          or self.gdn_fp8_projections
          or not self.gdn_pin_in_proj_output_layout
      ):
        raise ValueError(
            "GatedDeltaNet projection/norm layout options (gdn_in_proj_kernel_order, gdn_out_proj_token_minor, "
            "gdn_gated_norm_layout, gdn_fp8_projections, gdn_pin_in_proj_output_layout) require a GatedDeltaNet "
            "decoder_block ('qwen3_next' or 'qwen3_5')."
        )

    if self.decoder_block == DecoderBlockType.MUSE_SPARK:
      if self.ici_pipeline_parallelism > 1 or self.dcn_pipeline_parallelism > 1:
        raise ValueError("muse_spark does not support pipeline parallelism; do not enable pipeline parallelism.")
      rl_shard_mode = ShardMode(self.shard_mode.lower()) if isinstance(self.shard_mode, str) else self.shard_mode
      if rl_shard_mode == ShardMode.EXPLICIT:
        raise ValueError("Decoder 'muse_spark' is not supported with 'explicit' sharding.")

    # Set tokenizer_path based on model_name if not explicitly provided.
    tokenizer_path = getattr(self, "tokenizer_path", None)
    if tokenizer_path is None:
      if model_name in HF_IDS:
        self.tokenizer_path = HF_IDS[model_name]
        self.tokenizer_type = TokenizerType.HUGGINGFACE
      else:
        raise ValueError(
            "model_name not found in HF_IDS in maxtext/src/maxtext/utils/globals.py. \
          Please pass tokenizer_path in your command."
        )

    # Shared with MaxTextConfig.set_derived_values_and_validate (this class does not inherit it).
    _apply_m3_ep_as_cp_logical_axis_rules(self)
    validate_loss_free_load_balancing(self)
    validate_compress_ratios(self)
    validate_deepseek41(self)
    validate_muon_ns_fp8_steps(self)

    if self.optimizer_memory_host_offload:
      raise ValueError(
          "optimizer_memory_host_offload=True is not supported on the post-training "
          "RL path because the underlying Tunix RLCluster/Trainer does not "
          "support host offloading of the optimizer state."
      )
    if self.optimizer_device_resident_gib > 0:
      raise ValueError(
          "optimizer_device_resident_gib > 0 is not supported on RLConfig (the Tunix RLCluster/Trainer path, which "
          "does not support optimizer_memory_host_offload); use MaxTextConfig with MaxTextTrainingEngine for "
          "distributed RL optimizer host offload with a device-resident budget."
      )
    if self.selective_host_offload:
      raise ValueError(
          "selective_host_offload=True is not supported on the post-training "
          "RL path because the underlying Tunix RLCluster/Trainer does not "
          "support selectively host-offloaded parameters or optimizer state."
      )

    if self.num_vocab_tiling > 1:
      raise ValueError(
          f"Vocab Tiling is not supported with RL. "
          f"num_vocab_tiling was configured to {self.num_vocab_tiling}, but it must be 1 when running train_rl."
      )

    max_utils.check_no_load_balanced_context_parallelism(self, "train_rl")

    # Set checkpoint_dir based on run_name and base_output_directory, unless set explicitly.
    if self.checkpoint_dir:
      checkpoint_dir = self.checkpoint_dir
    elif self.run_name and self.base_output_directory:
      checkpoint_dir = os.path.join(self.base_output_directory, self.run_name, "checkpoints", "")
    else:
      checkpoint_dir = os.path.join(os.path.abspath("maxtext_output"), "checkpoints", "")
    object.__setattr__(self, "checkpoint_dir", checkpoint_dir)

    # Set tensorboard_dir based on run_name and base_output_directory.
    if self.run_name and self.base_output_directory:
      tensorboard_dir = os.path.join(self.base_output_directory, self.run_name, "tensorboard", "")
    else:
      tensorboard_dir = os.path.join(os.path.abspath("maxtext_output"), "tensorboard", "")
    object.__setattr__(self, "tensorboard_dir", tensorboard_dir)

    # Managed ML Diagnostics: derive the run directory and fail at config time
    # on combinations that would only surface mid-run.
    object.__setattr__(
        self,
        "managed_mldiagnostics_dir",
        derive_managed_mldiagnostics_dir(
            self.base_output_directory,
            self.run_name,
            self.managed_mldiagnostics_storage_path,
        ),
    )
    if self.managed_mldiagnostics:
      if not self.managed_mldiagnostics_dir or not self.managed_mldiagnostics_dir.startswith("gs://"):
        raise ValueError(
            "managed_mldiagnostics=True requires a gs:// run directory: set"
            " run_name and either managed_mldiagnostics_storage_path or"
            " base_output_directory to a gs:// path (derived"
            f" managed_mldiagnostics_dir={self.managed_mldiagnostics_dir!r})."
        )
      if self.profiler == ProfilerType.XPLANE and self.managed_mldiagnostics_on_demand_profiling:
        raise ValueError(
            "managed_mldiagnostics_on_demand_profiling=True cannot be combined"
            " with profiler=xplane on the RL path: an on-demand capture during"
            " a programmatic trace session fails with 'profile already"
            " started'. Set managed_mldiagnostics_on_demand_profiling=False (or"
            " profiler='')."
        )

    if self.rl.profiler_max_num_hosts > 1:
      if self.profiler != ProfilerType.XPLANE:
        raise ValueError(f"rl.profiler_max_num_hosts > 1 requires profiler=xplane, got profiler={self.profiler!r}.")
      import pathwaysutils  # pylint: disable=import-outside-toplevel

      if not pathwaysutils.is_pathways_backend_used():
        raise ValueError("rl.profiler_max_num_hosts > 1 is only supported on the Pathways backend (JAX_PLATFORMS=proxy).")

    # Slice configuration
    if not (
        (self.cluster.num_trainer_slices == -1 and self.cluster.num_samplers_slices == -1)
        or (self.cluster.num_trainer_slices > 0 and self.cluster.num_samplers_slices > 0)
    ):
      raise ValueError("`num_trainer_slices` and `num_samplers_slices` must be both -1 or both positive.")
    self.num_slices = 1 if self.cluster.num_trainer_slices == -1 else -1

    # Set train_steps based on the number of batches, iterations, train fraction, and epochs.
    self.train_steps = int(
        self.dataset.num_batches * self.rl.num_iterations * self.dataset.train_fraction * self.num_epoch
    )

    # Set learning_rate_schedule_steps based on train_steps if not explicitly provided.
    # `learning_rate_schedule_steps` is declared on the `Optimizer` mixin; pylint's MRO walk over
    # RLConfig's many bases does not always reach it, so this is a (nondeterministic) false positive.
    if self.learning_rate_schedule_steps == -1:  # pylint: disable=access-member-before-definition
      self.learning_rate_schedule_steps = self.train_steps

    # Rollout parallelism checks
    for name, val in [
        ("rollout_tensor_parallelism", self.cluster.rollout_tensor_parallelism),
        ("rollout_data_parallelism", self.cluster.rollout_data_parallelism),
        ("rollout_expert_parallelism", self.cluster.rollout_expert_parallelism),
    ]:
      if val != -1 and val <= 0:
        raise ValueError(f"`{name}` must be -1 or > 0, got {val}.")
    _resolve_moe_quant_dtype_aliases(self)
    if self.num_experts > 1:
      _validate_moe_quant_dtypes(self)
    _validate_weight_planner(self)

    # Dynamically inject model dimensions.
    emb_scale, num_head_scale, mlp_dim_scale, layer_scale = get_individual_scales(self.global_parameter_scale)
    self.emb_dim = int((2**emb_scale) * self.base_emb_dim)
    self.num_query_heads = int((2**num_head_scale) * self.base_num_query_heads)
    self.num_kv_heads = int((2**num_head_scale) * self.base_num_kv_heads)
    self.mlp_dim = int((2**mlp_dim_scale) * self.base_mlp_dim)
    self.moe_mlp_dim = int((2**mlp_dim_scale) * getattr(self, "base_moe_mlp_dim", 0))
    self.num_decoder_layers = int((2**layer_scale) * self.base_num_decoder_layers)
    _validate_weight_sparsity(self)
    _validate_distill_remat_and_features(self)
    _validate_offline_grpo(self)
    _validate_distill_fused_lm_head(self)
    if self.use_te_dsa:
      validate_te_dsa(self)
    elif self.te_dsa_sparse_kl:
      raise ValueError("`te_dsa_sparse_kl=True` requires `use_te_dsa=True`.")
    validate_deepseek4_packing(self)
    MaxTextConfig._apply_dense_grad_reduce(self, require_rule=False)  # pylint: disable=protected-access
    MaxTextConfig._validate_moe_wo_fsdp_on_mlp(self, require_rule=False)  # pylint: disable=protected-access
    _resolve_prune_shared_indexers(self)
    _validate_index_share(self)
    validate_loss_free_load_balancing(self)
    if self.use_dp_sft:
      raise ValueError("use_dp_sft=True is not supported with RLConfig / train_rl.")

    # Mirror into internal MaxText fields for backward compatibility.
    train_micro_batch_size = getattr(self.dataset, "train_micro_batch_size", -1)
    batch_size = getattr(self.dataset, "batch_size", 1)
    if train_micro_batch_size <= 0:
      train_micro_batch_size = batch_size
    self.micro_batch_size_to_train_on = train_micro_batch_size
    self.steps = self.train_steps

    MaxTextConfig._validate_te_quantized_operands(self)  # pylint: disable=protected-access
    if self.remat_policy == "custom":
      tensors = [
          "decoder_layer_input",
          "indexer_cutoff_threshold",
          "context",
          "ulysses_qkv",
          "mlpwi",
          "moe_mlpwi_0",
          "moe_x_sorted",
          "moe_routed_output",
          "moe_routing_maps",
          "moe_packed_routing_maps",
          "moe_combined",
          "moe_tc_routing_checkpoint",
          "moe_mlpwi_1",
          "moe_mlpwo",
          "te_moe_dispatch_remat_location",
          "mlpwi_0",
          "mlpwi_1",
          "mlpwo",
          "query_proj",
          "key_proj",
          "value_proj",
          "kv_proj",
          "query_wa_proj",
          "kv_wa_proj",
          "mla_kv",
          "mla_q",
          "qkv_proj",
          "indexer_teacher",
          "attention_out",
          "out_proj",
          "gdn",
          "gdn_states",
          "gdn_cp_state",
          "pre_expert_norm",
          "te_quantized_operands",
      ]
      if self.gdn in ("device", "offload") and self.gdn_states in ("device", "offload") and self.gdn != self.gdn_states:
        raise ValueError(
            "GDN custom remat settings cannot place 'gdn' and 'gdn_states' in different storage tiers "
            f"(got gdn={self.gdn!r}, gdn_states={self.gdn_states!r}) because both include "
            "['gdn_core_attn_out', 'gdn_t_inv', 'gdn_chunk_states']."
        )
      _resolve_custom_remat_tensor_lists(self, tensors)
    if self.sa_context_split_device_heads > 0 or self.sa_context_offload_fp8 or self.sa_context_device_fp8:
      if self.remat_policy != "custom":
        raise ValueError(
            "sa_context_split_device_heads, sa_context_offload_fp8, and sa_context_device_fp8 require"
            f" remat_policy='custom', got remat_policy={self.remat_policy!r}."
        )
      if "context_device" not in self.tensors_on_device:
        self.tensors_on_device.append("context_device")
      if "context_offload" not in self.tensors_to_offload:
        self.tensors_to_offload.append("context_offload")
    _validate_moe_packed_routing_maps(self)

    _validate_remat_policy(
        self.remat_policy,
        prefetch_fsdp_weights=self.prefetch_fsdp_weights,
        using_pipeline_parallelism=self.ici_pipeline_parallelism > 1 or self.dcn_pipeline_parallelism > 1,
        enable_batch_split=self.enable_batch_split,
    )
    _validate_batch_split(self)
    _validate_serve_fp8_dense(self)
    _validate_fp8_fake_quant(self)
    MaxTextConfig._validate_context_parallel_attention_load_balance(self)  # pylint: disable=protected-access
    MaxTextConfig.validate_moe_quantize_combine_bwd_method(self)
    MaxTextConfig.validate_moe_quantize_a2a_methods(self)

    def get_parallelism_map(prefix: str) -> dict[str, int]:
      return {
          "diloco": getattr(self, f"{prefix}_diloco_parallelism"),
          "data": getattr(self, f"{prefix}_data_parallelism"),
          "stage": getattr(self, f"{prefix}_pipeline_parallelism"),
          "fsdp": getattr(self, f"{prefix}_fsdp_parallelism"),
          "fsdp_transpose": getattr(self, f"{prefix}_fsdp_transpose_parallelism"),
          "sequence": getattr(self, f"{prefix}_sequence_parallelism"),
          "context": getattr(self, f"{prefix}_context_parallelism"),
          "context_usp_ulysses": getattr(self, f"{prefix}_context_usp_ulysses_parallelism"),
          "context_autoregressive": getattr(self, f"{prefix}_context_autoregressive_parallelism"),
          "tensor": getattr(self, f"{prefix}_tensor_parallelism"),
          "tensor_sequence": getattr(self, f"{prefix}_tensor_sequence_parallelism"),
          "model": getattr(self, f"{prefix}_tensor_parallelism"),
          "expert": getattr(self, f"{prefix}_expert_parallelism"),
          "autoregressive": getattr(self, f"{prefix}_autoregressive_parallelism"),
          "attn_dp": 1,
          "attn_dp_expert": 1,
          "dcp": 1,
          "pcp": 1,
      }

    ici_map = get_parallelism_map("ici")
    self.ici_parallelism = _resolve_parallelism(self.ici_parallelism, ici_map, self.mesh_axes)

    dcn_map = get_parallelism_map("dcn")
    self.dcn_parallelism = _resolve_parallelism(self.dcn_parallelism, dcn_map, self.mesh_axes)
    validate_deepseek41_dspark_parallelism(self)

    if self.model_name == "qwen4-35b-a3b" and not self.use_m3_model:
      raise ValueError(
          "qwen4-35b-a3b requires use_m3_model=True; legacy decoder_block is not supported for Qwen4-35B-A3B."
      )
    MaxTextConfig.validate_ce_bf16_logits_residual(self)
    MaxTextConfig.validate_lm_head_fsdp_as_vocab_tp(self)
    MaxTextConfig.validate_query_proj_kernel_gather_once(self)
    MaxTextConfig.validate_gather_scanned_kernels_once(self)
    MaxTextConfig.validate_scan_remat_prevent_cse(self)
    MaxTextConfig.validate_fused_attention_kernels(self)
    _validate_fp8_fake_quant_hoist(self)
    _validate_fp8_moe_native_fwd(self)
    _validate_moe_gmm_fusion_mode(self)
    return self
