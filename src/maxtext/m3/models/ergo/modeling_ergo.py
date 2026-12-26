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

"""Pure Flax NNX implementation of the Amazon Ergo (1.1T / 55B active) MoE model for MaxText m3."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import json
import math
import os
from typing import Any

import jax.numpy as jnp
from maxtext.m3.core import remat as m3_core_remat

_ERGO_DEFAULT_ROUTED_SCALING = math.sqrt(8.0)
_DTYPE_ALIASES: dict[str, Any] = {
    "bf16": jnp.bfloat16,
    "fp16": jnp.float16,
    "f16": jnp.float16,
    "fp32": jnp.float32,
    "f32": jnp.float32,
    "fp64": jnp.float64,
    "f64": jnp.float64,
}


def _resolve_jnp_dtype(dt: Any) -> jnp.dtype:
  """Resolves a string, dtype, or enum-like object into a `jnp.dtype`."""
  raw = getattr(dt, "value", dt)
  if isinstance(raw, str):
    key = raw.strip().lower()
    target = _DTYPE_ALIASES[key] if key in _DTYPE_ALIASES else getattr(jnp, key, None)
  else:
    target = raw
  if target is None:
    raise ValueError(f"Unsupported dtype: {raw!r}")
  try:
    return jnp.dtype(target)
  except (TypeError, ValueError) as exc:
    raise ValueError(f"Unsupported dtype: {raw!r}") from exc


@dataclasses.dataclass(frozen=True)
class ErgoConfig:
  """Configuration for Amazon Ergo (`Amazon-FMR/Ergo` / `Ergo-bf16` defaults)."""

  vocab_size: int = 262144
  hidden_size: int = 8192
  num_hidden_layers: int = 64
  num_attention_heads: int = 64
  num_key_value_heads: int = 8
  head_dim: int = 128
  first_dense_intermediate_size: int = 32768
  num_dense_blocks: int = 1
  moe_intermediate_size: int = 4096
  shared_intermediate_size: int = 8192
  num_experts: int = 256
  num_experts_per_tok: int = 8
  moe_routed_scaling_factor: float = _ERGO_DEFAULT_ROUTED_SCALING
  sliding_window: int = 512
  global_attention_every_n_layers: int = 4
  global_attention_scale: float | None = None
  max_position_embeddings: int = 1048576
  rms_norm_eps: float = 1e-12
  rope_theta: float = 1000000.0
  initializer_range: float = 0.02
  tie_word_embeddings: bool = False
  router_aux_loss_coef: float = 0.0
  dtype: str = "bfloat16"
  weight_dtype: str = "bfloat16"
  scan_layers: bool = True
  param_scan_axis: int = 0
  remat_policy: str = "none"
  attention: str = "autoselected"
  kernel_backend: str | None = None
  sa_gqa_head_stacking: bool = False
  float32_logits: bool = True
  max_target_length: int = 128
  sparse_matmul: bool = True
  use_tokamax_gmm: bool = True
  use_gmm_v2: bool = True
  megablox: bool = False
  capacity_factor: float = -1.0
  ragged_buffer_factor: float = -1.0
  moe_dropless_buffer_factor: float = -1.0
  use_ragged_sort: bool = False
  hardware: str = "tpu"

  def __post_init__(self) -> None:
    if self.hidden_size <= 0 or self.head_dim <= 0 or self.head_dim % 2 != 0:
      raise ValueError(f"hidden_size ({self.hidden_size}) and even head_dim ({self.head_dim}) must be positive.")
    if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
      raise ValueError("num_attention_heads and num_key_value_heads must be positive.")
    if self.num_attention_heads % self.num_key_value_heads != 0:
      raise ValueError(
          f"num_attention_heads ({self.num_attention_heads}) must divide by "
          f"num_key_value_heads ({self.num_key_value_heads})."
      )
    if self.num_hidden_layers <= 0:
      raise ValueError(f"num_hidden_layers ({self.num_hidden_layers}) must be positive.")
    if self.global_attention_every_n_layers <= 0:
      raise ValueError(f"global_attention_every_n_layers ({self.global_attention_every_n_layers}) must be positive.")
    if not 0 <= self.num_dense_blocks <= self.num_hidden_layers:
      raise ValueError(f"num_dense_blocks ({self.num_dense_blocks}) must be in [0, {self.num_hidden_layers}].")
    if self.num_hidden_layers >= 4 and self.num_dense_blocks != 1:
      raise ValueError(f"Ergo 4-layer super-block layout requires num_dense_blocks=1, got {self.num_dense_blocks}.")
    if self.num_hidden_layers >= 4 and self.global_attention_every_n_layers != 4:
      raise ValueError(
          f"Ergo 4-layer super-block layout requires global_attention_every_n_layers=4, "
          f"got {self.global_attention_every_n_layers}."
      )
    if self.num_hidden_layers > 4 and (self.num_hidden_layers - 4) % 4 != 0:
      raise ValueError(
          f"Ergo requires (num_hidden_layers - 4) divisible by 4 when > 4 layers; got {self.num_hidden_layers}."
      )
    if not 1 <= self.num_experts_per_tok <= self.num_experts:
      raise ValueError(f"num_experts_per_tok ({self.num_experts_per_tok}) must be in [1, {self.num_experts}].")
    if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0:
      raise ValueError(f"rms_norm_eps must be > 0, got {self.rms_norm_eps}.")
    if self.sliding_window <= 0:
      raise ValueError(f"sliding_window must be > 0, got {self.sliding_window}.")
    r_pol = "none" if self.remat_policy is None else self.remat_policy
    if not isinstance(r_pol, str):
      raise TypeError(f"ErgoConfig.remat_policy must be str, got {type(r_pol).__name__}.")
    r_pol_lower = r_pol.lower()
    if r_pol_lower not in m3_core_remat.REMAT_POLICIES:
      raise ValueError(f"Unsupported remat_policy {self.remat_policy!r}; expected {m3_core_remat.REMAT_POLICIES}.")
    if r_pol_lower != self.remat_policy:
      object.__setattr__(self, "remat_policy", r_pol_lower)
    object.__setattr__(self, "dtype", _resolve_jnp_dtype(self.dtype).name)
    object.__setattr__(self, "weight_dtype", _resolve_jnp_dtype(self.weight_dtype).name)

  def is_sliding_layer(self, layer_idx: int) -> bool:
    """Returns True for sliding-window RoPE layers and False for global NoPE layers."""
    return (layer_idx + 1) % self.global_attention_every_n_layers != 0

  def is_dense_layer(self, layer_idx: int) -> bool:
    """Returns True for leading dense MLP layers and False for sparse MoE layers."""
    return layer_idx < self.num_dense_blocks

  @classmethod
  def from_config(cls, config: Any, **overrides: Any) -> ErgoConfig:
    """Builds `ErgoConfig` from `ErgoConfig`, MaxTextConfig, m3 BaseConfig, HF config, or dict."""
    if isinstance(config, cls):
      return dataclasses.replace(config, **overrides) if overrides else config

    use_m3 = config.get("use_m3_model") if isinstance(config, Mapping) else getattr(config, "use_m3_model", None)
    if use_m3 is not None and not use_m3:
      raise ValueError("Ergo requires use_m3_model=True.")

    def _get_with_key(primary: str, *fallbacks: str, default: Any = dataclasses.MISSING) -> tuple[Any, str | None]:
      for key in (primary, *fallbacks):
        if isinstance(config, Mapping):
          if key in config and config[key] is not None:
            return config[key], key
        elif hasattr(config, key):
          val = getattr(config, key)
          if val is not None:
            return val, key
      if default is not dataclasses.MISSING:
        return default, None
      raise KeyError(f"Missing required config attribute {primary!r}.")

    def _get(primary: str, *fallbacks: str, default: Any = dataclasses.MISSING) -> Any:
      return _get_with_key(primary, *fallbacks, default=default)[0]

    hidden_size = int(_get("hidden_size", "emb_dim", "base_emb_dim", default=8192))
    num_q_heads = int(_get("num_attention_heads", "num_query_heads", "base_num_query_heads", default=64))
    raw_head_dim = _get("head_dim", default=0)
    if raw_head_dim and int(raw_head_dim) > 0:
      head_dim = int(raw_head_dim)
    else:
      if hidden_size % num_q_heads != 0:
        raise ValueError(
            f"hidden_size ({hidden_size}) must divide by num_attention_heads ({num_q_heads}) "
            "when head_dim is omitted or non-positive."
        )
      head_dim = hidden_size // num_q_heads

    moe_inter = int(_get("moe_intermediate_size", "moe_mlp_dim", "base_moe_mlp_dim", default=4096))
    raw_shared_inter = _get("shared_intermediate_size", default=None)
    if raw_shared_inter is not None:
      shared_inter = int(raw_shared_inter)
    else:
      shared_experts = int(_get("shared_experts", "num_shared_experts", default=2))
      shared_inter = max(1, shared_experts) * moe_inter

    raw_window, window_key = _get_with_key("local_attention_window", "sliding_window", "sliding_window_size", default=512)
    # base.yml uses sliding_window_size=0 as an unset sentinel.
    sliding_window = 512 if (window_key == "sliding_window_size" and int(raw_window) == 0) else int(raw_window)

    raw_cycle, cycle_key = _get_with_key(
        "global_attention_every_n_layers", "inhomogeneous_layer_cycle_interval", default=4
    )
    # base.yml uses inhomogeneous_layer_cycle_interval=1 as an unset sentinel.
    global_every = 4 if (cycle_key == "inhomogeneous_layer_cycle_interval" and int(raw_cycle) == 1) else int(raw_cycle)

    raw_dense_blocks = _get("num_dense_blocks", "first_num_dense_layers", default=1)
    num_dense = int(raw_dense_blocks)

    raw_remat = _get("remat_policy", default="none")
    if raw_remat is None or raw_remat is False:
      remat_str = "none"
    elif raw_remat is True:
      remat_str = "full"
    else:
      remat_str = str(getattr(raw_remat, "value", raw_remat)).lower()

    dtype_val = _get("dtype", "compute_dtype", "torch_dtype", default="bfloat16")
    weight_dtype_val = _get("weight_dtype", "param_dtype", "dtype", "torch_dtype", default="bfloat16")

    raw_attn = _get("attention", default="autoselected")
    attn_str = str(getattr(raw_attn, "value", raw_attn))
    raw_kb = _get("kernel_backend", default=None)
    kb_str = None if raw_kb is None else str(getattr(raw_kb, "value", raw_kb))
    raw_hw = _get("hardware", default="tpu")
    hw_str = str(getattr(raw_hw, "value", raw_hw))

    raw_dbf = _get("moe_dropless_buffer_factor", default=-1.0)
    dbf_val = -1.0 if raw_dbf is None else float(raw_dbf)

    kwargs: dict[str, Any] = {
        "vocab_size": int(_get("vocab_size", default=262144)),
        "hidden_size": hidden_size,
        "num_hidden_layers": int(_get("num_hidden_layers", "num_decoder_layers", "base_num_decoder_layers", default=64)),
        "num_attention_heads": num_q_heads,
        "num_key_value_heads": int(_get("num_key_value_heads", "num_kv_heads", "base_num_kv_heads", default=8)),
        "head_dim": head_dim,
        "first_dense_intermediate_size": int(
            _get("first_dense_intermediate_size", "mlp_dim", "base_mlp_dim", default=32768)
        ),
        "num_dense_blocks": num_dense,
        "moe_intermediate_size": moe_inter,
        "shared_intermediate_size": shared_inter,
        "num_experts": int(_get("num_experts", "num_local_experts", default=256)),
        "num_experts_per_tok": int(_get("num_experts_per_tok", default=8)),
        "moe_routed_scaling_factor": float(
            _get("moe_routed_scaling_factor", "routed_scaling_factor", default=_ERGO_DEFAULT_ROUTED_SCALING)
        ),
        "sliding_window": sliding_window,
        "global_attention_every_n_layers": global_every,
        "global_attention_scale": _get("global_attention_scale", default=None),
        "max_position_embeddings": int(_get("max_position_embeddings", default=1048576)),
        "rms_norm_eps": float(_get("rms_norm_eps", "normalization_layer_epsilon", default=1e-12)),
        "rope_theta": float(_get("rope_theta", "rope_max_timescale", default=1000000.0)),
        "initializer_range": float(_get("initializer_range", default=0.02)),
        "tie_word_embeddings": bool(_get("tie_word_embeddings", "logits_via_embedding", default=False)),
        "router_aux_loss_coef": float(_get("router_aux_loss_coef", "load_balance_loss_weight", default=0.0)),
        "dtype": dtype_val,
        "weight_dtype": weight_dtype_val,
        "scan_layers": bool(_get("scan_layers", default=True)),
        "param_scan_axis": int(_get("param_scan_axis", default=0)),
        "remat_policy": remat_str,
        "attention": attn_str,
        "kernel_backend": kb_str,
        "sa_gqa_head_stacking": bool(_get("sa_gqa_head_stacking", default=False)),
        "float32_logits": bool(_get("float32_logits", default=True)),
        "max_target_length": int(_get("max_target_length", default=128)),
        "sparse_matmul": bool(_get("sparse_matmul", default=True)),
        "use_tokamax_gmm": bool(_get("use_tokamax_gmm", default=True)),
        "use_gmm_v2": bool(_get("use_gmm_v2", default=True)),
        "megablox": bool(_get("megablox", default=False)),
        "capacity_factor": float(_get("capacity_factor", default=-1.0)),
        "ragged_buffer_factor": float(_get("ragged_buffer_factor", default=-1.0)),
        "moe_dropless_buffer_factor": dbf_val,
        "use_ragged_sort": bool(_get("use_ragged_sort", default=False)),
        "hardware": hw_str,
    }
    kwargs.update(overrides)
    return cls(**kwargs)

  from_maxtext_config = from_config

  @classmethod
  def from_hf_config_json(cls, path_or_dict: str | os.PathLike[str] | Mapping[str, Any], **overrides: Any) -> ErgoConfig:
    """Loads `ErgoConfig` from a HuggingFace `config.json` path, directory, or dict."""
    if isinstance(path_or_dict, Mapping):
      raw = dict(path_or_dict)
    else:
      cfg_path = os.fspath(path_or_dict)
      if os.path.isdir(cfg_path):
        cfg_path = os.path.join(cfg_path, "config.json")
      with open(cfg_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return cls.from_config(raw, **overrides)
