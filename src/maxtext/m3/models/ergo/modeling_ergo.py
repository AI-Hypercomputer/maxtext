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

from collections.abc import Mapping, Sequence
import dataclasses
import json
import math
import os
import struct
from typing import Any, NamedTuple

from flax import nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.core import moe as m3_moe
from maxtext.m3.core import remat as m3_core_remat
from maxtext.m3.core import sharding as m3_sharding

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


def _two_pi_chunks() -> tuple[float, float, float, float]:
  """Splits `2*pi` into 4 exact float32 chunks (`3x` 12-bit hi + remainder)."""
  rem, chunks = 2.0 * math.pi, []
  for mask in (0xFFFFF000, 0xFFFFF000, 0xFFFFF000, 0xFFFFFFFF):
    c = struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", rem))[0] & mask))[0]
    chunks.append(c)
    rem -= c
  return (chunks[0], chunks[1], chunks[2], chunks[3])


_TWO_PI_CHUNKS = _two_pi_chunks()
_INV_TWO_PI = 1.0 / (2.0 * math.pi)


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


def _promoted_fp32_dtype(dt: Any) -> jnp.dtype:
  """Promotes bfloat16/float32 to float32 while preserving float64 when x64 is enabled."""
  return jnp.promote_types(jnp.dtype(dt), jnp.float32)


def _split_f32(x: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Splits a `float32` array into exact 12-bit `hi` and residual `lo` without XLA folding."""
  hi = jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(x, jnp.uint32) & jnp.uint32(0xFFFFF000), jnp.float32)
  return hi, x - hi


def _two_prod_f32(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Computes error-free `float32` product `(p, err)` such that `a * b == p + err`."""
  p = a * b
  a_hi, a_lo = _split_f32(a)
  b_hi, b_lo = _split_f32(b)
  return p, ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo


def _safe_act_axes(
    sharding: m3_sharding.Sharding, axes: Sequence[str | None], shape: Sequence[int]
) -> tuple[str | None, ...]:
  """Relaxes unaligned activation axes to `None` under an ambient mesh."""
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or len(axes) != len(shape):
    return tuple(axes)
  m3_sharding.ambient_mesh_is_explicit()
  out: list[str | None] = []
  for dim, ax in zip(shape, axes):
    mapped = None if ax is None else sharding.map_axis(ax, "", m3_sharding.TensorType.ACTIVATION)
    names = (mapped,) if isinstance(mapped, str) else tuple(mapped or ())
    shards = math.prod(int(mesh.shape.get(n, 1)) for n in names)
    out.append(None if (ax is None or (shards > 1 and int(dim) % shards != 0)) else ax)
  return tuple(out)


def _match_cache_sharding(arr: jax.Array, cache: jax.Array) -> jax.Array:
  """Matches `arr` sharding to `cache` on Explicit meshes before `dynamic_update_slice`."""
  if jax.sharding.get_abstract_mesh().empty or not m3_sharding.ambient_mesh_is_explicit():
    return arr
  cache_shd = jax.typeof(cache).sharding
  return jax.sharding.reshard(arr, cache_shd) if jax.typeof(arr).sharding != cache_shd else arr


def _relu2(x: jax.Array) -> jax.Array:
  """Squared ReLU activation matching reference `ACT2FN[relu2]`."""
  return jnp.square(jax.nn.relu(x))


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


class ErgoRouterBias(nnx.Variable):
  """Non-trainable router score-correction bias (`nnx.Variable` ignored by optimizer grads)."""


class ErgoKVCache(NamedTuple):
  """Per-layer KV-cache lists of `(batch, max_seq_len, num_kv_heads, head_dim)` arrays."""

  k_cache: list[jax.Array]
  v_cache: list[jax.Array]


def init_kv_cache(
    config: ErgoConfig,
    batch_size: int,
    max_seq_len: int,
    dtype: Any = None,
    *,
    mesh: Mesh | None = None,
    sharding: m3_sharding.Sharding | None = None,
) -> ErgoKVCache:
  """Allocates zero-initialized per-layer KV caches for `ErgoModel` autoregressive decode."""
  cache_dt = _resolve_jnp_dtype(dtype if dtype is not None else config.dtype)
  shape = (batch_size, max_seq_len, config.num_key_value_heads, config.head_dim)
  eff_s = sharding or m3_sharding.DefaultSharding()
  had_ambient = not jax.sharding.get_abstract_mesh().empty
  with m3_sharding.enter_mesh_scope(mesh):
    kv_axes = _safe_act_axes(eff_s, ("batch", "kv_length", "kv_heads", "head_dim"), shape)
    has_mesh = not jax.sharding.get_abstract_mesh().empty
    jit_ns = (
        jax.sharding.NamedSharding(mesh, eff_s("kv_cache", kv_axes, m3_sharding.TensorType.ACTIVATION))
        if (isinstance(mesh, Mesh) and not had_ambient and has_mesh)
        else None
    )
    is_exp = m3_sharding.ambient_mesh_is_explicit()

    def _alloc() -> jax.Array:
      arr = jnp.zeros(shape, dtype=cache_dt)
      if jit_ns is not None and isinstance(arr, jax.core.Tracer):
        return jax.device_put(arr, jit_ns) if is_exp else jax.lax.with_sharding_constraint(arr, jit_ns)
      return eff_s.constrain(arr, "kv_cache", kv_axes)

    return ErgoKVCache(
        k_cache=[_alloc() for _ in range(config.num_hidden_layers)],
        v_cache=[_alloc() for _ in range(config.num_hidden_layers)],
    )


class ErgoRMSNorm(nnx.Module):
  """RMSNorm with direct weight multiplication (`no +1 offset`) and fp32/fp64 variance math."""

  def __init__(
      self,
      hidden_size: int,
      *,
      eps: float = 1e-12,
      param_dtype: Any = jnp.float32,
      sharding: m3_sharding.Sharding | None = None,
      tensor_name: str = "norm",
  ):
    self.hidden_size = hidden_size
    self.eps = eps
    self.sharding = sharding or m3_sharding.DefaultSharding()
    meta = m3_sharding.param_metadata(self.sharding, tensor_name, ("norm",))
    self.weight = nnx.Param(jnp.ones((hidden_size,), dtype=_resolve_jnp_dtype(param_dtype)), **meta)

  def __call__(self, hidden_states: jax.Array) -> jax.Array:
    acc_dt = jnp.promote_types(jnp.dtype(hidden_states.dtype), jnp.float32)
    x = hidden_states.astype(acc_dt)
    w = self.weight[...].astype(acc_dt)
    inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + jnp.asarray(self.eps, dtype=acc_dt))
    return (x * inv_rms * w).astype(hidden_states.dtype)


class ErgoResidualGate(nnx.Module):
  """Norm-preserving branch/residual mixer (zero init); returns promoted (`float32`/`float64`) dtype matching HF."""

  def __init__(
      self,
      hidden_size: int,
      *,
      param_dtype: Any = jnp.float32,
      sharding: m3_sharding.Sharding | None = None,
      tensor_name: str = "residual_gate",
  ):
    self.sharding = sharding or m3_sharding.DefaultSharding()
    meta = m3_sharding.param_metadata(self.sharding, tensor_name, ("norm",))
    self.weight = nnx.Param(jnp.zeros((hidden_size,), dtype=_resolve_jnp_dtype(param_dtype)), **meta)

  def __call__(self, hidden_states: jax.Array, residual: jax.Array) -> jax.Array:
    acc_dt = _promoted_fp32_dtype(hidden_states.dtype)
    w = self.weight[...].astype(acc_dt)
    branch_gate = jax.nn.sigmoid(w)
    residual_gate = jnp.sqrt(1.0 + branch_gate) * jnp.exp(-0.5 * jax.nn.softplus(w))
    return branch_gate * hidden_states.astype(acc_dt) + residual_gate * residual.astype(acc_dt)


def compute_ergo_inv_freq(head_dim: int, rope_theta: float, *, dtype: Any = jnp.float32) -> jax.Array:
  """Computes Ergo RoPE inverse frequencies in `dtype` (strictly `float32` in production)."""
  dt = _resolve_jnp_dtype(dtype)
  if dt == jnp.float32 or not jax.config.jax_enable_x64:
    # Host binary32 powf avoids TPU XLA's exp2(e * log2(theta)) ULP drift at 1M context.
    def _f32(x: float) -> float:
      return struct.unpack("!f", struct.pack("!f", x))[0]

    d32, t32 = _f32(float(head_dim)), _f32(float(rope_theta))
    vals = [_f32(1.0 / _f32(math.pow(t32, _f32(float(i) / d32)))) for i in range(0, head_dim, 2)]
    return jnp.asarray(vals, dtype=dt)
  return 1.0 / (  # jmp-waiver: ROPE_INV_FREQ_LOW_PRECISION
      jnp.asarray(rope_theta, dtype=dt) ** (jnp.arange(0, head_dim, 2, dtype=dt) / jnp.asarray(head_dim, dtype=dt))
  )


def compute_ergo_rope_tables(positions: jax.Array, inv_freq: jax.Array, out_dtype: Any) -> tuple[jax.Array, jax.Array]:
  """Computes interleaved RoPE cos/sin tables with x64-independent 1M-context accuracy."""
  out_dt = _resolve_jnp_dtype(out_dtype)
  if jax.config.jax_enable_x64 and out_dt == jnp.float64:
    freqs = positions[..., None].astype(jnp.float64) * inv_freq.astype(jnp.float64)
  else:
    # Dekker TwoProd + 4-term 12-bit Cody-Waite mod 2*pi matches HF float64 angles without x64.
    c1, c2, c3, c4 = (jnp.float32(c) for c in _TWO_PI_CHUNKS)
    p_hi, p_lo = _two_prod_f32(positions[..., None].astype(jnp.float32), inv_freq.astype(jnp.float32))
    k = jnp.rint(p_hi * jnp.float32(_INV_TWO_PI))
    k_hi, k_lo = _split_f32(k)
    r = (((p_hi - k_hi * c1) - k_lo * c1) - k_hi * c2) - k_lo * c2
    freqs = ((r + p_lo) - k_hi * c3) - k_lo * c3 - k * c4
  emb = jnp.repeat(freqs, 2, axis=-1)
  return jnp.cos(emb).astype(out_dt), jnp.sin(emb).astype(out_dt)


def rotate_half_interleaved(x: jax.Array) -> jax.Array:
  """Interleaved pairwise rotation `(-x[..., 1::2], x[..., ::2])` matching HF Ergo."""
  x1 = x[..., ::2]
  x2 = x[..., 1::2]
  return jnp.stack([-x2, x1], axis=-1).reshape(x.shape)


def apply_ergo_rotary_pos_emb(
    q: jax.Array,
    k: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Applies interleaved RoPE `(B, S, D)` tables to `(B, S, H, D)` query and key tensors."""
  q_dt = q.dtype
  k_dt = k.dtype
  acc_dt = _promoted_fp32_dtype(q_dt)
  cos_b = cos[:, :, None, :].astype(acc_dt)
  sin_b = sin[:, :, None, :].astype(acc_dt)
  q_f = q.astype(acc_dt)
  k_f = k.astype(acc_dt)
  q_rot = (q_f * cos_b) + (rotate_half_interleaved(q_f) * sin_b)
  k_rot = (k_f * cos_b) + (rotate_half_interleaved(k_f) * sin_b)
  return q_rot.astype(q_dt), k_rot.astype(k_dt)


class ErgoAttention(nnx.Module):
  """Ergo GQA attention with pre-RoPE QK-RMSNorm, sliding/global hybrid schedule, and NoPE global layers."""

  def __init__(
      self,
      config: ErgoConfig,
      layer_idx: int,
      *,
      mesh: Mesh | None = None,
      sharding: m3_sharding.Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    if rngs is None:
      raise ValueError("ErgoAttention requires a non-None nnx.Rngs instance.")
    self.config = config
    self.sharding = sharding or m3_sharding.DefaultSharding()
    self.is_sliding = config.is_sliding_layer(layer_idx)
    self.sliding_window = config.sliding_window if self.is_sliding else None
    self.num_heads = config.num_attention_heads
    self.num_kv_heads = config.num_key_value_heads
    self.head_dim = config.head_dim
    self.scaling = float(self.head_dim**-0.5)
    # Matches transformers.models.ergo.modeling_ergo.ErgoAttention (scales Q/K by sqrt(global_attention_scale)).
    self.qk_scale = (
        math.sqrt(float(config.global_attention_scale))
        if (not self.is_sliding and config.global_attention_scale is not None)
        else None
    )
    entered_mesh = mesh is not None and jax.sharding.get_abstract_mesh().empty
    with m3_sharding.enter_mesh_scope(mesh):
      self.attention_kernel = m3_kernels.attention_from_config(
          config, self.sharding, mesh=mesh, causal=True, sliding_window=self.sliding_window
      )
      w_dt = _resolve_jnp_dtype(config.weight_dtype)
      acc_w_dt = _promoted_fp32_dtype(w_dt)
      kw = {
          "use_bias": False,
          "dtype": _resolve_jnp_dtype(config.dtype),
          "param_dtype": w_dt,
          "kernel_init": nnx.initializers.normal(config.initializer_range),
          "rngs": rngs,
      }
      self.q_proj = nnx.Linear(
          config.hidden_size,
          self.num_heads * self.head_dim,
          kernel_metadata=m3_sharding.param_metadata(self.sharding, "q_proj", ("embed", "heads")),
          **kw,
      )
      self.k_proj = nnx.Linear(
          config.hidden_size,
          self.num_kv_heads * self.head_dim,
          kernel_metadata=m3_sharding.param_metadata(self.sharding, "k_proj", ("embed", "kv_heads")),
          **kw,
      )
      self.v_proj = nnx.Linear(
          config.hidden_size,
          self.num_kv_heads * self.head_dim,
          kernel_metadata=m3_sharding.param_metadata(self.sharding, "v_proj", ("embed", "kv_heads")),
          **kw,
      )
      self.o_proj = nnx.Linear(
          self.num_heads * self.head_dim,
          config.hidden_size,
          kernel_metadata=m3_sharding.param_metadata(self.sharding, "o_proj", ("heads", "embed")),
          **kw,
      )
      self.q_norm = ErgoRMSNorm(
          self.head_dim,
          eps=config.rms_norm_eps,
          param_dtype=acc_w_dt,
          sharding=self.sharding,
          tensor_name="q_norm",
      )
      self.k_norm = ErgoRMSNorm(
          self.head_dim,
          eps=config.rms_norm_eps,
          param_dtype=acc_w_dt,
          sharding=self.sharding,
          tensor_name="k_norm",
      )
    if entered_mesh:
      m3_sharding.end_eager_placement(self)

  def __call__(
      self,
      hidden_states: jax.Array,
      positions: jax.Array | None = None,
      *,
      position_embeddings: tuple[jax.Array, jax.Array] | None = None,
      segment_ids: jax.Array | None = None,
      layer_kv_cache: tuple[jax.Array, jax.Array] | None = None,
      cache_position: jax.Array | int | None = None,
  ) -> tuple[jax.Array, tuple[jax.Array, jax.Array] | None]:
    bsz, q_len, _ = hidden_states.shape
    s = self.sharding

    hidden_states = s.constrain(
        hidden_states, "attn_in", _safe_act_axes(s, ("batch", "length", "embed"), hidden_states.shape)
    )
    q_shape = (bsz, q_len, self.num_heads * self.head_dim)
    kv_shape = (bsz, q_len, self.num_kv_heads * self.head_dim)
    q = checkpoint_name(
        s.project(self.q_proj, hidden_states, "q_proj_out", _safe_act_axes(s, ("batch", "length", "heads"), q_shape)),
        "query_proj",
    ).reshape(bsz, q_len, self.num_heads, self.head_dim)
    k = checkpoint_name(
        s.project(self.k_proj, hidden_states, "k_proj_out", _safe_act_axes(s, ("batch", "length", "kv_heads"), kv_shape)),
        "key_proj",
    ).reshape(bsz, q_len, self.num_kv_heads, self.head_dim)
    v = checkpoint_name(
        s.project(self.v_proj, hidden_states, "v_proj_out", _safe_act_axes(s, ("batch", "length", "kv_heads"), kv_shape)),
        "value_proj",
    ).reshape(bsz, q_len, self.num_kv_heads, self.head_dim)
    q = s.constrain(self.q_norm(q), "attn_q", _safe_act_axes(s, ("batch", "length", "heads", "head_dim"), q.shape))
    k = s.constrain(self.k_norm(k), "attn_k", _safe_act_axes(s, ("batch", "length", "kv_heads", "head_dim"), k.shape))
    v = s.constrain(v, "attn_v", _safe_act_axes(s, ("batch", "length", "kv_heads", "head_dim"), v.shape))

    if self.is_sliding:
      if position_embeddings is None:
        if positions is None:
          start_idx = jnp.asarray(0 if cache_position is None else cache_position, dtype=jnp.int32)
          pos = jnp.broadcast_to((jnp.arange(q_len, dtype=jnp.int32) + start_idx)[None, :], (bsz, q_len))
        else:
          pos = positions
        inv_freq = compute_ergo_inv_freq(self.head_dim, self.config.rope_theta)
        cos, sin = compute_ergo_rope_tables(pos, inv_freq, _promoted_fp32_dtype(q.dtype))
      else:
        cos, sin = position_embeddings
      q, k = apply_ergo_rotary_pos_emb(q, k, cos, sin)

    if self.qk_scale is not None:
      qk_scale = jnp.asarray(self.qk_scale, dtype=q.dtype)
      q = q * qk_scale
      k = k * qk_scale

    updated_kv: tuple[jax.Array, jax.Array] | None = None
    if layer_kv_cache is not None:
      k_cache, v_cache = layer_kv_cache
      if segment_ids is not None and q_len != k_cache.shape[1]:
        raise ValueError(
            f"Packed segment_ids is unsupported with layer_kv_cache when q_len ({q_len}) != "
            f"cache length ({k_cache.shape[1]})."
        )
      start_idx = jnp.asarray(0 if cache_position is None else cache_position, dtype=jnp.int32)
      kv_cache_axes = ("batch", "kv_length", "kv_heads", "head_dim")
      k_upd = _match_cache_sharding(
          s.constrain(k.astype(k_cache.dtype), "attn_k_cache", _safe_act_axes(s, kv_cache_axes, k.shape)), k_cache
      )
      v_upd = _match_cache_sharding(
          s.constrain(v.astype(v_cache.dtype), "attn_v_cache", _safe_act_axes(s, kv_cache_axes, v.shape)), v_cache
      )
      k_cache = jax.lax.dynamic_update_slice(k_cache, k_upd, (0, start_idx, 0, 0))
      v_cache = jax.lax.dynamic_update_slice(v_cache, v_upd, (0, start_idx, 0, 0))
      updated_kv = (k_cache, v_cache)
      k_full, v_full = k_cache, v_cache
      if positions is None:
        positions = jnp.broadcast_to((jnp.arange(q_len, dtype=jnp.int32) + start_idx)[None, :], (bsz, q_len))
    else:
      k_full, v_full = k, v

    q_scaled = q * jnp.asarray(self.scaling, dtype=q.dtype)
    use_mask_positions = positions is not None and (segment_ids is not None or q_len != k_full.shape[1])
    attn_out = self.attention_kernel(
        q_scaled,
        k_full,
        v_full,
        segment_ids=segment_ids,
        positions=positions if use_mask_positions else None,
    )
    attn_out = checkpoint_name(
        s.constrain(
            attn_out.astype(hidden_states.dtype),
            "attn_out",
            _safe_act_axes(s, ("batch", "length", "heads", "head_dim"), attn_out.shape),
        ),
        "context",
    ).reshape(bsz, q_len, self.num_heads * self.head_dim)
    out = checkpoint_name(
        s.project(
            self.o_proj,
            attn_out,
            "attn_proj_out",
            _safe_act_axes(s, ("batch", "norm_length", "embed"), hidden_states.shape),
        ),
        "out_proj",
    )
    return out, updated_kv


class ErgoMLP(nnx.Module):
  """Ungated 2-layer ReLU^2 dense MLP used on layer 0."""

  def __init__(
      self,
      config: ErgoConfig,
      *,
      intermediate_size: int | None = None,
      sharding: m3_sharding.Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    if rngs is None:
      raise ValueError("ErgoMLP requires a non-None nnx.Rngs instance.")
    self.sharding = sharding or m3_sharding.DefaultSharding()
    inter = config.first_dense_intermediate_size if intermediate_size is None else intermediate_size
    kw = {
        "use_bias": False,
        "dtype": _resolve_jnp_dtype(config.dtype),
        "param_dtype": _resolve_jnp_dtype(config.weight_dtype),
        "kernel_init": nnx.initializers.normal(config.initializer_range),
        "rngs": rngs,
    }
    self.up_proj = nnx.Linear(
        config.hidden_size,
        inter,
        kernel_metadata=m3_sharding.param_metadata(self.sharding, "dense_up_proj", ("embed", "mlp")),
        **kw,
    )
    self.down_proj = nnx.Linear(
        inter,
        config.hidden_size,
        kernel_metadata=m3_sharding.param_metadata(self.sharding, "dense_down_proj", ("mlp", "embed")),
        **kw,
    )

  def __call__(self, hidden_states: jax.Array) -> jax.Array:
    s, shape = self.sharding, hidden_states.shape
    up_shape = shape[:-1] + (self.up_proj.out_features,)
    x = s.constrain(hidden_states, "mlp_in", _safe_act_axes(s, ("batch", "length", "embed"), shape))
    up = checkpoint_name(
        s.project(self.up_proj, x, "mlp_up", _safe_act_axes(s, ("batch", "length", "mlp"), up_shape)), "mlpwi"
    )
    act = _relu2(up).astype(hidden_states.dtype)
    return checkpoint_name(
        s.project(self.down_proj, act, "mlp_down", _safe_act_axes(s, ("batch", "norm_length", "embed"), shape)),
        "mlpwo",
    )


class ErgoSharedExpert(nnx.Module):
  """Shared ungated ReLU^2 expert followed by ErgoRMSNorm."""

  def __init__(
      self,
      config: ErgoConfig,
      *,
      sharding: m3_sharding.Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    if rngs is None:
      raise ValueError("ErgoSharedExpert requires a non-None nnx.Rngs instance.")
    self.sharding = sharding or m3_sharding.DefaultSharding()
    act_dt = _resolve_jnp_dtype(config.dtype)
    w_dt = _resolve_jnp_dtype(config.weight_dtype)
    kw = {
        "use_bias": False,
        "dtype": act_dt,
        "param_dtype": w_dt,
        "kernel_init": nnx.initializers.normal(config.initializer_range),
        "rngs": rngs,
    }
    self.up_proj = nnx.Linear(
        config.hidden_size,
        config.shared_intermediate_size,
        kernel_metadata=m3_sharding.param_metadata(self.sharding, "shared_up_proj", ("embed", "mlp")),
        **kw,
    )
    self.down_proj = nnx.Linear(
        config.shared_intermediate_size,
        config.hidden_size,
        kernel_metadata=m3_sharding.param_metadata(self.sharding, "shared_down_proj", ("mlp", "embed")),
        **kw,
    )
    self.norm = ErgoRMSNorm(
        config.hidden_size,
        eps=config.rms_norm_eps,
        param_dtype=_promoted_fp32_dtype(w_dt),
        sharding=self.sharding,
        tensor_name="shared_expert_norm",
    )

  def __call__(self, hidden_states: jax.Array) -> jax.Array:
    s, shape = self.sharding, hidden_states.shape
    b_axes = ("batch", "length") if hidden_states.ndim == 3 else ("batch",)
    up_shape = shape[:-1] + (self.up_proj.out_features,)
    x = s.constrain(hidden_states, "shared_in", _safe_act_axes(s, (*b_axes, "embed"), shape))
    up = checkpoint_name(s.project(self.up_proj, x, "shared_up", _safe_act_axes(s, (*b_axes, "mlp"), up_shape)), "mlpwi")
    act = _relu2(up).astype(hidden_states.dtype)
    down = checkpoint_name(
        s.project(self.down_proj, act, "shared_down", _safe_act_axes(s, (*b_axes, "embed"), shape)), "mlpwo"
    )
    return self.norm(down)


class ErgoTopkRouter(nnx.Module):
  """Sigmoid top-k router with non-trainable score-correction bias and bf16 weight round-trip."""

  def __init__(
      self,
      config: ErgoConfig,
      *,
      sharding: m3_sharding.Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    if rngs is None:
      raise ValueError("ErgoTopkRouter requires a non-None nnx.Rngs instance.")
    self.top_k = config.num_experts_per_tok
    self.num_experts = config.num_experts
    self.routed_scaling_factor = float(config.moe_routed_scaling_factor)
    self.sharding = sharding or m3_sharding.DefaultSharding()
    act_dt = _resolve_jnp_dtype(config.dtype)
    w_dt = _resolve_jnp_dtype(config.weight_dtype)
    acc_w_dt = _promoted_fp32_dtype(w_dt)
    self.linear = nnx.Linear(
        config.hidden_size,
        config.num_experts,
        use_bias=False,
        dtype=act_dt,
        param_dtype=w_dt,
        preferred_element_type=_promoted_fp32_dtype(act_dt),
        kernel_init=nnx.initializers.normal(config.initializer_range),
        kernel_metadata=m3_sharding.param_metadata(self.sharding, "router_linear", ("embed", None)),
        rngs=rngs,
    )
    self.e_score_correction_bias = ErgoRouterBias(
        jnp.zeros((config.num_experts,), dtype=acc_w_dt),
        **m3_sharding.param_metadata(self.sharding, "router_bias", (None,)),
    )

  def __call__(
      self,
      hidden_states: jax.Array,
      *,
      forced_topk_indices: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Routes `(B, S, H)` or `(N, H)` hidden states -> `(router_logits, topk_weights, topk_indices)`."""
    s = self.sharding
    is_3d = hidden_states.ndim == 3
    axes = ("batch", "length", "embed") if is_3d else ("batch", "embed")
    out_axes = ("batch", "length", None) if is_3d else ("batch", None)
    hidden_states = s.constrain(hidden_states, "router_in", _safe_act_axes(s, axes, hidden_states.shape))
    acc_dt = jnp.promote_types(jnp.dtype(hidden_states.dtype), jnp.float32)
    logits_axes = _safe_act_axes(s, out_axes, (*hidden_states.shape[:-1], self.num_experts))
    router_logits = s.project(self.linear, hidden_states, "router_logits", logits_axes).astype(acc_dt)
    scores = jax.nn.sigmoid(router_logits)
    if forced_topk_indices is not None:
      topk_indices = forced_topk_indices.astype(jnp.int32)
    else:
      _, topk_indices = jax.lax.top_k(scores + self.e_score_correction_bias[...].astype(acc_dt), self.top_k)
    topk_weights = jnp.take_along_axis(scores, topk_indices, axis=-1)
    denom = jnp.sum(topk_weights, axis=-1, keepdims=True) + jnp.asarray(1e-20, dtype=acc_dt)
    topk_weights = (topk_weights / denom * jnp.asarray(self.routed_scaling_factor, dtype=acc_dt)).astype(
        hidden_states.dtype
    )
    return router_logits, topk_weights.astype(acc_dt), topk_indices


class ErgoExperts(nnx.Module):
  """Non-gated ReLU^2 routed experts with pre-combine per-expert RMSNorm via `m3.core.moe`."""

  def __init__(
      self,
      config: ErgoConfig,
      *,
      sharding: m3_sharding.Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    if rngs is None:
      raise ValueError("ErgoExperts requires a non-None nnx.Rngs instance.")
    self.num_experts = config.num_experts
    self.hidden_size = config.hidden_size
    self.moe_intermediate_size = config.moe_intermediate_size
    self.rms_norm_eps = float(config.rms_norm_eps)
    self.sharding = sharding or m3_sharding.DefaultSharding()
    self.executor = m3_moe.moe_from_config(config, self.sharding)

    w_dt = _resolve_jnp_dtype(config.weight_dtype)
    acc_w_dt = _promoted_fp32_dtype(w_dt)
    k1, k2 = jax.random.split(rngs.params())
    init_fn = nnx.initializers.normal(config.initializer_range)
    self.up_proj = nnx.Param(
        init_fn(k1, (self.num_experts, self.hidden_size, self.moe_intermediate_size), w_dt),
        **m3_sharding.param_metadata(self.sharding, "up_proj", ("experts", "expert_embed", "expert_mlp")),
    )
    self.down_proj = nnx.Param(
        init_fn(k2, (self.num_experts, self.moe_intermediate_size, self.hidden_size), w_dt),
        **m3_sharding.param_metadata(self.sharding, "down_proj", ("experts", "expert_mlp", "expert_embed")),
    )
    self.post_expert_norm = nnx.Param(
        jnp.ones((self.num_experts, self.hidden_size), dtype=acc_w_dt),
        **m3_sharding.param_metadata(self.sharding, "post_expert_norm", ("experts", "expert_embed")),
    )

  def __call__(self, hidden_states: jax.Array, topk_weights: jax.Array, topk_indices: jax.Array) -> jax.Array:
    is_2d = hidden_states.ndim == 2
    if is_2d:
      hidden_states, topk_weights, topk_indices = (
          hidden_states[:, None, :],
          topk_weights[:, None, :],
          topk_indices[:, None, :],
      )
    out = self.executor.ungated(
        hidden_states,
        topk_weights,
        topk_indices,
        self.up_proj[...],
        self.down_proj[...],
        activation=_relu2,
        post_expert_norm_weight=self.post_expert_norm[...],
        post_expert_norm_eps=self.rms_norm_eps,
    )
    return out[:, 0, :] if is_2d else out


class ErgoMoE(nnx.Module):
  """Ergo mixture-of-experts block combining routed experts and a shared expert."""

  def __init__(
      self,
      config: ErgoConfig,
      *,
      sharding: m3_sharding.Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    if rngs is None:
      raise ValueError("ErgoMoE requires a non-None nnx.Rngs instance.")
    self.sharding = sharding or m3_sharding.DefaultSharding()
    self.experts = ErgoExperts(config, sharding=self.sharding, rngs=rngs)
    self.gate = ErgoTopkRouter(config, sharding=self.sharding, rngs=rngs)
    self.shared_experts = ErgoSharedExpert(config, sharding=self.sharding, rngs=rngs)

  def __call__(
      self,
      hidden_states: jax.Array,
      *,
      forced_topk_indices: jax.Array | None = None,
      return_router_stats: bool = False,
  ) -> jax.Array | tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    s = self.sharding
    axes = ("batch", "length", "embed") if hidden_states.ndim == 3 else ("batch", "embed")
    axes = _safe_act_axes(s, axes, hidden_states.shape)
    hidden_states = s.constrain(hidden_states, "moe_in", axes)
    router_logits, topk_weights, topk_indices = self.gate(hidden_states, forced_topk_indices=forced_topk_indices)
    out = s.constrain(
        self.experts(hidden_states, topk_weights, topk_indices) + self.shared_experts(hidden_states), "moe_out", axes
    )
    return (out, (router_logits, topk_weights, topk_indices)) if return_router_stats else out


def init_moe_lb_stats(num_experts: int) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Initializes `[E]` accumulators `(tokens_sum, score_sum, total_rows)` for MoE LB loss."""
  z = jnp.zeros((num_experts,), dtype=jnp.float32)
  return z, z, jnp.zeros((), dtype=jnp.float32)


def accumulate_moe_lb_stats(
    stats: tuple[jax.Array, jax.Array, jax.Array],
    router_logits: jax.Array,
    num_experts: int,
    top_k: int,
    attention_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Accumulates masked sigmoid-routing load-balancing statistics across one MoE layer."""
  tokens_sum, score_sum, total_rows = stats
  scores = jax.nn.sigmoid(router_logits.astype(jnp.float32))
  _, selected_experts = jax.lax.top_k(scores, top_k)
  counts = jax.nn.one_hot(selected_experts, num_experts, dtype=jnp.float32)
  lead_axes = tuple(range(scores.ndim - 1))

  if attention_mask is None:
    b_cnt = jnp.sum(counts, axis=(*lead_axes, scores.ndim - 1))
    masked_scores = scores
    rows = jnp.asarray(math.prod(scores.shape[:-1]), dtype=jnp.float32)
  else:
    mask_f = attention_mask.astype(jnp.float32)
    scores_shd = jax.typeof(scores).sharding
    if (
        not jax.sharding.get_abstract_mesh().empty
        and m3_sharding.ambient_mesh_is_explicit()
        and isinstance(scores_shd, jax.sharding.NamedSharding)
    ):
      mask_spec = (tuple(scores_shd.spec) + (None,) * (scores.ndim - 1))[: scores.ndim - 1]
      mask_ns = jax.sharding.NamedSharding(scores_shd.mesh, P(*mask_spec))
      if jax.typeof(mask_f).sharding != mask_ns:
        mask_f = jax.sharding.reshard(mask_f, mask_ns)
    b_cnt = jnp.sum(counts * mask_f[..., None, None], axis=(*lead_axes, scores.ndim - 1))
    masked_scores = scores * mask_f[..., None]
    rows = jnp.sum(mask_f)

  return tokens_sum + b_cnt, score_sum + jnp.sum(masked_scores, axis=lead_axes), total_rows + rows


def finalize_moe_lb_loss(stats: tuple[jax.Array, jax.Array, jax.Array], num_experts: int) -> jax.Array:
  """Finalizes scalar MoE load-balancing loss from accumulated `[E]` stats."""
  tokens_sum, score_sum, total_rows = stats
  safe_rows = jnp.maximum(total_rows, 1.0)
  return jnp.sum((tokens_sum / safe_rows) * (score_sum / safe_rows)) * jnp.asarray(num_experts, dtype=jnp.float32)


class ErgoDecoderLayer(nnx.Module):
  """Single Ergo sandwich-norm + residual-gate decoder layer."""

  def __init__(
      self,
      config: ErgoConfig,
      layer_idx: int,
      *,
      mesh: Mesh | None = None,
      sharding: m3_sharding.Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    if rngs is None:
      raise ValueError("ErgoDecoderLayer requires a non-None nnx.Rngs instance.")
    self.config = config
    self.is_dense = config.is_dense_layer(layer_idx)
    self.branch_dtype = _resolve_jnp_dtype(config.dtype)
    self.sharding = sharding or m3_sharding.DefaultSharding()
    acc_w_dt = _promoted_fp32_dtype(_resolve_jnp_dtype(config.weight_dtype))
    norm_kw = {"eps": config.rms_norm_eps, "param_dtype": acc_w_dt, "sharding": self.sharding}
    gate_kw = {"param_dtype": acc_w_dt, "sharding": self.sharding}
    entered_mesh = mesh is not None and jax.sharding.get_abstract_mesh().empty
    with m3_sharding.enter_mesh_scope(mesh):
      self.self_attn = ErgoAttention(config, layer_idx, mesh=mesh, sharding=self.sharding, rngs=rngs)
      self.mlp: ErgoMLP | ErgoMoE = (
          ErgoMLP(config, sharding=self.sharding, rngs=rngs)
          if self.is_dense
          else ErgoMoE(config, sharding=self.sharding, rngs=rngs)
      )
      self.input_layernorm = ErgoRMSNorm(config.hidden_size, tensor_name="input_layernorm", **norm_kw)
      self.post_attention_layernorm = ErgoRMSNorm(config.hidden_size, tensor_name="post_attention_layernorm", **norm_kw)
      self.pre_feedforward_layernorm = ErgoRMSNorm(config.hidden_size, tensor_name="pre_feedforward_layernorm", **norm_kw)
      self.post_feedforward_layernorm = ErgoRMSNorm(
          config.hidden_size, tensor_name="post_feedforward_layernorm", **norm_kw
      )
      self.attention_residual_gate = ErgoResidualGate(
          config.hidden_size, tensor_name="attention_residual_gate", **gate_kw
      )
      self.feedforward_residual_gate = ErgoResidualGate(
          config.hidden_size, tensor_name="feedforward_residual_gate", **gate_kw
      )
    if entered_mesh:
      m3_sharding.end_eager_placement(self)

  def __call__(
      self,
      hidden_states: jax.Array,
      positions: jax.Array | None = None,
      *,
      position_embeddings: tuple[jax.Array, jax.Array] | None = None,
      segment_ids: jax.Array | None = None,
      layer_kv_cache: tuple[jax.Array, jax.Array] | None = None,
      cache_position: jax.Array | int | None = None,
      forced_topk_indices: jax.Array | None = None,
      return_router_stats: bool = False,
  ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array] | None, tuple[jax.Array, jax.Array] | None]:
    s = self.sharding
    norm_axes = _safe_act_axes(s, ("batch", "norm_length", "embed"), hidden_states.shape)
    hidden_states = s.constrain(hidden_states, "decoder_in", norm_axes)
    hidden_states = checkpoint_name(hidden_states, "decoder_layer_input")
    res_dt = _promoted_fp32_dtype(hidden_states.dtype)
    residual = hidden_states
    attn_out, updated_kv = self.self_attn(
        self.input_layernorm(hidden_states).astype(self.branch_dtype),
        positions=positions,
        position_embeddings=position_embeddings,
        segment_ids=segment_ids,
        layer_kv_cache=layer_kv_cache,
        cache_position=cache_position,
    )
    hidden_states = s.constrain(
        self.attention_residual_gate(self.post_attention_layernorm(attn_out.astype(res_dt)), residual),
        "attn_res",
        norm_axes,
    )
    residual = hidden_states
    mlp_in = self.pre_feedforward_layernorm(hidden_states).astype(self.branch_dtype)
    router_stats: tuple[jax.Array, jax.Array, jax.Array] | None = None
    if isinstance(self.mlp, ErgoMoE):
      mlp_res = self.mlp(mlp_in, forced_topk_indices=forced_topk_indices, return_router_stats=return_router_stats)
      if return_router_stats:
        mlp_out, router_stats = mlp_res
      else:
        mlp_out = mlp_res
    else:
      mlp_out = self.mlp(mlp_in)
    mlp_out = s.constrain(mlp_out, "mlp_out", norm_axes)
    hidden_states = s.constrain(
        self.feedforward_residual_gate(self.post_feedforward_layernorm(mlp_out.astype(res_dt)), residual),
        "decoder_out",
        norm_axes,
    )
    return hidden_states, router_stats, updated_kv


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ErgoSuperBlockCarry:
  """Carry passed through sequential or scanned `ErgoSuperBlock` calls."""

  hidden_states: jax.Array
  lb_stats: tuple[jax.Array, jax.Array, jax.Array] | None = None


def _resolve_superblock_rope(
    config: ErgoConfig,
    slots: Sequence[ErgoDecoderLayer],
    positions: jax.Array,
    dtype: Any,
    cos: jax.Array | None,
    sin: jax.Array | None,
) -> tuple[jax.Array, jax.Array] | None:
  """Validates or computes sliding-window RoPE tables when any slot in the block uses RoPE."""
  if (cos is None) != (sin is None):
    raise ValueError("Provide both `cos` and `sin`, or omit both.")
  if cos is not None and sin is not None:
    return cos, sin
  if any(slot.self_attn.is_sliding for slot in slots):
    return compute_ergo_rope_tables(positions, compute_ergo_inv_freq(config.head_dim, config.rope_theta), dtype)
  return None


class ErgoSuperBlock(nnx.Module):
  """Ergo 4-layer cycle block (`(dense/MoE-S, MoE-S, MoE-S, MoE-G)`) compatible with `m3.infra.scan`."""

  def __init__(
      self,
      config: ErgoConfig,
      *,
      base_layer_idx: int = 4,
      num_slots: int = 4,
      mesh: Mesh | None = None,
      sharding: m3_sharding.Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    if not 1 <= num_slots <= 4:
      raise ValueError(f"num_slots must be in [1, 4], got {num_slots}.")
    self.config = config
    self.sharding = sharding or m3_sharding.DefaultSharding()
    kw = {"mesh": mesh, "sharding": self.sharding, "rngs": rngs}
    entered_mesh = mesh is not None and jax.sharding.get_abstract_mesh().empty
    with m3_sharding.enter_mesh_scope(mesh):
      self.slots = nnx.List([ErgoDecoderLayer(config, base_layer_idx + i, **kw) for i in range(num_slots)])
    if entered_mesh:
      m3_sharding.end_eager_placement(self)

  def __call__(
      self,
      carry: ErgoSuperBlockCarry,
      *,
      positions: jax.Array,
      segment_ids: jax.Array | None = None,
      cos: jax.Array | None = None,
      sin: jax.Array | None = None,
  ) -> ErgoSuperBlockCarry:
    """Executes all block slots and updates `ErgoSuperBlockCarry` for `m3.infra.scan`/`remat`."""
    return self.forward_unrolled(carry, positions=positions, segment_ids=segment_ids, cos=cos, sin=sin)[0]

  def forward_unrolled(
      self,
      carry: ErgoSuperBlockCarry,
      *,
      positions: jax.Array,
      segment_ids: jax.Array | None = None,
      cos: jax.Array | None = None,
      sin: jax.Array | None = None,
      kv_cache: ErgoKVCache | None = None,
      kv_start_idx: int = 0,
      cache_position: jax.Array | int | None = None,
      capture_layer_indices: Sequence[int] | set[int] = (),
      forced_topk_indices: Mapping[int, jax.Array] | Sequence[jax.Array | None] | None = None,
      return_router_diagnostics: bool = False,
      layer_offset: int = 0,
  ) -> tuple[ErgoSuperBlockCarry, dict[str, Any]]:
    """Unrolled execution supporting KV-cache serving, layer captures, and partial forced routing."""
    s = self.sharding
    hidden_states = s.constrain(
        carry.hidden_states, "decoder_in", _safe_act_axes(s, ("batch", "norm_length", "embed"), carry.hidden_states.shape)
    )
    lb_stats = carry.lb_stats
    pos_emb = _resolve_superblock_rope(self.config, self.slots, positions, hidden_states.dtype, cos, sin)
    attn_mask = (segment_ids != 0) if segment_ids is not None else None
    capture_set = set(capture_layer_indices)
    captured_hidden: dict[int, jax.Array] = {}
    r_logits, r_weights, r_indices = {}, {}, {}
    updated_k, updated_v = [], []

    for s_idx, slot in enumerate(self.slots):
      layer_idx = layer_offset + s_idx
      if forced_topk_indices is None:
        forced_slot = None
      elif isinstance(forced_topk_indices, Mapping):
        forced_slot = forced_topk_indices.get(layer_idx)
      else:
        forced_slot = forced_topk_indices[layer_idx] if layer_idx < len(forced_topk_indices) else None
      if forced_slot is not None and slot.is_dense:
        raise ValueError(f"forced_topk_indices cannot target dense layer {layer_idx}.")
      layer_kv = (
          (kv_cache.k_cache[kv_start_idx + s_idx], kv_cache.v_cache[kv_start_idx + s_idx])
          if kv_cache is not None
          else None
      )
      need_r = (not slot.is_dense) and (lb_stats is not None or return_router_diagnostics)
      hidden_states, r_stats, next_kv = slot(
          hidden_states,
          positions=positions,
          position_embeddings=pos_emb if slot.self_attn.is_sliding else None,
          segment_ids=segment_ids,
          layer_kv_cache=layer_kv,
          cache_position=cache_position,
          forced_topk_indices=forced_slot,
          return_router_stats=need_r,
      )
      if lb_stats is not None and r_stats is not None:
        lb_stats = accumulate_moe_lb_stats(
            lb_stats,
            r_stats[0],
            num_experts=self.config.num_experts,
            top_k=self.config.num_experts_per_tok,
            attention_mask=attn_mask,
        )
      if next_kv is not None:
        updated_k.append(next_kv[0])
        updated_v.append(next_kv[1])
      if layer_idx in capture_set:
        captured_hidden[layer_idx] = hidden_states
      if return_router_diagnostics and r_stats is not None:
        r_logits[layer_idx], r_weights[layer_idx], r_indices[layer_idx] = r_stats

    return ErgoSuperBlockCarry(hidden_states=hidden_states, lb_stats=lb_stats), {
        "captured_hidden": captured_hidden,
        "router_logits": r_logits,
        "router_topk_weights": r_weights,
        "router_topk_indices": r_indices,
        "updated_k": updated_k,
        "updated_v": updated_v,
    }


class ErgoOutput(NamedTuple):
  """Outputs from `ErgoModel.forward_with_aux`."""

  logits: jax.Array | None
  hidden_states: jax.Array
  aux: dict[str, Any]
  kv_cache: ErgoKVCache | None = None


def _blocks_are_scanned(blocks: nnx.Module) -> bool:
  """Returns True when `blocks` was transformed by `m3.infra.scan`."""
  return not isinstance(blocks, nnx.Sequential) or any(
      getattr(b, "_param_scan_axis", None) is not None for b in blocks.layers
  )


def _validate_forced_topk(cfg: ErgoConfig, forced: Mapping[int, jax.Array] | Sequence[jax.Array | None]) -> None:
  """Validates per-layer teacher-forced expert index overrides fail-closed."""
  if not isinstance(forced, Mapping) and len(forced) > cfg.num_hidden_layers:
    raise ValueError(f"forced_topk_indices length ({len(forced)}) exceeds num_hidden_layers ({cfg.num_hidden_layers}).")
  items = forced.items() if isinstance(forced, Mapping) else enumerate(forced)
  for layer_idx, val in items:
    if not isinstance(layer_idx, int) or not 0 <= layer_idx < cfg.num_hidden_layers:
      raise ValueError(f"forced_topk_indices key {layer_idx!r} out of range [0, {cfg.num_hidden_layers}).")
    if val is not None and cfg.is_dense_layer(layer_idx):
      raise ValueError(f"forced_topk_indices cannot target dense layer {layer_idx}.")


class ErgoModel(nnx.Module):
  """Amazon Ergo causal language model with fp32 residual stream and `nnx.Sequential` super-blocks."""

  def __init__(
      self, config: Any, mesh: Mesh | None = None, *, rngs: nnx.Rngs, sharding: m3_sharding.Sharding | None = None
  ):
    if rngs is None:
      raise ValueError("ErgoModel requires a non-None nnx.Rngs instance.")
    self.config = ErgoConfig.from_config(config)
    self.mesh = mesh
    self.sharding = sharding or m3_sharding.DefaultSharding()

    cfg = self.config
    act_dt, w_dt = _resolve_jnp_dtype(cfg.dtype), _resolve_jnp_dtype(cfg.weight_dtype)
    acc_act_dt, acc_w_dt = _promoted_fp32_dtype(act_dt), _promoted_fp32_dtype(w_dt)
    init_fn = nnx.initializers.normal(cfg.initializer_range)
    entered_mesh = mesh is not None and jax.sharding.get_abstract_mesh().empty
    with m3_sharding.enter_mesh_scope(mesh):
      self.embed_tokens = nnx.Embed(
          num_embeddings=cfg.vocab_size,
          features=cfg.hidden_size,
          dtype=acc_act_dt,
          param_dtype=acc_w_dt,
          embedding_init=init_fn,
          embedding_metadata=m3_sharding.param_metadata(self.sharding, "embed_tokens", ("vocab", "embed")),
          rngs=rngs,
      )
      bs = cfg.global_attention_every_n_layers
      sb_kw = {"mesh": mesh, "sharding": self.sharding, "rngs": rngs}
      self.blocks = nnx.Sequential(
          *[
              ErgoSuperBlock(cfg, base_layer_idx=i, num_slots=min(bs, cfg.num_hidden_layers - i), **sb_kw)
              for i in range(0, cfg.num_hidden_layers, bs)
          ]
      )
      self.norm = ErgoRMSNorm(
          cfg.hidden_size, eps=cfg.rms_norm_eps, param_dtype=acc_w_dt, sharding=self.sharding, tensor_name="final_norm"
      )
      self.lm_head = (
          None
          if cfg.tie_word_embeddings
          else nnx.Linear(
              cfg.hidden_size,
              cfg.vocab_size,
              use_bias=False,
              dtype=act_dt,
              param_dtype=w_dt,
              preferred_element_type=acc_act_dt,
              kernel_init=init_fn,
              kernel_metadata=m3_sharding.param_metadata(self.sharding, "lm_head", ("embed", "vocab")),
              rngs=rngs,
          )
      )
    if entered_mesh:
      m3_sharding.end_eager_placement(self)

  def _project_logits(self, hidden_states: jax.Array) -> jax.Array:
    """Projects hidden states to logits, re-constraining `norm_length` onto `length` and `vocab`."""
    s = self.sharding
    in_axes = ("batch", "length", "embed") if hidden_states.ndim == 3 else ("batch", "embed")
    hidden_states = s.constrain(hidden_states, "pre_logits", _safe_act_axes(s, in_axes, hidden_states.shape))
    out_axes = ("batch", "length", "vocab") if hidden_states.ndim == 3 else ("batch", "vocab")
    if self.config.tie_word_embeddings:
      kernel = self.embed_tokens.embedding[...].T
      logits_axes = _safe_act_axes(s, out_axes, (*hidden_states.shape[:-1], kernel.shape[1]))
      acc_dt = jnp.promote_types(jnp.dtype(hidden_states.dtype), jnp.float32)
      x_tie = hidden_states.astype(kernel.dtype)
      logits = jax.lax.dot_general(
          x_tie,
          kernel,
          (((x_tie.ndim - 1,), (0,)), ((), ())),
          preferred_element_type=acc_dt,
          out_sharding=s.out_sharding("logits", logits_axes),
      )
      return s.constrain(logits, "logits", logits_axes)
    assert self.lm_head is not None
    logits_axes = _safe_act_axes(s, out_axes, (*hidden_states.shape[:-1], self.lm_head.out_features))
    return s.project(self.lm_head, hidden_states, "logits", logits_axes)

  def logits_from_hidden_states_for_vocab_tiling(
      self, hidden_states: jax.Array, deterministic: bool = True, **kwargs: Any
  ) -> jax.Array:
    """Projects post-final-norm hidden states to logits for vocab tiling."""
    del deterministic, kwargs
    return self._project_logits(hidden_states)

  def forward_with_aux(
      self,
      decoder_input_tokens: jax.Array,
      decoder_positions: jax.Array | None = None,
      decoder_segment_ids: jax.Array | None = None,
      *,
      kv_cache: ErgoKVCache | None = None,
      cache_position: jax.Array | int | None = None,
      forced_topk_indices: Mapping[int, jax.Array] | Sequence[jax.Array | None] | None = None,
      compute_logits: bool = True,
      capture_hidden_layers: Sequence[int] = (),
      return_router_stats: bool = False,
  ) -> ErgoOutput:
    """Executes full Ergo forward pass returning logits, final hidden states, and aux diagnostics."""
    bsz, seq_len = decoder_input_tokens.shape
    s, cfg = self.sharding, self.config
    capture_set = set(capture_hidden_layers)
    active_opts = [
        k
        for k, v in (
            ("kv_cache", kv_cache is not None),
            ("capture_hidden_layers", bool(capture_set)),
            ("forced_topk_indices", forced_topk_indices is not None),
            ("return_router_stats", return_router_stats),
        )
        if v
    ]
    if active_opts and _blocks_are_scanned(self.blocks):
      raise ValueError(
          f"Unscanned `self.blocks` required for {', '.join(active_opts)}; "
          "unscan via `m3.infra.scan.unscan(...)` or disable `scan_layers`."
      )
    if forced_topk_indices is not None:
      _validate_forced_topk(cfg, forced_topk_indices)

    tok_axes = _safe_act_axes(s, ("batch", "length"), decoder_input_tokens.shape)
    hidden_axes = _safe_act_axes(s, ("batch", "norm_length", "embed"), (bsz, seq_len, cfg.hidden_size))
    decoder_input_tokens = s.constrain(decoder_input_tokens, "tokens", tok_axes)
    if decoder_segment_ids is not None:
      decoder_segment_ids = s.constrain(decoder_segment_ids, "segment_ids", tok_axes)
      attn_mask: jax.Array | None = decoder_segment_ids != 0
      norm_mask = s.constrain(attn_mask, "norm_mask", _safe_act_axes(s, ("batch", "norm_length"), attn_mask.shape))
    else:
      attn_mask = norm_mask = None

    x = s.project(self.embed_tokens, decoder_input_tokens, "hidden_states", hidden_axes)
    if norm_mask is not None:
      x = s.constrain(jnp.where(norm_mask[..., None], x, 0), "hidden_states", hidden_axes)

    if decoder_positions is None:
      start_pos = jnp.asarray(0 if cache_position is None else cache_position, dtype=jnp.int32)
      pos = jnp.broadcast_to((jnp.arange(seq_len, dtype=jnp.int32) + start_pos)[None, :], (bsz, seq_len))
    else:
      pos = decoder_positions
    pos = s.constrain(pos, "positions", tok_axes)
    cos, sin = compute_ergo_rope_tables(pos, compute_ergo_inv_freq(cfg.head_dim, cfg.rope_theta), x.dtype)

    lb_init = init_moe_lb_stats(cfg.num_experts) if cfg.num_hidden_layers > cfg.num_dense_blocks else None
    carry = ErgoSuperBlockCarry(hidden_states=x, lb_stats=lb_init)
    captured_hidden: dict[int, jax.Array] = {}
    r_logits_by_layer: dict[int, jax.Array] = {}
    r_weights_by_layer: dict[int, jax.Array] = {}
    r_indices_by_layer: dict[int, jax.Array] = {}
    updated_k_list: list[jax.Array] = []
    updated_v_list: list[jax.Array] = []

    if not active_opts:
      carry = self.blocks(carry, positions=pos, segment_ids=decoder_segment_ids, cos=cos, sin=sin)
    else:
      offset = 0
      for block in self.blocks.layers:
        carry, b_aux = block.forward_unrolled(
            carry,
            positions=pos,
            segment_ids=decoder_segment_ids,
            cos=cos,
            sin=sin,
            kv_cache=kv_cache,
            kv_start_idx=offset,
            cache_position=cache_position,
            capture_layer_indices=capture_set,
            forced_topk_indices=forced_topk_indices,
            return_router_diagnostics=return_router_stats,
            layer_offset=offset,
        )
        updated_k_list.extend(b_aux["updated_k"])
        updated_v_list.extend(b_aux["updated_v"])
        captured_hidden.update(b_aux["captured_hidden"])
        r_logits_by_layer.update(b_aux["router_logits"])
        r_weights_by_layer.update(b_aux["router_topk_weights"])
        r_indices_by_layer.update(b_aux["router_topk_indices"])
        offset += len(block.slots)

    normed = s.constrain(self.norm(carry.hidden_states), "final_norm_out", hidden_axes)
    if norm_mask is not None:
      normed = s.constrain(jnp.where(norm_mask[..., None], normed, 0), "final_norm_out", hidden_axes)
    logits = self._project_logits(normed) if compute_logits else None
    if logits is not None and attn_mask is not None:
      logits = s.constrain(
          jnp.where(attn_mask[..., None], logits, 0),
          "logits",
          _safe_act_axes(s, ("batch", "length", "vocab"), logits.shape),
      )

    moe_lb_loss = (
        finalize_moe_lb_loss(carry.lb_stats, cfg.num_experts)
        if carry.lb_stats is not None
        else jnp.zeros((), jnp.float32)
    )
    aux: dict[str, Any] = {"moe_lb_loss": moe_lb_loss}
    if capture_hidden_layers:
      aux["captured_hidden"] = captured_hidden
    if return_router_stats:
      aux["router_logits"] = r_logits_by_layer
      aux["router_topk_weights"] = r_weights_by_layer
      aux["router_topk_indices"] = r_indices_by_layer
    updated_cache = ErgoKVCache(k_cache=updated_k_list, v_cache=updated_v_list) if kv_cache is not None else None
    return ErgoOutput(logits=logits, hidden_states=normed, aux=aux, kv_cache=updated_cache)

  def __call__(
      self,
      decoder_input_tokens: jax.Array | None = None,
      decoder_positions: jax.Array | None = None,
      decoder_segment_ids: jax.Array | None = None,
      *,
      input_ids: jax.Array | None = None,
      positions: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
      kv_cache: ErgoKVCache | None = None,
      cache_position: jax.Array | int | None = None,
      forced_topk_indices: Mapping[int, jax.Array] | Sequence[jax.Array | None] | None = None,
      return_aux: bool = False,
      **unused_kwargs: Any,
  ) -> jax.Array | tuple[jax.Array, dict[str, Any]]:
    """Standard MaxText m3 forward entrypoint returning `logits` or `(logits, aux)`."""
    del unused_kwargs
    toks = decoder_input_tokens if input_ids is None else input_ids
    assert toks is not None
    out = self.forward_with_aux(
        toks,
        decoder_positions=decoder_positions if positions is None else positions,
        decoder_segment_ids=decoder_segment_ids if segment_ids is None else segment_ids,
        kv_cache=kv_cache,
        cache_position=cache_position,
        forced_topk_indices=forced_topk_indices,
    )
    assert out.logits is not None
    return (out.logits, out.aux) if return_aux else out.logits


ErgoForCausalLM = ErgoModel


def create_ergo_model(
    config: Any, mesh: Mesh | None = None, *, rngs: nnx.Rngs, sharding: m3_sharding.Sharding | None = None, **kwargs: Any
) -> ErgoModel:
  """Factory entrypoint registered in `maxtext.m3.models.MODEL_REGISTRY`."""
  if rngs is None:
    raise ValueError("rngs must be provided as a non-None nnx.Rngs instance.")
  quant_mode_str = kwargs.pop("quant_mode_str", None)
  if quant_mode_str not in (None, "", "train", "serve", "convert"):
    raise ValueError(f"Unsupported quant_mode_str for Ergo: {quant_mode_str!r}.")
  if kwargs:
    raise TypeError(f"Unexpected keyword arguments in create_ergo_model: {sorted(kwargs)!r}.")
  return ErgoModel(config, mesh=mesh, rngs=rngs, sharding=sharding)
