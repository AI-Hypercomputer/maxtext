# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen3.8-Flash-Next model in m3 format.

Self-contained single-file implementation following the m3 design
(go/maxtext-m3-design): the model owns every component of its architecture,
composed from Flax NNX primitives, with no shared decoder or attention class.

Sections (in dependency order):
  * Normalization layers and 4-stream gated residual (hyper-connection)
  * Gated DeltaNet recurrence (chunked and recurrent delta rules)
  * Gated DeltaNet (GDN) linear attention layer
  * Qwen Sparse Attention (QSA), indexer, and partial interleaved mRoPE
  * Sparse MoE block (routed experts, top-k router, gated shared expert)
  * SplitMix64 n-gram hashing and per-layer embedding (PLE)
  * Decoder layer, scannable 4-layer cycle, and scan helpers
  * Multi-token prediction (MTP) draft block
  * Cross-entropy, router load-balancing, and total training loss
  * Decoder backbone, top-level model, and factory
"""

from collections.abc import Callable
from collections.abc import Sequence
import contextlib
import contextvars
import dataclasses
import functools
import math
from typing import Any

from flax import nnx
import jax
from jax import checkpoint_policies as cp
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
import numpy as np
from maxtext.m3.core import gdn_pallas as m3_gdn_pallas
from maxtext.m3.core import hc_pallas as m3_hc_pallas
from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.core import moe as m3_moe
from maxtext.m3.core import remat as m3_core_remat
from maxtext.m3.core import sharded_embedding as m3_sharded_embedding
from maxtext.m3.core.sharding import (
    DefaultSharding,
    Sharding,
    TensorType,
    end_eager_placement,
    enter_mesh_scope,
    param_metadata,
    sharding_from_config,
)
from maxtext.m3.models.qwen3_8_flash_next import block_sparse_attention as _qsa_bsa
from maxtext.m3.models.qwen3_8_flash_next.block_sparse_attention import (
    compute_qsa_doc_start as _compute_qsa_doc_start,
    get_batch_mesh_axes,
    get_length_mesh_axes,
    resolve_auto_mesh_context,
)
from maxtext.m3.models.qwen3_8_flash_next.qwen3_8_config import Qwen3_8FlashNextConfig

get_heads_mesh_axes = _qsa_bsa.get_heads_mesh_axes
pack_qsa_block_mask_32bit = _qsa_bsa.pack_qsa_block_mask_32bit
pack_qsa_block_mask_32bit_vpu = _qsa_bsa.pack_qsa_block_mask_32bit_vpu


# =================================================================================================
# Sharding helpers
# =================================================================================================

_ALIGN_EMBED_32: contextvars.ContextVar[bool] = contextvars.ContextVar("_ALIGN_EMBED_32", default=False)
_ALIGN_ROUTER_EMBED_32: contextvars.ContextVar[bool] = contextvars.ContextVar("_ALIGN_ROUTER_EMBED_32", default=False)


@contextlib.contextmanager
def _align_embed_32_scope(config: Any):
  """Enables 32-row TPU FP8 tile alignment on quantized 2D `embed` projections when quantization is active."""
  quant = getattr(config, "quantization", None)
  active = bool(quant and str(quant).strip().lower() not in ("", "none"))
  router_active = active and bool(getattr(config, "quantize_router_proj", True))
  tok = _ALIGN_EMBED_32.set(active)
  rtok = _ALIGN_ROUTER_EMBED_32.set(router_active)
  try:
    yield
  finally:
    _ALIGN_ROUTER_EMBED_32.reset(rtok)
    _ALIGN_EMBED_32.reset(tok)


def _mesh_axis_names(entry: Any) -> tuple[str, ...]:
  """Mesh axis names carried by one `PartitionSpec` entry."""
  if entry is None:
    return ()
  return (entry,) if isinstance(entry, str) else tuple(entry)


def _fp8_param_metadata(
    sharding: Sharding | None,
    tensor_name: str,
    axes: tuple[str | None, str | None],
    shape: tuple[int, int],
) -> dict[str, Any]:
  """Returns `param_metadata`, trimming `'expert'` on quantized 2D TPU FP8 `embed` weights unless 32-aligned."""
  meta = param_metadata(sharding or DefaultSharding(), tensor_name, axes)
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or not _ALIGN_EMBED_32.get() or not m3_kernels.is_tpu_mesh(mesh):
    return meta
  entries = []
  for ax_name, dim, entry in zip(axes, shape, meta["out_sharding"]):
    names = _mesh_axis_names(entry)
    shards = math.prod(int(mesh.shape.get(name, 1)) for name in names)
    if (
        ax_name == "embed"
        and "expert" in names
        and len(names) > 1
        and shards > 0
        and dim % shards == 0
        and (dim // shards) % 32 != 0
    ):
      trimmed = tuple(n for n in names if n != "expert")
      trim_shards = math.prod(int(mesh.shape.get(n, 1)) for n in trimmed)
      if trim_shards > 0 and dim % trim_shards == 0 and (dim // trim_shards) % 32 == 0:
        entry = trimmed[0] if len(trimmed) == 1 else trimmed
    entries.append(entry)
  meta["out_sharding"] = jax.sharding.PartitionSpec(*entries)
  return meta


def _linear(
    in_features: int,
    out_features: int,
    sharding: Sharding | None,
    tensor_name: str,
    axes: tuple[str | None, str | None],
    *,
    align_fp8_embed: bool = True,
    **kwargs: Any,
) -> nnx.Linear:
  """Builds a bias-free `nnx.Linear` whose `(in_features, out_features)` kernel carries logical `axes`."""
  if align_fp8_embed:
    meta = _fp8_param_metadata(sharding, tensor_name, axes, (in_features, out_features))
  else:
    meta = param_metadata(sharding or DefaultSharding(), tensor_name, axes)
  return nnx.Linear(in_features, out_features, use_bias=False, kernel_metadata=meta, **kwargs)


def _depthwise_conv1d(
    features: int,
    kernel_size: int,
    sharding: Sharding | None,
    tensor_name: str,
    **kwargs: Any,
) -> nnx.Conv:
  """Builds a bias-free depthwise 1D `nnx.Conv` whose `(kernel_size, 1, features)` kernel shards over its channels."""
  meta = param_metadata(sharding or DefaultSharding(), tensor_name, (None, None, "conv_channels"))
  return nnx.Conv(
      in_features=features,
      out_features=features,
      kernel_size=(kernel_size,),
      feature_group_count=features,
      use_bias=False,
      kernel_metadata=meta,
      **kwargs,
  )


def get_norm_length_mesh_axes(sharding: Sharding | None = None) -> tuple[str, ...]:
  """Returns the active mesh axes `sharding` maps the `norm_length` axis onto when a multi-device mesh is set."""
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or mesh.size <= 1:
    return ()
  spec = (sharding or DefaultSharding())("norm_length", ("norm_length",), TensorType.ACTIVATION)
  return tuple(ax for ax in _mesh_axis_names(spec[0]) if mesh.shape.get(ax, 1) > 1)


def shard_batch(x: jax.Array, sharding: Sharding | None = None, tensor_name: str = "hidden_states") -> jax.Array:
  """Constrains `(batch, norm_length, ...)` activations to the `batch` and `norm_length` axes of `sharding`."""
  if x.ndim == 0:
    return x
  mesh = jax.sharding.get_abstract_mesh()
  batch_axes = get_batch_mesh_axes(sharding)
  norm_axes = get_norm_length_mesh_axes(sharding) if x.ndim >= 2 else ()
  len_logical = "norm_length" if norm_axes else "length"
  length_axes = norm_axes if norm_axes else (get_length_mesh_axes(sharding) if x.ndim >= 2 else ())
  if batch_axes and x.shape[0] % math.prod(mesh.shape[ax] for ax in batch_axes) != 0:
    batch_axes = ()
  if length_axes and x.shape[1] % math.prod(mesh.shape[ax] for ax in length_axes) != 0:
    length_axes = ()
  if not batch_axes and not length_axes:
    return x
  axes = ["batch" if batch_axes else None, *([None] * (x.ndim - 1))]
  if length_axes:
    axes[1] = len_logical
  return (sharding or DefaultSharding()).constrain(x, tensor_name, tuple(axes))


# =================================================================================================
# Normalization layers and 4-stream gated residual (hyper-connection)
# =================================================================================================


def _last_axis_unsharded(x: jax.Array) -> bool:
  """Returns False only when an `Explicit` mesh shards `x`'s trailing dimension."""
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or not any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types):
    return True
  spec = getattr(getattr(jax.typeof(x), "sharding", None), "spec", None)
  return spec is None or len(spec) < x.ndim or spec[-1] is None


class Qwen3_8RMSNorm(nnx.Module):
  """RMSNorm with zero-centered scale (1.0 + scale) and optional group size."""

  def __init__(
      self,
      dim: int,
      group_size: int | None = None,
      eps: float = 1e-6,
      *,
      sharding: Sharding | None = None,
      rngs: nnx.Rngs | None = None,
  ):
    del rngs
    self.dim, self.group_size, self.eps = dim, group_size, eps
    if group_size is not None and dim % group_size != 0:
      raise ValueError(f"dim ({dim}) not divisible by group_size ({group_size}).")
    self.scale = nnx.Param(
        jnp.zeros((dim,), dtype=jnp.float32), **param_metadata(sharding or DefaultSharding(), "scale", ("norm",))
    )

  def _norm(self, x: jax.Array) -> jax.Array:
    if self.group_size is not None:
      shape = x.shape
      x = x.reshape(*shape[:-1], -1, self.group_size)
      var = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
      return (x * jax.lax.rsqrt(var + self.eps)).reshape(shape)
    return x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + self.eps)

  def __call__(self, x: jax.Array) -> jax.Array:
    if (
        self.group_size is not None
        and self.group_size % 128 == 0
        and (self.dim // self.group_size) <= 8
        and _last_axis_unsharded(x)
    ):
      g = self.group_size
      num_groups = self.dim // g
      scale_f32 = 1.0 + self.scale[...].astype(jnp.float32)
      chunks = []
      for i in range(num_groups):
        x_i = x[..., i * g : (i + 1) * g].astype(jnp.float32)
        var_i = jnp.mean(jnp.square(x_i), axis=-1, keepdims=True)
        s_i = scale_f32[i * g : (i + 1) * g]
        chunks.append((x_i * jax.lax.rsqrt(var_i + self.eps) * s_i).astype(x.dtype))
      return jnp.concatenate(chunks, axis=-1)
    x_f32 = x.astype(jnp.float32)
    scale_f32 = 1.0 + self.scale[...].astype(jnp.float32)
    return (self._norm(x_f32) * scale_f32).astype(x.dtype)


class Qwen3_8RMSNormGated(nnx.Module):
  """Gated RMSNorm with standard scale (init ones) and configurable gate activation."""

  def __init__(
      self,
      dim: int,
      eps: float = 1e-6,
      activation: str = "silu",
      *,
      sharding: Sharding | None = None,
      rngs: nnx.Rngs | None = None,
  ):
    del rngs
    self.dim, self.eps = dim, eps
    self.activation = activation
    if activation == "silu":
      self._act_fn = jax.nn.silu
    elif activation == "sigmoid":
      self._act_fn = jax.nn.sigmoid
    else:
      raise ValueError(f"Unsupported activation: {activation}. Expected 'silu' or 'sigmoid'.")
    self.scale = nnx.Param(
        jnp.ones((dim,), dtype=jnp.float32), **param_metadata(sharding or DefaultSharding(), "scale", ("norm",))
    )

  def __call__(self, x: jax.Array, gate: jax.Array) -> jax.Array:
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    variance = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
    x_norm = x_f32 * jax.lax.rsqrt(variance + self.eps)
    hidden = self.scale[...] * x_norm.astype(orig_dtype)
    gate_act = self._act_fn(gate.astype(jnp.float32))
    return (hidden * gate_act).astype(orig_dtype)


def l2norm(x: jax.Array, dim: int = -1, eps: float = 1e-6) -> jax.Array:
  """L2 normalization along a dimension aligning with FLA library."""
  x_f32 = x.astype(jnp.float32)
  return (x_f32 * jax.lax.rsqrt(jnp.sum(jnp.square(x_f32), axis=dim, keepdims=True) + eps)).astype(x.dtype)


def init_hyper_connection_streams(
    token_embeddings: jax.Array,
    hc_count: int = 4,
    sharding: Sharding | None = None,
) -> jax.Array:
  """Initializes residual stream by replicating token embeddings across streams."""
  return shard_batch(jnp.concatenate([token_embeddings] * hc_count, axis=-1), sharding, "hyper_connection_streams")


def _resolve_pallas_token_sharding(
    x: jax.Array,
    sharding: Sharding | None,
) -> tuple[bool, Any, tuple[Any, ...], int]:
  """Resolves `Auto` mesh + leading token `PartitionSpec` entries for per-shard Pallas execution."""
  mesh = jax.sharding.get_abstract_mesh()
  if not mesh.empty and any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types):
    return False, None, (), 0
  use_sharding = not mesh.empty and mesh.size > 1
  concrete_mesh: jax.sharding.Mesh | None = None
  if use_sharding:
    try:
      cand_mesh = jax.sharding.get_mesh()
      if isinstance(cand_mesh, jax.sharding.Mesh) and not cand_mesh.empty:
        concrete_mesh = cand_mesh
    except ValueError:
      concrete_mesh = None
    if concrete_mesh is None:
      raw_x = getattr(x, "primal", x)
      if isinstance(getattr(raw_x, "sharding", None), jax.sharding.SingleDeviceSharding):
        use_sharding = False
  shmap_mesh = (concrete_mesh if concrete_mesh is not None else mesh) if use_sharding else None
  sharding_obj = sharding or DefaultSharding()
  if use_sharding:
    batch_axes = get_batch_mesh_axes(sharding_obj)
    b_shards = math.prod(int(mesh.shape[ax]) for ax in batch_axes) if batch_axes else 1
    if b_shards > 1 and x.shape[0] % b_shards != 0:
      return False, None, (), 0
    b_entry = batch_axes if (batch_axes and b_shards > 1) else None
    if x.ndim == 3:
      norm_len_axes = get_norm_length_mesh_axes(sharding_obj)
      l_shards = math.prod(int(mesh.shape[ax]) for ax in norm_len_axes) if norm_len_axes else 1
      if l_shards > 1 and x.shape[1] % l_shards != 0:
        return False, None, (), 0
      l_entry = norm_len_axes if (norm_len_axes and l_shards > 1) else None
      lead_specs: tuple[Any, ...] = (b_entry, l_entry)
      local_tokens = (x.shape[0] // (b_shards if b_entry else 1)) * (x.shape[1] // (l_shards if l_entry else 1))
    else:
      lead_specs = (b_entry,)
      local_tokens = x.shape[0] // (b_shards if b_entry else 1)
  else:
    lead_specs = (None,) * (x.ndim - 1)
    local_tokens = x.size // x.shape[-1]
  return True, shmap_mesh, lead_specs, local_tokens


class Qwen3_8GatedResidual(nnx.Module):
  """4-stream Gated Residual (Hyper-Connection) module."""

  def __init__(
      self,
      emb_dim: int,
      hc_count: int = 4,
      hc_lowrank: int = 320,
      *,
      use_combine: bool = True,
      eps: float = 1e-6,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      enable_hc_pallas: bool = False,
      rngs: nnx.Rngs,
  ):
    self.emb_dim, self.hc_count = emb_dim, hc_count
    self.hc_lowrank, self.use_combine = hc_lowrank, use_combine
    self.eps = eps
    self.dtype, self.weight_dtype = dtype, weight_dtype
    self.sharding = sharding
    self.enable_hc_pallas = bool(enable_hc_pallas)

    # The concatenated `hc_count * emb_dim` stream dimension is the model dimension of these weights.
    hc_dim = hc_count * emb_dim
    self.hc_norm = Qwen3_8RMSNorm(hc_dim, group_size=emb_dim, eps=eps, sharding=sharding, rngs=rngs)
    kw = {"dtype": dtype, "param_dtype": weight_dtype, "rngs": rngs}
    self.input_mix_weight_down = _linear(
        hc_dim, hc_lowrank, sharding, "input_mix_weight_down", ("embed", None), align_fp8_embed=False, **kw
    )
    self.input_mix_weight_up = _linear(
        hc_lowrank, hc_dim, sharding, "input_mix_weight_up", (None, "embed"), align_fp8_embed=False, **kw
    )
    self.block_inject_weight = (
        _linear(hc_dim, hc_count, sharding, "block_inject_weight", ("embed", None), align_fp8_embed=False, **kw)
        if use_combine
        else None
    )

  def _pallas_dispatch_info(
      self,
      hyper_input: jax.Array,
      *,
      require_weights: bool,
  ) -> tuple[bool, Any, tuple[Any, ...]]:
    """Checks Pallas eligibility and returns `(eligible, shmap_mesh, lead_specs)`."""
    if not self.enable_hc_pallas:
      return False, None, ()
    if hyper_input.ndim not in (2, 3) or not _last_axis_unsharded(hyper_input):
      return False, None, ()
    if self.dtype is not None and hyper_input.dtype != jnp.dtype(self.dtype):
      return False, None, ()
    if require_weights:
      if not (_is_plain_linear(self.input_mix_weight_down) and _is_plain_linear(self.input_mix_weight_up)):
        return False, None, ()
      if self.input_mix_weight_down.use_bias or self.input_mix_weight_up.use_bias:
        return False, None, ()
      if _is_host_resident_array(self.hc_norm.scale[...], self.hc_norm.scale):
        return False, None, ()
      if _is_host_resident_array(self.input_mix_weight_down.kernel[...], self.input_mix_weight_down.kernel):
        return False, None, ()
      if _is_host_resident_array(self.input_mix_weight_up.kernel[...], self.input_mix_weight_up.kernel):
        return False, None, ()
      if self.block_inject_weight is not None:
        if not _is_plain_linear(self.block_inject_weight) or self.block_inject_weight.use_bias:
          return False, None, ()
        if _is_host_resident_array(self.block_inject_weight.kernel[...], self.block_inject_weight.kernel):
          return False, None, ()
    ok_mesh, shmap_mesh, lead_specs, local_tokens = _resolve_pallas_token_sharding(hyper_input, self.sharding)
    if not ok_mesh or local_tokens < 64:
      return False, None, ()
    check_mesh = shmap_mesh if shmap_mesh is not None else jax.sharding.get_abstract_mesh()
    is_tpu = m3_kernels.is_tpu_mesh(check_mesh) if not check_mesh.empty else (jax.default_backend() == "tpu")
    if not m3_hc_pallas.can_use_hc_pallas(
        emb_dim=self.emb_dim,
        hc_count=self.hc_count,
        hc_lowrank=self.hc_lowrank,
        is_tpu=is_tpu,
        dtype=hyper_input.dtype,
        interpret=False,
    ):
      return False, None, ()
    return True, shmap_mesh, lead_specs

  def _mix_from_down(self, normed: jax.Array, raw_down: jax.Array, out_dtype: Any) -> jax.Array:
    """Computes weighted average across residual streams from precomputed `raw_down`."""
    w_down = jax.nn.silu(raw_down / self.hc_count)
    w_up = jax.nn.sigmoid(self.input_mix_weight_up(w_down))
    if self.emb_dim % 128 == 0 and self.hc_count <= 8 and _last_axis_unsharded(w_up) and _last_axis_unsharded(normed):
      d = self.emb_dim
      prod = w_up * normed
      acc = prod[..., 0:d].astype(jnp.float32)
      for i in range(1, self.hc_count):
        acc = acc + prod[..., i * d : (i + 1) * d].astype(jnp.float32)
      return (acc / self.hc_count).astype(out_dtype)
    shape = w_up.shape[:-1]
    w_up_streams = w_up.reshape(*shape, self.hc_count, self.emb_dim)
    normed_streams = normed.reshape(*shape, self.hc_count, self.emb_dim)
    return jnp.mean(w_up_streams * normed_streams, axis=-2, dtype=jnp.float32).astype(out_dtype)

  def _mix(self, normed: jax.Array, out_dtype: Any) -> jax.Array:
    return self._mix_from_down(normed, self.input_mix_weight_down(normed), out_dtype)

  def mix_input(self, hyper_input: jax.Array) -> jax.Array:
    """Mixes multiple residual streams into a single representation."""
    if hyper_input.shape[-1] != self.hc_count * self.emb_dim:
      raise ValueError(f"Expected {self.hc_count * self.emb_dim} features, got {hyper_input.shape[-1]}.")
    ok_pl, shmap_mesh, lead_specs = self._pallas_dispatch_info(hyper_input, require_weights=True)
    if ok_pl:
      m3_kernels.log_kernel_dispatch(
          f"qwen3_8_hc_pallas_mix_d{self.emb_dim}_c{self.hc_count}_r{self.hc_lowrank}",
          f"Qwen3_8GatedResidual.mix_input: using hc_pallas (emb_dim={self.emb_dim}, "
          f"hc_count={self.hc_count}, hc_lowrank={self.hc_lowrank}, lead_specs={lead_specs}).",
      )
      sc = self.hc_norm.scale[...]
      wd = self.input_mix_weight_down.kernel[...].astype(hyper_input.dtype)
      wu = self.input_mix_weight_up.kernel[...].astype(hyper_input.dtype)
      eps = float(self.eps)
      if shmap_mesh is not None:
        x_spec = jax.sharding.PartitionSpec(*lead_specs, None)
        return jax.shard_map(
            lambda x_l, sc_l, wd_l, wu_l: m3_hc_pallas.hc_before_block_local(
                x_l,
                sc_l,
                wd_l,
                wu_l,
                None,
                emb_dim=self.emb_dim,
                hc_count=self.hc_count,
                hc_lowrank=self.hc_lowrank,
                eps=eps,
                interpret=False,
            )[0],
            mesh=shmap_mesh,
            in_specs=(
                x_spec,
                jax.sharding.PartitionSpec(None),
                jax.sharding.PartitionSpec(None, None),
                jax.sharding.PartitionSpec(None, None),
            ),
            out_specs=x_spec,
            check_vma=False,
        )(hyper_input, sc, wd, wu)
      return m3_hc_pallas.hc_before_block_local(
          hyper_input,
          sc,
          wd,
          wu,
          None,
          emb_dim=self.emb_dim,
          hc_count=self.hc_count,
          hc_lowrank=self.hc_lowrank,
          eps=eps,
          interpret=False,
      )[0]
    return self._mix(self.hc_norm(hyper_input), hyper_input.dtype)

  def before_block(self, hyper_input: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Pre-block transformation computing mixed input and injection weights."""
    if hyper_input.shape[-1] != self.hc_count * self.emb_dim:
      raise ValueError(f"Expected {self.hc_count * self.emb_dim} features, got {hyper_input.shape[-1]}.")
    if self.block_inject_weight is None:
      raise ValueError("block_inject_weight is None (use_combine=False).")
    ok_pl, shmap_mesh, lead_specs = self._pallas_dispatch_info(hyper_input, require_weights=True)
    if ok_pl:
      m3_kernels.log_kernel_dispatch(
          f"qwen3_8_hc_pallas_before_d{self.emb_dim}_c{self.hc_count}_r{self.hc_lowrank}",
          f"Qwen3_8GatedResidual.before_block: using hc_pallas (emb_dim={self.emb_dim}, "
          f"hc_count={self.hc_count}, hc_lowrank={self.hc_lowrank}, lead_specs={lead_specs}).",
      )
      sc = self.hc_norm.scale[...]
      wd = self.input_mix_weight_down.kernel[...].astype(hyper_input.dtype)
      wu = self.input_mix_weight_up.kernel[...].astype(hyper_input.dtype)
      wi = self.block_inject_weight.kernel[...].astype(hyper_input.dtype)
      eps = float(self.eps)
      if shmap_mesh is not None:
        x_spec = jax.sharding.PartitionSpec(*lead_specs, None)
        return jax.shard_map(
            lambda x_l, sc_l, wd_l, wu_l, wi_l: m3_hc_pallas.hc_before_block_local(
                x_l,
                sc_l,
                wd_l,
                wu_l,
                wi_l,
                emb_dim=self.emb_dim,
                hc_count=self.hc_count,
                hc_lowrank=self.hc_lowrank,
                eps=eps,
                interpret=False,
            ),
            mesh=shmap_mesh,
            in_specs=(
                x_spec,
                jax.sharding.PartitionSpec(None),
                jax.sharding.PartitionSpec(None, None),
                jax.sharding.PartitionSpec(None, None),
                jax.sharding.PartitionSpec(None, None),
            ),
            out_specs=(x_spec, x_spec),
            check_vma=False,
        )(hyper_input, sc, wd, wu, wi)
      return m3_hc_pallas.hc_before_block_local(
          hyper_input,
          sc,
          wd,
          wu,
          wi,
          emb_dim=self.emb_dim,
          hc_count=self.hc_count,
          hc_lowrank=self.hc_lowrank,
          eps=eps,
          interpret=False,
      )
    normed = self.hc_norm(hyper_input)
    raw_down = self.input_mix_weight_down(normed)
    raw_inject = self.block_inject_weight(normed)
    inject = (2.0 * jax.nn.sigmoid(raw_inject / self.hc_count)).astype(hyper_input.dtype)
    return self._mix_from_down(normed, raw_down, hyper_input.dtype), inject

  def combine(
      self,
      hyper_input: jax.Array,
      block_output: jax.Array,
      injection_weights: jax.Array,
  ) -> jax.Array:
    """Injects block output into hyper-connection residual streams."""
    if (
        block_output.shape[:-1] == hyper_input.shape[:-1]
        and injection_weights.shape[:-1] == hyper_input.shape[:-1]
        and block_output.dtype == hyper_input.dtype
        and injection_weights.dtype == hyper_input.dtype
        and _last_axis_unsharded(block_output)
        and _last_axis_unsharded(injection_weights)
    ):
      ok_pl, shmap_mesh, lead_specs = self._pallas_dispatch_info(hyper_input, require_weights=False)
      if ok_pl:
        m3_kernels.log_kernel_dispatch(
            f"qwen3_8_hc_pallas_combine_d{self.emb_dim}_c{self.hc_count}",
            f"Qwen3_8GatedResidual.combine: using hc_pallas (emb_dim={self.emb_dim}, "
            f"hc_count={self.hc_count}, lead_specs={lead_specs}).",
        )
        if shmap_mesh is not None:
          x_spec = jax.sharding.PartitionSpec(*lead_specs, None)
          return jax.shard_map(
              lambda x_l, b_l, inj_l: m3_hc_pallas.hc_combine_local(
                  x_l,
                  b_l,
                  inj_l,
                  emb_dim=self.emb_dim,
                  hc_count=self.hc_count,
                  interpret=False,
              ),
              mesh=shmap_mesh,
              in_specs=(x_spec, x_spec, x_spec),
              out_specs=x_spec,
              check_vma=False,
          )(hyper_input, block_output, injection_weights)
        return m3_hc_pallas.hc_combine_local(
            hyper_input,
            block_output,
            injection_weights,
            emb_dim=self.emb_dim,
            hc_count=self.hc_count,
            interpret=False,
        )
    if (
        self.emb_dim % 128 == 0
        and self.hc_count <= 8
        and _last_axis_unsharded(hyper_input)
        and _last_axis_unsharded(block_output)
        and _last_axis_unsharded(injection_weights)
    ):
      d = self.emb_dim
      streams = [
          hyper_input[..., i * d : (i + 1) * d] + block_output * injection_weights[..., i : i + 1]
          for i in range(self.hc_count)
      ]
      return jnp.concatenate(streams, axis=-1).astype(hyper_input.dtype)
    inj = jnp.expand_dims(block_output, axis=-2) * jnp.expand_dims(injection_weights, axis=-1)
    return (hyper_input + inj.reshape(*hyper_input.shape)).astype(hyper_input.dtype)

  def apply_block(
      self,
      hyper_input: jax.Array,
      block_fn: Callable[[jax.Array], jax.Array],
  ) -> jax.Array:
    """Executes before_block, applies block_fn, and combines.

    Args:
      hyper_input: Multi-stream residual representations with shape `(..., hc_count * emb_dim)`.
      block_fn: Callable mapping the mixed pre-block representation `(..., emb_dim)` to the
        single-stream block output `(..., emb_dim)`.

    Returns:
      The combined output `combine(hyper_input, block_fn(mixed), injection_weights)` with shape
      `(..., hc_count * emb_dim)`.
    """
    mixed, inject_gate = self.before_block(hyper_input)
    return self.combine(hyper_input, block_fn(mixed), inject_gate)


# =================================================================================================
# Gated DeltaNet recurrence (chunked and recurrent delta rules)
# =================================================================================================


# pylint: disable=no-name-in-module,too-many-positional-arguments


def _init_state(shape: tuple[int, ...], state: jax.Array | None) -> jax.Array:
  """Returns zero-initialized or float32-cast initial state."""
  return jnp.zeros(shape, jnp.float32) if state is None else state.astype(jnp.float32)


_block_doubling_unit_lower_inverse = m3_kernels.block_doubling_unit_lower_inverse


def jax_chunk_gated_delta_rule(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    chunk_size: int = 64,
    initial_state: jax.Array | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    chunk_inverse: str = "block_doubling",
) -> tuple[jax.Array, jax.Array | None]:
  """Chunked Gated DeltaNet forward pass in float32."""
  init_dtype = value.dtype
  s = key.shape[1]
  xs, state_shape = m3_kernels.gdn_chunk_inputs(
      query, key, value, g, beta, chunk_size, use_qk_l2norm_in_kernel, chunk_inverse
  )
  final_state, core_out = m3_kernels.gdn_chunk_scan(xs, _init_state(state_shape, initial_state))
  core_out = jnp.swapaxes(core_out[:, :, :s, :], 1, 2).astype(init_dtype)
  return core_out, (final_state if output_final_state else None)


def jax_recurrent_gated_delta_rule(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    initial_state: jax.Array | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[jax.Array, jax.Array | None]:
  """Recurrent Gated DeltaNet forward pass in float32."""
  prec = jax.lax.Precision.HIGHEST
  init_dtype = value.dtype
  if use_qk_l2norm_in_kernel:
    query, key = l2norm(query, dim=-1, eps=1e-6), l2norm(key, dim=-1, eps=1e-6)

  b, _, h, d_k = key.shape
  d_v = value.shape[-1]
  query = jnp.swapaxes(query.astype(jnp.float32), 1, 2) * (1.0 / jnp.sqrt(d_k))
  key, value, beta, g = (jnp.swapaxes(x.astype(jnp.float32), 1, 2) for x in (key, value, beta, g))

  init_state = _init_state((b, h, d_k, d_v), initial_state)

  def _step(state, inputs):
    q_t, k_t, v_t, beta_t, g_t = inputs
    state = state * jnp.expand_dims(jnp.exp(g_t), (-1, -2))
    kv_mem = jnp.squeeze(jnp.matmul(jnp.expand_dims(k_t, -2), state, precision=prec), -2)
    delta = (v_t - kv_mem) * jnp.expand_dims(beta_t, -1)
    state = state + jnp.matmul(jnp.expand_dims(k_t, -1), jnp.expand_dims(delta, -2), precision=prec)
    return state, jnp.squeeze(jnp.matmul(jnp.expand_dims(q_t, -2), state, precision=prec), -2)

  xs = tuple(jnp.moveaxis(x, 2, 0) for x in (query, key, value, beta, g))
  final_state, outs = jax.lax.scan(_step, init_state, xs)
  core_out = jnp.swapaxes(jnp.moveaxis(outs, 0, 2), 1, 2).astype(init_dtype)
  return core_out, (final_state if output_final_state else None)


# =================================================================================================
# Gated DeltaNet (GDN) linear attention layer
# =================================================================================================


# pylint: disable=no-name-in-module,too-many-positional-arguments


class Qwen3_8GatedDeltaNet(nnx.Module):
  """Gated DeltaNet (GDN) linear attention layer for Qwen3.8-Flash-Next."""

  def __init__(
      self,
      emb_dim: int = 2560,
      num_k_heads: int = 16,
      num_v_heads: int = 48,
      head_k_dim: int = 128,
      head_v_dim: int = 128,
      conv_kernel_size: int = 4,
      chunk_size: int = 64,
      eps: float = 1e-6,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      *,
      output_gate_activation: str,
      chunk_inverse: str = "block_doubling",
      kernel_backend: str = "auto",
      enable_conv_pallas: bool = False,
      rngs: nnx.Rngs,
  ):
    if chunk_inverse not in ("solve", "block_doubling"):
      raise ValueError(f"Expected chunk_inverse in ('solve', 'block_doubling'), got {chunk_inverse!r}.")
    if kernel_backend not in ("auto", "tokamax", "jax"):
      raise ValueError(f"Expected kernel_backend in ('auto', 'tokamax', 'jax'), got {kernel_backend!r}.")
    self.emb_dim, self.chunk_size, self.chunk_inverse = emb_dim, chunk_size, chunk_inverse
    self.kernel_backend = kernel_backend
    self.enable_conv_pallas = bool(enable_conv_pallas)
    self.num_k_heads, self.num_v_heads = num_k_heads, num_v_heads
    if num_v_heads % num_k_heads != 0:
      raise ValueError(f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads}).")
    self.head_k_dim, self.head_v_dim = head_k_dim, head_v_dim
    self.output_gate_activation = output_gate_activation
    self.dtype = dtype
    self.sharding = sharding

    self.key_dim = num_k_heads * head_k_dim
    self.value_dim = num_v_heads * head_v_dim
    conv_dim = self.key_dim * 2 + self.value_dim

    # `in_proj_qkv` emits the query, key, and value head groups one after another, so a contiguous split of its
    # features is not a split over heads: only the model dimension is sharded (no tensor parallelism).
    kw = {"dtype": dtype, "param_dtype": weight_dtype, "rngs": rngs}
    self.in_proj_qkv = _linear(emb_dim, conv_dim, sharding, "in_proj_qkv", ("embed", None), **kw)
    self.in_proj_z = _linear(emb_dim, self.value_dim, sharding, "in_proj_z", ("embed", None), **kw)
    self.in_proj_b = _linear(emb_dim, num_v_heads, sharding, "in_proj_b", ("embed", None), align_fp8_embed=False, **kw)
    self.in_proj_a = _linear(emb_dim, num_v_heads, sharding, "in_proj_a", ("embed", None), align_fp8_embed=False, **kw)

    self.conv1d = _depthwise_conv1d(conv_dim, conv_kernel_size, sharding, "conv1d", padding="CAUSAL", **kw)
    u = jax.random.uniform(rngs.params(), (num_v_heads,), minval=0.01, maxval=16.0)
    head_meta = param_metadata(sharding or DefaultSharding(), "A_log", (None,))
    self.A_log = nnx.Param(jnp.log(u.astype(jnp.float32)), **head_meta)  # pylint: disable=invalid-name
    self.dt_bias = nnx.Param(
        jnp.ones((num_v_heads,), dtype=jnp.float32), **param_metadata(sharding or DefaultSharding(), "dt_bias", (None,))
    )
    self.norm = Qwen3_8RMSNormGated(head_v_dim, eps=eps, activation=output_gate_activation, sharding=sharding, rngs=rngs)
    self.out_proj = _linear(self.value_dim, emb_dim, sharding, "out_proj", (None, "embed"), **kw)

  def _context_parallel_axes(
      self,
      seq_len: int,
      initial_state: jax.Array | None,
      output_final_state: bool,
  ) -> tuple[str, ...]:
    """Mesh axes to keep the sequence sharded on through the recurrence, or `()` for the unsharded rule.

    The context-parallel rule covers training: no carried-in state, no state returned, and a per-shard sequence that
    is a whole number of chunks. Everything else (decode, ragged lengths) runs the unsharded rule, where the
    partitioner gathers the sequence.
    """
    if self.sharding is None or initial_state is not None or output_final_state:
      return ()
    length_axes = get_length_mesh_axes(self.sharding)
    if not length_axes:
      return ()
    mesh = jax.sharding.get_abstract_mesh()
    if seq_len % (math.prod(mesh.shape[ax] for ax in length_axes) * self.chunk_size) != 0:
      return ()
    return length_axes

  def _try_pallas_conv_silu_l2norm(
      self,
      qkv: jax.Array,
      *,
      length_axes: tuple[str, ...],
      initial_state: jax.Array | None,
      output_final_state: bool,
  ) -> tuple[jax.Array, jax.Array, jax.Array, tuple[str, ...]] | None:
    """Runs VMEM-fused causal `Conv1D + SiLU + Q/K L2Norm` across both `CP > 1` and `CP == 1` when eligible."""
    if not self.enable_conv_pallas:
      return None
    if initial_state is not None or output_final_state or not _last_axis_unsharded(qkv):
      return None
    conv_w = self.conv1d.kernel[...]
    if self.conv1d.use_bias or _is_host_resident_array(conv_w, self.conv1d.kernel):
      return None

    b, s, c_dim = qkv.shape
    mesh = jax.sharding.get_abstract_mesh()
    if not mesh.empty and any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types):
      return None
    use_sharding = not mesh.empty and mesh.size > 1
    concrete_mesh: jax.sharding.Mesh | None = None
    if use_sharding:
      try:
        cand_mesh = jax.sharding.get_mesh()
        if isinstance(cand_mesh, jax.sharding.Mesh) and not cand_mesh.empty:
          concrete_mesh = cand_mesh
      except ValueError:
        concrete_mesh = None
      if concrete_mesh is None:
        raw_qkv = getattr(qkv, "primal", qkv)
        if isinstance(getattr(raw_qkv, "sharding", None), jax.sharding.SingleDeviceSharding):
          use_sharding = False
    shmap_mesh = (concrete_mesh if concrete_mesh is not None else mesh) if use_sharding else None

    eff_batch_axes: tuple[str, ...] = ()
    eff_length_axes: tuple[str, ...] = length_axes if use_sharding else ()
    channel_axes: tuple[str, ...] = ()
    if use_sharding:
      cand_batch = get_batch_mesh_axes(self.sharding)
      if cand_batch and b % math.prod(int(mesh.shape[ax]) for ax in cand_batch) == 0:
        eff_batch_axes = cand_batch
      chan_spec = _fp8_param_metadata(self.sharding, "conv1d", (None, None, "conv_channels"), conv_w.shape)[
          "out_sharding"
      ]
      channel_axes = tuple(
          ax
          for ax in _mesh_axis_names(chan_spec[2])
          if int(mesh.shape.get(ax, 1)) > 1 and ax not in eff_batch_axes and ax not in eff_length_axes
      )
      if channel_axes and c_dim % math.prod(int(mesh.shape[ax]) for ax in channel_axes) != 0:
        channel_axes = ()

    len_shards = math.prod(int(mesh.shape[ax]) for ax in eff_length_axes) if eff_length_axes else 1
    s_local = s // len_shards
    check_mesh = shmap_mesh if shmap_mesh is not None else mesh
    is_tpu = m3_kernels.is_tpu_mesh(check_mesh) if not check_mesh.empty else (jax.default_backend() == "tpu")
    if not m3_gdn_pallas.can_use_gdn_conv_pallas(
        s_local=s_local,
        conv_dim=c_dim,
        kernel_size=conv_w.shape[0],
        num_k_heads=self.num_k_heads,
        num_v_heads=self.num_v_heads,
        head_k_dim=self.head_k_dim,
        head_v_dim=self.head_v_dim,
        channel_sharded=bool(channel_axes),
        is_tpu=is_tpu,
        interpret=False,
    ):
      return None

    m3_kernels.log_kernel_dispatch(
        f"qwen3_8_gdn_conv_pallas_s{s_local}_c{c_dim}_cp{len_shards}",
        f"Qwen3_8GatedDeltaNet: using gdn_pallas causal Conv1D+SiLU+L2Norm "
        f"(s_local={s_local}, conv_dim={c_dim}, cp_shards={len_shards}, length_axes={eff_length_axes}).",
    )
    halo_len = conv_w.shape[0] - 1

    def _per_shard(x_l: jax.Array, k_l: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
      x_l = x_l.astype(self.dtype)
      k_l = k_l.astype(self.dtype)
      if eff_length_axes:
        tail = x_l[:, -halo_len:, :]
        if len(eff_length_axes) == 1:
          cp_ax = eff_length_axes[0]
          perm = [(i, (i + 1) % len_shards) for i in range(len_shards)]
          recv_halo = jax.lax.ppermute(tail, cp_ax, perm)
          shard_id = jax.lax.axis_index(cp_ax)
        else:
          all_tails = jax.lax.all_gather(tail, eff_length_axes, axis=0, tiled=False)
          shard_id = jax.lax.axis_index(eff_length_axes)
          recv_halo = all_tails[jnp.maximum(shard_id - 1, 0)]
        left_halo = checkpoint_name(jnp.where(shard_id == 0, jnp.zeros_like(recv_halo), recv_halo), "context")
      else:
        left_halo = jnp.zeros((x_l.shape[0], halo_len, x_l.shape[2]), dtype=x_l.dtype)
      return m3_gdn_pallas.gdn_causal_conv1d_silu_l2norm_local(
          x_l,
          left_halo,
          k_l,
          num_k_heads=self.num_k_heads,
          num_v_heads=self.num_v_heads,
          head_k_dim=self.head_k_dim,
          head_v_dim=self.head_v_dim,
          eps=1e-6,
          interpret=False,
      )

    if shmap_mesh is not None:
      b_entry = eff_batch_axes if eff_batch_axes else None
      l_entry = eff_length_axes if eff_length_axes else None
      x_spec = jax.sharding.PartitionSpec(b_entry, l_entry, None)
      k_spec = jax.sharding.PartitionSpec(None, None, None)
      out_spec = jax.sharding.PartitionSpec(b_entry, l_entry, None, None)
      q_n16, k_n16, v_act = jax.shard_map(
          _per_shard,
          mesh=shmap_mesh,
          in_specs=(x_spec, k_spec),
          out_specs=(out_spec, out_spec, out_spec),
          check_vma=False,
      )(qkv, conv_w)
    else:
      q_n16, k_n16, v_act = _per_shard(qkv, conv_w)
    return q_n16, k_n16, v_act, eff_batch_axes

  def __call__(
      self,
      hidden_states: jax.Array,
      attention_mask: jax.Array | None = None,
      initial_state: jax.Array | None = None,
      output_final_state: bool = False,
  ) -> jax.Array | tuple[jax.Array, jax.Array | None]:
    if attention_mask is not None:
      hidden_states = (hidden_states * jnp.expand_dims(attention_mask, -1)).astype(hidden_states.dtype)

    b, s, _ = hidden_states.shape
    qkv = checkpoint_name(self.in_proj_qkv(hidden_states), "qkv_proj")
    length_axes = self._context_parallel_axes(s, initial_state, output_final_state)
    batch_axes = ()

    pallas_conv = self._try_pallas_conv_silu_l2norm(
        qkv,
        length_axes=length_axes,
        initial_state=initial_state,
        output_final_state=output_final_state,
    )
    if pallas_conv is not None:
      query, key, value, batch_axes = pallas_conv
      prenormed = True
    else:
      if length_axes:
        batch_axes = get_batch_mesh_axes(self.sharding)
        mesh = jax.sharding.get_abstract_mesh()
        if b % math.prod(mesh.shape[ax] for ax in batch_axes) != 0:
          batch_axes = ()
        s_local = s // math.prod(mesh.shape[ax] for ax in length_axes)
        if s_local >= self.conv1d.kernel[...].shape[0] - 1:
          conv_out = m3_kernels.context_parallel_causal_conv1d(
              qkv,
              self.conv1d.kernel[...],
              batch_axes=batch_axes,
              length_axes=length_axes,
              sharding=self.sharding,
              dtype=self.dtype,
          )
        else:
          conv_out = self.conv1d(qkv)
      else:
        conv_out = self.conv1d(qkv)
      mixed_qkv = jax.nn.silu(conv_out)
      kd = self.key_dim
      query = mixed_qkv[..., :kd].reshape(b, s, self.num_k_heads, self.head_k_dim)
      key = mixed_qkv[..., kd : kd * 2].reshape(b, s, self.num_k_heads, self.head_k_dim)
      value = mixed_qkv[..., kd * 2 :].reshape(b, s, self.num_v_heads, self.head_v_dim)
      prenormed = False

    z = checkpoint_name(self.in_proj_z(hidden_states), "qkv_proj").reshape(b, s, self.num_v_heads, self.head_v_dim)

    b_proj = checkpoint_name(self.in_proj_b(hidden_states), "qkv_proj")
    a_proj = checkpoint_name(self.in_proj_a(hidden_states), "qkv_proj")
    g = -jnp.exp(self.A_log[...].astype(jnp.float32)) * jax.nn.softplus(
        a_proj.astype(jnp.float32) + self.dt_bias[...].astype(jnp.float32)
    )

    b_logits = b_proj
    mask: jax.Array | None = None
    if attention_mask is not None:
      mask = attention_mask != 0
      key = jnp.where(mask[:, :, None, None], key, 0.0)
      value = jnp.where(mask[:, :, None, None], value, 0.0)
      g = jnp.where(mask[:, :, None], g, 0.0)
      # -1024.0 is exact in fp16/bf16/fp32 and guarantees sigmoid(-1024.0) == 0.0 with zero grad on padded tokens.
      b_logits = jnp.where(mask[:, :, None], b_proj, jnp.asarray(-1024.0, dtype=b_proj.dtype))

    tokamax_out: jax.Array | None = None
    if initial_state is None and not output_final_state and s > 1 and self.kernel_backend != "jax":
      gdn_batch_axes = batch_axes
      if not gdn_batch_axes and self.sharding is not None:
        cand_batch = get_batch_mesh_axes(self.sharding)
        mesh = jax.sharding.get_abstract_mesh()
        if cand_batch and not mesh.empty and b % math.prod(mesh.shape[ax] for ax in cand_batch) == 0:
          gdn_batch_axes = cand_batch
      tokamax_out = m3_kernels.gated_delta_net(
          query,
          key,
          value,
          g,
          b_logits,
          chunk_size=self.chunk_size,
          use_qk_l2norm=not prenormed,
          batch_axes=gdn_batch_axes,
          length_axes=length_axes,
          backend=self.kernel_backend,
      )

    if tokamax_out is not None:
      core_attn_out, last_state = tokamax_out, None
    else:
      beta = jax.nn.sigmoid(b_proj)
      if mask is not None:
        beta = jnp.where(mask[:, :, None], beta, 0.0)
      if s == 1 and initial_state is not None:
        if self.num_v_heads // self.num_k_heads > 1:
          rep = self.num_v_heads // self.num_k_heads
          query, key = jnp.repeat(query, rep, axis=2), jnp.repeat(key, rep, axis=2)
        core_attn_out, last_state = jax_recurrent_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=not prenormed,
        )
      elif length_axes:
        core_attn_out, last_state = (
            m3_kernels.context_parallel_chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                batch_axes=batch_axes,
                length_axes=length_axes,
                chunk_size=self.chunk_size,
                use_qk_l2norm_in_kernel=not prenormed,
                chunk_inverse=self.chunk_inverse,
            ),
            None,
        )
      else:
        core_attn_out, last_state = jax_chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            chunk_size=self.chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=not prenormed,
            chunk_inverse=self.chunk_inverse,
        )
    core_attn_out = checkpoint_name(core_attn_out, "context")
    core_normed = self.norm(core_attn_out, z).reshape(b, s, self.value_dim)
    out = checkpoint_name(self.out_proj(core_normed), "out_proj")
    return (out, last_state) if output_final_state else out


# =================================================================================================
# Qwen Sparse Attention (QSA), indexer, and partial interleaved mRoPE
# =================================================================================================


# pylint: disable=no-name-in-module,too-many-positional-arguments


def rotate_half(x: jax.Array) -> jax.Array:
  """Rotates half the hidden dimensions of the input."""
  return jnp.concatenate((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), axis=-1)


def apply_rotary_pos_emb(
    q: jax.Array,
    k: jax.Array | None = None,
    cos: jax.Array | None = None,
    sin: jax.Array | None = None,
    unsqueeze_dim: int = 1,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """Applies Rotary Position Embedding to query and optionally key tensors."""
  if cos is None or sin is None:
    raise ValueError("cos and sin must be provided to apply_rotary_pos_emb.")
  cos, sin = jnp.expand_dims(cos, axis=unsqueeze_dim), jnp.expand_dims(sin, axis=unsqueeze_dim)
  d = cos.shape[-1]

  def _rot(x: jax.Array) -> jax.Array:
    return jnp.concatenate([(x[..., :d] * cos) + (rotate_half(x[..., :d]) * sin), x[..., d:]], axis=-1)

  return _rot(q) if k is None else (_rot(q), _rot(k))


class Qwen3_8RotaryEmbedding(nnx.Module):
  """Partial interleaved mRoPE for Qwen3.8-Flash-Next."""

  def __init__(
      self,
      head_dim: int,
      partial_rotary_factor: float = 0.25,
      rope_theta: float = 10000000.0,
      mrope_section: Sequence[int] = (11, 11, 10),
  ):
    self.mrope_section = tuple(mrope_section)
    dim = int(head_dim * partial_rotary_factor)
    if len(self.mrope_section) != 3 or sum(self.mrope_section) != dim // 2:
      raise ValueError(
          f"Expected 3 mrope_section values summing to {dim // 2} (rotary dim {dim} / 2), got {self.mrope_section}."
      )
    self.rotary_dim = dim
    self.rope_theta = float(rope_theta)
    inv_freq_np = 1.0 / (
        np.float64(self.rope_theta) ** (np.arange(0, self.rotary_dim, 2, dtype=np.float64) / np.float64(self.rotary_dim))
    )
    self._inv_freq = tuple(np.asarray(inv_freq_np, dtype=np.float32).tolist())

  @property
  def inv_freq(self) -> jax.Array:
    """Returns inverse frequencies precomputed in host `float64` and cast once to `float32`."""
    return jnp.asarray(self._inv_freq, dtype=jnp.float32)

  def apply_interleaved_mrope(self, freqs: jax.Array, mrope_section: Sequence[int]) -> jax.Array:
    """Interleaves multimodal frequency components."""
    freqs_t = freqs[0]
    for dim, offset in enumerate((1, 2), start=1):
      idx = slice(offset, mrope_section[dim] * 3, 3)
      freqs_t = freqs_t.at[..., idx].set(freqs[dim, ..., idx])
    return freqs_t

  def __call__(self, x: jax.Array, position_ids: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Generates cos and sin embeddings for input positions."""
    if position_ids.ndim == 2:
      position_ids = jnp.broadcast_to(position_ids[None, ...], (3, *position_ids.shape))
    freqs = position_ids[:, :, :, None].astype(jnp.float32) * self.inv_freq[None, None, None, :]
    freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
    emb = jnp.concatenate((freqs, freqs), axis=-1)
    return jnp.cos(emb).astype(x.dtype), jnp.sin(emb).astype(x.dtype)


def _qsa_indexer_raw_scores(q_4d: jax.Array, bk_3d: jax.Array) -> jax.Array:
  """Computes `(b, s_q, h, m)` QSA indexer logits with `(s_q * h)` folded on `bfloat16` MXUs."""
  b, s_q, h, d = q_4d.shape
  m = bk_3d.shape[1]
  if q_4d.dtype == jnp.bfloat16 and bk_3d.dtype == jnp.bfloat16:
    q_3d = jnp.reshape(q_4d, (b, s_q * h, d))
    dots = jax.lax.dot_general(
        q_3d,
        bk_3d,
        (((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    return jnp.reshape(dots, (b, s_q, h, m))
  return jnp.einsum("bthd,bmd->bthm", q_4d.astype(jnp.float32), bk_3d.astype(jnp.float32))


def _qsa_indexer_relu_sum_scores(q_4d: jax.Array, bk_3d: jax.Array) -> jax.Array:
  """Computes `sum_h relu(q_h @ bk^T)` in `float32` (`(b, s_q, m)`) via one BF16 MXU `dot_general` + epilogue reduce."""
  if q_4d.dtype == jnp.bfloat16 and bk_3d.dtype == jnp.bfloat16:
    dots = jax.lax.dot_general(
        q_4d,
        bk_3d,
        (((3,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
  else:
    dots = jnp.einsum("bthd,bmd->bthm", q_4d.astype(jnp.float32), bk_3d.astype(jnp.float32))
  return jnp.sum(jax.nn.relu(dots), axis=2)


def tiled_qsa_top_k(
    q_rot: jax.Array,
    block_keys: jax.Array,
    block_valid: jax.Array,
    block_seg_ids: jax.Array,
    group_starts: jax.Array,
    segment_ids: jax.Array,
    *,
    compress_ratio: int,
    index_head_dim: int,
    k_top: int,
    block_chunk_size: int,
    q_pos_offset: int | jax.Array = 0,
    approx_topk: bool = False,
    approx_topk_recall: float = 0.87,
) -> tuple[jax.Array, jax.Array]:
  """Computes exact top-k QSA block scores and global block indices by scanning key-block chunks."""
  b, s, h, _ = q_rot.shape
  num_blocks = block_keys.shape[1]
  mc = block_chunk_size
  num_chunks = (num_blocks + mc - 1) // mc
  m_pad = num_chunks * mc
  pad_m = m_pad - num_blocks

  bk_pad, bv_pad, bseg_pad, gstart_pad = block_keys, block_valid, block_seg_ids, group_starts
  if pad_m > 0:
    bk_pad = jnp.pad(bk_pad, ((0, 0), (0, pad_m), (0, 0)))
    bv_pad = jnp.pad(bv_pad, ((0, 0), (0, pad_m)), constant_values=False)
    bseg_pad = jnp.pad(bseg_pad, ((0, 0), (0, pad_m)), constant_values=0)
    gstart_pad = jnp.pad(gstart_pad, ((0, 0), (0, pad_m)), constant_values=0)

  bk_chunks = bk_pad.reshape(b, num_chunks, mc, index_head_dim).transpose(1, 0, 2, 3)
  bv_chunks = bv_pad.reshape(b, num_chunks, mc).transpose(1, 0, 2)
  bseg_chunks = bseg_pad.reshape(b, num_chunks, mc).transpose(1, 0, 2)
  gend_chunks = (gstart_pad + (compress_ratio - 1)).reshape(b, num_chunks, mc).transpose(1, 0, 2)
  qoff_arr = jnp.asarray(q_pos_offset, dtype=jnp.int32)

  q_dtype = q_rot.dtype
  bk_dtype = bk_chunks.dtype
  q_sharding = getattr(jax.typeof(q_rot), "sharding", None)
  bk_sharding = getattr(jax.typeof(bk_chunks), "sharding", None)
  mesh = jax.sharding.get_abstract_mesh()
  is_explicit = not mesh.empty and any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types)

  def _impl(
      q_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      seg_in: jax.Array,
      qoff_in: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    # Shard-local zero barriers keep scan-invariant masks tied to dynamic (q_in, bk_in) so
    # outer jax.checkpoint partial_eval cannot hoist [num_chunks, B, S, mc] tensors out of scan.
    unk_zero_bs = jax.lax.optimization_barrier(jnp.sum(q_in[:, :, :1, :1].astype(jnp.int32) * 0, axis=(2, 3)))
    unk_zero_b = jax.lax.optimization_barrier(jnp.sum(bk_in[:1, :, :1, :1].astype(jnp.int32) * 0, axis=(0, 2, 3)))

    sqrt_d = jnp.sqrt(float(index_head_dim))
    q_pos = (qoff_in + jnp.arange(s, dtype=jnp.int32)[None, :] + unk_zero_bs)[:, :, None]
    seg_q = (seg_in + unk_zero_bs)[:, :, None]
    q_nonpad = seg_q != 0
    bv_dyn = bv_in & (unk_zero_b[None, :, None] == 0)
    bseg_dyn = bseg_in + unk_zero_b[None, :, None]
    gend_dyn = gend_in + unk_zero_b[None, :, None]
    in_bounds_chunks = (jnp.arange(m_pad, dtype=jnp.int32) < num_blocks).reshape(num_chunks, mc)
    in_b_dyn = in_bounds_chunks[:, None, :] & (unk_zero_b[None, :, None] == 0)
    chunk_starts = (jnp.arange(num_chunks, dtype=jnp.int32) * mc)[:, None] + unk_zero_b[None, :]

    zero_bs1 = unk_zero_bs[:, :, None]
    init_vals = jnp.broadcast_to(zero_bs1.astype(jnp.float32) + jnp.float32(-jnp.inf), (b, s, k_top))
    init_idx = jnp.broadcast_to(zero_bs1, (b, s, k_top))

    def _scan_body(
        carry: tuple[jax.Array, jax.Array],
        xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
      run_vals, run_idx = carry
      bk_c, bv_c, bseg_c, gend_c, in_b_c, chunk_start = xs

      scores = _qsa_indexer_relu_sum_scores(q_in, bk_c) / sqrt_d
      chunk_valid = bv_c[:, None, :] & (bseg_c[:, None, :] == seg_q) & (gend_c[:, None, :] <= q_pos) & q_nonpad
      masked_fill = jnp.where(in_b_c[:, None, :], jnp.float32(-1e9), jnp.float32(-jnp.inf))
      chunk_scores = jnp.where(chunk_valid, scores, masked_fill)

      cand_vals = jnp.concatenate([run_vals, chunk_scores], axis=-1)
      if approx_topk and k_top < cand_vals.shape[-1]:
        next_vals, pick = jax.lax.approx_max_k(cand_vals, k_top, recall_target=approx_topk_recall)
      else:
        next_vals, pick = jax.lax.top_k(cand_vals, k_top)
      from_run = pick < k_top
      picked_run_idx = jnp.take_along_axis(run_idx, jnp.where(from_run, pick, 0), axis=-1)
      next_idx = jnp.where(from_run, picked_run_idx, chunk_start[:, None, None] + (pick - k_top))
      return (next_vals, next_idx), None

    (top_vals, top_indices), _ = jax.lax.scan(
        _scan_body,
        (init_vals, init_idx),
        (bk_in, bv_dyn, bseg_dyn, gend_dyn, in_b_dyn, chunk_starts),
    )
    return top_vals, top_indices

  @jax.custom_vjp
  def _kernel(
      q_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      seg_in: jax.Array,
      qoff_in: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    return _impl(q_in, bk_in, bv_in, bseg_in, gend_in, seg_in, qoff_in)

  def _fwd(
      q_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      seg_in: jax.Array,
      qoff_in: jax.Array,
  ) -> tuple[tuple[jax.Array, jax.Array], tuple[()]]:
    return _impl(q_in, bk_in, bv_in, bseg_in, gend_in, seg_in, qoff_in), ()

  def _bwd(
      _res: tuple[()],
      _g: tuple[jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array, None, None, None, None, None]:
    dq = (
        jnp.zeros((b, s, h, index_head_dim), dtype=q_dtype, out_sharding=q_sharding)
        if is_explicit and q_sharding is not None
        else jnp.zeros((b, s, h, index_head_dim), dtype=q_dtype)
    )
    dbk = (
        jnp.zeros((num_chunks, b, mc, index_head_dim), dtype=bk_dtype, out_sharding=bk_sharding)
        if is_explicit and bk_sharding is not None
        else jnp.zeros((num_chunks, b, mc, index_head_dim), dtype=bk_dtype)
    )
    return dq, dbk, None, None, None, None, None

  _kernel.defvjp(_fwd, _bwd)
  return _kernel(q_rot, bk_chunks, bv_chunks, bseg_chunks, gend_chunks, segment_ids, qoff_arr)


def query_chunk_qsa_top_k(
    q_rot: jax.Array,
    block_keys: jax.Array,
    block_valid: jax.Array,
    block_seg_ids: jax.Array,
    group_starts: jax.Array,
    segment_ids: jax.Array,
    *,
    compress_ratio: int,
    index_head_dim: int,
    k_top: int,
    q_chunk_size: int,
    q_pos_offset: int | jax.Array = 0,
    approx_topk: bool = False,
    approx_topk_recall: float = 0.87,
) -> tuple[jax.Array, jax.Array]:
  """Scans QSA top-k over query chunks against all `num_blocks` key blocks in one shot (zero `take_along_axis`)."""
  b, s_q, h, _ = q_rot.shape
  num_blocks = block_keys.shape[1]
  qc = max(1, min(s_q, int(q_chunk_size)))
  num_q_chunks = (s_q + qc - 1) // qc
  s_pad = num_q_chunks * qc
  pad_q = s_pad - s_q
  qoff_arr = jnp.asarray(q_pos_offset, dtype=jnp.int32)
  gend = group_starts + (compress_ratio - 1)

  q_pad = jnp.pad(q_rot, ((0, 0), (0, pad_q), (0, 0), (0, 0))) if pad_q > 0 else q_rot
  seg_pad = jnp.pad(segment_ids, ((0, 0), (0, pad_q)), constant_values=0) if pad_q > 0 else segment_ids
  q_chunks = q_pad.reshape(b, num_q_chunks, qc, h, index_head_dim).transpose(1, 0, 2, 3, 4)
  seg_chunks = seg_pad.reshape(b, num_q_chunks, qc).transpose(1, 0, 2)

  q_dtype = q_chunks.dtype
  bk_dtype = block_keys.dtype
  q_sharding = getattr(jax.typeof(q_chunks), "sharding", None)
  bk_sharding = getattr(jax.typeof(block_keys), "sharding", None)
  mesh = jax.sharding.get_abstract_mesh()
  is_explicit = not mesh.empty and any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types)

  def _impl(
      qc_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      segc_in: jax.Array,
      qoff_in: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    unk_zero_b = jax.lax.optimization_barrier(jnp.sum(bk_in[:, :1, :1].astype(jnp.int32) * 0, axis=(1, 2)))
    sqrt_d = jnp.sqrt(float(index_head_dim))
    q_chunk_offs = qoff_in + jnp.arange(num_q_chunks, dtype=jnp.int32) * jnp.int32(qc)
    bv_dyn = bv_in & (unk_zero_b[:, None] == 0)
    bseg_dyn = bseg_in + unk_zero_b[:, None]
    gend_dyn = gend_in + unk_zero_b[:, None]

    def _scan_q(
        _: None,
        xs: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[None, tuple[jax.Array, jax.Array]]:
      q_c, seg_c, c_off = xs
      scores = _qsa_indexer_relu_sum_scores(q_c, bk_in) / sqrt_d
      q_pos_c = (c_off + jnp.arange(qc, dtype=jnp.int32))[None, :, None]
      valid_q_block = (
          bv_dyn[:, None, :]
          & (bseg_dyn[:, None, :] == seg_c[:, :, None])
          & (gend_dyn[:, None, :] <= q_pos_c)
          & (seg_c[:, :, None] != 0)
      )
      masked_scores = jnp.where(valid_q_block, scores, jnp.float32(-1e9))
      if approx_topk and k_top < num_blocks:
        c_vals, c_idx = jax.lax.approx_max_k(masked_scores, k_top, recall_target=approx_topk_recall)
      else:
        c_vals, c_idx = jax.lax.top_k(masked_scores, k_top)
      return None, (c_vals, c_idx.astype(jnp.int32))

    _, (vals_c, idx_c) = jax.lax.scan(_scan_q, None, (qc_in, segc_in, q_chunk_offs))
    vals_out = vals_c.transpose(1, 0, 2, 3).reshape(b, s_pad, k_top)
    idx_out = idx_c.transpose(1, 0, 2, 3).reshape(b, s_pad, k_top)
    if pad_q > 0:
      return vals_out[:, :s_q], idx_out[:, :s_q]
    return vals_out, idx_out

  @jax.custom_vjp
  def _kernel(
      qc_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      segc_in: jax.Array,
      qoff_in: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    return _impl(qc_in, bk_in, bv_in, bseg_in, gend_in, segc_in, qoff_in)

  def _fwd(
      qc_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      segc_in: jax.Array,
      qoff_in: jax.Array,
  ) -> tuple[tuple[jax.Array, jax.Array], tuple[()]]:
    return _impl(qc_in, bk_in, bv_in, bseg_in, gend_in, segc_in, qoff_in), ()

  def _bwd(
      _res: tuple[()],
      _g: tuple[jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array, None, None, None, None, None]:
    dqc = (
        jnp.zeros((num_q_chunks, b, qc, h, index_head_dim), dtype=q_dtype, out_sharding=q_sharding)
        if is_explicit and q_sharding is not None
        else jnp.zeros((num_q_chunks, b, qc, h, index_head_dim), dtype=q_dtype)
    )
    dbk = (
        jnp.zeros((b, num_blocks, index_head_dim), dtype=bk_dtype, out_sharding=bk_sharding)
        if is_explicit and bk_sharding is not None
        else jnp.zeros((b, num_blocks, index_head_dim), dtype=bk_dtype)
    )
    return dqc, dbk, None, None, None, None, None

  _kernel.defvjp(_fwd, _bwd)
  return _kernel(q_chunks, block_keys, block_valid, block_seg_ids, gend, seg_chunks, qoff_arr)


class Qwen3_8QSAIndexer(nnx.Module):
  """MQA micro-block indexer selecting top-k complete blocks for QSA."""

  def __init__(
      self,
      emb_dim: int = 2560,
      index_n_heads: int = 4,
      index_kv_heads: int = 1,
      index_head_dim: int = 128,
      token_budget: int = 2048,
      compress_ratio: int = 4,
      eps: float = 1e-6,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      *,
      mask_mode: str = "gather",
      block_chunk_size: int | None = None,
      approx_topk: bool = False,
      approx_topk_recall: float = 0.87,
      rngs: nnx.Rngs,
  ):
    if index_kv_heads != 1:
      raise ValueError(f"Expected index_kv_heads == 1 (MQA indexer keys), got {index_kv_heads}.")
    if compress_ratio <= 0 or token_budget < compress_ratio:
      raise ValueError(
          "Expected compress_ratio > 0 and token_budget >= compress_ratio,"
          f" got compress_ratio={compress_ratio}, token_budget={token_budget}."
      )
    if mask_mode not in ("gather", "reshape"):
      raise ValueError(f"Expected mask_mode in ('gather', 'reshape'), got {mask_mode!r}.")
    if block_chunk_size is not None and block_chunk_size <= 0:
      raise ValueError(f"Expected block_chunk_size > 0 or None, got {block_chunk_size}.")
    self.sharding = sharding or DefaultSharding()
    self.index_head_dim, self.index_n_heads = index_head_dim, index_n_heads
    self.token_budget = token_budget
    self.compress_ratio, self.block_topk = compress_ratio, token_budget // compress_ratio
    self.mask_mode = mask_mode
    self.block_chunk_size = block_chunk_size
    self.approx_topk = bool(approx_topk)
    self.approx_topk_recall = float(approx_topk_recall)

    # Query heads and the single key head share the output dimension, so only the model dimension is sharded.
    kw = {"dtype": dtype, "param_dtype": weight_dtype, "rngs": rngs}
    index_dim = (index_n_heads + index_kv_heads) * index_head_dim
    self.index_qk_proj = _linear(
        emb_dim, index_dim, sharding, "index_qk_proj", ("embed", None), align_fp8_embed=False, **kw
    )
    self.q_layernorm = Qwen3_8RMSNorm(index_head_dim, eps=eps, sharding=sharding, rngs=rngs)
    self.k_layernorm = Qwen3_8RMSNorm(index_head_dim, eps=eps, sharding=sharding, rngs=rngs)

  def __call__(
      self,
      hidden_states: jax.Array,
      position_embeddings: tuple[jax.Array, jax.Array],
      attention_mask: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
      return_token_mask: bool = True,
      *,
      doc_start: jax.Array | None = None,
      block_chunk_size: int | None = None,
  ) -> tuple[jax.Array | None, jax.Array]:
    """Computes sparse token mask (B, 1, S, S) and document-local block indices (B, S, topk)."""
    if attention_mask is not None and attention_mask.ndim != 2:
      raise ValueError(f"Expected 2D (B, S) attention_mask or None, got shape {attention_mask.shape}.")
    if block_chunk_size is not None and block_chunk_size <= 0:
      raise ValueError(f"Expected block_chunk_size > 0 or None, got {block_chunk_size}.")

    b, s, _ = hidden_states.shape
    c = self.compress_ratio
    full_cos = jax.lax.stop_gradient(position_embeddings[0])
    full_sin = jax.lax.stop_gradient(position_embeddings[1])
    # Block selection outputs non-differentiable `(bool | None, int32)`; detach inputs and params upfront so
    # `jax.linearize` inside outer `jax.checkpoint` never traces JVP tangents through `index_qk_proj`.
    hidden_states = jax.lax.stop_gradient(hidden_states)
    gd_ix, params_ix, rest_ix = nnx.split(self, nnx.Param, ...)
    mod = nnx.merge(gd_ix, jax.tree.map(jax.lax.stop_gradient, params_ix), rest_ix)

    curr_cos, curr_sin = full_cos[:, -s:, :], full_sin[:, -s:, :]
    qk = jax.lax.stop_gradient(mod.index_qk_proj(hidden_states))
    q_dim = self.index_n_heads * self.index_head_dim
    q = mod.q_layernorm(qk[..., :q_dim].reshape(b, s, self.index_n_heads, self.index_head_dim))
    q_rot = apply_rotary_pos_emb(q, cos=curr_cos, sin=curr_sin, unsqueeze_dim=2)
    assert isinstance(q_rot, jax.Array)
    q_rot = jax.lax.stop_gradient(q_rot)
    raw_keys = jax.lax.stop_gradient(qk[..., q_dim:].reshape(b, s, self.index_head_dim))
    k_scale = jax.lax.stop_gradient(mod.k_layernorm.scale[...])
    k_eps = mod.k_layernorm.eps
    idx_hdim = self.index_head_dim
    blk_topk = self.block_topk
    _, _, updated_rest_ix = nnx.split(mod, nnx.Param, ...)
    if jax.tree.leaves(updated_rest_ix):
      nnx.update(self, updated_rest_ix)

    unpacked = segment_ids is None and attention_mask is None
    if segment_ids is None:
      segment_ids = jnp.ones((b, s), dtype=jnp.int32)
    else:
      segment_ids = jax.lax.stop_gradient(segment_ids.astype(jnp.int32))
    if attention_mask is not None:
      segment_ids = jnp.where(jax.lax.stop_gradient(attention_mask) != 0, segment_ids, 0)

    num_blocks = max(1, s // c)
    k_top = min(blk_topk, num_blocks)
    explicit_chunk = block_chunk_size if block_chunk_size is not None else self.block_chunk_size

    def _select_blocks(
        q_in: jax.Array,
        rk_full: jax.Array,
        fc_full: jax.Array,
        fs_full: jax.Array,
        seg_full: jax.Array,
        ks_in: jax.Array,
        q_off: int | jax.Array,
        precomp_doc_start: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array | None]:
      b_loc, s_q_loc = q_in.shape[:2]
      if unpacked and s >= c:
        doc_start_full: jax.Array | None = None
        group_starts = jnp.broadcast_to((jnp.arange(num_blocks, dtype=jnp.int32) * c)[None, :], (b_loc, num_blocks))
        block_valid = jnp.ones((b_loc, num_blocks), dtype=bool)
        block_seg_ids = jnp.ones((b_loc, num_blocks), dtype=jnp.int32)
        block_keys_raw = rk_full[:, : num_blocks * c, :].reshape(b_loc, num_blocks, c, idx_hdim)
        cos_blk = fc_full[:, : num_blocks * c : c, :]
        sin_blk = fs_full[:, : num_blocks * c : c, :]
      else:
        if precomp_doc_start is not None:
          doc_start_full = precomp_doc_start
        else:
          doc_start_full = jnp.zeros((b_loc, s), dtype=jnp.int32) if unpacked else _compute_qsa_doc_start(seg_full)
        lpos_full = jnp.arange(s, dtype=jnp.int32)[None, :] - doc_start_full
        end_t = jnp.clip(jnp.arange(s, dtype=jnp.int32) + c - 1, 0, s - 1)
        is_block_start = (
            (seg_full != 0)
            & ((lpos_full % c) == 0)
            & ((jnp.arange(s, dtype=jnp.int32) + c - 1 < s)[None, :])
            & (seg_full[:, end_t] == seg_full)
        )
        group_starts = jax.vmap(lambda m: jnp.nonzero(m, size=num_blocks, fill_value=0)[0])(is_block_start)
        block_valid = jnp.arange(num_blocks, dtype=jnp.int32)[None, :] < jnp.sum(
            is_block_start.astype(jnp.int32), axis=-1, keepdims=True
        )
        block_seg_ids = jnp.take_along_axis(seg_full, group_starts, axis=1)
        block_token_idx = jnp.clip(group_starts[:, :, None] + jnp.arange(c, dtype=jnp.int32)[None, None, :], 0, s - 1)
        block_keys_raw = jax.vmap(lambda k, idx: k[idx])(rk_full, block_token_idx)
        cos_blk = jax.vmap(lambda cb, idx: cb[idx])(fc_full, group_starts)
        sin_blk = jax.vmap(lambda sb, idx: sb[idx])(fs_full, group_starts)

      mean_k = jnp.mean(block_keys_raw.astype(jnp.float32), axis=2).astype(rk_full.dtype).astype(jnp.float32)
      var_k = jnp.mean(jnp.square(mean_k), axis=-1, keepdims=True)
      pooled_keys = (mean_k * jax.lax.rsqrt(var_k + k_eps) * (1.0 + ks_in.astype(jnp.float32))).astype(rk_full.dtype)
      res = apply_rotary_pos_emb(pooled_keys[:, :, None, :], cos=cos_blk, sin=sin_blk, unsqueeze_dim=2)
      assert isinstance(res, jax.Array)
      block_keys = res.squeeze(2)

      seg_q_loc = (
          jnp.ones((b_loc, s_q_loc), dtype=jnp.int32)
          if unpacked
          else jax.lax.dynamic_slice_in_dim(seg_full, q_off, s_q_loc, axis=1)
      )
      eff_chunk: int | None = None
      q_chunk_sz: int | None = None
      use_approx = bool(self.approx_topk)
      approx_recall = float(self.approx_topk_recall)
      if not return_token_mask:
        if explicit_chunk is not None:
          eff_chunk = explicit_chunk
        elif num_blocks <= 32768:
          if b_loc * s_q_loc * q_in.shape[2] * num_blocks <= 16 * 1024 * 1024:
            eff_chunk = num_blocks
          else:
            # `qc = 128` at 64K (`2 * 128 * 4 * 16384` = 64 MiB) keeps `dot_general + relu + sum(axis=2)` in VMEM.
            q_chunk_sz = max(128, (16 * 1024 * 1024) // max(1, b_loc * q_in.shape[2] * num_blocks))
        else:
          target_elems = 64 * 1024 * 1024  # <= 256 MiB float32 score tile per shard
          eff_chunk = max(blk_topk, min(4096, target_elems // max(1, b_loc * s_q_loc)))

      if q_chunk_sz is not None and s_q_loc > q_chunk_sz:
        top_vals, top_indices = query_chunk_qsa_top_k(
            q_in,
            block_keys,
            block_valid,
            block_seg_ids,
            group_starts,
            seg_q_loc,
            compress_ratio=c,
            index_head_dim=idx_hdim,
            k_top=k_top,
            q_chunk_size=q_chunk_sz,
            q_pos_offset=q_off,
            approx_topk=use_approx,
            approx_topk_recall=approx_recall,
        )
      elif eff_chunk is not None and num_blocks > eff_chunk:
        top_vals, top_indices = tiled_qsa_top_k(
            q_in,
            block_keys,
            block_valid,
            block_seg_ids,
            group_starts,
            seg_q_loc,
            compress_ratio=c,
            index_head_dim=idx_hdim,
            k_top=k_top,
            block_chunk_size=eff_chunk,
            q_pos_offset=q_off,
            approx_topk=use_approx,
            approx_topk_recall=approx_recall,
        )
      else:
        scores = _qsa_indexer_relu_sum_scores(q_in, block_keys) / jnp.sqrt(float(idx_hdim))
        q_pos_vec = (jnp.asarray(q_off, dtype=jnp.int32) + jnp.arange(s_q_loc, dtype=jnp.int32))[None, :, None]
        valid_q_block = (
            block_valid[:, None, :]
            & (block_seg_ids[:, None, :] == seg_q_loc[:, :, None])
            & ((group_starts + c - 1)[:, None, :] <= q_pos_vec)
            & (seg_q_loc[:, :, None] != 0)
        )
        masked_scores = jnp.where(valid_q_block, scores, -1e9)
        if use_approx and (not return_token_mask) and k_top < num_blocks:
          top_vals, top_indices = jax.lax.approx_max_k(masked_scores, k_top, recall_target=approx_recall)
        else:
          top_vals, top_indices = jax.lax.top_k(masked_scores, k_top)

      if unpacked and s >= c:
        doc_local_idx = top_indices
      else:
        assert doc_start_full is not None
        doc_start_q = jax.lax.dynamic_slice_in_dim(doc_start_full, q_off, s_q_loc, axis=1)
        gathered_starts = jax.vmap(lambda gs, idx: gs[idx])(group_starts, top_indices)
        doc_local_idx = (gathered_starts - doc_start_q[:, :, None]) // c

      sbi = jnp.where(top_vals > -1e8, doc_local_idx, -1).astype(jnp.int32)
      if blk_topk > k_top:
        sbi = jnp.pad(sbi, ((0, 0), (0, 0), (0, blk_topk - k_top)), constant_values=-1)
      return sbi, doc_start_full

    mesh = jax.sharding.get_abstract_mesh()
    use_sharding = (
        not mesh.empty and mesh.size > 1 and not any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types)
    )
    concrete_mesh: jax.sharding.Mesh | None = None
    if use_sharding:
      try:
        cand_mesh = jax.sharding.get_mesh()
        if isinstance(cand_mesh, jax.sharding.Mesh) and not cand_mesh.empty:
          concrete_mesh = cand_mesh
      except ValueError:
        concrete_mesh = None
    if use_sharding and concrete_mesh is None:
      raw_q_rot = getattr(q_rot, "primal", q_rot)
      if isinstance(getattr(raw_q_rot, "sharding", None), jax.sharding.SingleDeviceSharding):
        use_sharding = False
    length_axes = get_length_mesh_axes(self.sharding) if (use_sharding and not return_token_mask) else ()
    q_seq_shards = math.prod(mesh.shape[ax] for ax in length_axes) if length_axes else 1
    if not return_token_mask and q_seq_shards > 1 and (s % q_seq_shards == 0):
      batch_axes = get_batch_mesh_axes(self.sharding)
      batch_shards = math.prod(mesh.shape[ax] for ax in batch_axes) if batch_axes else 1
      b_spec = batch_axes if (batch_axes and b % batch_shards == 0) else None
      shmap_mesh = concrete_mesh if concrete_mesh is not None else mesh
      pspec = jax.sharding.PartitionSpec
      cos_sh_ok = full_cos.shape[1] == s and full_sin.shape[1] == s
      cos_len_spec = length_axes if cos_sh_ok else None

      def _cp_select(
          q_sh: jax.Array,
          rk_sh: jax.Array,
          fc_sh: jax.Array,
          fs_sh: jax.Array,
          seg_sh: jax.Array,
          ks_rep: jax.Array,
      ) -> jax.Array:
        q_shard_idx = jnp.int32(0)
        for ax in length_axes:
          q_shard_idx = q_shard_idx * int(mesh.shape[ax]) + jax.lax.axis_index(ax)
        q_off = q_shard_idx * jnp.int32(s // q_seq_shards)
        rk_full = jax.lax.all_gather(rk_sh, length_axes, axis=1, tiled=True)
        fc_full = jax.lax.all_gather(fc_sh, length_axes, axis=1, tiled=True) if cos_sh_ok else fc_sh
        fs_full = jax.lax.all_gather(fs_sh, length_axes, axis=1, tiled=True) if cos_sh_ok else fs_sh
        seg_full = (
            jnp.ones((q_sh.shape[0], s), dtype=jnp.int32)
            if unpacked
            else jax.lax.all_gather(seg_sh, length_axes, axis=1, tiled=True)
        )
        sbi_loc, _ = _select_blocks(q_sh, rk_full, fc_full, fs_full, seg_full, ks_rep, q_off)
        return sbi_loc

      selected_block_indices = jax.shard_map(
          _cp_select,
          mesh=shmap_mesh,
          in_specs=(
              pspec(b_spec, length_axes, None, None),
              pspec(b_spec, length_axes, None),
              pspec(b_spec, cos_len_spec, None),
              pspec(b_spec, cos_len_spec, None),
              pspec(b_spec, length_axes),
              pspec(None),
          ),
          out_specs=pspec(b_spec, length_axes, None),
          check_vma=False,
      )(q_rot, raw_keys, full_cos, full_sin, segment_ids, k_scale)
      return None, jax.lax.stop_gradient(selected_block_indices)

    pre_ds = jax.lax.stop_gradient(doc_start.astype(jnp.int32)) if doc_start is not None else None
    selected_block_indices, doc_start_opt = _select_blocks(
        q_rot, raw_keys, full_cos, full_sin, segment_ids, k_scale, 0, precomp_doc_start=pre_ds
    )
    if not return_token_mask:
      return None, jax.lax.stop_gradient(selected_block_indices)
    doc_start_res = jnp.zeros((b, s), dtype=jnp.int32) if doc_start_opt is None else doc_start_opt
    local_pos = jnp.arange(s, dtype=jnp.int32)[None, :] - doc_start_res
    same_doc = (segment_ids[:, :, None] == segment_ids[:, None, :]) & (segment_ids[:, :, None] != 0)
    if self.mask_mode == "reshape" and s <= self.token_budget:
      ar_k, ar_q = jnp.arange(s)[None, None, :], jnp.arange(s)[None, :, None]
      token_mask = (same_doc & (ar_k <= ar_q))[:, None, :, :]
      return token_mask, selected_block_indices
    m_local = jnp.arange(num_blocks)[None, None, :]
    in_topk = jnp.any(
        (selected_block_indices[:, :, :, None] == m_local) & (selected_block_indices[:, :, :, None] >= 0), axis=2
    )
    ar_k, ar_q = jnp.arange(s)[None, None, :], jnp.arange(s)[None, :, None]
    if self.mask_mode == "reshape" and unpacked:
      expanded = jnp.broadcast_to(in_topk[:, :, :, None], (b, s, num_blocks, c)).reshape(b, s, num_blocks * c)
      if num_blocks * c < s:
        pad_cols = jnp.broadcast_to(in_topk[:, :, -1:], (b, s, s - num_blocks * c))
        is_selected = jnp.concatenate([expanded, pad_cols], axis=-1)
      else:
        is_selected = expanded[..., :s]
      in_tail = ar_k >= (((ar_q + 1) // c) * c)
      token_mask = ((ar_k <= ar_q) & (is_selected | in_tail))[:, None, :, :]
      return token_mask, selected_block_indices
    if self.mask_mode == "reshape":
      lblk = jnp.clip(local_pos // c, 0, num_blocks - 1)
      one_hot_lblk = jax.nn.one_hot(lblk, num_blocks, dtype=jnp.bfloat16)
      is_selected = jnp.einsum("bqm,bkm->bqk", in_topk.astype(jnp.bfloat16), one_hot_lblk) > 0.5
      in_tail = local_pos[:, None, :] >= (((local_pos + 1) // c) * c)[:, :, None]
      token_mask = (same_doc & (ar_k <= ar_q) & (is_selected | in_tail))[:, None, :, :]
      return token_mask, selected_block_indices

    is_selected = jnp.take_along_axis(
        in_topk, jnp.clip((ar_k - doc_start_res[:, :, None]) // c, 0, num_blocks - 1), axis=-1
    )
    in_tail = ar_k >= (doc_start_res + ((jnp.arange(s)[None, :] - doc_start_res + 1) // c) * c)[:, :, None]
    token_mask = (same_doc & (ar_k <= ar_q) & (is_selected | in_tail))[:, None, :, :]
    return token_mask, selected_block_indices


class Qwen3_8SparseAttention(nnx.Module):
  """Qwen Sparse Attention (QSA) with RMSNorm, gated output, and micro-block indexer."""

  def __init__(
      self,
      emb_dim: int = 2560,
      num_query_heads: int = 24,
      num_kv_heads: int = 2,
      head_dim: int = 256,
      partial_rotary_factor: float = 0.25,
      rope_theta: float = 10000000.0,
      mrope_section: Sequence[int] = (11, 11, 10),
      index_n_heads: int = 4,
      index_kv_heads: int = 1,
      index_head_dim: int = 128,
      token_budget: int = 2048,
      compress_ratio: int = 4,
      eps: float = 1e-6,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      *,
      indexer_mask_mode: str = "gather",
      attention_kernel: str = "dense",
      sa_block_q: int = 512,
      sa_block_kv: int = 512,
      pallas_bkv: int = 0,
      pallas_bkv_dkv: int = 0,
      approx_topk: bool = False,
      approx_topk_recall: float = 0.87,
      rngs: nnx.Rngs,
  ):
    self.sharding = sharding or DefaultSharding()
    if num_query_heads % num_kv_heads != 0:
      raise ValueError(f"num_query_heads ({num_query_heads}) must be divisible by num_kv_heads ({num_kv_heads}).")
    if attention_kernel not in ("dense", "flash", "pallas"):
      raise ValueError(f"Expected attention_kernel in ('dense', 'flash', 'pallas'), got {attention_kernel!r}.")
    self.head_dim, self.num_query_heads, self.num_kv_heads = head_dim, num_query_heads, num_kv_heads
    self.attention_kernel = attention_kernel
    self.sa_block_q = int(sa_block_q)
    self.sa_block_kv = int(sa_block_kv)
    self.pallas_bkv = max(0, int(pallas_bkv))
    self.pallas_bkv_dkv = max(0, int(pallas_bkv_dkv))

    # Projection features are head-major (`q_proj` packs each head's query and gate together), so a contiguous split
    # of the flattened feature dimension is a split over heads.
    kw = {"dtype": dtype, "param_dtype": weight_dtype, "rngs": rngs}
    self.q_proj = _linear(emb_dim, num_query_heads * head_dim * 2, sharding, "q_proj", ("embed", "heads"), **kw)
    self.k_proj = _linear(emb_dim, num_kv_heads * head_dim, sharding, "k_proj", ("embed", "kv_heads"), **kw)
    self.v_proj = _linear(emb_dim, num_kv_heads * head_dim, sharding, "v_proj", ("embed", "kv_heads"), **kw)
    self.o_proj = _linear(num_query_heads * head_dim, emb_dim, sharding, "o_proj", ("heads", "embed"), **kw)

    self.q_norm = Qwen3_8RMSNorm(head_dim, eps=eps, sharding=sharding, rngs=rngs)
    self.k_norm = Qwen3_8RMSNorm(head_dim, eps=eps, sharding=sharding, rngs=rngs)

    self.rotary_emb = Qwen3_8RotaryEmbedding(head_dim, partial_rotary_factor, rope_theta, mrope_section)
    self.indexer = Qwen3_8QSAIndexer(
        emb_dim,
        index_n_heads,
        index_kv_heads,
        index_head_dim,
        token_budget,
        compress_ratio,
        eps,
        dtype,
        weight_dtype,
        sharding=self.sharding,
        mask_mode=indexer_mask_mode,
        approx_topk=approx_topk,
        approx_topk_recall=approx_topk_recall,
        rngs=rngs,
    )

  def _flash_attention(
      self,
      query_states: jax.Array,
      key_states: jax.Array,
      value_states: jax.Array,
      *,
      attention_mask: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
  ) -> jax.Array:
    """Runs causal Tokamax Splash Attention when seq_len <= token_budget."""
    b, s, _, _ = query_states.shape
    block_size = 128
    pad_len = (block_size - s % block_size) % block_size
    padded_s = s + pad_len

    q = jnp.swapaxes(query_states, 1, 2)
    q = (q * (1.0 / jnp.sqrt(float(self.head_dim)))).astype(q.dtype)
    k = jnp.swapaxes(key_states, 1, 2)
    v = jnp.swapaxes(value_states, 1, 2)
    if pad_len > 0:
      pad_cfg = ((0, 0), (0, 0), (0, pad_len), (0, 0))
      q, k, v = jnp.pad(q, pad_cfg), jnp.pad(k, pad_cfg), jnp.pad(v, pad_cfg)

    seg_q: jax.Array | None = None
    seg_kv: jax.Array | None = None
    if segment_ids is not None or attention_mask is not None or pad_len > 0:
      seg = jnp.ones((b, s), dtype=jnp.int32) if segment_ids is None else segment_ids.astype(jnp.int32)
      if attention_mask is not None:
        seg = jnp.where(attention_mask != 0, seg, 0)
      seg_q = jnp.where(seg == 0, -2, seg)
      seg_kv = jnp.where(seg == 0, -1, seg)
      if pad_len > 0:
        seg_q = jnp.pad(seg_q, ((0, 0), (0, pad_len)), constant_values=-2)
        seg_kv = jnp.pad(seg_kv, ((0, 0), (0, pad_len)), constant_values=-1)

    tokamax_splash_kernel, tokamax_splash_mask = m3_kernels.splash_modules()
    mesh = jax.sharding.get_abstract_mesh()
    ctx = resolve_auto_mesh_context(self.sharding, probe=q)
    use_shmap = ctx.active
    shmap_mesh = ctx.shmap_mesh

    # Queries stay on the sequence shard that holds them; keys and values are gathered along the sequence, which a
    # causal query needs anyway. The kernel's block tables are split the same way as the queries.
    length_axes = get_length_mesh_axes(self.sharding) if use_shmap else ()
    q_shards = math.prod(mesh.shape[ax] for ax in length_axes) if length_axes else 1
    # `CausalMask(..., shard_count=q_shards)` requires `padded_s % (q_shards * q_shards) == 0`.
    if padded_s % (q_shards * block_size) != 0 or padded_s % (q_shards * q_shards) != 0:
      length_axes, q_shards = (), 1
    sa_block_q = m3_kernels.largest_splash_block(padded_s // q_shards, self.sa_block_q)
    sa_block_kv = m3_kernels.largest_splash_block(padded_s, self.sa_block_kv)
    sa_kwargs: dict[str, Any] = {
        "block_q": sa_block_q,
        "block_kv": sa_block_kv,
        "block_kv_compute": sa_block_kv,
        "block_q_dkv": sa_block_q,
        "block_kv_dkv": sa_block_kv,
        "block_kv_dkv_compute": sa_block_kv,
        "block_q_dq": sa_block_q,
        "block_kv_dq": sa_block_kv,
        "use_fused_bwd_kernel": True,
        "fuse_reciprocal": True,
        "use_base2_exp": True,
        "residual_checkpoint_name": "context",
        "interpret": not m3_kernels.is_tpu_mesh(mesh),
    }
    if dataclasses.is_dataclass(tokamax_splash_kernel.SplashConfig):
      supported = {f.name for f in dataclasses.fields(tokamax_splash_kernel.SplashConfig)}
      sa_kwargs = {k: v for k, v in sa_kwargs.items() if k in supported}
    sa_config = tokamax_splash_kernel.SplashConfig(**sa_kwargs)
    m3_kernels.log_kernel_dispatch(
        f"qsa_splash_q{sa_block_q}_kv{sa_block_kv}_shards{q_shards}",
        f"QSA Splash Attention(upstream={m3_kernels.splash_is_upstream()}, "
        f"block_q={sa_block_q}, block_kv={sa_block_kv}, q_shards={q_shards}, padded_s={padded_s})",
    )
    causal_mask = tokamax_splash_mask.CausalMask(shape=(padded_s, padded_s), shard_count=q_shards)

    def _run_batch(
        q_b: jax.Array,
        k_b: jax.Array,
        v_b: jax.Array,
        sq_b: jax.Array | None,
        skv_b: jax.Array | None,
        kernel: Any = None,
    ) -> jax.Array:
      if kernel is None:
        kernel = tokamax_splash_kernel.make_splash_mha_single_device(causal_mask, config=sa_config)
      if sq_b is None:
        return jax.vmap(kernel)(q_b, k_b, v_b)
      return jax.vmap(
          lambda q_i, k_i, v_i, sq_i, skv_i: kernel(
              q_i, k_i, v_i, segment_ids=tokamax_splash_kernel.SegmentIds(q=sq_i, kv=skv_i)
          )
      )(q_b, k_b, v_b, sq_b, skv_b)

    if use_shmap:
      batch_axes = get_batch_mesh_axes(self.sharding)
      batch_shards = math.prod(mesh.shape[ax] for ax in batch_axes) if batch_axes else 1
      batch_entry = batch_axes if batch_axes and b % batch_shards == 0 else None
      head_axes = get_heads_mesh_axes(self.sharding)
      head_shards = math.prod(mesh.shape[ax] for ax in head_axes) if head_axes else 1
      head_entry = None
      if head_axes and q.shape[1] % head_shards == 0:
        if k.shape[1] % head_shards == 0:
          head_entry = head_axes
        elif head_shards % k.shape[1] == 0:
          rep = head_shards // k.shape[1]
          k, v = jnp.repeat(k, rep, axis=1), jnp.repeat(v, rep, axis=1)
          head_entry = head_axes
      if length_axes:
        q_spec = jax.sharding.PartitionSpec(batch_entry, head_entry, length_axes, None)
        kv_spec = jax.sharding.PartitionSpec(batch_entry, head_entry, None, None)
        seg_q_spec = jax.sharding.PartitionSpec(batch_entry, length_axes) if seg_q is not None else None
        seg_kv_spec = jax.sharding.PartitionSpec(batch_entry, None) if seg_q is not None else None
        kernel = tokamax_splash_kernel.make_splash_mha(mask=causal_mask, config=sa_config, q_seq_shards=q_shards)
        kernel_spec = kernel.manual_sharding_spec(
            jax.sharding.NamedSharding(shmap_mesh, jax.sharding.PartitionSpec(length_axes))
        )
        out = jax.shard_map(
            _run_batch,
            mesh=shmap_mesh,
            in_specs=(q_spec, kv_spec, kv_spec, seg_q_spec, seg_kv_spec, kernel_spec),
            out_specs=q_spec,
            check_vma=False,
        )(q, k, v, seg_q, seg_kv, kernel)
      else:
        qkv_spec = jax.sharding.PartitionSpec(batch_entry, head_entry, None, None)
        seg_spec = jax.sharding.PartitionSpec(batch_entry, None) if seg_q is not None else None
        out = jax.shard_map(
            _run_batch,
            mesh=shmap_mesh,
            in_specs=(qkv_spec, qkv_spec, qkv_spec, seg_spec, seg_spec),
            out_specs=qkv_spec,
            check_vma=False,
        )(q, k, v, seg_q, seg_kv)
    else:
      out = _run_batch(q, k, v, seg_q, seg_kv)

    out = jnp.swapaxes(out[:, :, :s, :], 1, 2)
    return out.reshape(b, s, self.num_query_heads * self.head_dim)

  def flash_block_sparse_attention(
      self,
      query_states: jax.Array,
      key_states: jax.Array,
      value_states: jax.Array,
      selected_block_indices: jax.Array,
      *,
      attention_mask: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
      doc_start: jax.Array | None = None,
      block_q: int | None = None,
      block_kv: int | None = None,
      sharding: Sharding | None = None,
      kv_sharded_on_length: bool = False,
  ) -> jax.Array:
    """Runs tiled online-softmax FlashAttention with a packed 32-bit block bitmap and LSE custom_vjp."""
    return _qsa_bsa.flash_block_sparse_attention(
        query_states,
        key_states,
        value_states,
        selected_block_indices,
        compress_ratio=self.indexer.compress_ratio,
        attention_mask=attention_mask,
        segment_ids=segment_ids,
        doc_start=doc_start,
        block_q=block_q,
        block_kv=block_kv,
        sharding=sharding or getattr(self, "sharding", None),
        kv_sharded_on_length=kv_sharded_on_length,
        attention_kernel=self.attention_kernel,
        pallas_bkv=int(getattr(self, "pallas_bkv", 0) or 0),
        pallas_bkv_dkv=int(getattr(self, "pallas_bkv_dkv", 0) or 0),
    )

  def __call__(
      self,
      hidden_states: jax.Array,
      position_ids: jax.Array | None = None,
      attention_mask: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
      return_selected_blocks: bool = False,
      *,
      position_embeddings: tuple[jax.Array, jax.Array] | None = None,
  ) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Forward pass computing sparse attention with document boundary support.

    Args:
      hidden_states: Input tensor of shape (batch, seq_len, emb_dim).
      position_ids: Optional (B, S) or (3, B, S) (T/H/W rows for interleaved mRoPE).
      attention_mask: Optional (B, S) mask; 0/False = padding, non-zero/True = active (NOT a PyTorch additive mask).
      segment_ids: Optional (B, S) 1-indexed document IDs (0 = padding); when both are given, padding from
        attention_mask is folded into segment_ids.
      return_selected_blocks: Whether to return selected block indices.
      position_embeddings: Optional precomputed `(cos, sin)` tables hoisted outside decoder scan.

    Returns:
      Attention output tensor, or tuple of (output, selected_block_indices) if return_selected_blocks is True.
    """
    b, s, _ = hidden_states.shape
    if position_embeddings is not None:
      cos, sin = position_embeddings
      if cos.dtype != hidden_states.dtype:
        cos = cos.astype(hidden_states.dtype)
      if sin.dtype != hidden_states.dtype:
        sin = sin.astype(hidden_states.dtype)
    else:
      if position_ids is None:
        position_ids = jnp.broadcast_to(jnp.arange(s)[None, :], (b, s))
      cos, sin = self.rotary_emb(hidden_states, position_ids)
    is_flash_family = self.attention_kernel in ("flash", "pallas")
    shared_doc_start: jax.Array | None = None
    if is_flash_family and (segment_ids is not None or attention_mask is not None):
      if s > self.indexer.token_budget or return_selected_blocks:
        seg_for_doc = jnp.ones((b, s), dtype=jnp.int32) if segment_ids is None else segment_ids.astype(jnp.int32)
        if attention_mask is not None:
          seg_for_doc = jnp.where(attention_mask != 0, seg_for_doc, 0)
        ctx_ds = resolve_auto_mesh_context(self.sharding, require_length_axes=True)
        seg_for_doc = ctx_ds.constrain(seg_for_doc, jax.sharding.PartitionSpec(ctx_ds.batch_spec(b), None))
        shared_doc_start = _compute_qsa_doc_start(seg_for_doc)

    if is_flash_family and s <= self.indexer.token_budget and not return_selected_blocks:
      selected_token_mask, selected_block_indices = None, jnp.zeros((b, s, self.indexer.block_topk), dtype=jnp.int32)
    else:
      selected_token_mask, selected_block_indices = self.indexer(
          hidden_states,
          (cos, sin),
          attention_mask=attention_mask,
          segment_ids=segment_ids,
          return_token_mask=(not is_flash_family),
          doc_start=shared_doc_start,
      )

    q_raw = self.q_proj(hidden_states)
    k_raw = self.k_proj(hidden_states)
    v_raw = self.v_proj(hidden_states)
    q_and_gate = checkpoint_name(q_raw, "query_proj").reshape(b, s, self.num_query_heads, 2 * self.head_dim)
    query_states = self.q_norm(q_and_gate[..., : self.head_dim])
    gate = q_and_gate[..., self.head_dim :].reshape(b, s, self.num_query_heads * self.head_dim)
    key_states = self.k_norm(checkpoint_name(k_raw, "key_proj").reshape(b, s, self.num_kv_heads, self.head_dim))
    value_states = checkpoint_name(v_raw, "value_proj").reshape(b, s, self.num_kv_heads, self.head_dim)

    res = apply_rotary_pos_emb(query_states, key_states, cos=cos, sin=sin, unsqueeze_dim=2)
    assert isinstance(res, tuple)
    query_states, key_states = res

    if is_flash_family:
      if s <= self.indexer.token_budget:
        attn_output = self._flash_attention(
            query_states, key_states, value_states, attention_mask=attention_mask, segment_ids=segment_ids
        )
        attn_output = checkpoint_name(attn_output, "context")
      else:
        # `flash_block_sparse_attention` already checkpoints `(out, lse)` under `"context"` inside `_fwd`;
        # omitting a second outer `"context"` tag here avoids stacking two copies of `[B, S, H * D]`.
        attn_output = self.flash_block_sparse_attention(
            query_states,
            key_states,
            value_states,
            selected_block_indices,
            attention_mask=attention_mask,
            segment_ids=segment_ids,
            doc_start=shared_doc_start,
            sharding=self.sharding,
            kv_sharded_on_length=True,
        )
    else:
      assert selected_token_mask is not None
      if (rep := self.num_query_heads // self.num_kv_heads) > 1:
        key_states, value_states = jnp.repeat(key_states, rep, axis=2), jnp.repeat(value_states, rep, axis=2)

      attn_weights = jnp.einsum("bqhd,bkhd->bhqk", query_states, key_states) * (1.0 / jnp.sqrt(float(self.head_dim)))
      min_val = jnp.finfo(jnp.float32).min
      attn_weights = jnp.where(selected_token_mask, attn_weights, min_val)

      probs = jax.nn.softmax(attn_weights.astype(jnp.float32), axis=-1).astype(value_states.dtype)
      attn_output = jnp.einsum("bhqk,bkhd->bqhd", probs, value_states).reshape(b, s, self.num_query_heads * self.head_dim)
      attn_output = checkpoint_name(attn_output, "context")
    attn_output = (attn_output * jax.nn.sigmoid(gate.astype(jnp.float32))).astype(attn_output.dtype)

    out = checkpoint_name(self.o_proj(attn_output), "out_proj")
    return (out, selected_block_indices) if return_selected_blocks else out


# =================================================================================================
# Sparse MoE block (routed experts, top-k router, gated shared expert)
# =================================================================================================


# pylint: disable=no-name-in-module


class Qwen3_8MLP(nnx.Module):
  """SwiGLU MLP used as shared expert in Qwen3.8-Flash-Next MoE."""

  def __init__(
      self,
      emb_dim: int = 2560,
      intermediate_dim: int = 640,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      *,
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    kw = {"dtype": dtype, "param_dtype": weight_dtype, "rngs": rngs}
    self.gate_proj = _linear(emb_dim, intermediate_dim, sharding, "gate_proj", ("embed", "mlp"), **kw)
    self.up_proj = _linear(emb_dim, intermediate_dim, sharding, "up_proj", ("embed", "mlp"), **kw)
    self.down_proj = _linear(intermediate_dim, emb_dim, sharding, "down_proj", ("mlp", "embed"), **kw)

  def __call__(self, x: jax.Array) -> jax.Array:
    """Forward pass computing down_proj(silu(gate_proj(x)) * up_proj(x))."""
    gate_raw = self.gate_proj(x)
    up_raw = self.up_proj(x)
    gate = jax.nn.silu(checkpoint_name(gate_raw, "mlpwi_0"))
    up = checkpoint_name(up_raw, "mlpwi_1")
    return checkpoint_name(self.down_proj(gate * up), "mlpwo")


class Qwen3_8Experts(nnx.Module):
  """Collection of routed expert weights stored as 4D/3D tensors.

  Weight Layout Contract (for CL 9 checkpoint conversion):
    - gate_up_proj: (num_experts, emb_dim, 2, moe_mlp_dim) -> (E, H, 2, I), 0=gate, 1=up.
      HuggingFace stores gate_up_proj as (E, 2I, H); transpose last two axes and reshape to (E, H, 2, I).
    - down_proj: (num_experts, moe_mlp_dim, emb_dim) -> (E, I, H).
      HuggingFace stores down_proj as (E, H, I); transpose last two axes.
  """

  def __init__(
      self,
      num_experts: int = 512,
      emb_dim: int = 2560,
      moe_mlp_dim: int = 640,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      *,
      executor: m3_moe.MoEExecutor | None = None,
      rngs: nnx.Rngs,
  ):
    self.num_experts = num_experts
    self.emb_dim = emb_dim
    self.moe_mlp_dim = moe_mlp_dim
    self.dtype = dtype
    sharding_obj = sharding or DefaultSharding()
    self.sharding = sharding_obj

    use_meta = not jax.sharding.get_abstract_mesh().empty
    if executor is not None:
      self.executor = executor
    elif sharding is not None or use_meta:
      tok_spec = sharding_obj("moe_tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION)
      wi_spec = sharding_obj("wi_0", ("experts", "expert_embed", "expert_mlp"), m3_moe.TensorType.WEIGHT)
      self.executor = m3_moe.MoEExecutor(
          kind="gmm_v2",
          batch=tok_spec[0],
          length=tok_spec[1],
          experts=wi_spec[0],
          expert_embed=wi_spec[1],
          mlp=wi_spec[2],
      )
    else:
      self.executor = m3_moe.RAGGED_DOT

    gu_shape = (num_experts, emb_dim, 2, moe_mlp_dim)
    dn_shape = (num_experts, moe_mlp_dim, emb_dim)
    self.gate_up_proj = nnx.Param(
        nnx.initializers.lecun_normal(in_axis=1, out_axis=3, batch_axis=(0, 2))(rngs.params(), gu_shape, weight_dtype),
        **param_metadata(sharding_obj, "gate_up_proj", ("experts", "expert_embed", None, "expert_mlp")),
    )
    self.down_proj = nnx.Param(
        nnx.initializers.lecun_normal(in_axis=1, out_axis=2, batch_axis=(0,))(rngs.params(), dn_shape, weight_dtype),
        **param_metadata(sharding_obj, "down_proj", ("experts", "expert_mlp", "expert_embed")),
    )

  def __call__(
      self,
      hidden_states: jax.Array,
      top_k_index: jax.Array,
      top_k_weights: jax.Array,
  ) -> jax.Array:
    """Dispatches tokens through shared `MoEExecutor` (`ragged_all_to_all` EP + grouped matmul)."""
    orig_dtype = hidden_states.dtype
    orig_shape = hidden_states.shape
    if hidden_states.ndim == 2:
      x_3d = hidden_states[:, None, :].astype(self.dtype)
      w_3d = top_k_weights[:, None, :].astype(self.dtype)
      idx_3d = top_k_index[:, None, :]
    elif hidden_states.ndim == 3:
      x_3d = hidden_states.astype(self.dtype)
      w_3d = top_k_weights.astype(self.dtype)
      idx_3d = top_k_index
    else:
      raise ValueError(f"Expected 2D or 3D hidden_states; got {hidden_states.shape}.")

    w_gate_up = jnp.asarray(self.gate_up_proj[...], dtype=self.dtype)
    w_down = jnp.asarray(self.down_proj[...], dtype=self.dtype)

    def _run_with_mesh(active_mesh: Any) -> jax.Array:
      exec_cfg = self.executor
      x_in, w_in, idx_in = x_3d, w_3d, idx_3d
      reshaped_to_tokens = False
      if exec_cfg.kind in m3_moe.SHARDED_EXECUTOR_KINDS:
        batch_ax = m3_kernels.resolve_mesh_axes(active_mesh, exec_cfg.batch)
        batch_shards = m3_kernels.mesh_axis_size(active_mesh, batch_ax)
        exp_axes_resolved = m3_kernels.resolve_mesh_axes(active_mesh, exec_cfg.experts)
        exp_axis_names = m3_kernels.mesh_axis_names(exp_axes_resolved)
        if len(m3_kernels.mesh_axis_names(exec_cfg.experts)) > 1:
          exp_axis_names = tuple(ax for ax in exp_axis_names if ax not in m3_moe.COMPOUND_FSDP_AXES)
        ep_size = m3_kernels.mesh_axis_size(active_mesh, exp_axis_names or None)
        length_ax = m3_kernels.resolve_mesh_axes(active_mesh, exec_cfg.length)
        if x_in.shape[1] % m3_kernels.mesh_axis_size(active_mesh, length_ax) != 0:
          exec_cfg = dataclasses.replace(exec_cfg, length=None)
        if x_in.shape[0] % batch_shards != 0:
          total_tokens = x_in.shape[0] * x_in.shape[1]
          if total_tokens % batch_shards == 0:
            x_in = x_in.reshape(total_tokens, 1, x_in.shape[2])
            w_in = w_in.reshape(total_tokens, 1, w_in.shape[2])
            idx_in = idx_in.reshape(total_tokens, 1, idx_in.shape[2])
            exec_cfg = dataclasses.replace(exec_cfg, length=None)
            reshaped_to_tokens = True
          elif ep_size == 1:
            exec_cfg = dataclasses.replace(exec_cfg, batch=None)
      y = exec_cfg.fused(x_in, w_in, idx_in, w_gate_up, w_down)
      if reshaped_to_tokens:
        y = y.reshape(x_3d.shape)
      return y

    amb_mesh = jax.sharding.get_abstract_mesh()
    if amb_mesh.empty:
      fallback_exec = (
          dataclasses.replace(self.executor, kind="ragged_dot")
          if self.executor.kind in m3_moe.SHARDED_EXECUTOR_KINDS
          else self.executor
      )
      out_3d = fallback_exec.fused(x_3d, w_3d, idx_3d, w_gate_up, w_down)
    else:
      out_3d = _run_with_mesh(amb_mesh)

    return out_3d.reshape(orig_shape).astype(orig_dtype)

  def reference_forward(
      self,
      hidden_states: jax.Array,
      top_k_index: jax.Array,
      top_k_weights: jax.Array,
  ) -> jax.Array:
    """Per-token weight gather reference forward used in parity tests."""
    orig_shape = hidden_states.shape
    if hidden_states.ndim == 3:
      hidden_states = hidden_states.reshape(-1, orig_shape[-1])
      top_k_index = top_k_index.reshape(-1, top_k_index.shape[-1])
      top_k_weights = top_k_weights.reshape(-1, top_k_weights.shape[-1])

    w_gate_up = jnp.asarray(self.gate_up_proj[...], dtype=self.dtype)[top_k_index]
    gate = jnp.einsum("td,tkdm->tkm", hidden_states.astype(self.dtype), w_gate_up[:, :, :, 0, :])
    up = jnp.einsum("td,tkdm->tkm", hidden_states.astype(self.dtype), w_gate_up[:, :, :, 1, :])
    act = jax.nn.silu(gate) * up
    w_down = jnp.asarray(self.down_proj[...], dtype=self.dtype)[top_k_index]
    expert_out = jnp.einsum("tkm,tkmd->tkd", act, w_down)
    out = jnp.einsum("tkd,tk->td", expert_out, top_k_weights.astype(expert_out.dtype))
    out = out.astype(hidden_states.dtype)

    if len(orig_shape) == 3:
      out = out.reshape(orig_shape)
    return out


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _attach_topk_grad(
    probs: jax.Array,
    v_sg: jax.Array,
    ids: jax.Array,
    num_experts: int,
    k: int,
    probs_dtype: Any,
) -> jax.Array:
  """Identity on `v_sg` whose VJP scatters cotangents back to `probs` via dense compare-select."""
  del probs, ids, num_experts, k, probs_dtype
  return v_sg


def _attach_topk_grad_fwd(
    probs: jax.Array,
    v_sg: jax.Array,
    ids: jax.Array,
    num_experts: int,
    k: int,
    probs_dtype: Any,
) -> tuple[jax.Array, jax.Array]:
  del probs, num_experts, k, probs_dtype
  return v_sg, ids


def _attach_topk_grad_bwd(
    num_experts: int,
    k: int,
    probs_dtype: Any,
    ids: jax.Array,
    g_w: jax.Array,
) -> tuple[jax.Array, None, None]:
  """Scatters top-k routing cotangents back onto dense `[..., num_experts]` probabilities."""
  g_w = g_w.astype(probs_dtype)
  iota_e = jax.lax.broadcasted_iota(ids.dtype, (1,) * (ids.ndim - 1) + (num_experts,), ids.ndim - 1)
  zero = jnp.zeros((), dtype=probs_dtype)
  # Initialize from slot 0 so `acc` inherits `ids`/`g_w`'s exact sharding under `ShardMode.EXPLICIT`.
  acc = jnp.where(iota_e == ids[..., 0:1], g_w[..., 0:1], zero)
  for j in range(1, k):
    acc = acc + jnp.where(iota_e == ids[..., j : j + 1], g_w[..., j : j + 1], zero)
  return acc, None, None


_attach_topk_grad.defvjp(_attach_topk_grad_fwd, _attach_topk_grad_bwd)


def _top_k_dense_vjp(probs: jax.Array, k: int) -> tuple[jax.Array, jax.Array]:
  """`jax.lax.top_k(probs, k)` with a dense compare-select-accumulate VJP avoiding TPU scatter-add."""
  if k <= 0:
    raise ValueError(f"Expected k > 0 for top-k routing, got {k}.")
  num_experts = probs.shape[-1]
  raw_vals, raw_ids = jax.lax.top_k(jax.lax.stop_gradient(probs), k)
  raw_vals = checkpoint_name(raw_vals, "moe_routing")
  topk_ids = checkpoint_name(raw_ids.astype(jnp.int32), "moe_routing")
  return _attach_topk_grad(probs, raw_vals, topk_ids, num_experts, k, probs.dtype), topk_ids


def _compute_compact_router_aux_stats(
    router_probs: jax.Array,
    router_indices: jax.Array,
    mask: jax.Array | None = None,
) -> dict[str, jax.Array]:
  """Reduces per-layer router tensors into `[E]` load-balancing sums without 4D `one_hot`."""
  probs = router_probs.astype(jnp.float32)
  ids_sg = jax.lax.stop_gradient(router_indices)
  num_experts = probs.shape[-1]
  top_k = ids_sg.shape[-1]
  reduce_axes = tuple(range(probs.ndim - 1))
  iota_e = jax.lax.broadcasted_iota(ids_sg.dtype, (1,) * (ids_sg.ndim - 1) + (num_experts,), ids_sg.ndim - 1)
  if mask is not None:
    m = jax.lax.stop_gradient((mask != 0).astype(jnp.float32))
    m_exp = jnp.expand_dims(m, -1)
    prob_sum = jnp.sum(probs * m_exp, axis=reduce_axes)
    total_rows = jnp.sum(m).astype(jnp.float32)
    weight = m_exp
  else:
    prob_sum = jnp.sum(probs, axis=reduce_axes)
    total_rows = jnp.array(float(probs.size // num_experts), dtype=jnp.float32)
    weight = None
  indicator = (ids_sg[..., 0:1] == iota_e).astype(jnp.float32)
  for j in range(1, top_k):
    indicator = indicator + (ids_sg[..., j : j + 1] == iota_e).astype(jnp.float32)
  if weight is not None:
    indicator = indicator * weight
  counts = jnp.sum(indicator, axis=reduce_axes)
  return {
      "tokens_per_expert_sum": jax.lax.stop_gradient(counts),
      "router_prob_sum": prob_sum,
      "total_rows": jax.lax.stop_gradient(total_rows),
  }


class Qwen3_8TopKRouter(nnx.Module):
  """Top-k router computing routing weights, expert indices, and full probabilities."""

  def __init__(
      self,
      emb_dim: int = 2560,
      num_experts: int = 512,
      num_experts_per_tok: int = 10,
      norm_topk_prob: bool = True,
      routed_scaling_factor: float = 1.0,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      *,
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    self.num_experts = num_experts
    self.num_experts_per_tok = num_experts_per_tok
    self.norm_topk_prob = norm_topk_prob
    self.routed_scaling_factor = routed_scaling_factor
    self.dtype = dtype
    # The expert dimension stays replicated: `embed` and `experts` both land on the `expert` mesh axis.
    self.linear = _linear(
        emb_dim,
        num_experts,
        sharding,
        "router",
        ("embed", None),
        align_fp8_embed=_ALIGN_ROUTER_EMBED_32.get(),
        dtype=dtype,
        param_dtype=weight_dtype,
        rngs=rngs,
    )

  def __call__(self, hidden_states: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Computes routing weights, selected experts, and full float32 router probabilities."""
    router_logits = self.linear(hidden_states)
    router_probs = jax.nn.softmax(router_logits.astype(jnp.float32), axis=-1)
    router_top_value, router_indices = _top_k_dense_vjp(router_probs, self.num_experts_per_tok)
    if self.norm_topk_prob:
      router_top_value = router_top_value / jnp.sum(router_top_value, axis=-1, keepdims=True)
    routing_weights = checkpoint_name(
        (router_top_value * self.routed_scaling_factor).astype(router_logits.dtype),
        "moe_routing",
    )
    return routing_weights, router_indices, router_probs


class Qwen3_8SparseMoeBlock(nnx.Module):
  """Sparse MoE block with routed experts and gated shared expert."""

  def __init__(
      self,
      emb_dim: int = 2560,
      moe_mlp_dim: int = 640,
      num_experts: int = 512,
      num_experts_per_tok: int = 10,
      norm_topk_prob: bool = True,
      routed_scaling_factor: float = 1.0,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      *,
      shared_expert_intermediate_size: int,
      executor: m3_moe.MoEExecutor | None = None,
      rngs: nnx.Rngs,
  ):
    if shared_expert_intermediate_size <= 0:
      raise ValueError(f"shared_expert_intermediate_size must be > 0, got {shared_expert_intermediate_size}.")
    self.emb_dim = emb_dim
    self.moe_mlp_dim = moe_mlp_dim
    self.shared_expert_intermediate_size = shared_expert_intermediate_size
    self.num_experts = num_experts
    self.num_experts_per_tok = num_experts_per_tok
    self.norm_topk_prob = norm_topk_prob
    self.routed_scaling_factor = routed_scaling_factor
    self.dtype = dtype

    self.gate = Qwen3_8TopKRouter(
        emb_dim=emb_dim,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        dtype=dtype,
        weight_dtype=weight_dtype,
        sharding=sharding,
        rngs=rngs,
    )
    self.experts = Qwen3_8Experts(
        num_experts=num_experts,
        emb_dim=emb_dim,
        moe_mlp_dim=moe_mlp_dim,
        dtype=dtype,
        weight_dtype=weight_dtype,
        sharding=sharding,
        executor=executor,
        rngs=rngs,
    )
    self.shared_expert = Qwen3_8MLP(
        emb_dim=emb_dim,
        intermediate_dim=shared_expert_intermediate_size,
        dtype=dtype,
        weight_dtype=weight_dtype,
        sharding=sharding,
        rngs=rngs,
    )
    kw = {"dtype": dtype, "param_dtype": weight_dtype, "rngs": rngs}
    self.shared_expert_gate = _linear(
        emb_dim, 1, sharding, "shared_expert_gate", ("embed", None), align_fp8_embed=_ALIGN_ROUTER_EMBED_32.get(), **kw
    )

  def __call__(
      self,
      hidden_states: jax.Array,
      return_router_topk: bool = False,
  ) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Forward pass through routed experts and gated shared expert."""
    orig_shape = hidden_states.shape
    states_3d = hidden_states[:, None, :] if hidden_states.ndim == 2 else hidden_states

    routing_weights, router_indices, router_probs = self.gate(states_3d)
    routed_out = self.experts(states_3d, router_indices, routing_weights)
    shared_out = self.shared_expert(states_3d)
    shared_gate = jax.nn.sigmoid(self.shared_expert_gate(states_3d).astype(jnp.float32)).astype(shared_out.dtype)

    combined = (routed_out + shared_gate * shared_out).reshape(orig_shape)
    if return_router_topk:
      lead = orig_shape[:-1]
      return (
          combined,
          routing_weights.reshape(*lead, self.num_experts_per_tok),
          router_indices.reshape(*lead, self.num_experts_per_tok),
          router_probs.reshape(*lead, self.num_experts),
      )
    return combined


# =================================================================================================
# SplitMix64 n-gram hashing and per-layer embedding (PLE)
# =================================================================================================


# pylint: disable=no-name-in-module,too-many-positional-arguments

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
  """Exact 64-bit integer SplitMix64 mixing."""
  value = (value + _SPLITMIX_GAMMA) & _MASK64
  value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
  value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
  return (value ^ (value >> 31)) & _MASK64


splitmix64 = _splitmix64


def _is_prime(value: int) -> bool:
  """Returns True if value is prime."""
  if value < 2 or value % 2 == 0:
    return value == 2
  return all(value % d != 0 for d in range(3, math.isqrt(value) + 1, 2))


def _find_nth_prime_after(start: int, count: int) -> int:
  """Finds the count-th prime strictly greater than start."""
  prime = start
  for _ in range(count):
    prime += 1
    while not _is_prime(prime):
      prime += 1
  return prime


def compute_ple_buffers(
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    ngram_vocab_size_base: int = 20_000_000,
    make_ngram_vocab_size_divisible_by: int = 128,
    vocab_size: int = 248320,
    ple_layer_index: int = 0,
    seed: int = 1234,
) -> tuple[list[int], list[int], list[int], int]:
  """Computes non-trainable PLE buffer arrays (multipliers, moduli, offsets, padded_vocab_size)."""
  half_bound = max(1, (((1 << 63) - 1) // max(vocab_size, 1)) // 2)
  base_seed = seed + _PRIME_1 * ple_layer_index
  multipliers = [
      2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1 for i in range(ngram_size)
  ]
  ngram_heads = (ngram_size - 1) * heads_per_ngram
  moduli, table_offsets, tot = [], [], 0
  for h in range(ngram_heads):
    sz = _find_nth_prime_after(ngram_vocab_size_base - 1, ple_layer_index * ngram_heads + h + 1)
    moduli.append(sz)
    table_offsets.append(tot)
    tot += sz
  padded_vocab_size = math.ceil(tot / make_ngram_vocab_size_divisible_by) * make_ngram_vocab_size_divisible_by
  return multipliers, moduli, table_offsets, padded_vocab_size


def _shift_right_ignore_eos(token_history: jax.Array, shift: int, eos_token_id: int) -> jax.Array:
  """Shifts tokens right by shift positions, resetting context on EOS."""
  if shift == 0:
    return token_history
  b, s = token_history.shape
  pos = jnp.arange(s, dtype=jnp.int32)
  eos_pos = jnp.where(token_history == eos_token_id, pos[None, :], -1)
  prev_eos = jnp.concatenate([jnp.full((b, 1), -1, dtype=jnp.int32), jax.lax.cummax(eos_pos, axis=1)[:, :-1]], axis=1)
  src = pos - shift
  shifted = jnp.take_along_axis(token_history, jnp.maximum(src, 0)[None, :], axis=1)
  valid = (pos[None, :] - (prev_eos + 1) >= shift) & (src[None, :] >= 0)
  return jnp.where(valid, shifted, jnp.full_like(shifted, eos_token_id))


def _mul_u64_bytes(tokens: jax.Array, mult_bytes: jax.Array) -> jax.Array:
  """Multiplies tokens by 8-byte multiplier in uint32 with carry propagation."""
  t, carry, out = tokens.astype(jnp.uint32), jnp.zeros_like(tokens, dtype=jnp.uint32), []
  for b in range(8):
    prod = t * mult_bytes[b] + carry
    out.append(prod & jnp.uint32(0xFF))
    carry = prod >> jnp.uint32(8)
  return jnp.stack(out, axis=-1)


def _is_host_resident_array(value: jax.Array, param: nnx.Variable | None = None) -> bool:
  """Returns True when `value` (or its `nnx.Variable` metadata) resides in host memory."""
  if isinstance(value, jax.core.Tracer):
    space = getattr(getattr(value, "aval", None), "memory_space", None)
    if space is not None:
      return space == jax.memory.Space.Host
  kind = getattr(getattr(value, "sharding", None), "memory_kind", None)
  if kind in ("pinned_host", "unpinned_host"):
    return True
  if param is not None:
    return param.get_metadata("memory_kind", default=None) in ("pinned_host", "unpinned_host")
  return False


def _is_plain_linear(module: Any) -> bool:
  """Returns True for an unquantized `nnx.Linear` (incl. `add_named_scopes` and skipped Qwix paths)."""
  cls = type(module)
  while "_m3_named_scope" in vars(cls):
    cls = cls.__bases__[0]
  if cls is not nnx.Linear:
    return False
  qwix_path = getattr(module, "qwix_path", None)
  if qwix_path is None:
    return True
  parts = qwix_path if isinstance(qwix_path, (tuple, list)) else str(qwix_path).split("/")
  return any(
      str(part) in Qwen3_8FlashNextModel._m3_quantization_skip_submodules for part in parts  # pylint: disable=protected-access
  )


def _is_plain_embed(module: Any) -> bool:
  """Returns True for a plain `nnx.Embed` (including `add_named_scopes` wrappers), excluding custom subclasses."""
  cls = type(module)
  while "_m3_named_scope" in vars(cls):
    cls = cls.__bases__[0]
  return cls is nnx.Embed


class Qwen3_8NGramEmbedding(nnx.Module):
  """Hashed n-gram embedding table with SplitMix64 multipliers."""

  def __init__(
      self,
      eos_token_id: int,
      vocab_size: int = 248320,
      ple_embed_dim: int = 2560,
      ngram_size: int = 3,
      heads_per_ngram: int = 8,
      ngram_vocab_size_base: int = 20_000_000,
      make_ngram_vocab_size_divisible_by: int = 128,
      seed: int = 1234,
      ple_layer_index: int = 0,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      *,
      use_index_routed_lookup: bool = True,
      index_routed_buffer_factor: float = 2.0,
      rngs: nnx.Rngs,
  ):
    super().__init__()
    self.sharding = sharding or DefaultSharding()
    self.ple_embed_dim = ple_embed_dim
    self.ngram_size = ngram_size
    self.heads_per_ngram = heads_per_ngram
    self.ngram_heads = (ngram_size - 1) * heads_per_ngram
    self.eos_token_id = eos_token_id
    self.use_index_routed_lookup = bool(use_index_routed_lookup)
    self.index_routed_buffer_factor = float(index_routed_buffer_factor)

    if ple_embed_dim % self.ngram_heads != 0:
      raise ValueError(f"ple_embed_dim ({ple_embed_dim}) not divisible by ngram_heads ({self.ngram_heads}).")
    head_dim_per_ngram = ple_embed_dim // self.ngram_heads

    (
        self.layer_multipliers,
        self.head_vocab_sizes,
        self.head_offsets,
        self.padded_vocab_size,
    ) = compute_ple_buffers(
        ngram_size,
        heads_per_ngram,
        ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by,
        vocab_size,
        ple_layer_index,
        seed,
    )

    if (
        max(self.head_vocab_sizes) > (1 << 28)
        or self.padded_vocab_size >= (1 << 31)
        or vocab_size > (1 << 24)
        or eos_token_id >= (1 << 24)
    ):
      raise ValueError(
          "PLE hashing uint32 bounds exceeded: head vocab must be <= 2**28, padded vocab < 2**31, "
          f"vocab_size/eos_token_id < 2**24; got max head {max(self.head_vocab_sizes)}, "
          f"padded {self.padded_vocab_size}, vocab_size {vocab_size}, eos_token_id {eos_token_id}."
      )

    self._mult_bytes_tuple = tuple(tuple((m >> (8 * b)) & 0xFF for b in range(8)) for m in self.layer_multipliers)

    # At full size the table is the largest single weight in the model, and its feature dimension is too small to
    # divide over a large mesh, so it is the rows that are sharded.
    table_shape = (self.padded_vocab_size, head_dim_per_ngram)
    self.ngram_embedding = nnx.Embed(
        *table_shape,
        dtype=dtype,
        param_dtype=weight_dtype,
        embedding_metadata=param_metadata(sharding or DefaultSharding(), "ngram_embedding", ("ngram_vocab", None)),
        rngs=rngs,
    )

  @property
  def head_vocab_sizes_arr(self) -> jax.Array:
    """Returns head vocabulary sizes as a uint32 JAX array."""
    return jnp.array(self.head_vocab_sizes, dtype=jnp.uint32)

  @property
  def head_offsets_arr(self) -> jax.Array:
    """Returns head vocabulary offsets as a uint32 JAX array."""
    return jnp.array(self.head_offsets, dtype=jnp.uint32)

  @property
  def mult_bytes(self) -> jax.Array:
    """Returns SplitMix64 multiplier bytes as a uint32 JAX array."""
    return jnp.array(self._mult_bytes_tuple, dtype=jnp.uint32)

  def compute_ngram_ids_with_context(self, input_ids: jax.Array, left_context: jax.Array) -> jax.Array:
    """Computes exact 64-bit n-gram hash IDs given `left_context` of shape `(B, ngram_size - 1)`."""
    b = input_ids.shape[0]
    mult_bytes = self.mult_bytes
    head_vocab_sizes_arr = self.head_vocab_sizes_arr
    head_offsets_arr = self.head_offsets_arr
    history = jnp.concatenate([left_context, input_ids], axis=-1)
    shifted_tokens = [_shift_right_ignore_eos(history, sh, self.eos_token_id) for sh in range(self.ngram_size)]
    shifted_bytes = [_mul_u64_bytes(shifted_tokens[p], mult_bytes[p]) for p in range(self.ngram_size)]

    blocks = []
    mixed = shifted_bytes[0]
    for ngram in range(2, self.ngram_size + 1):
      s_idx = (ngram - 2) * self.heads_per_ngram
      e_idx = s_idx + self.heads_per_ngram
      mixed = jnp.bitwise_xor(mixed, shifted_bytes[ngram - 1])  # Running XOR over the first `ngram` shifts.

      v = head_vocab_sizes_arr[s_idx:e_idx][None, None, :]
      rem = jnp.zeros((b, history.shape[1], v.shape[-1]), dtype=jnp.uint32)
      for b_idx in range(7, -1, -1):
        byte = mixed[:, :, b_idx : b_idx + 1]
        rem = (rem * jnp.uint32(16) + ((byte >> jnp.uint32(4)) & jnp.uint32(0xF))) % v
        rem = (rem * jnp.uint32(16) + (byte & jnp.uint32(0xF))) % v

      blocks.append((rem + head_offsets_arr[s_idx:e_idx][None, None, :]).astype(jnp.int32))

    return jnp.concatenate(blocks, axis=-1)[:, self.ngram_size - 1 :, :]

  def compute_ngram_ids(self, input_ids: jax.Array) -> jax.Array:
    """Computes exact 64-bit n-gram hash IDs for each token position."""
    context = jnp.full((input_ids.shape[0], self.ngram_size - 1), self.eos_token_id, dtype=input_ids.dtype)
    return self.compute_ngram_ids_with_context(input_ids, context)

  def _resolve_index_routed_axes(
      self,
      input_ids: jax.Array,
      mesh: Any,
      table: jax.Array,
  ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None:
    """Returns `(table_axes, batch_axes, length_axes)` when index-routed lookup is safe, else `None`."""
    if not self.use_index_routed_lookup or mesh.empty or mesh.size <= 1 or input_ids.ndim != 2:
      return None
    if not _is_plain_embed(self.ngram_embedding):
      return None
    if _is_host_resident_array(table, self.ngram_embedding.embedding):
      return None
    spec = self.sharding("ngram_embedding", ("ngram_vocab", None), TensorType.WEIGHT)
    table_axes = tuple(ax for ax in _mesh_axis_names(spec[0]) if mesh.shape.get(ax, 1) > 1)
    if not table_axes:
      return None
    meta_spec = self.ngram_embedding.embedding.get_metadata("out_sharding", default=None)
    if isinstance(meta_spec, jax.sharding.PartitionSpec) and meta_spec:
      meta_axes = set(_mesh_axis_names(meta_spec[0]))
      if not set(table_axes).issubset(meta_axes):
        return None
    table_shards = math.prod(int(mesh.shape[ax]) for ax in table_axes)
    if table_shards <= 1 or table.shape[0] % table_shards != 0:
      return None

    b, s = input_ids.shape
    batch_axes = get_batch_mesh_axes(self.sharding)
    if batch_axes and b % math.prod(int(mesh.shape[ax]) for ax in batch_axes) != 0:
      batch_axes = ()

    halo = self.ngram_size - 1
    length_axes = get_norm_length_mesh_axes(self.sharding)
    if length_axes:
      norm_shards = math.prod(int(mesh.shape[ax]) for ax in length_axes)
      if s % norm_shards != 0 or (norm_shards > 1 and s // norm_shards < halo):
        length_axes = get_length_mesh_axes(self.sharding)
        if length_axes:
          len_shards = math.prod(int(mesh.shape[ax]) for ax in length_axes)
          if s % len_shards != 0 or (len_shards > 1 and s // len_shards < halo):
            length_axes = ()

    if set(batch_axes) & set(length_axes):
      return None
    if not set(table_axes).issubset(set(batch_axes) | set(length_axes)):
      return None
    return table_axes, batch_axes, length_axes

  def __call__(self, input_ids: jax.Array) -> jax.Array:
    mesh = jax.sharding.get_abstract_mesh()
    if _is_plain_embed(self.ngram_embedding):
      table = self.ngram_embedding.embedding[...]
      routed = self._resolve_index_routed_axes(input_ids, mesh, table)
      if routed is not None:
        table_axes, batch_axes, length_axes = routed
        m3_kernels.log_kernel_dispatch(
            "qwen3_8_ple_lookup",
            f"Qwen3_8NGramEmbedding: using index_routed_ngram_embedding "
            f"(table_axes={table_axes}, batch_axes={batch_axes}, length_axes={length_axes}, "
            f"table_shape={tuple(table.shape)}, input_shape={tuple(input_ids.shape)}).",
        )
        out_dtype = self.ngram_embedding.dtype if self.ngram_embedding.dtype is not None else table.dtype
        embeds = m3_sharded_embedding.index_routed_ngram_embedding(
            table,
            input_ids,
            self.compute_ngram_ids_with_context,
            eos_token_id=self.eos_token_id,
            ngram_size=self.ngram_size,
            ple_embed_dim=self.ple_embed_dim,
            table_axes=table_axes,
            batch_axes=batch_axes,
            length_axes=length_axes,
            out_dtype=out_dtype,
            buffer_factor=self.index_routed_buffer_factor,
            mesh=mesh,
        )
        return shard_batch(embeds, self.sharding, "ngram_embeds")

    if self.use_index_routed_lookup and not mesh.empty and mesh.size > 1:
      m3_kernels.log_kernel_dispatch(
          "qwen3_8_ple_lookup_fallback",
          f"Qwen3_8NGramEmbedding: falling back to replicated lookup "
          f"(embed_type={type(self.ngram_embedding).__name__}, plain={_is_plain_embed(self.ngram_embedding)}, "
          f"input_shape={tuple(input_ids.shape)}).",
      )

    fallback_ids = (
        self.sharding.constrain(input_ids, "ngram_input_ids", (None,) * input_ids.ndim)
        if not mesh.empty and mesh.size > 1
        else input_ids
    )
    ngram_ids = self.compute_ngram_ids(fallback_ids)
    if not mesh.empty and mesh.size > 1:
      ngram_ids = self.sharding.constrain(ngram_ids, "ngram_ids", (None,) * ngram_ids.ndim)
    out_shd = self.sharding.out_sharding("ngram_embeds", (None,) * (ngram_ids.ndim + 1))
    if out_shd is not None and _is_plain_embed(self.ngram_embedding):
      table = self.ngram_embedding.embedding[...]
      out_dtype = self.ngram_embedding.dtype if self.ngram_embedding.dtype is not None else table.dtype
      raw_embeds = table.at[ngram_ids].get(out_sharding=out_shd).astype(out_dtype)
    else:
      raw_embeds = self.ngram_embedding(ngram_ids)
    embeds = shard_batch(raw_embeds, self.sharding, "ngram_embeds")
    return embeds.reshape(input_ids.shape[0], -1, self.ple_embed_dim)


class Qwen3_8PLELayer(nnx.Module):
  """PLE layer injecting hashed n-gram features into hyper-connection streams."""

  def __init__(
      self,
      eos_token_id: int,
      emb_dim: int = 2560,
      hc_count: int = 4,
      vocab_size: int = 248320,
      ple_embed_dim: int = 2560,
      ngram_size: int = 3,
      heads_per_ngram: int = 8,
      ngram_vocab_size_base: int = 20_000_000,
      make_ngram_vocab_size_divisible_by: int = 128,
      ple_conv_kernel_size: int = 4,
      seed: int = 1234,
      ple_layer_index: int = 0,
      eps: float = 1e-6,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      *,
      rngs: nnx.Rngs,
  ):
    super().__init__()
    self.emb_dim, self.hc_count = emb_dim, hc_count
    self.hc_hidden_size = emb_dim * hc_count
    self.short_conv_state_len = (ple_conv_kernel_size - 1) * ngram_size
    self.gate_scale = 1.0 / math.sqrt(emb_dim)

    self.ple_embedding = Qwen3_8NGramEmbedding(
        eos_token_id,
        vocab_size,
        ple_embed_dim,
        ngram_size,
        heads_per_ngram,
        ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by,
        seed,
        ple_layer_index,
        dtype,
        weight_dtype,
        sharding=sharding,
        rngs=rngs,
    )

    kw = {"dtype": dtype, "param_dtype": weight_dtype, "rngs": rngs}
    self.key_proj = _linear(ple_embed_dim, self.hc_hidden_size, sharding, "key_proj", ("embed", None), **kw)
    self.value_proj = _linear(ple_embed_dim, emb_dim, sharding, "value_proj", ("embed", None), **kw)

    norm_kw = {"group_size": emb_dim, "eps": eps, "sharding": sharding, "rngs": rngs}
    self.norm_key = Qwen3_8RMSNorm(self.hc_hidden_size, **norm_kw)
    self.norm_query = Qwen3_8RMSNorm(self.hc_hidden_size, **norm_kw)
    self.norm_conv = Qwen3_8RMSNorm(self.hc_hidden_size, **norm_kw)

    self.conv1d = _depthwise_conv1d(
        self.hc_hidden_size,
        ple_conv_kernel_size,
        sharding,
        "conv1d",
        kernel_dilation=(ngram_size,),
        padding="VALID",
        kernel_init=nnx.initializers.zeros_init(),
        **kw,
    )

  def _short_conv(self, hidden_states: jax.Array) -> jax.Array:
    padded = jnp.pad(hidden_states, ((0, 0), (self.short_conv_state_len, 0), (0, 0)))
    return jax.nn.silu(self.conv1d(padded))

  def __call__(
      self,
      hidden_states: jax.Array,
      input_ids: jax.Array | None = None,
      conv_mask: jax.Array | None = None,
      *,
      precomputed_embeds: jax.Array | None = None,
  ) -> jax.Array:
    """Forward pass injecting hashed n-gram features into hidden streams."""
    is_4d = hidden_states.ndim == 4
    b, s = hidden_states.shape[:2]
    hidden_flat = hidden_states.reshape(b, s, self.hc_hidden_size) if is_4d else hidden_states

    if precomputed_embeds is not None:
      embeds = precomputed_embeds
    elif input_ids is not None:
      embeds = self.ple_embedding(input_ids)
    else:
      raise ValueError("Qwen3_8PLELayer requires either `input_ids` or `precomputed_embeds`.")
    key_normed = self.norm_key(self.key_proj(embeds)).reshape(b, s, self.hc_count, self.emb_dim)
    value = self.value_proj(embeds)
    query_normed = self.norm_query(hidden_flat).reshape(b, s, self.hc_count, self.emb_dim)

    gate = jnp.sum(key_normed.astype(jnp.float32) * query_normed.astype(jnp.float32), axis=-1, keepdims=True)
    gate = jnp.sqrt(jnp.maximum(jnp.abs(gate * self.gate_scale), 1e-6)) * jnp.sign(gate)
    gated_val = (jax.nn.sigmoid(gate) * value[:, :, None, :].astype(jnp.float32)).astype(hidden_states.dtype)

    gated_flat = gated_val.reshape(b, s, self.hc_hidden_size)
    gated_norm = self.norm_conv(gated_flat)

    if conv_mask is not None:
      m = conv_mask[:, :, None].astype(gated_flat.dtype)
      gated_flat, gated_norm = gated_flat * m, gated_norm * m

    out_flat = gated_flat + self._short_conv(gated_norm)
    if conv_mask is not None:
      # The dilated causal conv reads up to `short_conv_state_len` earlier positions, so without this the
      # right-padded positions after the last real token would pick up its activations.
      out_flat = out_flat * m
    return out_flat.reshape(b, s, self.hc_count, self.emb_dim) if is_4d else out_flat


# =================================================================================================
# Decoder layer, scannable 4-layer cycle, and scan helpers
# =================================================================================================


def build_ple_layer(
    config: Any,
    layer_idx: int = 1,
    *,
    sharding: Sharding | None = None,
    rngs: nnx.Rngs,
) -> Qwen3_8PLELayer | None:
  """Instantiates a Qwen3_8PLELayer if configured at layer_idx, else None."""
  if not (bool(config.use_ple_layer) and layer_idx == int(config.ple_layer_id)):
    return None
  c, dt, wdt = config, jnp.dtype(config.dtype), jnp.dtype(config.weight_dtype)
  return Qwen3_8PLELayer(
      eos_token_id=int(c.ple_eos_token_id),
      emb_dim=int(c.emb_dim),
      hc_count=int(c.hc_count),
      vocab_size=int(c.vocab_size),
      ple_embed_dim=int(c.ple_embed_dim),
      ngram_size=int(c.ngram_size),
      heads_per_ngram=int(c.heads_per_ngram),
      ngram_vocab_size_base=int(c.ngram_vocab_size_base),
      make_ngram_vocab_size_divisible_by=int(c.make_ngram_vocab_size_divisible_by),
      seed=int(c.ple_seed),
      ple_conv_kernel_size=int(c.ple_conv_kernel_size),
      eps=float(c.normalization_layer_epsilon),
      dtype=dt,
      weight_dtype=wdt,
      sharding=sharding,
      rngs=rngs,
  )


class Qwen3_8DecoderLayer(nnx.Module):
  """Single decoder layer with Hyper-Connection residuals and MoE."""

  def __init__(
      self,
      config: Any,
      layer_idx: int,
      *,
      include_ple: bool = True,
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    c, emb, dt, wdt = config, int(config.emb_dim), jnp.dtype(config.dtype), jnp.dtype(config.weight_dtype)
    sharding_obj = sharding or sharding_from_config(config)
    self.sharding = sharding_obj
    ckw = {
        "eps": float(c.normalization_layer_epsilon),
        "dtype": dt,
        "weight_dtype": wdt,
        "sharding": sharding_obj,
        "rngs": rngs,
    }
    hc_kw = {
        "emb_dim": emb,
        "hc_count": int(c.hc_count),
        "hc_lowrank": int(c.hc_lowrank),
        "enable_hc_pallas": bool(getattr(c, "use_hc_pallas", False)),
        **ckw,
    }
    cyc = int(c.inhomogeneous_layer_cycle_interval)
    self.layer_type = "linear_attention" if (layer_idx % cyc) != (cyc - 1) else "full_attention"
    self.attn_hyper_connection = Qwen3_8GatedResidual(use_combine=True, **hc_kw)
    if self.layer_type == "linear_attention":
      self.linear_attn = Qwen3_8GatedDeltaNet(
          emb_dim=emb,
          num_k_heads=int(c.gdn_num_key_heads),
          num_v_heads=int(c.gdn_num_value_heads),
          **ckw,
          head_k_dim=int(c.gdn_key_head_dim),
          head_v_dim=int(c.gdn_value_head_dim),
          chunk_size=int(c.gdn_chunk_size),
          conv_kernel_size=int(c.gdn_conv_kernel_dim),
          output_gate_activation=str(c.gdn_output_gate_activation),
          chunk_inverse=str(c.gdn_chunk_inverse),
          kernel_backend=str(getattr(c, "gdn_kernel_backend", "auto")),
          enable_conv_pallas=bool(getattr(c, "use_gdn_conv_pallas", False)),
      )
    else:
      self.self_attn = Qwen3_8SparseAttention(
          emb_dim=emb,
          num_query_heads=int(c.num_query_heads),
          num_kv_heads=int(c.num_kv_heads),
          head_dim=int(c.head_dim),
          partial_rotary_factor=float(c.partial_rotary_factor),
          rope_theta=float(c.rope_max_timescale),
          **ckw,
          mrope_section=tuple(c.mrope_section),
          index_n_heads=int(c.index_n_heads),
          index_kv_heads=int(c.index_kv_heads),
          index_head_dim=int(c.index_head_dim),
          token_budget=int(c.index_select_budget),
          compress_ratio=int(c.index_select_block_size),
          indexer_mask_mode=str(c.qsa_indexer_mask),
          attention_kernel=str(c.qsa_attention_kernel),
          sa_block_q=int(getattr(c, "sa_block_q", 512) or 512),
          sa_block_kv=int(getattr(c, "sa_block_kv", 512) or 512),
          pallas_bkv=int(getattr(c, "qsa_pallas_bkv", 0) or 0),
          pallas_bkv_dkv=int(getattr(c, "qsa_pallas_bkv_dkv", 0) or 0),
          approx_topk=bool(getattr(c, "qsa_indexer_approx_topk", False)),
      )
    self.mlp_hyper_connection = Qwen3_8GatedResidual(use_combine=True, **hc_kw)
    moe_executor = m3_moe.moe_from_config(c, sharding_obj)
    if layer_idx % 4 == 0:
      moe_executor = dataclasses.replace(
          moe_executor, disp_ep_tags=("moe_disp_ep", "moe_disp_ep_half", "moe_disp_ep_qtr")
      )
    elif layer_idx % 2 == 0:
      moe_executor = dataclasses.replace(moe_executor, disp_ep_tags=("moe_disp_ep", "moe_disp_ep_half"))
    self.mlp = Qwen3_8SparseMoeBlock(
        emb_dim=emb,
        shared_expert_intermediate_size=int(c.mlp_dim),
        moe_mlp_dim=int(c.moe_mlp_dim),
        routed_scaling_factor=float(c.routed_scaling_factor),
        num_experts=int(c.num_experts),
        sharding=sharding_obj,
        rngs=rngs,
        num_experts_per_tok=int(c.num_experts_per_tok),
        norm_topk_prob=bool(c.norm_topk_prob),
        dtype=dt,
        weight_dtype=wdt,
        executor=moe_executor,
    )
    self.ple = build_ple_layer(c, layer_idx, sharding=sharding_obj, rngs=rngs) if include_ple else None

  def __call__(
      self,
      hidden_states: jax.Array,
      *,
      positions: jax.Array | None = None,
      position_embeddings: tuple[jax.Array, jax.Array] | None = None,
      conv_mask: jax.Array | None = None,
      ple_input_ids: jax.Array | None = None,
      ple_embeds: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
      return_aux: bool = False,
      compact_router_aux: bool = False,
      router_aux_mask: jax.Array | None = None,
  ) -> Any:
    """Executes single decoder layer forward pass."""
    hidden_states = checkpoint_name(checkpoint_name(hidden_states, "decoder_layer_input"), "hidden_states")
    if self.ple is not None and (ple_embeds is not None or ple_input_ids is not None):
      hidden_states = hidden_states + self.ple(
          hidden_states, ple_input_ids, conv_mask=conv_mask, precomputed_embeds=ple_embeds
      )
    mixed, inject = self.attn_hyper_connection.before_block(hidden_states)
    if self.layer_type == "linear_attention":
      attn_out, s_idx = self.linear_attn(mixed, attention_mask=conv_mask), None
    else:
      need_selected_blocks = (return_aux and not compact_router_aux) or self.self_attn.attention_kernel == "dense"
      qsa_out = self.self_attn(
          mixed,
          position_ids=positions,
          attention_mask=conv_mask,
          segment_ids=segment_ids,
          return_selected_blocks=need_selected_blocks,
          position_embeddings=position_embeddings,
      )
      attn_out, s_idx = qsa_out if need_selected_blocks else (qsa_out, None)
    attn_out = checkpoint_name(attn_out, "self_attn")
    hidden_states = shard_batch(self.attn_hyper_connection.combine(hidden_states, attn_out, inject), self.sharding)
    mixed, inject = self.mlp_hyper_connection.before_block(hidden_states)
    mlp_out, r_w, r_idx, r_probs = self.mlp(mixed, return_router_topk=True)
    hidden_states = shard_batch(self.mlp_hyper_connection.combine(hidden_states, mlp_out, inject), self.sharding)
    if not return_aux:
      return hidden_states
    if compact_router_aux:
      eff_mask = (
          router_aux_mask if router_aux_mask is not None else ((segment_ids != 0) if segment_ids is not None else None)
      )
      aux = _compute_compact_router_aux_stats(r_probs, r_idx, mask=eff_mask)
    else:
      aux = {
          "router_indices": r_idx,
          "routing_weights": r_w,
          "router_probs": r_probs,
          **({"selected_block_indices": s_idx} if s_idx is not None else {}),
      }
    return hidden_states, aux


class Qwen3_8CycleBlock(nnx.Module):
  """4-layer cycle block composed of 3 GDN layers and 1 QSA layer."""

  def __init__(
      self,
      config: Any,
      *,
      include_ple: bool = False,
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    sharding_obj = sharding or sharding_from_config(config)
    self.sharding = sharding_obj
    self.gdn_0, self.gdn_1, self.gdn_2, self.qsa_3 = (
        Qwen3_8DecoderLayer(config, i, include_ple=include_ple, sharding=sharding_obj, rngs=rngs) for i in range(4)
    )


def _is_nnx_var(node: Any) -> bool:
  """Returns whether `node` is an `nnx.Variable` leaf for `jax.tree.map`."""
  return isinstance(node, nnx.Variable)


def _stack_cycle_vars(first: Any, *others: Any) -> Any:
  """Stacks per-cycle `nnx.Variable` leaves along axis 0 while prepending `None` to `out_sharding`."""
  if not isinstance(first, nnx.Variable):
    return jnp.stack([first, *others], axis=0)
  stacked = jnp.stack([first.get_value(), *(o.get_value() for o in others)], axis=0)
  spec = first.get_metadata().get("out_sharding")
  if isinstance(spec, jax.sharding.PartitionSpec):
    new_spec = jax.sharding.PartitionSpec(None, *spec)
    cur_sharding = getattr(first.get_value(), "sharding", None)
    if isinstance(cur_sharding, jax.sharding.NamedSharding):
      stacked = jax.device_put(stacked, jax.sharding.NamedSharding(cur_sharding.mesh, new_spec))
    return first.replace(
        stacked, out_sharding=new_spec, eager_sharding=bool(first.get_metadata().get("eager_sharding", False))
    )
  return first.replace(stacked)


def _strip_cycle_axis(var: Any) -> Any:
  """Drops the leading `None` scan axis from `out_sharding` metadata inside `apply_scanned_cycles`."""
  if isinstance(var, nnx.Variable):
    spec = var.get_metadata().get("out_sharding")
    if isinstance(spec, jax.sharding.PartitionSpec) and len(spec) == var.get_value().ndim + 1:
      return var.replace(out_sharding=jax.sharding.PartitionSpec(*spec[1:]))
  return var


def _slice_cycle_var(var: Any, cycle_idx: int) -> Any:
  """Slices cycle `cycle_idx` along axis 0 while dropping the leading `None` from `out_sharding`."""
  if not isinstance(var, nnx.Variable):
    return var[cycle_idx]
  val = var.get_value()[cycle_idx]
  spec = var.get_metadata().get("out_sharding")
  if isinstance(spec, jax.sharding.PartitionSpec) and len(spec) == var.get_value().ndim:
    return var.replace(
        val,
        out_sharding=jax.sharding.PartitionSpec(*spec[1:]),
        eager_sharding=bool(var.get_metadata().get("eager_sharding", False)),
    )
  return var.replace(val)


def _slice_cycle_state(tree: Any, cycle_idx: int) -> Any:
  """Slices an NNX state tree along axis 0 for unrolled cycle execution (`scan_layers=False`)."""
  return jax.tree.map(lambda v: _slice_cycle_var(v, cycle_idx), tree, is_leaf=_is_nnx_var)


def create_scanned_cycles(
    config: Any,
    num_cycles: int,
    *,
    sharding: Sharding | None = None,
    rngs: nnx.Rngs,
) -> Qwen3_8CycleBlock:
  """Creates scanned cycle block with stacked parameters along cycle axis."""
  if int(config.inhomogeneous_layer_cycle_interval) != 4:
    raise ValueError(
        f"Scanned cycles require inhomogeneous_layer_cycle_interval == 4, got "
        f"{config.inhomogeneous_layer_cycle_interval}."
    )
  if int(config.num_decoder_layers) % 4 != 0:
    raise ValueError(f"Scanned cycles require num_decoder_layers to be a multiple of 4, got {config.num_decoder_layers}.")
  sharding_obj = sharding or sharding_from_config(config)
  sp = [nnx.split(Qwen3_8CycleBlock(config, sharding=sharding_obj, rngs=rngs), nnx.Param, ...) for _ in range(num_cycles)]
  stacked_trees = [jax.tree.map(_stack_cycle_vars, *(s[i] for s in sp), is_leaf=_is_nnx_var) for i in (1, 2)]
  return nnx.merge(sp[0][0], *stacked_trees)


def _coerce_remat_callable(remat: Any) -> Callable[..., Any] | None:
  """Extracts a `jax.checkpoint` policy callable from `remat` (`Remat`, callable, or `None`)."""
  return m3_core_remat.policy_callable(remat)


def _run_qwen3_8_sublayer(
    layer: Qwen3_8DecoderLayer,
    hidden_states: jax.Array,
    *,
    eff_policy: Callable[..., Any] | None,
    return_aux: bool,
    compact_router_aux: bool = False,
    positions: jax.Array | None = None,
    position_embeddings: tuple[jax.Array, jax.Array] | None = None,
    conv_mask: jax.Array | None = None,
    ple_input_ids: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    router_aux_mask: jax.Array | None = None,
) -> Any:
  """Executes one unscanned `Qwen3_8DecoderLayer`, wrapping in `jax.checkpoint(..., prevent_cse=True)` if active."""
  # Hoist the single-layer PLE n-gram table lookup outside `jax.checkpoint(..., prevent_cse=True)`:
  # it depends only on `ple_input_ids` and `ngram_embedding`, returns a batch+length-sharded
  # `(B, S, ple_embed_dim)` tensor, and otherwise forces `prevent_cse=True` to recompute the
  # SparseCore n-gram gather during Layer 1's backward pass.
  ple = getattr(layer, "ple", None)
  ple_embeds = (
      ple.ple_embedding(ple_input_ids)
      if (eff_policy is not None and ple is not None and ple_input_ids is not None)
      else None
  )
  dyn_kw = {
      k: v
      for k, v in (
          ("positions", positions),
          ("position_embeddings", position_embeddings),
          ("conv_mask", conv_mask),
          ("ple_input_ids", None if ple_embeds is not None else ple_input_ids),
          ("ple_embeds", ple_embeds),
          ("segment_ids", segment_ids),
          ("router_aux_mask", router_aux_mask),
      )
      if v is not None
  }
  if eff_policy is None:
    return layer(hidden_states, return_aux=return_aux, compact_router_aux=compact_router_aux, **dyn_kw)
  gd, lp, lr = nnx.split(layer, nnx.Param, ...)

  def _eval_layer(h_in, p_in, r_in, kw_in):
    mod = nnx.merge(gd, p_in, r_in)
    out = mod(h_in, return_aux=return_aux, compact_router_aux=compact_router_aux, **kw_in)
    _, _, updated_r = nnx.split(mod, nnx.Param, ...)
    return out, updated_r

  out, new_lr = jax.checkpoint(_eval_layer, policy=eff_policy, prevent_cse=True)(hidden_states, lp, lr, dyn_kw)
  if jax.tree.leaves(new_lr):
    nnx.update(layer, new_lr)
  return out


def run_single_cycle(
    cycle: Qwen3_8CycleBlock,
    hidden_states: jax.Array,
    *,
    eff_policy: Callable[..., Any] | None = None,
    return_aux: bool = False,
    compact_router_aux: bool = False,
    positions: jax.Array | None = None,
    position_embeddings: tuple[jax.Array, jax.Array] | None = None,
    conv_mask: jax.Array | None = None,
    ple_input_ids: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    router_aux_mask: jax.Array | None = None,
    sharding: Sharding | None = None,
) -> Any:
  """Executes one unstacked 4-layer `Qwen3_8CycleBlock` (`first_cycle`)."""
  h = shard_batch(hidden_states, sharding)
  aux_list = []
  for name in ("gdn_0", "gdn_1", "gdn_2", "qsa_3"):
    out = _run_qwen3_8_sublayer(
        getattr(cycle, name),
        h,
        eff_policy=eff_policy,
        return_aux=return_aux,
        compact_router_aux=compact_router_aux,
        positions=positions,
        position_embeddings=position_embeddings,
        conv_mask=conv_mask,
        ple_input_ids=ple_input_ids,
        segment_ids=segment_ids,
        router_aux_mask=router_aux_mask,
    )
    if return_aux:
      h, a = out
      aux_list.append(a)
      h = shard_batch(h, sharding)
    else:
      h = shard_batch(out, sharding)
  return (h, aux_list) if return_aux else h


def apply_scanned_cycles(
    cycles: Qwen3_8CycleBlock,
    hidden_states: jax.Array,
    *,
    num_cycles: int,
    scan_layers: bool = True,
    positions: jax.Array | None = None,
    position_embeddings: tuple[jax.Array, jax.Array] | None = None,
    conv_mask: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    router_aux_mask: jax.Array | None = None,
    return_aux: bool = False,
    compact_router_aux: bool = False,
    remat: bool = False,
    remat_policy: Any = None,
    sharding: Sharding | None = None,
) -> Any:
  """Executes `jax.lax.scan` (or unrolled Python loop when `scan_layers=False`) over stacked homogeneous cycles."""
  eff_policy = _coerce_remat_callable(remat_policy)
  if eff_policy is None and remat:
    eff_policy = cp.nothing_saveable
  if scan_layers and num_cycles == 1 and eff_policy is not None:
    eff_policy = m3_core_remat.scan_safe_policy(eff_policy)
  use_remat = eff_policy is not None
  cyc_sharding = sharding if sharding is not None else getattr(cycles, "sharding", None)

  sub_names = ("gdn_0", "gdn_1", "gdn_2", "qsa_3")
  sub_defs: dict[str, Any] = {}
  sub_params: dict[str, Any] = {}
  sub_rests: dict[str, Any] = {}
  for name in sub_names:
    gd, lp, lr = nnx.split(getattr(cycles, name), nnx.Param, ...)
    sub_defs[name] = gd
    sub_params[name] = lp
    sub_rests[name] = lr

  dyn_kw = {
      k: v
      for k, v in (
          ("positions", positions),
          ("position_embeddings", position_embeddings),
          ("conv_mask", conv_mask),
          ("segment_ids", segment_ids),
          ("router_aux_mask", router_aux_mask),
      )
      if v is not None
  }

  def _run_slot(name: str, h_in: jax.Array, p_slice: Any, r_slice: Any) -> Any:
    gd = sub_defs[name]
    lp = jax.tree.map(_strip_cycle_axis, p_slice, is_leaf=_is_nnx_var)
    lr = jax.tree.map(_strip_cycle_axis, r_slice, is_leaf=_is_nnx_var)

    def _eval_slot(x_in, p_in, r_in, kw_in):
      lyr = nnx.merge(gd, p_in, r_in)
      return lyr(x_in, return_aux=return_aux, compact_router_aux=compact_router_aux, **kw_in)

    args = (h_in, lp, lr, dyn_kw)
    if use_remat:
      # Unlike `ScannedLayers` (`prevent_cse=False`, one layer per scan step), each cycle chains
      # four heterogeneous sublayers (`3x GDN + 1x QSA`); the outer scan boundary only blocks
      # cross-cycle CSE, so `prevent_cse=False` lets intra-cycle CSE keep cross-sublayer
      # intermediates live across backward (0.51 -> 0.76 GiB peak HBM on 2-cycle mini at seq 1024).
      return jax.checkpoint(_eval_slot, policy=eff_policy, prevent_cse=True)(*args)
    return _eval_slot(*args)

  def scan_fn(carry, xs):
    p_slices, r_slices = xs
    h = shard_batch(carry, cyc_sharding)
    if return_aux:
      h, a0 = _run_slot("gdn_0", h, p_slices["gdn_0"], r_slices["gdn_0"])
      h, a1 = _run_slot("gdn_1", shard_batch(h, cyc_sharding), p_slices["gdn_1"], r_slices["gdn_1"])
      h, a2 = _run_slot("gdn_2", shard_batch(h, cyc_sharding), p_slices["gdn_2"], r_slices["gdn_2"])
      h, a3 = _run_slot("qsa_3", shard_batch(h, cyc_sharding), p_slices["qsa_3"], r_slices["qsa_3"])
      return shard_batch(h, cyc_sharding), (a0, a1, a2, a3)
    h = shard_batch(_run_slot("gdn_0", h, p_slices["gdn_0"], r_slices["gdn_0"]), cyc_sharding)
    h = shard_batch(_run_slot("gdn_1", h, p_slices["gdn_1"], r_slices["gdn_1"]), cyc_sharding)
    h = shard_batch(_run_slot("gdn_2", h, p_slices["gdn_2"], r_slices["gdn_2"]), cyc_sharding)
    h = shard_batch(_run_slot("qsa_3", h, p_slices["qsa_3"], r_slices["qsa_3"]), cyc_sharding)
    return h, None

  if not scan_layers:
    h = hidden_states
    aux_out = []
    for c in range(num_cycles):
      p_c = _slice_cycle_state(sub_params, c)
      r_c = _slice_cycle_state(sub_rests, c)
      h, a_c = scan_fn(h, (p_c, r_c))
      if return_aux:
        aux_out.extend(a_c)
    return (h, aux_out) if return_aux else h

  # Retain the trip-count-1 while loop as a memory barrier when `num_cycles == 1` so XLA does not
  # inline the single cycle and overlap activation temporaries across the remat boundary.
  with m3_core_remat.trip_count_one_scan_barrier(num_cycles == 1):
    res = jax.lax.scan(scan_fn, hidden_states, (sub_params, sub_rests))
  if return_aux:
    return res[0], [jax.tree.map(lambda x, c=c: x[c], res[1][k]) for c in range(num_cycles) for k in range(4)]
  return res[0]


def copy_unscanned_to_scanned(unscanned_decoder: Any, scanned_decoder: Any) -> None:
  """Copies weights from an unscanned (`scan_layers=False`) model/decoder into a scanned (`scan_layers=True`) one."""
  u, s = getattr(unscanned_decoder, "decoder", unscanned_decoder), getattr(scanned_decoder, "decoder", scanned_decoder)
  if u.scan_layers or not s.scan_layers:
    raise ValueError(f"Expected an unscanned and a scanned decoder, got scan_layers={u.scan_layers}, {s.scan_layers}.")
  if u.num_layers != 4 * s.num_cycles:
    raise ValueError(f"Layer count mismatch: unscanned={u.num_layers} layers, scanned={s.num_cycles} cycles of 4.")
  if u.ple_layer_id != s.ple_layer_id:
    raise ValueError(f"PLE layer mismatch: unscanned ple_layer_id={u.ple_layer_id}, scanned={s.ple_layer_id}.")
  if hasattr(unscanned_decoder, "lm_head") and hasattr(scanned_decoder, "lm_head"):
    nnx.update(scanned_decoder.lm_head, nnx.state(unscanned_decoder.lm_head))
  u_mtp, s_mtp = getattr(unscanned_decoder, "mtp", None), getattr(scanned_decoder, "mtp", None)
  if (u_mtp is not None) != (s_mtp is not None):
    raise ValueError(f"MTP presence mismatch: unscanned={u_mtp is not None}, scanned={s_mtp is not None}.")
  if u_mtp is not None:
    nnx.update(s_mtp, nnx.state(u_mtp))
  nnx.update(s, nnx.state(u))


# =================================================================================================
# Multi-token prediction (MTP) draft block
# =================================================================================================


class Qwen3_8MTPBlock(nnx.Module):
  """Single-layer MTP draft block fusing next-token embeddings and HC streams."""

  def __init__(self, config: Any, *, sharding: Sharding | None = None, rngs: nnx.Rngs):
    self.config, self.emb_dim = config, int(config.emb_dim)
    self.hc_count, self.hc_lowrank = int(config.hc_count), int(config.hc_lowrank)
    self.remat_policy: Callable[..., Any] | None = None
    self.remat = False
    sharding_obj = sharding or sharding_from_config(config)
    self.sharding = sharding_obj
    dt, wdt, eps = jnp.dtype(config.dtype), jnp.dtype(config.weight_dtype), float(config.normalization_layer_epsilon)
    self.pre_fc_norm_embedding = Qwen3_8RMSNorm(self.emb_dim, eps=eps, sharding=sharding_obj, rngs=rngs)
    self.pre_fc_norm_hidden = Qwen3_8RMSNorm(self.hc_count * self.emb_dim, eps=eps, sharding=sharding_obj, rngs=rngs)
    l_kw = {"dtype": dt, "param_dtype": wdt, "rngs": rngs}
    self.fc_embedding = _linear(self.emb_dim, self.emb_dim, sharding_obj, "fc_embedding", ("embed", None), **l_kw)
    self.fc_hidden = _linear(self.emb_dim, self.emb_dim, sharding_obj, "fc_hidden", ("embed", None), **l_kw)
    cyc = int(config.inhomogeneous_layer_cycle_interval)
    self.layers_0 = Qwen3_8DecoderLayer(config, layer_idx=cyc - 1, include_ple=False, sharding=sharding_obj, rngs=rngs)
    self.hyper_connection_mixer = Qwen3_8GatedResidual(
        emb_dim=self.emb_dim,
        hc_count=self.hc_count,
        hc_lowrank=self.hc_lowrank,
        use_combine=False,
        eps=eps,
        dtype=dt,
        weight_dtype=wdt,
        sharding=sharding_obj,
        enable_hc_pallas=bool(getattr(config, "use_hc_pallas", False)),
        rngs=rngs,
    )

  def __call__(
      self,
      hc_hidden_states: jax.Array,
      next_token_embeds: jax.Array,
      *,
      positions: jax.Array | None = None,
      position_embeddings: tuple[jax.Array, jax.Array] | None = None,
      conv_mask: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
      return_aux: bool = False,
      compact_router_aux: bool = False,
      router_aux_mask: jax.Array | None = None,
  ) -> jax.Array | tuple[jax.Array, dict[str, Any]]:
    """Forward pass fusing next-token embeddings with HC hidden states."""
    expected_dim = self.hc_count * self.emb_dim
    if hc_hidden_states.shape[-1] != expected_dim:
      raise ValueError(
          f"hc_hidden_states last dimension {hc_hidden_states.shape[-1]} "
          f"must equal hc_count * emb_dim ({expected_dim})."
      )
    expected_embed_shape = (*hc_hidden_states.shape[:-1], self.emb_dim)
    if next_token_embeds.shape != expected_embed_shape:
      raise ValueError(f"next_token_embeds shape {next_token_embeds.shape} must match {expected_embed_shape}.")
    e_proj = self.fc_embedding(self.pre_fc_norm_embedding(next_token_embeds))
    h_norm = self.pre_fc_norm_hidden(hc_hidden_states).reshape(*hc_hidden_states.shape[:-1], self.hc_count, self.emb_dim)
    # Applied with the streams folded into the sequence, `[B, S * hc_count, E]`: on the 4-D form the partitioner
    # returns a wrong `fc_hidden` kernel gradient when the batch and the sequence are sharded on different mesh axes
    # (`fsdp` x `context`; seen with JAX 0.11.1 and 0.12.1).
    h_proj = self.fc_hidden(h_norm.reshape(h_norm.shape[0], -1, self.emb_dim)).reshape(h_norm.shape)
    h_mtp_in = (h_proj + jnp.expand_dims(e_proj, axis=-2)).reshape(hc_hidden_states.shape)
    eff_policy = self.remat_policy if self.remat else None
    if self.remat and eff_policy is None:
      eff_policy = cp.nothing_saveable
    out = _run_qwen3_8_sublayer(
        self.layers_0,
        h_mtp_in,
        eff_policy=eff_policy,
        return_aux=return_aux,
        compact_router_aux=compact_router_aux,
        positions=positions,
        position_embeddings=position_embeddings,
        conv_mask=conv_mask,
        segment_ids=segment_ids,
        router_aux_mask=router_aux_mask,
    )
    h_layer, aux = out if return_aux else (out, None)
    h_out = self.hyper_connection_mixer.mix_input(h_layer)
    return (h_out, aux) if return_aux else h_out

  def set_remat(self, remat: Any) -> None:
    """Updates the MTP block's activation checkpointing policy in place."""
    self.remat_policy = _coerce_remat_callable(remat)
    self.remat = self.remat_policy is not None


# =================================================================================================
# Cross-entropy, router load-balancing, and total training loss
# =================================================================================================


def cross_entropy_loss(
    logits: jax.Array,
    targets: jax.Array,
    mask: jax.Array | None = None,
) -> jax.Array:
  """Computes cross-entropy loss between logits and target token IDs in float32."""
  if logits.size == 0 or targets.size == 0:
    raise ValueError("logits and targets must be non-empty.")
  if logits.shape[:-1] != targets.shape:
    raise ValueError(f"logits prefix shape {logits.shape[:-1]} must match targets shape {targets.shape}.")
  if mask is not None and mask.shape != targets.shape:
    raise ValueError(f"mask shape {mask.shape} must match targets shape {targets.shape}.")
  log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
  loss = -jnp.take_along_axis(log_probs, jnp.expand_dims(targets, -1), axis=-1).squeeze(-1)
  if mask is not None:
    m = mask.astype(jnp.float32)
    return jnp.sum(loss * m) / jnp.maximum(jnp.sum(m), 1.0)
  return jnp.mean(loss)


def router_load_balancing_loss(
    aux_list: Any,
    num_experts: int,
    mask: jax.Array | None = None,
    mtp_mask: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
) -> jax.Array:
  """Computes MoE router load balancing auxiliary loss across decoder layers.

  Note: when layer entries are already reduced into compact stats
  (`tokens_per_expert_sum`, `router_prob_sum`, `total_rows`), `mask`, `mtp_mask`, and
  `segment_ids` are ignored for those entries because masking was applied in-layer.
  """
  if aux_list is None:
    raise ValueError("aux_list cannot be None.")
  eff_mask: jax.Array | None = None
  if mask is not None:
    eff_mask = mask != 0
  if segment_ids is not None:
    seg_valid = segment_ids != 0
    eff_mask = seg_valid if eff_mask is None else (eff_mask & seg_valid)
  eff_mtp_mask = (mtp_mask != 0) if mtp_mask is not None else eff_mask

  if isinstance(aux_list, dict):
    if "layer_aux" not in aux_list:
      raise ValueError("aux_list dict must contain 'layer_aux'.")
    layer_items = [(layer, eff_mask) for layer in aux_list["layer_aux"]]
    if aux_list.get("mtp_aux") is not None:
      layer_items.append((aux_list["mtp_aux"], eff_mtp_mask))
  elif isinstance(aux_list, (list, tuple)):
    layer_items = [(layer, eff_mask) for layer in aux_list]
  else:
    raise ValueError(f"Unsupported aux_list type: {type(aux_list)}.")
  if not layer_items:
    raise ValueError("aux_list contains no layers.")
  for i, (layer_aux, _) in enumerate(layer_items):
    is_compact = (
        isinstance(layer_aux, dict)
        and "tokens_per_expert_sum" in layer_aux
        and "router_prob_sum" in layer_aux
        and "total_rows" in layer_aux
    )
    is_legacy = isinstance(layer_aux, dict) and "router_probs" in layer_aux and "router_indices" in layer_aux
    if not (is_compact or is_legacy):
      raise ValueError(
          f"Layer {i} aux must be a dict with either ('router_probs', 'router_indices') or "
          "('tokens_per_expert_sum', 'router_prob_sum', 'total_rows')."
      )

  tokens_per_expert_sum = jnp.zeros(num_experts, dtype=jnp.float32)
  router_prob_sum = jnp.zeros(num_experts, dtype=jnp.float32)
  total_rows = jnp.array(0.0, dtype=jnp.float32)

  for layer_aux, layer_mask in layer_items:
    if "tokens_per_expert_sum" in layer_aux:
      tokens_per_expert_sum = tokens_per_expert_sum + layer_aux["tokens_per_expert_sum"].astype(jnp.float32)
      router_prob_sum = router_prob_sum + layer_aux["router_prob_sum"].astype(jnp.float32)
      total_rows = total_rows + layer_aux["total_rows"].astype(jnp.float32)
    else:
      stats = _compute_compact_router_aux_stats(layer_aux["router_probs"], layer_aux["router_indices"], mask=layer_mask)
      tokens_per_expert_sum = tokens_per_expert_sum + stats["tokens_per_expert_sum"]
      router_prob_sum = router_prob_sum + stats["router_prob_sum"]
      total_rows = total_rows + stats["total_rows"]

  denom = jnp.maximum(total_rows, 1.0)
  tokens_per_expert = tokens_per_expert_sum / denom
  router_prob_per_expert = router_prob_sum / denom
  return (num_experts * jnp.sum(tokens_per_expert * router_prob_per_expert)).astype(jnp.float32)


def compute_total_loss(
    model: Any,
    input_tokens: jax.Array,
    target_tokens: jax.Array,
    *,
    target_mask: jax.Array | None = None,
    router_mask: jax.Array | None = None,
    positions: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    router_aux_coeff: float | None = None,
    mtp_loss_coeff: float | None = None,
    use_mtp: bool = True,
    **kwargs: Any,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Computes primary CE loss, router load balancing loss, and optional MTP loss."""
  if router_aux_coeff is None:
    router_aux_coeff = getattr(model.config, "load_balance_loss_weight", None)
  if router_aux_coeff is None:
    raise ValueError("router_aux_coeff must be specified or present in model.config.load_balance_loss_weight.")
  router_aux_coeff = float(router_aux_coeff)

  run_mtp, need_aux = use_mtp and (model.mtp is not None), router_aux_coeff > 0.0
  use_fused_ce = m3_kernels.model_supports_tokamax_linear_ce(model, model.config, mesh=getattr(model, "mesh", None))

  eff_target_mask = target_mask
  eff_router_mask = router_mask if router_mask is not None else target_mask
  if segment_ids is not None:
    seg_valid = (segment_ids != 0).astype(jnp.float32)
    eff_target_mask = seg_valid if eff_target_mask is None else (eff_target_mask.astype(jnp.float32) * seg_valid)
    eff_router_mask = seg_valid if eff_router_mask is None else (eff_router_mask.astype(jnp.float32) * seg_valid)

  mtp_m: jax.Array | None = None
  mtp_aux_mask: jax.Array | None = None
  mtp_router_mask: jax.Array | None = None
  if run_mtp:
    if target_tokens.shape[1] <= 1:
      mtp_aux_mask = jnp.zeros_like(target_tokens, dtype=jnp.float32)
      mtp_router_mask = mtp_aux_mask
    else:
      same_seg = (
          ((segment_ids[:, :-1] == segment_ids[:, 1:]) & (segment_ids[:, :-1] != 0)).astype(jnp.float32)
          if segment_ids is not None
          else None
      )
      mtp_m = (
          target_mask[:, 1:].astype(jnp.float32)
          if target_mask is not None
          else jnp.ones_like(target_tokens[:, 1:], dtype=jnp.float32)
      )
      if same_seg is not None:
        mtp_m = mtp_m * same_seg
      mtp_aux_mask = jnp.pad(mtp_m, ((0, 0), (0, 1)))
      if router_mask is not None:
        mr = router_mask[:, 1:].astype(jnp.float32)
        if same_seg is not None:
          mr = mr * same_seg
        mtp_router_mask = jnp.pad(mr, ((0, 0), (0, 1)))
      else:
        mtp_router_mask = mtp_aux_mask

  compact_kw: dict[str, Any] = {}
  if need_aux and isinstance(model, Qwen3_8FlashNextModel):
    compact_kw = {
        "compact_router_aux": True,
        "router_aux_mask": eff_router_mask,
        "mtp_router_aux_mask": mtp_router_mask,
    }
  call_kwargs = {**compact_kw, **kwargs}
  out = model(
      input_tokens,
      positions,
      segment_ids,
      return_aux=need_aux,
      return_mtp=run_mtp,
      compute_logits=not use_fused_ce,
      **call_kwargs,
  )
  primary_out = out[0] if (run_mtp or need_aux) else out
  aux = out[1] if (run_mtp or need_aux) else None
  mtp_out = aux["mtp_logits"] if (run_mtp and need_aux) else (out[1] if run_mtp else None)

  if use_fused_ce:
    primary_loss = m3_kernels.linear_cross_entropy(
        primary_out,
        target_tokens,
        model.lm_head.kernel[...],
        mask=eff_target_mask,
        sharding=getattr(model, "sharding", None),
        mesh=getattr(model, "mesh", None),
        reduction="mean",
    )
  else:
    primary_loss = cross_entropy_loss(primary_out, target_tokens, mask=eff_target_mask)

  mtp_loss = None
  if run_mtp and mtp_out is not None:
    if mtp_out.shape[1] <= 1:
      mtp_loss = jnp.array(0.0, dtype=jnp.float32)
    else:
      assert mtp_m is not None and mtp_aux_mask is not None
      if use_fused_ce:
        mtp_targets = jnp.pad(target_tokens[:, 1:], ((0, 0), (0, 1)))
        mtp_loss = m3_kernels.linear_cross_entropy(
            mtp_out,
            mtp_targets,
            model.lm_head.kernel[...],
            mask=mtp_aux_mask,
            sharding=getattr(model, "sharding", None),
            mesh=getattr(model, "mesh", None),
            reduction="mean",
        )
      else:
        mtp_loss = cross_entropy_loss(mtp_out[:, :-1, :], target_tokens[:, 1:], mask=mtp_m)

  router_loss = (
      router_load_balancing_loss(
          aux,
          int(model.config.num_experts),
          mask=router_mask if router_mask is not None else target_mask,
          mtp_mask=mtp_router_mask,
          segment_ids=segment_ids,
      )
      if need_aux
      else jnp.array(0.0, dtype=jnp.float32)
  )
  total_loss = primary_loss + router_aux_coeff * router_loss
  metrics = {"total_loss": total_loss, "primary_loss": primary_loss, "router_loss": router_loss}

  if mtp_loss is not None:
    if mtp_loss_coeff is None:
      mtp_loss_coeff_val = getattr(model.config, "mtp_loss_scaling_factor", None)
    else:
      mtp_loss_coeff_val = mtp_loss_coeff
    if mtp_loss_coeff_val is None:
      raise ValueError(
          "mtp_loss_coeff must be specified or present in model.config.mtp_loss_scaling_factor when MTP is enabled."
      )
    alpha = float(mtp_loss_coeff_val)
    total_loss = total_loss + alpha * mtp_loss
    metrics["total_loss"], metrics["mtp_loss"] = total_loss, mtp_loss

  return total_loss, metrics


# =================================================================================================
# Decoder backbone, top-level model, and factory
# =================================================================================================


def _effective_decoder_segment_ids(
    config: Any,
    decoder_segment_ids: jax.Array | None,
) -> jax.Array | None:
  """Drops uniform single-segment `decoder_segment_ids` when `sa_ignore_segment_ids=True` (non-elastic)."""
  if decoder_segment_ids is None or config is None:
    return decoder_segment_ids
  if not bool(getattr(config, "sa_ignore_segment_ids", False)):
    return decoder_segment_ids
  if getattr(config, "logical_global_batch_size_to_load", None) is not None:
    return decoder_segment_ids
  return None


def _positions_and_conv_mask(
    tokens: jax.Array,
    positions: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None]:
  """Computes default positions and convolution mask if not provided."""
  b, s = tokens.shape
  pos = jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32), (b, s)) if positions is None else positions
  cmask = (segment_ids != 0).astype(jnp.int32) if segment_ids is not None else None
  return pos, cmask


class Qwen3_8Decoder(nnx.Module):
  """Decoder stack with token embedding, 4-stream residual, and final mixer."""

  def __init__(self, config: Any, *, sharding: Sharding | None = None, rngs: nnx.Rngs):
    c, dt, wdt = config, jnp.dtype(config.dtype), jnp.dtype(config.weight_dtype)
    self.emb_dim, self.vocab_size, self.eos_token_id = int(c.emb_dim), int(c.vocab_size), int(c.ple_eos_token_id)
    self.num_layers, self.hc_count, self.scan_layers = int(c.num_decoder_layers), int(c.hc_count), bool(c.scan_layers)
    self._sa_ignore_segment_ids = (
        bool(getattr(c, "sa_ignore_segment_ids", False)) and getattr(c, "logical_global_batch_size_to_load", None) is None
    )
    self.remat_policy: Callable[..., Any] | None = None
    self.remat = False
    self.dtype, self.weight_dtype = dt, wdt
    self.sharding = sharding or sharding_from_config(config)
    table_shape = (self.vocab_size, self.emb_dim)
    self.token_embedder = nnx.Embed(
        *table_shape,
        dtype=dt,
        param_dtype=wdt,
        embedding_metadata=param_metadata(self.sharding, "token_embedder", ("vocab", "embed")),
        rngs=rngs,
    )
    self.ple_layer_id = int(c.ple_layer_id) if bool(c.use_ple_layer) else None
    if int(config.inhomogeneous_layer_cycle_interval) != 4:
      raise ValueError(
          f"Scanned cycles require inhomogeneous_layer_cycle_interval == 4, got "
          f"{config.inhomogeneous_layer_cycle_interval}."
      )
    if self.num_layers < 4 or self.num_layers % 4 != 0:
      raise ValueError(f"Scanned cycles require num_decoder_layers to be a multiple of 4, got {self.num_layers}.")
    if bool(config.use_ple_layer) and int(config.ple_layer_id) != 1:
      raise ValueError(f"Scanned cycles only support ple_layer_id == 1, got {config.ple_layer_id}.")
    self.num_cycles = self.num_layers // 4
    self.num_stacked_cycles = self.num_cycles - 1
    with _align_embed_32_scope(config):
      self.first_cycle = Qwen3_8CycleBlock(config, include_ple=True, sharding=self.sharding, rngs=rngs)
      self.cycles = (
          create_scanned_cycles(config, self.num_stacked_cycles, sharding=self.sharding, rngs=rngs)
          if self.num_stacked_cycles > 0
          else None
      )
    if self.cycles is not None:
      object.__setattr__(self.cycles, "_m3_stacked_layers", True)
    self.hyper_connection_mixer = Qwen3_8GatedResidual(
        emb_dim=self.emb_dim,
        hc_count=self.hc_count,
        hc_lowrank=int(config.hc_lowrank),
        use_combine=False,
        eps=float(config.normalization_layer_epsilon),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        sharding=self.sharding,
        enable_hc_pallas=bool(getattr(config, "use_hc_pallas", False)),
        rngs=rngs,
    )

  def __call__(
      self,
      decoder_input_tokens: jax.Array,
      decoder_positions: jax.Array | None = None,
      decoder_segment_ids: jax.Array | None = None,
      *,
      return_aux: bool = False,
      return_pre_mixer: bool = False,
      compact_router_aux: bool = False,
      router_aux_mask: jax.Array | None = None,
      position_embeddings: tuple[jax.Array, jax.Array] | None = None,
  ) -> Any:
    """Forward pass computing full decoder representations."""
    if self._sa_ignore_segment_ids:
      decoder_segment_ids = None
    tok = decoder_input_tokens
    pos, cmask = _positions_and_conv_mask(tok, decoder_positions, decoder_segment_ids)
    pids = tok if cmask is None else jnp.where(cmask.astype(jnp.bool_), tok, self.eos_token_id)
    tok_emb = shard_batch(self.token_embedder(tok), self.sharding, "token_embeds")
    h, aux_list = (
        init_hyper_connection_streams(tok_emb, hc_count=self.hc_count, sharding=self.sharding),
        [],
    )
    pos_emb = position_embeddings
    if pos_emb is None:
      qsa_layer = getattr(self.first_cycle, "qsa_3", None)
      qsa_attn = getattr(qsa_layer, "self_attn", None)
      if qsa_attn is not None and hasattr(qsa_attn, "rotary_emb"):
        pos_emb = qsa_attn.rotary_emb(h, pos)
    eff_policy = self.remat_policy if self.remat else None
    if self.remat and eff_policy is None:
      eff_policy = cp.nothing_saveable
    with jax.named_scope("first_cycle"):
      first_out = run_single_cycle(
          self.first_cycle,
          h,
          eff_policy=eff_policy,
          return_aux=return_aux,
          compact_router_aux=compact_router_aux,
          positions=pos,
          position_embeddings=pos_emb,
          conv_mask=cmask,
          ple_input_ids=pids,
          segment_ids=decoder_segment_ids,
          router_aux_mask=router_aux_mask,
          sharding=self.sharding,
      )
    h, aux_list = first_out if return_aux else (first_out, [])
    if self.cycles is not None:
      with jax.named_scope("cycles"):
        res = apply_scanned_cycles(
            self.cycles,
            h,
            num_cycles=self.num_stacked_cycles,
            scan_layers=self.scan_layers,
            positions=pos,
            position_embeddings=pos_emb,
            conv_mask=cmask,
            segment_ids=decoder_segment_ids,
            router_aux_mask=router_aux_mask,
            return_aux=return_aux,
            compact_router_aux=compact_router_aux,
            remat=self.remat,
            remat_policy=eff_policy,
            sharding=self.sharding,
        )
      if return_aux:
        h, cycle_aux = res
        aux_list = aux_list + cycle_aux
      else:
        h = res
    h_4stream, h_mixed = h, shard_batch(self.hyper_connection_mixer.mix_input(h), self.sharding, "mixed_streams")
    if return_pre_mixer:
      return (h_mixed, h_4stream, aux_list) if return_aux else (h_mixed, h_4stream)
    return (h_mixed, aux_list) if return_aux else h_mixed

  def set_remat(self, remat: Any) -> None:
    """Updates the decoder's per-sublayer activation checkpointing policy in place."""
    self.remat_policy = _coerce_remat_callable(remat)
    self.remat = self.remat_policy is not None


class Qwen3_8FlashNextModel(nnx.Module):
  """Top-level Qwen3.8-Flash-Next model with decoder and lm_head."""

  SUPPORTS_DEFER_LM_HEAD_TO_LOSS: bool = True
  _m3_layer_stack_prefixes = ("first_cycle", "cycles")
  _m3_quantization_skip_submodules = frozenset(
      {
          "attn_hyper_connection",
          "mlp_hyper_connection",
          "hyper_connection_mixer",
          "indexer",
          "ple_embedding",
          "conv1d",
          "experts",
          "in_proj_a",
          "in_proj_b",
      }
  )

  def __init__(
      self,
      config: Any,
      mesh: Any = None,
      *,
      quant_mode: str = "train",
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    if isinstance(config, Qwen3_8FlashNextConfig):
      raise NotImplementedError(
          "Building Qwen3.8-Flash-Next from a `Qwen3_8FlashNextConfig` is not supported yet: its MoE executor reads "
          "backend settings (`megablox`, `use_tokamax_gmm`, ...) that `ModelConfig` does not carry. Pass a "
          "`pyconfig` config instead."
      )
    entered_mesh = mesh is not None and jax.sharding.get_abstract_mesh().empty
    with enter_mesh_scope(mesh, shard_mode=getattr(config, "shard_mode", "auto")):
      self.config, self.mesh, self.quant_mode = config, mesh, quant_mode
      self.sharding = sharding or sharding_from_config(config)
      self.decoder = Qwen3_8Decoder(config, sharding=self.sharding, rngs=rngs)
      lm_head_ctx = (
          _align_embed_32_scope(config) if getattr(config, "quantize_logits_proj", False) else contextlib.nullcontext()
      )
      with lm_head_ctx:
        self.lm_head = _linear(
            self.decoder.emb_dim,
            self.decoder.vocab_size,
            self.sharding,
            "lm_head",
            ("embed", "vocab"),
            align_fp8_embed=bool(getattr(config, "quantize_logits_proj", False)),
            dtype=self.decoder.dtype,
            param_dtype=self.decoder.weight_dtype,
            rngs=rngs,
        )
      mtp_layers = int(getattr(config, "mtp_num_layers", 0))
      if mtp_layers not in (0, 1):
        raise ValueError(f"mtp_num_layers must be 0 or 1, got {mtp_layers}.")
      mtp_ctx = _align_embed_32_scope(config) if getattr(config, "quantize_mtp", False) else contextlib.nullcontext()
      with mtp_ctx:
        self.mtp = Qwen3_8MTPBlock(config, sharding=self.sharding, rngs=rngs) if mtp_layers > 0 else None
    if entered_mesh:
      end_eager_placement(self)

  def __call__(
      self,
      decoder_input_tokens: jax.Array,
      decoder_positions: jax.Array | None = None,
      decoder_segment_ids: jax.Array | None = None,
      *,
      enable_dropout: bool = False,
      return_hidden_states: bool = False,
      return_aux: bool = False,
      return_mtp: bool = False,
      next_tokens: jax.Array | None = None,
      compute_logits: bool = True,
      defer_lm_head_to_loss: bool = False,
      compact_router_aux: bool = False,
      router_aux_mask: jax.Array | None = None,
      mtp_router_aux_mask: jax.Array | None = None,
      **kwargs: Any,
  ) -> Any:
    """Forward pass computing language model logits and optional aux outputs."""
    del enable_dropout
    del kwargs
    decoder_segment_ids = _effective_decoder_segment_ids(self.config, decoder_segment_ids)
    if return_mtp and return_hidden_states:
      raise ValueError("Simultaneous return_mtp=True and return_hidden_states=True is not supported.")
    if return_mtp:
      if self.mtp is None:
        raise ValueError("MTP module not initialized.")
      pos, cmask = _positions_and_conv_mask(decoder_input_tokens, decoder_positions, decoder_segment_ids)
      pos_emb: tuple[jax.Array, jax.Array] | None = None
      qsa_layer = getattr(self.decoder.first_cycle, "qsa_3", None)
      qsa_attn = getattr(qsa_layer, "self_attn", None)
      if qsa_attn is not None and hasattr(qsa_attn, "rotary_emb"):
        pos_emb = qsa_attn.rotary_emb(jnp.zeros((), dtype=self.decoder.dtype), pos)
      dec_out = self.decoder(
          decoder_input_tokens,
          decoder_positions,
          decoder_segment_ids,
          return_aux=return_aux,
          return_pre_mixer=True,
          compact_router_aux=compact_router_aux,
          router_aux_mask=router_aux_mask,
          position_embeddings=pos_emb,
      )
      h_mixed, h_4stream = dec_out[0], dec_out[1]
      aux_list = dec_out[2] if return_aux else []
      if next_tokens is not None:
        next_tok = next_tokens
      else:
        next_tok = jnp.pad(decoder_input_tokens[:, 1:], ((0, 0), (0, 1)))
        if decoder_segment_ids is not None:
          same_seg = (decoder_segment_ids != 0) & (
              decoder_segment_ids == jnp.pad(decoder_segment_ids[:, 1:], ((0, 0), (0, 1)))
          )
          next_tok = jnp.where(same_seg, next_tok, 0)
      mtp_out = self.mtp(
          h_4stream,
          shard_batch(self.decoder.token_embedder(next_tok), self.sharding, "next_token_embeds"),
          positions=pos,
          position_embeddings=pos_emb,
          conv_mask=cmask,
          segment_ids=decoder_segment_ids,
          return_aux=return_aux,
          compact_router_aux=compact_router_aux,
          router_aux_mask=mtp_router_aux_mask if mtp_router_aux_mask is not None else router_aux_mask,
      )
      mtp_h, mtp_aux = mtp_out if return_aux else (mtp_out, None)
      mtp_logits = shard_batch(self.lm_head(mtp_h), self.sharding, "mtp_logits") if compute_logits else mtp_h
      logits = shard_batch(self.lm_head(h_mixed), self.sharding, "logits") if compute_logits else h_mixed
      if return_aux:
        aux_dict = {"layer_aux": aux_list, "mtp_aux": mtp_aux, "mtp_logits": mtp_logits}
        return (logits, aux_dict)
      return (logits, mtp_logits)

    out = self.decoder(
        decoder_input_tokens,
        decoder_positions,
        decoder_segment_ids,
        return_aux=return_aux,
        return_pre_mixer=return_hidden_states,
        compact_router_aux=compact_router_aux,
        router_aux_mask=router_aux_mask,
    )
    if defer_lm_head_to_loss and compute_logits and not return_hidden_states and not return_aux:
      return out
    if return_hidden_states or return_aux:
      first = shard_batch(self.lm_head(out[0]), self.sharding, "logits") if compute_logits else out[0]
      return (first, *out[1:])
    return shard_batch(self.lm_head(out), self.sharding, "logits") if compute_logits else out


def create_qwen3_8_flash_next_model(
    config: Any,
    mesh: Any = None,
    *,
    rngs: nnx.Rngs | None = None,
    quant_mode_str: str = "train",
    sharding: Sharding | None = None,
    **_: Any,
) -> Qwen3_8FlashNextModel:
  """Factory function creating a Qwen3_8FlashNextModel instance."""
  return Qwen3_8FlashNextModel(
      config=config,
      mesh=mesh,
      quant_mode=quant_mode_str,
      sharding=sharding or sharding_from_config(config),
      rngs=rngs or nnx.Rngs(params=0),
  )
