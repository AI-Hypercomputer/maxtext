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
"""Thin MaxText adapter for the Tokamax Gated Delta Net (`gated_delta_net`) kernel."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import functools
import importlib
import inspect
from typing import Any

import jax
from jax.ad_checkpoint import checkpoint_name
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from maxtext.common.common_types import Array

TOKAMAX_GDN_CHUNK_SIZE = 64
TOKAMAX_GDN_UNPACKED_CHUNK_SIZES = (16, 32, 64, 128, 256, 512)
TOKAMAX_GDN_PACKED_OR_SEQ_CP_CHUNK_SIZES = (16, 32, 64, 128)
TOKAMAX_GDN_RESIDUAL_CHECKPOINT_NAME = "gdn_chunk_states"
TOKAMAX_GDN_CP_RESIDUAL_CHECKPOINT_NAME = "gdn_cp_s_in"


def _tokamax_gdn_op() -> Callable[..., tuple[Array, Array | None]]:
  """Returns `tokamax.ops.gated_delta_net`, or raises a clear `ImportError`."""
  try:
    from tokamax import ops as tokamax_ops  # pylint: disable=import-outside-toplevel,g-import-not-at-top

    return tokamax_ops.gated_delta_net
  except (ImportError, AttributeError) as e:
    raise ImportError("use_tokamax_gdn=True requires a tokamax build providing `tokamax.ops.gated_delta_net`.") from e


@functools.lru_cache(maxsize=1)
def supports_fused_qkv() -> bool:
  """Returns whether `tokamax.ops.gated_delta_net` accepts fused 3D `qkv`."""
  try:
    params = inspect.signature(_tokamax_gdn_op()).parameters
    return "qkv" in params and "conv_weight" in params
  except (ImportError, TypeError, ValueError):
    return False


def _tokamax_tpu_gdn_op(*, chunk_size: int, two_pass_bf16: bool) -> Callable[..., tuple[Array, Array | None]]:
  """Returns a configured `tokamax.ops.tpu.GatedDeltaNet` op, or raises a clear `ImportError`."""
  try:
    from tokamax.ops import tpu as tokamax_tpu  # pylint: disable=import-outside-toplevel,g-import-not-at-top

    cfg = tokamax_tpu.GatedDeltaNetConfig(chunk_size=chunk_size, two_pass_bf16=two_pass_bf16)
    return tokamax_tpu.GatedDeltaNet(config=cfg)
  except (ImportError, AttributeError, TypeError) as e:
    raise ImportError(
        "gdn_two_pass_bf16=True requires a tokamax build providing "
        "`tokamax.ops.tpu.GatedDeltaNet` and `tokamax.ops.tpu.GatedDeltaNetConfig(two_pass_bf16=...)`."
    ) from e


def _tokamax_cp_metadata_cls() -> type[Any]:
  """Returns Tokamax KDA `ContextParallelMetadata`, or raises a clear `ImportError`."""
  for module_path in ("tokamax._src.ops.kda", "tokamax._src.ops.kda.cp_utils"):
    try:
      mod = importlib.import_module(module_path)
      return mod.ContextParallelMetadata
    except (ImportError, AttributeError):
      continue
  raise ImportError(
      "Sequence-sharded context parallelism with use_tokamax_gdn=True requires a tokamax build providing "
      "`ContextParallelMetadata` (`tokamax._src.ops.kda.ContextParallelMetadata`)."
  )


def _resolve_implementation(
    query: Array,
    implementation: str | Sequence[str] | None,
) -> Any:
  """Resolves the Tokamax GDN implementation strictly without TPU->XLA fallback."""
  if implementation is not None:
    return implementation
  host_backend = jax.default_backend()
  if pltpu.is_tpu_device():
    if host_backend != "tpu":
      raise NotImplementedError(
          "use_tokamax_gdn=True does not yet support offline CPU->TPU cross-compilation; "
          "run on TPU or set use_tokamax_gdn=False."
      )
    return "mosaic"
  backend = host_backend
  if not isinstance(query, jax.core.Tracer) and hasattr(query, "devices"):
    try:
      devs = query.devices()
      if devs:
        backend = next(iter(devs)).platform
    except Exception:  # pylint: disable=broad-exception-caught
      pass
  else:
    aval_sharding = getattr(getattr(query, "aval", None), "sharding", None)
    aval_mesh = getattr(aval_sharding, "mesh", None)
    abstract_device = getattr(aval_mesh, "abstract_device", None)
    if abstract_device is not None and getattr(abstract_device, "platform", None) is not None:
      backend = abstract_device.platform
  if backend == "tpu":
    if host_backend != "tpu":
      raise NotImplementedError(
          "use_tokamax_gdn=True does not yet support offline CPU->TPU cross-compilation; "
          "run on TPU or set use_tokamax_gdn=False."
      )
    return "mosaic"
  if backend == "cpu":
    return "xla"
  raise NotImplementedError(
      f"Tokamax GDN Mosaic kernel requires TPU (or CPU for reference tests), got backend={backend!r}."
  )


def _normalize_active_cp_axes(
    mesh: jax.sharding.Mesh | None,
    cp_axis: str | tuple[str, ...] | None,
    *,
    caller: str = "tokamax_chunk_gated_delta_rule",
) -> tuple[str, ...]:
  """Normalizes `cp_axis` and returns the active (`size > 1`) mesh axes."""
  if cp_axis is None:
    raw_axes: tuple[str, ...] = ()
  elif isinstance(cp_axis, str):
    raw_axes = (cp_axis,) if cp_axis else ()
  else:
    raw_axes = tuple(ax for ax in cp_axis if ax)
  if not raw_axes:
    return ()
  if mesh is None:
    raise ValueError(f"{caller} requires `mesh` when `cp_axis` is provided.")
  missing_axes = [ax for ax in raw_axes if ax not in mesh.axis_names]
  if missing_axes:
    raise ValueError(
        f"{caller} got cp_axis={raw_axes} with axes {tuple(missing_axes)} "
        f"missing from mesh.axis_names={mesh.axis_names}."
    )
  active_axes = tuple(ax for ax in raw_axes if int(mesh.shape[ax]) > 1)
  if len(active_axes) > 1:
    raise ValueError(
        f"{caller} supports at most one active sequence-CP mesh axis, got"
        f" {active_axes} with sizes"
        f" {tuple(int(mesh.shape[ax]) for ax in active_axes)}."
    )
  return active_axes


def tokamax_chunk_gated_delta_rule(
    query: Array,
    key: Array,
    value: Array,
    g: Array,
    b: Array,
    *,
    chunk_size: int = TOKAMAX_GDN_CHUNK_SIZE,
    initial_state: Array | None = None,
    output_final_state: bool = False,
    use_qk_norm_in_gdn: bool = True,
    compute_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    two_pass_bf16: bool = False,
    mesh: jax.sharding.Mesh | None = None,
    cp_axis: str | tuple[str, ...] | None = None,
    segment_ids: Array | None = None,
    residual_checkpoint_name: str | None = TOKAMAX_GDN_RESIDUAL_CHECKPOINT_NAME,
    cp_residual_checkpoint_name: str | None = TOKAMAX_GDN_CP_RESIDUAL_CHECKPOINT_NAME,
    implementation: str | Sequence[str] | None = None,
) -> tuple[Array, Array | None]:
  """Evaluates chunked Gated Delta Net via `tokamax.ops.gated_delta_net` in `[B, T, H, D]` layout.

  `g` is passed pre-activated in float32 (`use_gate_in_kernel=False`) so GSPMD/explicit sharding
  reduces `A_log`/`dt_bias` gradients outside `shard_map` and preserves padding `g = 0.0` masking.
  `b` is passed pre-sigmoid in its input dtype (`use_beta_sigmoid_in_kernel=True`) so the op computes
  `sigmoid(b.astype(float32))` internally and skips `base.GatedDeltaNet`'s effectful post-sigmoid
  `checkify.debug_check` under `jax.checkpoint` rematerialization.

  Args:
    query: Query tensor of shape `[B, T, H_QK, K]`.
    key: Key tensor of shape `[B, T, H_QK, K]`.
    value: Value tensor of shape `[B, T, H_V, V]`.
    g: Pre-activated natural-log decay gate of shape `[B, T, H_V]`.
    b: Pre-sigmoid beta logits of shape `[B, T, H_V]`.
    chunk_size: Chunk length (`(16, 32, 64, 128, 256, 512)` unpacked; `(16, 32, 64, 128)` packed or seq-CP).
    initial_state: Optional initial recurrent state `[B, H_V, K, V]`.
    output_final_state: Whether to return the final recurrent state.
    use_qk_norm_in_gdn: Whether to L2-normalize `query` and `key` inside the kernel.
    compute_dtype: Compute dtype for `(query, key, value)` and returned `final_state`.
    two_pass_bf16: Whether to enable two-pass `bfloat16` triangular inversion on Mosaic TPU.
    mesh: Active JAX `Mesh` when `cp_axis` is provided.
    cp_axis: Sequence context-parallel mesh axis name(s).
    segment_ids: Optional `[B, T]` packed document segment IDs (`<= 0` for padding).
    residual_checkpoint_name: `jax.ad_checkpoint.checkpoint_name` tag for chunk state residuals.
    cp_residual_checkpoint_name: `jax.ad_checkpoint.checkpoint_name` tag for sequence-CP incoming state.
    implementation: Optional explicit Tokamax backend override (`"mosaic"` or `"xla"`).

  Returns:
    `(output, final_state)` with `output` matching `query.dtype` and `final_state` in `compute_dtype` (or `None`).
  """
  active_cp_axes = _normalize_active_cp_axes(mesh, cp_axis)
  cp_enabled = len(active_cp_axes) == 1
  if cp_enabled:
    if initial_state is not None:
      raise NotImplementedError("tokamax_chunk_gated_delta_rule sequence-CP does not support `initial_state`.")
    if output_final_state:
      raise NotImplementedError("tokamax_chunk_gated_delta_rule sequence-CP does not support `output_final_state=True`.")

  allowed_chunk_sizes = (
      TOKAMAX_GDN_PACKED_OR_SEQ_CP_CHUNK_SIZES
      if (segment_ids is not None or cp_enabled)
      else TOKAMAX_GDN_UNPACKED_CHUNK_SIZES
  )
  if isinstance(chunk_size, bool) or chunk_size not in allowed_chunk_sizes:
    mode_desc = "packed or sequence-CP " if (segment_ids is not None or cp_enabled) else ""
    raise NotImplementedError(
        f"tokamax_chunk_gated_delta_rule {mode_desc}requires chunk_size in {allowed_chunk_sizes}, got {chunk_size}."
    )
  seq_len = query.shape[1]
  if seq_len % chunk_size != 0:
    raise ValueError(
        f"tokamax_chunk_gated_delta_rule requires sequence length ({seq_len}) to be divisible by "
        f"chunk_size ({chunk_size})."
    )
  if segment_ids is not None and segment_ids.shape != query.shape[:2]:
    raise ValueError(
        f"tokamax_chunk_gated_delta_rule requires segment_ids shape {query.shape[:2]}, got {segment_ids.shape}."
    )

  gated_delta_net = _tokamax_gdn_op()
  initial_dtype = query.dtype
  query_c = query.astype(compute_dtype)
  key_c = key.astype(compute_dtype)
  value_c = value.astype(compute_dtype)
  g_f32 = g.astype(jnp.float32)
  segment_ids_i32 = segment_ids.astype(jnp.int32) if segment_ids is not None else None
  resolved_impl = _resolve_implementation(query_c, implementation)

  if cp_enabled and resolved_impl == "mosaic" and (query.shape[-1] % 128 != 0 or value.shape[-1] % 128 != 0):
    raise NotImplementedError(
        "Tokamax GDN Mosaic sequence-CP requires key and value head dimensions to be multiples of 128, "
        f"got head_k_dim={query.shape[-1]}, head_v_dim={value.shape[-1]}."
    )

  cp_metadata = None
  if cp_enabled:
    assert mesh is not None
    cp_meta_cls = _tokamax_cp_metadata_cls()
    cp_metadata = cp_meta_cls(
        mesh=mesh,
        axis_name=active_cp_axes[0],
        cp_residual_checkpoint_name=cp_residual_checkpoint_name,
    )

  call_kwargs = {
      "query": query_c,
      "key": key_c,
      "value": value_c,
      "gate": g_f32,
      "beta": b,
      "initial_state": initial_state,
      "output_final_state": output_final_state,
      "use_qk_l2norm": use_qk_norm_in_gdn,
      "use_gate_in_kernel": False,
      "use_beta_sigmoid_in_kernel": True,
      "chunk_size": chunk_size,
      "segment_ids": segment_ids_i32,
      "context_parallel_metadata": cp_metadata,
      "residual_checkpoint_name": residual_checkpoint_name,
  }

  if two_pass_bf16 and resolved_impl == "mosaic":
    mosaic_op = _tokamax_tpu_gdn_op(chunk_size=chunk_size, two_pass_bf16=True)
    out, final_state = mosaic_op(**call_kwargs)
  else:
    out, final_state = gated_delta_net(**call_kwargs, implementation=resolved_impl)

  if out.dtype != initial_dtype:
    out = out.astype(initial_dtype)
  if final_state is not None and final_state.dtype != compute_dtype:
    final_state = final_state.astype(compute_dtype)
  # `base.GatedDeltaNet._fwd` ("xla") ignores `residual_checkpoint_name`; tag `(out, final_state)` here to match
  # `PallasMosaicTpuGatedDeltaNet._tag_gdn_residuals` ("mosaic"), which also tags outputs alongside `GdnResiduals`.
  if residual_checkpoint_name is not None and resolved_impl == "xla":
    out = checkpoint_name(out, residual_checkpoint_name)
    if final_state is not None:
      final_state = checkpoint_name(final_state, residual_checkpoint_name)
  return out, final_state


def tokamax_fused_gated_delta_rule(
    qkv: Array,
    conv_weight: Array,
    a: Array,
    b: Array,
    a_log: Array,
    delta_time_bias: Array,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_bias: Array | None = None,
    chunk_size: int = TOKAMAX_GDN_CHUNK_SIZE,
    use_qk_norm_in_gdn: bool = True,
    compute_dtype: Any = jnp.bfloat16,
    two_pass_bf16: bool = False,
    mesh: jax.sharding.Mesh | None = None,
    cp_axis: str | tuple[str, ...] | None = None,
    segment_ids: Array | None = None,
    residual_checkpoint_name: str | None = TOKAMAX_GDN_RESIDUAL_CHECKPOINT_NAME,
    cp_residual_checkpoint_name: (
        str | None
    ) = TOKAMAX_GDN_CP_RESIDUAL_CHECKPOINT_NAME,
    implementation: str | Sequence[str] | None = None,
) -> tuple[Array, Array | None]:
  """Fused 3D `qkv` + causal `conv1d` + in-kernel gate Tokamax GDN wrapper.

  Passing 3D `qkv` `[B, T, C_QKV]` directly enables Tokamax `native_aliased_qkv`
  in both forward and backward (eliminating 4D `q/k/v` split/reshape and
  backward SparseCore `T(8,128)` `dq/dk/dv` format copies) and fuses depthwise
  causal conv1d + SiLU + gate activation inside Tokamax.

  Args:
    qkv: Pre-conv 3D QKV tensor of shape `(B, T, C_QKV)`.
    conv_weight: Depthwise causal conv1d kernel of shape `(W, C_QKV)`.
    a: Pre-gate projection tensor of shape `(B, T, H_v)`.
    b: Pre-sigmoid beta projection tensor of shape `(B, T, H_v)`.
    a_log: Log decay scale parameter of shape `(H_v,)`.
    delta_time_bias: Gate time bias parameter of shape `(H_v,)`.
    num_k_heads: Number of key/query heads `H_k`.
    num_v_heads: Number of value heads `H_v`.
    head_k_dim: Key/query head dimension `D_k`.
    head_v_dim: Value head dimension `D_v`.
    conv_bias: Optional conv1d bias of shape `(C_QKV,)`.
    chunk_size: Recurrent chunk size `BT`.
    use_qk_norm_in_gdn: Whether to apply L2 normalization to Q and K in-kernel.
    compute_dtype: Activation compute dtype (e.g., `jnp.bfloat16`).
    two_pass_bf16: Whether to enable two-pass bf16 precision in Mosaic TPU.
    mesh: Optional JAX device mesh when running under sequence CP.
    cp_axis: Optional context-parallel mesh axis name(s).
    segment_ids: Optional packed segment IDs of shape `(B, T)`.
    residual_checkpoint_name: `checkpoint_name` tag for chunk state residuals.
    cp_residual_checkpoint_name: `checkpoint_name` tag for CP boundary state.
    implementation: Optional explicit Tokamax backend override.

  Returns:
    `(output, final_state)` with `output` matching `qkv.dtype` and
    `final_state` in `compute_dtype` (or `None`).
  """
  active_cp_axes = _normalize_active_cp_axes(
      mesh, cp_axis, caller="tokamax_fused_gated_delta_rule"
  )
  cp_enabled = len(active_cp_axes) == 1

  allowed_chunk_sizes = (
      TOKAMAX_GDN_PACKED_OR_SEQ_CP_CHUNK_SIZES
      if (segment_ids is not None or cp_enabled)
      else TOKAMAX_GDN_UNPACKED_CHUNK_SIZES
  )
  if isinstance(chunk_size, bool) or chunk_size not in allowed_chunk_sizes:
    mode_desc = (
        "packed or sequence-CP "
        if (segment_ids is not None or cp_enabled)
        else ""
    )
    raise NotImplementedError(
        f"tokamax_fused_gated_delta_rule {mode_desc}requires chunk_size in"
        f" {allowed_chunk_sizes}, got {chunk_size}."
    )
  seq_len = qkv.shape[1]
  if seq_len % chunk_size != 0:
    raise ValueError(
        f"tokamax_fused_gated_delta_rule requires sequence length ({seq_len})"
        f" to be divisible by chunk_size ({chunk_size})."
    )
  if segment_ids is not None and segment_ids.shape != qkv.shape[:2]:
    raise ValueError(
        "tokamax_fused_gated_delta_rule requires segment_ids shape"
        f" {qkv.shape[:2]}, got {segment_ids.shape}."
    )

  gated_delta_net = _tokamax_gdn_op()
  initial_dtype = qkv.dtype
  qkv_c = qkv.astype(compute_dtype)
  conv_w_f32 = conv_weight.astype(jnp.float32)
  conv_b_f32 = conv_bias.astype(jnp.float32) if conv_bias is not None else None
  a_c = a.astype(compute_dtype)
  b_c = b.astype(compute_dtype)
  a_log_f32 = a_log.astype(jnp.float32)
  dt_bias_f32 = delta_time_bias.astype(jnp.float32)
  segment_ids_i32 = (
      segment_ids.astype(jnp.int32) if segment_ids is not None else None
  )
  resolved_impl = _resolve_implementation(qkv_c, implementation)

  if (
      cp_enabled
      and resolved_impl == "mosaic"
      and (head_k_dim % 128 != 0 or head_v_dim % 128 != 0)
  ):
    raise NotImplementedError(
        "Tokamax GDN Mosaic sequence-CP requires key and value head dimensions"
        f" to be multiples of 128, got head_k_dim={head_k_dim},"
        f" head_v_dim={head_v_dim}."
    )

  cp_metadata = None
  if cp_enabled:
    assert mesh is not None
    cp_meta_cls = _tokamax_cp_metadata_cls()
    cp_metadata = cp_meta_cls(
        mesh=mesh,
        axis_name=active_cp_axes[0],
        cp_residual_checkpoint_name=cp_residual_checkpoint_name,
    )

  call_kwargs = {
      "query": None,
      "key": None,
      "value": None,
      "qkv": qkv_c,
      "num_k_heads": num_k_heads,
      "num_v_heads": num_v_heads,
      "head_k_dim": head_k_dim,
      "head_v_dim": head_v_dim,
      "conv_weight": conv_w_f32,
      "conv_bias": conv_b_f32,
      "gate": a_c,
      "a_log": a_log_f32,
      "delta_time_bias": dt_bias_f32,
      "beta": b_c,
      "initial_state": None,
      "output_final_state": False,
      "use_qk_l2norm": use_qk_norm_in_gdn,
      "use_gate_in_kernel": True,
      "use_beta_sigmoid_in_kernel": True,
      "chunk_size": chunk_size,
      "segment_ids": segment_ids_i32,
      "context_parallel_metadata": cp_metadata,
      "residual_checkpoint_name": residual_checkpoint_name,
  }

  if two_pass_bf16 and resolved_impl == "mosaic":
    mosaic_op = _tokamax_tpu_gdn_op(chunk_size=chunk_size, two_pass_bf16=True)
    out, final_state = mosaic_op(**call_kwargs)
  else:
    out, final_state = gated_delta_net(
        **call_kwargs, implementation=resolved_impl
    )

  if out.dtype != initial_dtype:
    out = out.astype(initial_dtype)
  if final_state is not None and final_state.dtype != compute_dtype:
    final_state = final_state.astype(compute_dtype)
  if residual_checkpoint_name is not None and resolved_impl == "xla":
    out = checkpoint_name(out, residual_checkpoint_name)
    if final_state is not None:
      final_state = checkpoint_name(final_state, residual_checkpoint_name)
  return out, final_state
