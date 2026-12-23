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

"""Shared attention kernel dispatcher for m3 models.

Models resolve a frozen `AttentionKernel` descriptor from `(config, sharding)`
once at construction and invoke it during `__call__`:

    self.attention_kernel = kernels.attention_from_config(config, self.sharding)
    ...
    out = self.attention_kernel(query, key, value, segment_ids=..., positions=...)

Resolving `PartitionSpec` axes from `Sharding` at construction avoids reading
`jax.typeof(x).sharding` at trace time, which reports replicated `P(None, ...)`
on `Auto` mesh axes inside `jax.jit` and `ScannedLayers`. Because
`AttentionKernel` and `SplashConfig` are frozen dataclasses, Flax NNX treats
them as static module attributes across `nnx.split`, `nnx.merge`, `jax.jit`,
and layer scan transforms.

vLLM serving (`attention` in `PAGED_ATTENTION_MODES`) resolves a
`PagedAttentionKernel` through the same `attention_from_config`; models call
it with the external paged KV cache the runner owns.

Note: `KernelBackend.TOKAMAX` (`"tokamax"`) routes to upstream
`tokamax.dot_product_attention`, whereas `KernelBackend.SPLASH` (`"splash"`) bridges
`maxtext.kernels.tokamax_splash_attention` for `tpu7x` `SEQ_MINOR`, `max_logit_value`,
and 2x GQA head stacking until those experimental `_src` features are exposed in
PyPI `tokamax`'s public API.
"""

from collections.abc import Collection
import contextlib
import dataclasses
import enum
import functools
import importlib
import inspect
import logging
import math
import os
import re
import sys
from typing import Any, Literal

import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from maxtext.m3.core.sharding import (
    PAGED_ATTENTION_MODES,
    DefaultSharding,
    MeshAxes,
    Sharding,
    TensorType,
)


class KernelBackend(enum.StrEnum):
  """Supported m3 attention kernel dispatch backends."""

  AUTO = "auto"
  JAX = "jax"
  TOKAMAX = "tokamax"
  SPLASH = "splash"
  CUDNN = "cudnn"


VALID_KERNEL_BACKENDS: tuple[str, ...] = tuple(b.value for b in KernelBackend)
AttentionBackend = Literal["auto", "jax", "xla", "tokamax", "splash", "cudnn"] | KernelBackend

_SPLASH_TILE_ALIGNMENT = 128
_VALID_ATTENTION_MODES = (
    ("dot_product", "flash", "autoselected", "cudnn_flash_te") + VALID_KERNEL_BACKENDS + ("xla",) + PAGED_ATTENTION_MODES
)
_VALID_ATTENTION_TYPES = ("global", "local_sliding", "mla")
_VALID_QKV_LAYOUTS = ("HEAD_DIM_MINOR", "SEQ_MINOR")
_LEGACY_BACKEND_ALIASES: dict[str, KernelBackend] = {
    "autoselected": KernelBackend.AUTO,
    "dot_product": KernelBackend.JAX,
    "legacy": KernelBackend.JAX,
    "xla": KernelBackend.JAX,
    "flash": KernelBackend.SPLASH,
    "cudnn_flash_te": KernelBackend.CUDNN,
}


def _cfg_attr(source: Any, name: str, default: Any = None) -> Any:
  """Reads an attribute from `source` without triggering config-fallback lint on optional test namespaces."""
  if source is None:
    return default
  val = getattr(source, name, None)
  return default if val is None else val


_logger = logging.getLogger(__name__)
_LOGGED_KERNEL_DISPATCHES: set[str] = set()

_ROOT_PKG = (__package__ or __name__.rpartition(".")[0]).rsplit(".m3.", 1)[0]
_UPSTREAM_SPLASH_KERNEL_MOD = "tokamax._src.ops.splash_attention.splash_attention_kernel"
_UPSTREAM_SPLASH_MASK_MOD = "tokamax._src.ops.splash_attention.splash_attention_mask"
_VENDORED_SPLASH_KERNEL_MOD = f"{_ROOT_PKG}.kernels.tokamax_splash_attention.splash_attention_kernel"
_VENDORED_SPLASH_MASK_MOD = f"{_ROOT_PKG}.kernels.tokamax_splash_attention.splash_attention_mask"

_UPSTREAM_SPLASH_GUARD_MODS = (
    "tokamax",
    "tokamax._src.ops.splash_attention",
    _UPSTREAM_SPLASH_KERNEL_MOD,
    _UPSTREAM_SPLASH_MASK_MOD,
)
_VENDORED_SPLASH_GUARD_MODS = (
    f"{_ROOT_PKG}.kernels.tokamax_splash_attention",
    _VENDORED_SPLASH_KERNEL_MOD,
    _VENDORED_SPLASH_MASK_MOD,
    "maxtext.kernels.tokamax_splash_attention",
    "maxtext.kernels.tokamax_splash_attention.splash_attention_kernel",
    "maxtext.kernels.tokamax_splash_attention.splash_attention_mask",
)


def log_kernel_dispatch(key: str, message: str) -> None:
  """Logs a resolved kernel backend once per process at trace time."""
  if key not in _LOGGED_KERNEL_DISPATCHES:
    _LOGGED_KERNEL_DISPATCHES.add(key)
    _logger.info("[m3.kernels] %s", message)


_log_kernel_dispatch = log_kernel_dispatch


def _any_module_disabled(mod_names: tuple[str, ...]) -> bool:
  """Returns True if any module name in `mod_names` is explicitly disabled via `sys.modules[name] = None`."""
  return any(name in sys.modules and sys.modules[name] is None for name in mod_names)


@functools.lru_cache(maxsize=4)
def _build_stacked_gqa_mask_cls(mtk_mask: Any) -> type[Any]:
  """Constructs and caches `_StackedGQAMask` bound to a specific Splash mask module."""

  class _StackedGQAMask(mtk_mask._ComputableMask):  # pylint: disable=protected-access
    """Computable mask for 2x query-head sequence folding (`q_idx // group_size` token mapping)."""

    group_size: int
    is_causal: bool
    sliding_window: int | None

    def __init__(
        self,
        shape: tuple[int, int],
        *,
        group_size: int = 2,
        is_causal: bool = True,
        sliding_window: int | None = None,
        shard_count: int = 1,
    ):
      self.group_size = int(group_size)
      self.is_causal = bool(is_causal)
      self.sliding_window = None if sliding_window is None else int(sliding_window)
      self._shard_count_val = int(shard_count)

      def mask_fn(q_ids, kv_ids):
        orig_q = q_ids // self.group_size
        allowed = (orig_q >= kv_ids) if self.is_causal else ((orig_q >= 0) & (kv_ids >= 0))
        if self.sliding_window is not None:
          left = self.sliding_window - 1
          right = 0 if self.is_causal else (self.sliding_window - 1)
          allowed = allowed & ((orig_q - left) <= kv_ids) & (kv_ids <= (orig_q + right))
        return allowed

      super().__init__(shape=shape, mask_function=mask_fn, shard_count=shard_count)

    def __eq__(self, other: object) -> bool:
      return (
          isinstance(other, _StackedGQAMask)
          and self.shape == other.shape
          and self.group_size == other.group_size
          and self.is_causal == other.is_causal
          and self.sliding_window == other.sliding_window
          and self._shard_count_val == other._shard_count_val
      )

    def __bool__(self) -> bool:
      return True

    def __hash__(self) -> int:
      return hash(
          (
              type(self),
              self.shape,
              self.group_size,
              self.is_causal,
              self.sliding_window,
              self._shard_count_val,
          )
      )

  return _StackedGQAMask


def _import_splash_pair() -> tuple[Any, Any, bool]:
  """Imports Splash `(kernel_mod, mask_mod, is_upstream)`, preferring upstream Tokamax."""
  if not _any_module_disabled(_UPSTREAM_SPLASH_GUARD_MODS):
    try:
      mtk_splash = importlib.import_module(_UPSTREAM_SPLASH_KERNEL_MOD)
      mtk_mask = importlib.import_module(_UPSTREAM_SPLASH_MASK_MOD)
      _log_kernel_dispatch("splash_upstream", f"Splash Attention resolved to upstream {_UPSTREAM_SPLASH_KERNEL_MOD}")
      return mtk_splash, mtk_mask, True
    except ImportError:
      pass
  if _any_module_disabled(_VENDORED_SPLASH_GUARD_MODS):
    raise ImportError("Tokamax Splash attention modules are disabled in sys.modules.")
  mtk_splash = importlib.import_module(_VENDORED_SPLASH_KERNEL_MOD)
  mtk_mask = importlib.import_module(_VENDORED_SPLASH_MASK_MOD)
  _log_kernel_dispatch("splash_vendored", f"Splash Attention fell back to vendored {_VENDORED_SPLASH_KERNEL_MOD}")
  return mtk_splash, mtk_mask, False


def _import_splash() -> tuple[Any, Any, type[Any]]:
  """Lazily imports Tokamax Pallas Splash attention modules and builds `_StackedGQAMask`."""
  mtk_splash, mtk_mask, _ = _import_splash_pair()
  return mtk_splash, mtk_mask, _build_stacked_gqa_mask_cls(mtk_mask)


def splash_modules() -> tuple[Any, Any]:
  """Returns the active `(splash_attention_kernel, splash_attention_mask)` modules, preferring upstream Tokamax."""
  mtk_splash, mtk_mask, _ = _import_splash_pair()
  return mtk_splash, mtk_mask


def splash_is_upstream() -> bool:
  """Returns True when `splash_modules()` resolves to upstream `tokamax._src.ops.splash_attention`."""
  try:
    _, _, is_upstream = _import_splash_pair()
    return is_upstream
  except ImportError:
    return False


def largest_splash_block(seq_len: int, max_block: int = 512) -> int:
  """Returns the largest 128-aligned block size <= `max_block` that evenly divides `seq_len`."""
  if seq_len < _SPLASH_TILE_ALIGNMENT or seq_len % _SPLASH_TILE_ALIGNMENT != 0:
    raise ValueError(f"Splash sequence length must be a positive multiple of {_SPLASH_TILE_ALIGNMENT}; got {seq_len}.")
  cap = min(int(max_block), int(seq_len))
  for candidate in range((cap // _SPLASH_TILE_ALIGNMENT) * _SPLASH_TILE_ALIGNMENT, 0, -_SPLASH_TILE_ALIGNMENT):
    if seq_len % candidate == 0:
      return candidate
  return _SPLASH_TILE_ALIGNMENT


def _import_tokamax(*, required: bool = False) -> Any | None:
  """Lazily imports the optional `tokamax` package when requested."""
  if "tokamax" in sys.modules and sys.modules["tokamax"] is None:
    if required:
      raise ImportError("KernelBackend 'tokamax' requested, but 'tokamax' is disabled in sys.modules.")
    return None
  try:
    return importlib.import_module("tokamax")
  except ImportError as exc:
    if required:
      raise ImportError("KernelBackend 'tokamax' requested, but 'tokamax' package is not installed.") from exc
    return None


def splash_available() -> bool:
  """Returns True when either upstream or vendored Tokamax Splash attention can be imported."""
  try:
    _import_splash_pair()
    return True
  except ImportError:
    return False


def tokamax_available() -> bool:
  """Returns True when the `tokamax` package can be imported."""
  return _import_tokamax(required=False) is not None


def _tokamax_cross_compile_enabled() -> bool:
  """Returns True when Tokamax cross-compilation is explicitly enabled for AOT lowering on non-TPU hosts."""
  if not tokamax_available():
    return False
  try:
    cfg = importlib.import_module("tokamax._src.config")
    return bool(cfg.cross_compile.value)
  except Exception:  # pylint: disable=broad-exception-caught
    return False


def _tokamax_tpu_op_supported(mesh: Any = None) -> bool:
  """Returns True when Tokamax Op TPU lowering can run (TPU mesh with live TPU backend or cross_compile)."""
  if not is_tpu_mesh(mesh):
    return False
  return jax.default_backend() == "tpu" or _tokamax_cross_compile_enabled()


def _parse_tpu_generation(device_kind: str) -> int | None:
  """Parses a TPU generation integer from a JAX `device_kind` string (e.g. 'TPU v4', 'TPU7x')."""
  match = re.search(r"tpu[\s_-]*v?(\d+)", device_kind.lower())
  return int(match.group(1)) if match else None


def _tpu_generation_at_least(min_gen: int, mesh: Any = None) -> bool:
  """Returns True when the live TPU or virtual AOT TPU mesh generation is at least `min_gen`.

  On a live TPU backend, fails closed (`False` with a warning) if `pltpu.get_tpu_info()` fails.
  On non-TPU backends (e.g. CPU AOT compilation or unit-test mocks), parses `device_kind` from the
  active mesh when present and intentionally defaults to `True` (logging a one-time warning) when
  the mesh carries no parseable TPU generation string so unannotated AOT meshes targeting modern
  TPUs are not silently downgraded.
  """
  if jax.default_backend() == "tpu":
    try:
      from jax.experimental.pallas import tpu as pltpu  # pylint: disable=import-outside-toplevel

      return int(pltpu.get_tpu_info().generation) >= min_gen
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if "tpu_gen_live_query_failed" not in _LOGGED_KERNEL_DISPATCHES:
        _LOGGED_KERNEL_DISPATCHES.add("tpu_gen_live_query_failed")
        _logger.warning(
            "[m3.kernels] Failed to query live TPU generation via pltpu.get_tpu_info(); assuming < %d: %s",
            min_gen,
            exc,
        )
      return False
  active_mesh = _active_mesh_or_none(mesh)
  if active_mesh is not None:
    devices = active_mesh.devices if isinstance(active_mesh, jax.sharding.Mesh) else None
    if devices is not None and getattr(devices, "size", 0) > 0:
      sample = devices.flat[0]
    else:
      sample = getattr(active_mesh, "abstract_device", None)
    kind = getattr(sample, "device_kind", None)
    if isinstance(kind, str) and kind:
      parsed = _parse_tpu_generation(kind)
      if parsed is not None:
        return parsed >= min_gen
  warn_key = f"tpu_gen_unannotated_default_{min_gen}"
  if warn_key not in _LOGGED_KERNEL_DISPATCHES:
    _LOGGED_KERNEL_DISPATCHES.add(warn_key)
    _logger.warning(
        "[m3.kernels] Active non-TPU mesh has no parseable TPU generation; defaulting _tpu_generation_at_least(%d) to True.",
        min_gen,
    )
  return True


_REQUIRED_NATIVE_GDN_PARAMS = frozenset(
    {
        "query",
        "key",
        "value",
        "gate",
        "beta",
        "initial_state",
        "output_final_state",
        "use_qk_l2norm",
        "use_gate_in_kernel",
        "use_beta_sigmoid_in_kernel",
        "chunk_size",
        "segment_ids",
        "context_parallel_metadata",
        "residual_checkpoint_name",
        "implementation",
    }
)


@functools.lru_cache(maxsize=4)
def _native_gdn_supports_signature(gdn_fn: Any) -> bool:
  """Returns True when `gdn_fn` matches natural-layout `tokamax.ops.gated_delta_net`."""
  try:
    params = inspect.signature(gdn_fn).parameters
  except (TypeError, ValueError):
    return False
  if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
    return True
  return _REQUIRED_NATIVE_GDN_PARAMS.issubset(params)


def tokamax_gdn_available() -> bool:
  """Returns True when upstream exposes `tokamax.ops.gated_delta_net`."""
  if _any_module_disabled(("tokamax", "tokamax.ops", "tokamax._src.ops.kda", "tokamax._src.ops.kda.api")):
    return False
  tk = _import_tokamax(required=False)
  if tk is None:
    return False
  gdn_fn = getattr(getattr(tk, "ops", None), "gated_delta_net", None)
  return callable(gdn_fn) and _native_gdn_supports_signature(gdn_fn)


def _tokamax_gdn_cp_supported() -> bool:
  """Returns True when `tokamax_gdn` can resolve `ContextParallelMetadata` for sequence-CP."""
  from maxtext.kernels.attention import tokamax_gdn  # pylint: disable=import-outside-toplevel

  try:
    cp_cls = tokamax_gdn._tokamax_cp_metadata_cls()  # pylint: disable=protected-access
    params = inspect.signature(cp_cls).parameters
  except (ImportError, TypeError, ValueError):
    return False
  return "cp_residual_checkpoint_name" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def tokamax_gmm_v2_available() -> bool:
  """Returns True when upstream `tokamax.ragged_dot` exposes `mosaic_tpu_v2`."""
  # `mosaic_tpu_v2` delegates to `tokamax._src.ops.gmm_v2`, so disabling those modules also disables it.
  if _any_module_disabled(
      (
          "tokamax",
          "tokamax._src.ops.ragged_dot",
          "tokamax._src.ops.ragged_dot.api",
          "tokamax._src.ops.gmm_v2",
          "tokamax._src.ops.gmm_v2.gmm_v2",
          "tokamax._src.ops.gmm_v2.tgmm_v2",
      )
  ):
    return False
  tk = _import_tokamax(required=False)
  if tk is None or not hasattr(tk, "ragged_dot") or not hasattr(tk, "RaggedDotGroupSizes"):
    return False
  try:
    rd_api = importlib.import_module("tokamax._src.ops.ragged_dot.api")
    return "mosaic_tpu_v2" in getattr(rd_api, "IMPLEMENTATIONS", {})
  except ImportError:
    return False


def tokamax_linear_ce_available() -> bool:
  """Returns True when upstream `tokamax.linear_softmax_cross_entropy_loss` is importable."""
  if _any_module_disabled(
      (
          "tokamax",
          "tokamax._src.ops.linear_softmax_cross_entropy_loss",
          "tokamax._src.ops.linear_softmax_cross_entropy_loss.api",
      )
  ):
    return False
  tk = _import_tokamax(required=False)
  return tk is not None and hasattr(tk, "linear_softmax_cross_entropy_loss")


def parse_kernel_backend(
    backend: str | KernelBackend,
    *,
    allow_legacy_aliases: bool = False,
) -> KernelBackend:
  """Validates and converts `backend` into a canonical `KernelBackend` enum value."""
  if isinstance(backend, KernelBackend):
    return backend
  if not isinstance(backend, str):
    raise ValueError(f"Kernel backend must be a string or KernelBackend; got {backend!r}.")
  normalized = backend.strip().lower()
  if normalized in VALID_KERNEL_BACKENDS:
    return KernelBackend(normalized)
  if allow_legacy_aliases and normalized in _LEGACY_BACKEND_ALIASES:
    return _LEGACY_BACKEND_ALIASES[normalized]
  raise ValueError(f"Unknown kernel backend {backend!r}; expected one of {VALID_KERNEL_BACKENDS}.")


_KNOWN_MESH_AXIS_NAMES = frozenset(
    {
        "data",
        "fsdp",
        "fsdp_transpose",
        "expert",
        "context",
        "stage",
        "tensor",
        "tensor_sequence",
    }
)


def mesh_axis_names(axes: MeshAxes) -> tuple[str, ...]:
  """Normalizes one `PartitionSpec` entry into a tuple of mesh axis names."""
  if axes is None:
    return ()
  return (axes,) if isinstance(axes, str) else tuple(axes)


def resolve_mesh_axes(mesh: Any, axes: MeshAxes) -> MeshAxes:
  """Filters standard m3 mesh axes to `mesh.axis_names` (and size > 1 on Explicit meshes)."""
  present = set(getattr(mesh, "axis_names", ()))
  axis_types = tuple(getattr(mesh, "axis_types", ()))
  explicit = bool(axis_types) and all(t == jax.sharding.AxisType.Explicit for t in axis_types)
  shape = getattr(mesh, "shape", None)
  kept: list[str] = []
  for name in mesh_axis_names(axes):
    if name in present:
      if explicit and shape is not None and int(shape[name]) <= 1:
        continue
      kept.append(name)
    elif name not in _KNOWN_MESH_AXIS_NAMES:
      raise ValueError(f"Unknown mesh axis {name!r}; active mesh axes are {tuple(getattr(mesh, 'axis_names', ()))}.")
  if not kept:
    return None
  return kept[0] if len(kept) == 1 else tuple(kept)


def ensure_explicit_spec(x: jax.Array | None, spec: P | None, mesh: Any) -> jax.Array | None:
  """Reshards `x` to `spec` on `Explicit` meshes when `shard_map` or explicit ops require matching specs."""
  if x is None or spec is None:
    return x
  axis_types = tuple(getattr(mesh, "axis_types", ()))
  if not axis_types or any(t != jax.sharding.AxisType.Explicit for t in axis_types):
    return x
  cur_sharding = jax.typeof(x).sharding
  if hasattr(cur_sharding, "spec") and cur_sharding.spec == spec:
    return x
  return jax.sharding.reshard(x, spec)


def mesh_axis_size(mesh: Any, axes: MeshAxes) -> int:
  """Returns the product of shard counts across `axes` on `mesh`."""
  resolved = resolve_mesh_axes(mesh, axes)
  return math.prod(int(mesh.shape[name]) for name in mesh_axis_names(resolved))


def _active_mesh_or_none(mesh: Any = None) -> Any | None:
  """Returns `mesh` if provided and non-empty, else the active abstract or concrete JAX mesh."""
  if mesh is not None and not getattr(mesh, "empty", False):
    return mesh
  abstract_mesh = jax.sharding.get_abstract_mesh()
  if not abstract_mesh.empty:
    return abstract_mesh
  try:
    concrete_mesh = jax.sharding.get_mesh()
  except ValueError:
    concrete_mesh = None
  if concrete_mesh is not None and not getattr(concrete_mesh, "empty", False):
    return concrete_mesh
  return None


def mesh_in_scope() -> Any:
  """Returns the active abstract or concrete JAX mesh, raising if none is set."""
  mesh = _active_mesh_or_none()
  if mesh is not None:
    return mesh
  raise ValueError(
      "Fused kernels run under jax.shard_map and require an active mesh; "
      "call inside `with jax.set_mesh(mesh):` or `with mesh:`."
  )


def normalize_broadcast_spec(
    spec: P | None,
    shape: tuple[int, ...],
    mesh: Any = None,
    *,
    allow_unaligned_fallback: bool = False,
) -> P | None:
  """Normalizes `spec` for `shape` so singleton (`dim == 1`) or absent mesh dims become replicated `None`."""
  if spec is None:
    return None
  active_mesh = _active_mesh_or_none(mesh)
  ndim = len(shape)
  raw_axes = tuple(spec)
  padded_axes = raw_axes[:ndim] + (None,) * max(0, ndim - len(raw_axes))
  normalized: list[MeshAxes] = []
  for dim_size, axis in zip(shape, padded_axes):
    resolved_axis = resolve_mesh_axes(active_mesh, axis) if active_mesh is not None else axis
    if resolved_axis is None or int(dim_size) <= 1:
      normalized.append(None)
      continue
    if allow_unaligned_fallback and active_mesh is not None:
      shards = mesh_axis_size(active_mesh, resolved_axis)
      if int(dim_size) % shards != 0:
        normalized.append(None)
        continue
    normalized.append(resolved_axis)
  return P(*normalized)


def normalize_broadcast_sharding(
    x: jax.Array | None,
    spec: P | None = None,
    mesh: Any = None,
    *,
    target_shape: tuple[int, ...] | None = None,
    allow_unaligned_fallback: bool = False,
) -> jax.Array | None:
  """Normalizes singleton/replicated sharding on `x` (and optionally broadcasts to `target_shape`)."""
  if x is None:
    return None
  active_mesh = _active_mesh_or_none(mesh)
  effective_spec = spec
  if effective_spec is None:
    cur_sharding = jax.typeof(x).sharding
    effective_spec = getattr(cur_sharding, "spec", None)

  if target_shape is not None and x.shape != target_shape:
    if x.ndim > len(target_shape):
      raise ValueError(f"Cannot broadcast shape {x.shape} to lower-rank target_shape {target_shape}.")
    rank_pad = len(target_shape) - x.ndim
    aligned_shape = (1,) * rank_pad + x.shape
    for src_dim, dst_dim in zip(aligned_shape, target_shape):
      if src_dim not in (1, dst_dim):
        raise ValueError(f"Shape {x.shape} is not broadcast-compatible with target_shape {target_shape}.")
    if rank_pad > 0:
      x = jnp.reshape(x, aligned_shape)
    if effective_spec is not None and active_mesh is not None:
      pre_spec = normalize_broadcast_spec(
          effective_spec,
          x.shape,
          active_mesh,
          allow_unaligned_fallback=allow_unaligned_fallback,
      )
      x = _constrain_or_reshard(x, pre_spec, active_mesh)
    x = jnp.broadcast_to(x, target_shape)

  if effective_spec is None or active_mesh is None:
    return x
  norm_spec = normalize_broadcast_spec(
      effective_spec,
      x.shape,
      active_mesh,
      allow_unaligned_fallback=allow_unaligned_fallback,
  )
  return _constrain_or_reshard(x, norm_spec, active_mesh)


_normalize_broadcast_sharding = normalize_broadcast_sharding


def _canonical_platform_name(raw_platform: Any) -> str | None:
  """Normalizes a JAX device platform or hardware string into `'tpu'`, `'gpu'`, or `'cpu'`."""
  if raw_platform is None:
    return None
  name = str(raw_platform).strip().lower()
  if not name:
    return None
  if "tpu" in name:
    return "tpu"
  if name in ("gpu", "cuda", "rocm") or "gpu" in name or "cuda" in name or "nvidia" in name:
    return "gpu"
  if "cpu" in name:
    return "cpu"
  return None


def mesh_platform(mesh: Any = None, config: Any = None) -> str:
  """Resolves the target hardware platform (`'tpu'`, `'gpu'`, or `'cpu'`) from `mesh`, `config`, or JAX."""
  active_mesh = _active_mesh_or_none(mesh) if mesh is None else mesh
  if active_mesh is not None:
    abstract_device = getattr(active_mesh, "abstract_device", None)
    if abstract_device is not None:
      plat = _canonical_platform_name(
          getattr(abstract_device, "platform", None) or getattr(abstract_device, "device_kind", None)
      )
      if plat is not None:
        return plat
    try:
      devices = getattr(active_mesh, "devices", None)
    except ValueError:
      devices = None
    if devices is not None:
      first_dev = None
      if hasattr(devices, "flat") and getattr(devices, "size", 0) > 0:
        first_dev = devices.flat[0]
      elif isinstance(devices, (tuple, list)) and devices:
        first_dev = devices[0]
      if first_dev is not None:
        plat = _canonical_platform_name(getattr(first_dev, "platform", None) or getattr(first_dev, "device_kind", None))
        if plat is not None:
          return plat
    plat = _canonical_platform_name(getattr(active_mesh, "platform", None))
    if plat is not None:
      return plat

  if config is not None:
    if bool(_cfg_attr(config, "compile_topology", "")):
      return "tpu"
    hw_plat = _canonical_platform_name(_cfg_attr(config, "hardware", ""))
    if hw_plat is not None:
      return hw_plat

  return _canonical_platform_name(jax.default_backend()) or "cpu"


def is_tpu_mesh(mesh: Any = None) -> bool:
  """Returns True when `mesh` targets real or virtual AOT TPU devices."""
  return mesh_platform(mesh) == "tpu"


def is_gpu_mesh(mesh: Any = None) -> bool:
  """Returns True when `mesh` targets GPU devices."""
  return mesh_platform(mesh) == "gpu"


def is_cpu_mesh(mesh: Any = None) -> bool:
  """Returns True when `mesh` targets CPU devices."""
  return mesh_platform(mesh) == "cpu"


def cudnn_available(mesh: Any = None, config: Any = None) -> bool:
  """Returns True when running on a GPU platform with JAX cuDNN dot-product attention support."""
  return mesh_platform(mesh, config) == "gpu" and hasattr(jax.nn, "dot_product_attention")


def resolve_kernel_backend(
    backend: str | KernelBackend = KernelBackend.AUTO,
    *,
    mesh: Any = None,
    config: Any = None,
    seq_len: int | None = None,
    allow_legacy_aliases: bool = False,
) -> KernelBackend:
  """Resolves `backend` (`'auto'`, `'jax'`, `'tokamax'`, `'splash'`, `'cudnn'`) for the active platform.

  `'auto'` selects:
    - TPU: `KernelBackend.SPLASH` when sequence length is aligned to 128 and Splash is available,
      falling back to `KernelBackend.TOKAMAX` or `KernelBackend.JAX` when unaligned or unavailable.
    - GPU: `KernelBackend.CUDNN` when available (else `KernelBackend.TOKAMAX` or `KernelBackend.JAX`).
    - CPU: `KernelBackend.JAX` (pure JAX scaled dot-product attention).

  Explicit backends fail closed with `ValueError` (or `ImportError`) when unsupported on the target platform.
  """
  parsed = parse_kernel_backend(backend, allow_legacy_aliases=allow_legacy_aliases)
  platform = mesh_platform(mesh, config)
  if seq_len is None and config is not None:
    seq_len = _configured_sequence_length(config)
  seq_aligned = (
      seq_len is None
      or int(seq_len) <= 0
      or (int(seq_len) >= _SPLASH_TILE_ALIGNMENT and int(seq_len) % _SPLASH_TILE_ALIGNMENT == 0)
  )

  if parsed == KernelBackend.AUTO:
    if platform == "tpu":
      if seq_aligned and splash_available():
        return KernelBackend.SPLASH
      if tokamax_available():
        return KernelBackend.TOKAMAX
      return KernelBackend.JAX
    if platform == "gpu":
      if cudnn_available(mesh, config):
        return KernelBackend.CUDNN
      if tokamax_available():
        return KernelBackend.TOKAMAX
      return KernelBackend.JAX
    return KernelBackend.JAX

  if parsed == KernelBackend.JAX:
    return KernelBackend.JAX

  if parsed == KernelBackend.TOKAMAX:
    _import_tokamax(required=True)
    return KernelBackend.TOKAMAX

  if parsed == KernelBackend.SPLASH:
    if platform != "tpu":
      raise ValueError(
          f"KernelBackend 'splash' requires a TPU mesh/device; got platform {platform!r}. "
          "Use backend='auto' or 'jax' on non-TPU platforms."
      )
    if not splash_available():
      raise ValueError("KernelBackend 'splash' requested, but Tokamax Splash attention kernel is not available.")
    if not seq_aligned:
      raise ValueError(
          f"KernelBackend 'splash' requires sequence length to be a multiple of {_SPLASH_TILE_ALIGNMENT}; "
          f"got {seq_len}."
      )
    return KernelBackend.SPLASH

  if parsed == KernelBackend.CUDNN:
    if platform != "gpu":
      raise ValueError(
          f"KernelBackend 'cudnn' requires a GPU mesh/device; got platform {platform!r}. "
          "Use backend='auto' or 'jax' on non-GPU platforms."
      )
    return KernelBackend.CUDNN

  raise ValueError(f"Unsupported kernel backend: {backend!r}.")


def _normalize_layout_name(layout: Any, field_name: str) -> str:
  """Validates a Splash QKV layout setting and returns its canonical uppercase name."""
  name = str(getattr(layout, "name", getattr(layout, "value", layout))).upper()
  if name not in _VALID_QKV_LAYOUTS:
    raise ValueError(f"{field_name} must be one of {_VALID_QKV_LAYOUTS}; got {layout!r}.")
  return name


def _parse_qkv_layout(layout: str, field_name: str) -> Any:
  """Converts a validated layout string into `mtk_splash.QKVLayout`."""
  mtk_splash, _, _ = _import_splash()
  return mtk_splash.QKVLayout[_normalize_layout_name(layout, field_name)]


def _clamp_splash_block(block: int, seq_len: int, field_name: str) -> int:
  """Clamps a Splash tile size to `seq_len` and validates 128-token alignment."""
  resolved = min(int(block), int(seq_len))
  if resolved < _SPLASH_TILE_ALIGNMENT or resolved % _SPLASH_TILE_ALIGNMENT != 0:
    raise ValueError(
        f"Splash {field_name} resolved to {resolved} (configured={block}, seq_len={seq_len}), "
        f"which must be a positive multiple of {_SPLASH_TILE_ALIGNMENT}."
    )
  return resolved


def _configured_sequence_length(config: Any) -> int:
  """Reads the target sequence length from legacy or m3 config fields."""
  seq_len = getattr(config, "max_target_length", None)
  if seq_len is None:
    seq_len = getattr(config, "max_sequence_length", 0)
  return int(seq_len or 0)


@dataclasses.dataclass(frozen=True)
class SplashConfig:
  """Static Splash attention tile, layout, and numerical settings."""

  block_q: int = 512
  block_kv: int = 512
  block_kv_compute: int = 512
  block_q_dkv: int = 512
  block_kv_dkv: int = 512
  block_kv_dkv_compute: int = 512
  q_layout: str = "HEAD_DIM_MINOR"
  k_layout: str = "HEAD_DIM_MINOR"
  v_layout: str = "HEAD_DIM_MINOR"
  fuse_reciprocal: bool = True
  use_base2_exp: bool = True
  max_logit_const: float | None = None
  use_experimental_scheduler: bool = False
  bwd_dkv_megacore: bool = False
  residual_checkpoint_name: str | None = "context"
  allow_cpu_interpret: bool = True

  def __post_init__(self) -> None:
    for field_name in (
        "block_q",
        "block_kv",
        "block_kv_compute",
        "block_q_dkv",
        "block_kv_dkv",
        "block_kv_dkv_compute",
    ):
      val = getattr(self, field_name)
      if int(val) < _SPLASH_TILE_ALIGNMENT or int(val) % _SPLASH_TILE_ALIGNMENT != 0:
        raise ValueError(
            f"SplashConfig.{field_name} must be a positive multiple of {_SPLASH_TILE_ALIGNMENT}; got {val!r}."
        )
    object.__setattr__(self, "q_layout", _normalize_layout_name(self.q_layout, "q_layout"))
    object.__setattr__(self, "k_layout", _normalize_layout_name(self.k_layout, "k_layout"))
    object.__setattr__(self, "v_layout", _normalize_layout_name(self.v_layout, "v_layout"))
    if self.max_logit_const is not None and float(self.max_logit_const) <= 0.0:
      raise ValueError(f"SplashConfig.max_logit_const must be > 0 when set; got {self.max_logit_const!r}.")

  @classmethod
  def from_config(
      cls,
      config: Any,
      *,
      local: bool = False,
      allow_cpu_interpret: bool = True,
  ) -> "SplashConfig":
    """Extracts global or local-window Splash settings from `config`."""

    def _pick(local_attr: str, global_attr: str, default: Any) -> Any:
      if local:
        local_val = _cfg_attr(config, local_attr, None)
        if local_val is not None:
          return local_val
      return _cfg_attr(config, global_attr, default)

    max_logit_est = float(_cfg_attr(config, "use_max_logit_estimate", -1.0) or -1.0)
    max_logit_const = max_logit_est if max_logit_est > 0.0 else None

    return cls(
        block_q=int(_pick("local_sa_block_q", "sa_block_q", 512)),
        block_kv=int(_pick("local_sa_block_kv", "sa_block_kv", 512)),
        block_kv_compute=int(_pick("local_sa_block_kv_compute", "sa_block_kv_compute", 512)),
        block_q_dkv=int(_pick("local_sa_block_q_dkv", "sa_block_q_dkv", 512)),
        block_kv_dkv=int(_pick("local_sa_block_kv_dkv", "sa_block_kv_dkv", 512)),
        block_kv_dkv_compute=int(_pick("local_sa_block_kv_dkv_compute", "sa_block_kv_dkv_compute", 512)),
        q_layout=_pick("local_sa_q_layout", "sa_q_layout", "HEAD_DIM_MINOR"),
        k_layout=_pick("local_sa_k_layout", "sa_k_layout", "HEAD_DIM_MINOR"),
        v_layout=_pick("local_sa_v_layout", "sa_v_layout", "HEAD_DIM_MINOR"),
        fuse_reciprocal=bool(_pick("local_sa_fuse_reciprocal", "sa_fuse_reciprocal", True)),
        use_base2_exp=bool(_pick("local_sa_use_base2_exp", "sa_use_base2_exp", True)),
        max_logit_const=max_logit_const,
        use_experimental_scheduler=bool(_pick("local_use_splash_scheduler", "use_splash_scheduler", False)),
        bwd_dkv_megacore=bool(_cfg_attr(config, "sa_bwd_dkv_megacore", False)),
        allow_cpu_interpret=allow_cpu_interpret,
    )

  def resolve(
      self,
      q_length: int,
      kv_length: int,
      *,
      attn_logits_soft_cap: float | None,
      interpret: bool,
  ) -> Any:
    """Builds the Pallas `mtk_splash.SplashConfig` clamped to `(q_length, kv_length)`."""
    mtk_splash, _, _ = _import_splash()
    block_q = _clamp_splash_block(self.block_q, q_length, "block_q")
    block_kv = _clamp_splash_block(self.block_kv, kv_length, "block_kv")
    block_kv_compute = _clamp_splash_block(min(self.block_kv_compute, block_kv), kv_length, "block_kv_compute")
    block_q_dkv = _clamp_splash_block(self.block_q_dkv, q_length, "block_q_dkv")
    block_kv_dkv = _clamp_splash_block(self.block_kv_dkv, kv_length, "block_kv_dkv")
    block_kv_dkv_compute = _clamp_splash_block(
        min(self.block_kv_dkv_compute, block_kv_dkv), kv_length, "block_kv_dkv_compute"
    )
    kwargs: dict[str, Any] = {
        "block_q": block_q,
        "block_kv": block_kv,
        "block_kv_compute": block_kv_compute,
        "block_q_dkv": block_q_dkv,
        "block_kv_dkv": block_kv_dkv,
        "block_kv_dkv_compute": block_kv_dkv_compute,
        "use_fused_bwd_kernel": True,
        "q_layout": _parse_qkv_layout(self.q_layout, "q_layout"),
        "k_layout": _parse_qkv_layout(self.k_layout, "k_layout"),
        "v_layout": _parse_qkv_layout(self.v_layout, "v_layout"),
        "residual_checkpoint_name": self.residual_checkpoint_name,
        "attn_logits_soft_cap": attn_logits_soft_cap,
        "fuse_reciprocal": self.fuse_reciprocal,
        "use_base2_exp": self.use_base2_exp,
        "max_logit_const": self.max_logit_const,
        "interpret": interpret,
        "use_experimental_scheduler": self.use_experimental_scheduler,
        "bwd_dkv_megacore": self.bwd_dkv_megacore,
    }
    supported_fields = {f.name for f in dataclasses.fields(mtk_splash.SplashConfig)}
    if self.bwd_dkv_megacore and "bwd_dkv_megacore" not in supported_fields:
      raise ValueError(
          "SplashConfig.bwd_dkv_megacore=True is not supported by the active Tokamax SplashConfig "
          f"({mtk_splash.__name__})."
      )
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in supported_fields}
    return mtk_splash.SplashConfig(**filtered_kwargs)


@dataclasses.dataclass(frozen=True)
class AttentionKernel:
  """Static attention kernel descriptor resolved from `(config, sharding)` at init."""

  backend: AttentionBackend = "xla"
  batch: MeshAxes = None
  heads: MeshAxes = None
  kv_heads: MeshAxes = None
  length: MeshAxes = None
  kv_length: MeshAxes = None
  causal: bool = True
  sliding_window: int | None = None
  attn_logits_soft_cap: float | None = None
  float32_logits: bool = True
  gqa_head_stacking: bool = False
  allow_xla_fallback: bool = False
  splash: SplashConfig = SplashConfig()

  def __post_init__(self) -> None:
    valid_backends = VALID_KERNEL_BACKENDS + ("xla",)
    if self.backend not in valid_backends:
      raise ValueError(f"AttentionKernel.backend must be one of {valid_backends}; got {self.backend!r}.")
    if self.sliding_window is not None and int(self.sliding_window) <= 0:
      raise ValueError(f"AttentionKernel.sliding_window must be > 0 when set; got {self.sliding_window!r}.")
    if self.attn_logits_soft_cap is not None and float(self.attn_logits_soft_cap) <= 0.0:
      raise ValueError(f"AttentionKernel.attn_logits_soft_cap must be > 0 when set; got {self.attn_logits_soft_cap!r}.")
    if self.gqa_head_stacking and self.backend not in ("splash", "auto"):
      raise ValueError("gqa_head_stacking=True requires backend='splash' or 'auto'.")

  @property
  def kernel_backend(self) -> KernelBackend:
    """Returns the canonical `KernelBackend` enum for `self.backend`."""
    return KernelBackend.JAX if self.backend == "xla" else KernelBackend(self.backend)

  def __call__(
      self,
      query: jax.Array,
      key: jax.Array,
      value: jax.Array,
      *,
      segment_ids: jax.Array | None = None,
      positions: jax.Array | None = None,
      sinks: jax.Array | None = None,
      max_logit_value: jax.Array | float | None = None,
  ) -> jax.Array:
    """Executes attention with the statically resolved backend and sharding axes."""
    return dot_product_attention(
        query,
        key,
        value,
        kernel=self,
        segment_ids=segment_ids,
        positions=positions,
        sinks=sinks,
        max_logit_value=max_logit_value,
    )


@dataclasses.dataclass(frozen=True)
class PagedAttentionKernel:
  """Static descriptor for ragged paged attention over an external paged KV cache, for vLLM serving.

  The serving counterpart of `AttentionKernel`, resolved by the same
  `attention_from_config` when `attention` is one of `PAGED_ATTENTION_MODES`.
  It differs in what it is called with: vLLM hands the model one flat batch of
  scheduled tokens from many requests, and the history each token attends to
  lives in the paged KV cache the `tpu-inference` runner owns. The kernel
  writes this step's keys and values into the cache and attends over each
  request's pages, so the cache is an argument and a result rather than
  module state (`m3/README.md`, engine invariants), and causal masking comes
  from `attention_metadata` instead of positions or segment ids.

  `mesh` is the runner's mesh, the one the model is built on: the kernel
  shards over its axes by name (`tpu_inference` `ShardingAxisName`).
  """

  mesh: Any
  sliding_window: int | None = None
  attn_logits_soft_cap: float | None = None
  use_batched_rpa: bool = False

  def __post_init__(self) -> None:
    if self.mesh is None:
      raise ValueError("PagedAttentionKernel needs the serving mesh the model is built on; got mesh=None.")
    if self.sliding_window is not None and int(self.sliding_window) <= 0:
      raise ValueError(f"PagedAttentionKernel.sliding_window must be > 0 when set; got {self.sliding_window!r}.")
    if self.attn_logits_soft_cap is not None and float(self.attn_logits_soft_cap) <= 0.0:
      raise ValueError(
          f"PagedAttentionKernel.attn_logits_soft_cap must be > 0 when set; got {self.attn_logits_soft_cap!r}."
      )

  def __call__(
      self,
      query: jax.Array,
      key: jax.Array,
      value: jax.Array,
      *,
      kv_cache: jax.Array,
      attention_metadata: Any,
      sinks: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array]:
    """Attends `query` over the paged cache, after writing `key` and `value` into it.

    Args:
      query: `[tokens, length, heads, head_dim]`, already scaled and position-encoded.
      key: `[tokens, length, kv_heads, head_dim]`, position-encoded.
      value: `[tokens, length, kv_heads, head_dim]`.
      kv_cache: This layer's paged KV cache, as allocated by the runner.
      attention_metadata: This layer's `tpu_inference` `AttentionMetadata`
        (`seq_lens`, `block_tables`, `query_start_loc`, `request_distribution`).
      sinks: Optional per-head attention sinks.

    Returns:
      The attention output, shaped like `query`, and the updated cache.
    """
    rpa = _import_ragged_paged_attention(use_batched_rpa=self.use_batched_rpa)
    kwargs = {} if self.attn_logits_soft_cap is None else {"attn_logits_soft_cap": self.attn_logits_soft_cap}
    out, kv_cache = rpa(
        self.mesh,
        query.reshape(-1, *query.shape[2:]),
        key.reshape(-1, *key.shape[2:]),
        value.reshape(-1, *value.shape[2:]),
        kv_cache,
        attention_metadata.seq_lens,
        attention_metadata.block_tables,
        attention_metadata.query_start_loc,
        attention_metadata.request_distribution,
        sinks,
        1.0,  # sm_scale: the model scales the query
        self.sliding_window,
        update_kv_cache=True,
        **kwargs,
    )
    return out.reshape(query.shape), kv_cache


def layer_attention_metadata(attention_metadata: Any, layer_idx: int) -> Any:
  """Returns layer `layer_idx`'s metadata: `attention_metadata` itself, or its `layer.<i>` / `<i>` entry when grouped."""
  if isinstance(attention_metadata, dict):
    return attention_metadata.get(f"layer.{layer_idx}", attention_metadata.get(layer_idx))
  return attention_metadata


def _import_ragged_paged_attention(*, use_batched_rpa: bool = False) -> Any:
  """Returns `tpu_inference`'s sharded ragged paged attention, which only a serving install has."""
  if use_batched_rpa:
    os.environ["USE_BATCHED_RPA_KERNEL"] = "1"
  try:
    # pylint: disable=import-outside-toplevel
    # pytype: disable=import-error
    from tpu_inference.layers.common.attention_interface import sharded_ragged_paged_attention
  except ImportError as e:
    raise ImportError(
        f"attention in {PAGED_ATTENTION_MODES} runs tpu-inference's ragged paged attention kernel, which needs the "
        "vLLM serving dependencies (see docs/install_maxtext.md, `maxtext[tpu-post-train]`)."
    ) from e
  return sharded_ragged_paged_attention


XLA_ATTENTION = AttentionKernel("xla")
JAX_ATTENTION = AttentionKernel(KernelBackend.JAX)
AUTO_ATTENTION = AttentionKernel(KernelBackend.AUTO)


def _require_positive_sliding_window(config: Any) -> int:
  """Validates and returns `sliding_window_size > 0` for local sliding attention."""
  sw_len = _cfg_attr(config, "sliding_window_size", 0)
  if sw_len is None or int(sw_len) <= 0:
    raise ValueError(f"attention_type='local_sliding' requires sliding_window_size > 0; got {sw_len!r}.")
  return int(sw_len)


def validate_attention_config(config: Any, *, mesh: Any = None) -> None:
  """Validates m3 attention kernel settings eagerly before model construction."""
  attention_mode = _cfg_attr(config, "attention", "autoselected")
  if attention_mode not in _VALID_ATTENTION_MODES:
    raise ValueError(f"m3 supports attention in {_VALID_ATTENTION_MODES}; got {attention_mode!r}.")
  if attention_mode in PAGED_ATTENTION_MODES:
    _validate_paged_attention_config(config, mesh=mesh)
    return

  explicit_kb = _cfg_attr(config, "kernel_backend", None)
  parsed_explicit_kb = parse_kernel_backend(explicit_kb, allow_legacy_aliases=True) if explicit_kb is not None else None

  use_tokamax_splash = _cfg_attr(config, "use_tokamax_splash", None)
  if use_tokamax_splash is not None:
    if not isinstance(use_tokamax_splash, bool):
      raise ValueError(
          f"use_tokamax_splash must be a boolean; got {type(use_tokamax_splash).__name__} ({use_tokamax_splash!r})."
      )
    if use_tokamax_splash and (
        (parsed_explicit_kb is not None and parsed_explicit_kb in (KernelBackend.JAX, KernelBackend.CUDNN))
        or (parsed_explicit_kb is None and attention_mode in ("dot_product", "jax", "xla", "cudnn", "cudnn_flash_te"))
    ):
      raise ValueError(
          "use_tokamax_splash=True requires Splash/auto attention; "
          f"got attention={attention_mode!r}, kernel_backend={explicit_kb!r}."
      )

  attention_type = _cfg_attr(config, "attention_type", "global")
  attention_type = getattr(attention_type, "value", attention_type)
  if attention_type not in _VALID_ATTENTION_TYPES:
    raise ValueError(f"m3 supports attention_type in {_VALID_ATTENTION_TYPES}; got {attention_type!r}.")

  if attention_type == "local_sliding":
    _require_positive_sliding_window(config)

  for field_name in ("sa_q_layout", "sa_k_layout", "sa_v_layout"):
    val = _cfg_attr(config, field_name, "HEAD_DIM_MINOR")
    if val is not None:
      _normalize_layout_name(val, field_name)
  for field_name in ("local_sa_q_layout", "local_sa_k_layout", "local_sa_v_layout"):
    val = _cfg_attr(config, field_name, None)
    if val is not None:
      _normalize_layout_name(val, field_name)

  gqa_stacking = bool(_cfg_attr(config, "sa_gqa_head_stacking", False))
  if gqa_stacking:
    if (
        mesh_platform(mesh, config) == "gpu"
        or (
            parsed_explicit_kb is not None
            and parsed_explicit_kb in (KernelBackend.JAX, KernelBackend.TOKAMAX, KernelBackend.CUDNN)
        )
        or (
            parsed_explicit_kb is None
            and attention_mode in ("dot_product", "jax", "xla", "tokamax", "cudnn", "cudnn_flash_te")
        )
    ):
      raise ValueError(
          "sa_gqa_head_stacking=True requires TPU/CPU Splash attention (attention='flash' or 'autoselected')."
      )
    head_dim = _cfg_attr(config, "head_dim", None)
    if head_dim is not None and int(head_dim) != 64:
      raise ValueError(f"sa_gqa_head_stacking=True requires head_dim == 64; got head_dim={head_dim!r}.")
    n_q = _cfg_attr(config, "num_query_heads", None)
    n_kv = _cfg_attr(config, "num_kv_heads", None)
    if n_q is not None and n_kv is not None:
      if int(n_kv) <= 0 or int(n_q) % int(n_kv) != 0:
        raise ValueError(f"num_query_heads ({n_q}) must be a positive multiple of num_kv_heads ({n_kv}).")
      group_size = int(n_q) // int(n_kv)
      if group_size < 2 or group_size % 2 != 0:
        raise ValueError(
            f"sa_gqa_head_stacking=True requires an even GQA group size >= 2; got {n_q} // {n_kv} = {group_size}."
        )

  seq_len = _configured_sequence_length(config)
  if gqa_stacking and seq_len > 0 and (seq_len < _SPLASH_TILE_ALIGNMENT or seq_len % _SPLASH_TILE_ALIGNMENT != 0):
    raise ValueError(
        f"sa_gqa_head_stacking=True requires sequence length divisible by {_SPLASH_TILE_ALIGNMENT}; got {seq_len}."
    )
  if parsed_explicit_kb is not None:
    resolve_kernel_backend(parsed_explicit_kb, mesh=mesh, config=config, seq_len=seq_len)
  elif attention_mode in VALID_KERNEL_BACKENDS or attention_mode in ("autoselected", "cudnn_flash_te"):
    resolve_kernel_backend(
        attention_mode,
        mesh=mesh,
        config=config,
        seq_len=seq_len,
        allow_legacy_aliases=True,
    )
  elif attention_mode == "flash" and mesh_platform(mesh, config) == "gpu":
    resolve_kernel_backend(
        attention_mode,
        mesh=mesh,
        config=config,
        seq_len=seq_len,
        allow_legacy_aliases=True,
    )

  uses_explicit_splash = (
      parsed_explicit_kb == KernelBackend.SPLASH
      if parsed_explicit_kb is not None
      else attention_mode in ("flash", "splash")
  )
  if uses_explicit_splash:
    if seq_len > 0 and (seq_len < _SPLASH_TILE_ALIGNMENT or seq_len % _SPLASH_TILE_ALIGNMENT != 0):
      raise ValueError(
          f"attention='flash' requires sequence length to be a multiple of {_SPLASH_TILE_ALIGNMENT}; got {seq_len}."
      )
    SplashConfig.from_config(config, local=attention_type == "local_sliding")


def _validate_paged_attention_config(config: Any, *, mesh: Any = None) -> None:
  """Validates the settings ragged paged attention reads, refusing the ones it cannot honor."""
  attention_mode = _cfg_attr(config, "attention")
  attention_type = _cfg_attr(config, "attention_type", "global")
  attention_type = getattr(attention_type, "value", attention_type)
  if attention_type not in ("global", "local_sliding"):
    raise ValueError(
        f"attention={attention_mode!r} supports attention_type in ('global', 'local_sliding'); got {attention_type!r}."
    )
  if attention_type == "local_sliding":
    _require_positive_sliding_window(config)
  explicit_kb = _cfg_attr(config, "kernel_backend", None)
  if explicit_kb is not None and parse_kernel_backend(explicit_kb, allow_legacy_aliases=True) != KernelBackend.AUTO:
    raise ValueError(
        f"attention={attention_mode!r} runs tpu-inference's ragged paged attention kernel; "
        f"kernel_backend={explicit_kb!r} cannot be combined with it."
    )
  if bool(_cfg_attr(config, "sa_gqa_head_stacking", False)):
    raise ValueError(f"sa_gqa_head_stacking=True is a Splash attention setting; got attention={attention_mode!r}.")
  quantization = _cfg_attr(config, "quantization", "")
  if quantization:
    raise ValueError(f"quantization={quantization!r} is not supported with attention={attention_mode!r} in m3 yet.")
  if mesh is not None:
    mesh_shape = dict(mesh.shape)
    for axis in ("dcp", "pcp"):
      if int(mesh_shape.get(axis, 1)) > 1:
        raise ValueError(
            f"attention={attention_mode!r} does not implement context parallelism in m3 yet; "
            f"got a mesh with {axis}={mesh_shape[axis]}."
        )


def paged_attention_from_config(
    config: Any,
    *,
    mesh: Any,
    causal: bool = True,
    sliding_window: int | None = None,
    attn_logits_soft_cap: float | None = None,
) -> PagedAttentionKernel:
  """Resolves the serving `PagedAttentionKernel` from `config` on the serving `mesh`."""
  _validate_paged_attention_config(config, mesh=mesh)
  if not causal:
    raise ValueError(f"attention={_cfg_attr(config, 'attention')!r} only supports causal=True in m3; got causal=False.")
  attention_type = _cfg_attr(config, "attention_type", "global")
  attention_type = getattr(attention_type, "value", attention_type)
  if sliding_window is None and attention_type == "local_sliding":
    sliding_window = _require_positive_sliding_window(config)
  if attn_logits_soft_cap is None:
    cfg_cap = _cfg_attr(config, "attn_logits_soft_cap", None)
    if cfg_cap is not None and float(cfg_cap) > 0.0:
      attn_logits_soft_cap = float(cfg_cap)
  return PagedAttentionKernel(
      mesh=mesh,
      sliding_window=sliding_window,
      attn_logits_soft_cap=attn_logits_soft_cap,
      use_batched_rpa=_cfg_attr(config, "attention") == "vllm_batched_rpa",
  )


def _splash_layout_problem(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_shards: int,
    kv_head_shards: int,
    q_seq_shards: int,
    kv_seq_shards: int,
    heads_axis: MeshAxes,
    kv_heads_axis: MeshAxes,
    kv_length: MeshAxes,
    gqa_head_stacking: bool,
) -> tuple[type[Exception], str] | None:
  """Returns the error Splash raises for this head and sequence sharding layout, or None if supported."""
  if kv_seq_shards > 1:
    return NotImplementedError, (
        f"Splash attention with sharded KV sequence (kv_length={kv_length!r}, shards={kv_seq_shards}) "
        "requires ring attention, which is not enabled."
    )
  if num_q_heads % head_shards != 0:
    return ValueError, (
        f"num_query_heads ({num_q_heads}) is not divisible by head shards ({head_shards}) on axis {heads_axis!r}."
    )
  if num_kv_heads % kv_head_shards != 0:
    return ValueError, (
        f"num_kv_heads ({num_kv_heads}) is not divisible by kv_head shards ({kv_head_shards}) "
        f"on axis {kv_heads_axis!r}."
    )
  if kv_head_shards not in (1, head_shards):
    return ValueError, (
        f"Splash attention requires kv_head_shards ({kv_head_shards}) to equal 1 or head_shards ({head_shards})."
    )
  if head_shards > 1 and kv_head_shards == 1 and mesh_axis_names(heads_axis) == mesh_axis_names(kv_heads_axis):
    return ValueError, "Inconsistent head and kv_head shard counts."
  local_q_heads = num_q_heads // head_shards
  local_kv_heads = num_kv_heads // kv_head_shards
  if local_q_heads % local_kv_heads != 0:
    return ValueError, (
        f"Per-shard query heads ({local_q_heads}) must be divisible by per-shard kv heads ({local_kv_heads})."
    )
  if gqa_head_stacking:
    if q_seq_shards > 1:
      return NotImplementedError, "gqa_head_stacking=True does not support sharded query sequence."
    local_group_size = local_q_heads // local_kv_heads
    if local_group_size < 2 or local_group_size % 2 != 0:
      return ValueError, (
          f"gqa_head_stacking=True requires per-shard GQA group size ({local_group_size}) to be an even integer >= 2."
      )
  return None


def _splash_setup_problem(config: Any, q_spec: P, kv_spec: P, mesh: Any, gqa_head_stacking: bool) -> str | None:
  """Checks the Splash sharding layout against `mesh` at construction when head counts are configured."""
  num_q_heads = _cfg_attr(config, "num_query_heads")
  num_kv_heads = _cfg_attr(config, "num_kv_heads")
  if num_q_heads is None or num_kv_heads is None:
    return None
  seq_len = max(_configured_sequence_length(config), 2)
  q_axes = normalize_broadcast_spec(P(q_spec[0], q_spec[2], q_spec[1], None), (2, seq_len, int(num_q_heads), 2), mesh)
  kv_axes = normalize_broadcast_spec(
      P(kv_spec[0], kv_spec[2], kv_spec[1], None), (2, seq_len, int(num_kv_heads), 2), mesh
  )
  problem = _splash_layout_problem(
      num_q_heads=int(num_q_heads),
      num_kv_heads=int(num_kv_heads),
      head_shards=mesh_axis_size(mesh, q_axes[2]),
      kv_head_shards=mesh_axis_size(mesh, kv_axes[2]),
      q_seq_shards=mesh_axis_size(mesh, q_axes[1]),
      kv_seq_shards=mesh_axis_size(mesh, kv_axes[1]),
      heads_axis=q_axes[2],
      kv_heads_axis=kv_axes[2],
      kv_length=kv_spec[2],
      gqa_head_stacking=gqa_head_stacking,
  )
  return None if problem is None else problem[1]


# jmp-waiver: MISSING_SEGMENT_MASK — config factory; dot_product_attention enforces segment_ids masking.
def attention_from_config(
    config: Any,
    sharding: Sharding | None = None,
    *,
    backend: str | KernelBackend | None = None,
    mesh: Any = None,
    causal: bool = True,
    sliding_window: int | None = None,
    attn_logits_soft_cap: float | None = None,
) -> AttentionKernel | PagedAttentionKernel:
  """Resolves an attention kernel from `config` and `sharding` without touching traced inputs.

  An `AttentionKernel`, or `PagedAttentionKernel` when `attention` is one of
  `PAGED_ATTENTION_MODES` (for vLLM serving with an external paged KV cache).
  """
  validate_attention_config(config, mesh=mesh)
  if _cfg_attr(config, "attention", "autoselected") in PAGED_ATTENTION_MODES:
    return paged_attention_from_config(
        config, mesh=mesh, causal=causal, sliding_window=sliding_window, attn_logits_soft_cap=attn_logits_soft_cap
    )
  resolved_sharding = sharding or DefaultSharding()

  attention_type = _cfg_attr(config, "attention_type", "global")
  attention_type = getattr(attention_type, "value", attention_type)
  if sliding_window is None and attention_type == "local_sliding":
    sliding_window = int(_cfg_attr(config, "sliding_window_size"))

  if attn_logits_soft_cap is None:
    cfg_cap = _cfg_attr(config, "attn_logits_soft_cap", None)
    if cfg_cap is not None and float(cfg_cap) > 0.0:
      attn_logits_soft_cap = float(cfg_cap)

  attention_mode = _cfg_attr(config, "attention", "autoselected")
  explicit_kb = backend if backend is not None else _cfg_attr(config, "kernel_backend", None)
  gqa_stacking = bool(_cfg_attr(config, "sa_gqa_head_stacking", False))
  seq_len = _configured_sequence_length(config)
  strict_platform_splash = False

  seq_aligned = seq_len <= 0 or (seq_len >= _SPLASH_TILE_ALIGNMENT and seq_len % _SPLASH_TILE_ALIGNMENT == 0)
  if gqa_stacking and not seq_aligned:
    raise ValueError(
        f"sa_gqa_head_stacking=True requires sequence length divisible by {_SPLASH_TILE_ALIGNMENT}; got {seq_len}."
    )

  target_plat = mesh_platform(mesh, config)
  if gqa_stacking and target_plat == "gpu":
    raise ValueError("sa_gqa_head_stacking=True requires TPU/CPU Splash attention, not GPU.")

  if explicit_kb is not None:
    parsed_explicit = parse_kernel_backend(explicit_kb, allow_legacy_aliases=True)
    strict_platform_splash = parsed_explicit == KernelBackend.SPLASH
    if gqa_stacking and parsed_explicit == KernelBackend.AUTO:
      resolved_backend: AttentionBackend = KernelBackend.SPLASH
    else:
      resolved_backend = resolve_kernel_backend(
          parsed_explicit,
          mesh=mesh,
          config=config,
          seq_len=seq_len,
      )
  elif attention_mode in ("dot_product", "xla"):
    resolved_backend = "xla"
  elif attention_mode == "flash":
    if target_plat == "gpu":
      resolve_kernel_backend(
          attention_mode,
          mesh=mesh,
          config=config,
          seq_len=seq_len,
          allow_legacy_aliases=True,
      )
    resolved_backend = "splash"
  else:
    parsed_mode = parse_kernel_backend(attention_mode, allow_legacy_aliases=True)
    strict_platform_splash = parsed_mode == KernelBackend.SPLASH
    if gqa_stacking and parsed_mode == KernelBackend.AUTO:
      resolved_backend = KernelBackend.SPLASH
    else:
      resolved_backend = resolve_kernel_backend(
          parsed_mode,
          mesh=mesh,
          config=config,
          seq_len=seq_len,
      )

  q_spec = resolved_sharding("attention_kernel_q", ("batch", "heads", "length", "head_dim"), TensorType.ACTIVATION)
  kv_spec = resolved_sharding(
      "attention_kernel_kv", ("batch", "kv_heads", "kv_length", "head_dim"), TensorType.ACTIVATION
  )
  auto_selected = (
      attention_mode in ("autoselected", "auto")
      and explicit_kb in (None, "auto", KernelBackend.AUTO)
      and not gqa_stacking
      and not bool(_cfg_attr(config, "use_tokamax_splash", False))
  )
  setup_mesh = _active_mesh_or_none(mesh)
  if resolved_backend == "splash" and setup_mesh is not None:
    problem = _splash_setup_problem(config, q_spec, kv_spec, setup_mesh, gqa_stacking)
    if problem is not None:
      if not auto_selected:
        raise ValueError(f"Splash attention cannot run on this mesh and sharding: {problem}")
      resolved_backend = "xla"
  float32_logits = bool(_cfg_attr(config, "float32_logits", True))
  splash_cfg = (
      SplashConfig.from_config(
          config,
          local=sliding_window is not None,
          allow_cpu_interpret=not strict_platform_splash,
      )
      if resolved_backend == "splash"
      else SplashConfig(allow_cpu_interpret=not strict_platform_splash)
  )
  allow_xla_fallback = resolved_backend == "splash" and auto_selected
  return AttentionKernel(
      backend=resolved_backend,
      batch=q_spec[0],
      heads=q_spec[1],
      kv_heads=kv_spec[1],
      length=q_spec[2],
      kv_length=kv_spec[2],
      causal=causal,
      sliding_window=sliding_window,
      attn_logits_soft_cap=attn_logits_soft_cap,
      float32_logits=float32_logits,
      gqa_head_stacking=gqa_stacking if resolved_backend == "splash" else False,
      allow_xla_fallback=allow_xla_fallback,
      splash=splash_cfg,
  )


def _build_single_head_mask(
    q_len: int,
    kv_len: int,
    *,
    causal: bool,
    sliding_window: int | None,
    gqa_head_stacking: bool,
    q_seq_shards: int,
) -> Any:
  """Constructs a single-head Splash `Mask` for causal, full, SWA, or 2x stacked GQA."""
  _, mtk_mask, stacked_gqa_mask_cls = _import_splash()
  if gqa_head_stacking:
    return stacked_gqa_mask_cls(
        shape=(2 * q_len, kv_len),
        group_size=2,
        is_causal=causal,
        sliding_window=sliding_window,
        shard_count=q_seq_shards,
    )
  mask_shape = (q_len, kv_len)
  if sliding_window is not None:
    window_bounds = (sliding_window - 1, 0) if causal else (sliding_window - 1, sliding_window - 1)
    return mtk_mask.LocalMask(shape=mask_shape, window_size=window_bounds, offset=0, shard_count=q_seq_shards)
  return mtk_mask.CausalMask(shape=mask_shape, shard_count=q_seq_shards) if causal else mtk_mask.FullMask(mask_shape)


@functools.partial(jax.jit, static_argnames=("mask", "q_seq_shards", "splash_config"))
def _build_splash_kernel(
    mask: Any,
    q_seq_shards: int,
    splash_config: Any,
) -> Any:
  """Compiles and caches Splash block-mask tables per static `(mask, q_seq_shards, splash_config)`."""
  mtk_splash, _, _ = _import_splash()
  return mtk_splash.make_splash_mha(
      mask=mask,
      config=splash_config,
      q_seq_shards=q_seq_shards,
  )


def _constrain_or_reshard(x: jax.Array, spec: P | None, mesh: Any) -> jax.Array:
  """Applies `with_sharding_constraint` on Auto meshes or `ensure_explicit_spec` on Explicit meshes."""
  if spec is None or getattr(mesh, "empty", True):
    return x
  axis_types = tuple(getattr(mesh, "axis_types", ()))
  if axis_types and all(t == jax.sharding.AxisType.Auto for t in axis_types):
    x_shd = getattr(x, "sharding", None)
    if x_shd is None:
      x_shd = getattr(jax.typeof(x), "sharding", None)
    if x_shd is not None and (
        not isinstance(x_shd, NamedSharding)
        or getattr(x_shd.mesh, "empty", False)
        or getattr(x_shd.mesh, "is_scalar", False)
    ):
      concrete_mesh = mesh if isinstance(mesh, jax.sharding.Mesh) else None
      if concrete_mesh is None:
        try:
          concrete_mesh = jax.sharding.get_mesh()
        except ValueError:
          concrete_mesh = None
      if concrete_mesh is not None and not getattr(concrete_mesh, "empty", True):
        return jax.device_put(x, NamedSharding(concrete_mesh, spec))
      return x
    return jax.lax.with_sharding_constraint(x, spec)
  return ensure_explicit_spec(x, spec, mesh)


def _maybe_constrain_xla_qkv(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    kernel: AttentionKernel,
) -> tuple[jax.Array, jax.Array, jax.Array, P | None, P | None]:
  """Applies static head/batch/length sharding constraints on Auto or Explicit meshes when dimensions divide."""
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty:
    return query, key, value, None, None
  axis_types = tuple(getattr(mesh, "axis_types", ()))
  explicit = bool(axis_types) and all(t == jax.sharding.AxisType.Explicit for t in axis_types)
  batch_axis = resolve_mesh_axes(mesh, kernel.batch)
  heads_axis = resolve_mesh_axes(mesh, kernel.heads)
  kv_heads_axis = resolve_mesh_axes(mesh, kernel.kv_heads)
  length_axis = resolve_mesh_axes(mesh, kernel.length)
  kv_length_axis = resolve_mesh_axes(mesh, kernel.kv_length)
  if query.shape[0] % mesh_axis_size(mesh, batch_axis) != 0:
    batch_axis = None
  if query.shape[1] % mesh_axis_size(mesh, length_axis) != 0:
    length_axis = None
  if key.shape[1] % mesh_axis_size(mesh, kv_length_axis) != 0:
    kv_length_axis = None
  head_shards = mesh_axis_size(mesh, heads_axis)
  kv_head_shards = mesh_axis_size(mesh, kv_heads_axis)
  if query.shape[2] % head_shards != 0:
    heads_axis = None
    kv_heads_axis = None
  elif key.shape[2] % kv_head_shards != 0 or kv_head_shards not in (1, head_shards):
    kv_heads_axis = None
    if explicit:
      heads_axis = None
  q_spec = normalize_broadcast_spec(
      P(batch_axis, length_axis, heads_axis, None),
      query.shape,
      mesh,
      allow_unaligned_fallback=True,
  )
  kv_spec = normalize_broadcast_spec(
      P(batch_axis, kv_length_axis, kv_heads_axis, None),
      key.shape,
      mesh,
      allow_unaligned_fallback=True,
  )
  query = _constrain_or_reshard(query, q_spec, mesh)
  key = _constrain_or_reshard(key, kv_spec, mesh)
  value = _constrain_or_reshard(value, kv_spec, mesh)
  return query, key, value, q_spec, kv_spec


def _validate_max_logit_value(
    max_logit_value: jax.Array | float | None,
    kernel: AttentionKernel,
    num_q_heads: int,
) -> jax.Array | None:
  """Validates runtime `max_logit_value` online-softmax bound across backends."""
  if max_logit_value is None:
    return None
  if kernel.splash.max_logit_const is not None:
    raise ValueError(
        "Cannot pass runtime max_logit_value when SplashConfig.max_logit_const "
        f"({kernel.splash.max_logit_const}) is already set."
    )
  if isinstance(max_logit_value, (int, float)) and float(max_logit_value) <= 0.0:
    raise ValueError(f"max_logit_value must be > 0 when set; got {max_logit_value!r}.")
  max_lv_arr = jnp.asarray(max_logit_value, dtype=jnp.float32)
  if max_lv_arr.ndim == 0:
    return max_lv_arr
  if max_lv_arr.shape == (num_q_heads,):
    if kernel.gqa_head_stacking:
      raise ValueError("Per-head 1D max_logit_value is not supported with gqa_head_stacking=True; pass a scalar bound.")
    return max_lv_arr
  raise ValueError(f"max_logit_value must be a scalar or have shape ({num_q_heads},); got {max_lv_arr.shape}.")


def _normalize_sequence_metadata(
    arr: jax.Array | None,
    *,
    batch: int,
    seq_len: int,
    spec: P | None,
    mesh: Any,
    name: str,
) -> jax.Array | None:
  """Validates and broadcast-normalizes `(batch, seq_len)` or `(1, seq_len)` sequence metadata."""
  if arr is None:
    return None
  if arr.ndim == 1 and arr.shape == (seq_len,):
    arr = arr[None, :]
  if arr.ndim == 2 and arr.shape in ((batch, seq_len), (1, seq_len)):
    target_shape = (batch, seq_len) if arr.shape[0] == 1 and batch > 1 else None
    return normalize_broadcast_sharding(
        arr,
        spec,
        mesh,
        target_shape=target_shape,
        allow_unaligned_fallback=True,
    )
  raise ValueError(f"{name} must have shape ({batch}, {seq_len}) or (1, {seq_len}); got {arr.shape}.")


def _xla_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    kernel: AttentionKernel,
    segment_ids: jax.Array | None,
    positions: jax.Array | None,
    sinks: jax.Array | None,
    max_logit_value: jax.Array | float | None = None,
    implementation: Literal["xla", "cudnn"] = "xla",
) -> jax.Array:
  """Portable XLA / cuDNN scaled dot-product attention via `jax.nn.dot_product_attention`.

  Note: `max_logit_value` / `SplashConfig.max_logit_const` is a single-pass
  Splash online-softmax running-max lower bound ($m_0$). XLA computes the exact
  two-pass row maximum and validates `max_logit_value` for cross-backend parity.
  """
  batch, q_len, num_q_heads, head_dim_qk = query.shape
  kv_len = key.shape[1]
  num_kv_heads = key.shape[2]
  head_dim_v = value.shape[3]

  if segment_ids is not None and q_len != kv_len:
    raise ValueError(
        f"segment_ids must have shape ({batch}, {q_len}) with q_len == kv_len; got {segment_ids.shape} "
        f"for q_len={q_len}, kv_len={kv_len}."
    )
  if sinks is not None and sinks.shape != (num_q_heads,):
    raise ValueError(f"sinks must have shape ({num_q_heads},); got {sinks.shape}.")
  _validate_max_logit_value(max_logit_value, kernel, num_q_heads)

  mesh = jax.sharding.get_abstract_mesh()
  query, key, value, out_spec, kv_spec = _maybe_constrain_xla_qkv(query, key, value, kernel)
  q_seq_spec = P(out_spec[0], out_spec[1]) if out_spec is not None else None
  k_seq_spec = P(kv_spec[0], kv_spec[1]) if kv_spec is not None else None
  segment_ids = _normalize_sequence_metadata(
      segment_ids,
      batch=batch,
      seq_len=q_len,
      spec=q_seq_spec,
      mesh=mesh,
      name="segment_ids",
  )
  if positions is not None:
    positions = _normalize_sequence_metadata(
        positions,
        batch=batch,
        seq_len=q_len,
        spec=q_seq_spec,
        mesh=mesh,
        name="positions",
    )

  # Fast native XLA dot_product_attention path when float32_logits is enabled and
  # soft-cap / sinks are unused. XLA's implementation="xla" hardcodes BF16_BF16_F32
  # for QK^T and fp32 softmax, so float32_logits=False uses the explicit einsum path.
  # Asymmetric head dims (e.g. MLA's qk_head_dim != v_head_dim) also use the einsum path.
  if (
      kernel.float32_logits
      and sinks is None
      and kernel.attn_logits_soft_cap is None
      and query.shape[-1] == value.shape[-1]
  ):
    q_in = query.astype(value.dtype)
    k_in = key.astype(value.dtype)
    v_in = value
    if positions is None and segment_ids is None:
      window_size = None
      if kernel.sliding_window is not None:
        left = kernel.sliding_window - 1
        right = 0 if kernel.causal else (kernel.sliding_window - 1)
        window_size = (left, right)
      out = jax.nn.dot_product_attention(
          q_in,
          k_in,
          v_in,
          scale=1.0,
          is_causal=kernel.causal,
          local_window_size=window_size,
          implementation=implementation,
      ).astype(value.dtype)
    else:
      q_pos = (
          jnp.arange(q_len, dtype=jnp.int32)[None, :]
          if positions is None
          else ensure_explicit_spec(positions, q_seq_spec, mesh)
      )
      k_pos = (
          jnp.arange(kv_len, dtype=jnp.int32)[None, :]
          if (positions is None or kv_len != q_len)
          else ensure_explicit_spec(positions, k_seq_spec, mesh)
      )
      mask = (
          (k_pos[..., None, :] <= q_pos[..., :, None])
          if kernel.causal
          else jnp.ones(q_pos.shape + (kv_len,), dtype=jnp.bool_)
      )
      if kernel.sliding_window is not None:
        left = kernel.sliding_window - 1
        right = 0 if kernel.causal else (kernel.sliding_window - 1)
        mask = (
            mask
            & ((q_pos[..., :, None] - left) <= k_pos[..., None, :])
            & (k_pos[..., None, :] <= (q_pos[..., :, None] + right))
        )
      q_seg = None if segment_ids is None else ensure_explicit_spec(segment_ids, q_seq_spec, mesh)
      k_seg = None if segment_ids is None else ensure_explicit_spec(segment_ids, k_seq_spec, mesh)
      if q_seg is not None and k_seg is not None:
        valid_seg = (q_seg[..., :, None] == k_seg[..., None, :]) & (q_seg[..., :, None] != 0) & (k_seg[..., None, :] != 0)
        mask = mask & valid_seg
      any_valid = jnp.any(mask, axis=-1, keepdims=True)
      fallback_row = jnp.arange(kv_len, dtype=jnp.int32)[None, None, :] == 0
      safe_mask = jnp.where(any_valid, mask, fallback_row)
      out = jax.nn.dot_product_attention(
          q_in,
          k_in,
          v_in,
          mask=safe_mask[:, None, :, :],
          scale=1.0,
          implementation=implementation,
      )
      out = jnp.where(any_valid[..., None], out, 0).astype(value.dtype)
      if q_seg is not None:
        out = jnp.where((q_seg != 0)[..., None, None], out, 0)
    out = _constrain_or_reshard(out, out_spec, mesh)
    if kernel.splash.residual_checkpoint_name is not None:
      out = checkpoint_name(out, kernel.splash.residual_checkpoint_name)
    return out

  groups = num_q_heads // num_kv_heads
  query_g = jnp.reshape(query, (batch, q_len, num_kv_heads, groups, head_dim_qk))
  einsum_dtype = jnp.float32 if kernel.float32_logits else None
  scores = jnp.einsum("btkgd,bskd->bkgts", query_g, key, preferred_element_type=einsum_dtype)
  if kernel.attn_logits_soft_cap is not None:
    cap = jnp.asarray(kernel.attn_logits_soft_cap, dtype=scores.dtype)
    scores = jnp.tanh(scores / cap) * cap

  q_pos = (
      jnp.arange(q_len, dtype=jnp.int32)[None, :]
      if positions is None
      else ensure_explicit_spec(positions, q_seq_spec, mesh)
  )
  k_pos = (
      jnp.arange(kv_len, dtype=jnp.int32)[None, :]
      if (positions is None or kv_len != q_len)
      else ensure_explicit_spec(positions, k_seq_spec, mesh)
  )
  mask = (
      (k_pos[..., None, :] <= q_pos[..., :, None])
      if kernel.causal
      else jnp.ones(q_pos.shape + (kv_len,), dtype=jnp.bool_)
  )
  if kernel.sliding_window is not None:
    left = kernel.sliding_window - 1
    right = 0 if kernel.causal else (kernel.sliding_window - 1)
    mask = (
        mask
        & ((q_pos[..., :, None] - left) <= k_pos[..., None, :])
        & (k_pos[..., None, :] <= (q_pos[..., :, None] + right))
    )
  q_seg = None if segment_ids is None else ensure_explicit_spec(segment_ids, q_seq_spec, mesh)
  k_seg = None if segment_ids is None else ensure_explicit_spec(segment_ids, k_seq_spec, mesh)
  if q_seg is not None and k_seg is not None:
    valid_seg = (q_seg[..., :, None] == k_seg[..., None, :]) & (q_seg[..., :, None] != 0) & (k_seg[..., None, :] != 0)
    mask = mask & valid_seg

  any_valid = jnp.any(mask, axis=-1, keepdims=True)
  if sinks is not None:
    mask_val = -1e4 if (not kernel.float32_logits and scores.dtype == jnp.float16) else -1e10
    scores = jnp.where(mask[:, None, None, :, :], scores, mask_val)
    if kernel.float32_logits:
      scores = scores.astype(jnp.float32)
    logits = jnp.reshape(scores, (batch, num_q_heads, q_len, kv_len))
    sink_col = jnp.broadcast_to(
        sinks.astype(logits.dtype).reshape((1, num_q_heads, 1, 1)),
        (batch, num_q_heads, q_len, 1),
    )
    logits_sharding = jax.typeof(logits).sharding
    if hasattr(logits_sharding, "spec"):
      logits_axes = tuple(logits_sharding.spec) + (None,) * (4 - len(logits_sharding.spec))
      sink_col = ensure_explicit_spec(sink_col, P(*logits_axes[:3], None), jax.sharding.get_abstract_mesh())
    logits_all = jnp.concatenate([logits, sink_col], axis=-1)
    local_max = jnp.max(logits_all, axis=-1, keepdims=True)
    local_exp_all = jnp.exp(logits_all - local_max)
    local_sum = jnp.sum(local_exp_all, axis=-1, keepdims=True)
    local_exp = local_exp_all[..., :kv_len]
  else:
    fallback_row = jnp.arange(kv_len, dtype=jnp.int32)[None, None, :] == 0
    safe_mask = jnp.where(any_valid, mask, fallback_row)
    mask_val = -1e4 if (not kernel.float32_logits and scores.dtype == jnp.float16) else -1e10
    scores = jnp.where(safe_mask[:, None, None, :, :], scores, mask_val)
    if kernel.float32_logits:
      scores = scores.astype(jnp.float32)
    logits = jnp.reshape(scores, (batch, num_q_heads, q_len, kv_len))
    local_max = jnp.max(logits, axis=-1, keepdims=True)
    local_exp = jnp.exp(logits - local_max)
    local_sum = jnp.sum(local_exp, axis=-1, keepdims=True)

  local_exp_grouped = jnp.reshape(local_exp.astype(value.dtype), (batch, num_kv_heads, groups, q_len, kv_len))
  out = jnp.einsum("bkgts,bskd->btkgd", local_exp_grouped, value)
  out = jnp.reshape(out, (batch, q_len, num_q_heads, head_dim_v))
  denom = jnp.transpose(jnp.where(local_sum > 0, local_sum, 1.0), (0, 2, 1, 3))
  out = (out / denom).astype(value.dtype)
  if sinks is None:
    out = jnp.where(any_valid[..., None], out, 0)
  if q_seg is not None:
    out = jnp.where((q_seg != 0)[..., None, None], out, 0)
  out = _constrain_or_reshard(out, out_spec, mesh)
  if kernel.splash.residual_checkpoint_name is not None:
    out = checkpoint_name(out, kernel.splash.residual_checkpoint_name)
  return out


def _remap_padding_segment_ids(segment_ids: jax.Array, offset: int = 0) -> jax.Array:
  """Maps `segment_ids == 0` padding slots to distinct negative IDs so Splash never sees 0/0 NaNs."""
  seq_len = segment_ids.shape[-1]
  neg_ids = -(jnp.arange(seq_len, dtype=jnp.int32) + 1 + offset)
  return jnp.where(segment_ids == 0, neg_ids, segment_ids.astype(jnp.int32))


def _cudnn_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    kernel: AttentionKernel,
    segment_ids: jax.Array | None,
    positions: jax.Array | None,
    sinks: jax.Array | None,
    max_logit_value: jax.Array | float | None = None,
) -> jax.Array:
  """GPU cuDNN flash attention backend; fails closed on non-GPU platforms."""
  platform = mesh_platform()
  if platform != "gpu":
    raise ValueError(
        f"KernelBackend 'cudnn' requires a GPU mesh/device; got platform {platform!r}. "
        "Use backend='auto' or 'jax' on non-GPU platforms."
    )
  return _xla_attention(
      query,
      key,
      value,
      kernel=kernel,
      segment_ids=segment_ids,
      positions=positions,
      sinks=sinks,
      max_logit_value=max_logit_value,
      implementation="cudnn",
  )


def _tokamax_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    kernel: AttentionKernel,
    segment_ids: jax.Array | None,
    positions: jax.Array | None,
    sinks: jax.Array | None,
    max_logit_value: jax.Array | float | None = None,
) -> jax.Array:
  """Tokamax dot-product attention backend with broadcast-sharding normalization."""
  tokamax = _import_tokamax(required=True)
  batch, q_len, num_q_heads, _ = query.shape
  kv_len = key.shape[1]

  if segment_ids is not None and q_len != kv_len:
    raise ValueError(
        f"segment_ids must have shape ({batch}, {q_len}) with q_len == kv_len; got {segment_ids.shape} "
        f"for q_len={q_len}, kv_len={kv_len}."
    )
  if sinks is not None or not kernel.float32_logits:
    if sinks is not None and sinks.shape != (num_q_heads,):
      raise ValueError(f"sinks must have shape ({num_q_heads},); got {sinks.shape}.")
    return _xla_attention(
        query,
        key,
        value,
        kernel=kernel,
        segment_ids=segment_ids,
        positions=positions,
        sinks=sinks,
        max_logit_value=max_logit_value,
    )
  _validate_max_logit_value(max_logit_value, kernel, num_q_heads)

  mesh = jax.sharding.get_abstract_mesh()
  query, key, value, out_spec, kv_spec = _maybe_constrain_xla_qkv(query, key, value, kernel)
  q_seq_spec = P(out_spec[0], out_spec[1]) if out_spec is not None else None
  k_seq_spec = P(kv_spec[0], kv_spec[1]) if kv_spec is not None else None
  segment_ids = _normalize_sequence_metadata(
      segment_ids,
      batch=batch,
      seq_len=q_len,
      spec=q_seq_spec,
      mesh=mesh,
      name="segment_ids",
  )
  if positions is not None:
    positions = _normalize_sequence_metadata(
        positions,
        batch=batch,
        seq_len=q_len,
        spec=q_seq_spec,
        mesh=mesh,
        name="positions",
    )

  q_in = query.astype(value.dtype)
  k_in = key.astype(value.dtype)
  v_in = value
  if positions is None and segment_ids is None and kernel.sliding_window is None:
    out = tokamax.dot_product_attention(
        q_in,
        k_in,
        v_in,
        scale=1.0,
        is_causal=kernel.causal,
        logits_soft_cap=kernel.attn_logits_soft_cap,
    ).astype(value.dtype)
  else:
    q_pos = (
        jnp.arange(q_len, dtype=jnp.int32)[None, :]
        if positions is None
        else ensure_explicit_spec(positions, q_seq_spec, mesh)
    )
    k_pos = (
        jnp.arange(kv_len, dtype=jnp.int32)[None, :]
        if (positions is None or kv_len != q_len)
        else ensure_explicit_spec(positions, k_seq_spec, mesh)
    )
    mask = (
        (k_pos[..., None, :] <= q_pos[..., :, None])
        if kernel.causal
        else jnp.ones(q_pos.shape + (kv_len,), dtype=jnp.bool_)
    )
    if kernel.sliding_window is not None:
      left = kernel.sliding_window - 1
      right = 0 if kernel.causal else (kernel.sliding_window - 1)
      mask = (
          mask
          & ((q_pos[..., :, None] - left) <= k_pos[..., None, :])
          & (k_pos[..., None, :] <= (q_pos[..., :, None] + right))
      )
    q_seg = None if segment_ids is None else ensure_explicit_spec(segment_ids, q_seq_spec, mesh)
    k_seg = None if segment_ids is None else ensure_explicit_spec(segment_ids, k_seq_spec, mesh)
    if q_seg is not None and k_seg is not None:
      valid_seg = (q_seg[..., :, None] == k_seg[..., None, :]) & (q_seg[..., :, None] != 0) & (k_seg[..., None, :] != 0)
      mask = mask & valid_seg
    any_valid = jnp.any(mask, axis=-1, keepdims=True)
    fallback_row = jnp.arange(kv_len, dtype=jnp.int32)[None, None, :] == 0
    safe_mask = jnp.where(any_valid, mask, fallback_row)
    out = tokamax.dot_product_attention(
        q_in,
        k_in,
        v_in,
        mask=safe_mask[:, None, :, :],
        scale=1.0,
        is_causal=False,
        logits_soft_cap=kernel.attn_logits_soft_cap,
    )
    out = jnp.where(any_valid[..., None], out, 0).astype(value.dtype)
    if q_seg is not None:
      out = jnp.where((q_seg != 0)[..., None, None], out, 0)
  out = _constrain_or_reshard(out, out_spec, mesh)
  if kernel.splash.residual_checkpoint_name is not None:
    out = checkpoint_name(out, kernel.splash.residual_checkpoint_name)
  return out


def _has_non_unit_unpacked_positions(positions: jax.Array | None, segment_ids: jax.Array | None) -> bool:
  """Returns True when `positions` without `segment_ids` is traced, shifted, or non-contiguous."""
  if positions is None or segment_ids is not None:
    return False
  try:
    pos_np = np.asarray(positions)
  except jax.errors.TracerArrayConversionError:
    return True
  if pos_np.shape[-1] == 0:
    return False
  if not np.all(pos_np[..., 0] == 0):
    return True
  return bool(pos_np.shape[-1] > 1 and not np.all(np.diff(pos_np, axis=-1) == 1))


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1))
def _call_splash_preserve_sinks_dtype(
    mtk_splash: Any,
    sinks_dtype: Any,
    kern_l: Any,
    qi: jax.Array,
    ki: jax.Array,
    vi: jax.Array,
    sqi: jax.Array | None,
    ski: jax.Array | None,
    sinks_vec: jax.Array,
    mlv_vec: jax.Array | None,
) -> jax.Array:
  """Calls a Splash kernel while ensuring `dsinks` matches `sinks_vec.dtype`.

  Upstream `tokamax._src.ops.splash_attention._splash_attention_bwd` reduces
  `sinks_exp.astype(o.dtype) * o * do`, returning a `bfloat16` cotangent for
  `float32` `sinks` under `bfloat16` activations. Casting `dsinks` back to
  `sinks_dtype` prevents JAX cotangent dtype mismatches when `sinks` has
  another consumer or crosses `shard_map`.
  """
  del sinks_dtype
  seg = None if sqi is None else mtk_splash.SegmentIds(sqi, ski)
  return kern_l(qi, ki, vi, seg, sinks_vec, max_logit_value=mlv_vec)


def _call_splash_preserve_sinks_dtype_fwd(
    mtk_splash: Any,
    sinks_dtype: Any,
    kern_l: Any,
    qi: jax.Array,
    ki: jax.Array,
    vi: jax.Array,
    sqi: jax.Array | None,
    ski: jax.Array | None,
    sinks_vec: jax.Array,
    mlv_vec: jax.Array | None,
) -> tuple[jax.Array, Any]:
  """Forward pass for `_call_splash_preserve_sinks_dtype`, capturing the inner VJP."""
  del sinks_dtype

  def _fn(q_: jax.Array, k_: jax.Array, v_: jax.Array, s_: jax.Array) -> jax.Array:
    seg = None if sqi is None else mtk_splash.SegmentIds(sqi, ski)
    return kern_l(q_, k_, v_, seg, s_, max_logit_value=mlv_vec)

  out, vjp_fn = jax.vjp(_fn, qi, ki, vi, sinks_vec)
  return out, vjp_fn


def _call_splash_preserve_sinks_dtype_bwd(
    mtk_splash: Any,
    sinks_dtype: Any,
    vjp_fn: Any,
    do: jax.Array,
) -> tuple[None, jax.Array, jax.Array, jax.Array, None, None, jax.Array | None, None]:
  """Backward pass for `_call_splash_preserve_sinks_dtype`, casting `dsinks` back to `sinks_dtype`."""
  del mtk_splash
  dq, dk, dv, dsinks = vjp_fn(do)
  if dsinks is not None and dsinks.dtype != sinks_dtype:
    dsinks = dsinks.astype(sinks_dtype)
  return None, dq, dk, dv, None, None, dsinks, None


_call_splash_preserve_sinks_dtype.defvjp(
    _call_splash_preserve_sinks_dtype_fwd,
    _call_splash_preserve_sinks_dtype_bwd,
)


def _splash_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    kernel: AttentionKernel,
    segment_ids: jax.Array | None,
    positions: jax.Array | None = None,
    sinks: jax.Array | None,
    max_logit_value: jax.Array | float | None,
) -> jax.Array:
  """Sharded Pallas Splash attention supporting SEQ_MINOR, SWA, packing, and 2x GQA head stacking."""
  mtk_splash, _, _ = _import_splash()
  batch, q_len, num_q_heads, head_dim_qk = query.shape
  kv_len = key.shape[1]
  num_kv_heads = key.shape[2]
  head_dim_v = value.shape[3]

  if q_len < _SPLASH_TILE_ALIGNMENT or q_len % _SPLASH_TILE_ALIGNMENT != 0:
    raise ValueError(f"Splash attention requires q_len to be a multiple of {_SPLASH_TILE_ALIGNMENT}; got q_len={q_len}.")
  if kv_len < _SPLASH_TILE_ALIGNMENT or kv_len % _SPLASH_TILE_ALIGNMENT != 0:
    raise ValueError(
        f"Splash attention requires kv_len to be a multiple of {_SPLASH_TILE_ALIGNMENT}; got kv_len={kv_len}."
    )
  if segment_ids is not None and q_len != kv_len:
    raise ValueError(
        f"Splash segment_ids must have shape ({batch}, {q_len}) with q_len == kv_len; got {segment_ids.shape} "
        f"for q_len={q_len}, kv_len={kv_len}."
    )
  if _has_non_unit_unpacked_positions(positions, segment_ids):
    raise ValueError(
        "Splash attention requires unit-step contiguous positions when segment_ids is None "
        "(pass positions=None under jit, pass segment_ids for packed sequences, or use backend='auto', 'jax', or 'tokamax')."
    )
  if sinks is not None and sinks.shape != (num_q_heads,):
    raise ValueError(f"sinks must have shape ({num_q_heads},); got {sinks.shape}.")

  mesh = mesh_in_scope()
  plat = mesh_platform(mesh)
  if plat != "tpu" and not (plat == "cpu" and kernel.splash.allow_cpu_interpret):
    raise ValueError(
        f"KernelBackend 'splash' requires a TPU mesh/device; got platform {plat!r}. "
        "Use backend='auto' or 'jax' on non-TPU platforms."
    )
  raw_q_spec = normalize_broadcast_spec(
      P(kernel.batch, kernel.length, kernel.heads, None),
      query.shape,
      mesh,
  )
  raw_kv_spec = normalize_broadcast_spec(
      P(kernel.batch, kernel.kv_length, kernel.kv_heads, None),
      key.shape,
      mesh,
  )
  assert raw_q_spec is not None and raw_kv_spec is not None
  batch_axis = raw_q_spec[0]
  length_axis = raw_q_spec[1]
  heads_axis = raw_q_spec[2]
  kv_length_axis = raw_kv_spec[1]
  kv_heads_axis = raw_kv_spec[2]
  if segment_ids is not None:
    segment_ids = _normalize_sequence_metadata(
        segment_ids,
        batch=batch,
        seq_len=q_len,
        spec=P(batch_axis, length_axis),
        mesh=mesh,
        name="Splash segment_ids",
    )
  if positions is not None:
    positions = _normalize_sequence_metadata(
        positions,
        batch=batch,
        seq_len=q_len,
        spec=P(batch_axis, length_axis),
        mesh=mesh,
        name="positions",
    )

  batch_shards = mesh_axis_size(mesh, batch_axis)
  head_shards = mesh_axis_size(mesh, heads_axis)
  kv_head_shards = mesh_axis_size(mesh, kv_heads_axis)
  q_seq_shards = mesh_axis_size(mesh, length_axis)
  kv_seq_shards = mesh_axis_size(mesh, kv_length_axis)

  problem = _splash_layout_problem(
      num_q_heads=num_q_heads,
      num_kv_heads=num_kv_heads,
      head_shards=head_shards,
      kv_head_shards=kv_head_shards,
      q_seq_shards=q_seq_shards,
      kv_seq_shards=kv_seq_shards,
      heads_axis=heads_axis,
      kv_heads_axis=kv_heads_axis,
      kv_length=kernel.kv_length,
      gqa_head_stacking=kernel.gqa_head_stacking,
  )
  if problem is not None:
    exc_type, message = problem
    raise exc_type(message)
  if batch % batch_shards != 0:
    raise ValueError(f"Batch size ({batch}) is not divisible by batch shards ({batch_shards}) on axis {batch_axis!r}.")
  if kernel.gqa_head_stacking:
    if q_len != kv_len:
      raise ValueError(f"gqa_head_stacking=True requires q_len == kv_len; got {q_len} vs {kv_len}.")
    if head_dim_qk != 64 or head_dim_v != 64:
      raise ValueError(
          f"gqa_head_stacking=True requires head_dim == 64 for Q/K/V; got D_qk={head_dim_qk}, D_v={head_dim_v}."
      )
    if sinks is not None:
      raise ValueError("gqa_head_stacking=True does not support attention sinks.")

  effective_q_len = 2 * q_len if kernel.gqa_head_stacking else q_len
  if effective_q_len % (q_seq_shards * _SPLASH_TILE_ALIGNMENT) != 0:
    raise ValueError(
        f"Effective query length ({effective_q_len}) must be divisible by "
        f"q_seq_shards * {_SPLASH_TILE_ALIGNMENT} ({q_seq_shards * _SPLASH_TILE_ALIGNMENT})."
    )

  splash_cfg = kernel.splash.resolve(
      effective_q_len // q_seq_shards,
      kv_len,
      attn_logits_soft_cap=kernel.attn_logits_soft_cap,
      interpret=not is_tpu_mesh(mesh),
  )
  mask = _build_single_head_mask(
      q_len,
      kv_len,
      causal=kernel.causal,
      sliding_window=kernel.sliding_window,
      gqa_head_stacking=kernel.gqa_head_stacking,
      q_seq_shards=q_seq_shards,
  )
  splash_kern = _build_splash_kernel(mask, q_seq_shards, splash_cfg)
  splash_kern_spec = splash_kern.manual_sharding_spec(NamedSharding(mesh, P(length_axis)))

  max_lv_arr = _validate_max_logit_value(max_logit_value, kernel, num_q_heads)
  max_lv_spec: P | None = None
  if max_lv_arr is not None:
    max_lv_spec = P() if max_lv_arr.ndim == 0 else P(heads_axis)

  q_spec = P(batch_axis, length_axis, heads_axis, None)
  kv_spec = P(batch_axis, kv_length_axis, kv_heads_axis, None)
  seg_q_spec = None if segment_ids is None else P(batch_axis, length_axis)
  seg_kv_spec = None if segment_ids is None else P(batch_axis, None)
  sinks_spec = None if sinks is None else P(heads_axis)

  seg_clean = None if segment_ids is None else _remap_padding_segment_ids(segment_ids)
  pad_qk = (-head_dim_qk) % _SPLASH_TILE_ALIGNMENT
  pad_v = (-head_dim_v) % _SPLASH_TILE_ALIGNMENT

  def _per_shard(ql, kl, vl, seg_ql, seg_kvl, sinks_l, mlv_l, kern_l):  # pylint: disable=too-many-positional-arguments
    b_l, sq_l, hq_l, _ = ql.shape
    hkv_l = kl.shape[2]
    if pad_qk:
      ql = jnp.pad(ql, ((0, 0), (0, 0), (0, 0), (0, pad_qk)))
      kl = jnp.pad(kl, ((0, 0), (0, 0), (0, 0), (0, pad_qk)))
    if pad_v:
      vl = jnp.pad(vl, ((0, 0), (0, 0), (0, 0), (0, pad_v)))
    padded_qk = ql.shape[-1]
    padded_v = vl.shape[-1]
    if padded_qk != padded_v:
      target_d = max(padded_qk, padded_v)
      if padded_qk < target_d:
        ql = jnp.pad(ql, ((0, 0), (0, 0), (0, 0), (0, target_d - padded_qk)))
        kl = jnp.pad(kl, ((0, 0), (0, 0), (0, 0), (0, target_d - padded_qk)))
      if padded_v < target_d:
        vl = jnp.pad(vl, ((0, 0), (0, 0), (0, 0), (0, target_d - padded_v)))
    target_d = ql.shape[-1]

    if kernel.gqa_head_stacking:
      g_l = hq_l // hkv_l
      q_swapped = (
          ql.reshape((b_l, sq_l, hkv_l, g_l // 2, 2, target_d))
          .transpose((0, 2, 3, 1, 4, 5))
          .reshape((b_l, hq_l // 2, 2 * sq_l, target_d))
      )
      eff_hq = hq_l // 2
      seg_q_eff = None if seg_ql is None else jnp.repeat(seg_ql, 2, axis=-1)
    else:
      q_swapped = jnp.swapaxes(ql, 1, 2)
      eff_hq = hq_l
      seg_q_eff = seg_ql

    k_swapped = jnp.swapaxes(kl, 1, 2)
    v_swapped = jnp.swapaxes(vl, 1, 2)
    mlv_vec = None if mlv_l is None else jnp.broadcast_to(mlv_l, (eff_hq,))
    sinks_vec = None if sinks_l is None else sinks_l.astype(jnp.float32)

    if sinks_vec is not None:
      if seg_q_eff is None:
        out_swapped = jax.vmap(
            lambda qi, ki, vi: _call_splash_preserve_sinks_dtype(
                mtk_splash, sinks_vec.dtype, kern_l, qi, ki, vi, None, None, sinks_vec, mlv_vec
            )
        )(q_swapped, k_swapped, v_swapped)
      else:
        out_swapped = jax.vmap(
            lambda qi, ki, vi, sqi, ski: _call_splash_preserve_sinks_dtype(
                mtk_splash, sinks_vec.dtype, kern_l, qi, ki, vi, sqi, ski, sinks_vec, mlv_vec
            )
        )(q_swapped, k_swapped, v_swapped, seg_q_eff, seg_kvl)
    elif seg_q_eff is None:
      out_swapped = jax.vmap(lambda qi, ki, vi: kern_l(qi, ki, vi, None, None, max_logit_value=mlv_vec))(
          q_swapped, k_swapped, v_swapped
      )
    else:
      out_swapped = jax.vmap(
          lambda qi, ki, vi, sqi, ski: kern_l(
              qi,
              ki,
              vi,
              mtk_splash.SegmentIds(sqi, ski),
              None,
              max_logit_value=mlv_vec,
          )
      )(q_swapped, k_swapped, v_swapped, seg_q_eff, seg_kvl)

    out_sliced = out_swapped[..., :head_dim_v]
    if kernel.gqa_head_stacking:
      out_local = (
          out_sliced.reshape((b_l, hq_l // 2, sq_l, 2, head_dim_v))
          .transpose((0, 2, 1, 3, 4))
          .reshape((b_l, sq_l, hq_l, head_dim_v))
      )
    else:
      out_local = jnp.swapaxes(out_sliced, 1, 2)
    return out_local.astype(value.dtype)

  sharded_fn = jax.shard_map(
      _per_shard,
      mesh=mesh,
      in_specs=(
          q_spec,
          kv_spec,
          kv_spec,
          seg_q_spec,
          seg_kv_spec,
          sinks_spec,
          max_lv_spec,
          splash_kern_spec,
      ),
      out_specs=q_spec,
      check_vma=False,
  )
  q_in = ensure_explicit_spec(query, q_spec, mesh)
  k_in = ensure_explicit_spec(key, kv_spec, mesh)
  v_in = ensure_explicit_spec(value, kv_spec, mesh)
  seg_q_in = ensure_explicit_spec(seg_clean, seg_q_spec, mesh)
  seg_kv_in = ensure_explicit_spec(seg_clean, seg_kv_spec, mesh)
  sinks_in = ensure_explicit_spec(sinks, sinks_spec, mesh)
  max_lv_in = ensure_explicit_spec(max_lv_arr, max_lv_spec, mesh)
  splash_kern_in = jax.tree.map(
      lambda leaf, spec: ensure_explicit_spec(leaf, spec, mesh) if isinstance(leaf, jax.Array) else leaf,
      splash_kern,
      splash_kern_spec,
      is_leaf=lambda x: x is None,
  )
  out = sharded_fn(q_in, k_in, v_in, seg_q_in, seg_kv_in, sinks_in, max_lv_in, splash_kern_in)
  if segment_ids is not None:
    seg_orig_q = ensure_explicit_spec(segment_ids, seg_q_spec, mesh)
    out = jnp.where((seg_orig_q != 0)[..., None, None], out, 0)
  return out


def dot_product_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    kernel: AttentionKernel = XLA_ATTENTION,
    backend: str | KernelBackend | None = None,
    segment_ids: jax.Array | None = None,
    positions: jax.Array | None = None,
    sinks: jax.Array | None = None,
    max_logit_value: jax.Array | float | None = None,
) -> jax.Array:
  """Dispatches scaled dot-product attention (`query` pre-scaled) to `backend` or `kernel.backend`."""
  if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
    raise ValueError(
        f"query, key, value must be rank-4 (batch, length, heads, head_dim); "
        f"got shapes {query.shape}, {key.shape}, {value.shape}."
    )
  if key.shape[0] != value.shape[0]:
    raise ValueError(
        f"Batch size mismatch across query ({query.shape[0]}), key ({key.shape[0]}), value ({value.shape[0]})."
    )
  if key.shape[0] == 1 and query.shape[0] > 1:
    active_mesh = _active_mesh_or_none()
    kv_raw_spec = P(kernel.batch, kernel.kv_length, kernel.kv_heads, None)
    key = normalize_broadcast_sharding(
        key,
        kv_raw_spec,
        active_mesh,
        target_shape=(query.shape[0],) + key.shape[1:],
        allow_unaligned_fallback=True,
    )
    value = normalize_broadcast_sharding(
        value,
        kv_raw_spec,
        active_mesh,
        target_shape=(query.shape[0],) + value.shape[1:],
        allow_unaligned_fallback=True,
    )
    assert key is not None and value is not None
  elif query.shape[0] != key.shape[0]:
    raise ValueError(
        f"Batch size mismatch across query ({query.shape[0]}), key ({key.shape[0]}), value ({value.shape[0]})."
    )
  if key.shape[1] != value.shape[1] or key.shape[2] != value.shape[2]:
    raise ValueError(f"Key ({key.shape}) and value ({value.shape}) must match in sequence length and kv_heads.")
  if query.shape[3] != key.shape[3]:
    raise ValueError(f"Query head_dim ({query.shape[3]}) must match key head_dim ({key.shape[3]}).")
  if key.shape[2] <= 0 or query.shape[2] % key.shape[2] != 0:
    raise ValueError(f"Query heads ({query.shape[2]}) must be a positive multiple of KV heads ({key.shape[2]}).")

  if backend is not None:
    resolved_backend: str = resolve_kernel_backend(
        backend,
        mesh=_active_mesh_or_none(),
        seq_len=query.shape[1],
        allow_legacy_aliases=True,
    ).value
    if resolved_backend == "splash" and kernel.splash.allow_cpu_interpret:
      kernel = dataclasses.replace(kernel, splash=dataclasses.replace(kernel.splash, allow_cpu_interpret=False))
  elif kernel.backend == "auto":
    resolved_backend = resolve_kernel_backend(
        KernelBackend.AUTO,
        mesh=_active_mesh_or_none(),
        seq_len=query.shape[1],
    ).value
  else:
    resolved_backend = str(kernel.backend)

  if resolved_backend in ("xla", "jax"):
    return _xla_attention(
        query,
        key,
        value,
        kernel=kernel,
        segment_ids=segment_ids,
        positions=positions,
        sinks=sinks,
        max_logit_value=max_logit_value,
        implementation="xla",
    )
  if resolved_backend == "cudnn":
    return _cudnn_attention(
        query,
        key,
        value,
        kernel=kernel,
        segment_ids=segment_ids,
        positions=positions,
        sinks=sinks,
        max_logit_value=max_logit_value,
    )
  if resolved_backend == "tokamax":
    return _tokamax_attention(
        query,
        key,
        value,
        kernel=kernel,
        segment_ids=segment_ids,
        positions=positions,
        sinks=sinks,
        max_logit_value=max_logit_value,
    )
  if resolved_backend == "splash":
    non_unit_positions = _has_non_unit_unpacked_positions(positions, segment_ids)
    if kernel.allow_xla_fallback and (
        query.shape[1] < _SPLASH_TILE_ALIGNMENT
        or query.shape[1] % _SPLASH_TILE_ALIGNMENT != 0
        or key.shape[1] < _SPLASH_TILE_ALIGNMENT
        or key.shape[1] % _SPLASH_TILE_ALIGNMENT != 0
        or non_unit_positions
    ):
      return _xla_attention(
          query,
          key,
          value,
          kernel=kernel,
          segment_ids=segment_ids,
          positions=positions,
          sinks=sinks,
          max_logit_value=max_logit_value,
          implementation="xla",
      )
    return _splash_attention(
        query,
        key,
        value,
        kernel=kernel,
        segment_ids=segment_ids,
        positions=positions,
        sinks=sinks,
        max_logit_value=max_logit_value,
    )
  raise ValueError(f"Unsupported attention backend: {resolved_backend!r}.")


# ==============================================================================
# Pure-JAX Chunked Gated DeltaNet & Context-Parallel Sequence Recurrence / Conv1D
# ==============================================================================


def _l2norm_f32(x: jax.Array, dim: int = -1, eps: float = 1e-6) -> jax.Array:
  """L2 normalization computed in float32, preserving input dtype."""
  x_f32 = x.astype(jnp.float32)
  inv_norm = jax.lax.rsqrt(jnp.sum(x_f32 * x_f32, axis=dim, keepdims=True) + eps)
  return (x_f32 * inv_norm).astype(x.dtype)


def _block_doubling_unit_lower_inverse_impl(s_mat: jax.Array, chunk_size: int) -> jax.Array:
  """Computes the exact inverse of `(I + s_mat)` for strictly lower-triangular `s_mat` via MXU matmuls.

  Bottom-up block doubling: starting from `1x1` blocks (`inverse = I`), each level merges adjacent
  `b x b` diagonal blocks whose inverses `A11^-1` and `A22^-1` are already known, using
  `[[A11, 0], [A21, A22]]^-1 = [[A11^-1, 0], [-A22^-1 A21 A11^-1, A22^-1]]`.
  """
  prec = jax.lax.Precision.HIGHEST
  ar = jnp.arange(chunk_size)
  inv = jnp.broadcast_to(jnp.eye(chunk_size, dtype=jnp.float32), s_mat.shape)
  b = 1
  while b < chunk_size:
    cross = ((ar[:, None] // (2 * b)) == (ar[None, :] // (2 * b))) & ((ar[:, None] // b) == (ar[None, :] // b) + 1)
    off = jnp.matmul(jnp.matmul(inv, jnp.where(cross, s_mat, 0.0), precision=prec), inv, precision=prec)
    inv = inv - jnp.where(cross, off, 0.0)
    b *= 2
  return inv


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def _block_doubling_unit_lower_inverse_f32(s_mat: jax.Array, chunk_size: int) -> jax.Array:
  """float32-only core of the block-doubling inverse with an analytical 2-matmul VJP."""
  return _block_doubling_unit_lower_inverse_impl(s_mat, chunk_size)


def _block_doubling_unit_lower_inverse_fwd(s_mat: jax.Array, chunk_size: int) -> tuple[jax.Array, jax.Array]:
  inv = _block_doubling_unit_lower_inverse_impl(s_mat, chunk_size)
  return inv, inv


def _block_doubling_unit_lower_inverse_bwd(chunk_size: int, inv: jax.Array, d_inv: jax.Array) -> tuple[jax.Array]:
  prec = jax.lax.Precision.HIGHEST
  inv_t = jnp.swapaxes(inv, -1, -2)
  d_s = -jnp.matmul(jnp.matmul(inv_t, d_inv, precision=prec), inv_t, precision=prec)
  mask = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=bool), k=-1)
  return (jnp.where(mask, d_s, 0.0),)


_block_doubling_unit_lower_inverse_f32.defvjp(
    _block_doubling_unit_lower_inverse_fwd,
    _block_doubling_unit_lower_inverse_bwd,
)


def block_doubling_unit_lower_inverse(s_mat: jax.Array, chunk_size: int) -> jax.Array:
  """Computes `(I + s_mat)^-1` with an analytical 2-matmul VJP instead of differentiating through `log2(C)` stages."""
  return _block_doubling_unit_lower_inverse_f32(s_mat.astype(jnp.float32), chunk_size)


def compute_segment_resets(segment_ids: jax.Array, prev_last_seg: jax.Array | None = None) -> jax.Array:
  """Returns boolean mask [B, S] that is True where state resets before a packed segment."""
  seg = segment_ids.astype(jnp.int32)
  valid = seg != 0
  if prev_last_seg is None:
    prev_seg = jnp.concatenate([seg[:, :1], seg[:, :-1]], axis=1)
    had_valid_before = jnp.cumsum(valid.astype(jnp.int32), axis=1) > valid.astype(jnp.int32)
    return valid & (seg != prev_seg) & had_valid_before
  return valid & (seg != jnp.concatenate([prev_last_seg.astype(jnp.int32), seg[:, :-1]], axis=1))


def _solve_gdn_chunk_terms(
    k_in: jax.Array,
    v_raw_i: jax.Array,
    beta_i: jax.Array,
    g_raw_i: jax.Array,
    seg_c_i: jax.Array | None,
    seg_group_c_i: jax.Array | None,
    prev_group_i: jax.Array | None,
    chunk_size: int,
    chunk_inverse: str,
    rep: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, Any, Any, Any]:
  """Computes `(v_inv, k_cumdecay, decay_mask, g_cumsum, from_prev, in_last, keep_carry)` for one chunk."""
  b, h_k, _, d_k = k_in.shape
  h, _, d_v = v_raw_i.shape[1:]
  prec = jax.lax.Precision.HIGHEST
  beta_ci = jnp.expand_dims(beta_i, -1)
  v_beta_i = v_raw_i * beta_ci
  if seg_c_i is None or seg_group_c_i is None or prev_group_i is None:
    g_i = jnp.cumsum(g_raw_i, axis=-1)
    dm_i = jnp.tril(jnp.exp(jnp.tril(jnp.expand_dims(g_i, -1) - jnp.expand_dims(g_i, -2))))
    strict_decay_i = jnp.tril(dm_i, k=-1)
    from_prev_i = in_last_i = keep_carry_i = None
  else:
    tril_f32 = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=jnp.float32))
    # Reset g cumsum per contiguous segment run (keeping trailing pad in the run so g==0 preserves end cumsum).
    same_run_ij = seg_group_c_i[:, :, None] == seg_group_c_i[:, None, :]
    g_i = jnp.matmul(g_raw_i, jnp.swapaxes(jnp.where(same_run_ij, tril_f32, 0.0), -1, -2), precision=prec)
    g_diff_i = jnp.expand_dims(g_i, -1) - jnp.expand_dims(g_i, -2)
    from_prev_i = ((seg_c_i != 0) & (seg_group_c_i == prev_group_i[:, None]))[:, None, :]
    in_last_i = ((seg_c_i != 0) & (seg_group_c_i == seg_group_c_i[:, -1:]))[:, None, :]
    keep_carry_i = (seg_group_c_i[:, -1] == prev_group_i)[:, None]
    tril_mask = tril_f32.astype(jnp.bool_)
    same_seg_ij = (
        (seg_c_i[:, None, :, None] != 0)
        & (seg_c_i[:, None, None, :] != 0)
        & (seg_group_c_i[:, None, :, None] == seg_group_c_i[:, None, None, :])
    )
    causal_same = same_seg_ij & tril_mask
    dm_i = jnp.where(causal_same, jnp.exp(jnp.where(causal_same, g_diff_i, 0.0)), 0.0)
    strict_decay_i = jnp.where(same_seg_ij & jnp.tril(tril_mask, k=-1), dm_i, 0.0)

  kk_i = jnp.matmul(k_in, jnp.swapaxes(k_in, -1, -2), precision=prec)
  if rep == 1:
    k_beta_i, s_mat_i = k_in * beta_ci, kk_i * beta_ci * strict_decay_i
  else:
    beta_grp_i = beta_ci.reshape(b, h_k, rep, chunk_size, 1)
    k_beta_i = (k_in[:, :, None, :, :] * beta_grp_i).reshape(b, h, chunk_size, d_k)
    s_mat_i = (kk_i[:, :, None, :, :] * beta_grp_i).reshape(b, h, chunk_size, chunk_size) * strict_decay_i
  k_beta_g_i = (
      k_beta_i * jnp.expand_dims(jnp.exp(g_i), -1)
      if from_prev_i is None
      else jnp.where(
          from_prev_i[..., None], k_beta_i * jnp.expand_dims(jnp.exp(jnp.where(from_prev_i, g_i, 0.0)), -1), 0.0
      )
  )
  rhs_i = jnp.concatenate([v_beta_i, k_beta_g_i], axis=-1)
  if chunk_inverse == "block_doubling":
    solved_i = jnp.matmul(block_doubling_unit_lower_inverse(s_mat_i, chunk_size), rhs_i, precision=prec)
  else:
    i_plus_s_i = jnp.eye(chunk_size, dtype=jnp.float32) + s_mat_i
    solved_i = jax.scipy.linalg.solve_triangular(i_plus_s_i, rhs_i, lower=True, unit_diagonal=True)
  v_i, k_cd_i = jnp.split(solved_i, [d_v], axis=-1)
  return v_i, k_cd_i, dm_i, g_i, from_prev_i, in_last_i, keep_carry_i


def _gdn_chunk_inputs(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    chunk_size: int,
    use_qk_l2norm_in_kernel: bool,
    chunk_inverse: str,
    segment_ids: jax.Array | None = None,
    prev_last_seg: jax.Array | None = None,
) -> tuple[tuple[Any, ...], tuple[int, int, int, int]]:
  """Shared chunked GDN per-chunk input builder with optional cross-shard `prev_last_seg`."""
  if chunk_inverse not in ("solve", "block_doubling"):
    raise ValueError(f"Expected chunk_inverse in ('solve', 'block_doubling'), got {chunk_inverse!r}.")
  if segment_ids is not None and segment_ids.shape != (query.shape[0], query.shape[1]):
    raise ValueError(f"segment_ids shape {segment_ids.shape} must match (batch, seq_len)={query.shape[:2]}.")
  if segment_ids is not None:
    valid_tok = segment_ids != 0
    query, key, value = (jnp.where(valid_tok[:, :, None, None], x, 0.0) for x in (query, key, value))
    beta, g = (jnp.where(valid_tok[:, :, None], x, 0.0) for x in (beta, g))
  if use_qk_l2norm_in_kernel:
    query, key = _l2norm_f32(query, dim=-1, eps=1e-6), _l2norm_f32(key, dim=-1, eps=1e-6)

  query, key, value, beta, g = (jnp.swapaxes(x.astype(jnp.float32), 1, 2) for x in (query, key, value, beta, g))
  b, h_k, s, d_k = key.shape
  if query.shape[1] != h_k:
    raise ValueError(f"Expected query heads ({query.shape[1]}) to match key heads ({h_k}).")
  h = value.shape[1]
  if h % h_k != 0:
    raise ValueError(f"Expected value heads ({h}) divisible by key heads ({h_k}).")
  d_v = value.shape[-1]
  pad_size = (chunk_size - s % chunk_size) % chunk_size
  seg = None if segment_ids is None else segment_ids.astype(jnp.int32)
  if pad_size > 0:
    query, key, value = (jnp.pad(x, ((0, 0), (0, 0), (0, pad_size), (0, 0))) for x in (query, key, value))
    beta, g = (jnp.pad(x, ((0, 0), (0, 0), (0, pad_size))) for x in (beta, g))
    if seg is not None:
      seg = jnp.pad(seg, ((0, 0), (0, pad_size)), constant_values=0)

  total_s = s + pad_size
  num_chunks = total_s // chunk_size
  query = (query * (1.0 / jnp.sqrt(d_k))).reshape(b, h_k, num_chunks, chunk_size, d_k)
  key = key.reshape(b, h_k, num_chunks, chunk_size, d_k)
  value_c = value.reshape(b, h, num_chunks, chunk_size, d_v)
  beta_raw = beta.reshape(b, h, num_chunks, chunk_size)
  g_raw = g.reshape(b, h, num_chunks, chunk_size)
  q_t, k_t = jnp.moveaxis(query, 2, 0), jnp.moveaxis(key, 2, 0)
  v_t, b_t, g_t = (jnp.moveaxis(x, 2, 0) for x in (value_c, beta_raw, g_raw))

  if seg is None:
    seg_t: tuple[Any, Any, Any] = (None, None, None)
  else:
    seg_group = jnp.cumsum(compute_segment_resets(seg, prev_last_seg=prev_last_seg).astype(jnp.int32), axis=1)
    seg_c, seg_group_c = seg.reshape(b, num_chunks, chunk_size), seg_group.reshape(b, num_chunks, chunk_size)
    first_prev = seg_group_c[:, :1, 0] if prev_last_seg is None else jnp.zeros((b, 1), dtype=jnp.int32)
    prev_chunk_group = jnp.concatenate([first_prev, seg_group_c[:, :-1, -1]], axis=1)
    seg_t = (jnp.moveaxis(seg_c, 1, 0), jnp.moveaxis(seg_group_c, 1, 0), jnp.moveaxis(prev_chunk_group, 1, 0))

  return (q_t, k_t, v_t, b_t, g_t, *seg_t), (b, h, d_k, d_v)


def gdn_chunk_inputs(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    chunk_size: int,
    use_qk_l2norm_in_kernel: bool,
    chunk_inverse: str,
    segment_ids: jax.Array | None = None,
) -> tuple[tuple[Any, ...], tuple[int, int, int, int]]:
  """Per-chunk inputs of the chunked delta rule, chunk axis leading, and the `(B, H, D_k, D_v)` state shape."""
  return _gdn_chunk_inputs(
      query, key, value, g, beta, chunk_size, use_qk_l2norm_in_kernel, chunk_inverse, segment_ids=segment_ids
  )


def _chunk_boundary_decay(
    k_i: jax.Array, g_i: jax.Array, in_last_i: jax.Array | None, keep_carry_i: jax.Array | None
) -> tuple[jax.Array, jax.Array]:
  """Computes carry-decay and key-decay factors at chunk end, zeroed across segment resets."""
  if in_last_i is None or keep_carry_i is None:
    return jnp.expand_dims(jnp.exp(g_i[..., -1:]), -1), k_i * jnp.expand_dims(jnp.exp(g_i[..., -1:] - g_i), -1)
  decay_last = jnp.where(
      keep_carry_i[..., None, None], jnp.expand_dims(jnp.exp(jnp.where(keep_carry_i, g_i[..., -1], 0.0)), (-1, -2)), 0.0
  )
  k_decay = jnp.where(
      in_last_i[..., None], k_i * jnp.expand_dims(jnp.exp(jnp.where(in_last_i, g_i[..., -1:] - g_i, 0.0)), -1), 0.0
  )
  return decay_last, k_decay


def gdn_chunk_scan(
    xs: tuple[Any, ...],
    init_state: jax.Array,
    *,
    chunk_inverse: str = "block_doubling",
    remat_chunks: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Carries the recurrent state over chunks; returns the final state and the `(B, H, S_padded, D_v)` output."""
  prec = jax.lax.Precision.HIGHEST
  b, h, d_k, _ = init_state.shape
  h_k, chunk_size = xs[0].shape[2], xs[0].shape[3]
  rep = h // h_k

  def _chunk_step(carry, step_xs):
    q_in, k_in, *solve_args = step_xs
    v_i, k_cd_i, dm_i, g_i, from_prev_i, in_last_i, keep_carry_i = _solve_gdn_chunk_terms(
        k_in, *solve_args, chunk_size, chunk_inverse, rep
    )
    qk = jnp.matmul(q_in, jnp.swapaxes(k_in, -1, -2), precision=prec)
    if rep > 1:
      qk = jnp.broadcast_to(qk[:, :, None, :, :], (b, h_k, rep, chunk_size, chunk_size)).reshape(
          b, h, chunk_size, chunk_size
      )
      q_i = jnp.broadcast_to(q_in[:, :, None, :, :], (b, h_k, rep, chunk_size, d_k)).reshape(b, h, chunk_size, d_k)
      k_i = jnp.broadcast_to(k_in[:, :, None, :, :], (b, h_k, rep, chunk_size, d_k)).reshape(b, h, chunk_size, d_k)
    else:
      q_i, k_i = q_in, k_in
    v_new = v_i - jnp.matmul(k_cd_i, carry, precision=prec)
    q_g = (
        q_i * jnp.expand_dims(jnp.exp(g_i), -1)
        if from_prev_i is None
        else jnp.where(from_prev_i[..., None], q_i * jnp.expand_dims(jnp.exp(jnp.where(from_prev_i, g_i, 0.0)), -1), 0.0)
    )
    attn_inter = jnp.matmul(q_g, carry, precision=prec)
    core_out = attn_inter + jnp.matmul(qk * dm_i, v_new, precision=prec)
    decay_last, k_decay = _chunk_boundary_decay(k_i, g_i, in_last_i, keep_carry_i)
    return carry * decay_last + jnp.matmul(jnp.swapaxes(k_decay, -1, -2), v_new, precision=prec), core_out

  step_fn = jax.checkpoint(_chunk_step, prevent_cse=False) if remat_chunks else _chunk_step
  final_state, core_chunks = jax.lax.scan(step_fn, init_state, xs)
  core_out = jnp.moveaxis(core_chunks, 0, 2)
  b, h, num_chunks, chunk_size, d_v = core_out.shape
  return final_state, core_out.reshape(b, h, num_chunks * chunk_size, d_v)


@functools.partial(jax.checkpoint, static_argnums=(1, 2, 3))
def _gdn_chunk_transfer(
    xs: tuple[Any, ...],
    state_shape: tuple[int, int, int, int],
    chunk_inverse: str = "block_doubling",
    remat_chunks: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Computes the affine map `S_out = A @ S_in + B` that a shard's chunks apply to the recurrent state."""
  b, h, d_k, d_v = state_shape
  k_all = xs[1]
  h_k, chunk_size = k_all.shape[2], k_all.shape[3]
  rep = h // h_k
  prec = jax.lax.Precision.HIGHEST

  def _step(carry, step_xs):
    _, k_in, *solve_args = step_xs
    v_i, k_cd_i, _, g_i, _, in_last_i, keep_carry_i = _solve_gdn_chunk_terms(
        k_in, *solve_args, chunk_size, chunk_inverse, rep
    )
    k_i = (
        jnp.broadcast_to(k_in[:, :, None, :, :], (b, h_k, rep, chunk_size, d_k)).reshape(b, h, chunk_size, d_k)
        if rep > 1
        else k_in
    )
    v_ext = jnp.concatenate([jnp.zeros((*v_i.shape[:-1], d_k), v_i.dtype), v_i], axis=-1)
    v_new = v_ext - jnp.matmul(k_cd_i, carry, precision=prec)
    decay_last, k_decay = _chunk_boundary_decay(k_i, g_i, in_last_i, keep_carry_i)
    return carry * decay_last + jnp.matmul(jnp.swapaxes(k_decay, -1, -2), v_new, precision=prec), None

  step_fn = jax.checkpoint(_step, prevent_cse=False) if remat_chunks else _step
  eye = jnp.broadcast_to(jnp.eye(d_k, dtype=jnp.float32), (b, h, d_k, d_k))
  init = jnp.concatenate([eye, jnp.zeros((b, h, d_k, d_v), jnp.float32)], axis=-1)
  final, _ = jax.lax.scan(step_fn, init, xs)
  return final[..., :d_k], final[..., d_k:]


def _length_shard_id(mesh: Any, length_axes: tuple[str, ...]) -> Any:
  """Linearized shard index along `length_axes` inside `jax.shard_map`."""
  if len(length_axes) == 1:
    return jax.lax.axis_index(length_axes[0])
  shard_id: Any = 0
  for ax in length_axes:
    shard_id = shard_id * int(mesh.shape[ax]) + jax.lax.axis_index(ax)
  return shard_id


def _shift_right_array(arr: jax.Array, mesh: Any, length_axes: tuple[str, ...]) -> tuple[jax.Array, Any]:
  """Shifts `arr` from shard `i - 1` to shard `i` across `length_axes`, zeroing shard `0`."""
  num_shards = math.prod(int(mesh.shape[ax]) for ax in length_axes)
  if len(length_axes) == 1:
    cp_ax = length_axes[0]
    perm = [(i, (i + 1) % num_shards) for i in range(num_shards)]
    recv, shard_id = jax.lax.ppermute(arr, cp_ax, perm), jax.lax.axis_index(cp_ax)
  else:
    gathered, shard_id = jax.lax.all_gather(arr, length_axes, axis=0, tiled=False), _length_shard_id(mesh, length_axes)
    recv = gathered[jnp.maximum(shard_id - 1, 0)]
  return jnp.where(shard_id == 0, jnp.zeros_like(recv), recv), shard_id


def context_parallel_chunk_gated_delta_rule(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    *,
    batch_axes: tuple[str, ...],
    length_axes: tuple[str, ...],
    chunk_size: int = 64,
    use_qk_l2norm_in_kernel: bool = True,
    chunk_inverse: str = "block_doubling",
    segment_ids: jax.Array | None = None,
    remat_chunks: bool = True,
) -> jax.Array:
  """Chunked Gated DeltaNet over a sequence sharded along `length_axes` (zero initial state)."""
  if segment_ids is not None and segment_ids.shape != (query.shape[0], query.shape[1]):
    raise ValueError(f"segment_ids shape {segment_ids.shape} must match (batch, seq_len)={query.shape[:2]}.")
  mesh = jax.sharding.get_abstract_mesh()
  init_dtype = value.dtype
  num_shards = math.prod(int(mesh.shape[ax]) for ax in length_axes)
  if key.shape[1] % (num_shards * chunk_size) != 0:
    raise ValueError(
        f"Sequence length {key.shape[1]} must be a multiple of {num_shards} sequence shards x chunk_size {chunk_size}."
    )
  batch_entry = batch_axes if batch_axes else None
  spec4 = P(batch_entry, length_axes, None, None)
  spec3 = P(batch_entry, length_axes, None)
  spec_seg = P(batch_entry, length_axes)
  prec = jax.lax.Precision.HIGHEST

  def _per_shard(q_l, k_l, v_l, g_l, beta_l, seg_l=None):
    prev_last = None if seg_l is None else _shift_right_array(seg_l[:, -1:].astype(jnp.int32), mesh, length_axes)[0]
    xs, state_shape = _gdn_chunk_inputs(
        q_l,
        k_l,
        v_l,
        g_l,
        beta_l,
        chunk_size,
        use_qk_l2norm_in_kernel,
        chunk_inverse,
        segment_ids=seg_l,
        prev_last_seg=prev_last,
    )
    a_loc, b_loc = _gdn_chunk_transfer(xs, state_shape, chunk_inverse, remat_chunks)
    if len(length_axes) == 1:
      cp_ax = length_axes[0]
      shard_id = jax.lax.axis_index(cp_ax)
      a_run, b_run = a_loc, b_loc
      step = 1
      while step < num_shards:
        fwd = [(i, (i + step) % num_shards) for i in range(num_shards)]
        a_recv = jax.lax.ppermute(a_run, cp_ax, fwd)
        b_recv = jax.lax.ppermute(b_run, cp_ax, fwd)
        a_cmp = jnp.matmul(a_run, a_recv, precision=prec)
        b_cmp = jnp.matmul(a_run, b_recv, precision=prec) + b_run
        live = shard_id >= step
        a_run = jnp.where(live, a_cmp, a_run)
        b_run = jnp.where(live, b_cmp, b_run)
        step *= 2
      state_in, _ = _shift_right_array(b_run, mesh, length_axes)
    else:
      a_all = jax.lax.all_gather(a_loc, length_axes, axis=0, tiled=False)
      b_all = jax.lax.all_gather(b_loc, length_axes, axis=0, tiled=False)
      shard_id = _length_shard_id(mesh, length_axes)

      def _fold(state, step_xs):
        a_i, b_i, i = step_xs
        nxt = jnp.matmul(a_i, state, precision=prec) + b_i
        return jnp.where(i < shard_id, nxt, state), None

      state_in, _ = jax.lax.scan(_fold, jnp.zeros(state_shape, jnp.float32), (a_all, b_all, jnp.arange(num_shards)))
    state_in = checkpoint_name(state_in, "context")
    _, core_out = gdn_chunk_scan(xs, state_in, chunk_inverse=chunk_inverse, remat_chunks=remat_chunks)
    return jnp.swapaxes(core_out, 1, 2).astype(init_dtype)

  in_specs = (spec4, spec4, spec4, spec3, spec3) + (() if segment_ids is None else (spec_seg,))
  args = (query, key, value, g, beta) + (() if segment_ids is None else (segment_ids.astype(jnp.int32),))
  return jax.shard_map(_per_shard, mesh=mesh, in_specs=in_specs, out_specs=spec4, check_vma=False)(*args)


def causal_conv1d_from_window(
    x_padded: jax.Array, kernel_f32: jax.Array, seg_win: jax.Array, cur_seg: jax.Array, out_dtype: Any
) -> jax.Array:
  """Computes depthwise causal 1D conv in float32 over a segment window, resetting across boundaries."""
  w_len, s = kernel_f32.shape[0], cur_seg.shape[1]
  run_valid = cur_seg != 0
  terms = []
  for k in range(w_len - 1, -1, -1):
    if k < w_len - 1:
      run_valid = run_valid & (seg_win[:, k : k + s] == cur_seg)
    terms.append(jnp.where(run_valid[:, :, None], x_padded[:, k : k + s, :], 0.0) * kernel_f32[k])
  while len(terms) > 1:
    nxt = [terms[i] + terms[i + 1] for i in range(0, len(terms) - 1, 2)]
    if len(terms) % 2 == 1:
      nxt.append(terms[-1])
    terms = nxt
  return terms[0].astype(out_dtype)


def context_parallel_causal_conv1d(
    x: jax.Array,
    kernel: jax.Array,
    *,
    batch_axes: tuple[str, ...],
    length_axes: tuple[str, ...],
    sharding: Sharding | None = None,
    dtype: Any = jnp.bfloat16,
    segment_ids: jax.Array | None = None,
    precision: jax.lax.Precision | None = None,
) -> jax.Array:
  """Causal depthwise 1D convolution over a sequence sharded along `length_axes` via halo exchange."""
  if segment_ids is not None and segment_ids.shape != (x.shape[0], x.shape[1]):
    raise ValueError(f"segment_ids shape {segment_ids.shape} must match (batch, seq_len)={x.shape[:2]}.")
  mesh = jax.sharding.get_abstract_mesh()
  num_shards = math.prod(int(mesh.shape[ax]) for ax in length_axes)
  kernel_size = kernel.shape[0]
  halo_len = kernel_size - 1
  if halo_len > 0 and x.shape[1] // num_shards < halo_len:
    raise ValueError(f"Per-shard sequence length ({x.shape[1] // num_shards}) must be >= kernel_size - 1 ({halo_len}).")
  chan_spec = (sharding or DefaultSharding())("conv1d", (None, None, "conv_channels"), TensorType.WEIGHT)
  channel_axes = tuple(
      ax
      for ax in mesh_axis_names(chan_spec[2])
      if mesh.shape.get(ax, 1) > 1 and ax not in batch_axes and ax not in length_axes
  )
  if channel_axes and x.shape[-1] % math.prod(int(mesh.shape[ax]) for ax in channel_axes) != 0:
    channel_axes = ()
  batch_entry = batch_axes if batch_axes else None
  chan_entry = channel_axes if channel_axes else None
  x_spec = P(batch_entry, length_axes, chan_entry)
  k_spec = P(None, None, chan_entry)

  def _per_shard(x_l: jax.Array, k_l: jax.Array, seg_l: jax.Array | None = None) -> jax.Array:
    x_l, k_l = x_l.astype(dtype), k_l.astype(dtype)
    if seg_l is not None:
      seg_l = seg_l.astype(jnp.int32)
      x_l = jnp.where((seg_l != 0)[:, :, None], x_l, 0)
    if halo_len > 0:
      left_halo, _ = _shift_right_array(x_l[:, -halo_len:, :], mesh, length_axes)
      left_halo = checkpoint_name(left_halo, "context")
      x_padded = jnp.concatenate([left_halo, x_l], axis=1)
    else:
      x_padded = x_l
    if seg_l is not None:
      seg_win = (
          seg_l
          if halo_len <= 0
          else jnp.concatenate([_shift_right_array(seg_l[:, -halo_len:], mesh, length_axes)[0], seg_l], axis=1)
      )
      return causal_conv1d_from_window(
          x_padded.astype(jnp.float32), jnp.squeeze(k_l, axis=1).astype(jnp.float32), seg_win, seg_l, dtype
      )
    c_loc = x_l.shape[-1]
    return jax.lax.conv_general_dilated(
        lhs=x_padded,
        rhs=k_l,
        window_strides=(1,),
        padding="VALID",
        dimension_numbers=("NWC", "WIO", "NWC"),
        feature_group_count=c_loc,
        precision=precision,
    )

  in_specs = (x_spec, k_spec) + (() if segment_ids is None else (P(batch_entry, length_axes),))
  args = (x, kernel) + (() if segment_ids is None else (segment_ids.astype(jnp.int32),))
  return jax.shard_map(_per_shard, mesh=mesh, in_specs=in_specs, out_specs=x_spec, check_vma=False)(*args)


# ==============================================================================
# Unified Tokamax MoE Grouped MatMul (GMM v2 / TGMM v2)
# ==============================================================================

_TOKAMAX_GMM_M_ALIGN = 256
_TOKAMAX_GMM_KN_ALIGN = 128


def _align_up(value: int, multiple: int) -> int:
  """Rounds `value` up to a positive multiple of `multiple`."""
  return max(multiple, ((int(value) + multiple - 1) // multiple) * multiple)


def _matmul_precision(dtype: Any) -> jax.lax.Precision:
  """Returns single-pass MXU `DEFAULT` for `bfloat16` and `HIGHEST` otherwise."""
  if jnp.dtype(dtype) == jnp.dtype(jnp.bfloat16):
    return jax.lax.Precision.DEFAULT
  return jax.lax.Precision.HIGHEST


def _pallas_matmul_precision_context(dtype: Any, *, force_fp32: bool = False) -> contextlib.AbstractContextManager[Any]:
  """Enables `float32` MXU passes inside Pallas `gmm_v2`/`tgmm_v2` on `float32` inputs or `HIGHEST` precision."""
  if force_fp32 or jnp.dtype(dtype) == jnp.dtype(jnp.float32):
    return jax.default_matmul_precision("float32")
  return contextlib.nullcontext()


def _tokamax_ragged_dot_call(
    lhs_pad: jax.Array,
    rhs_pad: jax.Array,
    group_sizes: Any,
    out_dtype: Any,
    precision: jax.lax.Precision,
    implementation: str,
) -> jax.Array:
  """Invokes `tokamax.ragged_dot` with the requested Mosaic implementation."""
  tk = _import_tokamax(required=True)
  assert tk is not None
  return tk.ragged_dot(
      lhs=lhs_pad,
      rhs=rhs_pad,
      group_sizes=group_sizes,
      preferred_element_type=out_dtype,
      precision=precision,
      implementation=implementation,
  )


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6))
def _tokamax_ragged_dot(
    lhs_pad: jax.Array,
    rhs_pad: jax.Array,
    group_sizes: jax.Array,
    m_pad: int,
    out_dtype: Any,
    precision: jax.lax.Precision,
    implementation: str,
) -> jax.Array:
  """Calls `tokamax.ragged_dot` and enforces operand tangent dtypes in backward."""
  tk = _import_tokamax(required=True)
  assert tk is not None
  return _tokamax_ragged_dot_call(
      lhs_pad, rhs_pad, tk.RaggedDotGroupSizes(group_sizes, m_pad), out_dtype, precision, implementation
  )


def _tokamax_ragged_dot_fwd(
    lhs_pad: jax.Array,
    rhs_pad: jax.Array,
    group_sizes: jax.Array,
    m_pad: int,
    out_dtype: Any,
    precision: jax.lax.Precision,
    implementation: str,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
  """Forward rule for `_tokamax_ragged_dot` preserving `(lhs_pad, rhs_pad, group_sizes)`."""
  tk = _import_tokamax(required=True)
  assert tk is not None
  out = _tokamax_ragged_dot_call(
      lhs_pad, rhs_pad, tk.RaggedDotGroupSizes(group_sizes, m_pad), out_dtype, precision, implementation
  )
  return out, (lhs_pad, rhs_pad, group_sizes)


def _tokamax_ragged_dot_bwd(
    m_pad: int,
    out_dtype: Any,
    precision: jax.lax.Precision,
    implementation: str,
    residuals: tuple[jax.Array, jax.Array, jax.Array],
    grad: jax.Array,
) -> tuple[jax.Array, jax.Array, None]:
  """Backward rule for `_tokamax_ragged_dot` casting operand tangents to input dtypes."""
  # Tokamax's Mosaic VJP can return `drhs` in `preferred_element_type` (e.g., f32) instead of
  # `rhs.dtype` (bf16), which fails `jax.lax.cond` cotangent dtype matching in overflow rounds.
  # Pass plain `group_sizes` (not `RaggedDotGroupSizes`, whose tree_unflatten rejects `object()`
  # sentinels under `jax.lax.cond` + `jax.checkpoint`) into `jax.vjp`.
  del m_pad
  lhs_pad, rhs_pad, group_sizes = residuals
  _, vjp_fn = jax.vjp(
      lambda l, r: _tokamax_ragged_dot_call(l, r, group_sizes, out_dtype, precision, implementation),
      lhs_pad,
      rhs_pad,
  )
  dlhs, drhs = vjp_fn(grad)
  return dlhs.astype(lhs_pad.dtype), drhs.astype(rhs_pad.dtype), None


_tokamax_ragged_dot.defvjp(_tokamax_ragged_dot_fwd, _tokamax_ragged_dot_bwd)


def _run_tokamax_ragged_dot(
    lhs_safe: jax.Array,
    rhs: jax.Array,
    group_sizes_i32: jax.Array,
    *,
    out_dtype: Any,
    valid_rows: jax.Array,
    implementation: str,
    precision: jax.lax.Precision | None = None,
    cast_tangent_dtypes: bool = False,
) -> jax.Array:
  """Pads inputs to Tokamax tile alignment, invokes `tokamax.ragged_dot`, and masks padding rows."""
  tk = _import_tokamax(required=True)
  assert tk is not None
  m, k = lhs_safe.shape
  _, _, n = rhs.shape
  m_pad = _align_up(m, _TOKAMAX_GMM_M_ALIGN)
  k_pad = _align_up(k, _TOKAMAX_GMM_KN_ALIGN)
  n_pad = _align_up(n, _TOKAMAX_GMM_KN_ALIGN)
  lhs_pad = jnp.pad(lhs_safe, ((0, m_pad - m), (0, k_pad - k)))
  rhs_pad = jnp.pad(rhs, ((0, 0), (0, k_pad - k), (0, n_pad - n)))
  eff_prec = _matmul_precision(jnp.result_type(lhs_safe.dtype, rhs.dtype)) if precision is None else precision
  if cast_tangent_dtypes and (out_dtype != lhs_pad.dtype or out_dtype != rhs_pad.dtype):
    out_pad = _tokamax_ragged_dot(
        lhs_pad,
        rhs_pad,
        group_sizes_i32,
        m_pad,
        out_dtype,
        eff_prec,
        implementation,
    )
  else:
    out_pad = _tokamax_ragged_dot_call(
        lhs_pad,
        rhs_pad,
        tk.RaggedDotGroupSizes(group_sizes_i32, m_pad),
        out_dtype,
        eff_prec,
        implementation,
    )
  out = out_pad[:m, :n].astype(out_dtype)
  return jnp.where(valid_rows, out, jnp.zeros((), dtype=out_dtype))


def _load_gmm_v2_backends() -> tuple[Any, Any]:
  """Loads upstream Tokamax `gmm_v2` and `tgmm_v2` modules.

  Falls back to MaxText's deprecated forked kernels only when `tokamax==0.0.12`
  (decoupled CI) raises `ImportError`.
  """
  # Public `tokamax.ragged_dot` does not expose `transpose_rhs`, `float32` MXU
  # `default_matmul_precision`, or explicit `tgmm_v2` backward kernels required
  # by the `gmm_v2` custom VJP.
  # pylint: disable=g-import-not-at-top,import-outside-toplevel
  try:
    from tokamax._src.ops.gmm_v2 import gmm_v2
    from tokamax._src.ops.gmm_v2 import tgmm_v2
  except ImportError:
    from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_gmm_kernel as gmm_v2
    from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_tgmm_kernel as tgmm_v2
  # pylint: enable=g-import-not-at-top,import-outside-toplevel
  return gmm_v2, tgmm_v2


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6))
def _pallas_grouped_matmul(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    backend_kind: str,
    is_tpu: bool,
    out_dtype: Any = None,
    precision: jax.lax.Precision | None = None,
) -> jax.Array:
  """Upstream Tokamax `gmm_v2` custom VJP (used for `float32` precision, mixed output dtype, AOT, or older Tokamax)."""
  eff_out_dtype = jnp.dtype(lhs.dtype if out_dtype is None else out_dtype)
  compute_dtype = jnp.result_type(lhs.dtype, rhs.dtype)
  eff_prec = _matmul_precision(compute_dtype) if precision is None else precision
  group_sizes_i32 = group_sizes.astype(jnp.int32)
  valid_count = jnp.sum(group_sizes_i32)
  valid_rows = (jnp.arange(lhs.shape[0], dtype=jnp.int32) < valid_count)[:, None]
  lhs_safe = jnp.where(valid_rows, lhs, jnp.zeros((), dtype=lhs.dtype))

  if backend_kind in ("gmm_v2", "tokamax"):
    if not is_tpu:
      out = jax.lax.ragged_dot(
          lhs_safe,
          rhs,
          group_sizes_i32,
          precision=eff_prec,
          preferred_element_type=jnp.float32,
      ).astype(eff_out_dtype)
      return jnp.where(valid_rows, out, jnp.zeros((), dtype=eff_out_dtype))

    gmm_v2, _ = _load_gmm_v2_backends()

    m, k = lhs.shape
    _, _, n = rhs.shape
    m_pad = _align_up(m, _TOKAMAX_GMM_M_ALIGN)
    k_pad = _align_up(k, _TOKAMAX_GMM_KN_ALIGN)
    n_pad = _align_up(n, _TOKAMAX_GMM_KN_ALIGN)
    lhs_pad = jnp.pad(lhs_safe, ((0, m_pad - m), (0, k_pad - k)))
    rhs_pad = jnp.pad(rhs, ((0, 0), (0, k_pad - k), (0, n_pad - n)))
    with _pallas_matmul_precision_context(compute_dtype, force_fp32=eff_prec == jax.lax.Precision.HIGHEST):
      out_pad = gmm_v2.gmm_v2(
          lhs=lhs_pad,
          rhs=rhs_pad,
          group_sizes=group_sizes_i32,
          rhs_scale=None,
          preferred_element_type=eff_out_dtype,
          maybe_quantize_lhs=False,
      )
    out = out_pad[:m, :n].astype(eff_out_dtype)
    return jnp.where(valid_rows, out, jnp.zeros((), dtype=eff_out_dtype))

  raise ValueError(f"Unsupported Pallas grouped matmul backend {backend_kind!r}.")


def _pallas_grouped_matmul_fwd(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    backend_kind: str,
    is_tpu: bool,
    out_dtype: Any = None,
    precision: jax.lax.Precision | None = None,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
  """Forward pass for `_pallas_grouped_matmul` custom VJP."""
  out = _pallas_grouped_matmul(lhs, rhs, group_sizes, backend_kind, is_tpu, out_dtype, precision)
  return out, (lhs, rhs, group_sizes.astype(jnp.int32))


def _pallas_grouped_matmul_bwd(
    backend_kind: str,
    is_tpu: bool,
    out_dtype: Any,
    precision: jax.lax.Precision | None,
    residuals: tuple[jax.Array, jax.Array, jax.Array],
    grad: jax.Array,
) -> tuple[jax.Array, jax.Array, None]:
  """Backward pass for the upstream Tokamax `gmm_v2` / `tgmm_v2` custom VJP."""
  eff_out_dtype = jnp.dtype(residuals[0].dtype if out_dtype is None else out_dtype)
  lhs, rhs, group_sizes = residuals
  m, k = lhs.shape
  num_groups, _, n = rhs.shape
  valid_count = jnp.sum(group_sizes)
  valid_rows = (jnp.arange(m, dtype=jnp.int32) < valid_count)[:, None]
  lhs_safe = jnp.where(valid_rows, lhs, jnp.zeros((), dtype=lhs.dtype))
  compute_dtype = jnp.result_type(lhs.dtype, rhs.dtype)
  eff_prec = _matmul_precision(compute_dtype) if precision is None else precision

  if backend_kind in ("gmm_v2", "tokamax"):
    if not is_tpu:
      _, vjp_fn = jax.vjp(
          lambda l, r: jax.lax.ragged_dot(
              l,
              r,
              group_sizes,
              precision=eff_prec,
              preferred_element_type=jnp.float32,
          ).astype(eff_out_dtype),
          lhs_safe,
          rhs,
      )
      grad_safe = jnp.where(valid_rows, grad.astype(eff_out_dtype), jnp.zeros((), dtype=eff_out_dtype))
      dlhs, drhs = vjp_fn(grad_safe)
      dlhs = jnp.where(valid_rows, dlhs, jnp.zeros((), dtype=lhs.dtype))
      return dlhs, drhs, None

    gmm_v2, tgmm_v2 = _load_gmm_v2_backends()

    m_pad = _align_up(m, _TOKAMAX_GMM_M_ALIGN)
    k_pad = _align_up(k, _TOKAMAX_GMM_KN_ALIGN)
    n_pad = _align_up(n, _TOKAMAX_GMM_KN_ALIGN)
    lhs_pad = jnp.pad(lhs_safe, ((0, m_pad - m), (0, k_pad - k)))
    rhs_pad = jnp.pad(rhs, ((0, 0), (0, k_pad - k), (0, n_pad - n)))
    grad_safe = jnp.where(valid_rows, grad.astype(lhs.dtype), jnp.zeros((), dtype=lhs.dtype))
    grad_pad = jnp.pad(grad_safe, ((0, m_pad - m), (0, n_pad - n)))
    kernel_transpose_rhs = jax.dtypes.itemsize_bits(rhs_pad.dtype) >= 8
    dlhs_rhs = rhs_pad if kernel_transpose_rhs else rhs_pad.swapaxes(1, 2)
    with _pallas_matmul_precision_context(compute_dtype, force_fp32=eff_prec == jax.lax.Precision.HIGHEST):
      dlhs_pad = gmm_v2.gmm_v2(
          lhs=grad_pad,
          rhs=dlhs_rhs,
          group_sizes=group_sizes,
          rhs_scale=None,
          preferred_element_type=lhs_pad.dtype,
          maybe_quantize_lhs=False,
          transpose_rhs=kernel_transpose_rhs,
      )
      drhs_pad = tgmm_v2.tgmm_v2(
          lhs=lhs_pad,
          rhs=grad_pad,
          group_sizes=group_sizes,
          num_actual_groups=num_groups,
          rhs_scale=None,
          precision=eff_prec,
          preferred_element_type=rhs_pad.dtype,
      )
    dlhs = jnp.where(valid_rows, dlhs_pad[:m, :k].astype(lhs.dtype), jnp.zeros((), dtype=lhs.dtype))
    return dlhs, drhs_pad[:, :k, :n].astype(rhs.dtype), None

  raise ValueError(f"Unsupported Pallas grouped matmul backend {backend_kind!r}.")


_pallas_grouped_matmul.defvjp(_pallas_grouped_matmul_fwd, _pallas_grouped_matmul_bwd)


def grouped_matmul(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    backend: str = "ragged_dot",
    is_tpu: bool = False,
    preferred_element_type: Any = None,
    precision: jax.lax.Precision | None = None,
    cast_tangent_dtypes: bool = False,
) -> jax.Array:
  """Unified grouped matmul dispatcher across `ragged_dot`, `tokamax` (`mosaic`), and `gmm_v2` (`mosaic_tpu_v2`).

  Strictly honors `backend`:
    - `'ragged_dot'` (or `is_tpu=False`): `jax.lax.ragged_dot`.
    - `'tokamax'`: `tokamax.ragged_dot(..., implementation='mosaic')`.
    - `'gmm_v2'`: public `tokamax.ragged_dot(..., implementation='mosaic_tpu_v2')` on TPU gen >= 5 when
      inputs are non-`float32`, `preferred_element_type` matches both input dtypes, and live TPU or
      `tokamax_cross_compile` is active. `float32` precision, mixed output dtype (e.g. `bfloat16` inputs
      with `preferred_element_type=jnp.float32`, where `mosaic_tpu_v2` backward passes mixed dtypes to
      `tgmm_v2`), AOT lowering, or older Tokamax route through `_pallas_grouped_matmul` backed by
      upstream `tokamax._src.ops.gmm_v2.{gmm_v2,tgmm_v2}` (falling back to the deprecated fork only on
      `tokamax==0.0.12` ImportError), preserving `float32` MXU precision for `float32` inputs and casting
      backward gradients to `lhs.dtype` for mixed output dtypes. On TPU gen < 5 (e.g. v4, where
      `tokamax` Mosaic ragged dot VJP raises `NotImplementedError`), falls back directly to
      `jax.lax.ragged_dot`.
  """
  if backend not in ("ragged_dot", "gmm_v2", "tokamax"):
    raise ValueError(f"Unknown grouped matmul backend {backend!r}; expected 'ragged_dot', 'gmm_v2', or 'tokamax'.")

  out_dtype = jnp.dtype(lhs.dtype if preferred_element_type is None else preferred_element_type)
  group_sizes_i32 = group_sizes.astype(jnp.int32)
  valid_rows = (jnp.arange(lhs.shape[0], dtype=jnp.int32) < jnp.sum(group_sizes_i32))[:, None]
  lhs_safe = jnp.where(valid_rows, lhs, jnp.zeros((), dtype=lhs.dtype))
  compute_dtype = jnp.result_type(lhs.dtype, rhs.dtype)
  eff_prec = _matmul_precision(compute_dtype) if precision is None else precision

  if backend == "ragged_dot" or not is_tpu:
    out = jax.lax.ragged_dot(
        lhs_safe,
        rhs,
        group_sizes_i32,
        precision=eff_prec,
        preferred_element_type=jnp.float32,
    ).astype(out_dtype)
    return jnp.where(valid_rows, out, jnp.zeros((), dtype=out_dtype))

  if backend == "tokamax":
    _log_kernel_dispatch(
        "gmm_tokamax_mosaic",
        "MoE grouped_matmul(backend='tokamax') resolved to public tokamax.ragged_dot(implementation='mosaic')",
    )
    return _run_tokamax_ragged_dot(
        lhs_safe,
        rhs,
        group_sizes_i32,
        out_dtype=out_dtype,
        valid_rows=valid_rows,
        implementation="mosaic",
        precision=eff_prec,
        cast_tangent_dtypes=cast_tangent_dtypes,
    )

  # backend == "gmm_v2" on TPU.
  if not _tpu_generation_at_least(5):
    _log_kernel_dispatch(
        "gmm_v2_v4_ragged_dot",
        "MoE grouped_matmul(backend='gmm_v2') fell back to jax.lax.ragged_dot on TPU gen < 5",
    )
    out = jax.lax.ragged_dot(
        lhs_safe,
        rhs,
        group_sizes_i32,
        precision=eff_prec,
        preferred_element_type=jnp.float32,
    ).astype(out_dtype)
    return jnp.where(valid_rows, out, jnp.zeros((), dtype=out_dtype))

  can_run_tokamax_tpu = jax.default_backend() == "tpu" or _tokamax_cross_compile_enabled()
  is_f32 = jnp.dtype(compute_dtype) == jnp.dtype(jnp.float32) or eff_prec == jax.lax.Precision.HIGHEST
  has_mixed_out_dtype = out_dtype != jnp.dtype(lhs.dtype) or out_dtype != jnp.dtype(rhs.dtype)
  if not is_f32 and not has_mixed_out_dtype and can_run_tokamax_tpu and tokamax_gmm_v2_available():
    _log_kernel_dispatch(
        "gmm_tokamax_v2",
        "MoE grouped_matmul(backend='gmm_v2') resolved to public tokamax.ragged_dot(implementation='mosaic_tpu_v2')",
    )
    return _run_tokamax_ragged_dot(
        lhs_safe,
        rhs,
        group_sizes_i32,
        out_dtype=out_dtype,
        valid_rows=valid_rows,
        implementation="mosaic_tpu_v2",
        precision=eff_prec,
        cast_tangent_dtypes=cast_tangent_dtypes,
    )

  if is_f32:
    reason = "float32 precision"
  elif has_mixed_out_dtype:
    reason = "mixed output dtype"
  else:
    reason = "AOT or no mosaic_tpu_v2"
  _log_kernel_dispatch(
      f"gmm_v2_custom_vjp_{reason}",
      f"MoE grouped_matmul(backend='gmm_v2') routed to upstream tokamax._src.ops.gmm_v2 custom VJP ({reason})",
  )
  return _pallas_grouped_matmul(lhs, rhs, group_sizes_i32, backend, is_tpu, out_dtype, eff_prec)


# ==============================================================================
# Unified Tokamax Fused Linear Softmax Cross-Entropy
# ==============================================================================


def _resolve_linear_ce_param_axes(
    sharding: Sharding | None,
    lm_head_kernel_shape: tuple[int, int],
    mesh: Any,
) -> tuple[MeshAxes, MeshAxes]:
  """Resolves `(embed_entry, vocab_entry)` for `lm_head.kernel` `(H, V)` using M3 param divisibility rules."""
  if sharding is None or mesh is None:
    return None, None
  raw_spec = sharding("lm_head", ("embed", "vocab"), TensorType.WEIGHT)
  embed_ax = resolve_mesh_axes(mesh, raw_spec[0])
  vocab_ax = resolve_mesh_axes(mesh, raw_spec[1])
  h_dim, v_dim = int(lm_head_kernel_shape[0]), int(lm_head_kernel_shape[1])
  if embed_ax is not None and h_dim % mesh_axis_size(mesh, embed_ax) != 0:
    embed_ax = None
  if vocab_ax is not None and v_dim % mesh_axis_size(mesh, vocab_ax) != 0:
    vocab_ax = None
  return embed_ax, vocab_ax


def can_use_tokamax_linear_ce(
    lm_head_kernel_shape: tuple[int, int],
    *,
    dtype: Any,
    weight_dtype: Any,
    sharding: Sharding | None = None,
    mesh: Any = None,
    z_loss_multiplier: float = 0.0,
    enabled: bool = True,
) -> bool:
  """Returns True when Tokamax Pallas fused linear cross-entropy can safely run on the active TPU (gen >= 5) mesh."""
  if not enabled or float(z_loss_multiplier) != 0.0:
    return False
  active_mesh = _active_mesh_or_none(mesh)
  if not _tokamax_tpu_op_supported(active_mesh):
    return False
  if not _tpu_generation_at_least(5, active_mesh):
    return False
  if not tokamax_linear_ce_available():
    return False
  if jnp.dtype(dtype) not in (jnp.bfloat16, jnp.float32):
    return False
  if jnp.dtype(weight_dtype) not in (jnp.bfloat16, jnp.float32):
    return False
  h_dim, v_dim = int(lm_head_kernel_shape[0]), int(lm_head_kernel_shape[1])
  if h_dim % 128 != 0 or v_dim % 128 != 0:
    return False
  _, vocab_ax = _resolve_linear_ce_param_axes(sharding, (h_dim, v_dim), active_mesh)
  if active_mesh is not None and vocab_ax is not None and mesh_axis_size(active_mesh, vocab_ax) > 1:
    return False
  return True


def _config_disables_tokamax_linear_ce(cfg: Any) -> bool:
  """Returns True when a pyconfig, `TrainingConfig`, or `ModelConfig` sets an incompatible loss/head option."""
  if cfg is None:
    return False
  if int(getattr(cfg, "num_vocab_tiling", 1)) > 1:
    return True
  if float(getattr(cfg, "z_loss_multiplier", 0.0) or 0.0) != 0.0:
    return True
  if float(getattr(cfg, "final_logits_soft_cap", None) or 0.0) != 0.0:
    return True
  transforms_cfg = getattr(cfg, "transforms", None)
  if bool(getattr(cfg, "parameter_memory_host_offload", False)) or bool(
      getattr(transforms_cfg, "parameter_memory_host_offload", False)
  ):
    return True
  lora_cfg = getattr(cfg, "lora", None)
  lora_enabled = (
      bool(lora_cfg.get("enable_lora", False))
      if isinstance(lora_cfg, dict)
      else bool(getattr(lora_cfg, "enable_lora", False))
  )
  if lora_enabled or bool(getattr(cfg, "enable_lora", False)):
    return True
  if bool(getattr(cfg, "logits_dot_in_fp32", False)):
    return True
  return False


def _resolve_config_dtype(
    primary_cfg: Any,
    fallback_cfg: Any,
    primary_attr: str,
    typed_attr: str,
    fallback: Any,
) -> Any:
  """Resolves dtype from legacy `dtype`/`weight_dtype` or typed `ModelConfig` `compute_dtype`/`param_dtype`."""
  for cfg in (primary_cfg, fallback_cfg):
    if cfg is None:
      continue
    raw = getattr(cfg, primary_attr, None)
    if raw is None:
      raw = getattr(cfg, typed_attr, None)
    if raw is not None:
      return getattr(raw, "value", raw)
  return fallback


def model_supports_tokamax_linear_ce(
    model: Any,
    config: Any,
    *,
    train_cfg: Any = None,
    require_defer_lm_head: bool = False,
    mesh: Any = None,
) -> bool:
  """Checks whether `model` and `config`/`train_cfg` support opt-in Tokamax fused linear cross-entropy on TPU."""
  model_cfg = getattr(model, "config", None)
  model_train_cfg = getattr(model, "train_cfg", None)
  if train_cfg is not None:
    runtime_cfg = train_cfg
  elif model_train_cfg is not None and (
      config is None or config is model_cfg or not hasattr(config, "use_tokamax_linear_ce")
  ):
    runtime_cfg = model_train_cfg
  else:
    runtime_cfg = config
  if not bool(getattr(runtime_cfg, "use_tokamax_linear_ce", False)):
    return False
  for cfg_src in (runtime_cfg, config, model_cfg):
    if _config_disables_tokamax_linear_ce(cfg_src):
      return False
  if require_defer_lm_head and not bool(getattr(model, "SUPPORTS_DEFER_LM_HEAD_TO_LOSS", False)):
    return False
  lm_head = getattr(model, "lm_head", None)
  if lm_head is None or not hasattr(lm_head, "kernel") or getattr(lm_head, "bias", None) is not None:
    return False
  kernel_param = lm_head.kernel
  kernel_val = kernel_param[...] if hasattr(kernel_param, "__getitem__") else kernel_param
  kernel_shape = tuple(int(d) for d in kernel_val.shape)
  if len(kernel_shape) != 2:
    return False
  dtype = _resolve_config_dtype(config, model_cfg, "dtype", "compute_dtype", kernel_val.dtype)
  weight_dtype = _resolve_config_dtype(config, model_cfg, "weight_dtype", "param_dtype", kernel_val.dtype)
  return can_use_tokamax_linear_ce(
      kernel_shape,
      dtype=dtype,
      weight_dtype=weight_dtype,
      sharding=getattr(model, "sharding", None),
      mesh=mesh or getattr(model, "mesh", None),
      z_loss_multiplier=0.0,
      enabled=True,
  )


def linear_cross_entropy(
    hidden_states: jax.Array,
    targets: jax.Array,
    lm_head_kernel: jax.Array,
    *,
    mask: jax.Array | None = None,
    sharding: Sharding | None = None,
    mesh: Any = None,
    reduction: Literal["mean", "sum"] = "mean",
    backend: Literal["auto", "tokamax", "jax"] = "auto",
    _implementation: str | tuple[str, ...] | None = None,
) -> jax.Array:
  """Computes linear projection + softmax cross-entropy, using Tokamax fused Pallas kernel on TPU gen >= 5.

  When `lm_head_kernel` `(H, V)` is sharded along `H` (e.g. FSDP/expert parameter sharding), keeps
  `lm_head_kernel` sharded in `shard_map` `in_specs` and runs `jax.lax.all_gather` inside the body so
  autodiff transposes the weight gradient into `psum_scatter` instead of a full replicated all-reduce.
  """
  if reduction not in ("mean", "sum"):
    raise ValueError(f"Expected reduction in ('mean', 'sum'); got {reduction!r}.")
  if backend not in ("auto", "tokamax", "jax"):
    raise ValueError(f"Expected backend in ('auto', 'tokamax', 'jax'); got {backend!r}.")

  active_mesh = _active_mesh_or_none(mesh)
  use_tokamax = False
  if backend == "tokamax":
    if not tokamax_linear_ce_available():
      raise ImportError("backend='tokamax' requested, but tokamax.linear_softmax_cross_entropy_loss is unavailable.")
    if _implementation is None and not can_use_tokamax_linear_ce(
        (lm_head_kernel.shape[0], lm_head_kernel.shape[1]),
        dtype=hidden_states.dtype,
        weight_dtype=lm_head_kernel.dtype,
        sharding=sharding,
        mesh=active_mesh,
        z_loss_multiplier=0.0,
        enabled=True,
    ):
      raise ValueError(
          "backend='tokamax' requested for linear_cross_entropy, but mesh/shapes/sharding are ineligible "
          f"(hidden_states={hidden_states.shape}, lm_head_kernel={lm_head_kernel.shape})."
      )
    use_tokamax = True
  elif backend == "auto":
    use_tokamax = can_use_tokamax_linear_ce(
        (lm_head_kernel.shape[0], lm_head_kernel.shape[1]),
        dtype=hidden_states.dtype,
        weight_dtype=lm_head_kernel.dtype,
        sharding=sharding,
        mesh=active_mesh,
        z_loss_multiplier=0.0,
        enabled=True,
    )

  if not use_tokamax:
    logits = jnp.matmul(
        hidden_states,
        lm_head_kernel.astype(hidden_states.dtype),
        preferred_element_type=jnp.float32,
    ).astype(jnp.float32)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    t_i32 = targets.astype(jnp.int32)
    if mask is not None:
      valid = mask != 0
      t_safe = jnp.where(valid, t_i32, 0)
      per_tok = -jnp.take_along_axis(log_probs, t_safe[..., None], axis=-1).squeeze(-1)
      m_f32 = mask.astype(jnp.float32)
      loss_sum = jnp.sum(per_tok * m_f32)
      if reduction == "sum":
        return loss_sum.astype(jnp.float32)
      return (loss_sum / jnp.maximum(jnp.sum(m_f32), 1.0)).astype(jnp.float32)
    per_tok = -jnp.take_along_axis(log_probs, t_i32[..., None], axis=-1).squeeze(-1)
    loss_sum = jnp.sum(per_tok)
    if reduction == "sum":
      return loss_sum.astype(jnp.float32)
    return (loss_sum / jnp.array(float(targets.size), dtype=jnp.float32)).astype(jnp.float32)

  tk = _import_tokamax(required=True)
  assert tk is not None
  b, s, h_dim = hidden_states.shape
  v_dim = lm_head_kernel.shape[1]

  batch_entry: MeshAxes = None
  length_entry: MeshAxes = None
  embed_entry: MeshAxes = None
  if active_mesh is not None and sharding is not None:
    act_spec = sharding("linear_ce_hidden", ("batch", "norm_length", "embed"), TensorType.ACTIVATION)
    cand_b = resolve_mesh_axes(active_mesh, act_spec[0])
    cand_l = resolve_mesh_axes(active_mesh, act_spec[1])
    if cand_l is None:
      alt_spec = sharding("linear_ce_hidden", ("batch", "length", "embed"), TensorType.ACTIVATION)
      cand_l = resolve_mesh_axes(active_mesh, alt_spec[1])
    if cand_b is not None and b % mesh_axis_size(active_mesh, cand_b) == 0:
      batch_entry = cand_b
    if cand_l is not None and s % mesh_axis_size(active_mesh, cand_l) == 0:
      length_entry = cand_l
    embed_entry, vocab_entry = _resolve_linear_ce_param_axes(sharding, (h_dim, v_dim), active_mesh)
    if vocab_entry is not None and mesh_axis_size(active_mesh, vocab_entry) > 1:
      raise ValueError(f"Tokamax linear_cross_entropy requires unsharded vocab; got vocab_axes={vocab_entry!r}.")

  def _per_shard(
      h_l: jax.Array,
      t_l: jax.Array,
      m_l: jax.Array | None,
      w_l: jax.Array,
  ) -> jax.Array:
    b_l, s_l, _ = h_l.shape
    w_cast = w_l.astype(h_l.dtype) if w_l.dtype != h_l.dtype else w_l
    w_full = jax.lax.all_gather(w_cast, embed_entry, axis=0, tiled=True) if embed_entry is not None else w_cast
    x_flat = h_l.reshape(b_l * s_l, h_dim)
    t_flat = t_l.reshape(b_l * s_l).astype(jnp.int32)
    if m_l is not None:
      t_safe = jnp.where(m_l.reshape(b_l * s_l) != 0, t_flat, 0)
    else:
      t_safe = t_flat
    impl: Any = _implementation if _implementation is not None else "mosaic_tpu"
    _log_kernel_dispatch(
        f"linear_ce_tokamax_{impl}_{embed_entry}",
        f"Linear CE resolved to tokamax.linear_softmax_cross_entropy_loss(implementation={impl!r}, "
        f"local_tokens={b_l * s_l}, H={h_dim}, V={v_dim}, w_embed_axes={embed_entry!r})",
    )
    per_tok = tk.linear_softmax_cross_entropy_loss(
        x_flat,
        t_safe,
        w_full,
        reduction="none",
        implementation=impl,
    )
    return per_tok.reshape(b_l, s_l).astype(jnp.float32)

  mask_aligned: jax.Array | None = mask
  if active_mesh is None or (batch_entry is None and length_entry is None and embed_entry is None):
    per_tok = _per_shard(hidden_states, targets, mask, lm_head_kernel)
  else:
    h_spec = P(batch_entry, length_entry, None)
    t_spec = P(batch_entry, length_entry)
    m_spec = t_spec if mask is not None else None
    w_spec = P(embed_entry, None)
    h_in = ensure_explicit_spec(hidden_states, h_spec, active_mesh)
    t_in = ensure_explicit_spec(targets, t_spec, active_mesh)
    m_in = ensure_explicit_spec(mask, m_spec, active_mesh)
    w_in = ensure_explicit_spec(lm_head_kernel, w_spec, active_mesh)
    mask_aligned = m_in
    per_tok = jax.shard_map(
        _per_shard,
        mesh=active_mesh,
        in_specs=(h_spec, t_spec, m_spec, w_spec),
        out_specs=t_spec,
        check_vma=False,
    )(h_in, t_in, m_in, w_in)

  if mask_aligned is not None:
    m_f32 = mask_aligned.astype(jnp.float32)
    loss_sum = jnp.sum(per_tok * m_f32)
    if reduction == "sum":
      return loss_sum.astype(jnp.float32)
    return (loss_sum / jnp.maximum(jnp.sum(m_f32), 1.0)).astype(jnp.float32)

  loss_sum = jnp.sum(per_tok)
  if reduction == "sum":
    return loss_sum.astype(jnp.float32)
  return (loss_sum / jnp.array(float(targets.size), dtype=jnp.float32)).astype(jnp.float32)


# ==============================================================================
# Unified Tokamax Gated DeltaNet (delegates to shared `kernels/attention/tokamax_gdn.py`)
# ==============================================================================


def _tpu_gdn_supported(mesh: Any = None) -> bool:
  """Returns True on a live TPU gen >= 6 backend (`tokamax_gdn` does not support CPU->TPU cross-compile)."""
  if not is_tpu_mesh(mesh) or jax.default_backend() != "tpu":
    return False
  return _tpu_generation_at_least(6, mesh)


def _relabel_segment_ids_on_resets(seg_l: jax.Array, cp_axis_name: str | None) -> jax.Array:
  """Assigns monotonic positive run IDs so zero-padding gaps reset state identically to `compute_segment_resets`."""
  seg_pos = jax.lax.stop_gradient(jnp.maximum(seg_l.astype(jnp.int32), 0))
  if cp_axis_name is None:
    prev_last = jnp.zeros((seg_pos.shape[0], 1), dtype=jnp.int32)
  else:
    cp_size = jax.lax.axis_size(cp_axis_name)
    rank = jax.lax.axis_index(cp_axis_name)
    shifted = jax.lax.ppermute(seg_pos[:, -1:], cp_axis_name, [(i, (i + 1) % cp_size) for i in range(cp_size)])
    prev_last = jnp.where(rank == 0, 0, shifted)
  resets = compute_segment_resets(seg_pos, prev_last_seg=prev_last).astype(jnp.int32)
  local_ids = jnp.cumsum(resets, axis=1)
  if cp_axis_name is not None:
    cp_size = jax.lax.axis_size(cp_axis_name)
    rank = jax.lax.axis_index(cp_axis_name)
    all_totals = jax.lax.all_gather(local_ids[:, -1:], cp_axis_name, axis=0)
    rank_mask = (jnp.arange(cp_size, dtype=jnp.int32) < rank)[:, None, None]
    offset = jnp.sum(jnp.where(rank_mask, all_totals, 0), axis=0)
    local_ids = local_ids + offset
  return jnp.where(seg_pos > 0, local_ids, 0)


def gated_delta_net(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    g: jax.Array,
    beta_logits: jax.Array,
    *,
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
    batch_axes: tuple[str, ...] = (),
    length_axes: tuple[str, ...] = (),
    segment_ids: jax.Array | None = None,
    backend: str = "auto",
    mesh: Any = None,
    _implementation: str = "mosaic",
) -> jax.Array | None:
  """Executes Gated DeltaNet via `maxtext.kernels.attention.tokamax_gdn.tokamax_chunk_gated_delta_rule`.

  Delegates directly to the shared adapter around public `tokamax.ops.gated_delta_net` with
  `use_gate_in_kernel=False` and `use_beta_sigmoid_in_kernel=True` (skipping `base.GatedDeltaNet`'s
  effectful post-sigmoid `checkify.debug_check` under remat). Grouped query/key heads
  (`num_v_heads % num_k_heads == 0`) are accepted without prior `jnp.repeat`.

  Args:
    query: `(B, S, H_QK, K)` query tensor.
    key: `(B, S, H_QK, K)` key tensor.
    value: `(B, S, H_V, V)` value tensor.
    g: `(B, S, H_V)` pre-activated natural-log decay (`<= 0`).
    beta_logits: `(B, S, H_V)` pre-sigmoid beta logits (sigmoid is computed inside the kernel).
    chunk_size: Recurrence chunk size (`(16, 32, 64, 128, 256, 512)` unpacked; `(16, 32, 64, 128)` for packed/CP).
    use_qk_l2norm: Whether to apply L2 normalization to `query` and `key` inside the kernel.
    batch_axes: Mesh axis names sharding the batch dimension (`B`).
    length_axes: Mesh axis names sharding the sequence dimension (`S`, sequence context parallel).
    segment_ids: Optional `(B, S)` packed document segment IDs (`<= 0` for padding). Relabeled monotonically
      across resets so interior masked-out gaps isolate recurrent state identically to `compute_segment_resets`.
    backend: `'auto'` (returns `None` if ineligible so caller falls back to pure-JAX),
      `'tokamax'` (fails closed with an exception if ineligible), or `'jax'` (always returns `None`).
    mesh: Optional JAX mesh; defaults to the active mesh in scope.

  Returns:
    `(B, S, H_V, V)` attention output cast to `value.dtype`, or `None` when pure-JAX fallback should be used.
  """
  if backend not in ("auto", "tokamax", "jax"):
    raise ValueError(f"Unknown GDN kernel backend {backend!r}; expected 'auto', 'tokamax', or 'jax'.")
  if backend == "jax":
    return None

  fail_closed = backend == "tokamax"

  def _reject(msg: str, exc_cls: type[Exception] = ValueError) -> None:
    if fail_closed:
      raise exc_cls(msg)

  active_mesh = _active_mesh_or_none(mesh)
  if _implementation == "mosaic" and not _tpu_gdn_supported(active_mesh):
    return _reject(
        "GDN backend 'tokamax' requires a live TPU gen >= 6 backend (offline CPU->TPU cross-compilation is unsupported).",
        ValueError,
    )
  if not tokamax_gdn_available():
    return _reject(
        "GDN backend 'tokamax' requested, but `tokamax.ops.gated_delta_net` is unavailable in this Tokamax build.",
        ImportError,
    )

  from maxtext.kernels.attention import tokamax_gdn  # pylint: disable=import-outside-toplevel

  b, s, num_k_heads, head_k_dim = query.shape
  num_v_heads, head_v_dim = value.shape[2], value.shape[-1]
  if segment_ids is not None and segment_ids.shape != (b, s):
    return _reject(f"Tokamax GDN requires segment_ids shape {(b, s)}; got {segment_ids.shape}.")
  if head_k_dim < 1 or head_k_dim > 256:
    return _reject(f"Tokamax GDN requires head_k_dim in [1, 256]; got {head_k_dim}.")
  if (
      query.dtype not in (jnp.bfloat16, jnp.float32)
      or key.dtype not in (jnp.bfloat16, jnp.float32)
      or value.dtype not in (jnp.bfloat16, jnp.float32)
  ):
    return _reject(
        "Tokamax GDN requires bfloat16 or float32 inputs; "
        f"got query={query.dtype}, key={key.dtype}, value={value.dtype}."
    )
  if query.shape[2] != key.shape[2]:
    return _reject(f"Tokamax GDN requires query and key head counts to match; got {query.shape[2]} vs {key.shape[2]}.")
  if num_k_heads <= 0 or num_v_heads <= 0 or num_v_heads % num_k_heads != 0:
    return _reject(
        f"Tokamax GDN requires num_v_heads ({num_v_heads}) to be a positive multiple of num_k_heads ({num_k_heads})."
    )

  eff_batch_axes = tuple(
      ax
      for ax in batch_axes
      if active_mesh is not None and ax in active_mesh.axis_names and int(active_mesh.shape[ax]) > 1
  )
  eff_length_axes = tuple(
      ax
      for ax in length_axes
      if active_mesh is not None and ax in active_mesh.axis_names and int(active_mesh.shape[ax]) > 1
  )
  if eff_batch_axes and b % math.prod(int(active_mesh.shape[ax]) for ax in eff_batch_axes) != 0:
    eff_batch_axes = ()

  cp_size = math.prod(int(active_mesh.shape[ax]) for ax in eff_length_axes) if (active_mesh and eff_length_axes) else 1
  allowed_chunks = (
      tokamax_gdn.TOKAMAX_GDN_PACKED_OR_SEQ_CP_CHUNK_SIZES
      if (cp_size > 1 or segment_ids is not None)
      else tokamax_gdn.TOKAMAX_GDN_UNPACKED_CHUNK_SIZES
  )
  if isinstance(chunk_size, bool) or chunk_size not in allowed_chunks:
    return _reject(f"Tokamax GDN requires chunk_size in {allowed_chunks}; got {chunk_size}.")

  if cp_size > 1:
    if len(eff_length_axes) != 1:
      return _reject(f"Tokamax GDN context parallelism requires a single length mesh axis; got {eff_length_axes}.")
    if not _tokamax_gdn_cp_supported():
      return _reject(
          "Tokamax GDN sequence context parallelism requires `ContextParallelMetadata` in this Tokamax build.",
          ImportError,
      )
    if _implementation == "mosaic" and (head_k_dim % 128 != 0 or head_v_dim % 128 != 0):
      return _reject(
          f"Tokamax GDN context parallelism requires K, V divisible by 128; got K={head_k_dim}, V={head_v_dim}."
      )
    if s % (cp_size * chunk_size) != 0:
      return _reject(f"Sequence length {s} must be divisible by cp_size * chunk_size ({cp_size * chunk_size}).")
  elif s % chunk_size != 0:
    return _reject(f"Sequence length {s} must be divisible by chunk_size ({chunk_size}).")

  _log_kernel_dispatch(
      f"gdn_tokamax_native_cp{cp_size}_{_implementation}",
      f"GDN resolved to tokamax_gdn.tokamax_chunk_gated_delta_rule(implementation={_implementation!r}, "
      f"use_qk_l2norm={use_qk_l2norm}, cp_size={cp_size}, chunk_size={chunk_size})",
  )

  out_dtype = value.dtype
  cp_axis_name = eff_length_axes[0] if cp_size > 1 else None

  def _run_local(
      q_l: jax.Array,
      k_l: jax.Array,
      v_l: jax.Array,
      g_l: jax.Array,
      b_l: jax.Array,
      seg_l: jax.Array | None = None,
  ) -> jax.Array:
    relabelled_seg = None if seg_l is None else _relabel_segment_ids_on_resets(seg_l, cp_axis_name)
    out_l, _ = tokamax_gdn.tokamax_chunk_gated_delta_rule(
        query=q_l,
        key=k_l,
        value=v_l,
        g=g_l,
        b=b_l,
        chunk_size=chunk_size,
        initial_state=None,
        output_final_state=False,
        use_qk_norm_in_gdn=use_qk_l2norm,
        compute_dtype=out_dtype,
        mesh=active_mesh if cp_axis_name is not None else None,
        cp_axis=cp_axis_name,
        segment_ids=relabelled_seg,
        residual_checkpoint_name=tokamax_gdn.TOKAMAX_GDN_RESIDUAL_CHECKPOINT_NAME,
        cp_residual_checkpoint_name="context",
        implementation=_implementation,
    )
    return out_l.astype(out_dtype)

  mesh_size = math.prod(int(active_mesh.shape[ax]) for ax in active_mesh.axis_names) if active_mesh is not None else 1
  has_explicit_axis = active_mesh is not None and any(
      t == jax.sharding.AxisType.Explicit for t in getattr(active_mesh, "axis_types", ())
  )
  if active_mesh is None or (mesh_size <= 1 and not has_explicit_axis):
    seg_arg = None if segment_ids is None else segment_ids.astype(jnp.int32)
    return _run_local(query, key, value, g, beta_logits, seg_arg)

  b_entry: MeshAxes = eff_batch_axes[0] if len(eff_batch_axes) == 1 else (eff_batch_axes or None)
  l_entry: MeshAxes = eff_length_axes[0] if len(eff_length_axes) == 1 else (eff_length_axes or None)
  spec4 = P(b_entry, l_entry, None, None)
  spec3 = P(b_entry, l_entry, None)
  spec2 = P(b_entry, l_entry)

  q_in = ensure_explicit_spec(query, spec4, active_mesh)
  k_in = ensure_explicit_spec(key, spec4, active_mesh)
  v_in = ensure_explicit_spec(value, spec4, active_mesh)
  g_in = ensure_explicit_spec(g, spec3, active_mesh)
  b_in = ensure_explicit_spec(beta_logits, spec3, active_mesh)
  if segment_ids is not None:
    seg_in = ensure_explicit_spec(segment_ids.astype(jnp.int32), spec2, active_mesh)
    return jax.shard_map(
        _run_local,
        mesh=active_mesh,
        in_specs=(spec4, spec4, spec4, spec3, spec3, spec2),
        out_specs=spec4,
        check_vma=False,
    )(q_in, k_in, v_in, g_in, b_in, seg_in)

  return jax.shard_map(
      _run_local,
      mesh=active_mesh,
      in_specs=(spec4, spec4, spec4, spec3, spec3),
      out_specs=spec4,
      check_vma=False,
  )(q_in, k_in, v_in, g_in, b_in)


def active_activation_mesh_axes(
    sharding: Sharding | None,
    logical_axis: str,
    tensor_name: str | None = None,
) -> tuple[str, ...]:
  """Returns active (`size > 1`) mesh axes mapped to `logical_axis` when a multi-device mesh is set."""
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or mesh.size <= 1:
    return ()
  spec = (sharding or DefaultSharding())(tensor_name or logical_axis, (logical_axis,), TensorType.ACTIVATION)
  return tuple(ax for ax in mesh_axis_names(spec[0]) if mesh.shape.get(ax, 1) > 1)


def resolve_auto_mesh(
    probe: Any = None,
) -> tuple[jax.sharding.Mesh | jax.sharding.AbstractMesh, jax.sharding.Mesh | None, bool]:
  """Resolves `(abstract_mesh, concrete_mesh, use_sharding)` for `Auto`-mode multi-device `shard_map`."""
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or mesh.size <= 1 or any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types):
    return mesh, None, False
  concrete_mesh: jax.sharding.Mesh | None = None
  try:
    cand_mesh = jax.sharding.get_mesh()
    if isinstance(cand_mesh, jax.sharding.Mesh) and not cand_mesh.empty:
      concrete_mesh = cand_mesh
  except ValueError:
    concrete_mesh = None
  if concrete_mesh is None and probe is not None:
    raw_probe = getattr(probe, "primal", probe)
    if isinstance(getattr(raw_probe, "sharding", None), jax.sharding.SingleDeviceSharding):
      return mesh, None, False
  return mesh, concrete_mesh, True


def effective_decoder_segment_ids(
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


def last_axis_unsharded(x: jax.Array) -> bool:
  """Returns False only when an `Explicit` mesh shards `x`'s trailing dimension."""
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or not any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types):
    return True
  spec = getattr(getattr(jax.typeof(x), "sharding", None), "spec", None)
  return spec is None or len(spec) < x.ndim or spec[-1] is None


def is_host_resident_array(value: jax.Array, param: Any = None) -> bool:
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


def is_plain_linear(module: Any, *, skip_submodules: Collection[str] = ()) -> bool:
  """Returns True for an unquantized `nnx.Linear` (incl. `add_named_scopes` and `skip_submodules` Qwix paths)."""
  from flax import nnx  # pylint: disable=import-outside-toplevel

  cls = type(module)
  while "_m3_named_scope" in vars(cls):
    cls = cls.__bases__[0]
  if cls is not nnx.Linear:
    return False
  qwix_path = getattr(module, "qwix_path", None)
  if qwix_path is None:
    return True
  parts = qwix_path if isinstance(qwix_path, (tuple, list)) else str(qwix_path).split("/")
  return any(str(part) in skip_submodules for part in parts)


def resolve_pallas_token_sharding(
    x: jax.Array,
    sharding: Sharding | None,
) -> tuple[bool, Any, tuple[Any, ...], int]:
  """Resolves `Auto` mesh + leading token `PartitionSpec` entries for per-shard Pallas execution."""
  mesh, concrete_mesh, use_sharding = resolve_auto_mesh(probe=x)
  if not mesh.empty and any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types):
    return False, None, (), 0
  shmap_mesh = (concrete_mesh if concrete_mesh is not None else mesh) if use_sharding else None
  sharding_obj = sharding or DefaultSharding()
  if use_sharding:
    batch_axes = active_activation_mesh_axes(sharding_obj, "batch")
    b_shards = math.prod(int(mesh.shape[ax]) for ax in batch_axes) if batch_axes else 1
    if b_shards > 1 and x.shape[0] % b_shards != 0:
      return False, None, (), 0
    b_entry = batch_axes if (batch_axes and b_shards > 1) else None
    if x.ndim == 3:
      norm_len_axes = active_activation_mesh_axes(sharding_obj, "norm_length")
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
