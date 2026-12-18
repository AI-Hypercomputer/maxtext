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

"""Loads scanned MaxText Orbax checkpoints into in-process vLLM rollout weights.

`load_scanned_checkpoint` loads a scanned MaxText checkpoint (`scan_layers=True`)
into an initialized unscanned in-process vLLM rollout target
(`ScannedCheckpointTarget`) while freeing scanned source buffers once their last
conversion group completes, keeping peak HBM near one copy of the model weights.
It detects the checkpoint's param item dir, storage format and MoE `wi` layout
itself. `resolve_scanned_checkpoint` is the file-only part of that detection,
for callers that want a bad path to fail before starting vLLM.

TODO: Replace the `_build_plan`/`_execute_group` hook orchestration around
`MaxTextToMaxTextConverter` once MaxText's consolidated weight conversion API
lands with native source-buffer freeing and pre-fused MoE `wi` re-layout
support, without modifying legacy `MaxTextToMaxTextConverter`.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import functools
import gc
import json
import logging
import math
import os
import re
import threading
from typing import Any, Protocol, runtime_checkable
import warnings

from etils import epath
from flax import nnx
import jax
import jaxtyping
from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE
from maxtext.configs import pyconfig
from maxtext.integration.vllm.convert_utils import _get_n_shards
from maxtext.integration.vllm.convert_utils import _partition_size
from maxtext.integration.vllm.weight_converter import ConversionPlanError
from maxtext.integration.vllm.weight_converter import MaxTextToMaxTextConverter
from maxtext.layers import fsdp_prefetch_inhomogeneous
from maxtext.layers import moe
from maxtext.utils import model_creation_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from orbax import checkpoint as ocp

# Orbax PyTree item dirs a scanned checkpoint step dir may hold its params in,
# tried in order after `path` itself. These are checkpoint item names, not
# parameter names; `from_pretrained` needs the item dir itself.
_PARAM_ITEM_DIRS = (
    # MaxText `CheckpointManager`, `to_maxtext` and `save_params_to_path`.
    "items",
    # Orbax `CheckpointManager` with a single unnamed item.
    "default",
    # Tunix `sft/checkpoint_manager.py`.
    "model_params",
)

# Routed-expert MoE leaf names eligible for per-group streaming restore.
_EXPERT_LEAF_NAMES = ("wi", "wi_0", "wi_1", "wo")

# Orbax scales `restore_concurrent_gb` by 10**9 (`_concurrent_bytes`) and
# rejects `requested_bytes >= max_bytes` (`ByteLimiter.wait_for_bytes`).
_ORBAX_GB_BYTES = 10**9


@runtime_checkable
class ScannedCheckpointTarget(Protocol):
  """In-process vLLM weights that a scanned MaxText checkpoint is loaded into.

  `tunix.generate.vllm_sampler.VllmSampler` satisfies this protocol, as does an
  initialized `InprocessVllmSampler` (`tunix.rl.rollout`).
  `update_params` re-allocates the KV cache that `delete_cache` freed, and
  reshards in chunks when configured by the caller.
  """

  @property
  def transformer_state(self) -> nnx.State:
    ...

  def update_params(self, updated_weights: jaxtyping.PyTree) -> None:
    ...

  def delete_cache(self) -> None:
    ...


@dataclasses.dataclass(frozen=True)
class ScannedCheckpointStorage:
  """Where and how a scanned checkpoint stores its parameters.

  Attributes:
    params_dir: Orbax PyTree item dir of the parameters, as passed to
      `from_pretrained` in `load_parameters_path`.
    use_ocdbt: Whether the item is stored with OCDBT.
    use_zarr3: Whether the arrays are stored as Zarr v3.
  """

  params_dir: str
  use_ocdbt: bool
  use_zarr3: bool


def resolve_scanned_checkpoint(path: str | os.PathLike[str]) -> ScannedCheckpointStorage:
  """Finds the param item dir of a scanned checkpoint and its storage format.

  Only reads files: it neither builds a MaxText config nor initializes JAX, so
  callers can run it before starting vLLM to fail fast on a bad path.
  `load_scanned_checkpoint` calls it too.

  Args:
    path: A checkpoint step dir, or the param item dir itself.

  Returns:
    The param item dir and its storage format.

  Raises:
    FileNotFoundError: If neither `path` nor any known item dir under it holds
      Orbax `_METADATA`.
    ValueError: If `_METADATA` has no Orbax tree metadata.
  """
  root = epath.Path(path)
  candidates = [root] + [root / name for name in _PARAM_ITEM_DIRS]
  params_dir = next((c for c in candidates if (c / "_METADATA").exists()), None)
  if params_dir is None:
    raise FileNotFoundError(
        f"No Orbax checkpoint `_METADATA` found for scanned checkpoint {path}; tried: "
        + ", ".join(str(c) for c in candidates)
    )
  metadata_file = params_dir / "_METADATA"
  try:
    metadata = json.loads(metadata_file.read_text())
  except json.JSONDecodeError as e:
    raise ValueError(f"{metadata_file} is not valid JSON.") from e
  if not isinstance(metadata, dict) or not isinstance(metadata.get("tree_metadata"), dict):
    raise ValueError(f"{metadata_file} has no Orbax `tree_metadata` mapping.")
  # `PyTreeCheckpointHandler().metadata()` would give `use_zarr3` too, but
  # constructing the handler initializes the JAX backends. Orbax reads the same
  # key, defaulting to False (`InternalTreeMetadata.from_json`).
  return ScannedCheckpointStorage(
      params_dir=str(params_dir),
      use_ocdbt=ocp.type_handlers.is_ocdbt_checkpoint(params_dir),
      use_zarr3=bool(metadata.get("use_zarr3", False)),
  )


def _delete_arrays(tree: jaxtyping.PyTree, keep: jaxtyping.PyTree | None = None) -> None:
  """Frees the live `jax.Array` leaves of `tree` that are not in `keep`."""
  keep_ids = {id(leaf) for leaf in jax.tree_util.tree_leaves(keep)}
  for leaf in jax.tree_util.tree_leaves(tree):
    if isinstance(leaf, jax.Array) and id(leaf) not in keep_ids and not leaf.is_deleted():
      leaf.delete()


def _place_on(out: jax.Array, sharding: jax.sharding.Sharding) -> jax.Array:
  """Moves `out` onto `sharding`, freeing its old buffer unless it is reused."""
  if out.sharding == sharding:
    return out
  placed = jax.device_put(out, sharding)
  jax.block_until_ready(placed)
  # An equivalent sharding can hand back the same buffer.
  if not out.sharding.is_equivalent_to(sharding, out.ndim):
    _delete_arrays(out, keep=placed)
  return placed


def _nbytes(arr: Any) -> int:
  """Returns the byte size of an array or `jax.ShapeDtypeStruct`."""
  return math.prod(arr.shape) * jax.numpy.dtype(arr.dtype).itemsize


def _to_plain_dict(tree: Any) -> Any:
  """Converts nested mappings (such as `nnx.State`) into plain dicts without stripping `'value'` keys."""
  if hasattr(tree, "items"):
    return {k: _to_plain_dict(v) for k, v in tree.items()}
  return tree


def _set_nested(root: dict[Any, Any], path: tuple[Any, ...], value: Any) -> None:
  """Inserts `value` at `path` inside nested dict `root`, creating intermediate dicts."""
  node = root
  for key in path[:-1]:
    node = node.setdefault(key, {})
  node[path[-1]] = value


def _get_nested(root: Mapping[Any, Any], path: tuple[Any, ...]) -> Any:
  """Reads the leaf stored at `path` inside nested mapping `root`."""
  node: Any = root
  for key in path:
    node = node[key]
  return node


def _strip_shared_base_root(mapping: dict[tuple[Any, ...], Any]) -> dict[tuple[Any, ...], Any]:
  """Mirrors `weight_converter._strip_root(flat, 'base')` so lookup keys match `src_flat`."""
  stripped = dict(mapping)
  while stripped and all(k and k[0] == "base" for k in stripped):
    stripped = {k[1:]: v for k, v in stripped.items()}
  return stripped


@dataclasses.dataclass(frozen=True)
class _LeafRestoreSpec:
  """Everything needed to lazily restore and shape-align a single scanned checkpoint leaf."""

  ckpt_path: tuple[Any, ...]
  abstract_leaf: Any
  restore_arg: Any
  logical_spec: Any


@dataclasses.dataclass
class _StreamingState:
  """Per-load state shared across `_build_plan` and `_execute_group` hooks."""

  ckptr: Any
  params_dir: str
  mesh: Any
  scan_axis: int
  cycle: int
  leaf_specs: Mapping[tuple[Any, ...], _LeafRestoreSpec]
  prefused_parents: set[tuple[Any, ...]] = dataclasses.field(default_factory=set)
  abstract_flat: dict[tuple[Any, ...], Any] = dataclasses.field(default_factory=dict)
  expert_disk_keys: set[tuple[Any, ...]] = dataclasses.field(default_factory=set)
  non_expert_disk_keys: tuple[tuple[Any, ...], ...] = ()
  remaining_disk_reads: dict[tuple[Any, ...], int] = dataclasses.field(default_factory=dict)
  loaded: dict[tuple[Any, ...], jax.Array] = dataclasses.field(default_factory=dict)
  non_expert_loaded: bool = False


def _build_leaf_restore_specs(
    param_state: nnx.State,
    meta_tree: Mapping[str, Any],
    specs: Mapping[str, Any],
    mesh: Any,
    params_dir: str,
) -> dict[tuple[Any, ...], _LeafRestoreSpec]:
  """Builds a post-`'base'`-strip map from scanned param key to its Orbax restore descriptor.

  Mirrors `model_creation_utils.from_pretrained` for Linen (`params/params`, extra
  `params/<collection>`, and optional `nnx_aux/model`) and NNX (optional `base` root,
  optional `{'value': ...}` leaf wrapper, and `Partitioned` stripping) without allocating
  device buffers. Raises `ValueError` if required model leaves are absent on disk.
  """
  # pylint: disable=protected-access
  flat_specs = nnx.traversals.flatten_mapping(specs) if specs else {}
  raw_specs: dict[tuple[Any, ...], _LeafRestoreSpec] = {}
  params_node = meta_tree.get("params")
  if isinstance(params_node, Mapping) and "params" in params_node:
    target_for_restore = nnx.to_pure_dict(param_state)
    ckpt_collections = params_node
    item_params: dict[Any, Any] = {
        "params": model_creation_utils._intersect_with_metadata(target_for_restore, ckpt_collections["params"])
        if len(ckpt_collections) > 1
        else target_for_restore
    }
    for col, col_meta in ckpt_collections.items():
      if col != "params":
        col_target = model_creation_utils._intersect_with_metadata(target_for_restore, col_meta)
        if col_target:
          item_params[col] = col_target

    aux_meta = meta_tree.get("nnx_aux")
    aux_model_meta = aux_meta.get("model") if isinstance(aux_meta, Mapping) else None
    aux_target = (
        model_creation_utils._intersect_with_metadata(target_for_restore, aux_model_meta)
        if isinstance(aux_model_meta, Mapping)
        else {}
    )

    if len(ckpt_collections) > 1:
      restored_paths: set[tuple[Any, ...]] = set()
      for col_target in item_params.values():
        restored_paths.update(nnx.traversals.flatten_mapping(col_target).keys())
      missing_paths = sorted(
          (
              p
              for p in set(nnx.traversals.flatten_mapping(target_for_restore).keys()) - restored_paths
              if not model_creation_utils.checkpointing._is_custom_projector_problem(
                  "/".join(map(str, p)), target_for_restore
              )
          ),
          key=lambda p: tuple(map(str, p)),
      )
    else:
      aux_paths = set(nnx.traversals.flatten_mapping(aux_target).keys()) if aux_target else set()
      missing_paths = sorted(
          (
              p
              for p in nnx.traversals.flatten_mapping(target_for_restore).keys()
              if p not in aux_paths
              and _lookup_meta_leaf(ckpt_collections["params"], p) is None
              and not model_creation_utils.checkpointing._is_custom_projector_problem(
                  "/".join(map(str, p)), target_for_restore
              )
          ),
          key=lambda p: tuple(map(str, p)),
      )
    if missing_paths:
      raise ValueError(
          f"Checkpoint {params_dir} is missing {len(missing_paths)} model leaves, e.g."
          f" {['/'.join(map(str, p)) for p in missing_paths[:5]]}"
      )

    for col, col_target in item_params.items():
      col_args = model_creation_utils._fix_restore_args_for_shape_mismatch(
          ocp.checkpoint_utils.construct_restore_args(col_target),
          ckpt_collections[col],
          mesh,
      )
      flat_args = nnx.traversals.flatten_mapping(col_args)
      for p, leaf in nnx.traversals.flatten_mapping(col_target).items():
        raw_specs[p] = _LeafRestoreSpec(
            ckpt_path=("params", col) + p,
            abstract_leaf=leaf,
            restore_arg=flat_args[p],
            logical_spec=flat_specs.get(p),
        )
    if aux_target:
      aux_args = model_creation_utils._fix_restore_args_for_shape_mismatch(
          ocp.checkpoint_utils.construct_restore_args(aux_target),
          aux_model_meta,
          mesh,
      )
      flat_aux_args = nnx.traversals.flatten_mapping(aux_args)
      for p, leaf in nnx.traversals.flatten_mapping(aux_target).items():
        raw_specs[p] = _LeafRestoreSpec(
            ckpt_path=("nnx_aux", "model") + p,
            abstract_leaf=leaf,
            restore_arg=flat_aux_args[p],
            logical_spec=flat_specs.get(p),
        )
  else:
    has_base_key = "base" in meta_tree
    meta_tree_for_params = meta_tree["base"] if has_base_key else meta_tree
    use_value_wrapper = model_creation_utils._checkpoint_uses_value_wrapper(meta_tree_for_params, param_state)
    partitioned_cls = model_creation_utils.Partitioned

    def _unwrap_var(var: Any) -> Any:
      inner = var.get_value() if hasattr(var, "get_value") else var[...]
      if hasattr(inner, "shape"):
        return inner
      return jax.tree.map(
          lambda x: x.value if isinstance(x, partitioned_cls) else x,
          inner,
          is_leaf=lambda x: isinstance(x, partitioned_cls),
      )

    def _build_value_target(var: Any) -> Any:
      inner = _unwrap_var(var)
      return {"value": inner} if use_value_wrapper else inner

    target_for_restore = _to_plain_dict(
        jax.tree.map(_build_value_target, param_state, is_leaf=lambda n: isinstance(n, nnx.Variable))
    )
    restore_args = _to_plain_dict(
        model_creation_utils._fix_restore_args_for_shape_mismatch(
            ocp.checkpoint_utils.construct_restore_args(target_for_restore),
            meta_tree_for_params,
            mesh,
        )
    )
    root_prefix = ("base",) if has_base_key else ()
    missing_paths: list[tuple[Any, ...]] = []

    def _collect_nnx(node: Any, path: tuple[Any, ...]) -> None:
      if isinstance(node, nnx.Variable):
        inner = _unwrap_var(node)
        base_subpath = path + (("value",) if use_value_wrapper else ())
        if isinstance(inner, Mapping):
          for sub_p, leaf in nnx.traversals.flatten_mapping(inner).items():
            param_p = path + sub_p
            ckpt_sub = base_subpath + sub_p
            if _lookup_meta_leaf(meta_tree_for_params, ckpt_sub) is None:
              missing_paths.append(param_p)
              continue
            raw_specs[param_p] = _LeafRestoreSpec(
                ckpt_path=root_prefix + ckpt_sub,
                abstract_leaf=leaf,
                restore_arg=_get_nested(restore_args, ckpt_sub),
                logical_spec=flat_specs.get(param_p),
            )
        else:
          if _lookup_meta_leaf(meta_tree_for_params, base_subpath) is None:
            missing_paths.append(path)
            return
          raw_specs[path] = _LeafRestoreSpec(
              ckpt_path=root_prefix + base_subpath,
              abstract_leaf=inner,
              restore_arg=_get_nested(restore_args, base_subpath),
              logical_spec=flat_specs.get(path),
          )
        return
      if hasattr(node, "items"):
        for k, v in node.items():
          _collect_nnx(v, path + (k,))

    _collect_nnx(param_state, ())
    if missing_paths:
      missing_paths.sort(key=lambda p: tuple(map(str, p)))
      raise ValueError(
          f"Checkpoint {params_dir} is missing {len(missing_paths)} model leaves, e.g."
          f" {['/'.join(map(str, p)) for p in missing_paths[:5]]}"
      )
  # pylint: enable=protected-access
  return _strip_shared_base_root(raw_specs)


def _disk_key(key: tuple[Any, ...], prefused_parents: set[tuple[Any, ...]]) -> tuple[Any, ...]:
  """Maps split `wi_0`/`wi_1` placeholder keys back to their on-disk pre-fused `wi` key."""
  if key and key[-1] in ("wi_0", "wi_1") and key[:-1] in prefused_parents:
    return key[:-1] + ("wi",)
  return key


def _unique_disk_keys(
    source_keys: Sequence[tuple[Any, ...]], prefused_parents: set[tuple[Any, ...]]
) -> tuple[tuple[Any, ...], ...]:
  """Returns de-duplicated on-disk keys for `source_keys` in first-seen order."""
  return tuple(dict.fromkeys(_disk_key(k, prefused_parents) for k in source_keys))


def _is_expert_group(
    op: str,
    local_index: int | None,
    unique_disk_keys: Sequence[tuple[Any, ...]],
    abstract_flat: Mapping[tuple[Any, ...], Any],
) -> bool:
  """Returns True for scanned routed-expert MoE groups (rank 4 flat, rank 5 nested)."""
  expected_ndim = 5 if local_index is not None else 4
  return (
      bool(unique_disk_keys)
      and op in ("slice", "fuse_moe")
      and all(str(dk[-1]) in _EXPERT_LEAF_NAMES and abstract_flat[dk].ndim == expected_ndim for dk in unique_disk_keys)
  )


def _can_stage_nested_experts_on_cpu() -> bool:
  """Returns True when nested `local_layers` expert tensors stage onto one local CPU."""
  return jax.process_count() == 1 and not model_creation_utils._is_pathways_backend()  # pylint: disable=protected-access


def _lookup_meta_leaf(meta_tree: Mapping[Any, Any], path: tuple[Any, ...]) -> Any:
  """Returns the metadata entry at `path` (accepting stringified keys), or None."""
  node: Any = meta_tree
  for key in path:
    if not isinstance(node, Mapping):
      return None
    if key in node:
      node = node[key]
    elif str(key) in node:
      node = node[str(key)]
    else:
      return None
  return node


def _cpu_staging_concurrent_gb(
    scanned_cfg: Any,
    leaf_specs: Mapping[tuple[Any, ...], _LeafRestoreSpec],
    meta_tree: Mapping[Any, Any],
    *,
    unstack_local_layers: bool,
) -> int | None:
  """Returns a raised `checkpoint_storage_concurrent_gb` for CPU-staged 5D expert leaves, or None.

  Single-host non-Pathways runs restore each nested `local_layers` expert tensor onto one
  CPU device instead of sharding across accelerators. Sizing from the largest single leaf
  (not the sum of `wi_0` and `wi_1`) clears Orbax's strict `requested_bytes >= max_bytes`
  guard while keeping concurrent leaf reads serialized.
  """
  current_gb = getattr(scanned_cfg, "checkpoint_storage_concurrent_gb", None)
  if (
      unstack_local_layers
      or not _can_stage_nested_experts_on_cpu()
      or not isinstance(current_gb, int)
      or isinstance(current_gb, bool)
      or current_gb <= 0
  ):
    return None
  max_bytes = 0
  for dk, spec in leaf_specs.items():
    if not dk or str(dk[-1]) not in _EXPERT_LEAF_NAMES or spec.abstract_leaf.ndim != 5:
      continue
    leaf_bytes = _nbytes(spec.abstract_leaf)
    meta_leaf = _lookup_meta_leaf(meta_tree, spec.ckpt_path)
    if (
        meta_leaf is not None
        and getattr(meta_leaf, "shape", None) is not None
        and getattr(meta_leaf, "dtype", None) is not None
    ):
      leaf_bytes = max(leaf_bytes, _nbytes(meta_leaf))
    max_bytes = max(max_bytes, leaf_bytes)
  if max_bytes <= 0:
    return None
  required_gb = max_bytes // _ORBAX_GB_BYTES + 1
  return required_gb if required_gb > current_gb else None


def _drop_slot_sharding(
    sharding: jax.sharding.Sharding | None,
    ndim: int,
    slot_axis: int,
    *,
    split_width: int | None = None,
) -> jax.sharding.Sharding | None:
  """Drops `slot_axis` from a `NamedSharding`, relaxing the last axis if `split_width` is indivisible."""
  if not isinstance(sharding, jax.sharding.NamedSharding):
    return sharding
  axes = tuple(sharding.spec) + (None,) * max(0, ndim - len(sharding.spec))
  slot_axes = list(axes[:slot_axis] + axes[slot_axis + 1 :])
  if split_width is not None and slot_axes and split_width % _partition_size(slot_axes[-1], sharding.mesh) != 0:
    slot_axes[-1] = None
  return jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec(*slot_axes))


def _slice_cycle_slot(arr: jax.Array, local_index: int, scan_axis: int, cycle: int, source_path: str) -> jax.Array:
  """Extracts `local_index` along the nested cycle-slot axis (`scan_axis + 1`)."""
  slot_axis = scan_axis + 1
  if arr.ndim <= slot_axis or arr.shape[slot_axis] != cycle - 1:
    raise ConversionPlanError(
        f"Expected a nested cycle-slot axis of {cycle - 1} slots on axis {slot_axis} of {source_path}, "
        f"found shape {arr.shape}. Check param_scan_axis and inhomogeneous_layer_cycle_interval."
    )
  return jax.lax.index_in_dim(arr, local_index, axis=slot_axis, keepdims=False)


def _put_ready(arr: jax.Array, sharding: jax.sharding.Sharding | None) -> jax.Array:
  """Transfers `arr` to `sharding` and blocks until the destination buffer is ready."""
  placed = jax.device_put(arr) if sharding is None else jax.device_put(arr, sharding)
  jax.block_until_ready(placed)
  return placed


def _maybe_free_staged_cpu(buf: jax.Array, cpu_dev: jax.Device, dests: Sequence[jax.Array], keep: Any) -> None:
  """Frees a CPU staging slice right away once transferred to disjoint target devices (e.g. TPU).

  When `cpu_dev` overlaps a destination device (CPU-only tests), `jax.device_put` can share
  that shard's underlying buffer; defer deletion to the per-group `finally:` block instead.
  """
  if all(cpu_dev not in d.devices() for d in dests):
    _delete_arrays(buf, keep=keep)


def _restore_disk_keys(
    state: _StreamingState,
    keys: Sequence[tuple[Any, ...]],
    *,
    cpu_dev: jax.Device | None = None,
) -> None:
  """Lazily restores any `keys` not yet in `state.loaded` in a single Orbax call."""
  missing = [dk for dk in dict.fromkeys(keys) if dk not in state.loaded]
  if not missing:
    return
  cpu_sharding = jax.sharding.SingleDeviceSharding(cpu_dev) if cpu_dev is not None else None
  subset_item: dict[Any, Any] = {}
  subset_restore_args: dict[Any, Any] = {}
  for dk in missing:
    spec = state.leaf_specs[dk]
    arg = spec.restore_arg
    item_leaf = spec.abstract_leaf
    if cpu_sharding is not None:
      item_leaf = jax.ShapeDtypeStruct(spec.abstract_leaf.shape, spec.abstract_leaf.dtype, sharding=cpu_sharding)
      if isinstance(arg, ocp.ArrayRestoreArgs):
        arg = dataclasses.replace(arg, sharding=cpu_sharding, mesh=None, mesh_axes=None)
    _set_nested(subset_item, spec.ckpt_path, item_leaf)
    _set_nested(subset_restore_args, spec.ckpt_path, arg)

  with state.mesh:
    restored = state.ckptr.restore(
        epath.Path(state.params_dir),
        item=subset_item,
        transforms={},
        restore_args=subset_restore_args,
    )
  try:
    for dk in missing:
      spec = state.leaf_specs[dk]
      raw = _get_nested(restored, spec.ckpt_path)
      if raw.shape != spec.abstract_leaf.shape:
        if cpu_dev is not None:
          target_abstract = jax.ShapeDtypeStruct(
              spec.abstract_leaf.shape, spec.abstract_leaf.dtype, sharding=cpu_sharding
          )
          with jax.default_device(cpu_dev):
            aligned = model_creation_utils._align_checkpoint_to_model_shapes(  # pylint: disable=protected-access
                raw, target_abstract, spec.logical_spec
            )
        else:
          aligned = model_creation_utils._align_checkpoint_to_model_shapes(  # pylint: disable=protected-access
              raw, spec.abstract_leaf, spec.logical_spec
          )
        _delete_arrays(raw, keep=aligned)
        raw = aligned
      state.loaded[dk] = raw
  except BaseException:
    _delete_arrays(restored, keep=state.loaded)
    raise


def _split_prefused_wi_then_build_plan(
    build_plan: Callable[..., Any],
    state: _StreamingState,
    split_keys: Callable[..., Iterable[tuple[Any, ...]]],
    src_flat: dict[tuple[Any, ...], Any],
    tgt_flat: Mapping[tuple[Any, ...], Any],
    skip_paths: frozenset[tuple[Any, ...]] = frozenset(),
) -> Any:
  """Plans conversion on abstract leaves, orders per-slot largest-first, and counts disk reads."""
  state.abstract_flat = dict(src_flat)
  state.prefused_parents.clear()
  for key in list(split_keys(src_flat, tgt_flat, lambda src, tgt: build_plan(src, tgt, skip_paths))):
    wi = src_flat.pop(key)
    state.prefused_parents.add(key[:-1])
    src_flat[key[:-1] + ("wi_0",)] = wi
    src_flat[key[:-1] + ("wi_1",)] = wi
  plan = build_plan(src_flat, tgt_flat, skip_paths)

  slot_divisor = max(state.cycle - 1, 1)

  def _sort_key(entry: Any) -> tuple[Any, ...]:
    local_index = getattr(entry, "local_index", None)
    unique_dks = _unique_disk_keys(entry.source_keys, state.prefused_parents)
    is_expert = _is_expert_group(entry.op, local_index, unique_dks, state.abstract_flat)
    per_slot_bytes = sum(_nbytes(state.abstract_flat[dk]) for dk in unique_dks) // (
        slot_divisor if local_index is not None else 1
    )
    return (
        not is_expert,
        -per_slot_bytes,
        local_index is None,
        tuple(tuple(map(str, k)) for k in entry.source_keys),
        -1 if local_index is None else local_index,
    )

  plan = sorted(plan, key=_sort_key)

  expert_keys: set[tuple[Any, ...]] = set()
  all_keys: list[tuple[Any, ...]] = []
  for entry in plan:
    local_index = getattr(entry, "local_index", None)
    unique_dks = _unique_disk_keys(entry.source_keys, state.prefused_parents)
    all_keys.extend(unique_dks)
    if _is_expert_group(entry.op, local_index, unique_dks, state.abstract_flat):
      expert_keys.update(unique_dks)
  state.expert_disk_keys = expert_keys
  state.non_expert_disk_keys = tuple(dict.fromkeys(dk for dk in all_keys if dk not in expert_keys))

  state.remaining_disk_reads.clear()
  distinct_groups = dict.fromkeys((entry.source_keys, entry.op, getattr(entry, "local_index", None)) for entry in plan)
  for source_keys, _, _ in distinct_groups:
    for dk in _unique_disk_keys(source_keys, state.prefused_parents):
      state.remaining_disk_reads[dk] = state.remaining_disk_reads.get(dk, 0) + 1
  return plan


def _execute_group_and_free_sources(
    execute_group: Callable[..., list[tuple[tuple[Any, ...], jax.Array]]],
    state: _StreamingState,
    group: Any,
    src_flat: Mapping[tuple[Any, ...], Any],
    tgt_flat: Mapping[tuple[Any, ...], Any],
) -> list[tuple[tuple[Any, ...], jax.Array]]:
  """Lazily restores sources for one group, executes it, frees exhausted buffers, and places outputs."""
  local_index = getattr(group, "local_index", None)
  unique_dks = _unique_disk_keys(group.source_keys, state.prefused_parents)
  group_is_expert = _is_expert_group(group.op, local_index, unique_dks, state.abstract_flat)
  stage_on_cpu = group_is_expert and local_index is not None and _can_stage_nested_experts_on_cpu()
  cpu_dev = jax.local_devices(backend="cpu")[0] if stage_on_cpu else None

  if group_is_expert:
    _restore_disk_keys(state, unique_dks, cpu_dev=cpu_dev)
  else:
    if not state.non_expert_loaded and state.non_expert_disk_keys:
      _restore_disk_keys(state, state.non_expert_disk_keys)
      state.non_expert_loaded = True
    _restore_disk_keys(state, unique_dks)

  parent = group.source_keys[0][:-1]
  is_split_prefused = group.op == "fuse_moe" and parent in state.prefused_parents
  source_path = getattr(group, "source_path", ".".join(map(str, group.source_keys[0])))
  slot_axis = state.scan_axis + 1
  group_src = dict(src_flat)
  exec_group = group
  out_arrays: list[jax.Array] = []
  temp_arrays: list[jax.Array] = []
  try:
    if stage_on_cpu:
      assert cpu_dev is not None and local_index is not None
      if is_split_prefused:
        wi_key = parent + ("wi",)
        k0, k1 = group.source_keys
        arr = state.loaded[wi_key]
        abstract_leaf = state.leaf_specs[wi_key].abstract_leaf
        with jax.default_device(cpu_dev):
          slot_cpu = _slice_cycle_slot(arr, local_index, state.scan_axis, state.cycle, source_path)
        temp_arrays.append(slot_cpu)
        half = slot_cpu.shape[-1] // 2
        tpu_sharding = _drop_slot_sharding(abstract_leaf.sharding, abstract_leaf.ndim, slot_axis, split_width=half)
        for key, lo, hi in ((k0, 0, half), (k1, half, slot_cpu.shape[-1])):
          with jax.default_device(cpu_dev):
            half_cpu = slot_cpu[..., lo:hi]
          temp_arrays.append(half_cpu)
          half_tpu = _put_ready(half_cpu, tpu_sharding)
          temp_arrays.append(half_tpu)
          _maybe_free_staged_cpu(half_cpu, cpu_dev, (half_tpu,), keep=(arr, slot_cpu, half_tpu))
          group_src[key] = half_tpu
        _maybe_free_staged_cpu(
            slot_cpu, cpu_dev, (group_src[k0], group_src[k1]), keep=(arr, group_src[k0], group_src[k1])
        )
      else:
        for key in group.source_keys:
          arr = state.loaded[key]
          abstract_leaf = state.leaf_specs[key].abstract_leaf
          with jax.default_device(cpu_dev):
            slot_cpu = _slice_cycle_slot(arr, local_index, state.scan_axis, state.cycle, source_path)
          temp_arrays.append(slot_cpu)
          tpu_sharding = _drop_slot_sharding(abstract_leaf.sharding, abstract_leaf.ndim, slot_axis)
          slot_tpu = _put_ready(slot_cpu, tpu_sharding)
          temp_arrays.append(slot_tpu)
          _maybe_free_staged_cpu(slot_cpu, cpu_dev, (slot_tpu,), keep=(arr, slot_tpu))
          group_src[key] = slot_tpu
      exec_group = dataclasses.replace(group, local_index=None)
    elif is_split_prefused:
      wi_key = parent + ("wi",)
      k0, k1 = group.source_keys
      prefused = state.loaded[wi_key]
      if local_index is not None:
        slot = _slice_cycle_slot(prefused, local_index, state.scan_axis, state.cycle, source_path)
        temp_arrays.append(slot)
        half = slot.shape[-1] // 2
        w0 = slot[..., :half]
        w1 = slot[..., half:]
        temp_arrays.extend((w0, w1))
        jax.block_until_ready([w0, w1])
        _delete_arrays(slot, keep=(prefused, w0, w1))
        exec_group = dataclasses.replace(group, local_index=None)
      else:
        half = prefused.shape[-1] // 2
        w0 = prefused[..., :half]
        w1 = prefused[..., half:]
        temp_arrays.extend((w0, w1))
        jax.block_until_ready([w0, w1])
        if state.remaining_disk_reads.get(wi_key, 1) <= 1:
          _delete_arrays(state.loaded.pop(wi_key), keep=(w0, w1))
      group_src[k0] = w0
      group_src[k1] = w1
    else:
      for key in group.source_keys:
        group_src[key] = state.loaded[key]

    outs = execute_group(exec_group, group_src, tgt_flat)
    out_arrays = [out for _, out in outs]
    jax.block_until_ready(out_arrays)
  finally:
    _delete_arrays(temp_arrays, keep=out_arrays)

  exhausted: list[jax.Array] = []
  for dk in unique_dks:
    remaining = state.remaining_disk_reads.get(dk, 1) - 1
    state.remaining_disk_reads[dk] = remaining
    if remaining <= 0:
      val = state.loaded.pop(dk, None)
      if val is not None:
        exhausted.append(val)

  # Non-identity groups drop sources before resharding outputs; identity groups wait until
  # placement finishes and keep buffers that `_place_on` may alias via equivalent sharding.
  if group.op != "identity" and exhausted:
    _delete_arrays(exhausted, keep=out_arrays)
  placed = [(tgt_key, _place_on(out, tgt_flat[tgt_key].sharding)) for tgt_key, out in outs]
  if group.op == "identity" and exhausted:
    placed_arrays = [arr for _, arr in placed]
    aliased = [
        src
        for src in exhausted
        if any(
            id(src) == id(arr)
            or (
                src.dtype == arr.dtype
                and src.shape == arr.shape
                and src.sharding.is_equivalent_to(arr.sharding, src.ndim)
            )
            for arr in placed_arrays
        )
    ]
    _delete_arrays(exhausted, keep=aliased)
  return placed


def _prefused_wi_keys_to_split(
    prefused_keys: Sequence[tuple[Any, ...]],
    src_flat: Mapping[tuple[Any, ...], jax.Array],
    tgt_flat: Mapping[tuple[Any, ...], jax.Array],
    plan_fn: Callable[..., Any],
) -> tuple[tuple[Any, ...], ...]:
  """Returns each key in `prefused_keys` whose rollout `wi` is sharded or padded on its fused axis.

  The converter interleaves `[gate | up]` per shard of the target's fused (last)
  axis and zero-pads each half per shard (`_fuse_moe_bulk`). With one shard and
  no padding that layout equals the pre-fused one, so the scanned `wi` is sliced
  as is, without an extra copy. When the target is padded, even with one shard,
  `wi` must still be split so each half is padded independently rather than
  tail-padded as `[gate | up | zeros]`.

  Args:
    prefused_keys: The checkpoint's pre-fused `wi` source keys.
    src_flat: Flattened source state.
    tgt_flat: Flattened target state.
    plan_fn: Builds an unsplit plan from `(src_flat, tgt_flat)`.

  Returns:
    The keys to split into `wi_0`/`wi_1`, or `()`.

  Raises:
    RuntimeError: If a pre-fused key is not in `src_flat` or feeds no rollout
      parameter, rather than silently copying it in the wrong layout.
  """
  if not prefused_keys:
    return ()
  missing = [key for key in prefused_keys if key not in src_flat]
  if missing:
    raise RuntimeError(
        f"Pre-fused MoE weight {'.'.join(map(str, missing[0]))} detected in the checkpoint is not in the restored "
        "scanned state."
    )
  plan = plan_fn(src_flat, tgt_flat)
  targets_by_key: dict[tuple[Any, ...], list[jax.Array]] = {key: [] for key in prefused_keys}
  for entry in plan:
    if str(entry.target_key[-1]).endswith("_scale"):
      continue
    for key in entry.source_keys:
      if key in targets_by_key:
        targets_by_key[key].append(tgt_flat[entry.target_key])
  unused = [key for key in prefused_keys if not targets_by_key[key]]
  if unused:
    raise RuntimeError(
        f"Pre-fused MoE weight {'.'.join(map(str, unused[0]))} detected in the checkpoint feeds no rollout parameter."
    )
  return tuple(
      key
      for key in prefused_keys
      if any(_get_n_shards(t, t.ndim - 1) > 1 or t.shape[-1] > src_flat[key].shape[-1] for t in targets_by_key[key])
  )


def _checkpoint_param_tree(tree: Mapping[str, Any]) -> Mapping[str, Any]:
  """Returns the model params of an Orbax metadata tree.

  Locates them as `model_creation_utils.from_pretrained` does: Linen
  `{"params": {"params": ...}}`, or NNX with an optional `"base"` root.

  Args:
    tree: The checkpoint's Orbax metadata tree.

  Returns:
    The subtree keyed like the model's NNX graph.
  """
  params = tree.get("params")
  if isinstance(params, Mapping) and "params" in params:
    return params["params"]
  return tree.get("base", tree)


_UNSTACK_LOCK = threading.Lock()


class _FlatCycleLayers(nnx.Module):
  """Holds unstacked `layer_0..layer_{n-1}` sub-layers of a scanned inhomogeneous cycle."""

  def __init__(self, stages: Sequence[tuple[Any, Any, Any]]):
    for i, (graphdef, params, state) in enumerate(stages):
      setattr(self, f"layer_{i}", nnx.merge(graphdef, params, state))


def _unstack_decoder_local_layers(model: nnx.Module) -> nnx.Module:
  """Replaces a nested `(local_layers, global_layer)` decoder block stack with flat `layer_<i>` attributes."""
  decoder = getattr(model, "decoder", None)
  layers = getattr(decoder, "layers", None)
  if layers is None or getattr(layers, "local_layers", None) is None or hasattr(decoder, "layers_remainder"):
    return model
  stages = fsdp_prefetch_inhomogeneous.sublayer_stages(layers)
  if stages is not None:
    decoder.layers = _FlatCycleLayers(stages)
  return model


@contextlib.contextmanager
def _unstacked_local_layers(enabled: bool) -> Iterator[None]:
  """Temporarily wraps `model_creation_utils.get_nnx_create_model_fn` to unstack nested cycle layers."""
  if not enabled:
    yield
    return
  with _UNSTACK_LOCK:
    orig_get_create_fn = model_creation_utils.get_nnx_create_model_fn

    def _wrapped_get_create_fn(*args: Any, **kwargs: Any) -> Callable[[], nnx.Module]:
      create_fn = orig_get_create_fn(*args, **kwargs)
      return lambda: _unstack_decoder_local_layers(create_fn())

    model_creation_utils.get_nnx_create_model_fn = _wrapped_get_create_fn
    try:
      yield
    finally:
      model_creation_utils.get_nnx_create_model_fn = orig_get_create_fn


def _nested_cycle_sublayer_count(abstract_model: nnx.Module) -> int:
  """Returns the sub-layer count of a nested `(local_layers, global_layer)` decoder stack, or 0."""
  decoder = getattr(abstract_model, "decoder", None)
  layers = getattr(decoder, "layers", None)
  if layers is None or getattr(layers, "local_layers", None) is None or hasattr(decoder, "layers_remainder"):
    return 0
  count = int(getattr(layers, "num_local", 0)) + int(getattr(layers, "num_global", 0))
  return count if count >= 2 else 0


def _uses_flat_cycle_layers(tree: Mapping[str, Any], num_sublayers: int, params_dir: str) -> bool:
  """Returns whether `tree` stores a `num_sublayers`-layer cycle as flat `decoder.layers.layer_<i>` modules.

  Checkpoints written before Qwen3-Next/Qwen3.5 adopted nested `local_layers` + `global_layer`
  blocks keep one module per cycle slot (`layer_0..layer_{num_sublayers - 1}`).

  Raises:
    ValueError: If `decoder.layers` mixes flat `layer_<i>` modules with `local_layers`/`global_layer`,
      or holds a set of `layer_<i>` modules other than `layer_0..layer_{num_sublayers - 1}`.
  """
  if num_sublayers == 0:
    return False
  decoder = tree.get("decoder")
  ckpt_layers = decoder.get("layers") if isinstance(decoder, Mapping) else None
  if not isinstance(ckpt_layers, Mapping):
    return False
  slot_keys = {k for k in ckpt_layers if isinstance(k, str) and re.fullmatch(r"layer_\d+", k)}
  if not slot_keys:
    return False

  def _slot_index(key: str) -> int:
    return int(key.split("_", 1)[1])

  nested_present = sorted({"local_layers", "global_layer"} & set(ckpt_layers))
  if nested_present:
    raise ValueError(
        f"Scanned checkpoint {params_dir} mixes nested {nested_present} and flat "
        f"{sorted(slot_keys, key=_slot_index)} under decoder/layers."
    )
  expected = {f"layer_{i}" for i in range(num_sublayers)}
  if slot_keys != expected:
    raise ValueError(
        f"Scanned checkpoint {params_dir} has flat cycle layers {sorted(slot_keys, key=_slot_index)} "
        f"under decoder/layers; expected {sorted(expected, key=_slot_index)}."
    )
  return True


def _detect_checkpoint_layout(
    probe_cfg: pyconfig.HyperParameters, params_dir: str
) -> tuple[bool, tuple[tuple[Any, ...], ...]]:
  """Detects flat-cycle layer layout and pre-fused routed MoE `wi` keys from checkpoint metadata.

  Inspects the configured scanned model's NNX graph against the checkpoint's
  Orbax tree metadata:
  - If the model nests cycle sub-layers under `decoder.layers.{local_layers, global_layer}`
    while the checkpoint stores `decoder.layers.layer_0..layer_{n-1}`, restores
    into the flat-cycle structure directly without stacking `local_layers`.
  - Looks up each `moe.RoutedMoE` module in the matching graph: `wi` means
    pre-fused `[gate | up]`, `wi_0` and `wi_1` mean unfused. Other parameters,
    such as a dense MLP `wi`, are never looked at.

  Args:
    probe_cfg: Scanned MaxText config of the model.
    params_dir: Orbax item dir of the checkpoint's parameters.

  Returns:
    `(unstack_local_layers, prefused_keys)`: whether to unstack nested cycle
    sub-layers for restore, and the `wi` source keys of every routed MoE when
    the checkpoint is pre-fused (`()` when unfused or when the model has no
    routed MoE).

  Raises:
    ValueError: If flat-cycle layers are malformed, a routed MoE has neither
      layout, MoE layouts are mixed, or `num_experts > 1` has no `RoutedMoE`.
  """
  _, abstract_model = model_creation_utils.create_nnx_abstract_model(
      probe_cfg, devices=jax.devices(), model_mode=MODEL_MODE_AUTOREGRESSIVE
  )
  num_sublayers = _nested_cycle_sublayer_count(abstract_model)
  moe_paths = [tuple(path) for path, node in nnx.iter_graph(abstract_model) if isinstance(node, moe.RoutedMoE)]
  if not moe_paths:
    del abstract_model
    if probe_cfg.num_experts > 1:
      raise ValueError(
          f"Cannot locate routed MoE weights: {probe_cfg.model_name} has num_experts={probe_cfg.num_experts} "
          "but no `RoutedMoE` module in its scanned NNX graph."
      )
    if num_sublayers == 0:
      return False, ()

  # The checkpoint is read after vLLM started JAX, so the handler may initialize it.
  tree = _checkpoint_param_tree(ocp.PyTreeCheckpointHandler().metadata(epath.Path(params_dir)).tree)
  unstack_local_layers = _uses_flat_cycle_layers(tree, num_sublayers, params_dir)
  if moe_paths:
    if unstack_local_layers:
      flat_model = nnx.eval_shape(_unstack_decoder_local_layers, abstract_model)
      moe_paths = [tuple(path) for path, node in nnx.iter_graph(flat_model) if isinstance(node, moe.RoutedMoE)]
      del flat_model
    del abstract_model
  if not moe_paths:
    return unstack_local_layers, ()

  prefused: list[tuple[Any, ...]] = []
  unfused: list[tuple[Any, ...]] = []
  for path in moe_paths:
    node = tree
    for name in path:
      node = node.get(str(name)) if isinstance(node, Mapping) else None
    names = set(node) if isinstance(node, Mapping) else set()
    if "wi" in names and not names & {"wi_0", "wi_1"}:
      prefused.append(path)
    elif {"wi_0", "wi_1"} <= names and "wi" not in names:
      unfused.append(path)
    else:
      raise ValueError(
          f"Scanned checkpoint {params_dir} has neither a pre-fused `wi` nor `wi_0`/`wi_1` under routed MoE "
          f"{'/'.join(map(str, path))}; found {sorted(names)}."
      )
  if prefused and unfused:
    raise ValueError(
        f"Scanned checkpoint {params_dir} mixes pre-fused MoE `wi` ({'/'.join(map(str, prefused[0]))}) and "
        f"unfused `wi_0`/`wi_1` ({'/'.join(map(str, unfused[0]))})."
    )
  return unstack_local_layers, tuple(path + ("wi",) for path in prefused)


def _load(
    path: str | os.PathLike[str],
    target: ScannedCheckpointTarget,
    *,
    config_argv: list[str],
    restore_overrides: Mapping[str, object],
    split_keys: Callable[..., Iterable[tuple[Any, ...]]],
    tp: int,
    fp8_moe: bool,
    fp4_moe: bool | None = None,
    unstack_local_layers: bool = False,
) -> None:
  """Restores the scanned checkpoint and converts it into `target`.

  Args:
    path: The checkpoint, for logs and errors.
    target: Initialized in-process vLLM weights to load into.
    config_argv: `pyconfig.initialize` argv naming the MaxText base config.
    restore_overrides: MaxText config overrides for the scanned restore.
    split_keys: Picks the pre-fused `wi` source keys to split; see
      `_split_prefused_wi_then_build_plan`.
    tp: The converter's `tp`.
    fp8_moe: Whether to quantize the MoE expert weights to FP8.
    fp4_moe: Whether to quantize the MoE expert weights to FP4; None derives it from the config.
    unstack_local_layers: Whether to unstack nested `(local_layers, global_layer)`
      blocks into flat `layer_<i>` modules for restore.
  """
  logging.info("Loading scanned MaxText checkpoint %s into vLLM.", path)
  scanned_cfg = pyconfig.initialize(config_argv, **restore_overrides)
  if getattr(scanned_cfg, "use_m3_model", False):
    raise ValueError(
        "load_scanned_checkpoint does not support use_m3_model: M3 renames layers on restore, "
        "which MoE layout detection and streaming restore do not apply."
    )
  with _unstacked_local_layers(unstack_local_layers):
    _, abstract_model = model_creation_utils.create_nnx_abstract_model(
        scanned_cfg,
        devices=jax.devices(),
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
    )
  mesh = abstract_model.mesh
  # pylint: disable=protected-access
  specs = model_creation_utils._logical_partition_specs(nnx.split(abstract_model)[1])
  scanned_state = nnx.state(abstract_model, nnx.Param)
  del abstract_model

  ckptr, metadata = model_creation_utils._resolve_pretrained_restore_checkpointer_and_metadata(scanned_cfg)
  # pylint: enable=protected-access
  try:
    if metadata is None or metadata.item_metadata is None:
      raise ValueError(
          f"No valid Orbax checkpoint found at '{scanned_cfg.load_parameters_path}'. "
          "Please check your load_parameters_path."
      )
    leaf_specs = _build_leaf_restore_specs(
        scanned_state,
        metadata.item_metadata.tree,
        specs,
        mesh,
        scanned_cfg.load_parameters_path,
    )
    required_gb = _cpu_staging_concurrent_gb(
        scanned_cfg,
        leaf_specs,
        metadata.item_metadata.tree,
        unstack_local_layers=unstack_local_layers,
    )
    if required_gb is not None:
      logging.info(
          "Raising checkpoint_storage_concurrent_gb from %d to %d for CPU-staged nested expert restore.",
          scanned_cfg.checkpoint_storage_concurrent_gb,
          required_gb,
      )
      restore_cfg = pyconfig.initialize(
          config_argv,
          **{**restore_overrides, "checkpoint_storage_concurrent_gb": required_gb},
      )
      prev_ckptr = ckptr
      ckptr = None
      if hasattr(prev_ckptr, "close"):
        prev_ckptr.close()
      # pylint: disable-next=protected-access
      ckptr, _ = model_creation_utils._resolve_pretrained_restore_checkpointer_and_metadata(restore_cfg)

    converter = MaxTextToMaxTextConverter(
        config=scanned_cfg,
        tp=tp,
        prefuse_moe_weights=True,
        target_dtype=None,
        fp8_moe=fp8_moe,
        # None leaves FP4 to the converter's config-derived default.
        **({} if fp4_moe is None else {"fp4_moe": fp4_moe}),
    )
    target.delete_cache()
    _delete_arrays(target.transformer_state.filter(nnx.Param))

    # TODO: Remove the `_build_plan`/`_execute_group` hook bridge once MaxText's
    # consolidated weight conversion API lands with native source freeing and
    # pre-fused `wi` re-layout support.
    stream_state = _StreamingState(
        ckptr=ckptr,
        params_dir=scanned_cfg.load_parameters_path,
        mesh=mesh,
        scan_axis=converter.scan_axis,
        cycle=converter.cycle,
        leaf_specs=leaf_specs,
    )
    # pylint: disable=protected-access
    build_plan, execute_group = converter._build_plan, converter._execute_group
    converter._build_plan = functools.partial(
        _split_prefused_wi_then_build_plan,
        build_plan,
        stream_state,
        split_keys,
    )
    converter._execute_group = functools.partial(
        _execute_group_and_free_sources,
        execute_group,
        stream_state,
    )
    try:
      converted = converter.convert(scanned_state, target_state=target.transformer_state)
    finally:
      converter._build_plan, converter._execute_group = build_plan, execute_group
      _delete_arrays(stream_state.loaded)
      stream_state.loaded.clear()
    # pylint: enable=protected-access
  finally:
    if ckptr is not None and hasattr(ckptr, "close"):
      ckptr.close()
  del scanned_state
  gc.collect()

  # `_place_on` already placed every converted weight on `target.transformer_state`'s
  # sharding. When `target` exposes `reinitialize_cache` (`VllmSampler` /
  # `InprocessVllmSampler`), update `transformer_state` in place and drop `converted`
  # before reallocating the KV cache: `update_params` runs a non-donating Pathways
  # reshard copy and reallocates the KV cache while `converted` is still live.
  reinit_cache = getattr(target, "reinitialize_cache", None)
  if callable(reinit_cache) and isinstance(target.transformer_state, nnx.State):
    while isinstance(converted, dict) and "model" in converted and "model" not in target.transformer_state:
      converted = converted["model"]
    nnx.update(target.transformer_state, converted)
    del converted
    gc.collect()
    jax.effects_barrier()
    reinit_cache()
  else:
    while isinstance(converted, dict) and "model" in converted:
      converted = converted["model"]
    target.update_params(converted)
    del converted
    gc.collect()
    jax.effects_barrier()

  freed = [
      leaf.shape
      for leaf in jax.tree_util.tree_leaves(target.transformer_state)
      if isinstance(leaf, jax.Array) and leaf.is_deleted()
  ]
  if freed:
    raise RuntimeError(f"{len(freed)} vLLM weight(s) were freed while loading {path}; first shapes: {freed[:10]}")
  logging.info("Loaded scanned MaxText checkpoint %s into vLLM.", path)


def _config_argv(base_config_path: str | os.PathLike[str] | None) -> list[str]:
  """Returns `pyconfig.initialize` argv for `base_config_path`, defaulting to `base.yml`."""
  if base_config_path is None:
    base_config_path = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
  return ["", str(base_config_path)]


def load_scanned_checkpoint(
    path: str | os.PathLike[str],
    target: ScannedCheckpointTarget,
    maxtext_config: Mapping[str, object],
    *,
    base_config_path: str | os.PathLike[str] | None = None,
) -> None:
  """Loads a scanned MaxText checkpoint into `target`'s unscanned vLLM weights.

  Detects the checkpoint's layout itself:
  - the param item dir and storage format (`resolve_scanned_checkpoint`);
  - whether a hybrid cycle is stored as flat `decoder.layers.layer_<i>` modules
    rather than nested `decoder.layers.{local_layers, global_layer}`;
  - whether routed MoE gate/up are pre-fused into one `wi`, from the
    checkpoint's tree metadata at the configured model's `RoutedMoE` paths;
  - whether a pre-fused `wi` must be split and re-laid out (per shard or with
    per-half padding), from the sharding and shape of the rollout `wi` it feeds.

  Restores the checkpoint with `scan_layers=True` in its stored layout and
  precision, streaming routed-expert weights lazily per conversion group and
  loading remaining weights in one batch, converts them with
  `MaxTextToMaxTextConverter`, and updates `target`. On single-host non-Pathways
  runs, nested `local_layers` expert tensors are staged on CPU and transferred
  one cycle slot at a time. The KV cache and `target`'s placeholder parameters
  are freed only after metadata validation, and each scanned source is freed
  once converted. A failure after validation leaves `target` without weights;
  the caller should not serve from it.

  Args:
    path: A scanned checkpoint step dir, or its param item dir.
    target: Initialized in-process vLLM weights to load into.
    maxtext_config: The rollout model's MaxText config overrides, as given to
      vLLM in `additional_config["maxtext_config"]` (`model_name`,
      `prefuse_moe_weights`, `fp8_moe`, ...). Scan, attention, checkpoint path
      and storage settings are overridden for the restore.
    base_config_path: MaxText base config; defaults to MaxText's `base.yml`.

  Raises:
    FileNotFoundError: If no Orbax checkpoint is found at `path`.
    ValueError: If the checkpoint's MoE layout can't be determined, or it is
      pre-fused while the rollout's `prefuse_moe_weights` is false.
    RuntimeError: If a weight `target` serves was freed during the load.
  """
  storage = resolve_scanned_checkpoint(path)
  config_argv = _config_argv(base_config_path)
  overrides = {
      **maxtext_config,
      "scan_layers": True,
      "attention": "dot_product",
      "model_call_mode": "",
      "skip_jax_distributed_system": True,
  }
  probe_cfg = pyconfig.initialize(config_argv, **overrides)
  if probe_cfg.use_m3_model:
    raise ValueError(
        "load_scanned_checkpoint does not support use_m3_model: M3 renames layers on restore, "
        "which MoE layout detection does not apply."
    )
  unstack_local_layers, prefused_keys = _detect_checkpoint_layout(probe_cfg, storage.params_dir)
  if prefused_keys and not probe_cfg.prefuse_moe_weights:
    raise ValueError(
        f"Scanned checkpoint {storage.params_dir} stores routed MoE gate/up pre-fused as `wi`, but the rollout "
        "has prefuse_moe_weights=False; loading a pre-fused checkpoint into an unfused rollout is not supported."
    )
  _load(
      storage.params_dir,
      target,
      config_argv=config_argv,
      restore_overrides={
          **overrides,
          "load_parameters_path": storage.params_dir,
          # Restore in the stored layout: `from_pretrained` would otherwise fuse
          # `wi_0`/`wi_1` itself, an extra copy of every MoE gate/up.
          "prefuse_moe_weights": bool(prefused_keys),
          # Restore in the stored precision; the converter quantizes.
          "fp8_moe": False,
          "moe_quant_dtype": "bf16",
          # Restore at the stored MoE width; padding here would tail-pad a
          # pre-fused `wi` (`[gate | up | zeros]`) or pad on the restore mesh,
          # whereas the converter pads `wi` and `wo` per rollout shard.
          "padded_base_moe_mlp_dim": None,
          "checkpoint_storage_use_ocdbt": storage.use_ocdbt,
          "checkpoint_storage_use_zarr3": storage.use_zarr3,
      },
      split_keys=functools.partial(_prefused_wi_keys_to_split, prefused_keys),
      # With `NamedSharding` targets the converter takes the `wi` shard count
      # from the target; otherwise `_get_n_shards` gives 1 and the converter
      # resolves `tp` from the config or environment as for `tp=1`.
      tp=1,
      fp8_moe=probe_cfg.fp8_moe,
      fp4_moe=getattr(probe_cfg, "moe_quant_dtype", "bf16") == "fp4",
      unstack_local_layers=unstack_local_layers,
  )


def load_and_convert_scanned_checkpoint(
    path: str | os.PathLike[str],
    target: ScannedCheckpointTarget,
    *,
    mesh_tp: int,
    ckpt_prefuse_moe: bool,
    fp8_moe: bool,
    maxtext_config_overrides: Mapping[str, object],
    base_config_path: str | os.PathLike[str] | None = None,
) -> None:
  """Deprecated: use `load_scanned_checkpoint`, which detects the layout itself.

  Loads a scanned MaxText checkpoint into `target`'s unscanned vLLM weights with
  a caller-provided layout. Restores the checkpoint with `scan_layers=True`,
  converts it in memory with `MaxTextToMaxTextConverter`, and passes the result
  to `target.update_params`. The KV cache and `target`'s placeholder parameters
  are freed first, and each scanned source is freed once converted, so the
  checkpoint fits next to the rollout on large MoE models. A failure leaves
  `target` without weights; the caller should not serve from it.

  Args:
    path: Orbax checkpoint directory of the scanned parameters.
    target: Initialized in-process vLLM weights to load into.
    mesh_tp: Tensor-parallel degree of the rollout.
    ckpt_prefuse_moe: Whether the checkpoint stores MoE gate/up as one `wi`.
    fp8_moe: Whether to quantize the MoE expert weights to FP8.
    maxtext_config_overrides: MaxText config of the model (`model_name`,
      checkpoint storage settings, ...). Scan, attention, and checkpoint path
      settings are overridden for the restore.
    base_config_path: MaxText base config; defaults to MaxText's `base.yml`.

  Raises:
    RuntimeError: If a weight `target` serves was freed during the load.
  """
  warnings.warn(
      "load_and_convert_scanned_checkpoint is deprecated; use load_scanned_checkpoint, which detects the "
      "checkpoint layout itself.",
      DeprecationWarning,
      stacklevel=2,
  )
  split_prefused_wi = ckpt_prefuse_moe and mesh_tp > 1
  _load(
      path,
      target,
      config_argv=_config_argv(base_config_path),
      restore_overrides={
          **maxtext_config_overrides,
          "load_parameters_path": str(path),
          "scan_layers": True,
          "prefuse_moe_weights": ckpt_prefuse_moe,
          "padded_base_moe_mlp_dim": None,
          "attention": "dot_product",
          "model_call_mode": "",
      },
      split_keys=lambda src_flat, tgt_flat, plan_fn: (
          [k for k in src_flat if "layers" in k and k[-1] == "wi"] if split_prefused_wi else []
      ),
      tp=mesh_tp,
      fp8_moe=fp8_moe,
  )
