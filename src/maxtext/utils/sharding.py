# Copyright 2025-2026 Google LLC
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

# pylint: disable=line-too-long, disable=bare-except, consider-using-generator
"""Utils that are only interesting to MaxText and sharding related."""

import collections
from collections.abc import Iterable, Mapping
import contextlib
import functools
import inspect  # for debugging only
import math
from pathlib import Path
from typing import Any

from flax import nnx
from flax.core.spmd import get_logical_axis_rules as flax_get_logical_axis_rules
from flax.core.spmd import logical_axis_rules as flax_logical_axis_rules
import jax
from jax.core import Tracer
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P, reshard
from maxtext.common.common_types import ShardMode
from maxtext.configs import pyconfig
from maxtext.utils import max_logging
from maxtext.utils import max_utils

_LOGGED_ACTIVATION_SHARDINGS = set()
_ACTIVATION_SHARDINGS_DUMP = []


def clear_input_shardings_dump():
  """Clear the input shardings dump"""
  _LOGGED_ACTIVATION_SHARDINGS.clear()
  _ACTIVATION_SHARDINGS_DUMP.clear()


def get_input_data_sharding(config, mesh, rules=None):
  """Get the input data sharding for the model"""
  raw_preset = getattr(config, "sharding_preset", "")
  raw_preset = (
      "" if raw_preset is None else str(getattr(raw_preset, "value", raw_preset)).strip().lower().replace("-", "_")
  )
  custom_rule = getattr(config, "custom_mesh_and_rule", None)
  is_default_custom_rule = custom_rule in (None, "") or getattr(custom_rule, "value", None) == ""
  if (
      (rules is None or rules == getattr(config, "logical_axis_rules", None))
      and bool(getattr(config, "use_m3_model", False))
      and raw_preset not in ("", "default", "default_sharding")
      and is_default_custom_rule
      and not bool(getattr(config, "override_logical_axis_rules", False))
      and tuple(getattr(config, "input_data_sharding_logical_axes", ()))
      == ("activation_embed_and_logits_batch", "activation_norm_length")
  ):
    from maxtext.m3.core import sharding as m3_sharding  # pylint: disable=import-outside-toplevel

    strategy = m3_sharding.sharding_from_config(config)
    spec = m3_sharding.project_spec_to_mesh(
        strategy("input_tokens", ("batch", "norm_length"), m3_sharding.TensorType.ACTIVATION),
        mesh,
    )
    if getattr(config, "enable_diloco", False):
      spec = P("diloco", *spec)
    return NamedSharding(mesh, remove_size_one_mesh_axis(spec, mesh))
  if rules is None:
    rules = config.logical_axis_rules
  if config.enable_diloco:
    data_sharding = create_sharding(mesh, ["diloco"] + config.input_data_sharding_logical_axes, rules=rules)
  else:
    data_sharding = create_sharding(mesh, config.input_data_sharding_logical_axes, rules=rules)
  return data_sharding


def get_tunix_data_sharding_axis(config, mesh) -> tuple | None:
  """Returns the input data sharding spec in the form of Tunix's `TrainingConfig.data_sharding_axis`.

  Tunix re-shards fully addressable batches to `data_sharding_axis`, so it has to match the sharding the MaxText
  data loader already applied. Returns None when that sharding cannot be resolved from `config` and `mesh`; callers
  then keep their previous value.
  """
  if (
      mesh is not None
      and isinstance(getattr(mesh, "shape", None), Mapping)
      and isinstance(getattr(config, "input_data_sharding_logical_axes", None), (list, tuple))
  ):
    return tuple(get_input_data_sharding(config, mesh).spec)
  return None


def is_ds41_multimodal(config) -> bool:
  """Returns True when DeepSeek-V4.1 multimodal image batch handling applies."""
  if not bool(getattr(config, "use_multimodal", False)):
    return False
  vis_block = getattr(config, "vision_encoder_block", None)
  return getattr(vis_block, "value", vis_block) == "deepseek41"


def _ds41_leading_batch_sharding(batch_sharding, trailing_ndim: int, enable_diloco: bool):
  """Returns a NamedSharding preserving only leading batch axes plus `trailing_ndim` replicated axes."""
  if batch_sharding is None or not hasattr(batch_sharding, "mesh") or not hasattr(batch_sharding, "spec"):
    return batch_sharding
  spec = batch_sharding.spec
  if len(spec) == 0:
    leading_spec = ()
  elif enable_diloco:
    batch_axis = spec[1] if len(spec) >= 2 else None
    leading_spec = (spec[0], batch_axis) + (None,) * trailing_ndim
  else:
    leading_spec = (spec[0],) + (None,) * trailing_ndim
  return NamedSharding(batch_sharding.mesh, P(*leading_spec))


def get_ds41_image_sharding(batch_sharding, enable_diloco: bool):
  """Returns an explicit NamedSharding for DeepSeek-V4.1 multimodal images.

  Shards only along leading batch axes so `num_images < context_parallelism`
  never partitions axis 1 of `images`.
  """
  return _ds41_leading_batch_sharding(batch_sharding, trailing_ndim=3, enable_diloco=enable_diloco)


def get_ds41_image_mask_sharding(batch_sharding, enable_diloco: bool):
  """Returns leading-batch NamedSharding for DeepSeek-V4.1 `[B, N]` (or DiLoCo `[R, B//R, N]`) `image_masks`."""
  return _ds41_leading_batch_sharding(batch_sharding, trailing_ndim=1, enable_diloco=enable_diloco)


def get_ds41_image_grid_sharding(batch_sharding, enable_diloco: bool):
  """Returns leading-batch NamedSharding for DeepSeek-V4.1 `[B, N, 2]` (or DiLoCo `[R, B//R, N, 2]`) `image_grids`."""
  return _ds41_leading_batch_sharding(batch_sharding, trailing_ndim=2, enable_diloco=enable_diloco)


def get_input_batch_sharding(config, data_sharding, batch_keys=None):
  """Returns per-key batch shardings for DS4.1 multimodal batches, or `data_sharding` unchanged."""
  if isinstance(data_sharding, dict):
    return {k: data_sharding[k] for k in batch_keys} if batch_keys is not None else data_sharding
  if not is_ds41_multimodal(config) or not hasattr(data_sharding, "mesh") or not hasattr(data_sharding, "spec"):
    return data_sharding
  if batch_keys is None:
    keys = [
        "inputs",
        "inputs_position",
        "inputs_segmentation",
        "targets",
        "targets_position",
        "targets_segmentation",
    ]
    if getattr(config, "training_objective", "causal_lm") == "block_diffusion":
      keys.extend(["corruption_mask", "targets_loss_mask"])
    if getattr(config, "video_max_grid_t", None) is None:
      keys.append("images")
      if getattr(config, "dataset_type", "synthetic") in ("grain", "hf") or bool(
          getattr(config, "ds41_dynamic_vision_grid", False)
      ):
        keys.extend(["image_masks", "image_grids"])
    else:
      keys.extend(["images", "image_masks", "video_grid_thw"])
    if bool(getattr(config, "use_audio", False)):
      keys.append("audios")
  else:
    keys = list(batch_keys)
    if "images" not in keys and "image_masks" not in keys and "image_grids" not in keys:
      return data_sharding
  enable_diloco = bool(getattr(config, "enable_diloco", False))
  img_shd = get_ds41_image_sharding(data_sharding, enable_diloco)
  img_mask_shd = get_ds41_image_mask_sharding(data_sharding, enable_diloco)
  img_grid_shd = get_ds41_image_grid_sharding(data_sharding, enable_diloco)
  return {
      k: (
          img_shd
          if k == "images"
          else img_mask_shd
          if k == "image_masks"
          else img_grid_shd
          if k == "image_grids"
          else data_sharding
      )
      for k in keys
  }


def get_batch_sharding_for_batch(config, data_sharding, batch):
  """Returns per-key batch shardings when `batch` is a dict, or `data_sharding` unchanged."""
  if not isinstance(batch, dict):
    return data_sharding
  return get_input_batch_sharding(config, data_sharding, batch_keys=batch.keys())


def _reshard_leaves(leaves):
  return leaves


@functools.lru_cache(maxsize=16)
def _on_device_reshard_fn(shardings):
  """Returns a jitted identity over a tuple of arrays whose outputs have `shardings`, one per array.

  No donation: `DataLoader.last_batch` (reused with `reuse_example_batch`) and
  `RampUpDataLoader.batch_buffer` keep the input batch alive.
  """
  return jax.jit(_reshard_leaves, out_shardings=shardings)


def _reshards_through_host(x, sharding) -> bool:
  """Whether `jax.device_put(x, sharding)` may copy `x` through host memory.

  On one host, `jax.device_put` builds the shards of the new sharding from the
  existing ones only when each new shard equals an old shard. Otherwise it copies
  the whole array to host memory (`jax.Array._value`) and back to the devices.
  This happens when an array sharded over several devices moves to a sharding on
  the same mesh devices whose shards differ, e.g. a batch split over
  ('fsdp', 'context') on dim 0 moving to P('fsdp', 'context') (context
  parallelism), or over ('fsdp', 'tensor') moving to P('fsdp') (tensor
  parallelism). Returns True for every such change of shards on the same device
  order, which also covers a few cases (e.g. a pure permutation of shards) that
  `jax.device_put` copies device to device.

  Arrays that are not fully addressable (several JAX processes) return False:
  `jax.device_put` already reshards them on device. With one controller
  (Pathways) every array is fully addressable, so multi-host arrays return True,
  as in `reshard_train_state`.
  """
  if isinstance(x, Tracer) or not isinstance(x, jax.Array):
    return False
  if not isinstance(sharding, NamedSharding) or not isinstance(x.sharding, NamedSharding):
    return False
  if not isinstance(sharding.mesh, jax.sharding.Mesh) or len(sharding.spec) > x.ndim:
    return False  # Let `jax.device_put` report invalid targets.
  if not x.is_fully_addressable or x.sharding.num_devices < 2:
    return False
  if x.sharding.memory_kind != sharding.memory_kind:
    return False
  if x.sharding.mesh != sharding.mesh and tuple(x.sharding.mesh.devices.flat) != tuple(sharding.mesh.devices.flat):
    return False  # Another device order or device set: not this path.
  return not x.sharding.is_equivalent_to(sharding, x.ndim)


def _leaf_shardings(batch, sharding) -> list:
  """Returns the target sharding of each leaf of `batch`, in `jax.tree.leaves(batch)` order.

  `sharding` is one target for every leaf, or a PyTree of targets whose
  structure is a prefix of `batch` (e.g. one per batch key), as `jax.device_put`
  accepts. A target applies to every leaf below its position. As in
  `jax.device_put`, a target can be None, which leaves a device array where it is.
  """
  targets = []
  try:
    jax.tree.map(
        lambda target, subtree: targets.extend([target] * len(jax.tree.leaves(subtree))),
        sharding,
        batch,
        is_leaf=lambda target: target is None,  # None is a target here, not an empty subtree.
    )
  except ValueError as e:
    raise ValueError("`sharding` must be one sharding or a PyTree of shardings that is a prefix of `batch`.") from e
  return targets


def device_put_batch(batch: Any, sharding: Any) -> Any:
  """Places every leaf of `batch` with its sharding, resharding device arrays on device.

  Returns the same values and shardings as `jax.device_put(batch, sharding)`.
  Leaves for which `_reshards_through_host` holds go through one jitted identity
  call instead, which moves the data between devices (one all-to-all for
  context parallelism). If no leaf needs that, this is exactly
  `jax.device_put(batch, sharding)`: host arrays are transferred as before, and
  a leaf that already has the target shards is not copied.

  Args:
    batch: PyTree of NumPy arrays or `jax.Array`s.
    sharding: One `jax.sharding.Sharding` for every leaf, or a PyTree of
      shardings whose structure is a prefix of `batch` (e.g. one per batch key).

  Returns:
    PyTree with the structure of `batch` whose leaves have their sharding.
  """
  leaves, treedef = jax.tree.flatten(batch)
  targets = _leaf_shardings(batch, sharding)
  on_device = [_reshards_through_host(x, target) for x, target in zip(leaves, targets, strict=True)]
  if not any(on_device):
    return jax.device_put(batch, sharding)
  placements = list(zip(leaves, targets, on_device, strict=True))
  to_reshard = tuple(x for x, _, m in placements if m)
  reshard_targets = tuple(target for _, target, m in placements if m)
  # Under jax.disable_jit(), a jitted function runs as plain Python and ignores
  # out_shardings. Run compiled, matching jax.device_put (dispatch.apply_primitive).
  with jax.disable_jit(False):
    resharded = iter(_on_device_reshard_fn(reshard_targets)(to_reshard))
  rest = [x for x, _, m in placements if not m]
  rest_targets = [target for _, target, m in placements if not m]
  put = iter(jax.device_put(rest, rest_targets) if rest else [])
  out = [next(resharded) if m else next(put) for m in on_device]
  return jax.tree.unflatten(treedef, out)


def get_logical_axis_rules():
  """Get the logical axis rules for the flax model"""
  return flax_get_logical_axis_rules()


class _UnassignedAxis:
  """Marks a logical dimension that no rule has mapped to a mesh axis yet."""

  def __repr__(self):
    return "UnassignedAxis"

  def __bool__(self):
    return False


_UNASSIGNED_AXIS = _UnassignedAxis()


def _mesh_axes_free(new_assignment, existing_assignments):
  """True if none of the mesh axes in `new_assignment` is used in `existing_assignments`."""
  new = set(jax.tree_util.tree_leaves(new_assignment))
  existing = set(jax.tree_util.tree_leaves(existing_assignments))
  new.discard(P.UNCONSTRAINED)
  new.discard(None)
  return not existing.intersection(new)


def logical_to_spec(logical_names, rules=None):
  """Maps logical dimension names to a PartitionSpec using the logical axis rules.

  Rules are (logical name, mesh axes) pairs in priority order. A dimension takes
  the first matching rule whose mesh axes no other dimension uses yet;
  dimensions no rule assigns are left unsharded. Without `rules`, uses the ones
  set by `logical_axis_rules`. Same behavior as Flax's
  `flax.linen.logical_to_mesh_axes`.
  """
  if logical_names is None:
    return None
  if rules is None:
    rules = get_logical_axis_rules()
  counts = collections.Counter(logical_names)
  # None and special values like PartitionSpec.UNCONSTRAINED may repeat.
  dups = tuple(k for k, v in counts.items() if v > 1 and isinstance(k, str))
  if dups:
    raise ValueError(f"Unsupported: Dimensions {dups} occur more than once in array names.")
  if not isinstance(rules, (tuple, list)):
    raise ValueError("Unknown axis rule specification type.")
  result = [(_UNASSIGNED_AXIS if isinstance(name, str) else name) for name in logical_names]
  for rule_logical_name, rule_mesh_axes in rules:
    if rule_logical_name in logical_names:
      pos = logical_names.index(rule_logical_name)
      if _mesh_axes_free(rule_mesh_axes, result) and result[pos] is _UNASSIGNED_AXIS:
        result[pos] = rule_mesh_axes
  return P(*(None if x is _UNASSIGNED_AXIS else x for x in result))


def with_logical_constraint(x, logical_axes):
  """Constrains `x` to `logical_axes` when a global mesh is set; otherwise returns `x`.

  Port of `flax.linen.with_logical_constraint` for one array and the rules set by
  `logical_axis_rules`. Like the Flax call it only applies under a global mesh
  (`jax.set_mesh`); MaxEngine enters its mesh with `with mesh:`, so there it does
  nothing. Use `maybe_shard_with_logical` for a constraint that always applies.
  """
  rules = get_logical_axis_rules()
  if not rules or logical_axes is None or jax.sharding.get_abstract_mesh().empty:
    return x
  return constrain_or_reshard(x, logical_to_spec(logical_axes, rules))


def _get_sharding_desc(inputs, extra_stack_level):
  """Get the inputs sharding description using inspect module"""
  frame = inspect.currentframe()
  # Traverse back extra_stack_level times:
  for _ in range(1 + extra_stack_level):
    if frame is not None:
      frame = frame.f_back
  if frame is not None:
    callers_local_vars = frame.f_locals.items()

    x = [var_name for var_name, var_val in callers_local_vars if var_val is inputs]
    if len(x) > 0:
      caller_path_full = inspect.stack()[1 + extra_stack_level].filename
      # Use pathlib.Path to easily extract just the filename from the full path.
      caller_filename = Path(caller_path_full).name
      return f"{caller_filename[:-3]}/{x[0]}"
  return "Unknown"


def maybe_shard_with_name(
    inputs,
    named_sharding,
    shard_mode,
    debug_sharding=False,
    extra_stack_level=0,
    sharding_desc="",
    logical_axes=None,
):
  """
  In auto shardmode, this function hints inputs follow given named_sharding.
  In explicit shardmode, this function enforces inputs following named_sharding.
  sharding_desc is description of inputs of upper layer(s) of caller (with the form of <filename>/<variable>).
   It is used as key in log/dump files when debug_sharding==true
  """
  if inputs is None:
    return None
  if hasattr(inputs, "ndim"):
    named_sharding = truncate_out_sharding(named_sharding, inputs.ndim)
  if (
      isinstance(named_sharding, NamedSharding)
      and hasattr(inputs, "shape")
      and getattr(named_sharding, "mesh", None) is not None
      and (isinstance(inputs, nnx.Variable) or hasattr(inputs, "value"))
  ):
    adj_spec = adjust_pspec_for_indivisible_shapes(named_sharding.spec, inputs.shape, named_sharding.mesh)
    if adj_spec != named_sharding.spec:
      named_sharding = NamedSharding(named_sharding.mesh, adj_spec)
  if (
      debug_sharding and isinstance(inputs, Tracer) and isinstance(named_sharding, NamedSharding)
  ):  # only print pspec for JitTracer
    if not sharding_desc:
      sharding_desc = _get_sharding_desc(inputs, extra_stack_level + 1)

    if not logical_axes:
      logical_axes = "Unknown"
    elif isinstance(logical_axes, list):
      logical_axes = tuple(logical_axes)

    pspec = remove_size_one_mesh_axis(getattr(named_sharding, "spec"), getattr(named_sharding, "mesh"))
    log_key = (
        sharding_desc,
        str(jax.typeof(inputs)),
        tuple(pspec),
        extra_stack_level,
    )
    if log_key not in _LOGGED_ACTIVATION_SHARDINGS:
      max_logging.info(
          f"{sharding_desc} Logical: {log_key[1]:.<60} {logical_axes}.",
          stacklevel=3 + extra_stack_level,
      )
      max_logging.info(
          f"{sharding_desc} Physical: {log_key[1]:.<60} {log_key[2]}.",
          stacklevel=3 + extra_stack_level,
      )
      _LOGGED_ACTIVATION_SHARDINGS.add(log_key)

      _ACTIVATION_SHARDINGS_DUMP.append(
          {
              f"{sharding_desc}: {log_key[1]}": {
                  "logic_axes": f"{logical_axes}",
                  "PartitionSpec": f"P{log_key[2]}",
              }
          }
      )
  if shard_mode == ShardMode.EXPLICIT:
    return reshard(inputs, named_sharding)
  else:
    return jax.lax.with_sharding_constraint(inputs, named_sharding)


def maybe_shard_with_pspec(
    inputs,
    pspec: jax.sharding.PartitionSpec | None,
    mesh,
    shard_mode,
    debug_sharding=False,
    extra_stack_level=0,
    logical_axes=None,
):
  """Apply a physical sharding constraint while preserving logical-axis debug metadata."""
  if pspec is None:
    return None
  sharding = NamedSharding(mesh, pspec)
  return maybe_shard_with_name(
      inputs,
      sharding,
      shard_mode=shard_mode,
      debug_sharding=debug_sharding,
      extra_stack_level=extra_stack_level + 1,
      logical_axes=logical_axes,
  )


def maybe_shard_with_logical(
    inputs,
    logical_axes,
    mesh,
    shard_mode,
    rules=None,
    debug_sharding=False,
    extra_stack_level=0,
    sharding_desc="",
):
  """
  A wrapper of maybe_shard_with_name when logical axes are inputs
  sharding_desc is description of inputs of upper layer(s) of caller (with the form of <filename>/<variable>).
   It is used as key in log/dump files when debug_sharding==true
  """
  if inputs is None:
    return None

  if debug_sharding and not sharding_desc:
    sharding_desc = _get_sharding_desc(inputs, extra_stack_level + 1)

  named_sharding = create_sharding(mesh, logical_axes, rules=rules)

  return maybe_shard_with_name(
      inputs,
      named_sharding,
      shard_mode,
      debug_sharding=debug_sharding,
      extra_stack_level=extra_stack_level + 1,
      sharding_desc=sharding_desc,
      logical_axes=logical_axes,
  )


def remove_size_one_mesh_axis(spec, mesh):
  """
  Removes mesh axes from a PartitionSpec (P) where the axis size is 1.

  This is a common optimization to simplify sharding by excluding redundant axes.
  Function originally from jax._src.core:
  https://github.com/jax-ml/jax/blob/main/jax/_src/core.py
  """
  if spec is None:
    return None
  new_spec = []  # type: ignore
  for s in spec.partitions:  # a spec carrying reduced/unreduced axes refuses iteration
    if s is None or s == P.UNCONSTRAINED:
      new_spec.append(s)  # type: ignore
    elif isinstance(s, tuple):
      new_spec.append(tuple(i for i in s if mesh.shape.get(i, 1) != 1))
    else:
      new_spec.append(None if mesh.shape.get(s, 1) == 1 else s)  # type: ignore
  return P(*new_spec, unreduced=spec.unreduced, reduced=spec.reduced)


def mesh_axes_for_dim(axis_names):
  """Returns the mesh axes attached to one tensor dimension."""
  if axis_names is None:
    return ()
  if isinstance(axis_names, str):
    return (axis_names,)
  return tuple(axis for axis in axis_names if axis is not None)


def batch_mesh_axes(mesh, rules=None):
  """Returns the mesh axes of size > 1 that the activation batch dimension is sharded over."""
  spec = logical_to_mesh_axes(("activation_batch",), mesh, rules=rules)
  # A rule that resolves to a rank-0 spec leaves no dimension to read, so there is nothing the
  # batch is sharded over.
  if spec is None or not spec.partitions:
    return frozenset()
  return frozenset(axis for axis in mesh_axes_for_dim(spec.partitions[0]) if mesh.shape.get(axis, 1) > 1)


def mesh_axes_size(mesh, axes, *, label):
  """Returns the product of mesh sizes for a set of axes."""
  size = 1
  for axis in axes:
    if axis not in mesh.shape:
      raise ValueError(f"{label} requires mesh axis {axis!r} to exist.")
    size *= mesh.shape[axis]
  return size


def partition_size(
    partition: str | tuple[str, ...] | None,
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
) -> int:
  """Returns the total mesh-axis size used to shard a single tensor axis."""
  size = 1
  for axis in mesh_axes_for_dim(partition):
    size *= mesh.shape[axis]
  return size


def _mesh_is_explicit(mesh) -> bool:
  axis_types = getattr(mesh, "axis_types", ())
  return bool(axis_types) and all(t == jax.sharding.AxisType.Explicit for t in axis_types)


def _sharding_uses_explicit_axes(out_sharding, mesh=None) -> bool:
  """Returns whether applying `out_sharding` must use `reshard` instead of `with_sharding_constraint`."""
  amb = jax.sharding.get_abstract_mesh()
  if amb is not None and not amb.empty and _mesh_is_explicit(amb):
    return True
  if mesh is not None and _mesh_is_explicit(mesh):
    return True
  for leaf in jax.tree.leaves(out_sharding):
    if isinstance(leaf, NamedSharding) and _mesh_is_explicit(leaf.mesh):
      return True
  return False


def constrain_or_reshard(x, out_sharding, mesh=None):
  """Applies `out_sharding` via `reshard` on `Explicit` meshes and `with_sharding_constraint` otherwise."""
  if _sharding_uses_explicit_axes(out_sharding, mesh=mesh):
    amb = jax.sharding.get_abstract_mesh()
    if isinstance(out_sharding, jax.sharding.PartitionSpec) and (amb is None or amb.empty) and mesh is not None:
      out_sharding = NamedSharding(mesh, out_sharding)
    return reshard(x, out_sharding)
  return jax.lax.with_sharding_constraint(x, out_sharding)


def with_axis_on_dim(axis_names, axis, dim):
  """Returns sharding axis names with one dimension replaced."""
  if axis_names is None:
    return None
  if dim >= len(axis_names):
    raise ValueError(f"Dimension {dim} is out of range for sharding axis names {axis_names}.")
  axes = list(axis_names)
  axes[dim] = axis
  if isinstance(axis_names, P):
    return P(*axes, unreduced=axis_names.unreduced, reduced=axis_names.reduced)
  if isinstance(axis_names, tuple):
    return tuple(axes)
  return axes


# `nnx.Variable` metadata key: when true, `get_nnx_var_named_sharding_with_scan_axis` drops the mesh axes that do not
# divide the variable's shape (`adjust_pspec_for_indivisible_shapes`) instead of failing with an `IndivisibleError`.
DROP_INDIVISIBLE_SHARDING_AXES = "drop_indivisible_sharding_axes"


def adjust_pspec_for_indivisible_shapes(spec: P, shape: tuple[int, ...], mesh) -> P:
  """Removes physical mesh axes from spec where array dimension is not divisible by the mesh axis size."""
  if spec is None or mesh is None or not shape:
    return spec
  new_spec = []
  for i, s in enumerate(spec.partitions):  # a tagged spec refuses iteration
    if i >= len(shape) or s is None or s == P.UNCONSTRAINED:
      new_spec.append(s)
    else:
      dim_len = shape[i]
      if isinstance(s, tuple):
        valid_axes = []
        cum_product = 1
        for axis_name in s:
          axis_size = mesh.shape.get(axis_name, 1) if hasattr(mesh, "shape") else 1
          if dim_len % (cum_product * axis_size) == 0:
            valid_axes.append(axis_name)
            cum_product *= axis_size
        new_spec.append(tuple(valid_axes) if valid_axes else None)
      else:
        axis_size = mesh.shape.get(s, 1) if hasattr(mesh, "shape") else 1
        if dim_len % axis_size == 0:
          new_spec.append(s)
        else:
          new_spec.append(None)
  return P(*new_spec, unreduced=spec.unreduced, reduced=spec.reduced)


def get_nnx_var_named_sharding_with_scan_axis(v: nnx.Variable, mesh) -> nnx.Variable:
  """Compute NamedSharding for an NNX variable, correctly handling the scan axis."""
  val = v.get_value()
  if not hasattr(val, "shape"):
    # `val` is either truly leafless (e.g. optax MaskedNode) or a composite
    # pytree of tensors (e.g. Qwix QArray or AQT QTensor).
    if jax.tree_util.tree_leaves(val):
      first_leaf = jax.tree_util.tree_leaves(val)[0]
      if hasattr(first_leaf, "shape"):
        leaf_var = get_nnx_var_named_sharding_with_scan_axis(v.replace(value=first_leaf), mesh)
        leaf_sharding = leaf_var.get_value()
        if not isinstance(leaf_sharding, NamedSharding):
          leaf_sharding = NamedSharding(mesh, P())
        return v.replace(jax.tree.map(lambda _: leaf_sharding, val))
      replicated = NamedSharding(mesh, P())
      return v.replace(jax.tree.map(lambda _: replicated, val))
    return v
  metadata = v.get_metadata()
  out_sharding = metadata.get("out_sharding") or metadata.get("sharding_names") or metadata.get("sharding")
  if not out_sharding:
    pspec = P()
  elif isinstance(out_sharding, jax.sharding.NamedSharding):
    return v.replace(out_sharding)
  elif isinstance(out_sharding, jax.sharding.PartitionSpec):
    pspec = out_sharding
  else:
    out_sharding = [out_sharding] if isinstance(out_sharding, str) else list(out_sharding)
    # Insert the scan axis for parameters created by _create_scanned_layers.
    if "param_scan_axis" in metadata and nnx.PARTITION_NAME in metadata:
      partition_name = metadata[nnx.PARTITION_NAME]
      scan_axis = metadata.get("param_scan_axis", 0)
      if partition_name not in out_sharding:
        out_sharding.insert(scan_axis, partition_name)
    elif len(val.shape) > len(out_sharding):
      diff = len(val.shape) - len(out_sharding)
      out_sharding = list(out_sharding) + [None] * diff
    out_sharding = tuple(out_sharding)
    # Convert logical axis names to physical mesh axes using current context rules.
    context_rules = get_logical_axis_rules()
    local_rules = metadata.get("sharding_rules", ())
    if context_rules or local_rules:
      local_rules_list = list(local_rules) if local_rules is not None else []
      context_rules_list = list(context_rules) if context_rules is not None else []
      rules = local_rules_list + context_rules_list
      pspec = logical_to_mesh_axes(out_sharding, mesh, rules=rules)
    else:
      pspec = P(*out_sharding)
      if mesh is not None:
        pspec = remove_size_one_mesh_axis(pspec, mesh)
    if pspec is not None and nnx.PARTITION_NAME not in metadata:
      orig_sharding = metadata.get("out_sharding") or metadata.get("sharding_names") or metadata.get("sharding")
      if isinstance(orig_sharding, str):
        orig_len = 1
      elif isinstance(orig_sharding, (list, tuple)):
        orig_len = len(orig_sharding)
      else:
        orig_len = 0
      if 0 < orig_len < len(pspec):
        pspec = P(*pspec[:orig_len])

  if metadata.get(DROP_INDIVISIBLE_SHARDING_AXES) and pspec is not None and mesh is not None:
    adjusted_pspec = adjust_pspec_for_indivisible_shapes(pspec, tuple(val.shape), mesh)
    if adjusted_pspec != pspec:
      max_logging.log(
          f"Sharding {pspec} does not divide a variable of shape {tuple(val.shape)} on mesh {dict(mesh.shape)}; using"
          f" {adjusted_pspec} instead."
      )
      pspec = adjusted_pspec

  # pyrefly: ignore[bad-argument-type]
  return v.replace(NamedSharding(mesh, pspec))


def nnx_construct_named_sharding(abs_var_state: nnx.State, mesh) -> nnx.State:
  """Compute NamedSharding for each NNX variable, correctly handling the scan (stacked layers) axis.

  Unlike flax.nnx.spmd.get_var_pspec (used inside nnx.get_abstract_model), this
  function also
  inserts the partition_name axis at the correct scan_axis position for
  parameters created by
  _create_scanned_layers. Without this, scanned parameters get a 2D partition
  spec applied to a
  3D tensor, placing sharding on the stacked-layers dimension instead of the
  embedding dimension.

  Args:
    abs_var_state: NNX abstract variable state from
      nnx.split(nnx.eval_shape(...)).
    mesh: JAX physical mesh.

  Returns:
    Same tree structure as abs_var_state with leaf values replaced with
    NamedSharding.
    Note that it preserves the original nnx.Variable / Param wrapper nodes to
    maintain
    type structure matching abs_var_state (necessary for multi-tree maps). Use
    maxtext_utils_nnx.nnx_extract_named_sharding to retrieve clean raw
    NamedShardings.
  """
  return jax.tree.map(
      lambda x: get_nnx_var_named_sharding_with_scan_axis(x, mesh),
      abs_var_state,
      is_leaf=lambda x: isinstance(x, nnx.Variable),
  )


def apply_m3_default_named_sharding(
    abs_var_state: Any,
    named_sharding_state: Any,
    mesh: Any,
) -> Any:
  """Assigns 1D NamedSharding across fsdp/fsdp_transpose for unpartitioned M3 variables.

  Falls back to the largest non-data/non-stage mesh axis when
  fsdp/fsdp_transpose are absent.
  """
  shard_axes = tuple(
      a for a in ("fsdp", "fsdp_transpose", "context", "expert") if a in mesh.axis_names and int(mesh.shape[a]) > 1
  )
  if not shard_axes:
    fallback_axes = [
        (a, int(mesh.shape[a])) for a in mesh.axis_names if a not in ("data", "stage") and int(mesh.shape[a]) > 1
    ]
    if not fallback_axes:
      max_logging.log(
          "WARNING: M3 default sharding found no fsdp/fsdp_transpose or"
          " non-data axis with size > 1; keeping weights replicated."
      )
      return named_sharding_state
    shard_axes = (max(fallback_axes, key=lambda x: x[1])[0],)
  axis_size = math.prod(int(mesh.shape[a]) for a in shard_axes)
  spec_axis = shard_axes[0] if len(shard_axes) == 1 else shard_axes

  def _shard_leaf(path, a_var, s_var):
    # A rank-1 leaf whose model resolved its own `out_sharding` (an m3 norm scale's `P(None)`)
    # is replicated on purpose; leave it. Larger leaves with an all-`None` spec still get the
    # fallback: `Glm5Sharding` with tensor parallelism off resolves some of its kernels to
    # all-`None` and relies on it for FSDP. Sharded specs are kept by `is_unsharded` below.
    path_strs = tuple(str(getattr(k, "key", getattr(k, "attr", k))) for k in path)
    metadata = a_var.get_metadata() if hasattr(a_var, "get_metadata") else {}
    scan_axis = metadata.get("param_scan_axis")
    out_sharding = metadata.get("out_sharding")
    rank = len(getattr(a_var.get_value() if hasattr(a_var, "get_value") else a_var, "shape", ()))
    # Detect stacked 1D norms (via param_scan_axis, scanned cycles/super_block paths, or
    # axis-0 vmap stacks whose 1D out_sharding metadata is paired with a rank-2 param)
    # before checking unstacked_rank == 1 so they stay replicated without changing the
    # FSDP sharding-dimension heuristic for higher-rank tensors below.
    has_leading_scan_for_1d = scan_axis is not None or (
        rank == 2
        and (
            "cycles" in path_strs
            or "super_block" in path_strs
            or (isinstance(out_sharding, jax.sharding.PartitionSpec) and len(out_sharding) == 1)
        )
    )
    unstacked_rank = rank - (1 if has_leading_scan_for_1d and rank >= 1 else 0)
    if isinstance(out_sharding, jax.sharding.PartitionSpec) and unstacked_rank == 1:
      return s_var
    cur_sharding = s_var.get_value() if hasattr(s_var, "get_value") else s_var
    is_unsharded = (
        not hasattr(cur_sharding, "spec")
        or cur_sharding.spec == jax.sharding.PartitionSpec()
        or all(s is None for s in cur_sharding.spec)
    )
    if not is_unsharded:
      return s_var
    inner_a = a_var.get_value() if hasattr(a_var, "get_value") else a_var
    if not hasattr(inner_a, "shape"):
      return s_var
    shape = inner_a.shape
    # Scanned `decoder.cycles.*` / `super_block.*` and axis-0 `vmap` stacks that prepend a leading `None`
    # (`P(None, None)` on stacked 1D norms) carry a leading layer axis at `d = 0`; never shard it.
    # (`ScannedLayers` under `decoder.layers.*` records `param_scan_axis` directly in metadata.)
    if scan_axis is None and (
        "cycles" in path_strs
        or "super_block" in path_strs
        or (
            hasattr(cur_sharding, "spec")
            and isinstance(cur_sharding.spec, jax.sharding.PartitionSpec)
            and len(cur_sharding.spec) == len(shape)
            and len(shape) >= 2
            and cur_sharding.spec[0] is None
        )
    ):
      scan_axis = 0
    for d, dim_size in enumerate(shape):
      if d == scan_axis:
        continue
      if dim_size % axis_size == 0:
        new_spec = jax.sharding.PartitionSpec(*(spec_axis if i == d else None for i in range(len(shape))))
        new_sharding = jax.sharding.NamedSharding(mesh, new_spec)
        return s_var.replace(new_sharding) if hasattr(s_var, "replace") else new_sharding
    return s_var

  return jax.tree_util.tree_map_with_path(
      _shard_leaf,
      abs_var_state,
      named_sharding_state,
      is_leaf=lambda n: isinstance(n, nnx.Variable),
  )


class CompoundLogicalAxis(tuple):
  """Logical name of one dimension sharded over several logical axes, e.g. CompoundLogicalAxis(("exp", "embed_moe")).

  The dimension is sharded over the concatenation of the mesh axes each name resolves to. Only this type is resolved
  this way: a plain tuple entry keeps Flax's meaning (already-physical mesh axes, passed through unchanged).
  """


# NNX walks every tuple as a pytree node, so JAX must flatten this subclass too (it treats unregistered ones as leaves).
jax.tree_util.register_pytree_node(
    CompoundLogicalAxis,
    lambda x: (tuple(x), None),
    lambda _, children: CompoundLogicalAxis(children),
)


def logical_to_mesh_axes(logical_names, mesh, rules=None):
  """Remove size one mesh axes given logical names."""
  if logical_names is None or not any(isinstance(name, CompoundLogicalAxis) for name in logical_names):
    return remove_size_one_mesh_axis(logical_to_spec(logical_names, rules=rules), mesh)
  groups = [tuple(name) if isinstance(name, CompoundLogicalAxis) else (name,) for name in logical_names]
  # Resolve all names in one call so a mesh axis is still used by at most one logical name.
  flat_spec = list(logical_to_spec(tuple(n for group in groups for n in group), rules=rules))
  grouped = []
  for group in groups:
    resolved, flat_spec = flat_spec[: len(group)], flat_spec[len(group) :]
    axes = [ax for item in resolved if item is not None for ax in ((item,) if isinstance(item, str) else item)]
    grouped.append(None if not axes else axes[0] if len(axes) == 1 else tuple(axes))
  return remove_size_one_mesh_axis(P(*grouped), mesh)


def logical_to_mesh(tree, mesh, rules=None):
  """Remove size one mesh axes given logical pspec pytree."""
  if tree is None:
    return None
  return jax.tree.map(
      lambda x: logical_to_mesh_axes(x, mesh, rules=rules),
      tree,
      is_leaf=lambda x: isinstance(x, P),
  )


def logical_to_mesh_sharding(tree, mesh, rules=None):
  """Return sharding pytree given logical specs pytree"""
  if tree is None:
    return None
  return jax.tree.map(
      lambda x: NamedSharding(mesh, x),
      logical_to_mesh(tree, mesh, rules=rules),
      is_leaf=lambda x: isinstance(x, P),
  )


def create_sharding(mesh, logical_names, rules=None):
  """Create NamedSharding with given logical names."""
  spec = logical_to_mesh_axes(logical_names, mesh, rules=rules)
  if spec is None:
    spec = P()
  return NamedSharding(mesh, spec)


def vocab_parallel_one_hot(targets, num_classes, mesh, logical_axes, shard_mode, *, dtype=jnp.float32):
  """One-hot `targets` directly in the logits' layout, without gathering the vocab axis.

  `jax.nn.one_hot` grows the class axis out of `targets`, so it inherits the targets'
  batch sharding and produces a [batch, length, vocab] array laid out across the wrong
  mesh axis for a vocab-parallel LM head -- reconciling the two would cost an all-to-all
  the size of the logits. Comparing a vocab-sharded iota against the targets builds the
  same matrix shard-locally instead: every device only ever holds the columns of the
  vocab it owns, and the only traffic is the gather of the integer targets, which are
  vocab_size times smaller than what they expand into.

  Args:
    targets: integer label array, [batch, length].
    num_classes: vocabulary size.
    mesh: JAX device mesh.
    logical_axes: logical axes of the logits this will be multiplied with.
    shard_mode: auto or explicit shard mode.
    dtype: dtype of the returned one-hot array.

  Returns:
    A [batch, length, num_classes] one-hot array sharded like the logits.
  """
  out_sharding = create_sharding(mesh, logical_axes)
  targets = maybe_shard_with_pspec(targets, P(*out_sharding.spec[: targets.ndim]), mesh, shard_mode)
  shape = (*targets.shape, num_classes)
  if shard_mode == ShardMode.EXPLICIT:
    vocab_ids = jax.lax.broadcasted_iota(targets.dtype, shape, targets.ndim, out_sharding=out_sharding)
  else:
    # `out_sharding` only accepts explicit mesh axes, so under auto the iota is laid out
    # by constraining it after the fact and letting GSPMD sink the sharding into it.
    vocab_ids = maybe_shard_with_pspec(
        jax.lax.broadcasted_iota(targets.dtype, shape, targets.ndim),
        out_sharding.spec,
        mesh,
        shard_mode,
    )
  return (vocab_ids == targets[..., None]).astype(dtype)


def lm_head_logical_axes(vocab_parallel: bool):
  """Logical axes for the untied LM head, in the orientation `lm_head_fsdp_as_vocab_tp` selects.

  The default orientation shards the [embed, vocab] kernel on the FSDP axes along
  `embed`, so every step all-gathers the whole kernel forward and reduce-scatters a
  same-sized weight gradient back. The vocab-parallel orientation replicates `embed`
  and puts the FSDP axes on `vocab` instead: both collectives move onto the hidden
  state, which carries batch*length*emb_dim elements against the kernel's
  emb_dim*vocab_size, and the weight gradient becomes purely local. The price is that
  the logits come out sharded on vocab, so the loss has to build its one-hot
  targets in that layout (see `vocab_parallel_one_hot` above).

  Args:
    vocab_parallel: whether to return the vocab-parallel orientation.

  Returns:
    A (input_axes, kernel_axes, output_axes) triple of logical-axis tuples.
    `input_axes` is None in the default orientation, where the head takes the hidden
    state in whatever layout the final norm produced it.
  """
  if vocab_parallel:
    return (
        (
            "activation_embed_and_logits_batch_no_fsdp",
            "activation_length",
            "activation_embed",
        ),
        ("embed_vocab_replicated", "vocab_fsdp"),
        (
            "activation_embed_and_logits_batch_no_fsdp",
            "activation_length",
            "activation_vocab_fsdp",
        ),
    )
  return (
      None,
      ("embed_vocab", "vocab"),
      ("activation_embed_and_logits_batch", "activation_length", "activation_vocab"),
  )


def _truncate_pspec(pspec: P, out_ndim: int) -> P:
  """Drop trailing entries of a PartitionSpec, keeping any unreduced/reduced annotation.

  Slicing a PartitionSpec directly raises once it carries an unreduced/reduced set — and
  the annotation describes a cross-replica state of the whole array, not of a particular
  dimension, so it has to survive the truncation. Gradient accumulation marks gradients
  unreduced over "data" before resharding them, which is how such specs get here.
  """
  return P(*pspec.partitions[:out_ndim], unreduced=pspec.unreduced, reduced=pspec.reduced)


def truncate_out_sharding(out_sharding, out_ndim: int):
  """Truncates out_sharding if tensor ndim is less than out_sharding pspec length."""
  if out_sharding is None:
    return None
  if isinstance(out_sharding, NamedSharding):
    if len(out_sharding.spec) > out_ndim:
      return NamedSharding(
          out_sharding.mesh,
          _truncate_pspec(out_sharding.spec, out_ndim),
      )
  elif isinstance(out_sharding, P):
    if len(out_sharding) > out_ndim:
      return _truncate_pspec(out_sharding, out_ndim)
  elif isinstance(out_sharding, (tuple, list)):
    if len(out_sharding) > out_ndim:
      return tuple(out_sharding[:out_ndim])
  return out_sharding


def get_mesh_axes_used_by_tensor_spec(tensor_sharding_spec):
  """
  Extracts the set of mesh axis names that a tensor's PartitionSpec uses.

  This function inspects a tensor's sharding specification (PartitionSpec) and
  identifies which mesh axes are actively used for sharding. If a tensor is not
  sharded (i.e., fully replicated), the resulting set will be empty.

  Args:
    tensor_sharding_spec: The PartitionSpec of a tensor, which defines how it's partitioned across the mesh.
    It can be None or contain strings and iterables representing the mesh axes.
    all_mesh_axis_names: A collection of all available mesh axis names in the current device mesh.

  Returns:
    A set of strings, where each string is a mesh axis name used by the
    tensor's sharding spec. Returns an empty set for unsharded tensors.
  """
  # Flatten the sharding spec, as it can contain nested iterables (e.g., ('data', 'mdl')). Read `.partitions`: a spec
  # carrying reduced/unreduced axes refuses iteration.
  if isinstance(tensor_sharding_spec, P):
    tensor_sharding_spec = tensor_sharding_spec.partitions
  tensor_sharding_spec = sum(
      [
          [axis] if isinstance(axis, str) else list(axis) if isinstance(axis, Iterable) else []
          for axis in tensor_sharding_spec
      ],
      [],
  )
  return tensor_sharding_spec


def _get_nontrival_mesh_axes(mesh):
  """
  Returns mesh axes from config that are valid and have more than one shard.

  This function identifies which of the predefined potential sharding axes are
  actually present in the current device mesh and are configured with a size
  greater than one (i.e., are actually sharded).

  Args:
    mesh: The device mesh object, which contains information about the mesh topology, including axis names and their sizes.

  Returns:
    A set of strings, where each string is a mesh axis name that is both
    pre-configured as a target for sharding and has more than one shard in the mesh.
  """

  target_sharding_axes_config = [
      "fsdp",
      "fsdp_transpose",
      "sequence",
      "context",
      "context_usp_ulysses",
      "context_autoregressive",
      "tensor",
      "tensor_sequence",
      "stage",
      "expert",
  ]

  # Filter the target axes to find those that exist in the current mesh
  # and have a size greater than 1, meaning they are actually used for sharding.
  return {axis for axis in target_sharding_axes_config if axis in mesh.axis_names and mesh.shape[axis] > 1}


def _analyze_sharding(params, mesh, valid_target_mesh_axes):
  """
  Analyzes parameters to find which are unsharded on any valid mesh axis.

  This function iterates through all parameters in a model, checking their
  sharding specifications. It identifies parameters that are not sharded along any
  of the provided valid target axes (i.e., they are fully replicated across these axes).

  Args:
    params: A PyTree of model parameters.
    mesh: The device mesh object.
    valid_target_mesh_axes: A set of mesh axis names that are considered valid targets for sharding.

  Returns:
    A tuple containing:
      - unsharded_params_total_size (int): The total size (number of elements) of all parameters found to be
        unsharded on the target axes.
      - problematic_tensors_details (list): A list of dictionaries, where each
        dictionary contains details about a tensor that is not sharded on any of the target axes.
  """
  unsharded_params_total_size = 0  # Initialize a counter for the size of unsharded parameters.
  problematic_tensors_details = []  # Initialize a list to store details of problematic tensors.

  # Get a flattened list of all parameters (leaves) in the PyTree, along with their paths.
  all_params_leaves = jax.tree_util.tree_leaves_with_path(params)

  for path, p_leaf in all_params_leaves:  # Iterate over each parameter leaf
    param_name_str = jax.tree_util.keystr(path)  # Convert the tree path to a readable string

    # Default unannotated LoRA parameters to PartitionSpec P() while leaving standard parameters as None for strict assertions.
    is_lora_param = isinstance(p_leaf, getattr(nnx, "LoRAParam", ()))
    is_lora = is_lora_param or "lora" in param_name_str.lower()
    if isinstance(p_leaf, nnx.Variable):
      p_leaf = p_leaf.value

    spec = getattr(getattr(p_leaf, "sharding", None), "spec", None)
    if spec is None and is_lora:
      spec = P()
    assert isinstance(spec, P), f"Expected '.sharding.spec' for parameter '{param_name_str}' to be a PartitionSpec."

    current_sharding_spec = spec  # Extract the current tensor's sharding spec
    # Identify axes used for sharding
    mesh_axes_used = get_mesh_axes_used_by_tensor_spec(current_sharding_spec)
    # Check if the parameter is sharded on all the valid target axes.
    is_sharded_on_all_target_axis = all(axis in mesh_axes_used for axis in valid_target_mesh_axes)

    # If the parameter is not sharded on all of the target axes, it's considered "problematic."
    if not is_sharded_on_all_target_axis:
      unsharded_params_total_size += p_leaf.size  # Add to total unsharded parameter size
      unsharded_axes = set(valid_target_mesh_axes) - set(mesh_axes_used)
      # Add detailed info to list of problematic tensors
      problematic_tensors_details.append(
          {
              "name": param_name_str,  # Tensor name
              "size": p_leaf.size,  # tensor size
              "shape": p_leaf.shape,  # tensor shape
              "spec": str(current_sharding_spec),  # Tensor sharding spec as string
              "available_axes": sorted(list(valid_target_mesh_axes)),  # Axes that could be used for sharding
              "unsharded_axes": sorted(list(unsharded_axes)),  # Unsharded axes
          }
      )
  # Return the total size of unsharded parameters and the list of problematic tensors.
  return unsharded_params_total_size, problematic_tensors_details  # Return results


def _raise_if_unsharded_exceeds_tolerance(unsharded_size, total_size, tolerance, problematic_tensors_details):
  """
  Raises an AssertionError if the percentage of unsharded parameters exceeds the given tolerance.

  This function calculates the proportion of model parameters that are unsharded
  and compares it against a specified tolerance. If the tolerance is exceeded,
  it constructs and raises a detailed error message.

  Args:
    unsharded_size: The total size of parameters not sharded on target axes.
    total_size: The total size of all parameters in the model.
    tolerance: A float (e.g., 0.05 for 5%) representing the maximum allowed percentage of unsharded parameters.
    problematic_tensors_details: A list of details about the unsharded tensors,
    used to generate an informative error message.

  Raises:
    AssertionError: If the percentage of unsharded parameters is greater than the tolerance.
  """
  if total_size <= 0:
    raise ValueError("Total size must be greater than zero.")

  # Calculate the percentage of unsharded parameters.
  unsharded_param_perc = unsharded_size / total_size

  # If the percentage is over or equal to the tolerance, prepare and raise an error.
  if unsharded_param_perc > tolerance:
    # Sort the problematic tensors by size to show the largest ones first.
    problematic_tensors_details.sort(key=lambda x: x["size"], reverse=True)

    # Begin constructing the error message.
    error_msg_lines = [
        f"Unsharded parameter percentage ({unsharded_param_perc:.2%})" f"exceeds tolerance ({tolerance:.2%})."
    ]
    # Add a header explaining the issue.
    error_msg_lines.append(
        "The following large tensors are replicated (unsharded) but could be sharded on at "
        "least one of the available axes:"
    )
    # Add details for the top 5 largest problematic tensors.
    for detail in problematic_tensors_details[:5]:  # Show top 5 largest problematic tensors
      error_msg_lines.append(
          f" - Name: {detail['name']}(Size: {detail['size']}, Shape: {detail['spec']}, Spec: {detail['spec']}) "
          f" is unsharded on axis: {detail['unsharded_axes']}"
          f" could be sharded on: {detail['available_axes']}"
      )

    # Raise the assertion error with the combined, formatted message.
    raise AssertionError("\n".join(error_msg_lines))


def assert_params_sufficiently_sharded(params, mesh, tolerance):
  """
  Asserts that the total size of replicated parameters is within a given tolerance.

  This is the main function that orchestrates the sharding analysis. It determines
  the total number of parameters, identifies valid sharding axes, analyzes the
  sharding of all parameters, and then raises an error if the amount of
  unsharded parameters exceeds the specified tolerance.

  Args:
    params: A PyTree of model parameters.
    mesh: The device mesh object.
    tolerance: A float representing the maximum allowed percentage of unsharded parameters.
  """
  # Calculate the total size of all parameters in the model.
  total_num_params = max_utils.calculate_bytes_from_pytree(params)

  # Get the set of nontrival mesh axes that can be used for sharding.
  valid_target_mesh_axes = _get_nontrival_mesh_axes(mesh)
  # If there are no valid axes to shard along, there's nothing to check, so we can exit.
  if not valid_target_mesh_axes:
    return  # Exit early

  # Analyze the parameters to find the total size of unsharded parameters
  # and get details on which tensors are problematic.
  unsharded_params_total_size, problematic_tensors_details = _analyze_sharding(params, mesh, valid_target_mesh_axes)

  # Check if the amount of unsharded parameters is within the tolerance and
  # raise an exception if it is not.
  _raise_if_unsharded_exceeds_tolerance(
      unsharded_params_total_size,
      total_num_params,
      tolerance,
      problematic_tensors_details,
  )


def add_data_to_sharding(mesh, path, aval, sharding):
  """Adds 'data' dimension to sharding spec if compatible and not already present.

  This function attempts to add data parallelism to a sharding specification by finding
  a dimension that is divisible by the 'data' mesh axis size and doesn't conflict with
  existing partitioning (e.g., tensor parallelism).
  This function is mainly used to add data parallelism to the optimizer state for Zero-1 style sharding.

  Args:
    mesh: The device mesh
    path: JAX tree path to the value being sharded
    aval: Abstract value with shape information
    sharding: Current NamedSharding to potentially augment

  Returns:
    NamedSharding: Updated sharding with 'data' dimension added, or original if unchanged

  Raises:
    AssertionError: If sharding is not NamedSharding or shape cannot be sharded
  """
  if not isinstance(sharding, jax.sharding.NamedSharding):
    raise AssertionError(f"Expected NamedSharding, found {sharding} of {type(sharding)=} at {jax.tree_util.keystr(path)}")

  pspec = sharding.spec
  if len(pspec) != len(aval.shape):
    if len(pspec) > len(aval.shape):
      if "local_layers" in pspec and len(pspec) - 1 == len(aval.shape):
        pspec = tuple(axis for axis in pspec if axis != "local_layers")
      else:
        pspec = pspec[: len(aval.shape)]
    else:
      pspec = tuple(pspec) + (None,) * (len(aval.shape) - len(pspec))
    sharding = jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec(*pspec))

  try:
    sharded_shape = sharding.shard_shape(aval.shape)
  except Exception as e:
    raise AssertionError(f"Could not shard {jax.tree_util.keystr(path)} of shape={aval.shape} with {sharding=}") from e
  pspec = sharding.spec

  # `tuple(pspec)`, not `pspec`: a PartitionSpec is a pytree *leaf*, so flattening one gives
  # back the spec itself and this guard never fired. Its entries are what have to be walked,
  # and they nest -- a dimension sharded over two axes is a tuple. Without this, a leaf
  # already sharded over "data" gets a second one and `NamedSharding` rejects the result
  # outright (`DuplicateSpecError: P(('data', 'data'), None)`).
  if "data" in jax.tree.leaves(tuple(pspec)):
    return sharding

  for idx, (size, partition) in enumerate(zip(sharded_shape, pspec)):
    if partition is None:
      partition = ()

    if isinstance(partition, str):
      partition = (partition,)

    if size % mesh.shape["data"] == 0 and (partition is None or "tensor" not in partition):
      added_component = ("data",) + partition  # pyrefly: ignore[unsupported-operation]
      new_pspec = jax.sharding.PartitionSpec(*(pspec[:idx] + (added_component,) + pspec[idx + 1 :]))
      new_sharding = jax.sharding.NamedSharding(sharding.mesh, new_pspec)
      return new_sharding
  return sharding


def maybe_update_params_sharding_with_opt(config, state_mesh_shardings):
  """Updates parameter sharding configuration when optimizer state sharding is enabled.

  When shard_optimizer_over_data is enabled (Zero-1 style sharding), this function
  extracts the optimizer state shardings from the Adam optimizer's first moment (mu)
  and merges them with the parameter shardings. This ensures parameter sharding is
  consistent with how the optimizer state is distributed across the compute mesh.

  Args:
    config: Configuration object with shard_optimizer_over_data flag
    state_mesh_shardings: Train state mesh shardings containing params and opt_state

  Returns:
    A tuple of (prev_params_shardings, updated_state_mesh_shardings):
      - prev_params_shardings: Original parameter shardings before the update
      - updated_state_mesh_shardings: State mesh shardings with updated params field
        (unchanged if shard_optimizer_over_data is False)
  """
  return maybe_update_params_sharding_with_opt_nnx(config, state_mesh_shardings)


def maybe_update_params_sharding_with_opt_nnx(
    config: pyconfig.HyperParameters, state_mesh_shardings: nnx.State
) -> tuple[nnx.State, nnx.State]:
  """
  NNX version of parameter sharding update. Updates parameter sharding configuration
  when optimizer state sharding is enabled.

  When shard_optimizer_over_data is enabled (Zero-1 style sharding), this function
  extracts the optimizer state shardings from the Adam optimizer's first moment (mu)
  and merges them with the parameter shardings. This ensures parameter sharding is
  consistent with how the optimizer state is distributed across the compute mesh.

  Args:
    config: Configuration with shard_optimizer_over_data flag.
    state_mesh_shardings: The sharding state for a TrainStateNNX container.

  Returns:
    A tuple of (prev_params_shardings, updated_state_mesh_shardings):
      - prev_params_shardings: Original parameter shardings before the update
      - updated_state_mesh_shardings: State mesh shardings with updated params field
        (unchanged if shard_optimizer_over_data is False)"""
  # In TrainStateNNX, parameters are under 'model'
  model_shardings = state_mesh_shardings.model

  def _extract_param_only(state):
    """Recursively extract nnx.Param variables from an nnx.State into a nested plain dict.

    Constructs nnx.State({'key': nested_dict, ...}) which produces the same pytree
    structure as nnx.split(model, nnx.Param, ...)[1], enabling jax.tree.map
    to work correctly between ga_params (Param-only) and params_shardings.
    """
    result = {}
    for k, v in state.items():
      if isinstance(v, nnx.Param):
        result[k] = v
      elif isinstance(v, nnx.Variable):
        pass  # skip non-Param variables (RngKey, RngCount, OptVariable, etc.)
      elif hasattr(v, "items"):
        sub = _extract_param_only(v)
        if sub:
          result[k] = sub
      else:
        result[k] = v
    return result

  # prev_params_shardings must match the pytree structure of ga_params from
  # nnx.split(model, nnx.Param, ...) — Param variables only, no rngs.
  prev_params_shardings = nnx.State(_extract_param_only(model_shardings))

  if not config.shard_optimizer_over_data:
    return prev_params_shardings, state_mesh_shardings

  sharded_fp32_params = None
  # Check if the optimizer has any state at all (stateless optimizers like SGD omit this key)
  if "opt_state" in state_mesh_shardings.optimizer:
    # Access the optimizer branch to find the optax state
    # state_mesh_shardings.optimizer contains the sharding for the nnx.Optimizer
    opt_state = state_mesh_shardings.optimizer.opt_state

    def collect_mu_trees(obj, out):
      if isinstance(obj, nnx.Variable):
        return
      if hasattr(obj, "get") and "mu" in obj:
        out.append(obj["mu"])
      elif hasattr(obj, "values"):
        for v in obj.values():
          collect_mu_trees(v, out)
      elif isinstance(obj, (list, tuple)):
        for v in obj:
          collect_mu_trees(v, out)

    mu_trees = []
    collect_mu_trees(opt_state, mu_trees)
    sharded_fp32_params = mu_trees or None
  if sharded_fp32_params is None:
    actual_type = type(state_mesh_shardings.optimizer.get("opt_state", "None"))
    raise NotImplementedError(f"Could not find Adam/Muon optimizer state in: {actual_type}")

  # Update model parameter sharding to match the mu (first moment) sharding.
  # This ensures parameter sharding is consistent with the Zero-1 distributed layout.
  # Build a path → new_PS lookup from sharded_fp32_params (mu), then update model_shardings
  # at those paths while preserving rngs and any other non-Param variables.
  mu_lookup = {}
  for mu_tree in mu_trees:
    for path, mu_var in jax.tree_util.tree_leaves_with_path(mu_tree, is_leaf=lambda x: isinstance(x, nnx.Variable)):
      if not isinstance(mu_var, nnx.Variable):
        continue
      mu_value = mu_var.get_value()
      # A partitioned optimizer (e.g. Muon: a 'muon' branch owning the 2D
      # weights plus an 'adam' fallback owning the rest) holds one param-mirroring mu
      # per branch, with optax MaskedNode at every position the branch does NOT own —
      # so each param's sharding must come from whichever branch actually tracks it,
      # and MaskedNode placeholders must never overwrite a real param sharding.
      if not isinstance(mu_value, NamedSharding):
        continue  # skip MaskedNode / other non-sharding placeholders
      mu_lookup.setdefault(path, mu_value)

  preserve_model_memory_kind = config.optimizer_memory_host_offload or bool(
      getattr(config, "selective_host_offload", False)  # jmp-waiver: SILENT_CONFIG_FALLBACK
  )

  def _update_model_var(path, var):
    if path in mu_lookup:
      new_sharding = mu_lookup[path]
      # Preserve parameter memory_kind (device vs pinned_host) when optimizer host offload or
      # selective host offload is active, or when mu itself lives in pinned_host.
      if preserve_model_memory_kind or new_sharding.memory_kind == "pinned_host":
        old_val = var.get_value()
        if isinstance(old_val, NamedSharding) and new_sharding.memory_kind != old_val.memory_kind:
          new_sharding = new_sharding.with_memory_kind(old_val.memory_kind)
      return var.replace(new_sharding)
    return var

  new_model_shardings = jax.tree_util.tree_map_with_path(
      _update_model_var,
      model_shardings,
      is_leaf=lambda x: isinstance(x, nnx.Variable),
  )
  # Use jax.tree_util.tree_map (identity) to create a new nnx.State via JAX's unflatten
  # mechanism (not the nnx.State constructor). This is critical because:
  # 1. nnx.State({...}) constructor recursively converts nested plain dicts to nnx.State,
  #    causing a pytree type mismatch with the actual state from nnx.split (which stores
  #    nested module states as plain dicts). JAX's unflatten preserves the original types.
  # 2. copy.deepcopy fails because NamedSharding contains non-picklable jaxlib.Device objects.
  # Direct __setattr__ assignment stores new_model_shardings as-is (no type conversion).
  updated_state = jax.tree_util.tree_map(lambda x: x, state_mesh_shardings, is_leaf=lambda x: isinstance(x, nnx.Variable))
  updated_state.model = new_model_shardings

  return prev_params_shardings, updated_state


def build_zero1_input_state_mesh_shardings(config, state_mesh_shardings, params_shardings):
  """Build the train-step input shardings under shard_optimizer_over_data (Zero-1).

  Model params on input use the original pre-Zero-1 sharding (params_shardings),
  while the rest
  of the state — including the optimizer state — keeps the Zero-1 layout from
  state_mesh_shardings,
  so the optimizer state input matches its output. When
  shard_optimizer_over_data is False,
  state_mesh_shardings passes through unchanged.
  """
  if not config.shard_optimizer_over_data:
    return state_mesh_shardings
  # nnx.State has no .replace: shallow-copy via tree_map (preserves nested container
  # types) and overlay params_shardings under input_state.model.
  input_state = jax.tree_util.tree_map(
      lambda x: x,
      state_mesh_shardings,
      is_leaf=lambda x: isinstance(x, nnx.Variable),
  )

  def _overlay(model_node, params_node):
    for k, pv in params_node.items():
      if isinstance(pv, nnx.Variable):
        model_node[k] = pv
      elif hasattr(pv, "items"):
        _overlay(model_node[k], pv)

  _overlay(input_state.model, params_shardings)
  return input_state


def _is_typed_key(x) -> bool:
  return isinstance(x, jax.Array) and jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)


def _raw_key_sharding(raw: jax.Array, key_sharding: NamedSharding, key_ndim: int) -> NamedSharding:
  """Sharding for `jax.random.key_data(key)`: the key's spec, with the trailing key-data dims replicated."""
  spec = tuple(key_sharding.spec) + (None,) * (key_ndim - len(key_sharding.spec))
  target = NamedSharding(
      key_sharding.mesh,
      P(*spec, *([None] * (raw.ndim - key_ndim))),
      memory_kind=key_sharding.memory_kind,
  )
  if (
      getattr(raw, "_committed", False)
      and isinstance(raw.sharding, NamedSharding)
      and raw.sharding.is_equivalent_to(target, raw.ndim)
  ):
    return raw.sharding
  return target


def _device_put_with_raw_keys(state, state_mesh_shardings):
  """`jax.device_put` that moves typed PRNG key leaves as raw key data and re-wraps them."""
  leaves, treedef = jax.tree.flatten(state)
  targets = treedef.flatten_up_to(state_mesh_shardings)
  if not any(_is_typed_key(x) and isinstance(s, NamedSharding) for x, s in zip(leaves, targets)):
    return jax.device_put(state, state_mesh_shardings)

  key_impls = {}
  put_leaves, put_targets = [], []
  for i, (x, s) in enumerate(zip(leaves, targets)):
    if _is_typed_key(x) and isinstance(s, NamedSharding):
      raw = jax.random.key_data(x)
      key_impls[i] = jax.random.key_impl(x)
      put_leaves.append(raw)
      put_targets.append(_raw_key_sharding(raw, s, x.ndim))
    else:
      put_leaves.append(x)
      put_targets.append(s)
  out = jax.device_put(put_leaves, put_targets)  # One call for every leaf, as without typed keys.
  out = [jax.random.wrap_key_data(y, impl=key_impls[i]) if i in key_impls else y for i, y in enumerate(out)]
  return jax.tree.unflatten(treedef, out)


def reshard_train_state(state, state_mesh_shardings, enable_single_controller: bool):
  """Reshards a train state to `state_mesh_shardings`.

  Under a single controller (Pathways), `jax.device_put` of a distributed state
  to a new sharding can stage the data through the controller host (at 3,072 TPU
  v4 chips the controller RSS grew past 187 GB before compilation). A jitted
  identity with `out_shardings` performs the same reshard on the accelerators.

  Multi-controller runs use `jax.device_put`. The RNG streams `scan_layers`
  stacks along the layer axis are laid out `P(None,)` while their target is the
  equivalent `P()`: `jax.device_put` on a typed PRNG key array misses its
  same-sharding no-op fast path when the `PartitionSpec` spelling differs and,
  with several JAX processes, raises `ValueError` ("device_put's second argument
  must be a Device or a Sharding which represents addressable devices"). Typed
  keys are therefore moved as raw key data (`jax.random.key_data`) and
  re-wrapped with their original PRNG impl; every other leaf goes through the
  same single `jax.device_put`. Unlike a jitted identity, this does not allocate
  new buffers for leaves whose sharding is unchanged. Every process must make
  this call.

  Args:
    state: PyTree of train state arrays to reshard.
    state_mesh_shardings: Target PyTree of `NamedSharding` specs matching
      `state`.
    enable_single_controller: Whether Pathways single-controller mode is active.

  Returns:
    The resharded train state PyTree matching `state_mesh_shardings`.
  """
  if enable_single_controller:
    return jax.jit(lambda s: s, out_shardings=state_mesh_shardings)(state)
  return _device_put_with_raw_keys(state, state_mesh_shardings)


def logical_axis_rules_pp_act_as_dp(logical_rules):
  """Add stage as a physical axes before data for each rule, so stage acts just like data instead of PP.
  This is used when we want to pipeline only a subset of layers, and leave the rest like DP.
  """
  new_rules = []
  for key, physical_axes in logical_rules:
    if isinstance(physical_axes, str):
      physical_axes = (physical_axes,)
    else:
      physical_axes = tuple(physical_axes)
    new_physical_axes = tuple(axis for axis in physical_axes if axis != "stage")
    if "data" in new_physical_axes:
      data_idx = new_physical_axes.index("data")
      new_physical_axes = new_physical_axes[0:data_idx] + ("stage",) + new_physical_axes[data_idx:]
    new_rules.append((key, new_physical_axes))
  return tuple(new_rules)


def pp_act_as_dp_construction_rules(config):
  """Context to construct the modules that run outside the pipeline, under the PP-as-DP rules they run with.

  Under explicit sharding modules resolve some activation shardings once, at construction (e.g. the RoPE frequency
  sharding), so a module called under `logical_axis_rules_pp_act_as_dp` must be built under it too. Auto mode leaves
  those shardings unset (None): no-op.
  """
  if config.shard_mode != ShardMode.EXPLICIT or not getattr(config, "using_pipeline_parallelism", False):
    return contextlib.nullcontext()
  return flax_logical_axis_rules(logical_axis_rules_pp_act_as_dp(config.logical_axis_rules))


def get_formatted_sharding_annotations(params, mesh=None):
  """
  Generates a readable string report of sharding annotations for all parameters.

  This function iterates through a PyTree of model parameters and inspects the
  sharding information attached to each parameter (leaf). It creates a
  human-readable summary that is useful for debugging sharding configurations.

  Args:
    params: The PyTree of model parameters to inspect.
    mesh: (Optional) The device mesh. If provided, its axis names and shape
          are included in the report for additional context.

  Returns:
    A single string containing the formatted report of sharding annotations
    for every parameter, with each entry on a new line.
  """
  # Initialize a list to hold the lines of the report, starting with a title.
  annotation_lines = ["Comprehensice Weight Sharding Annotations:"]

  # If a mesh object is provided, add its details to the report header.
  if mesh:
    annotation_lines.append(f"Mesh axes: {mesh.axis_names}, Mesh shape: {mesh.shape}")
    annotation_lines.append("-" * 30)

  # Get a flattened list of all parameters (leaves) and their corresponding paths in the PyTree.
  all_params_leaves = jax.tree_util.tree_leaves_with_path(params)

  # Loop through each parameter leaf in the flattened list.
  for path, p_leaf in all_params_leaves:
    # Convert the parameter's path (a sequence of keys) into a readable string name.
    param_name_str = jax.tree_util.keystr(path)
    # Get the shape of the parameter as a string.
    shape_str = str(p_leaf.shape)
    # Set a default description for sharding, in case none is found.
    sharding_desc = "N/A"

    # Check if the parameter leaf has a 'sharding' attribute.
    if hasattr(p_leaf, "sharding"):
      # Case 1: Standard JAX sharding with a PartitionSpec.
      if hasattr(p_leaf.sharding, "spec") and p_leaf.sharding.spec is not None:
        # The spec is a tuple (PartitionSpec), format it for readability.
        spec_parts = []
        for item in p_leaf.sharding.spec:
          # Represent None as "Replicated" to make it explicit.
          spec_parts.append(str(item) if item is not None else "Replicated")
        sharding_desc = f"PartitionSpec({', '.join(spec_parts)})"
      # Case 2: The parameter is explicitly marked as fully replicated.
      elif hasattr(p_leaf.sharding, "spec") and p_leaf.sharding.spec is None:
        sharding_desc = "Fully Replicated (spec is None)"
      # Case 3: A generic fallback if a sharding object exists but has no recognized spec attribute.
      else:
        # Print the string representation of the sharding object itself.
        sharding_desc = str(p_leaf.sharding)
    # Case 4: The parameter has no .sharding attribute at all.
    else:
      sharding_desc = "No .sharding attribute found"

    # Append the formatted details for the current parameter to our list of lines.
    annotation_lines.append(f" - Param: {param_name_str}\n" f"   Shape: {shape_str}\n" f"   Sharding: {sharding_desc}")
  # Join all the collected lines into a single string, separated by newlines.
  return "\n".join(annotation_lines)


FSDP_MESH_AXES = ("fsdp", "fsdp_transpose")

# Mesh axes that act as FSDP weight-sharding axes when they follow `fsdp` or `fsdp_transpose` on
# the same weight dimension (e.g. `embed` / `embed_attn` / `q_lora` / `kv_lora` in `base.yml`,
# where `expert` and `context` co-shard non-routed weights alongside `fsdp`).
# Under the `ep-as-dp` custom rule (`custom_mesh_and_rule=ep-as-dp`), non-routed weights are
# already replicated over `expert`, so `expert` is absent from their PartitionSpec and including
# it here is a safe no-op, while routed MoE weights have `expert` alone on the `exp` dimension
# (with no FSDP axis) and keep `expert` sharded.
FSDP_CO_AXES = FSDP_MESH_AXES + ("context", "context_usp_ulysses", "expert")


def fsdp_axes_for_dim(entry):
  """Returns the mesh axes in a PartitionSpec entry that should be gathered over FSDP.

  If the dimension contains at least one axis in `FSDP_MESH_AXES`, returns all axes in
  `FSDP_CO_AXES` from the first FSDP axis onward. Dimensions without an FSDP axis (such as the
  MoE routed expert dimension `'expert'`) and axes preceding the first FSDP axis (such as
  `'expert'` in `('expert', 'fsdp')`) are left untouched.
  """
  axes = () if entry is None else (tuple(entry) if isinstance(entry, (tuple, list)) else (entry,))
  first_fsdp = next((i for i, a in enumerate(axes) if a in FSDP_MESH_AXES), None)
  if first_fsdp is None:
    return ()
  return tuple(a for a in axes[first_fsdp:] if a in FSDP_CO_AXES)


def remove_mesh_axes_from_partition_spec(pspec, axes_to_remove, dims=None):
  """Return `pspec` with `axes_to_remove` stripped from the given dims.

  Replacing a mesh axis with `None` in a PartitionSpec instructs JAX to replicate
  the array data along that physical mesh dimension, so peeling an axis here is
  what turns a sharding constraint into an all-gather.

  Args:
    pspec: The PartitionSpec to strip axes from.
    axes_to_remove: Collection of physical mesh axis names to remove.
    dims: Dim indices to modify; `None` (the default) modifies every dim.

  Returns:
    A new PartitionSpec with the requested axes replaced by `None`.
  """
  axes_to_remove = set(axes_to_remove)
  new_spec = []
  for i, axis in enumerate(pspec):
    if axis is None or (dims is not None and i not in dims):
      new_spec.append(axis)
    elif isinstance(axis, str):
      new_spec.append(None if axis in axes_to_remove else axis)
    elif isinstance(axis, (list, tuple)):
      new_spec.append(tuple(a for a in axis if a not in axes_to_remove) or None)
    else:
      raise ValueError(f"Unsupported axis type: {type(axis)}")
  return jax.sharding.PartitionSpec(*new_spec)


def remove_incompatible_mesh_axes_from_partition_spec(
    pspec,
    shape,
    mesh,
    dims=None,
    *,
    allow_remove_axes=False,
):
  """Replicate tensor dimensions that cannot be evenly sharded by their mesh axes.

  `shard_map` requires every tensor dimension to be evenly divisible by the
  product of the mesh axes assigned to that dimension. By default, an
  incompatible specification raises an error. Callers that can safely
  replicate the checked dimension may opt into removing its mesh axes.

  Args:
    pspec: Physical PartitionSpec to make compatible with `shape`.
    shape: Global tensor shape described by `pspec`.
    mesh: Device mesh containing the physical axes referenced by `pspec`.
    dims: Dim indices to check; `None` (the default) checks every dim. Negative
      indices follow normal Python indexing rules.
    allow_remove_axes: Whether an incompatible checked dimension may be
      replicated by removing its assigned mesh axes. Defaults to `False` so a
      sharding configuration cannot silently fall back.

  Returns:
    A PartitionSpec whose checked dimensions are evenly shardable.
  """
  if len(pspec) > len(shape):
    raise ValueError(f"PartitionSpec rank {len(pspec)} exceeds tensor rank {len(shape)}")

  if dims is None:
    dims_to_check = None
  else:
    rank = len(shape)
    dims_to_check = set()
    for dim in dims:
      normalized_dim = dim + rank if dim < 0 else dim
      if normalized_dim < 0 or normalized_dim >= rank:
        raise ValueError(f"Dimension index {dim} is out of bounds for tensor rank {rank}")
      dims_to_check.add(normalized_dim)

  compatible_pspec = pspec
  for dim, (dim_size, partition) in enumerate(zip(shape, pspec)):
    if (dims_to_check is not None and dim not in dims_to_check) or partition is None or partition == P.UNCONSTRAINED:
      continue

    if isinstance(partition, str):
      mesh_axes = (partition,)
    elif isinstance(partition, (list, tuple)):
      mesh_axes = tuple(partition)
    else:
      raise ValueError(f"Unsupported axis type: {type(partition)}")

    shard_count = 1
    for mesh_axis in mesh_axes:
      shard_count *= mesh.shape[mesh_axis]
    if dim_size % shard_count:
      if not allow_remove_axes:
        raise ValueError(
            f"Tensor dimension {dim} with size {dim_size} is not evenly divisible by "
            f"{shard_count} shards from mesh axes {mesh_axes}. Pass "
            "allow_remove_axes=True only when replicating this dimension is safe."
        )
      compatible_pspec = remove_mesh_axes_from_partition_spec(
          compatible_pspec,
          mesh_axes,
          dims=(dim,),
      )

  return compatible_pspec


def remove_mesh_axes_from_sharding(sharding_tree, axes_to_remove):
  """Recursively traverses a sharding tree removing `axes_to_remove` from each spec."""

  def _peel(named_sharding):
    if isinstance(named_sharding, jax.sharding.NamedSharding):
      return jax.sharding.NamedSharding(
          named_sharding.mesh,
          remove_mesh_axes_from_partition_spec(named_sharding.spec, axes_to_remove),
      )
    return named_sharding

  return jax.tree.map(_peel, sharding_tree)


def remove_fsdp_from_partition_spec(pspec):
  """Return `pspec` with each dimension's FSDP (and co-sharded) axes removed.

  Unlike `remove_mesh_axes_from_partition_spec(pspec, FSDP_CO_AXES)`, which strips `FSDP_CO_AXES`
  unconditionally from every dimension (and would strip `'expert'` from the MoE routed expert
  dimension), this only peels co-sharded axes (`'context'`, `'context_usp_ulysses'`, `'expert'`)
  on dimensions where they follow an `FSDP_MESH_AXES` axis (`'fsdp'` or `'fsdp_transpose'`).
  """
  for i, entry in enumerate(pspec):
    to_remove = fsdp_axes_for_dim(entry)
    if to_remove:
      pspec = remove_mesh_axes_from_partition_spec(pspec, to_remove, dims=(i,))
  return pspec


def remove_fsdp_from_sharding(sharding_tree):
  """Recursively traverses a sharding tree removing each dimension's FSDP (and co-sharded) axes."""

  def _peel(named_sharding):
    if isinstance(named_sharding, jax.sharding.NamedSharding):
      return jax.sharding.NamedSharding(
          named_sharding.mesh,
          remove_fsdp_from_partition_spec(named_sharding.spec),
      )
    return named_sharding

  return jax.tree.map(_peel, sharding_tree)


def remove_expert_from_partition_spec(pspec, dims_to_peel):
  """Return `pspec` with the 'expert' mesh axis removed from the given dim indices.

  Used by the MoE dispatch/MLP sharding: the expert dim is already sharded over the
  'expert' mesh axis via the `activation_exp` rule, so the batch dim must not also map
  to 'expert' (that double-maps two tensor dims onto one mesh axis and makes GSPMD fall
  back to FSDP-style AllGather+ReduceScatter instead of expert-parallel AllToAll). Only
  the dims listed in `dims_to_peel` (the batch dim) are modified; the expert dim is left
  untouched. Avoids needing a separate `activation_batch_no_exp` logical rule that every
  `custom_mesh_and_rule` set would have to redefine.
  """
  return remove_mesh_axes_from_partition_spec(pspec, ("expert",), dims=dims_to_peel)


def get_physical_spec_without_axes(full_logical, mesh, axes_to_remove, logical_axis_rules=None):
  """Resolve `full_logical` to a physical sharding with `axes_to_remove` peeled off.

  Combines the logical-to-physical lookup with an axis peel, producing a target
  layout for an all-gather over exactly the named mesh axes. Peeling a subset of
  the FSDP axes (rather than all of them at once) is what lets a 2D-FSDP-sharded
  weight be gathered in two separate single-axis stages.

  Args:
    full_logical: A PyTree of logical PartitionSpecs. Note that a bare tuple of
      logical names is a pytree of strings, not a leaf -- wrap it in a
      `PartitionSpec` before passing it in.
    mesh: The JAX device mesh.
    axes_to_remove: Collection of physical mesh axis names to peel.
    logical_axis_rules: Rules for converting logical axes to physical mesh axes.
      Defaults to the ambient rules context.

  Returns:
    A PyTree of physical `jax.sharding.NamedSharding` objects.
  """
  physical = logical_to_mesh_sharding(full_logical, mesh=mesh, rules=logical_axis_rules)
  return remove_mesh_axes_from_sharding(physical, axes_to_remove)


def get_physical_spec_no_fsdp(full_logical, mesh, logical_axis_rules):
  """
  Generates a physical sharding spec for fully replicated weights.

  This function computes a target sharding layout where model parameters are fully
  replicated across the 'fsdp' mesh axis. It starts with the original logical
  sharding and removes any rules that shard along the 'fsdp' or
  'fsdp_transpose' axes.

  Replacing a sharding axis with `None` in a PartitionSpec instructs JAX to
  replicate the array data along that physical mesh dimension. The resulting
  specification is used as a target layout for an all-gather operation.

  Args:
    full_logical: A PyTree of logical PartitionSpecs for the model parameters.
    mesh: The JAX device mesh.
    logical_axis_rules: Rules for converting logical axes to physical mesh axes.

  Returns:
    A PyTree of physical `jax.sharding.NamedSharding` objects that describe a
    layout where parameters are fully gathered (replicated) across the 'fsdp'
    mesh axis.
  """

  return get_physical_spec_without_axes(full_logical, mesh, FSDP_MESH_AXES, logical_axis_rules)


def all_gather_over_fsdp(variables, sharding_info, mesh, logical_axis_rules, shard_mode):
  """Performs an all-gather on FSDP-sharded variables via a sharding constraint.
  This function triggers an all-gather operation on the model's parameters.
  It does so by applying a sharding constraint that specifies a fully
  replicated layout.

  The JAX compiler satisfies this constraint by automatically inserting the
  necessary `all-gather` collective communication operations into the
  computation graph, effectively gathering the sharded weights.

  Args:
    variables: The PyTree of model parameters, currently sharded across devices.
    sharding_info: The logical partition spec of the currently sharded `variables`.
    mesh: The JAX device mesh.
    logical_axis_rules: Rules for converting logical axes to physical mesh axes.
    shard_mode: auto or explicit shard mode.

  Returns:
    The model's variables with the all-gather operation applied, resulting
    in the weights being fully replicated on all devices in the 'fsdp' mesh.
  """
  # Get the target physical layout (weights fully replicated).
  physical_constraint_no_fsdp = get_physical_spec_no_fsdp(sharding_info, mesh, logical_axis_rules)
  # Apply the constraint to the model's current variables. This tells JAX to
  # gather the weights into this layout.
  return maybe_shard_with_name(variables, physical_constraint_no_fsdp, shard_mode=shard_mode)


def apply_layout_constraint(x, major_to_minor: tuple[int, ...]):
  """Applies an XLA `major_to_minor` layout constraint when `x` is a JAX tracer."""
  try:
    from jax.experimental.layout import Layout, with_layout_constraint  # pylint: disable=import-outside-toplevel
  except ImportError:
    return x
  if not isinstance(x, Tracer):
    return x
  return with_layout_constraint(x, Layout(major_to_minor=major_to_minor))


def pin_row_major_layout(x):
  """Constrains `x` to its default row-major XLA layout under `jit`."""
  return apply_layout_constraint(x, tuple(range(x.ndim)))


@jax.custom_vjp
def pin_row_major_with_cotangent(x):
  """Constrains `x` and its backward cotangent to default row-major XLA layout."""
  return pin_row_major_layout(x)


def _pin_row_major_with_cotangent_fwd(x):
  return pin_row_major_layout(x), None


def _pin_row_major_with_cotangent_bwd(_, cotangent):
  return (pin_row_major_layout(cotangent),)


pin_row_major_with_cotangent.defvjp(_pin_row_major_with_cotangent_fwd, _pin_row_major_with_cotangent_bwd)
