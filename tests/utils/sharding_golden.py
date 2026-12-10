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

"""Test-only sharding golden assertion helpers."""

from collections.abc import Mapping, Sequence
import math
from typing import Any

from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.m3.infra import aot_estimator

_MODEL_CAP_KEYS = frozenset({"expert_parallelism", "sequence_parallel_capable"})
_ACTIVE_FEAT_KEYS = frozenset(
    {
        "tensor_sequence_parallelism",
        "context_parallelism",
        "sequence_parallel",
        "scan_layers",
        "remat",
        "parameter_offload",
        "optimizer_offload",
    }
)
_ALL_CAP_KEYS = _MODEL_CAP_KEYS | _ACTIVE_FEAT_KEYS


def _extract_target_data(target, mesh: Mesh | None, param_shapes: Mapping[str, tuple[int, ...]] | None):
  """Extracts specs, shapes, mesh shape, capability dict, and bare-mapping flag."""
  if isinstance(target, (aot_estimator.AOTHbmEstimate, aot_estimator.AbstractShardingReport)):
    shapes = dict(param_shapes) if param_shapes is not None else dict(target.param_shapes)
    return target.param_specs, shapes, dict(target.mesh_shape), dict(target.capabilities), False
  actual_specs, inferred_shape = {}, {}
  for key, val in target.items():
    if isinstance(val, NamedSharding):
      actual_specs[key] = val.spec
      if not inferred_shape and hasattr(val.mesh, "shape"):
        inferred_shape = {str(k): int(v) for k, v in val.mesh.shape.items()}
    elif isinstance(val, P):
      actual_specs[key] = val
    else:
      raise TypeError(f"Unsupported sharding entry for {key!r}: {type(val).__name__}")
  mshape = {str(k): int(v) for k, v in mesh.shape.items()} if mesh is not None else inferred_shape
  return (
      actual_specs,
      (dict(param_shapes) if param_shapes is not None else {}),
      mshape,
      aot_estimator.detect_model_capabilities(actual_specs),
      True,
  )


def _axis_product(mesh_shape: Mapping[str, int], axis_entry: Any) -> int:
  """Returns the product of mesh axis sizes for one `PartitionSpec` dimension entry."""
  if axis_entry is None:
    return 1
  axes = (axis_entry,) if isinstance(axis_entry, str) else tuple(axis_entry)
  return math.prod(int(mesh_shape.get(ax, 1)) for ax in axes)


def verify_sharding_golden(
    target: aot_estimator.AOTHbmEstimate | aot_estimator.AbstractShardingReport | Mapping[str, NamedSharding | P],
    golden_specs: Mapping[str, P | aot_estimator.CapabilityStatus],
    *,
    mesh: Mesh | None = None,
    param_shapes: Mapping[str, tuple[int, ...]] | None = None,
    check_divisibility: bool = True,
    check_unsharded_2d_weights: bool = False,
    unsharded_allowlist: Sequence[str] = (),
) -> dict[str, aot_estimator.CapabilityStatus]:
  """Verifies parameter `PartitionSpec`s, capability flags, and 2D sharding coverage against goldens."""
  actual_specs, actual_shapes, mesh_shape, capabilities, is_bare = _extract_target_data(target, mesh, param_shapes)
  results, mismatches = {}, []
  st = aot_estimator.CapabilityStatus
  for key, expected in golden_specs.items():
    if isinstance(expected, st):
      if "." not in key and "/" not in key:
        if key not in _ALL_CAP_KEYS:
          mismatches.append(f"Unknown capability key {key!r}; expected one of {sorted(_ALL_CAP_KEYS)}.")
          continue
        if is_bare and key in _ACTIVE_FEAT_KEYS:
          mismatches.append(
              f"Active-feature capability {key!r} requires an AOTHbmEstimate or AbstractShardingReport target, "
              "not a bare Mapping."
          )
          continue
      if expected == st.NOT_APPLICABLE:
        if key in capabilities and capabilities[key] != st.NOT_APPLICABLE:
          mismatches.append(f"Capability {key!r} expected NOT_APPLICABLE, got {capabilities[key].value}.")
        elif key in actual_specs:
          mismatches.append(f"Parameter {key!r} expected NOT_APPLICABLE (absent), but found spec {actual_specs[key]!r}.")
        results[key] = st.NOT_APPLICABLE
      else:
        if key in capabilities and capabilities[key] != st.SUPPORTED:
          mismatches.append(f"Capability {key!r} expected SUPPORTED, got {capabilities[key].value}.")
        elif key not in capabilities and key not in actual_specs:
          mismatches.append(f"Expected supported key {key!r} missing from parameter specs.")
        results[key] = st.SUPPORTED
    elif key not in actual_specs:
      mismatches.append(f"Missing parameter {key!r} (expected {expected!r}).")
    elif actual_specs[key] != expected:
      mismatches.append(f"Parameter {key!r}: expected {expected!r}, got {actual_specs[key]!r}.")
    else:
      results[key] = st.SUPPORTED
  if check_divisibility and mesh_shape and actual_shapes:
    for key, spec in actual_specs.items():
      shape = actual_shapes.get(key, ())
      for dim_idx, axis_entry in enumerate(spec):
        if dim_idx < len(shape) and axis_entry is not None:
          shards = _axis_product(mesh_shape, axis_entry)
          if shards > 1 and (shape[dim_idx] % shards != 0):
            mismatches.append(
                f"Parameter {key!r} dim {dim_idx} (size {shape[dim_idx]}) not divisible by {axis_entry!r} ({shards})."
            )
  if check_unsharded_2d_weights and not actual_shapes:
    raise ValueError("check_unsharded_2d_weights=True requires param_shapes for bare mapping targets.")
  if check_unsharded_2d_weights and actual_shapes:
    total_mesh_devices = math.prod(mesh_shape.values()) if mesh_shape else 1
    if total_mesh_devices > 1:
      for key, spec in actual_specs.items():
        shape = actual_shapes.get(key, ())
        if len(shape) < 2 or any(allow in key for allow in unsharded_allowlist):
          continue
        if not any(ax is not None and _axis_product(mesh_shape, ax) > 1 for ax in spec):
          mismatches.append(
              f"2D+ parameter {key!r} with shape {shape} is fully replicated ({spec!r}) on mesh {mesh_shape}."
          )
  if mismatches:
    raise AssertionError("Sharding golden check failed:\n  - " + "\n  - ".join(mismatches))
  return results
