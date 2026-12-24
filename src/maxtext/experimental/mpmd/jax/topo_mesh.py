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

"""Explicit physical-axis stage meshes for the MPMD pipeline (`MPMD_MESH_AXES`).

`ds_ep_pipeline.stage_meshes(layout='slices')` lets `mesh_utils` pick which chip axes (and the TensorCore axis) form
`fsdp` and `expert`. On large-scale 3D torus slices, aligning the EP mesh to explicit torus axes with `core` as the
minor-most ring position (core-minor `[ICI, core]` rings) while placing FSDP on the remaining axis avoids cross-axis
ring turns. This module builds each stage's `('fsdp', 'expert')` mesh from an explicit specification:

  MPMD_MESH_AXES="fsdp=z;expert=x,y,core"     EP 4x4x2 on (x, y, core), FSDP along z (4x4x4 / 4x4x512)
  MPMD_MESH_AXES="fsdp=y;expert=x,z,core"     EP 4x8x2 on (x, z, core) of 4x4x8 / 4x8x256
  MPMD_MESH_AXES="fsdp=x;expert=y,z,core"     EP 8x8x2 on (y, z, core) of 4x8x8 / 8x8x128

Axes listed first are major; within `expert` the last-listed axis varies fastest (so `core` last = core-minor).
Supports one stage per slice (`--layout slices` at k = 1) or k stages per slice cut along an axis named `stage=<axis>`
(e.g. `"stage=z;fsdp=z;expert=x,y,core"` cuts z into k strips first). Devices without chip coordinates (CPU) fall
back to `ds_ep_pipeline.stage_meshes`.
"""

from __future__ import annotations

import os

import jax
from jax.sharding import Mesh
import numpy as np

from maxtext.experimental.mpmd.jax import ds_ep_pipeline as dsp

_AXES = ("x", "y", "z", "core")


def mesh_axes_spec() -> str:
  """Returns `MPMD_MESH_AXES` (default unset = `mesh_utils`'s automatic axis selection)."""
  return os.environ.get("MPMD_MESH_AXES", "").strip()


def parse_spec(spec: str) -> dict[str, tuple[str, ...]]:
  """Parses `'fsdp=z;expert=x,y,core[;stage=z]'` into `{'fsdp': ('z',), 'expert': ('x', 'y', 'core'), ...}`."""
  out = {}
  for part in filter(None, (p.strip() for p in spec.split(";"))):
    name, _, axes = part.partition("=")
    name = name.strip()
    if name not in ("fsdp", "expert", "stage"):
      raise ValueError(f"MPMD_MESH_AXES: unknown mesh axis {name!r} in {spec!r} (fsdp / expert / stage)")
    ax = tuple(a.strip() for a in axes.split(",") if a.strip())
    bad = [a for a in ax if a not in _AXES]
    if bad or not ax:
      raise ValueError(f"MPMD_MESH_AXES: {name}={axes!r}: physical axes must be among {_AXES}")
    out[name] = ax
  if "fsdp" not in out or "expert" not in out:
    raise ValueError(f"MPMD_MESH_AXES={spec!r}: needs both fsdp= and expert=")
  used = out["fsdp"] + out["expert"]
  if len(set(used)) != len(used):
    raise ValueError(f"MPMD_MESH_AXES={spec!r}: a physical axis in both fsdp and expert")
  return out


def _where(d):
  c = tuple(getattr(d, "coords", ()) or ())
  c = (c + (0, 0, 0))[:3]
  return {"x": int(c[0]), "y": int(c[1]), "z": int(c[2]), "core": int(getattr(d, "core_on_chip", 0) or 0)}


def _box(devs, what):
  """Normalizes device coordinates to the box origin -> `({axis: size}, [(coord_dict, device)])`."""
  w = [(_where(d), d) for d in devs]
  lo = {a: min(c[a] for c, _ in w) for a in _AXES}
  w = [({a: c[a] - lo[a] for a in _AXES}, d) for c, d in w]
  size = {a: max(c[a] for c, _ in w) + 1 for a in _AXES}
  if int(np.prod([size[a] for a in _AXES])) != len(w):
    raise ValueError(f"MPMD_MESH_AXES: {what} is not a solid box: {size} for {len(w)} devices")
  return size, w


def _stage_mesh(devs, ax, fsdp, ep, what):
  """Constructs a single stage's `('fsdp', 'expert')` `Mesh` ordered by `ax`."""
  size, w = _box(devs, what)
  used = set(ax["fsdp"] + ax["expert"])
  rest = [a for a in _AXES if a not in used and size[a] > 1]
  if rest:
    raise ValueError(
        f"MPMD_MESH_AXES: {what} axes {rest} (sizes {[size[a] for a in rest]}) are in neither fsdp nor expert"
    )
  nf = int(np.prod([size[a] for a in ax["fsdp"]]))
  ne = int(np.prod([size[a] for a in ax["expert"]]))
  if (nf, ne) != (fsdp, ep):
    raise ValueError(f"MPMD_MESH_AXES: {what} gives fsdp {nf} x expert {ne} ({size}), the run asks {fsdp} x {ep}")
  order = ax["fsdp"] + ax["expert"]
  arr = np.empty([size[a] for a in order], dtype=object)
  for c, d in w:
    arr[tuple(c[a] for a in order)] = d
  return Mesh(arr.reshape(fsdp, ep), ("fsdp", "expert"))


def _strips(devs, axis, k, what):
  size, w = _box(devs, what)
  if size[axis] % k:
    raise ValueError(f"MPMD_MESH_AXES: stage={axis}: {what}'s {axis} size {size[axis]} not divisible by {k}")
  per = size[axis] // k
  return [[d for c, d in w if c[axis] // per == j] for j in range(k)]


def explicit_stage_meshes(n_stages: int, fsdp: int, ep: int, devices, spec: str | None = None):
  """Builds one `('fsdp', 'expert')` mesh per stage from `MPMD_MESH_AXES` (or `spec`), k = n_stages / slices per slice.

  Args:
    n_stages: Total number of pipeline stages.
    fsdp: FSDP axis size per stage.
    ep: Expert-parallel axis size per stage.
    devices: Sequence of JAX devices across all slices.
    spec: Optional explicit axis specification overriding `MPMD_MESH_AXES`.

  Returns:
    List of `n_stages` `Mesh` objects, or `None` when `spec` is empty or devices carry no chip coordinates.
  """
  spec = mesh_axes_spec() if spec is None else spec
  devices = list(devices)
  if not spec or any(getattr(d, "coords", None) is None for d in devices):
    return None
  ax = parse_spec(spec)
  groups = dsp.slice_groups(devices)
  if n_stages % len(groups):
    raise ValueError(f"MPMD_MESH_AXES: {n_stages} stages over {len(groups)} slices (k stages a slice)")
  k = n_stages // len(groups)
  meshes = []
  for i, g in enumerate(groups):
    parts = [(f"slice {i}", g)]
    if k > 1:
      if "stage" not in ax or len(ax["stage"]) != 1:
        raise ValueError(f"MPMD_MESH_AXES: {k} stages a slice need stage=<one axis>")
      parts = [(f"slice {i} strip {j}", s) for j, s in enumerate(_strips(g, ax["stage"][0], k, f"slice {i}"))]
    for what, devs in parts:
      meshes.append(_stage_mesh(devs, ax, fsdp, ep, what))
  return meshes


def stage_meshes(n_stages, fsdp, ep, devices=None, layout="slices"):
  """`ds_ep_pipeline.stage_meshes`, overridden by `MPMD_MESH_AXES` when set on coordinate-bearing TPU devices."""
  devs = list(devices) if devices is not None else jax.devices()
  m = explicit_stage_meshes(n_stages, fsdp, ep, devs)
  return m if m is not None else dsp.stage_meshes(n_stages, fsdp, ep, devices=devices, layout=layout)


def describe(meshes) -> str:
  """Formats one line per stage showing the first expert ring's `(x, y, z, core)` sequence and FSDP column spread."""
  lines = []
  for s, m in enumerate(meshes):
    ring = [tuple(_where(d).values()) for d in m.devices[0, : min(6, m.devices.shape[1])]]
    col = [tuple(_where(d).values()) for d in m.devices[: min(3, m.devices.shape[0]), 0]]
    lines.append(f"stage {s}: mesh {dict(m.shape)} expert[0,:6]={ring} fsdp[:3,0]={col}")
  return "\n".join(lines)
