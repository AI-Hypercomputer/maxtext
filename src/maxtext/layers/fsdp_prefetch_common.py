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

"""Shared FSDP weight-prefetch collective, SparseCore, mesh, and offload helpers."""

import jax
from jax.experimental.layout import Layout, with_layout_constraint
import jax.numpy as jnp
from jax.sharding import NamedSharding

from maxtext.utils import sharding

# Mesh axes, besides the FSDP axes, that activations are batch- or sequence-sharded over
# (`activation_batch` and `activation_length` in `base.yml`): weight gradients are summed over them.
DEFAULT_BATCH_AXES = ("data", "expert", "context", "context_usp_ulysses")


def first_mesh_device(mesh):
  """Returns a representative device (or AbstractDevice) for `mesh`, or None."""
  if isinstance(mesh, jax.sharding.AbstractMesh):
    return getattr(mesh, "abstract_device", None)
  devices = getattr(mesh, "devices", None)
  return devices.flat[0] if devices is not None and getattr(devices, "size", 0) > 0 else None


def is_tpu_mesh(mesh) -> bool:
  """Returns whether `mesh` targets TPU devices (including TPU AoT abstract meshes)."""
  dev = first_mesh_device(mesh)
  return dev is not None and getattr(dev, "platform", None) == "tpu"


def mesh_uses_fsdp(mesh) -> bool:
  """Whether any FSDP mesh axis of `mesh` spans more than one device."""
  return any(mesh.shape.get(axis, 1) > 1 for axis in sharding.FSDP_MESH_AXES)


def default_sparse_core_id(mesh) -> int | None:
  """SparseCore ID to pin FSDP prefetch collectives to on `mesh`, or None to leave unpinned."""
  if not is_tpu_mesh(mesh):
    return None
  dev = first_mesh_device(mesh)
  device_kind = getattr(dev, "device_kind", "").lower()
  if any(tag in device_kind for tag in ("7x", "tpu7", "v7")):
    return 1
  return None


def register_overlap_transform(mesh):
  """Registers the max-async-overlap post-scheduler XLA transform when running on TPU."""
  if not is_tpu_mesh(mesh):
    return
  from maxtext.layers import fsdp_prefetch_overlap_transform  # pylint: disable=import-outside-toplevel

  fsdp_prefetch_overlap_transform.register_transform(platforms="tpu")


def on_sparse_core(fn, core_id, x=None):
  """Runs `fn` in a SparseCore `compute_on` region pinned to SparseCore `core_id` (`fn` itself if None)."""
  if core_id is None or core_id < 0:
    return fn
  if x is not None and (x.ndim < 2 or x.shape[-1] < 128):
    # Vectors and narrow weights (e.g. norm scales) need reshapes the SparseCore compiler does not
    # support inside the region; leave those collectives to XLA.
    return fn
  from jax.experimental.compute_on import compute_on  # pylint: disable=import-outside-toplevel

  return compute_on(
      fn,
      compute_type="tpu_sparsecore",
      out_memory_spaces=jax.memory.Space.Device,
      compiler_options={"sparse_core_config": {"core_ids": [core_id]}},
  )


def extra_batch_axes(mesh, spec, ax, candidate_axes=DEFAULT_BATCH_AXES):
  """`candidate_axes` (of size > 1) that `spec` neither shards over nor lists in FSDP axes `ax`."""
  used = {a for entry in spec for a in ((entry,) if isinstance(entry, str) else (entry or ()))}
  return tuple(a for a in candidate_axes if mesh.shape.get(a, 1) > 1 and a not in used and a not in ax)


def expected_unreduced_axes(mesh, src_spec, fsdp_axes, candidate_axes=DEFAULT_BATCH_AXES):
  return frozenset(fsdp_axes) | frozenset(extra_batch_axes(mesh, src_spec, fsdp_axes, candidate_axes=candidate_axes))


def fsdp_dims(ndim, mesh, src_spec):
  """Returns `(dim_idx, fsdp_axes)` pairs for `src_spec`, or None if any FSDP axes are non-minor-most."""
  spec = tuple(src_spec) + (None,) * (ndim - len(tuple(src_spec)))
  dims = []
  for i, entry in enumerate(spec):
    axes = () if entry is None else (tuple(entry) if isinstance(entry, (tuple, list)) else (entry,))
    axes = tuple(a for a in axes if mesh.shape[a] > 1)
    fsdp = sharding.fsdp_axes_for_dim(axes)
    if not fsdp:
      continue
    if axes[len(axes) - len(fsdp) :] != fsdp:
      return None
    dims.append((i, fsdp))
  return dims


def sparse_core_all_gather(x, ax_name, dim, sparse_core_id, *, to=None, on_sparse_core_fn=None):
  """All-gathers `x` over `ax_name` along `dim`, pinning to `sparse_core_id` when set."""
  sc_fn = on_sparse_core if on_sparse_core_fn is None else on_sparse_core_fn
  ag_kwargs = {"axis": dim, "tiled": True}
  if to is not None:
    ag_kwargs["to"] = to
  if sparse_core_id is None or sparse_core_id < 0 or x.ndim < 2:
    return jax.lax.all_gather(x, ax_name, **ag_kwargs)
  if dim != 0:
    x = jnp.moveaxis(x, dim, 0)
    ag_kwargs["axis"] = 0
  orig_last = x.shape[-1]
  pad_last = 128 - orig_last if orig_last < 128 else 0
  if pad_last:
    x = jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, pad_last)])
  row_major = Layout(tuple(range(x.ndim)))

  def _ag(t):
    t = with_layout_constraint(t, row_major)
    out = jax.lax.all_gather(t, ax_name, **ag_kwargs)
    return with_layout_constraint(out, row_major)

  x = sc_fn(_ag, sparse_core_id, x)(x)
  if pad_last:
    x = jax.lax.slice_in_dim(x, 0, orig_last, axis=-1)
  if dim != 0:
    x = jnp.moveaxis(x, 0, dim)
  return x


def explicit_fsdp_all_gather(
    w,
    mesh,
    src_spec,
    gathered_spec,
    reduced=False,
    sparse_core_id=None,
    dcn_axes=frozenset(),
    candidate_batch_axes=DEFAULT_BATCH_AXES,
    on_sparse_core_fn=None,
):
  """All-gathers `w` over its FSDP mesh axes with an explicit `all_gather`.

  Returns None when no dimension uses FSDP or when a dimension's FSDP axes are not minor-most.
  """
  spec = tuple(src_spec) + (None,) * (w.ndim - len(tuple(src_spec)))
  dims = fsdp_dims(w.ndim, mesh, src_spec)
  if not dims:
    return None

  if reduced and len(dims) == 1:
    dim, ax = dims[0]
    sc_id = None if bool(frozenset(ax) & dcn_axes) else sparse_core_id
    gathered = tuple(gathered_spec) + (None,) * (w.ndim - len(tuple(gathered_spec)))
    # Size-1 FSDP (co-)axes (e.g. `fsdp_transpose`, `context`), which `ax` skips but `gathered_spec`
    # strips, are first resharded away so the output does not vary over replicated axes.
    in_spec = []
    for entry in spec:
      entry_axes = () if entry is None else (tuple(entry) if isinstance(entry, (tuple, list)) else (entry,))
      stripped = set(sharding.fsdp_axes_for_dim(entry_axes))
      kept = tuple(a for a in entry_axes if a not in stripped or mesh.shape[a] > 1)
      in_spec.append(kept if len(kept) > 1 else (kept[0] if kept else None))
    in_spec = jax.sharding.PartitionSpec(*in_spec)
    if tuple(in_spec) != spec:
      w = jax.sharding.reshard(w, NamedSharding(mesh, in_spec))

    extra = extra_batch_axes(mesh, in_spec, ax, candidate_axes=candidate_batch_axes)

    def gather_reduced(x):
      x = sparse_core_all_gather(
          x, ax if len(ax) > 1 else ax[0], dim, sc_id, to="reduced", on_sparse_core_fn=on_sparse_core_fn
      )
      if extra:
        x = jax.lax.pcast(x, extra if len(extra) > 1 else extra[0], to="reduced")
      return x

    return jax.shard_map(
        gather_reduced,
        mesh=mesh,
        in_specs=in_spec,
        out_specs=jax.sharding.PartitionSpec(*gathered, reduced=frozenset(ax) | frozenset(extra)),
    )(w)

  def gather_all(x):
    for i, ax in dims:
      sc_id = None if bool(frozenset(ax) & dcn_axes) else sparse_core_id
      x = sparse_core_all_gather(x, ax if len(ax) > 1 else ax[0], i, sc_id, on_sparse_core_fn=on_sparse_core_fn)
    return x

  return jax.shard_map(
      gather_all, mesh=mesh, in_specs=jax.sharding.PartitionSpec(*spec), out_specs=gathered_spec, check_vma=False
  )(w)
