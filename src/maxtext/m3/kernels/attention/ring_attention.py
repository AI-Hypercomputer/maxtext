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

"""2D context-parallel (Ulysses x ring) attention and the Tokamax ring kernel."""

import contextlib

import jax
from jax._src import mesh as mesh_lib  # Only for `get_concrete_mesh`, see `_concrete_mesh`.
import jax.numpy as jnp
from jax.sharding import AbstractMesh, Mesh
from jax.sharding import PartitionSpec as P

try:
  from tokamax._src.ops.splash_attention import ring_attention_kernel as tokamax_ring_attention_kernel
  from tokamax._src.ops.splash_attention import splash_attention_mask as tokamax_splash_attention_mask
except ImportError:
  from tokamax._src.ops.experimental.tpu.splash_attention import (
      ring_attention_kernel as tokamax_ring_attention_kernel,
      splash_attention_mask as tokamax_splash_attention_mask,
  )

from maxtext.m3.kernels.attention.common import (
    CONTEXT,
    BlockSizes,
    build_padding_segment_ids,
    convert_to_tokamax_splash_config,
    mesh_axis_in_spec,
    pad_data_for_flash,
    prepare_attention_mask_for_shard_map,
    reshape_data_for_flash,
    reshape_heads_to_head_dim,
    select_flash_block_sizes,
)
from maxtext.m3.kernels.attention.splash_attention import tpu_flash_attention
from maxtext.m3.kernels.attention.ulysses_attention import run_chunked_ulysses_attention
from maxtext.utils import max_logging

# Private mesh axes the Ulysses x ring kernels split the context axis into.
INTERNAL_RING_AXIS = "ring"
INTERNAL_ULYSSES_AXIS = "ulysses"


def _replace_mesh_axis(axis_spec, old_axis: str, new_axes: tuple[str, ...]):
  """Replace `old_axis` in a single PartitionSpec entry with `new_axes`."""
  if axis_spec == old_axis:
    return new_axes
  if isinstance(axis_spec, tuple):
    replacement = []
    for axis in axis_spec:
      if axis == old_axis:
        replacement.extend(new_axes)
      else:
        replacement.append(axis)
    return tuple(replacement)
  return axis_spec


def _replace_mesh_axis_names(axis_names, old_axis: str, new_axes: tuple[str, ...]):
  return jax.sharding.PartitionSpec(*(_replace_mesh_axis(axis_name, old_axis, new_axes) for axis_name in axis_names))


def _concrete_mesh(mesh: Mesh | AbstractMesh) -> Mesh:
  """`mesh`, or for an `AbstractMesh` (callers traced under `jax.jit`) the concrete mesh set by `jax.set_mesh`.

  The private (ring, ulysses) mesh reshapes the context axis of the device array, which an `AbstractMesh` does not
  carry, and JAX has no public way to read the `jax.set_mesh` mesh inside `jax.jit` (`jax.sharding.get_mesh` refuses).
  """
  if isinstance(mesh, Mesh):
    return mesh
  concrete = mesh_lib.get_concrete_mesh()
  if concrete.empty or concrete.abstract_mesh != mesh:
    raise ValueError(f"Ulysses ring attention needs the concrete mesh of {mesh}; run it under `jax.set_mesh`.")
  return concrete


def _create_internal_ulysses_ring_mesh(
    mesh: Mesh | AbstractMesh,
    ring_shards: int,
    ulysses_shards: int,
    ring_axis: str = INTERNAL_RING_AXIS,
    ulysses_axis: str = INTERNAL_ULYSSES_AXIS,
    context_axis: str = CONTEXT,
) -> Mesh:
  """Split the public context mesh axis into private ring and Ulysses axes."""
  mesh = _concrete_mesh(mesh)
  mesh_axis_names = tuple(mesh.axis_names)
  context_axis_index = mesh_axis_names.index(context_axis)
  devices = mesh.devices
  new_shape = devices.shape[:context_axis_index] + (ring_shards, ulysses_shards) + devices.shape[context_axis_index + 1 :]
  new_axis_names = (
      mesh_axis_names[:context_axis_index] + (ring_axis, ulysses_axis) + mesh_axis_names[context_axis_index + 1 :]
  )
  return Mesh(devices.reshape(new_shape), new_axis_names)


def _private_mesh_context(internal_mesh: Mesh):
  """Makes `internal_mesh` the context mesh while its `shard_map`s run.

  Under `jax.set_mesh(mesh)` a `shard_map` must use the context mesh, so the private (ring, ulysses) reshape of the
  same devices is swapped in; under the legacy `with mesh:` (no context abstract mesh) this is a no-op.
  """
  if jax.sharding.get_abstract_mesh().empty:
    return contextlib.nullcontext()
  return jax.sharding.use_abstract_mesh(internal_mesh.abstract_mesh)


def ulysses_ring_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    heads: int,
    mesh: Mesh,
    q_spec: P,
    kv_spec: P,
    flash_block_sizes: BlockSizes,
    dtype: jnp.dtype = jnp.float32,
    mask_padding_tokens: bool = True,
    residual_checkpoint_name: str | None = None,
    attention_mask: jax.Array = None,
    ulysses_axis: str = INTERNAL_ULYSSES_AXIS,
    ring_axis: str = INTERNAL_RING_AXIS,
    use_base2_exp: bool = False,
    use_experimental_scheduler: bool = False,
    ulysses_shards: int = -1,
    ulysses_attention_chunks: int = 1,
    mask_spec: P | None = None,
    out_spec: P | None = None,
    context_axis: str = CONTEXT,
) -> jax.Array:
  """2D context-parallel attention using a private Ulysses x ring mesh.

  Public configs only shard sequence on the context axis.  Internally this
  reshapes that same device axis into hidden ring and Ulysses axes, runs the
  Ulysses all-to-all over the hidden Ulysses axis, and rotates K/V over the
  hidden ring axis.

  `q_spec` / `kv_spec` / `mask_spec` / `out_spec` and `context_axis` are as in `splash_attention.tpu_flash_attention`.
  """

  if context_axis not in mesh.shape:
    raise ValueError(f"Ulysses ring attention requires mesh axis {context_axis!r}, got mesh" f" axes {mesh.shape}.")

  num_context_shards = mesh.shape[context_axis]
  num_ulysses_shards = ulysses_shards
  if num_ulysses_shards <= 0:
    raise ValueError("Ulysses ring attention requires ulysses_shards to be set from config" " or command line.")
  if num_context_shards % num_ulysses_shards != 0:
    raise ValueError(
        "Ulysses ring attention requires the requested Ulysses shard count to"
        " divide the context shard count, got"
        f" context_shards={num_context_shards} and"
        f" ulysses_shards={num_ulysses_shards}."
    )
  if heads % num_ulysses_shards != 0:
    raise ValueError(
        "Ulysses ring attention requires the number of heads to be divisible"
        f" by the requested Ulysses shard count, got heads={heads} and"
        f" ulysses_shards={num_ulysses_shards}."
    )
  num_ring_shards = num_context_shards // num_ulysses_shards
  internal_mesh = _create_internal_ulysses_ring_mesh(
      mesh,
      ring_shards=num_ring_shards,
      ulysses_shards=num_ulysses_shards,
      ring_axis=ring_axis,
      ulysses_axis=ulysses_axis,
      context_axis=context_axis,
  )
  internal_sequence_axes = (ring_axis, ulysses_axis)
  num_sequence_shards = num_context_shards

  query, orig_q_seq_len = reshape_data_for_flash(query, heads, num_sequence_shards)
  key, _ = reshape_data_for_flash(key, heads, num_sequence_shards)
  value, _ = reshape_data_for_flash(value, heads, num_sequence_shards)
  attention_mask = prepare_attention_mask_for_shard_map(attention_mask, query.shape[0], key.shape[2])
  num_heads = query.shape[1]

  block_sizes = select_flash_block_sizes(
      query,
      key,
      flash_block_sizes,
      dtype,
      "tokamax_ring",
  )

  q_axis_names = q_spec
  kv_axis_names = kv_spec
  internal_q_axis_names = _replace_mesh_axis_names(q_axis_names, context_axis, internal_sequence_axes)
  internal_kv_axis_names = _replace_mesh_axis_names(kv_axis_names, context_axis, internal_sequence_axes)
  mask_axis_names = mask_spec if mask_spec is not None else P(kv_spec[0], kv_spec[2])
  internal_mask_axis_names = _replace_mesh_axis_names(mask_axis_names, context_axis, internal_sequence_axes)
  mask_needs_ulysses_gather = mesh_axis_in_spec(internal_mask_axis_names[1], ulysses_axis)

  def wrap_ulysses_ring_attention(query, key, value, attention_mask):
    # Swap sharding: each device gives up a slice of heads and gathers
    # a slice of sequence, so the local kernel sees the full sequence.
    query = jax.lax.all_to_all(query, axis_name=ulysses_axis, split_axis=1, concat_axis=2, tiled=True)
    key = jax.lax.all_to_all(key, axis_name=ulysses_axis, split_axis=1, concat_axis=2, tiled=True)
    value = jax.lax.all_to_all(value, axis_name=ulysses_axis, split_axis=1, concat_axis=2, tiled=True)
    if attention_mask is not None and mask_needs_ulysses_gather:
      attention_mask = jax.lax.all_gather(attention_mask, axis_name=ulysses_axis, axis=1, tiled=True)

    uses_fused_kernel = block_sizes.use_fused_bwd_kernel
    block_q_sizes = (block_sizes.block_q, block_sizes.block_q_dkv)
    block_kv_sizes = (block_sizes.block_kv, block_sizes.block_kv_dkv)
    if uses_fused_kernel:
      block_q_sizes += (block_sizes.block_q_dkv,)
      block_kv_sizes += (block_sizes.block_kv_dkv,)
    else:
      block_q_sizes += (block_sizes.block_q_dq,)
      block_kv_sizes += (block_sizes.block_kv_dq,)

    block_q = max(*block_q_sizes)
    query, kv_size, query_seq_len = pad_data_for_flash(query, heads, block_q)
    block_kv = max(*block_kv_sizes)
    key, _, key_seq_len = pad_data_for_flash(key, heads, block_kv)
    value, _, _ = pad_data_for_flash(value, heads, block_kv)

    q_padded_len = query.shape[2]
    kv_padded_len = key.shape[2]
    total_kv_len = kv_padded_len * num_ring_shards

    # Mask q/kv padding via segment ids, same as the tokamax_ring kernel.
    # Padding-only IDs are identical per shard; explicit KV masks rotate.
    segment_ids = build_padding_segment_ids(
        query_seq_len,
        q_padded_len,
        key_seq_len,
        kv_padded_len,
        attention_mask,
        tokamax_ring_attention_kernel.SegmentIds,
    )

    if not mask_padding_tokens and attention_mask is None:
      segment_ids = None

    mask = tokamax_splash_attention_mask.FullMask(_shape=(q_padded_len, total_kv_len))

    splash_kernel = tokamax_ring_attention_kernel.make_ring_attention(
        mask=mask,
        is_mqa=False,
        config=convert_to_tokamax_splash_config(
            block_sizes,
            residual_checkpoint_name=residual_checkpoint_name,
            use_base2_exp=use_base2_exp,
            use_experimental_scheduler=use_experimental_scheduler,
        ),
        save_residuals=False,
        ring_axis=ring_axis,
        kv_seq_shards=num_ring_shards,
        # The Tokamax ring kernel always rotates the KV segment ids with K/V (a no-op for padding-only IDs).
    )
    segment_ids_in_axes = 0 if attention_mask is not None else None
    vmapped_splash = jax.vmap(splash_kernel, in_axes=(0, 0, 0, segment_ids_in_axes))
    attention_output = vmapped_splash(query, key, value, segment_ids)
    attention_output = attention_output[:, :, :query_seq_len, :kv_size].astype(query.dtype)

    # Restore original layout: head-sharded/full-sequence -> sequence-sharded/full-heads.
    attention_output = jax.lax.all_to_all(
        attention_output,
        axis_name=ulysses_axis,
        split_axis=2,
        concat_axis=1,
        tiled=True,
    )
    return attention_output

  devices_in_batch_sharding = mesh.shape["data"] * (mesh.shape["fsdp"] if "fsdp" in mesh.shape else 1)
  if not (query.shape[0] / devices_in_batch_sharding).is_integer():
    max_logging.log(
        "Warning, batch dimension should be shardable among the devices in"
        f" data and fsdp axis, batch dimension: {query.shape[0]},"
        f" devices_in_batch_sharding: {devices_in_batch_sharding}"
    )
  if attention_mask is None:
    sharded_ulysses_ring_attention = jax.shard_map(
        lambda q, k, v: wrap_ulysses_ring_attention(q, k, v, None),
        mesh=internal_mesh,
        in_specs=(
            internal_q_axis_names,
            internal_kv_axis_names,
            internal_kv_axis_names,
        ),
        out_specs=internal_q_axis_names,
        check_vma=False,
    )

    def run_ulysses_ring_attention(q, k, v):
      return sharded_ulysses_ring_attention(q, k, v)

  else:
    sharded_ulysses_ring_attention = jax.shard_map(
        wrap_ulysses_ring_attention,
        mesh=internal_mesh,
        in_specs=(
            internal_q_axis_names,
            internal_kv_axis_names,
            internal_kv_axis_names,
            internal_mask_axis_names,
        ),
        out_specs=internal_q_axis_names,
        check_vma=False,
    )

    def run_ulysses_ring_attention(q, k, v):
      return sharded_ulysses_ring_attention(q, k, v, attention_mask)

  with _private_mesh_context(internal_mesh):
    x = run_chunked_ulysses_attention(
        query,
        key,
        value,
        num_heads,
        num_ulysses_shards,
        ulysses_attention_chunks,
        run_ulysses_ring_attention,
    )
  x = jax.lax.with_sharding_constraint(x, q_axis_names)
  x = x[:, :, :orig_q_seq_len, :]
  x = reshape_heads_to_head_dim(x, out_spec)

  return x


# Kernel adapters: (q, k, v, context dict) -> output, as used by the model's kernel table.
def ulysses_ring_kernel(q, k, v, context):
  return ulysses_ring_attention(
      q,
      k * context["scale"],
      v,
      context["heads"],
      context["mesh"],
      context["q_spec"],
      context["kv_spec"],
      context["flash_block_sizes"],
      context["dtype"],
      mask_padding_tokens=context["mask_padding_tokens"],
      residual_checkpoint_name=context["residual_checkpoint_name"],
      attention_mask=context["attention_mask"],
      use_base2_exp=context["use_base2_exp"],
      use_experimental_scheduler=context["use_experimental_scheduler"],
      ulysses_shards=context["ulysses_shards"],
      ulysses_attention_chunks=context["ulysses_attention_chunks"],
      mask_spec=context.get("mask_spec"),
      out_spec=context.get("out_spec"),
      context_axis=context.get("context_axis", CONTEXT),
  )


def tokamax_ring_kernel(q, k, v, context):
  return tpu_flash_attention(
      q,
      k * context["scale"],
      v,
      context["heads"],
      context["mesh"],
      context["q_spec"],
      context["kv_spec"],
      context["flash_block_sizes"],
      context["dtype"],
      attention_kernel="tokamax_ring",
      mask_padding_tokens=context["mask_padding_tokens"],
      residual_checkpoint_name=context["residual_checkpoint_name"],
      attention_mask=context["attention_mask"],
      use_base2_exp=context["use_base2_exp"],
      use_experimental_scheduler=context["use_experimental_scheduler"],
      is_causal=context.get("is_causal", False),
      mask_spec=context.get("mask_spec"),
      out_spec=context.get("out_spec"),
      context_axis=context.get("context_axis", CONTEXT),
  )
