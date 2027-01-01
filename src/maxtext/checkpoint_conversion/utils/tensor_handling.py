# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tensor handling utility functions for checkpoint conversion."""

import functools
from functools import partial
import math
import re
from typing import Any, Callable, List
import jax
from jax.experimental import multihost_utils
import jax.numpy as np
import numpy

# An all-gather puts a copy of the whole array on every device, so larger arrays are gathered in slices of at most
# this many bytes along the leading axis.
_MAX_GATHER_BYTES = 1 << 30

# Part of the error JAX raises when NumPy reads a `jax.Array` with shards on other hosts.
_NON_ADDRESSABLE_ERROR = "non-addressable"

# Variable collections besides `params` that param mappings name as a key prefix (DeepSeek MoE gate bias and
# hash-routing table).
VARIABLE_COLLECTIONS = ("MoEBiasVar", "Tid2EidVar")


def is_variable_collection_key(mt_key) -> bool:
  """Returns True if a MaxText key, or the first key of a composite key, names a leaf of `VARIABLE_COLLECTIONS`."""
  key_str = mt_key[0] if isinstance(mt_key, tuple) else mt_key
  return key_str.partition("-")[0] in VARIABLE_COLLECTIONS


_UNROLLED_LAYER_KEY = re.compile(r"(^|-)decoder-layers_\d+-")


def is_unrolled_layer_key(mt_key: str | tuple[str, ...]) -> bool:
  """Whether `mt_key` names a single unrolled decoder layer (`...-decoder-layers_{i}-...`).

  With scan_layers=True, models that unroll some layers (e.g. Kimi-K3's prefix/suffix
  around its scanned cycles) keep per-layer `layers_{i}` keys. Such a key holds one layer,
  so a list of HF keys mapped to it is not a layer stack: it is an expert stack, on axis 0
  exactly as in the unscanned layout.
  """
  if isinstance(mt_key, tuple):
    mt_key = mt_key[0] if mt_key else ""
  return bool(_UNROLLED_LAYER_KEY.search(mt_key))


def single_stack_axis(mt_key, config, target_shape) -> int:
  """Returns the axis of a MaxText weight along which a 1D list of HF tensors is stacked.

  With `scan_layers`, layers are stacked along `param_scan_axis`, or along axis 0 if the weight has no such
  axis (e.g. the Llama 3.1 FP8 per-layer `kernel_scale`, shape `(num_layers,)`). Experts are stacked along
  axis 0: those of an unscanned MoE layer, including one outside the scanned stack (e.g. the DeepSeek-V4
  prefix layers `layers_0`..), those of `VARIABLE_COLLECTIONS`, and those of an unrolled `layers_{i}` key
  (e.g. Kimi-K3's prefix/suffix layers around its scanned cycles; see `is_unrolled_layer_key`). The layers of a
  scanned segment (DeepSeek-V4.1's `segments_<k>-layers_<j>`) do have a layer axis.

  Args:
    mt_key: The MaxText key, or a tuple of keys for a composite key.
    config: The MaxText config.
    target_shape: The shape of the stacked MaxText weight.
  """
  key_str = mt_key[0] if isinstance(mt_key, tuple) else mt_key
  is_unscanned_moe = "MoeBlock" in key_str and not any(
      s in key_str for s in ("scanned_blocks", "moe_layers-", "decoder-layers-", "decoder-segments_")
  )
  if not config.scan_layers or is_unscanned_moe or is_variable_collection_key(mt_key) or is_unrolled_layer_key(mt_key):
    return 0
  return config.param_scan_axis if len(target_shape) > config.param_scan_axis else 0


def apply_hook_fns(weight, target_shape, hook_fns):
  """Apply hook functions, essential for to_maxtext and to_huggingface"""
  # If hook is unsepecified, use identity
  if hook_fns is None:
    return weight
  if not isinstance(hook_fns, list):
    hook_fns = [hook_fns]
  # Apply a list of hooks, be careful of order
  for hook_fn in hook_fns:
    weight = hook_fn(weight, target_shape)
  return weight


def _spans_other_hosts(weight) -> bool:
  """Returns True if `weight`, or any tensor in a tuple of them, has shards on other hosts."""
  weights = weight if isinstance(weight, tuple) else (weight,)
  return any(isinstance(w, jax.Array) and not w.is_fully_addressable for w in weights)


def _gather_in_slices(weight, gather_fn, max_bytes=_MAX_GATHER_BYTES):
  """Gathers `weight` with `gather_fn`, in slices along the leading axis if it is larger than `max_bytes`.

  Each slice is gathered to every host and copied to host memory before the next one, so the copy on every
  device stays at most `max_bytes` (e.g. 8.6 GB qwen3.5-397b expert weights do not fit in one TPU's HBM).
  """
  if weight.ndim == 0 or weight.shape[0] < 2 or weight.nbytes <= max_bytes:
    return gather_fn(weight)
  rows = max(1, weight.shape[0] * max_bytes // weight.nbytes)
  return numpy.concatenate(
      [numpy.asarray(gather_fn(weight[i : i + rows])) for i in range(0, weight.shape[0], rows)], axis=0
  )


def _gather_to_host(weight):
  """Gathers `weight`, or each tensor in a tuple of them, into a full NumPy array on every host."""
  if isinstance(weight, tuple):
    return tuple(_gather_to_host(w) for w in weight)
  if isinstance(weight, jax.Array) and not weight.is_fully_addressable:
    return _gather_in_slices(weight, partial(multihost_utils.process_allgather, tiled=True))
  return weight


def _apply_hook_fns_any_host(weight, target_shape, hook_fns):
  """Applies hook functions to a weight that may be sharded across hosts.

  Many hooks use NumPy, which cannot read a `jax.Array` with shards on other hosts. If a hook fails with
  that error, the weight is gathered to every host and the hooks are applied again. Every host loads the
  same tensors in the same order, so all hosts take the fallback together, as the gather requires. Other
  errors, which may come from one host alone (e.g. out of memory), are raised without the gather.
  """
  try:
    return apply_hook_fns(weight, target_shape, hook_fns)
  except RuntimeError as e:
    if _NON_ADDRESSABLE_ERROR not in str(e) or not _spans_other_hosts(weight):
      raise
    return apply_hook_fns(_gather_to_host(weight), target_shape, hook_fns)


def _device_put(array, sharding, delete_input=False):
  """Places `array` with `sharding`.

  A host array, such as a NumPy hook result after the gather fallback, is placed shard by shard with
  `jax.make_array_from_callback`, since every host holds all of it. `jax.device_put` would first all-gather it
  across hosts on device to check that all hosts hold the same value, which needs the array's size times the
  number of hosts in HBM. A `jax.Array` goes to `_reshard`, with `delete_input`.
  """
  if not isinstance(array, jax.Array) and not getattr(sharding, "is_fully_addressable", True):
    return jax.make_array_from_callback(array.shape, sharding, lambda index: array[index])
  return _reshard(array, sharding, delete_input=delete_input)


def _get_hf_tensor(tensor_getter_fn: Callable[[str], np.ndarray], hf_key: Any):
  """Returns the HF tensor for `hf_key`, or a tuple of tensors for a tuple of keys.

  A `None` key marks a leaf with no HF tensor (e.g. DeepSeek-V4 mHC norm scales): it returns `None`, and the
  hook builds the value, as in to_maxtext.
  """
  if hf_key is None:
    return None
  if isinstance(hf_key, tuple):
    return tuple(tensor_getter_fn(k) for k in hf_key)
  return tensor_getter_fn(hf_key)


# A reshard from the leading-axis read layout to the model's sharding can copy the whole array to every device, so an
# array larger than this is resharded in slices of at most this many bytes.
_MAX_RESHARD_BYTES = 1 << 30
# Rows that each source shard of a reshard slice is a multiple of; see `_reshard`.
_RESHARD_ROWS_PER_SHARD_MULTIPLE = 128


@functools.lru_cache(maxsize=None)
def _concatenate_fn(axis, sharding):
  return jax.jit(lambda *pieces: np.concatenate(pieces, axis=axis), out_shardings=sharding)


@functools.lru_cache(maxsize=None)
def _slice_fn(axis, length):
  """Returns a jitted function that takes `length` entries of an array along `axis` from a given start."""
  return jax.jit(lambda array, start: jax.lax.dynamic_slice_in_dim(array, start, length, axis=axis))


def _reshard(array, sharding, delete_input=False):
  """Places `array` with `sharding`; a large `jax.Array` is moved in slices along an axis `sharding` does not split.

  The read layout orders the devices by process and the model's mesh by topology. Between two device orders, XLA can
  reshard by gathering the whole array on every device: on two v5e-256 slices with data parallelism across them, the
  80-layer llama3.1-70b `wi_0` (37.6 GB) needed 70 GB per device. Slices of at most `_MAX_RESHARD_BYTES` bound that copy.

  If `delete_input` is True, the caller guarantees `array` is an intermediate that nothing else references (e.g. not a
  tensor still held in the HF state), so its device buffer is freed once placed instead of coexisting with the slices
  and the result.

  Each slice keeps `_RESHARD_ROWS_PER_SHARD_MULTIPLE` rows, or a multiple of them, on every shard `array` has along the
  sliced axis. The slices hold the same bytes either way, but XLA on TPU compiles the reshard of other lengths slowly:
  on one v5p host (4 devices), moving a (151936, 5120) bf16 embedding took 446 s with slices of 104857 rows, which do
  not divide over the 4 shards and are copied to every device, 108 s with 104856 rows (26214 per shard) and 1.3 s with
  104448 rows (26112 per shard). Shards of a multiple of 8 rows were fast, and of 4 rows or fewer were not.

  If `array` is not split along the sliced axis (a stack of layers or experts), the start of a slice is passed as an
  argument (`_slice_fn`), so all slices of one length share one compiled program. With the start as a constant, XLA
  compiles one program per slice: on 64 v5e hosts the 256 slices of the stacked DeepSeek-V3 `wo` took 119 s to
  compile, and take 0.5 s with one program. An array split along the sliced axis keeps constant starts, which let
  XLA keep each slice split over the devices.
  """
  axis = None
  if (
      isinstance(array, jax.Array)
      and array.nbytes > _MAX_RESHARD_BYTES
      and hasattr(sharding, "spec")
      and array.sharding != sharding
  ):
    spec = list(sharding.spec) + [None] * (array.ndim - len(sharding.spec))
    axis = next((i for i, axis_spec in enumerate(spec) if axis_spec is None and array.shape[i] > 1), None)
  if axis is None:
    res = jax.device_put(array, sharding)
    if delete_input:
      _delete_inputs(res, (array,))
    return res
  size = array.shape[axis]
  step = max(1, size * _MAX_RESHARD_BYTES // array.nbytes)
  num_shards = size // array.sharding.shard_shape(array.shape)[axis]
  for unit in (num_shards * _RESHARD_ROWS_PER_SHARD_MULTIPLE, num_shards):
    if step > unit:
      step -= step % unit
      break
  pieces = []
  for start in range(0, size, step):
    length = min(step, size - start)
    if num_shards == 1:
      piece = _slice_fn(axis, length)(array, numpy.int32(start))
    else:
      piece = jax.lax.slice_in_dim(array, start, start + length, axis=axis)
    pieces.append(jax.device_put(piece, sharding))
  if delete_input:
    _delete_inputs(pieces, (array,))
  return _concatenate_pieces(pieces, axis, sharding)


def _buffer_pointers(array) -> set | None:
  """The device buffer addresses of `array`'s addressable shards, or None if they cannot be read."""
  try:
    return {shard.data.unsafe_buffer_pointer() for shard in array.addressable_shards}
  except Exception:  # pylint: disable=broad-exception-caught
    return None


def _shares_buffer(array, sources) -> bool:
  """Returns True if `array` is, or shares a device buffer with, any live `jax.Array` in `sources` (or if unknown)."""
  if not isinstance(array, jax.Array) or array.is_deleted():
    return False
  srcs = [
      s
      for s in (sources if isinstance(sources, (list, tuple)) else (sources,))
      if isinstance(s, jax.Array) and not s.is_deleted()
  ]
  if not srcs:
    return False
  if any(array is s for s in srcs):
    return True
  ptrs = _buffer_pointers(array)
  if ptrs is None:
    return True
  for s in srcs:
    s_ptrs = _buffer_pointers(s)
    if s_ptrs is None or (ptrs & s_ptrs):
      return True
  return False


def _delete_inputs(results, inputs) -> None:
  """Frees the device buffers of `inputs`, intermediates nothing else holds, once `results` are computed.

  `results` is an array or a list of them. An input that is a result, or shares a buffer with one (e.g.
  `jax.device_put` of an array already in place returns an array on the same buffer), is kept, and so is every
  input when the buffers cannot be compared.
  """
  inputs = [x for x in inputs if isinstance(x, jax.Array) and not x.is_deleted()]
  if not inputs:
    return
  results = [
      r
      for r in (results if isinstance(results, (list, tuple)) else [results])
      if isinstance(r, jax.Array) and not r.is_deleted()
  ]
  jax.block_until_ready(results)
  kept = set()
  for r in results:
    pointers = _buffer_pointers(r)
    if pointers is None:
      return
    kept |= pointers
  for x in inputs:
    if x.is_deleted() or any(x is r for r in results):
      continue
    pointers = _buffer_pointers(x)
    if pointers is not None and not kept & pointers:
      x.delete()


def _concatenate_pieces(pieces, axis, sharding):
  """Concatenates `pieces`, each placed with `sharding`, along `axis`, two at a time.

  One jitted concatenate of many pieces can take several times its result in XLA temporaries: gpt-oss-120b scanned
  asked for 200 GiB per device to join the slices of its 76 GB composite expert leaf on 8 TPU devices, and XLA on CPU
  reports 4x the result for 43 slices but none for 2 to 8. Concatenating pairs keeps the peak at the pieces plus the
  result, and each pair's inputs are freed as soon as the pair is joined.
  """
  pieces = list(pieces)
  while len(pieces) > 1:
    merged = []
    for i in range(0, len(pieces) - 1, 2):
      pair = _concatenate_fn(axis, sharding)(pieces[i], pieces[i + 1])
      _delete_inputs(pair, (pieces[i], pieces[i + 1]))
      pieces[i] = pieces[i + 1] = None
      merged.append(pair)
    if len(pieces) % 2:
      merged.append(pieces[-1])
    pieces = merged
  return pieces[0]


def _split_over_all_devices(tensor) -> bool:
  """Returns True if `tensor` is a `jax.Array` split over all devices, with no copies.

  Such a tensor is stacked as read and resharded once with its whole stack. Resharding each tensor alone
  costs one collective per tensor: an all-to-all if the hook transposes the split axis (e.g. MoE `wi_0`),
  about 0.1 s each on two v5e-256 slices, or 25 min for the 15k `wi_0` tensors of DeepSeek-V3.
  """
  if not isinstance(tensor, jax.Array):
    return False
  num_devices = len(tensor.sharding.device_set)
  shard_size = math.prod(tensor.sharding.shard_shape(tensor.shape))
  return num_devices == jax.device_count() and shard_size * num_devices == tensor.size


def nesting_depth(hf_source_keys: Any) -> int:
  """Counts how many axes a (possibly nested) list of HF keys stacks over.

  Only ``list`` nesting counts: a ``tuple`` of HF keys is the composite-key
  convention (several HF tensors combined into one MaxText leaf by a hook), not
  a stacking axis.
  """
  depth = 0
  while isinstance(hf_source_keys, list):
    depth += 1
    hf_source_keys = hf_source_keys[0]
  return depth


def stacked_axes(mt_key: str | tuple[str, ...], config, depth: int) -> tuple:
  """Returns where each of the ``depth`` stacked axes lands in the MaxText tensor.

  The outer-to-inner ordering of the returned axes matches the outer-to-inner
  nesting of the HF key list. Three layouts occur:

  * MoE expert stacking -- ``(experts, layers, ...)``: every stacked axis is
    leading, so the axes are ``0, 1, ...``.
  * A nested block scan (``...-local_layers-...``, used by gemma4 and
    qwen3-next): the block's local layers are an inner scan nested inside the
    outer block scan, so ``(blocks, local)`` sit at
    ``(param_scan_axis, param_scan_axis + 1)`` rather than at the leading axes.
    A remainder block (``layers_remainder-local_layers-...``) is not inside the
    block scan, so its local layers stack like any other scanned layers.
  * A nested block scan whose weights are *also* expert-stacked (qwen3-next's
    routed experts): the expert axis still leads, giving
    ``(0, param_scan_axis, param_scan_axis + 1)``.
  """
  if isinstance(mt_key, tuple) and mt_key:
    mt_key = mt_key[0]
  if isinstance(mt_key, str) and "-local_layers" in mt_key and "layers_remainder-" not in mt_key:
    param_scan_axis = config.param_scan_axis
    nested_axes = (param_scan_axis, param_scan_axis + 1)
    if depth == 2:
      return nested_axes
    if param_scan_axis == 0:
      # Both scan axes would then sit in front of the expert axis, which no longer leads.
      raise ValueError(f"{mt_key}: expert-stacked weights in a nested block scan need param_scan_axis >= 1.")
    return (0,) + nested_axes
  return tuple(range(depth))


def slice_shape(target_shape: tuple, axes: tuple) -> tuple:
  """Returns ``target_shape`` with the stacked ``axes`` removed.

  Hook functions operate on a single un-stacked slice, so they need this shape
  rather than the shape of the fully assembled tensor.
  """
  return tuple(dim for i, dim in enumerate(target_shape) if i not in set(axes))


def _full_spec(sharding, ndim: int) -> list:
  """Returns the partition spec of `sharding` with one entry per axis of an `ndim`-rank array.

  A `PartitionSpec` may be shorter than the array rank; the missing trailing axes are replicated.
  """
  spec = list(sharding.spec)
  return spec + [None] * (ndim - len(spec))


def composite_target_leaf(leaves: List[Any]) -> Any:
  """Returns the target for a composite MaxText key: its leaves stacked along a new last axis.

  The hook for a composite MaxText key returns the leaves stacked along the last axis, so the stacked
  tensor is loaded as one target and then split. The new axis is replicated.
  """
  leaf = leaves[0]
  if not hasattr(leaf, "sharding"):
    return tuple(leaf) + (len(leaves),)
  sharding = leaf.sharding
  if hasattr(sharding, "spec"):
    spec = jax.sharding.PartitionSpec(*_full_spec(sharding, len(leaf.shape)), None)
    sharding = jax.sharding.NamedSharding(sharding.mesh, spec)
  return jax.ShapeDtypeStruct(shape=tuple(leaf.shape) + (len(leaves),), dtype=leaf.dtype, sharding=sharding)


def composite_hook_fn(hook_fns: Any, num_leaves: int) -> Callable:
  """Wraps the hook of a composite MaxText key to take the stacked shape from `composite_target_leaf`.

  Composite hooks expect one target shape per leaf, as `to_maxtext` passes them.
  """

  def hook(weight, target_shape):
    return apply_hook_fns(weight, [tuple(target_shape[:-1])] * num_leaves, hook_fns)

  return hook


def _binary_chunked_stack(tensors: List[np.ndarray], axis: int, delete_inputs: bool = False) -> np.ndarray:
  """Stacks JAX arrays along axis by binary division to limit memory usage from JAX compiler."""
  if not tensors:
    raise ValueError("Cannot stack empty list of tensors.")
  if len(tensors) == 1:
    res = np.expand_dims(tensors[0], axis=axis)
    if delete_inputs:
      _delete_inputs(res, tensors)
    return res
  if len(tensors) == 2:
    res = np.stack(tensors, axis=axis)
    if delete_inputs:
      _delete_inputs(res, tensors)
    return res

  mid = len(tensors) // 2
  left = _binary_chunked_stack(tensors[:mid], axis=axis, delete_inputs=delete_inputs)
  right = _binary_chunked_stack(tensors[mid:], axis=axis, delete_inputs=delete_inputs)
  res = np.concatenate([left, right], axis=axis)
  # `left` and `right` are this function's own stacks.
  _delete_inputs(res, (left, right))
  return res


def _split_parts(tensor, num_parts: int, keep=()) -> list:
  """Returns the `num_parts` leaves of a composite hook output, which stacks them along its last axis.

  With `num_parts` 0 the tensor is not composite and is returned alone. The composite output is freed once its parts
  exist, unless it is or shares a buffer with an array in `keep` (e.g. an HF tensor the HF state still holds).
  """
  if not num_parts:
    return [tensor]
  parts = [tensor[..., i] for i in range(num_parts)]
  if not _shares_buffer(tensor, keep):
    _delete_inputs(parts, (tensor,))
  return parts


def _cast_and_free(array, dtype):
  """`array.astype(dtype)`, freeing `array` when the cast made a copy."""
  cast = array.astype(dtype)
  if cast is not array:
    _delete_inputs(cast, (array,))
  return cast


def _build_multi_axis_stacked_tensor(
    hf_source_keys: List[Any],
    tensor_getter_fn: Callable[[str], np.ndarray],
    hook_fns: Any,
    target_leaf: Any,
    config,
    mt_key: str | tuple[str, ...] = "",
    num_parts: int = 0,
) -> Any:
  """Builds a MaxText tensor by stacking HF weights along several axes, in place on device.

  ``hf_source_keys`` is nested one level per stacked axis, outermost first (see
  ``nesting_depth``), and ``stacked_axes`` decides where those axes land in the
  target: leading for MoE expert stacking, or at ``param_scan_axis`` and beyond
  for a nested block scan.

  With ``num_parts`` > 0, ``hook_fns`` is the hook of a composite key (see ``composite_hook_fn``) and
  ``target_leaf`` is one of its leaves: each HF slice is split into its ``num_parts`` leaves right after the hook,
  each leaf is stacked on its own, and the list of leaves is returned. The stacked composite never exists, so its
  leaves are not sliced out of it while it still holds them all (qwen3.5-397b-a17b scanned on 16 devices ran out
  of HBM there).
  """
  if hasattr(target_leaf, "sharding"):
    target_shape = target_leaf.shape
    target_sharding = target_leaf.sharding
    target_dtype = target_leaf.dtype
  else:
    target_shape = target_leaf
    target_sharding = None
    target_dtype = target_leaf.dtype if hasattr(target_leaf, "dtype") else np.float32

  depth = nesting_depth(hf_source_keys)
  axes = stacked_axes(mt_key, config, depth)
  mt_slice_shape = slice_shape(target_shape, axes)
  hook_shape = mt_slice_shape + (num_parts,) if num_parts else mt_slice_shape
  num_outputs = max(1, num_parts)

  # Pre-derive the compatible sharding specs to avoid rank mismatches. The tensor
  # is assembled with its stacked axes leading and only moved into place at the
  # end, so level ``l`` carries the specs of the axes not yet stacked, followed by
  # the specs of the slice itself.
  target_spec = (
      _full_spec(target_sharding, len(target_shape))
      if target_sharding is not None and hasattr(target_sharding, "spec")
      else None
  )

  def sharding_at(level):
    if target_spec is None:
      return target_sharding
    stacked_spec = [target_spec[axis] for axis in axes[level:]]
    slice_spec = [spec for i, spec in enumerate(target_spec) if i not in set(axes)]
    return jax.sharding.NamedSharding(target_sharding.mesh, jax.sharding.PartitionSpec(*stacked_spec, *slice_spec))

  def gather(keys, level):
    """Returns the tensors (one per leaf) for `keys`, and whether they are still in the read layout."""
    if level == depth:
      # A tuple of keys is a composite HF source that the hook fuses into one leaf.
      hf_tensor = _get_hf_tensor(tensor_getter_fn, keys)
      tensors = _split_parts(_apply_hook_fns_any_host(hf_tensor, hook_shape, hook_fns), num_parts, hf_tensor)
      del hf_tensor
      as_read = all(_split_over_all_devices(t) for t in tensors)
    else:
      subs = [gather(sub, level + 1) for sub in keys]
      as_read = all(sub_as_read for _, sub_as_read in subs)
      sub_tensors = [sub for sub, _ in subs]
      del subs
      tensors = []
      for i in range(num_outputs):
        column = [sub[i] for sub in sub_tensors]
        for sub in sub_tensors:
          sub[i] = None
        # Leaf-level tensors are composite parts (new arrays) or may be HF tensors the HF state still holds.
        tensors.append(_binary_chunked_stack(column, axis=0, delete_inputs=bool(num_parts) or level + 1 < depth))
        del column
      del sub_tensors
    # A stack of tensors split over all devices stays as read until the final reshard. `sharding_at` leaves out
    # the target's sharding of the axes not stacked yet, so placing an inner stack with it copies the stack across
    # those mesh axes: with ici_expert_parallelism=16, the DeepSeek-V3 experts took 16 times their final size on
    # each device.
    if as_read:
      return tensors, True
    if target_sharding is not None and level > 0:
      # Below the leaf level a tensor is a stack built here; at the leaf level it may be the HF tensor itself.
      free = bool(num_parts) or level < depth
      tensors = [_device_put(t, sharding_at(level), delete_input=free) for t in tensors]
    return tensors, False

  stacked = gather(hf_source_keys, 0)[0]
  results = []
  for i in range(num_outputs):
    stacked_array = _cast_and_free(stacked[i], target_dtype)
    stacked[i] = None
    if axes != tuple(range(depth)):
      moved = np.moveaxis(stacked_array, tuple(range(depth)), axes)
      if moved is not stacked_array:
        _delete_inputs(moved, (stacked_array,))
      stacked_array = moved
    if target_sharding is not None:
      stacked_array = _reshard(stacked_array, target_sharding, delete_input=True)
    results.append(stacked_array)
    del stacked_array
  return results if num_parts else results[0]


def _build_single_axis_stacked_tensor(
    hf_source_keys: List[str],
    tensor_getter_fn: Callable[[str], np.ndarray],
    hook_fns: Any,
    target_leaf: Any,
    config,
    mt_key: Any = "",
    num_parts: int = 0,
) -> Any:
  """Builds a MaxText tensor by stacking HF weights along a single axis directly in place on device.

  ``num_parts`` builds the leaves of a composite key one by one, as in ``_build_multi_axis_stacked_tensor``.
  """
  if hasattr(target_leaf, "sharding"):
    target_shape = target_leaf.shape
    target_sharding = target_leaf.sharding
    target_dtype = target_leaf.dtype
  else:
    target_shape = target_leaf
    target_sharding = None
    target_dtype = target_leaf.dtype if hasattr(target_leaf, "dtype") else np.float32

  axis_to_stack = single_stack_axis(mt_key, config, target_shape)

  # The hook function needs the shape of an individual slice, not the full stacked tensor.
  # We calculate it by removing the stacking dimension from the final target shape.
  mt_slice_shape_list = list(target_shape)
  del mt_slice_shape_list[axis_to_stack]
  mt_slice_shape = tuple(mt_slice_shape_list)
  hook_shape = mt_slice_shape + (num_parts,) if num_parts else mt_slice_shape
  num_outputs = max(1, num_parts)

  if target_sharding is not None and hasattr(target_sharding, "spec"):
    spec_list = _full_spec(target_sharding, len(target_shape))
    del spec_list[axis_to_stack]
    slice_sharding = jax.sharding.NamedSharding(target_sharding.mesh, jax.sharding.PartitionSpec(*spec_list))
  else:
    slice_sharding = target_sharding

  tensors_to_stack = [[] for _ in range(num_outputs)]
  for hf_key_single in hf_source_keys:
    hf_tensor = _get_hf_tensor(tensor_getter_fn, hf_key_single)
    processed = _split_parts(_apply_hook_fns_any_host(hf_tensor, hook_shape, hook_fns), num_parts, hf_tensor)
    for i, processed_hf_tensor in enumerate(processed):
      if target_sharding is not None and not _split_over_all_devices(processed_hf_tensor):
        # Only an intermediate that does not share an HF buffer may be freed; the HF state may still hold it.
        processed_hf_tensor = _device_put(
            processed_hf_tensor, slice_sharding, delete_input=not _shares_buffer(processed_hf_tensor, hf_tensor)
        )
      tensors_to_stack[i].append(processed_hf_tensor)
    del hf_tensor, processed

  results = []
  for i in range(num_outputs):
    column, tensors_to_stack[i] = tensors_to_stack[i], None
    stacked_array = _binary_chunked_stack(column, axis=axis_to_stack, delete_inputs=bool(num_parts))
    del column
    stacked_array = _cast_and_free(stacked_array, target_dtype)
    if target_sharding is not None:
      stacked_array = _reshard(stacked_array, target_sharding, delete_input=True)
    results.append(stacked_array)
    del stacked_array
  return results if num_parts else results[0]


def get_hf_loading_function(
    hf_source_keys_or_key, tensor_getter, hook_fn, mt_target_leaf, config, mt_key="", num_parts=0
):
  """Returns a function that builds one MaxText weight from its HF tensors.

  The function takes no arguments. If `mt_target_leaf` has a sharding, the weight is returned in the
  leaf's dtype and sharding.

  Args:
    hf_source_keys_or_key: A single HF key, or a list of HF keys to stack, nested once per stacked
      axis.
    tensor_getter: A function that returns the HF tensor for a key.
    hook_fn: A hook function, or a list of them, applied to each HF tensor. None means no hook.
    mt_target_leaf: The target leaf, for example a `jax.ShapeDtypeStruct` with a sharding.
    config: The MaxText config.
    mt_key: The MaxText parameter key, used to place the axes of nested block scans.
    num_parts: For a stacked (list) source of a composite key, its number of leaves: `hook_fn` is then the
      composite hook, `mt_target_leaf` one of the leaves, and the function returns the list of leaves, each
      stacked on its own (see `_build_multi_axis_stacked_tensor`).
  """
  if not isinstance(hf_source_keys_or_key, list):
    # Case 1: Single hf key (str), or a tuple of keys that the hook fuses into one leaf
    def _loader(getter, key, leaf, hook):
      has_sharding = hasattr(leaf, "sharding")
      raw = _get_hf_tensor(getter, key)
      array = _apply_hook_fns_any_host(raw, leaf.shape if has_sharding else leaf, hook)
      if not has_sharding:
        return array
      # Cast to the target dtype, as the stacked cases do. Otherwise a bf16 checkpoint stays bf16
      # even when weight_dtype is float32.
      cast = array.astype(leaf.dtype)
      if cast is not array and not _shares_buffer(array, raw):
        _delete_inputs(cast, (array,))
      # Without a copy in the hook or cast, `cast` shares an HF buffer, which the HF state may still hold.
      return _device_put(cast, leaf.sharding, delete_input=not _shares_buffer(cast, raw))

    return partial(
        _loader,
        tensor_getter,
        hf_source_keys_or_key,
        mt_target_leaf,
        hook_fn,
    )
  # Stacked mapping
  elif not isinstance(hf_source_keys_or_key[0], list):
    # Case 2 or 3: Single-Axis Stacked hf keys (un-nested list)
    return partial(
        _build_single_axis_stacked_tensor,
        hf_source_keys_or_key,
        tensor_getter,
        hook_fn,
        mt_target_leaf,
        config,
        mt_key,
        num_parts=num_parts,
    )
  else:
    # isinstance(hf_source_keys_or_key[0], list)
    # Case 4: Multi-Axis Stacked hf keys (nested list)
    return partial(
        _build_multi_axis_stacked_tensor,
        hf_source_keys_or_key,
        tensor_getter,
        hook_fn,
        mt_target_leaf,
        config,
        mt_key,
        num_parts=num_parts,
    )
