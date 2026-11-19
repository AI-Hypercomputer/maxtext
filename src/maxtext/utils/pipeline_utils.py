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

"""Pipeline layer wrapping a decoder layer(s). Supports circular pipelining"""

import functools

import jax
import jax.numpy as jnp
from jax.sharding import AxisType, PartitionSpec as P, reshard
from flax import nnx

from maxtext.common.common_types import ShardMode

ROUTED_MOE_MODULE_NAMES = ("MoeBlock_0", "moe_block", "routed_experts", "GptOssMlp")
DROPPED_V_SOWN_METRICS = ("selected_experts",)


def is_routed_moe_path(path) -> bool:
  """Returns True when any key in `path` names a routed MoE submodule."""
  path_keys = [str(getattr(p, "key", getattr(p, "name", p))) for p in path]
  return any(name in path_keys for name in ROUTED_MOE_MODULE_NAMES)


def get_mesh_axis_dim_indices(physical_partition_spec, axis_name="fsdp"):
  """Finds the tensor dimension index sharded across a specific physical mesh axis.

  In JAX sharding, a PartitionSpec maps tensor dimensions to physical device mesh axes.
  This utility traverses a PyTree of PartitionSpecs and returns the integer index of the
  tensor dimension that is mapped to the target `axis_name` (e.g., finding which dimension
  is FSDP-sharded to prepare for an all-gather operation).

  Args:
    physical_partition_spec: A PyTree where leaves are `jax.sharding.PartitionSpec` objects.
    axis_name: The physical mesh axis string to search for (defaults to "fsdp").

  Returns:
    A PyTree of the exact same structure where the leaves are integers representing the
    dimension index of the target axis, or -1 if the axis is not found in that spec.
  """

  def find_axis_index(pspec):
    if pspec is None:
      return -1

    for i, axis in enumerate(pspec):
      # Handle compound mesh axes (e.g., when a dimension is sharded over ('fsdp', 'tensor'))
      if isinstance(axis, (list, tuple)):
        if axis_name in axis:
          return i
      elif axis == axis_name:
        return i
    return -1

  return jax.tree.map(find_axis_index, physical_partition_spec)


def derive_stage_weight_partition_specs(physical_partition_spec, axes_to_remove):
  """Derives the physical partition specs for weights inside the scanned pipeline loop.

  When weights enter the inner `jax.lax.scan` loop for microbatch execution, their
  sharding requirements change. This function modifies the base weight specs by:
  1. Removing physical axes that will be all-gathered during the forward pass
     (e.g., FSDP axes, and Expert axes outside of the routed MoE block).
  2. Slicing off the first dimension `[1:]`, which typically represents the
     outer pipeline stage or layer-repeat dimension that the scan operates over.

  Args:
    physical_partition_spec: A PyTree of `PartitionSpec` objects for the full model weights.
    axes_to_remove: list of physical axes to remove.

  Returns:
    A PyTree of `PartitionSpec` objects tailored for the inner scanned execution block.
  """

  def _process_pps(path, pps):
    # Safely extract string keys from the JAX KeyPath elements to identify the layer type
    is_moe_block_0 = is_routed_moe_path(path)

    processed_pps = remove_gathered_mesh_axes(pps, is_moe_block_0, axes_to_remove=axes_to_remove)

    # Drop the first dimension (usually the 'stage' or 'layer' axis handled by the scan)
    return P(*processed_pps[1:])

  return jax.tree_util.tree_map_with_path(
      _process_pps,
      physical_partition_spec,
  )


def remove_gathered_mesh_axes(pps, is_moe_block_0, axes_to_remove):
  """Strips FSDP and specific MoE mesh axes from a PartitionSpec.

  When FSDP or Expert-sharded weights are all-gathered for computation, the resulting
  tensor is no longer sharded across those physical mesh dimensions. This function
  removes those axes from the PartitionSpec, replacing them with `None` to indicate
  replication across that mesh dimension.

  Args:
    pps: A single `jax.sharding.PartitionSpec` object.
    is_moe_block_0: Boolean indicating if the target is the routed MoE block. The 'expert'
                    mesh axis is only retained for the routed block.
    axes_to_remove: physical axes that we should remove from current physical partition axes

  Returns:
    A new `PartitionSpec` with the gathered axes removed, or the original object if it
    was not a PartitionSpec.
  """
  # Copy: the caller shares one list across all leaves; appending in place would leak "expert" into later leaves.
  axes_to_remove = list(axes_to_remove)
  if not is_moe_block_0:
    axes_to_remove.append("expert")

  if isinstance(pps, P):
    new_spec = []
    for axis in pps:
      if axis is None:
        new_spec.append(None)
      elif isinstance(axis, str):
        if axis not in axes_to_remove:
          new_spec.append(axis)
        else:
          new_spec.append(None)  # None signifies replication across the removed mesh axis
      elif isinstance(axis, (list, tuple)):
        # cp-as-ep: when 'context' is co-sharded with 'expert' on a routed-MoE dim (e.g. exp -> ['context', 'expert']),
        # it is part of expert parallelism, not a gathered axis. Stripping it would all-gather the expert weights over
        # context (2x BSW bytes) and force a collective-permute back to the ('context', 'expert') layout the MoE
        # shard_map expects.
        keep_context = is_moe_block_0 and "expert" in axis
        new_axis = [a for a in axis if a not in axes_to_remove or (keep_context and a == "context")]
        new_spec.append(tuple(new_axis))
      else:
        raise ValueError(f"Unsupported_axis_type: {type(axis)}")

    return P(*new_spec)

  return pps


def pipeline_stage_mesh(mesh, shard_mode):
  """Returns the mesh the pipeline stage layers are built with: `mesh`, with 'stage' an Auto axis under EXPLICIT.

  The stage function is vmapped over the stages. Under explicit sharding a vmap over an Explicit mesh axis replicates
  the vmapped dim inside any shard_map in the layers (the MoE's, e.g., which then all-gathers every stage's tokens and
  weights) and cannot batch a gather from an unbatched operand. So the stages run with 'stage' Auto and named by
  spmd_axis_name, as under shard_mode=auto, while every other axis stays Explicit (see `call_with_stage_axis_auto`).
  The layers resolve their shardings against their mesh, which must match the one in context when they run.
  """
  if shard_mode != ShardMode.EXPLICIT or "stage" not in mesh.axis_names:
    return mesh
  return mesh.update(
      axis_types=tuple(AxisType.Auto if name == "stage" else t for name, t in zip(mesh.axis_names, mesh.axis_types))
  )


def call_with_stage_axis_auto(fn, stage_mesh, *args):
  """Calls `fn(*args)` under `stage_mesh` ('stage' Auto) and returns its outputs explicitly sharded by stage on dim 0.

  Like `jax.sharding.auto_axes(fn, axes="stage")`, except that the outputs keep the shardings `fn` gave them on the
  other (Explicit) axes, which are only known once it has been traced.
  """
  with jax.sharding.use_abstract_mesh(stage_mesh.abstract_mesh):
    args = jax.tree.map(
        lambda a: reshard(a, remove_mesh_axis_from_spec(jax.typeof(a).sharding.spec, "stage")),
        args,
    )
    out = fn(*args)
    out_specs = jax.tree.map(lambda o: jax.typeof(o).sharding.spec, out)
  return jax.tree.map(lambda o, spec: reshard(o, P("stage", *spec.partitions[1:])), out, out_specs)


def remove_mesh_axis_from_spec(spec, axis_name):
  """Drops `axis_name` from every dimension of a PartitionSpec, keeping its reduced/unreduced axes."""
  return P(
      *(remove_mesh_axis(p, axis_name) for p in spec.partitions),
      unreduced=spec.unreduced,
      reduced=spec.reduced,
  )


def weight_grad_reduced_axes(mesh, rules):
  """Mesh axes (of size > 1, other than 'stage') that a stage's activation tokens are sharded over.

  A stage weight's gradient sums over the tokens, so on each device it is a partial sum over exactly these axes.
  """
  from maxtext.utils.sharding import logical_to_mesh_axes, mesh_axes_for_dim  # pylint: disable=import-outside-toplevel

  axes = set()
  for logical_axis in ("activation_batch", "activation_length"):
    spec = logical_to_mesh_axes((logical_axis,), mesh, rules=rules)
    if spec is not None and spec.partitions:
      axes.update(axis for axis in mesh_axes_for_dim(spec.partitions[0]) if mesh.shape.get(axis, 1) > 1)
  axes.discard("stage")
  return frozenset(axes)


def tag_weight_grad_reduced(spec, reduced_axes):
  """Tags a gathered stage weight's spec `reduced` over the token axes it is not itself sharded on.

  The weight's cotangent then comes out `unreduced` over them (each device's partial sum over the tokens it saw),
  so accumulating it over microbatches needs no communication; the reduction runs where the tag was applied.
  """
  if not isinstance(spec, P) or not reduced_axes:
    return spec
  used = set()
  for dim_axes in spec.partitions:
    if dim_axes is not None and dim_axes is not P.UNCONSTRAINED:
      used.update(dim_axes if isinstance(dim_axes, tuple) else (dim_axes,))
  reduced = frozenset(reduced_axes) - used
  return spec.update(reduced=spec.reduced | reduced) if reduced else spec


def spec_partitions(x):
  """Returns the per-dimension mesh axes of `x`'s (explicit) sharding, padded with None to `x.ndim`."""
  partitions = list(jax.typeof(x).sharding.spec.partitions)
  return partitions + [None] * (x.ndim - len(partitions))


def remove_mesh_axis(dim_axes, axis_name):
  """Drops `axis_name` from one PartitionSpec entry (None, a mesh axis name or a tuple of them)."""
  if dim_axes is None or dim_axes == axis_name:
    return None
  if isinstance(dim_axes, str):
    return dim_axes
  remaining = tuple(a for a in dim_axes if a != axis_name)
  return remaining or None


def strip_pipeline_repeat_logical_axis(full_logical_spec):
  """Removes 'circular_repeats' from a logical PartitionSpec PyTree.

  Args:
    full_logical_spec: A PyTree of logical PartitionSpecs (strings like 'vocab', 'embed').

  Returns:
    A PyTree with 'circular_repeats' filtered out of all logical partition tuples.
  """
  if full_logical_spec is None:
    return None

  def _remove_from_spec(spec):
    return jax.sharding.PartitionSpec(*[dim for dim in spec if dim != "circular_repeats"])

  return jax.tree.map(_remove_from_spec, full_logical_spec)


def create_gradient_accumulation_scan(
    model,
    length,
    deterministic=True,
    model_mode=None,
    logical_partition_spec=None,
):
  """Creates a memory-efficient `jax.lax.scan` loop for pipeline microbatches with a custom VJP.

  In pipeline parallelism, scanning over microbatches normally forces JAX to save
  heavy parameter states for every iteration to compute the backward pass. This helper
  defines a custom Vector-Jacobian Product (VJP) to solve this by:

  1. Forward pass: Separating transient activations (`lightweight_state`) from heavy
     parameters (`bsw` and `weights`).
  2. Rematerialization: Recomputing the forward pass of individual steps during the backward
     pass to save memory.
  3. Backward pass: Manually accumulating gradients (`d + g`) onto the heavy parameters
     across the scanned iterations, rather than letting the standard autodiff trace them linearly.

  Args:
    model: The model instance containing the `run_one_iteration` and rematerialization logic.
    length: The number of microbatch iterations to scan over.
    deterministic: Whether to run the model in a deterministic mode (e.g., disable dropout).
    model_mode: The operational mode of the model (e.g., 'train', 'eval').
    logical_partition_spec: Rules for logical partitioning in standard tensor parallelism.

  Returns:
    A JAX custom_vjp function that executes the `length` pipeline iterations.
  """

  @jax.custom_vjp
  def run_single_microbatch_custom(lightweight_state, bsw, pos_arg, seg_arg):
    return run_single_microbatch_custom_fwd(lightweight_state, bsw, pos_arg, seg_arg)[0]

  def run_single_microbatch_custom_fwd(lightweight_state, bsw, pos_arg, seg_arg):
    def _run(l, b):
      out = model.run_one_iteration(
          l,
          b,
          pos_arg,
          seg_arg,
          deterministic,
          model_mode,
          logical_partition_spec=logical_partition_spec,
      )
      return out

    # Rematerialize the inner step to save activation memory
    _run_remat = jax.remat(_run, policy=model.get_pipeline_remat_policy())
    out, vjp_fun = jax.vjp(_run_remat, lightweight_state, bsw)
    return out, vjp_fun

  def run_single_microbatch_custom_bwd(res, g_out):
    vjp_fun = res
    d_l, d_b = vjp_fun(g_out)
    return d_l, d_b, None, None

  run_single_microbatch_custom.defvjp(run_single_microbatch_custom_fwd, run_single_microbatch_custom_bwd)

  @jax.custom_vjp
  def run_pipeline_microbatches_custom(loop_state, bsw, positions, segment_ids):
    return run_pipeline_microbatches_custom_fwd(loop_state, bsw, positions, segment_ids)[0]

  def run_pipeline_microbatches_custom_fwd(loop_state, bsw, positions, segment_ids):
    final_lightweight, scan_vjp_fun = jax.vjp(
        lambda l, b: jax.lax.scan(
            lambda carry, _: (
                run_single_microbatch_custom(carry, b, positions, segment_ids),
                None,
            ),
            l,
            None,
            length=length,
        )[0],
        loop_state,
        bsw,
    )

    return (final_lightweight, bsw), scan_vjp_fun

  def run_pipeline_microbatches_custom_bwd(residuals, g_final_state):
    scan_vjp_fun = residuals
    g_lightweight, g_bsw = g_final_state
    d_init_lightweight, d_init_bsw = scan_vjp_fun(g_lightweight)

    d_init_bsw = jax.tree.map(
        lambda d, g: d + g if hasattr(d, "shape") and getattr(d, "dtype", None) != jax.dtypes.float0 else d,
        d_init_bsw,
        g_bsw,
    )

    return (d_init_lightweight, d_init_bsw, None, None)

  run_pipeline_microbatches_custom.defvjp(run_pipeline_microbatches_custom_fwd, run_pipeline_microbatches_custom_bwd)
  return run_pipeline_microbatches_custom


class StageActiveMaskVar(nnx.Variable):
  """Static per-(repeat, stage) boolean mask marking whether the trailing layer slot is active."""


def is_static_param(path, v):
  """Predicate matching nnx.Param, FP8 _overwrite_with_gradient, MoEBiasVar, and StageActiveMaskVar.

  Used throughout the pipeline to split state into loop-invariant weights vs other state.
  MoEBiasVar and StageActiveMaskVar are not differentiated, but are read-only inside the
  forward pass, so they are staged per layer like weights.
  Must be consistent everywhere to prevent tree structure mismatches.
  """
  return isinstance(v, (nnx.Param, StageActiveMaskVar)) or type(v).__name__ in (
      "_overwrite_with_gradient",
      "MoEBiasVar",
      "StageActiveMaskVar",
  )


def advance_rng_state(state, iteration):
  """Fold loop_iteration into all RNG keys to produce unique dropout masks per scan step.

  jax.lax.scan has no split_rngs mechanism (unlike Linen's nn.scan), so every
  iteration would otherwise see the same dropout mask. This mirrors the effect
  of ``nn.scan(split_rngs={"random": True})`` from the Linen pipeline.

  Only typed PRNG key variables (``RngKey``) are folded. RNG counters
  (``RngCount``) are uint32 arrays and must be left untouched -- calling
  ``jax.random.fold_in`` on raw uint32 data triggers a PRNG-impl shape
  mismatch (e.g. shape ``(N, 2)`` vs ``unsafe_rbg`` expecting ``(4,)``).

  Args:
    state: An ``nnx.State`` (or partition thereof) that may contain
        ``nnx.RngState`` variable entries whose ``.value`` is a JAX PRNG key.
    iteration: A scalar integer (the loop counter) folded into each key via
        ``jax.random.fold_in``.

  Returns:
    A new state with the same tree structure, where every typed PRNG key
    entry has a unique key derived from the original key and *iteration*.
  """

  def _fold_if_rng(x):
    if isinstance(x, nnx.Variable) and issubclass(x.type, nnx.RngState):
      val = x.value
      if jax.dtypes.issubdtype(val.dtype, jax.dtypes.prng_key):

        def folded(k):
          return jax.random.fold_in(k, iteration)

        for _ in range(val.ndim):
          folded = jax.vmap(folded)
        return x.replace(value=folded(val))
    return x

  return jax.tree.map(_fold_if_rng, state, is_leaf=lambda x: isinstance(x, nnx.Variable))


def is_spec_leaf(x):
  """Predicate matching leaves in the bsw_pps treedef, which can be either P or None (if no sharding)."""
  return isinstance(x, P) or x is None


def flatten_nnx_state(state):
  """Flatten nnx.State to (arrays, treedef, is_var_flags, var_types, var_metadata).

  Returns raw arrays and Python-only metadata for reconstruction.
  var_metadata: list of dicts with Variable field metadata (NO .raw_value).
  Captures: nothing (pure function on inputs).
  """

  def _is_var(x):
    return isinstance(x, nnx.Variable)

  leaves_with_path, treedef = jax.tree_util.tree_flatten_with_path(state, is_leaf=_is_var)
  arrays = []
  is_var_flags = []
  var_types = []
  var_metadata = []
  for _, leaf in leaves_with_path:
    if isinstance(leaf, nnx.Variable):
      arrays.append(leaf.value)
      is_var_flags.append(True)
      var_types.append(type(leaf))
      var_metadata.append(dict(leaf._var_metadata))  # pylint: disable=protected-access
    else:
      arrays.append(leaf)
      is_var_flags.append(False)
      var_types.append(None)
      var_metadata.append({})
  return arrays, treedef, is_var_flags, var_types, var_metadata


def unflatten_nnx_state(arrays, treedef, is_var_flags, var_types, var_metadata):
  """Reconstruct nnx.State from flattened arrays + metadata.

  Does NOT reference any nnx.Variable objects from the original state.
  var_metadata contains only Python objects (no JAX arrays).
  Captures: nothing (pure function on inputs).
  """
  new_leaves = []
  for arr, is_var, vtype, meta in zip(arrays, is_var_flags, var_types, var_metadata):
    if is_var and vtype is not None:
      new_leaves.append(vtype(arr, **meta))
    else:
      new_leaves.append(arr)
  return treedef.unflatten(new_leaves)


# How a metric sown inside a pipelined layer is reduced over the microbatches that layer processed. Names without an
# entry use the dtype rule (bool: any, float: mean, int: sum), which suits the per-layer logging statistics
# (activation_mean / activation_stdev / activation_fraction_zero).
SOWN_MICROBATCH_REDUCTIONS = {
    "moe_has_overflow": jnp.any,
    "moe_lb_loss": jnp.mean,
    "moe_bias_updates": jnp.sum,  # per-expert token counts under PP (decoded in train.py)
    "max_logits": jnp.max,
    "te_moe_total_recv_tokens": jnp.max,
    "te_moe_recv_capacity_per_rank": jnp.min,
}
# Sown values that have no meaningful per-layer reduction over microbatches.
UNSUPPORTED_SOWN_METRICS = ("out_projection_activations",)


def _sown_leaf_names(treedef):
  """Name (last string key of the path) of each leaf of a flattened sown-metrics state."""
  template = jax.tree_util.tree_unflatten(treedef, list(range(treedef.num_leaves)))
  names = []
  for path, _ in jax.tree_util.tree_flatten_with_path(template)[0]:
    keys = [str(getattr(p, "key", getattr(p, "name", ""))) for p in path]
    keys = [k for k in keys if k and not k.isdigit()]
    names.append(keys[-1] if keys else "")
  return names


def reduce_sown_metrics_per_layer(
    stacked_arrays,
    treedef,
    num_repeats,
    num_microbatches,
    num_stages,
    forwarding_delay,
    squeeze_repeats=False,
):
  """Maps sown metrics stacked over pipeline iterations back to the layers that produced them.

  Args:
    stacked_arrays: flattened sown state (see flatten_nnx_state); each leaf is [iterations, num_stages, ...].
    treedef: its treedef, used to recover the metric names.
    num_repeats, num_microbatches, num_stages, forwarding_delay: pipeline schedule.
    squeeze_repeats: drop the repeat dim (non-circular pipeline, whose layers are stacked [num_stages, ...]).

  Stage s runs microbatch m of repeat r at iteration r * num_microbatches + m + forwarding_delay * s (see
  get_microbatch_and_repeat_ids); every other (iteration, stage) pair is bubble compute on garbage inputs and must
  not leak into losses or bias updates. Returns leaves of shape [num_repeats, num_stages, ...], reduced over
  microbatches with SOWN_MICROBATCH_REDUCTIONS, i.e. the same layout as the stacked layer weights.
  """
  valid_iteration = (
      jnp.arange(num_repeats)[:, None, None] * num_microbatches
      + jnp.arange(num_microbatches)[None, :, None]
      + forwarding_delay * jnp.arange(num_stages)[None, None, :]
  )
  stage_index = jnp.arange(num_stages)[None, None, :]

  def _reduce(name, stacked_leaf):
    if name in UNSUPPORTED_SOWN_METRICS:
      raise ValueError(f"Sown value '{name}' cannot be reduced over pipeline microbatches; unsupported with PP.")
    # Under explicit sharding the gather's output sharding is ambiguous: keep the leaf's stage (and later) dims'.
    partitions = spec_partitions(stacked_leaf)
    out_sharding = P(None, None, *partitions[1:]) if any(p is not None for p in partitions) else None
    # (num_repeats, num_microbatches, num_stages, ...)
    per_microbatch = stacked_leaf.at[valid_iteration, stage_index].get(out_sharding=out_sharding)
    reduction = SOWN_MICROBATCH_REDUCTIONS.get(name)
    if reduction is None:
      if per_microbatch.dtype == jnp.bool_:
        reduction = jnp.any
      elif jnp.issubdtype(per_microbatch.dtype, jnp.inexact):
        reduction = jnp.mean
      else:
        reduction = jnp.sum
    per_layer = reduction(per_microbatch, axis=1)
    return per_layer[0] if squeeze_repeats else per_layer

  return [
      jax.tree.map(functools.partial(_reduce, name), leaf)
      for name, leaf in zip(_sown_leaf_names(treedef), stacked_arrays)
  ]


def arrays_to_linen_collection(arrays, keys):
  """Convert list of arrays + key names to a Linen-style flat dict.

  Captures: nothing (pure function).
  """
  return dict(zip(keys, arrays))


def linen_collection_to_arrays(collection, keys):
  """Extract arrays from Linen-style flat dict in key order.

  Captures: nothing (pure function).
  """
  return [collection[k] for k in keys]


# ---------------------------------------------------------------------------
# Non-pytree context: holds Python-only attributes from the pipeline module.
# NNX modules are JAX pytrees — capturing them in lift.scan closures leaks
# JIT-level tracers from self.layers. This wrapper is NOT a JAX pytree,
# so JAX never tries to flatten it.
# ---------------------------------------------------------------------------


class PipelineContext:
  """Non-pytree wrapper holding pipeline methods + Python config.

  Created from an NNXCircularPipeline ONCE before entering transforms.
  Captures ONLY bound methods (which internally access config/mesh/Python attrs)
  and Python objects. No nnx.Variable or JAX arrays.
  """

  __slots__ = (
      "weight_prefetching",
      "run_one_iteration",
      "from_all_variables_to_repeat_weights",
      "from_repeat_weights_to_bsw",
  )

  def __init__(self, pipeline_module):
    self.weight_prefetching = pipeline_module.weight_prefetching
    self.run_one_iteration = pipeline_module.run_one_iteration
    self.from_all_variables_to_repeat_weights = pipeline_module.from_all_variables_to_repeat_weights
    self.from_repeat_weights_to_bsw = pipeline_module.from_repeat_weights_to_bsw


# ---------------------------------------------------------------------------
# V-schedule helpers: RNG folding, carry metric accumulation, layout mapping
# ---------------------------------------------------------------------------


def fold_stage_rng_state(stage_mutables, stage_microbatch_ids):
  """Folds per-stage microbatch indices into per-stage `nnx.RngState` PRNG keys.

  Args:
    stage_mutables: An `nnx.State` slice `(num_stages, ...)` containing `nnx.RngState` variables.
    stage_microbatch_ids: Integer array of shape `(num_stages,)` giving each stage's microbatch index.

  Returns:
    A new `nnx.State` with the same structure and shardings, where each PRNG key on stage `s`
    has been folded with `stage_microbatch_ids[s]`. `RngCount` arrays are left unchanged.
  """

  def _fold_if_rng(x):
    if isinstance(x, nnx.Variable) and issubclass(x.type, nnx.RngState):
      val = x.value
      if jax.dtypes.issubdtype(val.dtype, jax.dtypes.prng_key):

        def fold_one_stage(stage_val, mb_id):
          def fold_elem(k):
            return jax.random.fold_in(k, mb_id)

          for _ in range(stage_val.ndim):
            fold_elem = jax.vmap(fold_elem)
          return fold_elem(stage_val)

        return x.replace(value=jax.vmap(fold_one_stage, in_axes=(0, 0))(val, stage_microbatch_ids))
    return x

  return jax.tree.map(_fold_if_rng, stage_mutables, is_leaf=lambda x: isinstance(x, nnx.Variable))


def _resolve_sown_reduction_kind(name: str, dtype) -> str:
  """Returns one of ('any', 'mean', 'sum', 'max', 'min') for a sown metric leaf."""
  if name in UNSUPPORTED_SOWN_METRICS:
    raise ValueError(f"Sown value '{name}' cannot be reduced over pipeline microbatches; unsupported with PP.")
  reduction = SOWN_MICROBATCH_REDUCTIONS.get(name)
  if reduction is jnp.any:
    return "any"
  if reduction is jnp.mean:
    return "mean"
  if reduction is jnp.sum:
    return "sum"
  if reduction is jnp.max:
    return "max"
  if reduction is jnp.min:
    return "min"
  if dtype == jnp.bool_:
    return "any"
  if jnp.issubdtype(dtype, jnp.inexact):
    return "mean"
  return "sum"


def filter_v_sown_state(sown_state):
  """Filters a stage's sown `nnx.Intermediate` state for V-schedule carry accumulation.

  Drops `selected_experts` (not meaningful across microbatches under PP) and validates
  against `UNSUPPORTED_SOWN_METRICS`.
  """
  flat_items = []
  for path, var in nnx.to_flat_state(sown_state):
    keys = [str(getattr(p, "key", p)) for p in path if not str(getattr(p, "key", p)).isdigit()]
    leaf_name = keys[-1] if keys else ""
    if leaf_name in DROPPED_V_SOWN_METRICS:
      continue
    if leaf_name in UNSUPPORTED_SOWN_METRICS:
      raise ValueError(f"Sown value '{leaf_name}' cannot be reduced over pipeline microbatches; unsupported with PP.")
    flat_items.append((path, var))
  return nnx.from_flat_state(flat_items)


def init_v_sown_accumulators(sample_arrays, treedef):
  """Creates `(acc0, acc1)` carry accumulators matching `sample_arrays` `(num_stages, ...)`."""
  names = _sown_leaf_names(treedef)

  def _init_arr(name, arr):
    kind = _resolve_sown_reduction_kind(name, arr.dtype)
    if kind == "any":
      return jnp.zeros_like(arr, dtype=jnp.bool_)
    if kind in ("mean", "sum") and jnp.issubdtype(arr.dtype, jnp.inexact):
      return jnp.zeros_like(arr, dtype=jnp.float32)
    if kind == "sum":
      return jnp.zeros_like(arr)
    if kind == "max":
      fill = -jnp.inf if jnp.issubdtype(arr.dtype, jnp.inexact) else jnp.iinfo(arr.dtype).min
      return jnp.full_like(arr, fill)
    if kind == "min":
      fill = jnp.inf if jnp.issubdtype(arr.dtype, jnp.inexact) else jnp.iinfo(arr.dtype).max
      return jnp.full_like(arr, fill)
    raise ValueError(f"Unhandled sown reduction kind: {kind}")

  acc0 = [jax.tree.map(functools.partial(_init_arr, name), leaf) for name, leaf in zip(names, sample_arrays)]
  acc1 = [jax.tree.map(functools.partial(_init_arr, name), leaf) for name, leaf in zip(names, sample_arrays)]
  return acc0, acc1


def update_v_sown_accumulator(acc_k, step_arrays, treedef, stage_valid):
  """Accumulates one sub-tick's forward `step_arrays` into `acc_k`, masked by `stage_valid` `(num_stages,)`."""
  names = _sown_leaf_names(treedef)

  def _update_arr(name, acc_leaf, val_leaf):
    kind = _resolve_sown_reduction_kind(name, val_leaf.dtype)
    valid = jnp.reshape(stage_valid, (stage_valid.shape[0],) + (1,) * (val_leaf.ndim - 1))
    if kind == "any":
      return acc_leaf | (val_leaf & valid)
    if kind in ("mean", "sum"):
      cast_val = val_leaf.astype(acc_leaf.dtype)
      return acc_leaf + jnp.where(valid, cast_val, jnp.zeros_like(cast_val))
    if kind == "max":
      return jnp.where(valid, jnp.maximum(acc_leaf, val_leaf), acc_leaf)
    if kind == "min":
      return jnp.where(valid, jnp.minimum(acc_leaf, val_leaf), acc_leaf)
    raise ValueError(f"Unhandled sown reduction kind: {kind}")

  return [
      jax.tree.map(functools.partial(_update_arr, name), acc_leaf, step_leaf)
      for name, acc_leaf, step_leaf in zip(names, acc_k, step_arrays)
  ]


def finalize_v_sown_accumulators(acc0, acc1, sample_arrays, treedef, num_microbatches: int, stop_grad: bool = False):
  """Stacks `(acc0, acc1)` into `(2, num_stages, ...)` and finalizes `mean` reductions."""
  names = _sown_leaf_names(treedef)

  def _finalize_arr(name, a0, a1, sample_leaf):
    kind = _resolve_sown_reduction_kind(name, sample_leaf.dtype)
    stacked = jnp.stack([a0, a1], axis=0)
    if kind == "mean":
      stacked = (stacked / jnp.float32(num_microbatches)).astype(sample_leaf.dtype)
    elif stacked.dtype != sample_leaf.dtype:
      stacked = stacked.astype(sample_leaf.dtype)
    if stop_grad:
      stacked = jax.lax.stop_gradient(stacked)
    return stacked

  return [
      jax.tree.map(functools.partial(_finalize_arr, name), a0_leaf, a1_leaf, sample_leaf)
      for name, a0_leaf, a1_leaf, sample_leaf in zip(names, acc0, acc1, sample_arrays)
  ]


def v_storage_layer_indices(num_stages: int) -> jnp.ndarray:
  """Returns `(2, num_stages)` int32 array mapping `(k, s)` to sequential layer `l(k, s)`."""
  s = jnp.arange(num_stages, dtype=jnp.int32)
  row0 = jnp.where(s % 2 == 0, s, 2 * num_stages - 1 - s)
  row1 = jnp.where((1 + s) % 2 == 0, s, 2 * num_stages - 1 - s)
  return jnp.stack([row0, row1], axis=0)


def sequential_to_v_storage(seq_tree, num_stages: int):
  """Maps a sequential `(2 * num_stages, ...)` PyTree into parity-swizzled V storage `(2, num_stages, ...)`."""
  idx = v_storage_layer_indices(num_stages)
  return jax.tree.map(lambda x: x[idx] if hasattr(x, "shape") and x.ndim >= 1 else x, seq_tree)


def v_storage_to_sequential(v_tree, num_stages: int):
  """Maps a parity-swizzled V storage `(2, num_stages, ...)` PyTree into sequential `(2 * num_stages, ...)`."""
  l = jnp.arange(2 * num_stages, dtype=jnp.int32)
  s_hi = 2 * num_stages - 1 - l
  k = jnp.where(l < num_stages, l % 2, (s_hi + 1) % 2)
  s = jnp.where(l < num_stages, l, s_hi)
  return jax.tree.map(lambda x: x[k, s] if hasattr(x, "shape") and x.ndim >= 2 else x, v_tree)


def circular_to_v_storage(circ_tree, num_stages: int):
  """Maps a circular `R=2` `(2, num_stages, ...)` PyTree into parity-swizzled V storage `(2, num_stages, ...)`."""

  def _conv(x):
    if not hasattr(x, "shape") or x.ndim < 2:
      return x
    seq = jnp.reshape(x, (2 * num_stages,) + x.shape[2:])
    return sequential_to_v_storage(seq, num_stages)

  return jax.tree.map(_conv, circ_tree)


def v_storage_to_circular(v_tree, num_stages: int):
  """Maps a parity-swizzled V storage `(2, num_stages, ...)` PyTree into circular `R=2` `(2, num_stages, ...)`."""

  def _conv(x):
    if not hasattr(x, "shape") or x.ndim < 2:
      return x
    seq = v_storage_to_sequential(x, num_stages)
    return jnp.reshape(seq, (2, num_stages) + seq.shape[1:])

  return jax.tree.map(_conv, v_tree)
