# Copyright 2023-2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Collective state synchronization and initialization routines for SPMD DiLoCo."""

from typing import Any

import drjax
from flax import nnx
import jax
import jax.numpy as jnp
from jaxtyping import PyTree
from maxtext.trainers.diloco import diloco
from maxtext.trainers.diloco.utils.fragmenter import FragmentedTreeManipulator
from maxtext.trainers.diloco.utils.nnx_state_utils import replace_nnx_model_params, replace_nnx_model_params_frag
from maxtext.utils.diloco_sharding import add_diloco_to_sharding
import optax


def _match_memory_space(new_tree: Any, ref_tree: Any) -> Any:
  """Restores each leaf's `memory_space` to match `ref_tree` so `lax.cond` branches agree."""
  new_leaves, treedef = jax.tree_util.tree_flatten(new_tree)
  ref_leaves = jax.tree_util.tree_leaves(ref_tree)
  selected_leaves = []
  selected_spaces = []
  selected_indices = []
  for idx, (new_leaf, ref_leaf) in enumerate(zip(new_leaves, ref_leaves)):
    ref_space = getattr(getattr(ref_leaf, "aval", None), "memory_space", None)
    new_space = getattr(getattr(new_leaf, "aval", None), "memory_space", None)
    if ref_space is not None and ref_space != new_space:
      selected_leaves.append(new_leaf)
      selected_spaces.append(ref_space)
      selected_indices.append(idx)
  if not selected_leaves:
    return new_tree
  transferred = jax.device_put(selected_leaves, selected_spaces)
  result_leaves = list(new_leaves)
  for idx, leaf in zip(selected_indices, transferred):
    result_leaves[idx] = leaf
  return jax.tree_util.tree_unflatten(treedef, result_leaves)


def synchronize_full_state(
    state: Any,
    outer_optimizer: optax.GradientTransformation,
    mesh: jax.sharding.Mesh | None = None,
) -> Any:
  """Synchronizes all parameters across DiLoCo replicas for vanilla SPMD DiLoCo."""
  # Stage outer params, outer optimizer state, and inner params on device so
  # `y - x` and `outer_optimizer.update` do not mix `host` and `device` operands
  # when `parameter_memory_host_offload=True` (no-op when already on device).
  outer_params = jax.device_put(state.params, jax.memory.Space.Device)
  outer_opt_state = jax.device_put(state.outer_opt_state, jax.memory.Space.Device)
  broadcast_outer_params = drjax.broadcast(outer_params, mesh=mesh)
  _, inner_model_params, _ = nnx.split(state.inner_state.model, nnx.Param, ...)
  inner_model_params = jax.device_put(inner_model_params.to_pure_dict(), jax.memory.Space.Device)

  model_delta = jax.tree.map(lambda x, y: y - x, inner_model_params, broadcast_outer_params)
  averaged_pseudo_grad = drjax.reduce_mean(model_delta)
  updates, new_opt_state = outer_optimizer.update(averaged_pseudo_grad, outer_opt_state, outer_params)
  new_outer_params = optax.apply_updates(outer_params, updates)

  new_inner_state = drjax.map_fn(
      lambda s: replace_nnx_model_params(s, new_outer_params),
      state.inner_state,
      mesh=mesh,
  )
  return state.replace(
      params=_match_memory_space(new_outer_params, state.params),
      outer_opt_state=_match_memory_space(new_opt_state, state.outer_opt_state),
      inner_state=_match_memory_space(new_inner_state, state.inner_state),
  )


def synchronize_fragment_state(
    state: Any,
    manipulator: FragmentedTreeManipulator,
    frag_idx: int,
    outer_optimizer: optax.GradientTransformation,
    mesh: jax.sharding.Mesh | None = None,
) -> Any:
  """Synchronizes a single parameter fragment across DiLoCo replicas in streaming SPMD DiLoCo."""
  # 1. Stage only leaves touched by `frag_idx` on device before slicing so XLA does not emit
  # strided host DMAs (`dynamic-slice-start` on host memory) or pull untouched leaves into HBM.
  outer_params_staged = manipulator.stage_fragment_leaves(state.params, frag_idx, jax.memory.Space.Device)
  trace_staged = manipulator.stage_fragment_leaves(state.outer_opt_state[0].trace, frag_idx, jax.memory.Space.Device)
  inner_model_params = manipulator.stage_fragment_leaves(
      nnx.filter_state(state.inner_state.model, nnx.Param).to_pure_dict(),
      frag_idx,
      jax.memory.Space.Device,
  )
  outer_params_frag = manipulator.get_flat_fragment(outer_params_staged, frag_idx, has_replica_dim=False)
  inner_params_frag = manipulator.get_flat_fragment(inner_model_params, frag_idx, has_replica_dim=True)

  # 2. Compute the pseudo-gradient: outer - inner
  broadcast_outer_frag = drjax.broadcast(outer_params_frag, mesh=mesh)
  unreduced_grads = jax.tree.map(lambda x, y: x - y, broadcast_outer_frag, inner_params_frag)

  # 3. Average gradients across replicas
  averaged_pseudo_grad = drjax.reduce_mean(unreduced_grads)

  # 4. Extract outer optimizer state for this fragment (TraceState is (trace, EmptyState))
  trace_frag = manipulator.get_flat_fragment(trace_staged, frag_idx, has_replica_dim=False)
  opt_state_frag = (optax.TraceState(trace=trace_frag), optax.EmptyState())

  # 5. Run outer optimizer on the fragment
  updates_frag, new_opt_state_frag = outer_optimizer.update(
      averaged_pseudo_grad, opt_state_frag, params=outer_params_frag
  )
  new_outer_params_frag = optax.apply_updates(outer_params_frag, updates_frag)

  # 6. Re-merge updated params and optimizer states back to full PyTree
  new_params = manipulator.apply_flat_fragment(
      outer_params_staged, frag_idx, new_outer_params_frag, has_replica_dim=False
  )
  new_trace = manipulator.apply_flat_fragment(trace_staged, frag_idx, new_opt_state_frag[0].trace, has_replica_dim=False)
  new_outer_opt_state = (optax.TraceState(trace=new_trace), state.outer_opt_state[1])

  return state.replace(
      params=_match_memory_space(new_params, state.params),
      outer_opt_state=_match_memory_space(new_outer_opt_state, state.outer_opt_state),
  )


def apply_fragment_to_inner_state(
    state: Any,
    manipulator: FragmentedTreeManipulator,
    frag_idx: int,
    alpha: float = 0.0,
    mesh: jax.sharding.Mesh | None = None,
) -> Any:
  """Broadcasts synced outer parameter fragment and updates inner state across replicas."""
  # Stage only leaves touched by `frag_idx` on device before slicing to avoid strided host DMAs
  # on non-IOVA TPUs without moving untouched host-offloaded leaves into HBM.
  outer_params_staged = manipulator.stage_fragment_leaves(state.params, frag_idx, jax.memory.Space.Device)
  outer_params_frag = manipulator.get_flat_fragment(outer_params_staged, frag_idx, has_replica_dim=False)
  broadcast_outer_frag = drjax.broadcast(outer_params_frag, mesh=mesh)

  new_inner_state = drjax.map_fn(
      lambda s, frag: replace_nnx_model_params_frag(s, manipulator, frag_idx, frag, alpha=alpha),
      (state.inner_state, broadcast_outer_frag),
      mesh=mesh,
  )
  return state.replace(inner_state=_match_memory_space(new_inner_state, state.inner_state))


def _normalize_diloco_step(
    raw_step: Any,
    *,
    target_dtype: Any,
    mesh: jax.sharding.Mesh,
) -> Any:
  """Returns a bare `target_dtype` step array replicated across `mesh`.

  `jit_train_step` expects `DiLoCoTrainState.step` to match `inner_state.optimizer.step[0]`
  (bare array, `uint32` under Flax NNX, replicated across `mesh`). When `raw_step` is missing,
  wrapped in an `nnx.Variable`, carries a legacy `int32` dtype, or sits on `SingleDeviceSharding`,
  casting and `jax.device_put` prevent a step-0 `in_shardings` mismatch or step-1 XLA recompile.
  When `raw_step` is already a bare `jax.Array` with matching dtype and replicated sharding, this
  returns `raw_step` unchanged as a no-op.
  """
  step_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  if raw_step is None:
    return jax.device_put(jnp.array(0, dtype=target_dtype), step_sharding)
  step = raw_step.get_value() if isinstance(raw_step, nnx.Variable) else raw_step
  if isinstance(step, jax.Array) and not isinstance(step, jax.core.Tracer):
    if step.dtype != target_dtype:
      step = step.astype(target_dtype)
    if step.sharding != step_sharding:
      step = jax.device_put(step, step_sharding)
  return step


def setup_diloco_initial_state(
    state: Any,
    config: Any,
    mesh: jax.sharding.Mesh,
    state_mesh_shardings: PyTree,
    restored: Any = None,
) -> Any:
  """Builds the full DiLoCoTrainState from the restored or freshly initialized single-replica state."""
  del restored  # Unused, kept for signature compatibility
  if isinstance(state, diloco.DiLoCoTrainState):
    inner_step = getattr(getattr(state.inner_state, "optimizer", None), "step", None)
    inner_step_leaf = inner_step.get_value() if isinstance(inner_step, nnx.Variable) else inner_step
    target_dtype = getattr(inner_step_leaf, "dtype", jnp.uint32)
    normalized_step = _normalize_diloco_step(state.step, target_dtype=target_dtype, mesh=mesh)
    if normalized_step is state.step:
      return state
    return state.replace(step=normalized_step)

  # 1. Compute per-replica shardings with 'diloco' axis prepended
  inner_state_shardings = add_diloco_to_sharding(state_mesh_shardings)

  # 2. Extract concrete outer model parameters from state.model (or state.params)
  if hasattr(state, "model"):
    _, outer_params, _ = nnx.split(state.model, nnx.Param, ...)
    outer_params = outer_params.to_pure_dict() if hasattr(outer_params, "to_pure_dict") else outer_params
  else:
    outer_params = getattr(state, "params", state)

  # 3. Broadcast single-replica state to multi-replica inner_state across the diloco axis
  def _broadcast_to_replicas(leaf, sharding):
    if hasattr(leaf, "shape"):
      target_shape = (config.num_diloco_replicas, *leaf.shape)
      if isinstance(leaf, jax.ShapeDtypeStruct):
        sharding_arg = sharding if isinstance(sharding, jax.sharding.NamedSharding) else None
        return jax.ShapeDtypeStruct(target_shape, leaf.dtype, sharding=sharding_arg)
      if isinstance(sharding, jax.sharding.NamedSharding):
        return jax.jit(
            lambda x: jnp.broadcast_to(x, target_shape),
            out_shardings=sharding,
        )(leaf)
      return jnp.broadcast_to(leaf, target_shape)
    return leaf

  inner_state = jax.tree_util.tree_map(
      _broadcast_to_replicas,
      state,
      inner_state_shardings,
  )

  # 4. Initialize outer optimizer state with outer SGD momentum
  outer_optimizer = optax.sgd(
      config.diloco_outer_lr,
      momentum=config.diloco_outer_momentum,
      nesterov=True,
  )
  outer_opt_state = outer_optimizer.init(outer_params)

  # 5. Extract global step as a bare replicated array so step 0 matches the bare array returned
  # by `diloco_train_step` (`inner_state.optimizer.step[0]`) and avoids a second XLA compile.
  raw_step = getattr(getattr(state, "optimizer", None), "step", None)
  step_leaf = raw_step.get_value() if isinstance(raw_step, nnx.Variable) else raw_step
  target_dtype = getattr(step_leaf, "dtype", jnp.uint32)
  step = _normalize_diloco_step(raw_step, target_dtype=target_dtype, mesh=mesh)

  return diloco.DiLoCoTrainState(
      inner_state=inner_state,
      params=outer_params,
      outer_opt_state=outer_opt_state,
      step=step,
  )
