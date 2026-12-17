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

"""Checkpointing and restoration utilities for SPMD DiLoCo in MaxText."""

from typing import Any
from etils import epath
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.common import checkpoint_context
from maxtext.common import train_state_nnx
from maxtext.trainers.diloco import diloco
from maxtext.trainers.diloco.utils.nnx_state_utils import replace_nnx_model_params
import optax
from orbax.checkpoint import v1 as ocp


# pylint: disable=too-many-positional-arguments
def restore_diloco_checkpoint(
    path: str | epath.Path,
    abstract_nnx_state: Any,
    checkpoint_storage_concurrent_gb: int,
    use_ocdbt: bool = True,
    use_zarr3: bool = True,
    config: Any = None,
) -> Any:
  """Restores a DiLoCo checkpoint into a DiLoCoTrainState."""
  diloco_abstract = to_diloco_checkpoint_dict(abstract_nnx_state, config=config)
  # Orbax v1 refuses to read an item subdirectory directly (the step root carries the
  # checkpoint indicator); normalize the documented ".../<step>/items" form to its root
  # and load the checkpointable by name below. A v0-written flat pytree dir has no
  # "items" child and is read directly.
  root = epath.Path(str(path).rstrip("/"))
  if root.name == "items":
    root = root.parent
  context = checkpoint_context.build_context(
      use_ocdbt=use_ocdbt,
      use_zarr3=use_zarr3,
      checkpoint_storage_concurrent_gb=checkpoint_storage_concurrent_gb,
      partial_load=True,
  )
  with context:
    checkpointable_name = "items" if (root / "items").exists() else None
    restored = ocp.load(
        root, diloco_abstract, checkpointable_name=checkpointable_name
    )  # pyrefly: ignore[bad-argument-type]
  return from_diloco_checkpoint_dict(restored, abstract_nnx_state, config=config)


def is_diloco_checkpoint(restored_dict: Any) -> bool:
  """Checks if a restored checkpoint dictionary contains a full multi-replica DiLoCo state."""
  if not isinstance(restored_dict, dict):
    return False
  # A full DiLoCo checkpoint contains 'inner_state' and 'outer_opt_state'
  return "inner_state" in restored_dict and "outer_opt_state" in restored_dict


def _get_num_diloco_replicas(config: Any) -> int:
  """Returns the total DiLoCo replica count across ICI and DCN axes."""
  # Read `num_diloco_replicas` (ici * dcn) directly instead of
  # `dcn_diloco_parallelism`, because `dcn_diloco_parallelism` stays 1 on
  # single-slice ICI DiLoCo runs.
  num_replicas = getattr(config, "num_diloco_replicas", None)
  if not isinstance(num_replicas, int) or isinstance(num_replicas, bool) or num_replicas <= 0:
    raise ValueError(
        "A resolved MaxText config with a positive integer `num_diloco_replicas` "
        f"is required to expand a single-replica state, got {num_replicas!r}."
    )
  return num_replicas


def _add_diloco_dim_tree(tree: Any, num_replicas: int) -> Any:
  """Prepends the `diloco` replica axis to all array or `ShapeDtypeStruct` leaves in `tree`."""

  def _target_sharding(leaf: Any) -> Any:
    sharding = getattr(leaf, "sharding", None)
    if isinstance(sharding, jax.sharding.NamedSharding) and "diloco" in sharding.mesh.axis_names:
      return sharding.update(spec=jax.sharding.PartitionSpec("diloco", *sharding.spec))
    return None

  leaves = jax.tree_util.tree_leaves(tree)
  if any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in leaves):

    def _expand_abstract(leaf: Any) -> Any:
      if isinstance(leaf, jax.ShapeDtypeStruct):
        new_shape = (num_replicas, *leaf.shape)
        sharding = _target_sharding(leaf) or getattr(leaf, "sharding", None)
        return jax.ShapeDtypeStruct(new_shape, leaf.dtype, sharding=sharding)
      if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
        return jnp.broadcast_to(leaf, (num_replicas, *leaf.shape))
      return leaf

    return jax.tree_util.tree_map(_expand_abstract, tree)

  target_shardings = jax.tree_util.tree_map(_target_sharding, tree)
  target_leaves = jax.tree_util.tree_leaves(target_shardings)
  has_diloco_sharding = any(isinstance(s, jax.sharding.NamedSharding) for s in target_leaves)
  if not has_diloco_sharding:
    return jax.tree_util.tree_map(
        lambda leaf: jnp.broadcast_to(leaf, (num_replicas, *leaf.shape))
        if hasattr(leaf, "shape") and hasattr(leaf, "dtype")
        else leaf,
        tree,
    )

  # Stage concrete broadcasts on device first when any leaf targets `pinned_host` so TPU PjRt
  # does not reject direct host broadcasts, then issue one batched `jax.device_put`.
  has_pinned_host = any(
      isinstance(s, jax.sharding.NamedSharding) and s.memory_kind == "pinned_host" for s in target_leaves
  )
  device_shardings = jax.tree_util.tree_map(
      lambda s: s.with_memory_kind("device")
      if isinstance(s, jax.sharding.NamedSharding) and s.memory_kind == "pinned_host"
      else s,
      target_shardings,
  )
  broadcasted = jax.jit(
      lambda t: jax.tree_util.tree_map(
          lambda x: jnp.broadcast_to(x, (num_replicas, *x.shape)) if hasattr(x, "shape") and hasattr(x, "dtype") else x,
          t,
      ),
      out_shardings=device_shardings,
  )(tree)
  if has_pinned_host:
    return jax.device_put(broadcasted, target_shardings)
  return broadcasted


def _init_outer_opt_state(outer_optimizer: optax.GradientTransformation, params: Any) -> Any:
  """Initializes outer optimizer state preserving leaf shardings and `memory_kind`."""
  abstract_opt_state = jax.eval_shape(outer_optimizer.init, params)
  # `jax.eval_shape` drops `sharding` from `ShapeDtypeStruct` outputs;
  # re-attach each param leaf's sharding (including `memory_kind`) onto
  # matching momentum trace leaves so Orbax and concrete init preserve placement.
  if isinstance(abstract_opt_state, tuple) and abstract_opt_state and isinstance(abstract_opt_state[0], optax.TraceState):
    trace_with_sharding = jax.tree_util.tree_map(
        lambda trace_leaf, param_leaf: (
            jax.ShapeDtypeStruct(
                trace_leaf.shape,
                trace_leaf.dtype,
                sharding=getattr(param_leaf, "sharding", None),
            )
            if isinstance(trace_leaf, jax.ShapeDtypeStruct)
            else trace_leaf
        ),
        abstract_opt_state[0].trace,
        params,
    )
    abstract_opt_state = (optax.TraceState(trace=trace_with_sharding), *abstract_opt_state[1:])

  if any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree_util.tree_leaves(params)):
    return abstract_opt_state

  target_shardings = jax.tree_util.tree_map(
      lambda leaf: getattr(leaf, "sharding", None)
      if isinstance(leaf, jax.ShapeDtypeStruct)
      and isinstance(getattr(leaf, "sharding", None), jax.sharding.NamedSharding)
      else None,
      abstract_opt_state,
  )
  target_leaves = jax.tree_util.tree_leaves(target_shardings)
  has_named_sharding = any(isinstance(s, jax.sharding.NamedSharding) for s in target_leaves)
  if not has_named_sharding:
    return jax.tree_util.tree_map(
        lambda leaf: jnp.zeros(leaf.shape, dtype=leaf.dtype) if isinstance(leaf, jax.ShapeDtypeStruct) else leaf,
        abstract_opt_state,
    )

  # Initialize zeros on device in one jitted call, then issue one batched `jax.device_put`
  # for any `pinned_host` leaves so TPU PjRt does not fail `lax.full` directly on host.
  has_pinned_host = any(
      isinstance(s, jax.sharding.NamedSharding) and s.memory_kind == "pinned_host" for s in target_leaves
  )
  device_shardings = jax.tree_util.tree_map(
      lambda s: s.with_memory_kind("device")
      if isinstance(s, jax.sharding.NamedSharding) and s.memory_kind == "pinned_host"
      else s,
      target_shardings,
  )
  zeros_tree = jax.jit(
      lambda: jax.tree_util.tree_map(
          lambda leaf: jnp.zeros(leaf.shape, dtype=leaf.dtype) if isinstance(leaf, jax.ShapeDtypeStruct) else leaf,
          abstract_opt_state,
      ),
      out_shardings=device_shardings,
  )()
  if has_pinned_host:
    return jax.device_put(zeros_tree, target_shardings)
  return zeros_tree


def to_diloco_checkpoint_dict(state: Any, config: Any = None) -> dict[str, Any]:
  """Packages a DiLoCoTrainState or abstract state into an Orbax-serializable checkpoint dictionary.

  Saves / Serializes:
    1. inner_state: per-replica model weights + Adam first/second moment buffers
    (m, v) + step
    2. params: outer global model weights
    3. outer_opt_state: outer SGD Nesterov momentum state
    4. step: global step counter

  Args:
    state: The DiLoCoTrainState instance or single-replica state (for abstract
      restore targets).
    config: MaxText configuration object.

  Returns:
    A dictionary formatted for Orbax saving / restoring.
  """
  if isinstance(state, diloco.DiLoCoTrainState):
    inner_state = state.inner_state
    params = state.params
    outer_opt_state = state.outer_opt_state
    step = state.step
  elif hasattr(state, "inner_state"):
    inner_state = state.inner_state
    params = getattr(state, "params", None)
    outer_opt_state = getattr(state, "outer_opt_state", None)
    step = getattr(state, "step", jnp.array(0, dtype=jnp.uint32))
  else:
    # Single-replica state (e.g. abstract TrainStateNNX passed during checkpoint restoration)
    num_replicas = _get_num_diloco_replicas(config)
    inner_state = _add_diloco_dim_tree(state, num_replicas)

    if hasattr(state, "model"):
      _, params, _ = nnx.split(state.model, nnx.Param, ...)
      params = params.to_pure_dict() if hasattr(params, "to_pure_dict") else params
    elif hasattr(state, "params"):
      params = state.params
    else:
      params = state

    outer_optimizer = optax.sgd(
        getattr(config, "diloco_outer_lr", 0.1),
        momentum=getattr(config, "diloco_outer_momentum", 0.9),
        nesterov=True,
    )
    outer_opt_state = _init_outer_opt_state(outer_optimizer, params)
    step = getattr(getattr(state, "optimizer", None), "step", jnp.array(0, dtype=jnp.uint32))

  # 1. Inner state: convert per-replica NNX state to Linen checkpoint layout
  if isinstance(inner_state, (nnx.State, train_state_nnx.TrainStateNNX)):
    inner_state_dict = train_state_nnx.to_checkpoint_dict(inner_state)
  elif hasattr(inner_state, "to_pure_dict"):
    inner_state_dict = inner_state.to_pure_dict()
  elif isinstance(inner_state, dict):
    inner_state_dict = inner_state
  else:
    inner_state_dict = inner_state

  # 2. Outer params: outer global model parameters
  if hasattr(params, "to_pure_dict"):
    params_dict = params.to_pure_dict()
  elif isinstance(params, (nnx.State, nnx.Module)):
    params_dict = nnx.state(params).to_pure_dict()
  elif isinstance(params, dict):
    params_dict = params
  else:
    params_dict = params

  # 3. Outer optimizer state: outer SGD momentum trace
  # 4. Global step
  step_val = step.get_value() if hasattr(step, "get_value") else step

  # Wrap outer params in Linen on-disk layout {"params": ...} so items/params/params
  # matches standard MaxText checkpoint layout.
  if isinstance(params_dict, dict) and "params" not in params_dict:
    outer_params_dict = {"params": params_dict}
  else:
    outer_params_dict = params_dict

  return {
      "inner_state": inner_state_dict,
      "params": outer_params_dict,
      "outer_opt_state": outer_opt_state,
      "step": step_val,
  }


def from_diloco_checkpoint_dict(
    restored_dict: dict[str, Any],
    abstract_diloco_state: Any,
    config: Any = None,
) -> Any:
  """Restores a DiLoCoTrainState from an Orbax checkpoint dictionary.

  Supports:
    - Full DiLoCo checkpoints (restores inner_state, outer_opt_state, params,
    step).
    - Legacy / params-only checkpoints (restores params & step, broadcasts to
    inner_state,
      and initializes fresh optimizer states).

  Args:
    restored_dict: The dictionary loaded by Orbax.
    abstract_diloco_state: Abstract DiLoCoTrainState or TrainStateNNX with
      expected shapes.
    config: MaxText configuration object.

  Returns:
    A concrete DiLoCoTrainState instance.
  """
  if is_diloco_checkpoint(restored_dict):
    # Full multi-replica DiLoCo checkpoint restoration
    inner_dict = restored_dict["inner_state"]
    if isinstance(abstract_diloco_state, diloco.DiLoCoTrainState):
      abstract_inner = abstract_diloco_state.inner_state
    else:
      num_replicas = _get_num_diloco_replicas(config)
      abstract_inner = _add_diloco_dim_tree(abstract_diloco_state, num_replicas)

    if isinstance(abstract_inner, nnx.Module):
      abstract_inner = nnx.state(abstract_inner)

    if isinstance(abstract_inner, (nnx.State, train_state_nnx.TrainStateNNX)):
      linen_state, aux_state, ephemeral = train_state_nnx.split_for_checkpoint(abstract_inner)
      weights = train_state_nnx.from_linen_checkpoint_dict(inner_dict)
      if "model" in weights:
        nnx.replace_by_pure_dict(linen_state, {"model": weights["model"]})
      if "optimizer" in weights:
        nnx.replace_by_pure_dict(linen_state, {"optimizer": weights["optimizer"]})
      nnx_aux = inner_dict.get("nnx_aux")
      if nnx_aux:
        train_state_nnx.apply_checkpoint_aux(aux_state, nnx_aux)
      inner_state = nnx.merge_state(linen_state, aux_state, ephemeral)
    else:
      inner_state = inner_dict

    params = restored_dict["params"]
    if isinstance(params, dict) and "params" in params:
      params = params["params"]
    outer_opt_state = restored_dict["outer_opt_state"]
    step = restored_dict["step"]

    return diloco.DiLoCoTrainState(
        inner_state=inner_state,
        params=params,
        outer_opt_state=outer_opt_state,
        step=step,
    )

  # Legacy checkpoint fallback (only params / model and step present)
  raw_params = None
  if "params" in restored_dict:
    raw_params = restored_dict["params"]
    if isinstance(raw_params, dict) and "params" in raw_params:
      raw_params = raw_params["params"]
  elif "model" in restored_dict:
    raw_params = restored_dict["model"]
  else:
    raw_params = restored_dict

  step = restored_dict.get("step", jnp.array(0, dtype=jnp.uint32))

  num_replicas = _get_num_diloco_replicas(config)
  broadcasted_model_params = _add_diloco_dim_tree(raw_params, num_replicas)

  if isinstance(abstract_diloco_state, diloco.DiLoCoTrainState):
    abstract_inner = abstract_diloco_state.inner_state
  else:
    abstract_inner = _add_diloco_dim_tree(abstract_diloco_state, num_replicas)

  inner_state = replace_nnx_model_params(abstract_inner, broadcasted_model_params)

  outer_optimizer = optax.sgd(
      getattr(config, "diloco_outer_lr", 0.1),
      momentum=getattr(config, "diloco_outer_momentum", 0.9),
      nesterov=True,
  )
  outer_opt_state = _init_outer_opt_state(outer_optimizer, raw_params)

  return diloco.DiLoCoTrainState(
      inner_state=inner_state,
      params=raw_params,
      outer_opt_state=outer_opt_state,
      step=step,
  )
