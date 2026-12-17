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

"""All-or-nothing internal checkpoints for resuming MaxText DP-SFT.

A DP-SFT run resumes privately only if everything that determines the next noise draw and the next batch is restored
together: the LoRA weights, the optimizer state (which holds the noise state of ``dp_plan.noise_addition_transform``),
the sampler position and the secret sampler key. Restoring a subset would replay noise, redraw batches or break the
privacy accounting, so ``DPCheckpointManager`` writes all of them in one Orbax step and refuses to restore a step that
lacks any of them or was saved for another privacy mechanism. These checkpoints hold secrets: keep them internal.
"""

from collections.abc import Callable, Mapping
import dataclasses
from typing import Any, override

from flax import nnx
import jax
import numpy as np
from tunix.sft import checkpoint_manager
from tunix.sft import peft_trainer

_SCHEMA_VERSION = 1
_LORA_PARAMS = "lora_params"
_OPTIMIZER_STATE = "optimizer_state"
_SAMPLER_KEY = "dp_sampler_key"
_CHECKPOINTABLES = (_LORA_PARAMS, _OPTIMIZER_STATE, _SAMPLER_KEY)
_METADATA_KEY = "dp_sft"


@dataclasses.dataclass(frozen=True)
class DPRunState:
  """Host-side DP state checkpointed with the weights and the optimizer state. Holds a secret.

  Attributes:
    sampler_key: The secret ``np.uint32`` key of the Poisson sampler.
    sampler_state: ``dp_sampler.get_state()``: the sampler position and a commitment to its draws.
    mechanism: Identifies the privacy mechanism of the run; a resumed run must have the same.
  """

  sampler_key: np.ndarray
  sampler_state: Mapping[str, Any]
  mechanism: Mapping[str, Any]


def _is_prng_key(x: Any) -> bool:
  return isinstance(x, jax.Array) and jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)


def _path_name(path: tuple[Any, ...]) -> str:
  return ".".join(str(getattr(k, "key", getattr(k, "idx", getattr(k, "name", k)))) for k in path)


def _flatten_for_orbax(tree: Any) -> dict[str, Any]:
  """Flat ``{path: leaf}`` view of ``tree`` that Orbax can save.

  Typed PRNG keys (such as the noise key) become their raw key data. Zero-size arrays (such as the empty noise buffer
  of single-band DP-SGD) hold no data and Orbax refuses them, so they are left out and recreated on restore.

  Args:
    tree: A PyTree of arrays.

  Returns:
    The non-empty leaves, keyed by their paths.
  """
  flat = {}
  for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
    if _is_prng_key(leaf):
      leaf = jax.random.key_data(leaf)
    if getattr(leaf, "size", 1):
      name = _path_name(path)
      if name in flat:
        raise ValueError(f"Two optimizer state leaves share the checkpoint name {name!r}.")
      flat[name] = leaf
  return flat


def _unflatten_from_orbax(flat: Mapping[str, Any], like: Any) -> Any:
  """Inverts ``_flatten_for_orbax(like)`` for restored ``flat`` values."""
  leaves_with_paths, treedef = jax.tree_util.tree_flatten_with_path(like)
  leaves = []
  for path, like_leaf in leaves_with_paths:
    if not getattr(like_leaf, "size", 1):
      leaves.append(like_leaf)
    elif _is_prng_key(like_leaf):
      leaves.append(jax.random.wrap_key_data(flat[_path_name(path)], impl=jax.random.key_impl(like_leaf)))
    else:
      leaves.append(flat[_path_name(path)])
  return jax.tree_util.tree_unflatten(treedef, leaves)


def _mesh_of(tree: Any) -> jax.sharding.Mesh | jax.sharding.AbstractMesh:
  """The device mesh of the (LoRA) arrays in ``tree``."""
  for leaf in jax.tree.leaves(tree):
    if isinstance(leaf, jax.Array) and isinstance(leaf.sharding, jax.sharding.NamedSharding):
      return leaf.sharding.mesh
  raise ValueError("DP-SFT checkpoints need LoRA weights placed on a device mesh.")


def _on_mesh(flat: Mapping[str, Any], mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh) -> dict[str, Any]:
  """Replicates single-device arrays (counters created outside jit) over ``mesh``: Orbax saves global arrays only."""
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

  def place(x):
    if not isinstance(x, jax.Array) or isinstance(x.sharding, jax.sharding.NamedSharding):
      return x
    value = np.asarray(x)
    return jax.make_array_from_callback(x.shape, replicated, lambda index: value[index])

  return {name: place(x) for name, x in flat.items()}


def _abstract(tree: Any, mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh) -> Any:
  """Restore targets with the shardings of ``tree``; single-device scalars (step counts) come back replicated."""

  def to_struct(x):
    if not isinstance(x, jax.Array):
      return x
    sharding = x.sharding
    if not isinstance(sharding, jax.sharding.NamedSharding):
      sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    return jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding)

  return jax.tree.map(to_struct, tree)


class DPCheckpointManager(checkpoint_manager.CheckpointManager):
  """Tunix checkpoint manager that saves and restores the coupled DP-SFT state as one unit.

  ``PeftTrainer.train()`` calls ``save`` after every update, as with the base class, but each saved step holds the LoRA
  weights, the full optimizer state and the sampler key and position, with ``run_state_fn`` validating the run before
  anything is written. Restore with ``restore_dp_state``; the base class's partial ``maybe_restore`` is refused.
  """

  def __init__(
      self,
      training_config: peft_trainer.TrainingConfig,
      run_state_fn: Callable[[int], DPRunState],
  ):
    """Initializes the manager.

    Args:
      training_config: Tunix config with the checkpoint directory (``None`` disables checkpointing) and the save
        interval, async and retention options.
      run_state_fn: Returns the validated host-side state to save after a given number of updates. It is called only
        when a step is saved.
    """
    super().__init__(training_config.checkpoint_root_directory, training_config.checkpointing_options)
    self._run_state_fn = run_state_fn

  @override
  def save(
      self,
      step: int,
      model: nnx.Module,
      optimizer: nnx.Optimizer | None = None,
      save_only_lora_params: bool = False,
      force: bool = False,
      custom_metadata: Mapping[str, Any] | None = None,
  ) -> bool:
    """Saves the full DP state after ``step`` updates if the save policy (or ``force``) asks for it."""
    del save_only_lora_params, custom_metadata  # Always LoRA-only, with the DP metadata.
    if self._checkpointer is None or step == 0:
      return False
    if optimizer is None:
      raise ValueError("A DP-SFT checkpoint must include the optimizer state, which holds the noise state.")
    if not force and not self._checkpointer.should_save(step):
      return False
    run_state = self._run_state_fn(step)
    lora_params = nnx.as_pure(nnx.state(model, nnx.LoRAParam))
    optimizer_state = _flatten_for_orbax(nnx.as_pure(nnx.state(optimizer, nnx.optimizer.OptState)))
    checkpointables = {
        _LORA_PARAMS: lora_params,
        _OPTIMIZER_STATE: _on_mesh(optimizer_state, _mesh_of(lora_params)),
        _SAMPLER_KEY: {"key": np.asarray(run_state.sampler_key, dtype=np.uint32)},
    }
    metadata = {
        _METADATA_KEY: {
            "schema": _SCHEMA_VERSION,
            "step": step,
            "sampler_state": dict(run_state.sampler_state),
            "mechanism": dict(run_state.mechanism),
        }
    }
    return self._save_checkpointables(step, checkpointables, force, metadata)

  @override
  def maybe_restore(self, *args, **kwargs):
    raise NotImplementedError("A DP-SFT checkpoint is restored as a whole, with restore_dp_state.")

  def restore_dp_state(
      self,
      step: int,
      model: nnx.Module,
      optimizer: nnx.Optimizer,
      mechanism: Mapping[str, Any],
  ) -> DPRunState:
    """Restores the LoRA weights and the optimizer state of ``step`` in place and returns the saved run state.

    Args:
      step: The saved step to resume from.
      model: The model; its LoRA weights are restored.
      optimizer: The DP optimizer; its full state, including the noise state, is restored.
      mechanism: The privacy mechanism of the running job; it must equal the saved one.

    Returns:
      The saved sampler key and position, to restore into the sampler.

    Raises:
      ValueError: If the step lacks any part of the DP state, or was saved by another privacy mechanism or schema.
    """
    if self._checkpointer is None:
      raise ValueError("Checkpointing is disabled; there is no DP-SFT checkpoint to restore.")
    saved = self._checkpointer.checkpointables_metadata(step)
    saved_items = saved.metadata if saved is not None else None
    missing = [name for name in _CHECKPOINTABLES if name not in (saved_items or {})]
    custom_metadata = saved.custom_metadata if saved is not None else None
    dp_metadata = custom_metadata.get(_METADATA_KEY) if isinstance(custom_metadata, dict) else None
    if missing or not isinstance(dp_metadata, dict):
      raise ValueError(
          f"Refusing to resume DP-SFT from step {step}: the checkpoint lacks {missing or [_METADATA_KEY]}. Restoring only"
          " part of the DP state could replay noise or redraw batches."
      )
    sampler_state = dp_metadata.get("sampler_state")
    saved_mechanism = dp_metadata.get("mechanism")
    if (
        dp_metadata.get("schema") != _SCHEMA_VERSION
        or dp_metadata.get("step") != step
        or not isinstance(sampler_state, dict)
        or not isinstance(saved_mechanism, dict)
    ):
      raise ValueError(f"Refusing to resume DP-SFT from step {step}: unexpected checkpoint metadata {dp_metadata}.")
    if saved_mechanism != dict(mechanism):
      raise ValueError(
          f"Refusing to resume DP-SFT from step {step}: it was saved for another privacy mechanism"
          f" ({saved_mechanism}, now {dict(mechanism)}), which would break the privacy accounting."
      )
    lora_params = nnx.as_pure(nnx.state(model, nnx.LoRAParam))
    optimizer_state = nnx.as_pure(nnx.state(optimizer, nnx.optimizer.OptState))
    mesh = _mesh_of(lora_params)
    restored = self._checkpointer.load_checkpointables(
        step,
        {
            _LORA_PARAMS: _abstract(lora_params, mesh),
            _OPTIMIZER_STATE: _abstract(_flatten_for_orbax(optimizer_state), mesh),
            _SAMPLER_KEY: {"key": np.ndarray},
        },
    )
    nnx.update(model, restored[_LORA_PARAMS])
    nnx.update(optimizer, _unflatten_from_orbax(restored[_OPTIMIZER_STATE], optimizer_state))
    return DPRunState(
        sampler_key=np.asarray(restored[_SAMPLER_KEY]["key"], dtype=np.uint32),
        sampler_state=sampler_state,
        mechanism=saved_mechanism,
    )
