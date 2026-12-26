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

"""Orbax-backed outer checkpointing for Decoupled DiLoCo synchronizer state.

Persists outer model parameters and optimizer trace via Orbax StandardSave /
StandardRestore while storing host-only `SyncerPolicyState` and optional
`TokenCounters` via JsonSave / JsonRestore so host metadata remains completely
free of device arrays across restarts.
"""

from collections.abc import Sequence
import copy
from dataclasses import dataclass
from typing import Any

from etils import epath
import numpy as np
import orbax.checkpoint as ocp

from maxtext.trainers.diloco.utils.policy import SyncerPolicyState
from maxtext.trainers.diloco.utils.weighted_metrics import TokenCounters

PyTree = Any

_ITEM_OUTER_PARAMS = "outer_params"
_ITEM_OUTER_TRACE = "outer_trace"
_ITEM_METADATA = "metadata"
_ITEM_NAMES = (_ITEM_OUTER_PARAMS, _ITEM_OUTER_TRACE, _ITEM_METADATA)


def _as_host_int(value: Any, *, field_name: str) -> int:
  """Converts a Python/NumPy integer scalar to `int`, rejecting bools and JAX arrays."""
  cls_module = getattr(type(value), "__module__", "")
  if cls_module == "jax" or cls_module.startswith("jax.") or cls_module.startswith("jaxlib"):
    raise TypeError(f"{field_name} must be a Python or NumPy integer (no JAX arrays), got {type(value).__name__}.")
  if isinstance(value, bool):
    raise TypeError(f"{field_name} must be an integer, got bool ({value!r}).")
  if isinstance(value, (int, np.integer)):
    return int(value)
  raise TypeError(f"{field_name} must be a Python or NumPy integer, got {type(value).__name__}.")


@dataclass
class OuterCheckpointState:
  """Complete synchronizer state persisted by `OuterCheckpointer`.

  Attributes:
    outer_params: PyTree of outer global parameter arrays (JAX or NumPy).
    outer_trace: PyTree of outer optimizer momentum/trace arrays (JAX or NumPy).
    policy_state: Pure host-side `SyncerPolicyState` (zero JAX arrays).
    token_counters: Optional host-side `TokenCounters` for weighted merging.
  """

  outer_params: PyTree
  outer_trace: PyTree
  policy_state: SyncerPolicyState
  token_counters: TokenCounters | None = None

  def __post_init__(self) -> None:
    if not isinstance(self.policy_state, SyncerPolicyState):
      raise TypeError(f"policy_state must be a SyncerPolicyState, got {type(self.policy_state).__name__}.")
    if self.token_counters is not None and not isinstance(self.token_counters, TokenCounters):
      raise TypeError(f"token_counters must be a TokenCounters or None, got {type(self.token_counters).__name__}.")


class OuterCheckpointer:
  """Orbax `CheckpointManager` wrapper for Decoupled DiLoCo outer state.

  Enforces strictly monotonic syncer step watermarks across saves (including
  across process restarts on the same checkpoint directory) and verifies that
  each saved step matches `state.policy_state.timestamp.vector_timestamp.syncer_step`.
  """

  def __init__(
      self,
      directory: str | epath.Path,
      *,
      max_to_keep: int | None = None,
      save_interval_steps: int = 1,
      enable_async_checkpointing: bool = False,
      create: bool = True,
  ) -> None:
    self._directory = epath.Path(directory)
    if max_to_keep is not None:
      max_to_keep = _as_host_int(max_to_keep, field_name="max_to_keep")
      if max_to_keep < 1:
        raise ValueError(f"max_to_keep must be >= 1 when specified, got {max_to_keep}.")
    save_interval = _as_host_int(save_interval_steps, field_name="save_interval_steps")
    if save_interval < 1:
      raise ValueError(f"save_interval_steps must be >= 1, got {save_interval}.")

    options = ocp.CheckpointManagerOptions(
        max_to_keep=max_to_keep,
        save_interval_steps=save_interval,
        enable_async_checkpointing=bool(enable_async_checkpointing),
        create=bool(create),
    )
    self._manager = ocp.CheckpointManager(
        self._directory,
        options=options,
        item_names=_ITEM_NAMES,
    )

  @property
  def directory(self) -> epath.Path:
    """Returns the root directory managed by this checkpointer."""
    return self._directory

  def latest_step(self) -> int | None:
    """Returns the latest saved syncer step, or `None` if no checkpoints exist."""
    latest = self._manager.latest_step()
    return None if latest is None else int(latest)

  def all_steps(self) -> Sequence[int]:
    """Returns all saved syncer steps in ascending order."""
    return tuple(sorted(int(s) for s in self._manager.all_steps()))

  def save(self, step: int, state: OuterCheckpointState, force: bool = False) -> bool:
    """Saves `state` at syncer `step`, enforcing strict watermark monotonicity.

    Args:
      step: Non-negative syncer step matching
        `state.policy_state.timestamp.vector_timestamp.syncer_step`.
      state: `OuterCheckpointState` to persist.
      force: Passed through to Orbax `CheckpointManager.save` (e.g., to save
        outside `save_interval_steps`). Does not bypass strict watermark
        monotonicity against existing checkpoints.

    Returns:
      True if a checkpoint save was initiated/written, False otherwise.

    Raises:
      TypeError: If `step` is not a host int or `state` is not `OuterCheckpointState`.
      ValueError: If `step < 0`, `step` does not match `policy_state`'s syncer
        watermark, or `step <= latest_step()`.
    """
    step_i = _as_host_int(step, field_name="step")
    if step_i < 0:
      raise ValueError(f"step must be >= 0, got {step_i}.")
    if not isinstance(state, OuterCheckpointState):
      raise TypeError(f"state must be an OuterCheckpointState, got {type(state).__name__}.")

    policy_syncer_step = state.policy_state.timestamp.vector_timestamp.syncer_step
    if step_i != policy_syncer_step:
      raise ValueError(f"Checkpoint step ({step_i}) must equal policy_state syncer_step ({policy_syncer_step}).")

    latest = self.latest_step()
    if latest is not None and step_i <= latest:
      raise ValueError(
          f"Outer checkpoint step ({step_i}) must strictly exceed latest saved syncer "
          f"watermark ({latest}) to preserve strict watermark monotonicity."
      )

    metadata_payload: dict[str, Any] = {
        "syncer_step": step_i,
        "policy_state": copy.deepcopy(state.policy_state.to_dict()),
        "token_counters": None if state.token_counters is None else copy.deepcopy(state.token_counters.to_dict()),
    }

    return bool(
        self._manager.save(
            step_i,
            args=ocp.args.Composite(
                outer_params=ocp.args.StandardSave(state.outer_params),
                outer_trace=ocp.args.StandardSave(state.outer_trace),
                metadata=ocp.args.JsonSave(metadata_payload),
            ),
            force=bool(force),
        )
    )

  def restore(
      self,
      step: int | None = None,
      abstract_outer_params: PyTree | None = None,
      abstract_outer_trace: PyTree | None = None,
  ) -> OuterCheckpointState | None:
    """Restores an `OuterCheckpointState` from the latest or requested `step`.

    Args:
      step: Syncer step to restore. When `None`, restores `latest_step()` (or
        returns `None` if no checkpoint exists yet).
      abstract_outer_params: Optional abstract PyTree (e.g., `jax.ShapeDtypeStruct`
        leaves with target shardings) passed to `StandardRestore`.
      abstract_outer_trace: Optional abstract PyTree for `outer_trace` passed to
        `StandardRestore`.

    Returns:
      Restored `OuterCheckpointState`, or `None` if `step is None` and the
      directory contains no checkpoints.

    Raises:
      FileNotFoundError: If an explicit `step` does not exist in `all_steps()`.
      ValueError: If restored metadata's syncer step disagrees with `target_step`.
    """
    self.wait_until_finished()
    if step is None:
      target_step = self.latest_step()
      if target_step is None:
        return None
    else:
      target_step = _as_host_int(step, field_name="step")
      if target_step not in self.all_steps():
        raise FileNotFoundError(f"No outer checkpoint found at step {target_step} in {self._directory}.")

    restored = self._manager.restore(
        target_step,
        args=ocp.args.Composite(
            outer_params=ocp.args.StandardRestore(abstract_outer_params),
            outer_trace=ocp.args.StandardRestore(abstract_outer_trace),
            metadata=ocp.args.JsonRestore(),
        ),
    )

    metadata_payload = restored[_ITEM_METADATA]
    policy_state = SyncerPolicyState.from_dict(metadata_payload["policy_state"])
    if policy_state.timestamp.vector_timestamp.syncer_step != target_step:
      raise ValueError(
          f"Restored policy_state syncer_step ({policy_state.timestamp.vector_timestamp.syncer_step}) "
          f"does not match restored checkpoint step ({target_step})."
      )

    raw_counters = metadata_payload.get("token_counters")
    token_counters = None if raw_counters is None else TokenCounters.from_dict(raw_counters)

    return OuterCheckpointState(
        outer_params=restored[_ITEM_OUTER_PARAMS],
        outer_trace=restored[_ITEM_OUTER_TRACE],
        policy_state=policy_state,
        token_counters=token_counters,
    )

  def wait_until_finished(self) -> None:
    """Blocks until any in-flight asynchronous checkpoint operations complete."""
    self._manager.wait_until_finished()

  def close(self) -> None:
    """Waits for pending operations and releases underlying Orbax resources."""
    self._manager.close()

  def __enter__(self) -> "OuterCheckpointer":
    return self

  def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
    self.close()
