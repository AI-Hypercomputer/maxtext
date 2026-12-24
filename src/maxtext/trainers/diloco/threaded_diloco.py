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

"""Threaded (non-SPMD) streaming DiLoCo.

One Python thread per learner drives that learner's slice of the `diloco` mesh axis with the regular MaxText train
step, and a syncer runs the outer optimizer on the learners' colocated CPU devices. Every `steps_between_syncs`
steps each learner extracts one parameter fragment and hands it to the syncer; tau
(`num_communication_overlapping_steps`) steps later it applies the synced fragment. Transfers and the outer step run
off the accelerators' critical path, so the train step only pays for the extract and apply kernels.

The outer state starts from learner 0's initial parameters, as in SPMD DiLoCo. With
`threaded_diloco_replicate_outer_step` (default), the learners' colocated CPU submeshes are stacked along `diloco`
into a single syncer mesh via `concatenate_by_mesh_axis` / `split_by_mesh_axis`, and an XLA all-reduce averages the
fragments across learners without an all-to-all or shard-0 bottleneck while keeping each learner's result local.
When False, only learner 0's CPU devices hold the outer state and run the outer step.

A failure in any thread aborts the shared transport in legacy mode (`diloco_min_ready_learners == 0`), which stops
every other thread within about a second; the failure that caused the abort is the one re-raised. When
`diloco_min_ready_learners > 0`, failed learners are isolated via `ThreadedTransport.mark_learner_unavailable` and
`MinimumReadyPolicy` so remaining healthy learners continue as long as quorum is reachable. Outer state can optionally
be checkpointed via Orbax when `diloco_outer_checkpoint_dir` is configured.

All learners and the syncer live in one process, i.e. this needs a single controller such as Pathways.
"""

from collections.abc import Sequence
import collections
import concurrent.futures
import contextlib
import datetime
import functools
import queue
import threading
import traceback
from typing import Any, Callable

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax.experimental import colocated_python
import jax.numpy as jnp
import numpy as np
from pathwaysutils.experimental import concatenate_by_mesh_axis
from pathwaysutils.experimental import split_by_mesh_axis

from maxtext.common import metric_logger
from maxtext.common import profiler
from maxtext.common.goodput import GoodputEvent, RECORD_JOB_END_TIME, maybe_record_goodput, record_goodput
from maxtext.configs.types import ProfilerType
from maxtext.trainers.diloco.threaded_transport import (
    ThreadedTransport,
    TransportAborted,
    UnavailableError,
)
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.diloco.utils import merging
from maxtext.trainers.diloco.utils.fragmenter import FragmentedTreeManipulator, get_streaming_schedule
from maxtext.trainers.diloco.utils.minimum_ready_policy import MinimumReadyPolicy, QuorumConfig
from maxtext.trainers.diloco.utils.outer_checkpointing import OuterCheckpointState, OuterCheckpointer
from maxtext.trainers.diloco.utils.policy import SyncerPolicyState
from maxtext.trainers.diloco.utils.streaming_policy import StreamingLearnerPolicy
from maxtext.trainers.diloco.utils.timestamps import CompositeTimestamp
from maxtext.trainers.diloco.utils.transport_protocol import DecoupledTransport
from maxtext.trainers.diloco.utils.weighted_metrics import TokenCounters, WeightStrategy
from maxtext.utils import diloco_sharding
from maxtext.utils import exceptions
from maxtext.utils import max_logging
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from maxtext.utils import train_utils

# Mailbox key step of the initial outer-state fragments; sync fragments are keyed by (sync_step, fragment_idx).
_INIT_STEP = -1
# Config fields that scale with the number of devices and must be divided among the learners.
_PER_LEARNER_FIELDS = (
    "global_batch_size_to_train_on",
    "global_batch_size_to_load",
    "micro_batch_size_to_train_on",
    "global_batch_size_to_eval_on",
    "global_batch_size_to_load_eval",
    "micro_batch_size_to_eval_on",
    "num_target_devices",
)
# Syncer threads running outer steps. Different fragments can be in flight at once (a fragment's outer step can
# still be running when the next sync's fragments arrive); outer steps of one fragment never overlap.
_OUTER_STEP_WORKERS = 4
# Logging tasks a learner may queue before it waits for the logging thread to catch up.
_MAX_PENDING_LOG_TASKS = 64


def make_learner_config(config, learner_idx: int):
  """Returns the config a learner uses to train on its own slice, without the `diloco` mesh axis.

  `config.replace` does not re-run validation, so every field derived from the stripped `diloco` axis is updated
  here. The DiLoCo fragmentation fields (`num_diloco_fragments`, `diloco_bucketize_non_scanned`) are kept although
  `enable_streaming_diloco` is False: the learner builds its fragmenter from them.

  Raises:
    ValueError: A per-learner field is not divisible by the number of learners.
  """
  num_learners = config.num_diloco_replicas
  updates = {}
  for field in _PER_LEARNER_FIELDS:
    value = getattr(config, field)
    if not value:
      continue
    if value % num_learners:
      raise ValueError(f"Threaded DiLoCo splits {field}={value} among {num_learners} learners; it must be divisible.")
    updates[field] = value // num_learners
  keep = [axis != "diloco" for axis in config.mesh_axes]
  updates.update(
      mesh_axes=[axis for axis, k in zip(config.mesh_axes, keep) if k],
      ici_parallelism=[p for p, k in zip(config.ici_parallelism, keep) if k],
      dcn_parallelism=[p for p, k in zip(config.dcn_parallelism, keep) if k],
      logical_axis_rules=diloco_sharding.remove_mesh_axis_from_rules(config.logical_axis_rules),
      logical_axis_rules_for_eval=diloco_sharding.remove_mesh_axis_from_rules(config.logical_axis_rules_for_eval),
      enable_diloco=False,
      enable_streaming_diloco=False,
      num_data_replicas_per_process=num_learners,
      data_replica_index=learner_idx,
      run_name=f"{config.run_name}_learner_{learner_idx}",
  )
  if learner_idx != 0:
    # Outputs with fixed file names or process-wide state are written by learner 0 only; every learner still writes
    # its own TensorBoard run (named after `run_name`). ManagedMLDiagnostics is a process-wide singleton.
    updates.update(
        profiler=ProfilerType.NONE, gcs_metrics=False, metrics_file="", enable_wandb=False, managed_mldiagnostics=False
    )
  return config.replace(**updates)


def outer_step_targets(config) -> list[int]:
  """Learners whose colocated CPU devices run the outer step."""
  return list(range(config.num_diloco_replicas)) if config.threaded_diloco_replicate_outer_step else [0]


def sync_steps(config) -> list[int]:
  """Completed-step counts after which a fragment is synced (the SPMD streaming DiLoCo schedule)."""
  steps_between_syncs, _ = get_streaming_schedule(config)
  return [s for s in range(1, config.steps + 1) if s % steps_between_syncs == 0]


def fragment_for_sync_step(config, sync_step: int) -> int:
  steps_between_syncs, period = get_streaming_schedule(config)
  return (sync_step % period) // steps_between_syncs


def _zeros_like(fragment: fragment_transfer.TransferFragment) -> fragment_transfer.TransferFragment:
  # Not jitted: a jitted `zeros_like` has no data dependency and lands on a single default device.
  return {k: jnp.zeros(v.shape, v.dtype, device=v.sharding) for k, v in fragment.items()}


def _expand_mesh_with_diloco(mesh: jax.sharding.Mesh) -> jax.sharding.Mesh:
  """Prepends a size-1 `diloco` axis to a per-learner CPU submesh so it can be concatenated across learners."""
  return jax.sharding.Mesh(
      np.expand_dims(mesh.devices, axis=0),
      axis_names=("diloco", *mesh.axis_names),
      axis_types=(jax.sharding.AxisType.Auto, *mesh.axis_types),
  )


@functools.lru_cache(maxsize=None)
def _jit_expand_fragment(
    mesh: jax.sharding.Mesh,
    key_specs: tuple[tuple[str, jax.sharding.PartitionSpec, str | None], ...],
):
  out_shardings = {
      key: jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, *spec), memory_kind=memory_kind)
      for key, spec, memory_kind in key_specs
  }
  return jax.jit(
      lambda fragment: {key: jnp.expand_dims(value, axis=0) for key, value in fragment.items()},
      out_shardings=out_shardings,
  )


def _named_sharding(array: jax.Array) -> jax.sharding.NamedSharding:
  if not isinstance(array.sharding, jax.sharding.NamedSharding):
    raise ValueError(f"Expected NamedSharding on transfer fragment leaf, got {array.sharding!r}.")
  return array.sharding


def _prepend_diloco_dim(
    fragment: fragment_transfer.TransferFragment, expanded_mesh: jax.sharding.Mesh
) -> fragment_transfer.TransferFragment:
  """Prepends a size-1 `diloco` dimension locally on a learner's CPU submesh before `concatenate_by_mesh_axis`."""
  if not fragment:
    return fragment
  shardings = {key: _named_sharding(value) for key, value in fragment.items()}
  local_mesh = next(iter(shardings.values())).mesh
  if not isinstance(local_mesh, jax.sharding.Mesh):
    raise ValueError(f"Expected concrete Mesh on transfer fragment leaf, got {local_mesh!r}.")
  key_specs = tuple((key, shardings[key].spec, shardings[key].memory_kind) for key in sorted(fragment))
  expanded = _jit_expand_fragment(local_mesh, key_specs)(fragment)
  target_shardings = {
      key: jax.sharding.NamedSharding(
          expanded_mesh,
          jax.sharding.PartitionSpec("diloco", *shardings[key].spec),
          memory_kind=shardings[key].memory_kind,
      )
      for key in fragment
  }
  return jax.device_put(expanded, target_shardings)


def _stacked_outer_step_body(
    outer: fragment_transfer.TransferFragment,
    trace: fragment_transfer.TransferFragment,
    stacked_learners: fragment_transfer.TransferFragment,
    *,
    learning_rate: float,
    momentum: float,
) -> tuple[fragment_transfer.TransferFragment, fragment_transfer.TransferFragment]:
  """Traced body of `_stacked_nesterov_outer_step` on the unified `syncer_mesh`."""
  new_outer, new_trace = {}, {}
  for key, outer_value in outer.items():
    outer_f32 = outer_value.astype(jnp.float32)
    # `stacked_learners[key]` has shape (M, N) sharded along `diloco`, so `jnp.mean(..., axis=0)` compiles to an XLA
    # all-reduce across learners without an all-to-all or shard-0 bottleneck.
    pseudo_grad = jnp.mean(outer_f32[None, :] - stacked_learners[key].astype(jnp.float32), axis=0)
    trace_value = momentum * trace[key].astype(jnp.float32) + pseudo_grad
    update = learning_rate * (pseudo_grad + momentum * trace_value)
    new_outer[key] = (outer_f32 - update).astype(outer_value.dtype)
    new_trace[key] = trace_value.astype(trace[key].dtype)
  return new_outer, new_trace


@functools.lru_cache(maxsize=None)
def _jit_stacked_outer_step(shardings: tuple[tuple[str, Any, Any], ...], learning_rate: float, momentum: float):
  out_shardings = ({key: o for key, o, _ in shardings}, {key: t for key, _, t in shardings})
  return jax.jit(
      functools.partial(_stacked_outer_step_body, learning_rate=learning_rate, momentum=momentum),
      out_shardings=out_shardings,
      # Donate `trace` only; `outer` is returned as aliased submesh views via `split_by_mesh_axis(..., donate=False)`.
      donate_argnums=1,
  )


def _stacked_nesterov_outer_step(
    outer: fragment_transfer.TransferFragment,
    trace: fragment_transfer.TransferFragment,
    stacked_learners: fragment_transfer.TransferFragment,
    *,
    learning_rate: float,
    momentum: float,
) -> tuple[fragment_transfer.TransferFragment, fragment_transfer.TransferFragment]:
  """Runs one Nesterov outer step on a stacked `(diloco, ...)` syncer mesh using an XLA all-reduce over `diloco`."""
  shardings = tuple((key, outer[key].sharding, trace[key].sharding) for key in sorted(outer))
  return _jit_stacked_outer_step(shardings, learning_rate, momentum)(outer, trace, stacked_learners)


def _weighted_outer_step_body(
    outer: fragment_transfer.TransferFragment,
    trace: fragment_transfer.TransferFragment,
    learner_fragments: Sequence[fragment_transfer.TransferFragment],
    weights: jax.Array,
    *,
    learning_rate: float,
    momentum: float,
    use_decoupled_lerp: bool,
    eps: float,
) -> tuple[fragment_transfer.TransferFragment, fragment_transfer.TransferFragment]:
  """Traced body of `weighted_nesterov_outer_step` using `merging.lerp` or `merging.decoupled_lerp`."""
  merged = (
      merging.decoupled_lerp(learner_fragments, weights, eps=eps)
      if use_decoupled_lerp
      else merging.lerp(learner_fragments, weights)
  )
  new_outer, new_trace = {}, {}
  for key, outer_value in outer.items():
    outer_f32 = outer_value.astype(jnp.float32)
    pseudo_grad = outer_f32 - merged[key].astype(jnp.float32)
    trace_value = momentum * trace[key].astype(jnp.float32) + pseudo_grad
    update = learning_rate * (pseudo_grad + momentum * trace_value)
    new_outer[key] = (outer_f32 - update).astype(outer_value.dtype)
    new_trace[key] = trace_value.astype(trace[key].dtype)
  return new_outer, new_trace


@functools.lru_cache(maxsize=None)
def _jit_weighted_outer_step(
    shardings: tuple[tuple[str, Any, Any], ...],
    learning_rate: float,
    momentum: float,
    use_decoupled_lerp: bool,
    eps: float,
):
  out_shardings = ({key: o for key, o, _ in shardings}, {key: t for key, _, t in shardings})
  return jax.jit(
      functools.partial(
          _weighted_outer_step_body,
          learning_rate=learning_rate,
          momentum=momentum,
          use_decoupled_lerp=use_decoupled_lerp,
          eps=eps,
      ),
      out_shardings=out_shardings,
      donate_argnums=1,
  )


def weighted_nesterov_outer_step(
    outer: fragment_transfer.TransferFragment,
    trace: fragment_transfer.TransferFragment,
    learner_fragments: Sequence[fragment_transfer.TransferFragment],
    weights: Sequence[float],
    *,
    learning_rate: float,
    momentum: float,
    use_decoupled_lerp: bool = False,
    eps: float = 1e-8,
) -> tuple[fragment_transfer.TransferFragment, fragment_transfer.TransferFragment]:
  """One Nesterov outer step using weighted `merging.lerp` or `merging.decoupled_lerp`.

  Args:
    outer: Outer parameters of the fragment.
    trace: Momentum trace of the fragment (donated).
    learner_fragments: Per-learner transfer fragments on the same mesh as `outer`.
    weights: Strictly positive merge weights aligned with `learner_fragments`.
    learning_rate: Outer learning rate.
    momentum: Outer Nesterov momentum.
    use_decoupled_lerp: If True, merge using `merging.decoupled_lerp`; otherwise `merging.lerp`.
    eps: Lower L2-norm clamp for `merging.decoupled_lerp`.

  Returns:
    `(new_outer, new_trace)` with the shardings of `outer` and `trace`.
  """
  if not learner_fragments:
    raise ValueError("weighted_nesterov_outer_step needs at least one learner fragment.")
  if len(weights) != len(learner_fragments):
    raise ValueError(
        f"weighted_nesterov_outer_step received {len(weights)} weights for {len(learner_fragments)} learner fragments."
    )
  weights_np = np.asarray(weights, dtype=np.float32)
  if weights_np.ndim != 1 or not np.all(np.isfinite(weights_np)) or not np.all(weights_np > 0.0):
    raise ValueError(f"weighted_nesterov_outer_step requires 1-D finite strictly positive weights, got {weights!r}.")
  if not outer:
    return {}, dict(trace)
  shardings = tuple((key, outer[key].sharding, trace[key].sharding) for key in sorted(outer))
  first_sharding = _named_sharding(next(iter(outer.values())))
  weights_sharding = jax.sharding.NamedSharding(
      first_sharding.mesh, jax.sharding.PartitionSpec(), memory_kind=first_sharding.memory_kind
  )
  weights_arr = jax.device_put(weights_np, weights_sharding)
  return _jit_weighted_outer_step(shardings, learning_rate, momentum, use_decoupled_lerp, eps)(
      outer, trace, learner_fragments, weights_arr
  )


def apply_interpolated_fragment(
    transfer: fragment_transfer.FragmentTransfer,
    params: Any,
    opt_state: Any,
    fragment_idx: int,
    synced_fragment: fragment_transfer.TransferFragment,
    alpha: float,
) -> tuple[Any, Any]:
  """Blends `synced_fragment` into `params` via `merging.interpolate_to_learner` without mutating `opt_state`.

  `alpha * inner + (1 - alpha) * synced` is computed on the 1-D transfer
  fragment before writing it into `params` (donated), leaving `opt_state`
  untouched.
  """
  if not 0.0 <= alpha <= 1.0:
    raise ValueError(f"alpha_interpolation must be in [0.0, 1.0], got {alpha}.")
  if getattr(transfer, "_alpha", 0.0) != 0.0:
    raise ValueError(
        "apply_interpolated_fragment requires transfer with alpha=0.0 to avoid double-blending, "
        f"got transfer._alpha={getattr(transfer, '_alpha', None)}."
    )
  inner_fragment = transfer.extract(params, fragment_idx)
  blended_fragment, updated_opt_state = merging.interpolate_to_learner(inner_fragment, opt_state, synced_fragment, alpha)
  updated_params = transfer.apply(params, fragment_idx, blended_fragment)
  return updated_params, updated_opt_state


def _broadcast_to_syncer_mesh(
    fragment: fragment_transfer.TransferFragment,
    cpu_meshes: list[jax.sharding.Mesh],
    expanded_cpu_meshes: list[jax.sharding.Mesh],
) -> fragment_transfer.TransferFragment:
  """Broadcasts learner 0's initial fragment onto every CPU submesh and concatenates them onto `syncer_mesh`."""
  if not fragment:
    return fragment
  per_learner = []
  for mesh, expanded_mesh in zip(cpu_meshes, expanded_cpu_meshes, strict=True):
    local = (
        fragment
        if all(_named_sharding(v).mesh == mesh for v in fragment.values())
        else fragment_transfer.move_fragment(fragment, mesh)
    )
    target_shardings = {
        key: jax.sharding.NamedSharding(
            expanded_mesh, _named_sharding(value).spec, memory_kind=_named_sharding(value).memory_kind
        )
        for key, value in local.items()
    }
    per_learner.append(jax.device_put(local, target_shardings))
  result = concatenate_by_mesh_axis.concatenate_by_mesh_axis(per_learner, "diloco")
  del per_learner  # `concatenate_by_mesh_axis` always donates its inputs.
  return result


def _meshes_are_disjoint(meshes: list[jax.sharding.Mesh]) -> bool:
  """Whether `meshes` share no physical devices (False on plain CPU where `colocated_cpu_devices` reuses CPU:0..k-1)."""
  total = sum(mesh.devices.size for mesh in meshes)
  unique = len({device for mesh in meshes for device in mesh.devices.flat})
  return unique == total


def _place_restored_fragment(
    fragment: fragment_transfer.TransferFragment,
    target_mesh: jax.sharding.Mesh,
    template: fragment_transfer.TransferFragment,
) -> fragment_transfer.TransferFragment:
  """Places a restored checkpoint fragment onto `target_mesh` matching `template` shardings."""
  placed: fragment_transfer.TransferFragment = {}
  for key, value in fragment.items():
    tmpl_sharding = template[key].sharding if key in template else None
    if isinstance(tmpl_sharding, jax.sharding.NamedSharding):
      sharding_spec = jax.sharding.NamedSharding(target_mesh, tmpl_sharding.spec, memory_kind=tmpl_sharding.memory_kind)
    else:
      sharding_spec = jax.sharding.NamedSharding(target_mesh, jax.sharding.PartitionSpec())
    placed[key] = jax.device_put(value, sharding_spec)
  return placed


class OuterSyncer:
  """Averages learner fragments and runs the Nesterov outer step on colocated CPU devices.

  Messages from learner `i` arrive in order on `transport.to_syncer[i]`: learner 0 first sends its initial fragments,
  which seed the outer state, then every learner sends one fragment per sync step. In legacy mode
  (`min_ready_learners == 0`), once every learner's fragment for a sync step has arrived, a worker updates that
  fragment's outer state and sends each learner its result. When `min_ready_learners > 0`, `MinimumReadyPolicy`
  collects a quorum of available learners via `transport.receive_quorum`, computes strictly positive merge weights,
  runs `weighted_nesterov_outer_step`, advances the syncer watermark, and broadcasts via
  `transport.broadcast_to_learners(..., skip_unavailable=True)`. When `outer_checkpointer` is configured, outer
  parameters, trace, policy state, and optional token counters are restored on startup and saved periodically.
  """

  def __init__(
      self,
      config,
      cpu_meshes: list[jax.sharding.Mesh],
      transport: DecoupledTransport,
      *,
      weight_strategy: WeightStrategy = WeightStrategy.UNIFORM,
      use_decoupled_lerp: bool = False,
      token_counters: TokenCounters | None = None,
      decoupled_lerp_eps: float = 1e-8,
      min_ready_learners: int = 0,
      minimum_ready_policy: MinimumReadyPolicy | None = None,
      policy_state: SyncerPolicyState | None = None,
      outer_checkpointer: OuterCheckpointer | None = None,
      outer_checkpoint_period: int = 0,
  ):
    if min_ready_learners < 0:
      raise ValueError(f"min_ready_learners must be >= 0, got {min_ready_learners}.")
    if outer_checkpoint_period < 0:
      raise ValueError(f"outer_checkpoint_period must be >= 0, got {outer_checkpoint_period}.")
    self.config = config
    self.cpu_meshes = cpu_meshes
    self.transport = transport
    self.num_learners = len(cpu_meshes)
    self.weight_strategy = weight_strategy
    self.use_decoupled_lerp = use_decoupled_lerp
    self.token_counters = token_counters
    self.decoupled_lerp_eps = decoupled_lerp_eps
    self.outer_checkpointer = outer_checkpointer
    self.outer_checkpoint_period = outer_checkpoint_period

    if minimum_ready_policy is not None:
      if min_ready_learners > 0 and min_ready_learners != minimum_ready_policy.config.min_ready:
        raise ValueError(
            f"min_ready_learners ({min_ready_learners}) disagrees with "
            f"minimum_ready_policy.config.min_ready ({minimum_ready_policy.config.min_ready})."
        )
      self.minimum_ready_policy: MinimumReadyPolicy | None = minimum_ready_policy
      self.min_ready_learners = minimum_ready_policy.config.min_ready
    elif min_ready_learners > 0:
      quorum_cfg = QuorumConfig(num_learners=self.num_learners, min_ready=min_ready_learners)
      self.minimum_ready_policy = MinimumReadyPolicy(quorum_cfg)
      self.min_ready_learners = min_ready_learners
    else:
      self.minimum_ready_policy = None
      self.min_ready_learners = 0

    if policy_state is not None:
      self.policy_state: SyncerPolicyState | None = policy_state
    elif self.min_ready_learners > 0 or self.outer_checkpointer is not None:
      self.policy_state = SyncerPolicyState.initial(self.num_learners)
    else:
      self.policy_state = None

    self._use_weighted_merge = (
        (weight_strategy != WeightStrategy.UNIFORM) or use_decoupled_lerp or (self.min_ready_learners > 0)
    )
    self.targets = outer_step_targets(config)
    self.expected_syncs = len(sync_steps(config))
    if not self._use_weighted_merge and config.threaded_diloco_replicate_outer_step and _meshes_are_disjoint(cpu_meshes):
      self._expanded_cpu_meshes = [_expand_mesh_with_diloco(mesh) for mesh in cpu_meshes]
      self.syncer_mesh: jax.sharding.Mesh | None = jax.sharding.Mesh(
          np.concatenate([m.devices for m in self._expanded_cpu_meshes], axis=0),
          axis_names=("diloco", *cpu_meshes[0].axis_names),
          axis_types=(jax.sharding.AxisType.Auto, *cpu_meshes[0].axis_types),
      )
    else:
      self._expanded_cpu_meshes = []
      self.syncer_mesh = None
    self._outer: dict[int, fragment_transfer.TransferFragment] = {}
    self._trace: dict[int, fragment_transfer.TransferFragment] = {}
    self._restored_outer: dict[int, fragment_transfer.TransferFragment] = {}
    self._restored_trace: dict[int, fragment_transfer.TransferFragment] = {}
    self._pending = collections.defaultdict(dict)  # (sync_step, fragment_idx) -> {learner_idx: fragment}.
    # Outer steps of one fragment must run in sync-step order; completed syncs wait in `_ready` for their turn.
    self._fragment_sync_steps = collections.defaultdict(list)
    for s in sync_steps(config):
      self._fragment_sync_steps[fragment_for_sync_step(config, s)].append(s)
    self._next_sync = collections.defaultdict(int)  # fragment_idx -> index into _fragment_sync_steps[fragment_idx].
    self._ready = collections.defaultdict(dict)  # fragment_idx -> {sync_step: learner fragments}.
    self._lock = threading.Lock()
    self._checkpoint_lock = threading.Lock()
    self._fragment_locks = {f: threading.Lock() for f in range(config.num_diloco_fragments)}
    self._completed = 0
    self._done = threading.Event()
    self._error: BaseException | None = None
    self._workers = concurrent.futures.ThreadPoolExecutor(_OUTER_STEP_WORKERS, thread_name_prefix="diloco_syncer")
    if self.outer_checkpointer is not None and self.outer_checkpointer.latest_step() is not None:
      self._restore_from_checkpoint()
    if not self.expected_syncs:
      self._done.set()

  def _restore_from_checkpoint(self) -> None:
    """Restores outer params, trace, policy state, and token counters from the latest outer checkpoint."""
    assert self.outer_checkpointer is not None
    restored = self.outer_checkpointer.restore()
    if restored is None:
      return
    for key, value in restored.outer_params.items():
      fidx = int(key.removeprefix("frag_")) if isinstance(key, str) else int(key)
      self._restored_outer[fidx] = value
    for key, value in restored.outer_trace.items():
      fidx = int(key.removeprefix("frag_")) if isinstance(key, str) else int(key)
      self._restored_trace[fidx] = value
    self.policy_state = restored.policy_state
    if restored.token_counters is not None:
      self.token_counters = restored.token_counters
    max_logging.log(
        f"Threaded DiLoCo: restored outer checkpoint at syncer_step={self.policy_state.timestamp.syncer_step} "
        f"from {self.outer_checkpointer.directory}."
    )

  def _materialize_restored_fragment(self, fragment_idx: int, template: fragment_transfer.TransferFragment) -> None:
    """Places restored checkpoint arrays for `fragment_idx` onto the active syncer mesh."""
    raw_outer = self._restored_outer.pop(fragment_idx)
    raw_trace = self._restored_trace.pop(fragment_idx)
    placed_outer = _place_restored_fragment(raw_outer, self.cpu_meshes[0], template)
    placed_trace = _place_restored_fragment(raw_trace, self.cpu_meshes[0], template)
    if self.syncer_mesh is not None:
      placed_outer = _broadcast_to_syncer_mesh(placed_outer, self.cpu_meshes, self._expanded_cpu_meshes)
      placed_trace = _broadcast_to_syncer_mesh(placed_trace, self.cpu_meshes, self._expanded_cpu_meshes)
    self._outer[fragment_idx] = placed_outer
    self._trace[fragment_idx] = placed_trace

  def _maybe_save_outer_checkpoint(self, completed_count: int) -> None:
    """Saves an Orbax outer checkpoint when `outer_checkpoint_period` is reached."""
    if self.outer_checkpointer is None or self.outer_checkpoint_period <= 0:
      return
    if completed_count % self.outer_checkpoint_period != 0:
      return
    assert self.policy_state is not None
    unstack = (lambda frag: {k: a[0] for k, a in frag.items()}) if self.syncer_mesh is not None else (lambda frag: frag)
    with self._lock:
      outer_snapshot = {f: jax.tree.map(lambda a: a.copy(), v) for f, v in self._outer.items()}
      trace_snapshot = {f: jax.tree.map(lambda a: a.copy(), v) for f, v in self._trace.items()}
      restored_outer_snapshot = dict(self._restored_outer)
      restored_trace_snapshot = dict(self._restored_trace)
      syncer_step = self.policy_state.timestamp.vector_timestamp.syncer_step
      policy_state = self.policy_state
    outer_params = {
        f"frag_{f}": (unstack(v) if f in outer_snapshot else v)
        for f, v in sorted({**restored_outer_snapshot, **outer_snapshot}.items())
    }
    outer_trace = {
        f"frag_{f}": (unstack(v) if f in trace_snapshot else v)
        for f, v in sorted({**restored_trace_snapshot, **trace_snapshot}.items())
    }
    ckpt_state = OuterCheckpointState(
        outer_params=outer_params,
        outer_trace=outer_trace,
        policy_state=policy_state,
        token_counters=self.token_counters,
    )
    self.outer_checkpointer.save(syncer_step, ckpt_state, force=True)

  def _sync_unavailable_learners(self) -> None:
    """Propagates transport-level unavailable learners into `minimum_ready_policy` state."""
    if self.minimum_ready_policy is None or self.policy_state is None:
      return
    for lid in self.transport.unavailable_learner_ids():
      if lid in self.policy_state.active_learner_ids:
        self.minimum_ready_policy.mark_learner_failed(self.policy_state, lid)

  def run(self) -> None:
    """Blocks until every sync step has been processed; re-raises the first failure."""
    try:
      if self.min_ready_learners > 0:
        self._run_quorum()
      else:
        self._run_legacy()
    finally:
      if self.outer_checkpointer is not None:
        self.outer_checkpointer.wait_until_finished()

  def _run_legacy(self) -> None:
    """Legacy all-learners syncer loop (unchanged when `min_ready_learners == 0`)."""
    with self._workers:
      started: list[threading.Thread] = []
      try:
        for i in range(self.num_learners):
          thread = threading.Thread(target=self._ingest, args=(i,), name=f"diloco_ingest_{i}", daemon=True)
          thread.start()
          started.append(thread)
        while not self._done.wait(timeout=1.0):
          if self.transport.is_aborted:
            try:
              self.transport.raise_if_aborted("while the syncer was waiting")
            except TransportAborted as e:
              self._fail(e)
      except BaseException as e:
        self._fail(e)
        raise
      finally:
        for thread in started:
          thread.join()
    if self._error is not None:
      raise self._error

  def _run_quorum(self) -> None:
    """Quorum-based syncer loop using `MinimumReadyPolicy` and fault-isolated transport."""
    assert self.minimum_ready_policy is not None
    assert self.policy_state is not None
    try:
      if not self.expected_syncs:
        self._done.set()
        return

      for f in range(self.config.num_diloco_fragments):
        if f in self._outer:
          continue
        if f in self._restored_outer:
          # Drain any optional init fragment sent by learner 0 to use its sharding template.
          found, init_frag = self.transport.to_syncer[0].try_get((_INIT_STEP, f))
          if found:
            self._materialize_restored_fragment(f, init_frag)
          continue
        init_map = self.transport.receive_quorum((_INIT_STEP, f), min_ready=1)
        init_frag = next(iter(init_map.values()))
        mesh = self.cpu_meshes[0]
        outer = (
            init_frag
            if all(_named_sharding(v).mesh == mesh for v in init_frag.values())
            else fragment_transfer.move_fragment(init_frag, mesh)
        )
        self._outer[f] = outer
        self._trace[f] = _zeros_like(outer)

      for step in sync_steps(self.config):
        f = fragment_for_sync_step(self.config, step)
        self._sync_unavailable_learners()
        if not self.minimum_ready_policy.can_reach_quorum(self.policy_state.active_learner_ids):
          raise UnavailableError(
              f"Cannot reach quorum of {self.min_ready_learners} at step {step}: "
              f"active learners={sorted(self.policy_state.active_learner_ids)}."
          )

        quorum_map = self.transport.receive_quorum(
            (step, f),
            self.min_ready_learners,
            learner_ids=self.policy_state.active_learner_ids,
        )
        self._sync_unavailable_learners()
        participating_ids = self.minimum_ready_policy.select_ready_learners(
            self.policy_state, ready_learner_ids=list(quorum_map.keys())
        )
        if not participating_ids:
          raise UnavailableError(
              f"Quorum of {self.min_ready_learners} lost at step {step} after filtering unavailable learners."
          )
        participating_fragments = [quorum_map[lid] for lid in participating_ids]

        if f not in self._outer and f in self._restored_outer:
          self._materialize_restored_fragment(f, participating_fragments[0])

        if self._outer[f]:
          mesh = self.cpu_meshes[0]
          aligned = [
              frag
              if all(_named_sharding(v).mesh == mesh for v in frag.values())
              else fragment_transfer.move_fragment(frag, mesh)
              for frag in participating_fragments
          ]
          if self.token_counters is not None and self.weight_strategy != WeightStrategy.UNIFORM:
            weights = self.token_counters.compute_and_reset_weight_list(
                participating_ids,
                strategy=self.weight_strategy,
                fragment_idx=f,
            )
          else:
            weight_map = self.minimum_ready_policy.compute_merge_weights(self.policy_state, participating_ids)
            weights = [weight_map[lid] for lid in participating_ids]
          self._outer[f], self._trace[f] = weighted_nesterov_outer_step(
              self._outer[f],
              self._trace[f],
              aligned,
              weights,
              learning_rate=self.config.diloco_outer_lr,
              momentum=self.config.diloco_outer_momentum,
              use_decoupled_lerp=self.use_decoupled_lerp,
              eps=self.decoupled_lerp_eps,
          )

        ts = self.policy_state.timestamp
        for lid in participating_ids:
          ts = ts.with_learner_step(lid, step)
        self.policy_state.timestamp = ts.advance_syncer_step(1)

        delivered = self.transport.broadcast_to_learners((step, f), self._outer[f], skip_unavailable=True)
        self.minimum_ready_policy.record_broadcast(
            self.policy_state, delivered, syncer_step=self.policy_state.timestamp.syncer_step
        )
        self.minimum_ready_policy.clear_ready_learners(self.policy_state)

        with self._checkpoint_lock:
          self._completed += 1
          self._maybe_save_outer_checkpoint(self._completed)
      self._done.set()
    except BaseException as e:
      self._fail(e)
      raise

  def _fail(self, error: BaseException) -> None:
    with self._lock:
      if self._error is None:
        self._error = error
    self.transport.abort(cause=error)
    self._done.set()

  def _ingest(self, learner_idx: int) -> None:
    """Stores the initial fragments and dispatches an outer step once a sync step is complete.

    Returns after learner `learner_idx`'s last sync fragment, so that a finished learner's silence cannot time out.
    """
    received = 0
    seen: set[tuple[int, int]] = set()
    try:
      while received < self.expected_syncs and not self._done.is_set():
        (step, fragment_idx), fragment = self.transport.to_syncer[learner_idx].get_next()
        if step == _INIT_STEP:
          if learner_idx != 0:
            raise RuntimeError(f"Only learner 0 may send initial fragments, got learner {learner_idx}.")
          if received > 0 or not 0 <= fragment_idx < self.config.num_diloco_fragments:
            raise RuntimeError(f"Invalid initial fragment {fragment_idx} from learner 0 after {received} syncs.")
          with self._lock:
            if fragment_idx in self._outer:
              raise RuntimeError(f"Duplicate initial fragment {fragment_idx} from learner 0.")
            if fragment_idx in self._restored_outer:
              self._materialize_restored_fragment(fragment_idx, fragment)
              continue
          # One copy from learner 0 seeds the outer state, as SPMD DiLoCo broadcasts one initial state.
          if self.syncer_mesh is not None:
            outer = _broadcast_to_syncer_mesh(fragment, self.cpu_meshes, self._expanded_cpu_meshes)
          else:
            mesh = self.cpu_meshes[0]
            outer = (
                fragment
                if all(_named_sharding(v).mesh == mesh for v in fragment.values())
                else fragment_transfer.move_fragment(fragment, mesh)
            )
          with self._lock:
            if fragment_idx in self._outer:
              raise RuntimeError(f"Duplicate initial fragment {fragment_idx} from learner 0.")
            self._outer[fragment_idx] = outer
            self._trace[fragment_idx] = _zeros_like(outer)
          continue
        if step not in self._fragment_sync_steps.get(fragment_idx, ()):
          raise RuntimeError(f"Learner {learner_idx} sent fragment {fragment_idx} at step {step}, which is not a sync.")
        if (step, fragment_idx) in seen:
          raise RuntimeError(f"Learner {learner_idx} sent duplicate fragment {fragment_idx} at step {step}.")
        seen.add((step, fragment_idx))
        received += 1
        with self._lock:
          arrived = self._pending[(step, fragment_idx)]
          arrived[learner_idx] = fragment
          if len(arrived) < self.num_learners:
            continue
          del self._pending[(step, fragment_idx)]
          self._ready[fragment_idx][step] = [arrived[i] for i in range(self.num_learners)]
        self._workers.submit(self._drain, fragment_idx)
    except BaseException as e:  # pylint: disable=broad-exception-caught
      if not self._done.is_set():
        self._fail(e)

  def _drain(self, fragment_idx: int) -> None:
    """Runs fragment `fragment_idx`'s ready outer steps, strictly in sync-step order."""
    try:
      with self._fragment_locks[fragment_idx]:
        while not self._done.is_set():
          with self._lock:
            order = self._fragment_sync_steps[fragment_idx]
            if self._next_sync[fragment_idx] == len(order):
              return
            step = order[self._next_sync[fragment_idx]]
            learner_fragments = self._ready[fragment_idx].pop(step, None)
            if learner_fragments is None:  # An earlier sync of this fragment is still incomplete.
              return
            self._next_sync[fragment_idx] += 1
          self._outer_step(step, fragment_idx, learner_fragments)
    except BaseException as e:  # pylint: disable=broad-exception-caught
      self._fail(e)

  def _outer_step(self, step: int, fragment_idx: int, learner_fragments: list) -> None:
    """Updates fragment `fragment_idx`'s outer state and sends each learner its result."""
    with self._lock:
      if fragment_idx not in self._outer and fragment_idx in self._restored_outer:
        self._materialize_restored_fragment(fragment_idx, learner_fragments[0])
    if not self._outer[fragment_idx]:
      for learner in range(self.num_learners):
        self.transport.to_learner[learner].put((step, fragment_idx), {})
    elif self._use_weighted_merge:
      mesh = self.cpu_meshes[0]
      aligned = [
          f if all(_named_sharding(v).mesh == mesh for v in f.values()) else fragment_transfer.move_fragment(f, mesh)
          for f in learner_fragments
      ]
      learner_ids = list(range(self.num_learners))
      if self.token_counters is not None:
        weights = self.token_counters.compute_and_reset_weight_list(
            learner_ids,
            strategy=self.weight_strategy,
            fragment_idx=fragment_idx,
        )
      else:
        weights = [1.0] * self.num_learners
      self._outer[fragment_idx], self._trace[fragment_idx] = weighted_nesterov_outer_step(
          self._outer[fragment_idx],
          self._trace[fragment_idx],
          aligned,
          weights,
          learning_rate=self.config.diloco_outer_lr,
          momentum=self.config.diloco_outer_momentum,
          use_decoupled_lerp=self.use_decoupled_lerp,
          eps=self.decoupled_lerp_eps,
      )
      for learner in range(self.num_learners):
        self.transport.to_learner[learner].put((step, fragment_idx), self._outer[fragment_idx])
    elif self.syncer_mesh is not None:
      expanded = [
          _prepend_diloco_dim(f, mesh) for f, mesh in zip(learner_fragments, self._expanded_cpu_meshes, strict=True)
      ]
      stacked = concatenate_by_mesh_axis.concatenate_by_mesh_axis(expanded, "diloco")
      del expanded  # `concatenate_by_mesh_axis` always donates its inputs.
      self._outer[fragment_idx], self._trace[fragment_idx] = _stacked_nesterov_outer_step(
          self._outer[fragment_idx],
          self._trace[fragment_idx],
          stacked,
          learning_rate=self.config.diloco_outer_lr,
          momentum=self.config.diloco_outer_momentum,
      )
      split_outers = split_by_mesh_axis.split_by_mesh_axis(self._outer[fragment_idx], "diloco", donate=False)
      for learner, result in enumerate(split_outers):
        self.transport.to_learner[learner].put((step, fragment_idx), result)
    else:
      mesh = self.cpu_meshes[0]
      aligned = [
          f if all(_named_sharding(v).mesh == mesh for v in f.values()) else fragment_transfer.move_fragment(f, mesh)
          for f in learner_fragments
      ]
      self._outer[fragment_idx], self._trace[fragment_idx] = fragment_transfer.nesterov_outer_step(
          self._outer[fragment_idx],
          self._trace[fragment_idx],
          aligned,
          learning_rate=self.config.diloco_outer_lr,
          momentum=self.config.diloco_outer_momentum,
      )
      for learner in range(self.num_learners):
        self.transport.to_learner[learner].put((step, fragment_idx), self._outer[fragment_idx])
    with self._checkpoint_lock:
      with self._lock:
        if self.policy_state is not None:
          ts = self.policy_state.timestamp
          for lid in range(self.num_learners):
            ts = ts.with_learner_step(lid, step)
          self.policy_state.timestamp = ts.advance_syncer_step(1)
        self._completed += 1
        completed_now = self._completed
      self._maybe_save_outer_checkpoint(completed_now)
      if completed_now == self.expected_syncs:
        self._done.set()


class TransferLayoutCheck:
  """Checks that every learner's `FragmentTransfer` flattens fragments in the same 1-D order.

  The syncer averages the learners' transfer fragments element by element and sends every learner the result, so a
  learner with another layout would silently average and apply permuted values: `FragmentTransfer.apply` can only
  check a fragment's sharding, not the layout it was flattened under. Learners build their transfers concurrently;
  the first one checked becomes the reference and every later one is compared with it.
  """

  def __init__(self):
    self._lock = threading.Lock()
    self._reference: tuple[int, fragment_transfer.FragmentTransfer] | None = None

  def check(self, learner_idx: int, transfer: fragment_transfer.FragmentTransfer) -> None:
    """Raises ValueError if `transfer` does not have the reference learner's layout."""
    with self._lock:
      if self._reference is None:
        self._reference = (learner_idx, transfer)
        return
      reference_idx, reference = self._reference
    if not transfer.same_layout_as(reference):
      raise ValueError(
          f"Learner {learner_idx}'s fragment transfer layout (mesh {dict(transfer.mesh.shape)}) differs from learner"
          f" {reference_idx}'s (mesh {dict(reference.mesh.shape)}); their fragments cannot be averaged."
      )


class Learner:
  """Trains one DiLoCo replica on its slice and exchanges fragments with the syncer."""

  def __init__(
      self,
      learner_idx: int,
      config,
      mesh: jax.sharding.Mesh,
      cpu_mesh: jax.sharding.Mesh,
      transport: DecoupledTransport,
      recorder: Any,
      train_step: Callable[..., Any],
      eval_step: Callable[..., Any],
      init_lock: threading.Lock,
      layout_check: TransferLayoutCheck,
      *,
      alpha_interpolation: float | None = None,
      token_counters: TokenCounters | None = None,
      streaming_policy: StreamingLearnerPolicy | None = None,
      fault_tolerant: bool = False,
  ):
    if alpha_interpolation is not None and not 0.0 <= alpha_interpolation <= 1.0:
      raise ValueError(f"alpha_interpolation must be in [0.0, 1.0], got {alpha_interpolation}.")
    self.learner_idx = learner_idx
    self.global_config = config
    self.config = make_learner_config(config, learner_idx)
    self.mesh = mesh
    self.cpu_mesh = cpu_mesh
    self.transport = transport
    # Goodput is recorded once per job, by learner 0.
    self.recorder = recorder if learner_idx == 0 else None
    self.train_step = train_step
    self.eval_step = eval_step
    self.init_lock = init_lock
    self.layout_check = layout_check
    self.tau = config.num_communication_overlapping_steps
    self.mailbox = transport.to_syncer[learner_idx]
    self.alpha_interpolation = alpha_interpolation
    self.token_counters = token_counters
    self.streaming_policy = streaming_policy
    self.fault_tolerant = fault_tolerant

  def _handle_failure(self, error: BaseException) -> None:
    """Isolates this learner in fault-tolerant quorum mode, or aborts all participants in legacy mode."""
    if self.fault_tolerant:
      self.transport.mark_learner_unavailable(self.learner_idx, error=error)
    else:
      self.transport.abort(cause=error)

  @contextlib.contextmanager
  def on_mesh(self, rules=None):
    """Mesh and logical-axis-rule context for dispatching work on this learner's slice."""
    active_rules = self.config.logical_axis_rules if rules is None else rules
    with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(active_rules):
      yield

  def run(self) -> None:
    """Initializes the learner, then trains for `config.steps` steps; isolates or aborts on failure."""
    try:
      self._run()
    except BaseException as e:
      self._handle_failure(e)
      raise

  def _run(self) -> None:
    """Body of `run`: sets up this learner's state, transfers and logger, then runs its train loop."""
    config = self.config
    prof = profiler.Profiler(config)  # Validates the profiler options before the expensive setup.
    with self.on_mesh():
      with self.init_lock:  # setup_train_loop is not safe to run concurrently.
        self.transport.raise_if_aborted("before setup")
        try:
          setup = train_utils.setup_train_loop(config, self.recorder, mesh=self.mesh)
        except BaseException as e:
          self._handle_failure(e)
          raise
      _, _, state_mesh_shardings, _, _, lr_schedule, _, data_loader, rampup_manager, eval_iterator, state = setup
      params_shardings, state_mesh_shardings = sharding.maybe_update_params_sharding_with_opt(
          config, state_mesh_shardings
      )
      graphdef, state = nnx.split(state)
      p_train_step, p_eval_step = train_utils.jit_train_and_eval_step(
          config,
          graphdef,
          self.mesh,
          state,
          state_mesh_shardings,
          self.train_step,
          self.eval_step,
          eval_iterator,
          params_shardings,
      )
      if config.shard_optimizer_over_data:
        # Zero-1: move the state to the layout the train step was compiled for, as train_loop does. This must come
        # before FragmentTransfer is built, because it pins its apply outputs to the params' layout at build time.
        state = sharding.reshard_train_state(state, state_mesh_shardings, config.enable_single_controller)
      params = nnx.state(state.model, nnx.Param)
      manipulator = FragmentedTreeManipulator.create(params, config)
      transfer_alpha = (
          self.alpha_interpolation if self.alpha_interpolation is not None else config.communication_overlapping_alpha
      )
      transfer = fragment_transfer.FragmentTransfer(manipulator, params, alpha=transfer_alpha)
      self.layout_check.check(self.learner_idx, transfer)  # Before any fragment is sent.
      if self.learner_idx == 0 or self.fault_tolerant:
        for f in range(manipulator.num_fragments):  # Seed the outer state with the initial parameters.
          self.mailbox.put(
              (_INIT_STEP, f),
              fragment_transfer.move_fragment(transfer.extract(params, f), self.cpu_mesh),
              fault_tolerant=self.fault_tolerant,
          )
      logger = metric_logger.MetricLogger(config=config, learning_rate_schedule=lr_schedule)
      logger.write_setup_info_to_tensorboard(params)
      del params

    loop = _TrainLoop(
        self, state, p_train_step, p_eval_step, transfer, data_loader, rampup_manager, eval_iterator, logger
    )
    loop.run(prof)

  def apply_steps(self) -> list[int]:
    """Sync steps whose result is applied within this run."""
    return [s for s in sync_steps(self.global_config) if s + self.tau <= self.config.steps]


class _TrainLoop:
  """One learner's training loop, with a prefetch thread for synced fragments and a metrics-logging thread."""

  def __init__(
      self,
      learner: Learner,
      state,
      p_train_step,
      p_eval_step,
      transfer: fragment_transfer.FragmentTransfer,
      data_loader,
      rampup_manager,
      eval_iterator,
      logger: metric_logger.MetricLogger,
  ):
    self.learner = learner
    self.config = learner.config
    self.state = state
    self.p_train_step = p_train_step
    self.p_eval_step = p_eval_step
    self.transfer = transfer
    self.data_loader = data_loader
    self.rampup_manager = rampup_manager
    self.eval_iterator = eval_iterator
    self.logger = logger
    self.steps_between_syncs, _ = get_streaming_schedule(learner.global_config)
    # Holds up to tau synced fragments, already on the learner's devices, until their apply step.
    self.prefetched = queue.Queue(maxsize=max(1, learner.tau))
    self.log_futures = collections.deque()
    # is_training -> (completion time, step) of the last logged step; only touched on the logging thread.
    self._last_completion: dict[bool, tuple[datetime.datetime, int]] = {}
    # Each pool starts its thread on the first submit.
    name = f"diloco_learner_{learner.learner_idx}"
    self.log_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix=f"{name}_log")
    self.prefetch_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix=f"{name}_prefetch")
    self._timestamp: CompositeTimestamp | None = (
        CompositeTimestamp.initial(learner.global_config.num_diloco_replicas)
        if getattr(learner, "streaming_policy", None) is not None
        else None
    )

  def _handle_learner_failure(self, error: BaseException) -> None:
    """Delegates failure isolation to `learner._handle_failure` or falls back to `transport.abort`."""
    if hasattr(self.learner, "_handle_failure"):
      self.learner._handle_failure(error)  # pylint: disable=protected-access
    else:
      self.learner.transport.abort(cause=error)

  def run(self, prof: profiler.Profiler) -> None:
    """Trains for `config.steps` steps; any failure aborts the transport so that the other threads stop too."""
    failed = False
    with self.log_pool, self.prefetch_pool:
      prefetch_future = self.prefetch_pool.submit(self._prefetch)
      try:
        self._train(prof, prefetch_future)
        self._check_logging(wait=True)
      except BaseException as e:
        failed = True
        self._handle_learner_failure(e)
        raise
      finally:
        flush_future = self.log_pool.submit(self.logger.flush_metrics_and_cleanup)
        try:
          prof.deactivate()
        except BaseException as prof_err:  # pylint: disable=broad-exception-caught
          if not failed:
            raise
          max_logging.log(f"Profiler deactivate failed during abort cleanup: {prof_err}")
      flush_future.result()

  def _prefetch(self) -> None:
    """Moves synced fragments onto the learner's devices ahead of their apply step."""
    learner = self.learner
    fault_tolerant = getattr(learner, "fault_tolerant", False)
    try:
      for sync_step in learner.apply_steps():
        key = (sync_step, fragment_for_sync_step(learner.global_config, sync_step))
        fragment = learner.transport.to_learner[learner.learner_idx].get(key, fault_tolerant=fault_tolerant)
        item = (key, fragment_transfer.move_fragment(fragment, learner.mesh))
        while True:
          try:
            self.prefetched.put(item, timeout=1.0)
            break
          except queue.Full:
            learner.transport.raise_if_aborted("while prefetching")
    except BaseException as e:
      self._handle_learner_failure(e)
      raise

  def _next_prefetched(
      self, prefetch_future: concurrent.futures.Future
  ) -> tuple[tuple[int, int], fragment_transfer.TransferFragment]:
    """Waits for the next prefetched fragment, surfacing a prefetch failure or a transport abort."""
    while True:
      try:
        return self.prefetched.get(timeout=1.0)
      except queue.Empty:
        if prefetch_future.done():
          try:  # The prefetch thread may have queued its last fragment after the timeout and then finished.
            return self.prefetched.get_nowait()
          except queue.Empty:
            pass
          raise prefetch_future.exception() or RuntimeError("Prefetch ended early.")  # pylint: disable=raise-missing-from
        self.learner.transport.raise_if_aborted("while waiting for a synced fragment")

  def _params(self):
    return nnx.state(self.state.model, nnx.Param)

  def _extract_fragment(self, completed: int) -> None:
    """Extracts the scheduled fragment at `completed` and sends it to the syncer."""
    learner = self.learner
    f = fragment_for_sync_step(learner.global_config, completed)
    streaming_policy = getattr(learner, "streaming_policy", None)
    if streaming_policy is not None and self._timestamp is not None:
      self._timestamp = streaming_policy.on_sync_start(completed, self._timestamp, fragment_idx=f)
    fragment = self.transfer.extract(self._params(), f)
    learner.mailbox.put(
        (completed, f),
        fragment_transfer.move_fragment(fragment, learner.cpu_mesh),
        fault_tolerant=getattr(learner, "fault_tolerant", False),
    )

  def _apply_fragment(self, completed: int, prefetch_future: concurrent.futures.Future) -> None:
    """Applies the prefetched synced fragment due at `completed`."""
    learner = self.learner
    (sync_step, f), fragment = self._next_prefetched(prefetch_future)
    if sync_step != completed - learner.tau:
      raise RuntimeError(f"Expected the fragment synced at step {completed - learner.tau}, got {sync_step}.")
    nnx.update(self.state.model, self.transfer.apply(self._params(), f, fragment))
    streaming_policy = getattr(learner, "streaming_policy", None)
    if streaming_policy is not None and self._timestamp is not None:
      self._timestamp = streaming_policy.on_sync_complete(completed, self._timestamp, fragment_idx=f)

  def _train(self, prof: profiler.Profiler, prefetch_future: concurrent.futures.Future) -> None:
    """Train steps interleaved with fragment extraction at sync steps and application `tau` steps later.

    Steps are counted by this loop rather than read from the optimizer's step count (which SPMD DiLoCo uses); the
    two agree because every train step advances the optimizer by one.
    """
    config, learner = self.config, self.learner
    token_counters = getattr(learner, "token_counters", None)
    self._log(self._reset_step_timer, True)
    for step in range(config.steps):
      learner.transport.raise_if_aborted(f"before step {step}")
      prof.maybe_activate_profiler(step, self.state)
      with jax.profiler.StepTraceAnnotation(f"train_learner_{learner.learner_idx}", step_num=step):
        batch = self.data_loader.load_next_batch(rampup_manager=self.rampup_manager)
        with maybe_record_goodput(learner.recorder, GoodputEvent.STEP, step), learner.on_mesh():
          self.state, metrics = self.p_train_step(self.state, batch)
      completed = step + 1
      if token_counters is not None:
        if isinstance(batch, dict) and "inputs" in batch and hasattr(batch["inputs"], "size"):
          step_tokens = int(batch["inputs"].size)
        else:
          step_tokens = int(config.global_batch_size_to_train_on * config.max_target_length)
        token_counters.record_step(learner.learner_idx, step_tokens, steps=1)

      with learner.on_mesh():
        should_extract = completed % self.steps_between_syncs == 0
        should_apply = completed - learner.tau > 0 and (completed - learner.tau) % self.steps_between_syncs == 0
        if learner.tau > 0:
          # Apply before extract when overlap is active so that at the boundary `tau == sync_cycle_length`,
          # the prior in-flight window completes (`on_sync_complete`) before the next window starts.
          if should_apply:
            self._apply_fragment(completed, prefetch_future)
          if should_extract:
            self._extract_fragment(completed)
        else:
          if should_extract:
            self._extract_fragment(completed)
          if should_apply:
            self._apply_fragment(completed, prefetch_future)

      # Same order as train_loop: run eval before writing the step's train metrics so `buffer_and_write_metrics`
      # finalizes this step's eval summary and checks `target_eval_loss` on the same step (including the final step).
      if config.eval_interval > 0 and step >= config.eval_start_step:
        if (step - config.eval_start_step) % config.eval_interval == 0:
          self._eval()
      # Every step, as in train_loop: the logger applies `log_period` itself and checks every loss for NaN/Inf.
      self._log(self._write_metrics, metrics, step, True)
      self._check_logging()
      prof.maybe_deactivate_profiler(step, self.state)
      if step == 0:
        # Start steady-state transport deadlines only after every learner has finished setup, the layout check, its
        # first compiled train step, and any step-0 eval.
        learner.transport.mark_learner_ready()

  def _log(self, fn, *args) -> None:
    """Runs `fn` on the logging thread; its failures surface in the training loop."""
    self.log_futures.append(self.log_pool.submit(fn, *args))
    while len(self.log_futures) > _MAX_PENDING_LOG_TASKS:
      self.log_futures.popleft().result()

  def _check_logging(self, wait: bool = False) -> None:
    while self.log_futures and (wait or self.log_futures[0].done()):
      self.log_futures.popleft().result()

  def _reset_step_timer(self, is_training: bool) -> None:
    self._last_completion[is_training] = (datetime.datetime.now(), -1)

  def _write_metrics(self, metrics, step: int, is_training: bool) -> None:
    """Writes one step's metrics, timing the step by when its results are ready.

    Steps are dispatched asynchronously and metrics are synced on this thread rather than in the train loop, so the
    time between dispatches says nothing about step time; the time between completions does.
    """
    jax.block_until_ready(metrics)
    now = datetime.datetime.now()
    last_time, last_step = self._last_completion[is_training]
    self._last_completion[is_training] = (now, step)
    step_time = (now - last_time) / (step - last_step)  # Averaged over the steps since the last logged one.
    # The logger evaluates the LR schedule eagerly; keep that op on this learner's own devices.
    with jax.default_device(self.learner.mesh.devices.flat[0]), jax.set_mesh(self.learner.mesh):
      self.logger.buffer_and_write_metrics(metrics, step, step_time_delta=step_time, is_training=is_training)

  def _eval(self) -> None:
    """Evaluates this learner's current (inner) parameters on its share of the eval data."""
    config = self.config
    if hasattr(self.eval_iterator, "reset"):
      self.eval_iterator.reset()
    self._log(self.logger.reset_eval_metrics)
    self._log(self.logger.mark_eval_loop_start)
    self._log(self._reset_step_timer, False)
    data_sharding = sharding.get_input_data_sharding(config, self.learner.mesh, rules=config.logical_axis_rules_for_eval)
    eval_step = 0
    for batch in self.eval_iterator:
      batch_sharding = sharding.get_batch_sharding_for_batch(config, data_sharding, batch)
      with self.learner.on_mesh(config.logical_axis_rules_for_eval):
        metrics = self.p_eval_step(self.state, jax.device_put(batch, batch_sharding))
      self._log(self._write_metrics, metrics, eval_step, False)
      eval_step += 1
      if 0 < config.eval_steps <= eval_step:
        break


def _root_cause(transport: ThreadedTransport, errors: list[tuple[str, BaseException]]) -> BaseException:
  """The failure that started the abort; every `TransportAborted` is a consequence of it."""
  if transport.cause is not None:
    return transport.cause
  return next((e for _, e in errors if not isinstance(e, TransportAborted)), errors[0][1])


def run_threaded_diloco(
    config,
    recorder: Any,
    train_step: Callable[..., Any],
    eval_step: Callable[..., Any],
    *,
    weight_strategy: WeightStrategy | None = None,
    use_decoupled_lerp: bool | None = None,
    decoupled_lerp_eps: float | None = None,
    alpha_interpolation: float | None = None,
    token_counters: TokenCounters | None = None,
    min_ready_learners: int | None = None,
    outer_checkpoint_dir: str | None = None,
    outer_checkpoint_period: int | None = None,
) -> None:
  """Runs threaded streaming DiLoCo: one learner thread per `diloco` slice plus the outer syncer.

  Raises:
    BaseException: The failure that stopped the run (the root cause, not another thread's `TransportAborted`).
      `exceptions.StopTraining` is not raised: as in train_loop, it ends the run gracefully.
  """
  if jax.process_count() != 1:
    raise ValueError(f"Threaded DiLoCo needs a single controller (e.g. Pathways), got {jax.process_count()} processes.")

  resolved_weight_strategy = WeightStrategy(config.diloco_weight_strategy) if weight_strategy is None else weight_strategy
  resolved_use_decoupled_lerp = config.diloco_use_decoupled_lerp if use_decoupled_lerp is None else use_decoupled_lerp
  resolved_decoupled_lerp_eps = config.diloco_decoupled_lerp_eps if decoupled_lerp_eps is None else decoupled_lerp_eps
  resolved_min_ready_learners = config.diloco_min_ready_learners if min_ready_learners is None else min_ready_learners
  resolved_ckpt_dir = config.diloco_outer_checkpoint_dir if outer_checkpoint_dir is None else outer_checkpoint_dir
  resolved_ckpt_period = (
      config.diloco_outer_checkpoint_period if outer_checkpoint_period is None else outer_checkpoint_period
  )

  tpu_meshes = diloco_sharding.split_mesh_along_axis(maxtext_utils.get_mesh_from_config(config), "diloco")
  cpu_meshes = [colocated_python.colocated_cpu_devices(mesh) for mesh in tpu_meshes]
  transport = ThreadedTransport(
      len(tpu_meshes),
      config.threaded_diloco_transport_timeout_seconds,
      wait_for_ready=(resolved_min_ready_learners == 0),
  )
  if token_counters is None and resolved_weight_strategy != WeightStrategy.UNIFORM:
    token_counters = TokenCounters(len(tpu_meshes), config.num_diloco_fragments)

  outer_checkpointer = OuterCheckpointer(resolved_ckpt_dir) if resolved_ckpt_dir else None
  errors: list[tuple[str, BaseException]] = []
  train_utils.maybe_apply_dcn_throttling(config)
  try:
    syncer = OuterSyncer(
        config,
        cpu_meshes,
        transport,
        weight_strategy=resolved_weight_strategy,
        use_decoupled_lerp=resolved_use_decoupled_lerp,
        token_counters=token_counters,
        decoupled_lerp_eps=resolved_decoupled_lerp_eps,
        min_ready_learners=resolved_min_ready_learners,
        outer_checkpointer=outer_checkpointer,
        outer_checkpoint_period=resolved_ckpt_period,
    )
    init_lock = threading.Lock()
    layout_check = TransferLayoutCheck()
    fault_tolerant = resolved_min_ready_learners > 0
    # Built before any thread starts, so that an invalid learner config fails without starting the others.
    learners = [
        Learner(
            i,
            config,
            mesh,
            cpu_meshes[i],
            transport,
            recorder,
            train_step,
            eval_step,
            init_lock,
            layout_check,
            alpha_interpolation=alpha_interpolation,
            token_counters=syncer.token_counters,
            fault_tolerant=fault_tolerant,
        )
        for i, mesh in enumerate(tpu_meshes)
    ]
    max_logging.log(f"Threaded DiLoCo: {len(tpu_meshes)} learners, outer step on learners {syncer.targets}.")

    with concurrent.futures.ThreadPoolExecutor(len(tpu_meshes), thread_name_prefix="diloco_learner") as pool:
      try:
        futures = [pool.submit(learner.run) for learner in learners]
        try:
          syncer.run()
        except BaseException as e:  # pylint: disable=broad-exception-caught
          transport.abort(cause=e)  # A no-op after a syncer failure; needed if e.g. the wait was interrupted.
          errors.append(("syncer", e))
        concurrent.futures.wait(futures)
        for i, f in enumerate(futures):
          if (error := f.exception()) is not None:
            errors.append((f"learner {i}", error))
      except BaseException as e:
        transport.abort(cause=e)  # E.g. a KeyboardInterrupt in this thread: stop the learners before joining them.
        raise
  finally:
    if outer_checkpointer is not None:
      outer_checkpointer.close()
    train_utils.maybe_cleanup_dcn_throttling(config)

  if not errors:
    record_goodput(recorder, RECORD_JOB_END_TIME)
    max_logging.log("Threaded DiLoCo: finished.")
    return
  succeeded_learners = len(learners) - sum(1 for name, _ in errors if name.startswith("learner "))
  if 0 < resolved_min_ready_learners <= succeeded_learners and not any(name == "syncer" for name, _ in errors):
    isolated = [(name, type(error).__name__) for name, error in errors]
    max_logging.log(f"Threaded DiLoCo: finished with quorum despite isolated learner failures: {isolated}.")
    record_goodput(recorder, RECORD_JOB_END_TIME)
    return
  root = _root_cause(transport, errors)
  per_thread = [(name, type(error).__name__) for name, error in errors]
  max_logging.log(f"Threaded DiLoCo: stopped by {type(root).__name__}; per thread: {per_thread}.")
  for name, error in errors:
    if error is not root and not isinstance(error, TransportAborted):
      details = "".join(traceback.format_exception(error)).rstrip()
      max_logging.log(f"Threaded DiLoCo: {name} also failed:\n{details}")
  if isinstance(root, exceptions.StopTraining):
    max_logging.log(f"Training stopped: {root}")
    record_goodput(recorder, RECORD_JOB_END_TIME)
    return
  raise root
