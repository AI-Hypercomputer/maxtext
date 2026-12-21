# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MaxText concrete implementation of AbstractTrainer for RL post-training.

Adapts MaxText's single-step compilation and execution primitives to implement
the MaxRL AbstractTrainer interface without running an outer loop.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
import dataclasses
import enum
import functools
import time
from typing import Any, Optional

from absl import logging
from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
from jax.experimental.layout import Format
import jax.numpy as jnp
from maxtext import weights
from maxtext.common import common_types
from maxtext.common import train_state_nnx
from maxtext.configs import pyconfig
from maxtext.integration.tunix.weight_mapping import raiden_unscan
from maxtext.integration.vllm import weight_converter
from maxtext.integration.vllm.convert_utils import (
    is_verify_weights_enabled,
    resolve_prefuse_moe_weights,
    resolve_rollout_tp,
)
from maxtext.m3.infra import offload as m3_offload
from maxtext.optimizers import optimizers
from maxtext.trainers.pre_train import train as maxtext_train
from maxtext.training_engine import checkpointing
from maxtext.training_engine import engine_types
from maxtext.training_engine import inflight_throttler
from maxtext.training_engine import metrics as metrics_module
from maxtext.training_engine import micro_step_profiler as profiler_module
from maxtext.training_engine import rl_engine
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils import sharding
from maxtext.utils import train_utils
import numpy as np
from orbax.checkpoint import v1 as ocp
from tunix.rl.common import datatypes
from tunix.sft import utils as sft_utils

# `id` of the empty buffer `get_metrics` returns when no metrics have been recorded.
# Mirrors Tunix's `PeftTrainer.get_metrics`, which returns `MetricsBuffer(id=-1)` in the
# same situation. Real buffers are identified by their train step, so this cannot collide.
EMPTY_METRICS_BUFFER_ID = engine_types.EMPTY_METRICS_BUFFER_ID

# Key under which `nnx.split(TrainStateNNX(...))` stores the model's own state.
_MODEL_STATE_KEY = "model"

# Key under which `nnx.split(TrainStateNNX(...))` stores the `nnx.Optimizer`, including optax
# state sharded by Zero-1.
_OPTIMIZER_STATE_KEY = "optimizer"

# Memory kinds for `optimizer_memory_host_offload`: the optimizer state stays in pinned host
# memory between updates and is moved to the device only inside `_update_kernel`. Under
# `optimizer_device_resident_gib > 0`, the largest non-scalar optimizer leaves up to that per-device
# budget remain in `device` memory between updates and are updated in place via buffer donation,
# while the remaining optimizer leaves stay in `pinned_host` memory.
_HOST_MEMORY_KIND = "pinned_host"
_DEVICE_MEMORY_KIND = "device"

# The kernels an update is made of, in the order a step runs them. `compile_kernels()` is
# keyed by these, and so is the ahead-of-time entry point in `maxtext_engine_compile`.
KERNEL_NAMES = engine_types.KERNEL_NAMES


def _is_jax_dynamic(value: Any) -> bool:
  """Returns True if `value` can cross a `jax.jit` boundary as a traced argument.

  A `gen_model_input_fn` returns the loss function's keyword arguments, and only some of
  them are arrays. Tunix's GRPO adapter, for instance, returns a `TrainExample` alongside
  an `algo_config` object and integer `pad_id`/`eos_id`. The arrays must be traced; the
  rest must be closed over, or `jax.jit` rejects the call outright. `jax.ShapeDtypeStruct`
  counts too: `compile_kernels()` drives the whole path on shapes alone, and an aval closed over as a
  constant cannot be traced at all.
  """
  leaves = jax.tree.leaves(value)
  if not leaves:
    # An all-`None` subtree (e.g. an unset `ref_per_token_logps`) flattens to nothing. It
    # carries no data either way, so tracing it is harmless and keeps the treedef intact.
    return True
  return any(isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct, np.ndarray, np.generic)) for leaf in leaves)


def _normalize_axis_rules(rules: Any) -> Any:
  """Returns a logical axis rule set as nested tuples, so two spellings of one set compare equal.

  `HyperParameters` turns `logical_axis_rules` into tuples but leaves
  `logical_axis_rules_for_eval` as the lists the YAML held.
  """
  if isinstance(rules, (list, tuple)):
    return tuple(_normalize_axis_rules(entry) for entry in rules)
  return rules


def _split_static_and_dynamic(batch: Any) -> tuple[Any, dict[str, Any]]:
  """Splits a loss-input batch into traced arrays and closed-over constants.

  Only dict batches can be split -- those are the ones produced by a `gen_model_input_fn`,
  whose entries are named keyword arguments. Anything else is MaxText's positional `data`
  and is passed through untouched.

  The split has a consequence worth stating plainly: whatever lands in `static` is
  **closed over** by the compiled kernel, not passed to it. If a `gen_model_input_fn`
  returns a different static value on a later call -- a swapped `algo_config`, a pad id
  that varies by step -- the kernel keeps using the one captured at compile time. That
  would be a wrong answer with no error and no log line, so `_batch_signature` includes
  the static half by value and a change forces a recompile. Do not drop it from the
  signature as a cost saving; the comparison is over a handful of small objects, while the
  failure it prevents is silent.

  Returns:
    `(dynamic, static)`. `static` is empty for non-dict batches.
  """
  if not isinstance(batch, dict):
    return batch, {}
  dynamic: dict[str, Any] = {}
  static: dict[str, Any] = {}
  for key, value in batch.items():
    # Python scalars are constants in practice (`pad_id`, `eos_id`) and are better baked
    # into the executable than traced, which would defeat constant folding in the masks
    # they build.
    if isinstance(value, (int, float, bool)) or not _is_jax_dynamic(value):
      static[key] = value
    else:
      dynamic[key] = value
  return dynamic, static


def _batch_signature(dynamic_batch: Any, static_batch: dict[str, Any]) -> Any:
  """Returns a key identifying everything a compiled kernel was built against.

  Two halves, for two different reasons:

  - the traced half by treedef/shape/dtype, because `in_shardings` is baked into the
    compiled callable, so a batch whose structure differs needs a fresh one. Without this
    the second structure raises a confusing `in_shardings` prefix-mismatch instead of
    simply recompiling.
  - the static half by value, because those are *closed over* by the compiled kernel. A
    caller that changes one -- a different `algo_config`, a scheduled `pad_id` -- would
    otherwise keep silently computing against the value captured at compile time.

  Compared with `!=` rather than hashed: the static half holds arbitrary caller objects,
  and common ones (`types.SimpleNamespace`) define `__eq__` and are therefore unhashable.
  """
  leaves, treedef = jax.tree.flatten(dynamic_batch)
  shapes = tuple((jnp.shape(leaf), jnp.result_type(leaf)) for leaf in leaves)
  return (treedef, shapes, static_batch)


_REPLICATED_BATCH_DIM_WARNING = (
    "%s with batch dim %d does not divide mesh axis %r (size %d), so that "
    "dimension is replicated instead of sharded: every device along the axis holds and "
    "computes the whole micro-batch, %dx the work a sharded one would do there. Results "
    "stay correct. If it was not deliberate -- a sequence-packed micro-batch is always "
    "size 1 and has no alternative -- make the micro-batch a multiple of the axis size."
)


def _strip_metadata(payload: Any) -> Any:
  """Returns `payload` with any dataclass `metadata` field cleared to `{}`."""
  if dataclasses.is_dataclass(payload) and "metadata" in payload.__dataclass_fields__:
    return dataclasses.replace(payload, metadata={})
  return payload


# The mesh axis a data-parallel gradient all-reduce runs over. Only this one is ever tagged
# `reduced`/`unreduced`; see `_deferred_all_reduce_shardings`.
_DATA_AXIS = "data"


def _tag_sharding(named_sharding: jax.sharding.NamedSharding, field: str) -> jax.sharding.NamedSharding:
  """Marks a sharding `reduced` or `unreduced` over the data axis.

  A tensor already sharded over that axis is returned untouched: it holds no cross-replica
  partial to defer, and JAX rejects a spec that both shards and reduces over one axis
  (`ValueError: partitions cannot overlap with reduced axes passed to PartitionSpec`).

  The axes come from `get_mesh_axes_used_by_tensor_spec`, which flattens: one dimension can be
  sharded over several axes at once, and a per-dimension check would read that nested
  `('data', 'fsdp')` as a single unrecognised entry and tag a parameter that is in fact already
  sharded over `data`. Applied to `.partitions` rather than to the spec, because iterating a
  spec that already carries a tag raises.
  """
  if getattr(named_sharding, "memory_kind", None) == _HOST_MEMORY_KIND:
    return named_sharding
  if _DATA_AXIS in sharding.get_mesh_axes_used_by_tensor_spec(named_sharding.spec.partitions):
    return named_sharding
  return named_sharding.update(spec=named_sharding.spec.update(**{field: {_DATA_AXIS}}))


def _deferred_all_reduce_shardings(config: Any, mesh: jax.sharding.Mesh, params_shardings: Any) -> tuple[Any, Any]:
  """Returns `(reduced params, unreduced gradients)` sharding trees, or `(None, None)`.

  Tagging the parameters that are differentiated `reduced` over the data axis makes their
  cotangents come out `unreduced`: each replica then holds a partial sum that accumulates
  locally across micro-batches, and the cross-replica all-reduce runs once per optimizer
  step across the engine's separate `jax.jit` dispatches.

  `(None, None)` -- the untagged status quo -- whenever the tag would be unsound:

  - not explicit sharding, where reduced/unreduced specs do not exist;
  - a mesh with any non-Explicit axis, which those specs are also rejected on. A caller can
    hand the engine an all-Auto mesh regardless of `config.shard_mode`;
  - any mesh axis other than "data" has size > 1. JAX requires the unreduced set to be
    exactly the axes the gradient contracts over, and "data" is the only one the tag ever
    names, so a second axis over any contracted dimension makes the backward pass illegal.
    `fsdp` gets there through the batch ("unreduced axes should be equal to the contracting
    specs. Got unreduced axes=frozenset({'data'}) and contracting spec=(('data', 'fsdp'),
    None)") and `tensor` through the feature dimension ("... and contracting spec=('data',
    None, 'tensor')"). Widening the tag is not the fix in either case: a parameter sharded
    over `fsdp` or `tensor` cannot also be unreduced over it. So the rule is the blunt one
    -- pure data parallelism or no deferral -- rather than a list of the axes known to
    break, which is how `tensor` was missed. Read the mesh that resolved rather than
    `config.ici_*_parallelism`, which may still be -1 (auto-fill).
  - the batch dimension is not sharded over "data" after all, leaving no cross-replica
    partial to defer and nothing for the tag to describe.
  """
  if config.shard_mode != common_types.ShardMode.EXPLICIT or bool(getattr(config, "use_m3_model", False)):
    # Stock `flax.nnx.RMSNorm` in m3 rejects `reduced={'data'}` scale operands on pure-DP explicit meshes.
    return None, None
  if mesh.shape.get(_DATA_AXIS, 1) <= 1:
    return None, None
  if any(axis_type != jax.sharding.AxisType.Explicit for axis_type in mesh.axis_types):
    return None, None
  if any(size > 1 for axis, size in mesh.shape.items() if axis != _DATA_AXIS):
    return None, None
  try:
    batch_axes = sharding.batch_mesh_axes(mesh, rules=config.logical_axis_rules)
  except (KeyError, ValueError, IndexError):
    # No usable "activation_batch" rule for this mesh: leave the gradients untagged.
    return None, None
  if batch_axes != frozenset({_DATA_AXIS}):
    return None, None
  return (
      jax.tree.map(lambda s: _tag_sharding(s, "reduced"), params_shardings),
      jax.tree.map(lambda s: _tag_sharding(s, "unreduced"), params_shardings),
  )


def _all_reduced_grad_mask(config: Any, mesh: jax.sharding.Mesh, grad_shardings: Any, params: Any) -> Any:
  """Returns, per parameter, whether `fwd_bwd` returns its gradient uncast, or None to cast every leaf there.

  Under `cast_grads_after_all_reduce`, a gradient that `fwd_bwd` sums across devices by an all-reduce
  alone leaves it in the parameter's dtype and is cast to `grad_dtype` as it joins the running sum, in a
  later program, where XLA cannot move the cast ahead of the all-reduce. Those are taken to be the
  gradients of parameters sharded over none of the mesh axes that shard the input data's batch and
  sequence dimensions, such as norm scales. Every other gradient is still cast inside `fwd_bwd`, which
  keeps most of its output in `grad_dtype`: under fsdp, one whose parameter is sharded over such an axis
  is reduce-scattered; one that leaves `fwd_bwd` unreduced (`_deferred_all_reduce_shardings`) is not
  reduced there at all; and one already in `grad_dtype` has no cast to move.

  None when the key is off or when no gradient qualifies.

  Args:
    config: The engine's config.
    mesh: The engine's mesh.
    grad_shardings: The gradients' shardings as they leave `fwd_bwd`.
    params: The parameters, or their avals; a gradient has its parameter's dtype.
  """
  if not config.cast_grads_after_all_reduce:
    return None
  token_axes = set()
  for entry in sharding.get_input_data_sharding(config, mesh).spec:
    for axis in sharding.mesh_axes_for_dim(entry):
      if mesh.shape.get(axis, 1) > 1:
        token_axes.add(axis)
  if not token_axes:
    return None

  grad_dtype = jnp.dtype(config.grad_dtype)

  def reduced_by_all_reduce_alone(grad_sharding, param):
    if not jnp.issubdtype(param.dtype, jnp.floating) or param.dtype == grad_dtype:
      return False
    spec = grad_sharding.spec
    sharded_axes = sharding.get_mesh_axes_used_by_tensor_spec(spec.partitions)
    return not spec.unreduced and not token_axes.intersection(sharded_axes)

  mask = jax.tree.map(reduced_by_all_reduce_alone, grad_shardings, params)
  return mask if any(jax.tree.leaves(mask)) else None


_ZERO1_DECLINED_WARNING = (
    "`shard_optimizer_over_data` (Zero-1) is set, but this engine cannot honour it (%s), so the "
    "optimizer state stays replicated over the data axis. Logged once per engine instance."
)


def _zero1_active(config: Any, mesh: jax.sharding.Mesh) -> str | None:
  """Returns why Zero-1 cannot run here, or None when it can.

  Zero-1 shards the optimizer's parameter-shaped state over the data axis, so each replica
  keeps and updates 1/N of the moments. The engine implements it by resharding the
  gradients and the parameters onto that same layout inside `_update_kernel` and gathering
  the new parameters back on the way out, which needs the reshards to be real ops on a
  mesh whose axes are `Explicit` -- under `auto` the layout is GSPMD's to choose and these
  would be hints it may ignore, giving a silently replicated optimizer again.

  The flag being off is a reason like any other, so a single call answers "should this run"
  rather than leaving the caller to test the flag as well.
  """
  if not config.shard_optimizer_over_data:
    return "it is not enabled"
  if config.shard_mode != common_types.ShardMode.EXPLICIT:
    return "it needs shard_mode=explicit"
  if mesh.shape.get(_DATA_AXIS, 1) <= 1:
    return f"the mesh has no {_DATA_AXIS!r} axis to shard the optimizer over"
  if any(axis_type != jax.sharding.AxisType.Explicit for axis_type in mesh.axis_types):
    return "the mesh has non-Explicit axes"
  return None


def _zero1_sharding(mesh: Any, aval: Any, base: jax.sharding.NamedSharding | None) -> jax.sharding.NamedSharding | None:
  """Returns `base` with the data axis added, or None to leave the value where it is.

  Thin wrapper over the pre-train path's `add_data_to_sharding` so the parameters, the
  gradients and the optimizer moments are placed by one function of `(shape, base
  sharding)`. That is what makes them agree without matching up two pytrees: a moment
  mirrors its parameter's shape and starts from its layout, so it lands on the same spec.
  A value with no dimension the data axis divides -- a scalar `count`, an odd-sized bias --
  comes back unchanged and stays replicated, on all three trees alike.
  """
  if base is None or not hasattr(aval, "shape"):
    return None
  try:
    target = sharding.add_data_to_sharding(mesh, (), aval, base)
  except AssertionError:
    # add_data_to_sharding rejects a shape it cannot shard; leave the value replicated.
    return None
  # `add_data_to_sharding` may return a new NamedSharding without the base's memory kind. Keep the
  # kind, so a pinned-host leaf (`optimizer_memory_host_offload`) stays on the host.
  base_kind = base.memory_kind
  if base_kind is not None and target.memory_kind != base_kind:
    target = target.with_memory_kind(base_kind)
  return None if target == base else target


def _to_tunix_weighted_metric(value: Any) -> Any:
  """Converts plain `engine_types.WeightedMetric` to `tunix.sft.utils.WeightedMetric`.

  Preserves `tunix.sft.utils.WeightedMetric` and all `WeightedMetric` subclasses
  (both Tunix and MaxText) untouched. Inspects Python types only so it is safe
  during `jax.jit` tracing.
  """
  if type(value) is engine_types.WeightedMetric:  # pylint: disable=unidiomatic-typecheck
    return sft_utils.WeightedMetric(
        unreduced_sum=value.unreduced_sum,
        denominator=value.denominator,
        eps=value.eps,
        min_denom=value.min_denom,
    )
  return value


def _normalize_aux_metrics(aux: Mapping[str, Any]) -> dict[str, Any]:
  """Normalizes plain `engine_types.WeightedMetric` entries in an aux dict."""
  return {
      key: (_normalize_aux_metrics(value) if isinstance(value, dict) else _to_tunix_weighted_metric(value))
      for key, value in aux.items()
  }


def _normalize_loss_output(out: Any, has_aux: bool) -> sft_utils.LossOutput:
  """Normalizes whatever a loss function returned into `tunix.sft.utils.LossOutput`.

  Shared by the training and evaluation kernels. Accepts both `tunix.sft.utils`
  (Tunix) and `engine_types` (MaxText) `LossOutput`/`WeightedMetric` instances
  as well as 2-element `(loss, aux)` tuples.

  Args:
    out: The loss function's return value.
    has_aux: Whether the caller considers a 2-tuple's second element to be
      auxiliary output worth recording.

  Returns:
    The equivalent `tunix.sft.utils.LossOutput`.

  Raises:
    TypeError: If `out` matches none of the accepted shapes.
  """
  if isinstance(out, (sft_utils.LossOutput, engine_types.LossOutput)):
    aux_metrics = _normalize_aux_metrics(out.aux_metrics) if isinstance(out.aux_metrics, Mapping) else out.aux_metrics
    return sft_utils.LossOutput(
        primary_loss=_to_tunix_weighted_metric(out.primary_loss),
        aux_metrics=aux_metrics,
    )
  if isinstance(out, sft_utils.WeightedMetric) or engine_types.is_weighted_metric(out):
    return sft_utils.LossOutput(primary_loss=_to_tunix_weighted_metric(out), aux_metrics={})
  if isinstance(out, (tuple, list)) and len(out) == 2:
    loss_val, aux = out
    if isinstance(loss_val, sft_utils.WeightedMetric) or engine_types.is_weighted_metric(loss_val):
      primary_loss = _to_tunix_weighted_metric(loss_val)
    elif isinstance(aux, dict) and "xent_sum" in aux and "total_weights" in aux:
      # `maxtext_train.loss_fn` (`src/maxtext/trainers/pre_train/train.py`) is shared with the
      # `pre_train` loop, where `aux["moe_lb_loss"]`, `aux["indexer_loss"]`, and
      # `aux["mtp_loss"]` must remain per-microbatch normalized means for metric logging. Scale
      # them by `total_weights` here to reconstruct the token-weighted sum for `WeightedMetric`
      # aggregation across variable-token micro-batches.
      aux_loss = sum(
          jnp.asarray(aux[key], jnp.float32)
          for key in ("moe_lb_loss", "indexer_loss", "mtp_loss")
          if aux.get(key) is not None
      )
      primary_loss = sft_utils.WeightedMetric(
          unreduced_sum=aux["xent_sum"] + aux_loss * jnp.asarray(aux["total_weights"], jnp.float32),
          denominator=aux["total_weights"],
      )
    else:
      raise TypeError(
          f"Cannot construct WeightedMetric from 2-tuple loss return with elements "
          f"of type ({type(loss_val).__name__}, {type(aux).__name__}). Expected first element to be a "
          "WeightedMetric, or second element to be a dict containing 'xent_sum' and 'total_weights'."
      )

    aux_metrics = _normalize_aux_metrics(aux) if (has_aux and isinstance(aux, dict)) else {}
    return sft_utils.LossOutput(
        primary_loss=primary_loss,
        aux_metrics=aux_metrics,
    )
  raise TypeError(
      f"Unsupported return type from loss function: {type(out)}. "
      "Expected LossOutput, WeightedMetric, "
      "or a 2-element tuple/list: (loss, aux_metrics)."
  )


def to_aval(value: Any, target_sharding: jax.sharding.Sharding | None = None) -> Any:
  """Returns `value` as a `jax.ShapeDtypeStruct` on `target_sharding` or its own, or unchanged if it has no shape."""
  if not hasattr(value, "shape") or not hasattr(value, "dtype"):
    return value
  return jax.ShapeDtypeStruct(
      value.shape,
      value.dtype,
      sharding=target_sharding if target_sharding is not None else getattr(value, "sharding", None),
  )


def _place_multihost_leaf(leaf: Any, target: jax.sharding.Sharding) -> jax.Array:
  """Builds a global `jax.Array` on `target` from a host-local array held on every process.

  In multi-process JAX (`jax.process_count() > 1`), `jax.device_put` and passing host-local NumPy
  arrays into sharded executables fail when `target` spans non-local devices. Slicing each
  process's addressable shards through `jax.make_array_from_callback` avoids cross-host transfers,
  keeps addressable `jax.Array` leaves on device without a `jax.device_get` host sync, and works
  for rank-0 and zero-width arrays alike.

  Args:
    leaf: A host-local `np.ndarray`, `np.generic`, or fully addressable `jax.Array`.
    target: The global `jax.sharding.Sharding` across the engine mesh.

  Returns:
    A global `jax.Array` placed on `target`.
  """
  if isinstance(leaf, jax.Array):
    return jax.make_array_from_callback(leaf.shape, target, lambda idx, a=leaf: a[idx], dtype=leaf.dtype)
  arr = np.asarray(leaf)
  dtype = jax.dtypes.canonicalize_dtype(arr.dtype)
  return jax.make_array_from_callback(arr.shape, target, lambda idx, a=arr: a[idx], dtype=dtype)


def _profiled_step(name: str, control_profile: bool = False) -> Callable[..., Any]:
  """Decorator factory to instrument an instance method with a trace and profiler controls.

  Args:
      name: The label used for the `jax.profiler.StepTraceAnnotation`.
      control_profile: If True, calls `self._profiler.maybe_activate` and `self._profiler.maybe_deactivate`
          to activate and deactivate the profiling.

  Returns:
      A decorator that wraps an instance method to inject profiling and trace annotations.
  """

  # pylint: disable=protected-access
  def decorator(method: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(method)
    def wrapper(self, *args: Any, **kwargs: Any) -> Any:
      step_to_profile = self.total_micro_steps
      current_micro_step_count = self.micro_step_count
      if control_profile:
        self._profiler.maybe_activate(
            step_to_profile,
            current_micro_step_count,
            self.train_step,
            blocking_object=self.state,
        )
      with jax.profiler.StepTraceAnnotation(name, step_num=self.train_step):
        result = method(self, *args, **kwargs)
      if control_profile:
        self._profiler.maybe_deactivate(
            step_to_profile,
            current_micro_step_count,
            self.train_step,
            blocking_object=self.state,
        )
      return result

    return wrapper

  return decorator


def _traced(name: str) -> Callable[..., Any]:
  """Decorator factory that wraps an instance method in `jax.profiler.TraceAnnotation(name)`."""

  def decorator(method: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(method)
    def wrapper(self, *args: Any, **kwargs: Any) -> Any:
      with jax.profiler.TraceAnnotation(name):
        return method(self, *args, **kwargs)

    return wrapper

  return decorator


class _StepTimer:
  """Records elapsed monotonic durations (in seconds) for named sub-steps."""

  def __init__(self) -> None:
    self._start = time.monotonic()
    self.timings: dict[str, float] = {}

  @contextlib.contextmanager
  def measure(self, name: str):
    """Measures the wall-clock duration of a block and stores it under `name`."""
    t0 = time.monotonic()
    try:
      yield
    finally:
      self.timings[name] = time.monotonic() - t0

  def elapsed(self) -> float:
    """Returns total elapsed seconds since this timer was created."""
    return time.monotonic() - self._start


def _with_d2h_s(metadata: Sequence[Any], d2h_s: float) -> Any:
  """Attaches `d2h_s` onto `WorkUnitMetadata` items when the init field exists."""
  updated = False
  tagged: list[Any] = []
  for item in metadata:
    if (
        dataclasses.is_dataclass(item)
        and not isinstance(item, type)
        and any(f.name == "d2h_s" and f.init for f in dataclasses.fields(item))
    ):
      tagged.append(dataclasses.replace(item, d2h_s=d2h_s))
      updated = True
    else:
      tagged.append(item)
  return tagged if updated else metadata


def _parse_delta_generation(value: Any) -> int | None:
  """Returns `int(value)` when `value` is a non-bool uint64 generation (`1 <= v < 2**64`), else None."""
  if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
    return None
  gen = int(value)
  return gen if 0 < gen < (1 << 64) else None


def _extract_delta_request_key(sync_request: Any) -> tuple[int, int | None] | None:
  """Returns `(uuid, delta_base_generation)` when valid for same-step reuse, else None."""
  if sync_request is None:
    return None
  extra_config = getattr(sync_request, "extra_config", None)
  if not isinstance(extra_config, Mapping):
    return None
  req_uuid = _parse_delta_generation(extra_config.get("uuid"))
  if req_uuid is None:
    return None
  raw_base_gen = extra_config.get("delta_base_generation")
  if raw_base_gen is None:
    return (req_uuid, None)
  base_gen = _parse_delta_generation(raw_base_gen)
  if base_gen is None or base_gen == req_uuid:
    return None
  return (req_uuid, base_gen)


def _filter_aligned_patch_capacity_fn(
    patch_capacity_fn: Callable[[str, Any], int],
    rollout_mesh_shapes: Mapping[str, tuple[int, ...]],
) -> Callable[[str, Any], int]:
  """Wraps `patch_capacity_fn` to return 0 for rollout-misaligned weights.

  Delta encoding requires every rollout shard to consist of whole trainer
  shards (`trainer_shards[d] % rollout_shards[d] == 0` on every axis). Weights
  relaxed during conversion (for example 3D+ 16-bit attention KV kernels) stay
  dense instead of failing patch validation on the rollout.

  Args:
    patch_capacity_fn: Underlying `(name, array) -> capacity` selector.
    rollout_mesh_shapes: Canonicalized mapping from weight key to rollout
      per-axis shard counts.

  Returns:
    Wrapped callback returning 0 whenever an array's trainer sharding is not a
    per-axis multiple of its rollout sharding (or lacks `shard_shape`).
  """

  def _guarded(name: str, arr: Any) -> int:
    capacity = patch_capacity_fn(name, arr)
    if capacity <= 0:
      return 0
    if not rollout_mesh_shapes:
      return capacity
    rollout_mesh = rollout_mesh_shapes.get(name)
    if rollout_mesh is None:
      rollout_mesh = rollout_mesh_shapes.get(weight_converter.canonical_param_key(name))
    if rollout_mesh is None:
      return capacity
    arr_sharding = getattr(arr, "sharding", None)
    if arr_sharding is None or not hasattr(arr_sharding, "shard_shape"):
      return 0
    global_shape = tuple(int(d) for d in arr.shape)
    try:
      shard_shape = tuple(int(d) for d in arr_sharding.shard_shape(global_shape))
    except ValueError:
      return 0
    if len(global_shape) != len(rollout_mesh) or any(s <= 0 or g % s != 0 for g, s in zip(global_shape, shard_shape)):
      return 0
    trainer_shards = tuple(g // s for g, s in zip(global_shape, shard_shape))
    if not all(r > 0 and t % r == 0 for t, r in zip(trainer_shards, rollout_mesh)):
      return 0
    return capacity

  return _guarded


class MaxTextTrainingEngine(rl_engine.RLTrainingEngine):
  """Concrete trainer wrapping MaxText single-step SPMD execution for NNX models.

  Subclasses `RLTrainingEngine` (and transitively `BaseTrainingEngine`) while shared and
  RL-specific method implementations migrate into `base_engine.py` and `rl_engine.py`;
  once migration completes, this module will become a compatibility alias to
  `rl_engine.RLTrainingEngine`.
  """

  def __init__(
      self,
      training_config: pyconfig.HyperParameters,
      mesh: jax.sharding.Mesh | None = None,
      wrap_with_tunix_adapter: bool = False,
      tokenizer_pad_id: int | None = None,
      checkpoint_multiprocessing_options: ocp.options.MultiprocessingOptions | None = None,
      raiden_patch_capacity_fn: Callable[[str, Any], int] | None = None,
  ) -> None:
    """Initializes the MaxText trainer state and sharded model.

    Args:
      training_config: MaxText HyperParameters configuration instance.
      mesh: Optional SPMD device mesh.
      wrap_with_tunix_adapter: If True, wraps the model in `TunixMaxTextAdapter` so it accepts Tunix's
        `model(input_tokens, positions=..., attention_mask=..., cache=...)` call signature and returns
        `(logits, None)`. Required when driving this engine from a Tunix loss function.
      tokenizer_pad_id: Tokenizer pad token id, forwarded to the adapter. Required when
        `wrap_with_tunix_adapter` is True: without it the adapter has no `segment_ids` to synthesize when
        Tunix supplies none, MaxText falls back to causal-only masking, and pad positions are attended to --
        silently corrupting trainer log-probs on every batch.
      checkpoint_multiprocessing_options: Orbax multiprocessing options for every checkpoint this engine
        saves or restores (including `load_parameters_path`), e.g. to scope barriers and the primary host
        to the processes of `mesh` when they share a `jax.distributed` world with processes that never
        checkpoint. None keeps Orbax's all-process defaults.
      raiden_patch_capacity_fn: Optional callback `(name, array) -> int` returning the delta-sync patch
        capacity per tensor (0 disables delta encoding for that tensor). None disables delta weight sync.

    Raises:
      TypeError: If training_config is not a pyconfig.HyperParameters instance, or if
        `raiden_patch_capacity_fn` is neither callable nor None.
      ValueError: If training_config.model_name is not specified or empty, or if `wrap_with_tunix_adapter`
        is requested without `tokenizer_pad_id` or without a `mesh`.
      NotImplementedError: If `training_config.lora.enable_lora` is True. This engine has no LoRA
        path and would otherwise full-finetune the base model while the config claims LoRA. Also
        if `parameter_memory_host_offload` is set, or if `logical_axis_rules_for_eval` differs from
        `logical_axis_rules`.
    """
    if not isinstance(training_config, pyconfig.HyperParameters):
      raise TypeError(
          "MaxTextTrainingEngine requires a pyconfig.HyperParameters instance," f" got {type(training_config).__name__}"
      )
    if raiden_patch_capacity_fn is not None and not callable(raiden_patch_capacity_fn):
      raise TypeError(f"raiden_patch_capacity_fn must be callable or None, got {type(raiden_patch_capacity_fn).__name__}")
    if wrap_with_tunix_adapter:
      if tokenizer_pad_id is None:
        raise ValueError(
            "wrap_with_tunix_adapter=True requires tokenizer_pad_id. Without it the adapter cannot build "
            "segment_ids, so pad positions are attended to and trainer log-probs are silently wrong."
        )
      if mesh is None:
        raise ValueError("wrap_with_tunix_adapter=True requires a mesh; the adapter is built under it.")

    # This engine has no LoRA path
    if training_config.lora.enable_lora:
      raise NotImplementedError(
          "MaxTextTrainingEngine does not support LoRA, but lora.enable_lora=True was set. "
          "This engine trains all parameters, set lora.enable_lora=False to train with this engine."
      )
    # This engine has no path that keeps the weights in host memory, so reject the flag rather
    # than silently leave every weight in HBM.
    if training_config.parameter_memory_host_offload:
      raise NotImplementedError(
          "MaxTextTrainingEngine does not support parameter_memory_host_offload; set it to False. "
          "optimizer_memory_host_offload is supported."
      )
    # `train.py` evaluates under `logical_axis_rules_for_eval`; this engine evaluates under the
    # training rules, so reject a different eval rule set rather than silently ignore it.
    eval_rules = _normalize_axis_rules(training_config.logical_axis_rules_for_eval or ())
    if eval_rules and eval_rules != _normalize_axis_rules(training_config.logical_axis_rules):
      raise NotImplementedError(
          "MaxTextTrainingEngine evaluates under the training logical_axis_rules and does not support separate "
          "eval rules, but logical_axis_rules_for_eval differs from them (custom_mesh_and_rule_for_eval="
          f"{training_config.custom_mesh_and_rule_for_eval.value!r}). Leave custom_mesh_and_rule_for_eval unset, "
          "or set it to the same value as custom_mesh_and_rule."
      )
    self._config = training_config
    self._mesh = mesh
    self._checkpoint_multiprocessing_options = checkpoint_multiprocessing_options
    self._init_rng = jax.random.PRNGKey(training_config.init_weights_seed)
    self._loss_fn: Callable[..., Any] | None = None
    self._fwd_only_fn: Callable[..., Any] | None = None
    # Defaults to True so the built-in `maxtext_train.loss_fn` -- which returns
    # `(loss, aux)` with real aux and is used whenever `with_loss_fn` is never called --
    # keeps recording its aux metrics. `with_loss_fn` overrides this per its own default.
    self._has_aux: bool = True
    self._gen_model_input_fn: Callable[[Any], dict[str, Any]] | None = None
    self._compiled = False
    self._compiled_fwd_bwd: Any = None
    self._compiled_accumulate: Any = None
    self._compiled_update: Any = None
    self._compiled_signature: Any = None
    self._compiled_eval: Any = None
    self._compiled_eval_signature: Any = None
    self._compiled_fwd_only: Any = None
    self._compiled_fwd_only_signature: Any = None
    self._model_graphdef: Any = None
    self._state_graphdef: Any = None
    self._replicated_batch_warned: bool = False
    self._fwd_only_replicated_batch_warned: bool = False
    # Which parameters `trainable_parameters_mask` freezes, as a function of the parameter tree,
    # or None when it freezes none. `_freeze_mask` caches its value for the compiled kernels.
    self._freeze_mask_fn = optimizers.get_path_mask_fn(
        training_config.trainable_parameters_mask, match_returns_true=False
    )
    self._freeze_mask: Any = None
    if not training_config.model_name:
      raise ValueError("training_config.model_name must be specified")
    self._model = self._build_model(wrap_with_tunix_adapter, tokenizer_pad_id)
    if self._mesh is None:
      raise ValueError("Model builder must provide or derive a device mesh.")
    self._state: Any = None
    # Pure-pytree mirror of the model and train state, carried across steps so the step path
    # never re-walks the module graph. `None` means "not cached".
    self._params_pure: Any = None
    self._rest_pure: Any = None
    self._state_pure: Any = None
    self._accumulated_grads: Any = None
    # Summed loss denominators behind `_accumulated_grads`, which are unreduced: this is the
    # divisor `update()` applies once.
    self._accumulated_denominator: Any = None
    # Set together by `_compile_for_batch` when the data-parallel all-reduce can be deferred
    # to the optimizer step; all three `None` selects the untagged path. The parameters as
    # `_fwd_bwd_kernel` differentiates them, the gradients as they cross every kernel
    # boundary, and the gradients once reduced. See `_deferred_all_reduce_shardings`.
    self._reduced_params_shardings: Any = None
    self._unreduced_grad_shardings: Any = None
    self._plain_grad_shardings: Any = None
    # Set together by `_compile_for_batch` under `cast_grads_after_all_reduce`: which gradient
    # leaves `fwd_bwd` returns uncast (see `_all_reduced_grad_mask`), and the jitted cast that brings
    # them to `grad_dtype` when they start the running sum. Starts as `None` (before any compile),
    # which casts every leaf inside `fwd_bwd`.
    self._uncast_grad_mask: Any = None
    self._cast_uncast_grads: Any = None
    # Set together by `_compile_for_batch` when Zero-1 is on: the parameters as
    # `_update_kernel` shards them to meet the optimizer state, and as it hands them back.
    # `None` keeps the whole update on the replicated layout. See `_zero1_active`.
    self._zero1_params_shardings: Any = None
    self._gathered_params_shardings: Any = None
    self._zero1_warned = False
    # Set by `_compile_for_batch` under `optimizer_memory_host_offload`: the device shardings
    # `_update_kernel` moves the pinned-host optimizer state onto. `None` without offload.
    self._optimizer_device_shardings: Any = None
    # Deduplicates the `OPT-RESIDENT` logging announcement per distinct device-resident leaf selection.
    self._opt_resident_logged: Any = None
    # Physical shardings for selective host offload kernels and NaN-skip selection;
    # populated by `_build_jitted_kernels`.
    self._selective_grad_shardings: Any = None
    self._selective_state_shardings: Any = None
    # Micro step count within the current training step. Resets on `update()`.
    self._micro_step_count = 0
    # Every micro step this run has ever folded in across optimizer steps.
    self._total_micro_steps = 0
    self._cached_losses: list[engine_types.WeightedMetricLike | jax.Array] = []
    # `create_training_optimizer` returns a raw optax GradientTransformation. `TrainStateNNX.apply_gradients`
    # calls `optimizer.update(model, grads)`, which is the nnx.Optimizer signature, and
    # `checkpointing.CheckpointState` expects an nnx.Optimizer too, so wrap it here. `wrt=nnx.Param`
    # covers every parameter, which is correct only because LoRA is rejected above.
    self._learning_rate_schedule, tx = train_utils.create_training_optimizer(self._config, self._model, mesh=self._mesh)
    self._optimizer = self._build_optimizer(tx)
    if self._config.use_m3_model:
      from maxtext.m3 import models as m3_models  # pylint: disable=g-import-not-at-top,import-outside-toplevel

      m3_models.configure_engine(self)
    self._train_step: int = 0

    self._checkpoint_manager = checkpointing.CheckpointManager(
        checkpoint_dir=self._checkpoint_dir(),
        config=self._config,
        multiprocessing_options=self._checkpoint_multiprocessing_options,
    )
    self._metrics_recorder = metrics_module.MetricsRecorder()
    self._eval_metrics_recorder = metrics_module.MetricsRecorder(mode=metrics_module.Mode.EVAL)
    self._metrics_logger = metrics_module.MetricsLogger(config=self._config)
    self._throttler = inflight_throttler.InflightThrottler(config=self._config, metrics_logger=self._metrics_logger)
    self._profiler = profiler_module.MicroStepProfiler(self._config)
    self._raiden_sync: Any = None
    self._raiden_patch_capacity_fn = raiden_patch_capacity_fn
    self._last_staged_step: Optional[int] = None
    self._last_staged_delta_key: tuple[int, int | None] | None = None
    self._staged_metadata: Any = None
    # Stays None unless the rollout worker calls `set_target_metadata` (or the
    # deprecated `set_target_state`); the converter reads it
    # on every sync and treats None as "no target", i.e. target-free conversion.
    self._target_state: Any = None
    self._rollout_mesh_shapes: dict[str, tuple[int, ...]] | None = None
    self._rollout_replicate_max_bytes: int = weight_converter.DEFAULT_ALIGN_REPLICATE_MAX_BYTES
    self._use_weight_converter = bool(self._config.use_weight_converter)
    self._rollout_backend = self._config.rollout_backend
    self._weight_sync_manifest_check = bool(self._config.weight_sync_manifest_check)
    self._manifest_check_skipped_logged = False
    rollout_tp = resolve_rollout_tp(self._config)
    kv_tp = self._config.kv_tp_size or rollout_tp
    moe_tp = self._config.moe_mlp_tp_size or rollout_tp
    prefuse_moe = resolve_prefuse_moe_weights(self._config)
    if self._use_weight_converter:
      self._weight_converter = weight_converter.WeightConverter(
          config=self._config,
          tp=rollout_tp,
          kv_tp_size=kv_tp,
          moe_mlp_tp_size=moe_tp,
          prefuse_moe_weights=prefuse_moe,
          rollout_backend=self._rollout_backend,
          debug=self._config.weight_sync_debug,
      )
    else:
      self._weight_converter = None

    # Settle optimizer moments up front so step-0 eval, weight sync, or deferred `compile(None)`
    # sees the final sharding and pinned-host offload layout.
    if self._optimizer_offload_enabled():
      self._settle_state()

  def _build_model(self, wrap_with_tunix_adapter: bool, tokenizer_pad_id: int | None) -> Any:
    """Returns the model to train, adopting a mesh when this engine was given none."""
    # `from_pretrained` restores through the Orbax v0 API, which takes the v0 options.
    mp_options = self._checkpoint_multiprocessing_options
    mp_options = None if mp_options is None else mp_options.v0()
    # Built under the logical axis rules, which some layers check at `__init__` (Tokamax ring
    # attention validates its sequence sharding there), and with any caller's `jax.set_mesh`
    # cleared: under a set mesh, `nnx.eval_shape` in `create_nnx_abstract_model` re-derives each
    # variable's sharding from its logical names and raises on names the rules leave unmapped.
    # `from_pretrained` enters the mesh itself where it needs one.
    with jax.set_mesh(None), logical_axis_rules(self._config.logical_axis_rules):
      model_or_model_mesh_pair = model_creation_utils.from_pretrained(
          config=self._config,
          mesh=self._mesh,
          model_mode=common_types.MODEL_MODE_TRAIN,
          rng_key=self._init_rng,
          wrap_with_tunix_adapter=wrap_with_tunix_adapter,
          tokenizer_pad_id=tokenizer_pad_id,
          multiprocessing_options=mp_options,
      )
    # `from_pretrained` returns `(model, mesh)` only when it had to derive the mesh itself. Adopt the
    # derived one so `self._model` is always a module and `compile()` can still build shardings.
    if self._mesh is not None:
      return model_or_model_mesh_pair
    model, self._mesh = model_or_model_mesh_pair
    return model

  def _build_optimizer(self, tx: Any) -> Any:
    """Returns the `nnx.Optimizer` for `self._model`.

    A subclass that cannot allocate moments overrides this, and may install `self._state` and
    rebind `self._model` on the way: `__init__` does not touch either again.
    """
    if m3_offload.is_selective_host_offload_enabled(self._config):
      return m3_offload.make_optimizer(self._model, tx, self._config, wrt=nnx.Param, dense_host_grads=True)
    return nnx.Optimizer(self._model, tx, wrt=nnx.Param)

  def _checkpoint_dir(self) -> str:
    """Returns the directory this engine checkpoints through; an empty string disables Orbax entirely."""
    return self._config.checkpoint_dir if self._config.enable_checkpointing else ""

  @property
  def total_micro_steps(self) -> int:
    """Returns how many micro steps this run has folded in over its whole lifetime."""
    return self._total_micro_steps

  def _reset_compiled_state(self, *, reset_model: bool) -> None:
    """Clears compiled executables, signatures, and cached pure state after a model/optimizer/state replacement."""
    self._compiled = False
    self._compiled_fwd_bwd = None
    self._compiled_accumulate = None
    self._compiled_update = None
    self._compiled_signature = None
    self._compiled_eval = None
    self._compiled_eval_signature = None
    self._optimizer_device_shardings = None
    self._selective_grad_shardings = None
    self._selective_state_shardings = None
    self._compiled_fwd_only = None
    self._compiled_fwd_only_signature = None
    if reset_model:
      self._model_graphdef = None
      self._freeze_mask = None
      self._uncast_grad_mask = None
      self._cast_uncast_grads = None
    self._state_graphdef = None
    self._invalidate_pure_state()
    self.reset_accumulation()

  @property
  def model(self) -> Any:
    """Returns the NNX model instance."""
    return self._model

  @model.setter
  def model(self, new_model: Any) -> None:
    """Sets the NNX model instance."""
    if not isinstance(new_model, nnx.Module):
      raise TypeError(f"MaxTextTrainingEngine.model must be an nnx.Module, got {type(new_model).__name__}")
    self._model = new_model
    self._state = None
    self._reset_compiled_state(reset_model=True)

  @property
  def optimizer(self) -> Any:
    """Returns the NNX optimizer instance."""
    return self._optimizer

  @optimizer.setter
  def optimizer(self, new_optimizer: Any) -> None:
    """Sets the NNX optimizer instance."""
    if not isinstance(new_optimizer, nnx.Optimizer):
      raise TypeError(f"MaxTextTrainingEngine.optimizer must be an nnx.Optimizer, got {type(new_optimizer).__name__}")
    self._optimizer = new_optimizer
    self._state = None
    self._reset_compiled_state(reset_model=False)

  @property
  def train_step(self) -> int:
    """Returns the current step integer."""
    return self._train_step

  @train_step.setter
  def train_step(self, step: int) -> None:
    """Sets the current step integer."""
    self._train_step = step

  @property
  def state(self) -> train_state_nnx.TrainStateNNX:
    """Returns the current `TrainStateNNX`, creating it on first access."""
    if self._state is None:
      self._state = train_state_nnx.TrainStateNNX(self._model, self._optimizer)
    return self._state

  @state.setter
  def state(self, new_state: Any) -> None:
    """Sets the current `TrainStateNNX`."""
    if (
        not isinstance(new_state, train_state_nnx.TrainStateNNX)
        or not isinstance(new_state.model, nnx.Module)
        or not isinstance(new_state.optimizer, nnx.Optimizer)
    ):
      raise TypeError(
          "MaxTextTrainingEngine.state must be a TrainStateNNX wrapping an nnx.Module and nnx.Optimizer, "
          f"got {type(new_state).__name__}"
      )
    self._state = new_state
    self._model = new_state.model
    self._optimizer = new_state.optimizer
    self._reset_compiled_state(reset_model=True)

  @property
  def micro_step_count(self) -> int:
    """Returns the current micro-batch count in gradient accumulation."""
    return self._micro_step_count

  @property
  def has_accumulated_grads(self) -> bool:
    """Returns True if accumulated gradients are present."""
    return self._accumulated_grads is not None

  def reset_accumulation(self) -> None:
    """Discards any gradients and metrics accumulated within the current training step."""
    self._cached_losses.clear()
    self._accumulated_grads = None
    self._accumulated_denominator = None
    self._micro_step_count = 0

  def with_loss_fn(self, customized_fn: Callable[..., Any], has_aux: bool = False) -> "MaxTextTrainingEngine":
    """Overrides the default autoregressive loss function with a custom RL loss.

    Args:
      customized_fn: Custom loss callable matching the MaxText loss signature.
      has_aux: Whether `customized_fn` returns auxiliary output alongside the loss, i.e.
        the `(loss, aux)` tuple form. When False, an aux returned that way is not recorded
        as metrics -- though it is still read when the primary loss must be derived from
        its `xent_sum`/`total_weights`. Structured returns (`LossOutput`, `WeightedMetric`)
        carry their aux intrinsically rather than alongside, so they are unaffected.

    Returns:
      self, for chaining.
    """
    self._loss_fn = customized_fn
    self._has_aux = has_aux
    self._compiled = False
    self._compiled_eval = None
    self._compiled_eval_signature = None
    return self

  def with_fwd_only_fn(self, fn: Callable[..., Any]) -> "MaxTextTrainingEngine":
    """Sets the read-only callback `fwd_only` runs; the forward-only counterpart of `with_loss_fn`.

    Invalidates any cached forward-only JIT executable.

    Args:
      fn: Called as `fn(model, payload)` under `jax.jit`, where `model` is a
        read-only copy of the trainer model (`nnx.merge(..., copy=True)` and
        `mdl.eval()`; note `TunixMaxTextAdapter` does not forward
        `config.enable_dropout`, so `Transformer`'s default `enable_dropout=True`
        overrides `mdl.eval()` and dropout stays active iff `dropout_rate > 0`)
        and `payload` is the sharded input payload. Must return a pytree of arrays.

    Returns:
      self, for chaining.
    """

    def fwd_only(
        graphdef: Any,
        params: Any,
        rest: Any,
        payload: datatypes.TrainerPayload,
    ) -> Any:
      mdl = nnx.merge(graphdef, params, rest, copy=True)
      mdl.eval()
      return fn(mdl, payload)

    self._fwd_only_fn = fwd_only
    self._compiled_fwd_only = None
    self._compiled_fwd_only_signature = None
    return self

  def with_gen_model_input_fn(self, gen_model_input_fn: Callable[[Any], dict[str, Any]]) -> "MaxTextTrainingEngine":
    """Sets the last-mile adapter mapping a payload to the loss fn's kwargs.

    Setting one also selects how the loss is invoked. With an adapter, the loss is called
    as `loss_fn(model, **gen_model_input_fn(payload))` -- Tunix's convention, and what this
    adapter's return value has always been documented to be. Without one, it is called
    MaxText's way, `loss_fn(model, config, data, dropout_rng, params, is_train=True)`,
    which is what `maxtext_train.loss_fn` expects.

    Args:
      gen_model_input_fn: Maps a payload to a dict of loss-fn keyword arguments.

    Returns:
      self, for chaining.
    """
    self._gen_model_input_fn = gen_model_input_fn
    # The adapter decides which batch entries are traced and which are baked into the
    # executable, so a compiled kernel built against the previous one is stale.
    self._compiled = False
    self._compiled_eval = None
    self._compiled_eval_signature = None
    return self

  @contextlib.contextmanager
  def _sharding_ctx(self):
    """Activates the mesh and logical axis rules the MaxText layers are written against.

    The rules live in a context variable, so a kernel traced outside this context sees an
    empty rule set, every `maybe_shard_with_logical` becomes a no-op and XLA guesses the
    partitioning -- badly: 1012 ms against 581 ms for the same fwd/bwd on llama3.1-8b/fsdp=8.
    `train.py` wraps its own `jax.jit` the same way. Entered around the call since jit is lazy
    and the rules must be live when tracing happens. Note a batch that data x fsdp cannot divide
    gives NaN gradients once the constraints are real.
    """
    with jax.set_mesh(self._mesh), logical_axis_rules(self._config.logical_axis_rules):
      yield

  def _invalidate_pure_state(self) -> None:
    """Forgets the cached pure state, so the next step re-reads it from the NNX objects.

    For the three ways the live NNX variables get replaced behind the engine's back: the
    `model`/`optimizer`/`state` setters, and a checkpoint restore.
    """
    self._params_pure = None
    self._rest_pure = None
    self._state_pure = None

  @staticmethod
  def _with_model_state(state_pure: Any, model_pure: Any) -> Any:
    """Returns `state_pure` with its model subtree replaced by `model_pure`.

    Through `raw_mapping` rather than `{**state_pure}`: `nnx.State` wraps children in a
    `State` on `__getitem__`, and rebuilding from those views gives an equal-valued but
    deeper pytree that `jax.jit` rejects as an `in_shardings` prefix mismatch.
    """
    return nnx.State({**state_pure.raw_mapping, _MODEL_STATE_KEY: model_pure.raw_mapping})

  @staticmethod
  def _with_optimizer_state(state_pure: Any, optimizer_pure: Any) -> Any:
    """Returns `state_pure` with its optimizer subtree replaced by `optimizer_pure`.

    Through `raw_mapping`, for the same reason as `_with_model_state`.
    """
    return nnx.State({**state_pure.raw_mapping, _OPTIMIZER_STATE_KEY: optimizer_pure.raw_mapping})

  def _refresh_pure_state(self) -> None:
    """Re-reads the model and train state as pure `nnx.State`, and caches both.

    Splits once per compile instead of walking the NNX module graph on every step; `fwd_bwd`
    and `update` still `nnx.update` the live objects so `self.model` and `self.state` stay
    current.
    """
    state = self.state
    nnx.pop(state.model, nnx.Intermediate)
    self._state_graphdef, self._state_pure = nnx.split(state)
    self._model_graphdef, self._params_pure, self._rest_pure = nnx.split(state.model, nnx.Param, ...)

  def _read_model_pure(self, model: Any) -> tuple[Any, Any]:
    """Returns the model's `(params, rest)` pure state, from the cache when it is live."""
    if self._params_pure is not None:
      return self._params_pure, self._rest_pure
    nnx.pop(model, nnx.Intermediate)
    self._model_graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    return params, rest

  def _read_state_pure(self) -> Any:
    """Returns the train state's pure form, from the cache when it is live."""
    if self._state_pure is not None:
      return self._state_pure
    state = self.state
    nnx.pop(state.model, nnx.Intermediate)
    self._state_graphdef, state_pure = nnx.split(state)
    return state_pure

  def _publish_model_rest(self, new_rest: Any) -> None:
    """Folds a fwd/bwd's updated non-parameter state into the cached train state.

    Required so `update()` sees the current micro-batch's RNG counters and batch statistics.
    """
    self._rest_pure = new_rest
    self._state_pure = self._with_model_state(self._state_pure, nnx.merge_state(self._params_pure, new_rest))

  def _publish_state(self, new_state_pure: Any) -> None:
    """Adopts the update kernel's output as the cached state, re-deriving `(params, rest)`."""
    self._params_pure, self._rest_pure = nnx.split_state(new_state_pure[_MODEL_STATE_KEY], nnx.Param, ...)
    self._state_pure = new_state_pure

  def _note_zero1_declined(self, reason: str) -> None:
    """Logs once per engine instance when Zero-1 is enabled in config but declined."""
    if self._config.shard_optimizer_over_data and not self._zero1_warned:
      self._zero1_warned = True
      logging.warning(_ZERO1_DECLINED_WARNING, reason)

  def _zero1_shardings_for(self, params_pure: Any, params_shardings: Any) -> Any:
    """Returns the Zero-1 sharding tree for the parameters, or None to keep them replicated."""
    declined = _zero1_active(self._config, self._mesh)
    if declined is not None:
      self._note_zero1_declined(declined)
      return None

    def target(leaf, base):
      if getattr(base, "memory_kind", None) == _HOST_MEMORY_KIND:
        return base
      sharded = _zero1_sharding(self._mesh, leaf, base)
      return base if sharded is None else sharded

    return jax.tree.map(target, params_pure, params_shardings)

  def _place_leaf(self, leaf: Any, target: jax.sharding.Sharding) -> Any:
    """Returns one train-state leaf committed to `target`.

    `Format(None, target)` selects the target memory kind's default layout so arrays that already
    carry a concrete device layout (such as tiled HBM buffers moving to linear pinned host memory)
    are re-laid out cleanly instead of retaining an incompatible source layout. When both memory
    kind and PartitionSpec change (e.g. Zero-1 promotion or demotion on `compile`), reshard in the
    source memory kind first (avoiding transient replicated HBM spikes on promotion and avoiding
    combined host-DMA dynamic-slices that require 128-lane chunk alignment on TPU), then switch
    memory kind with the final spec.
    """
    src = getattr(leaf, "sharding", None)
    if (
        isinstance(src, jax.sharding.NamedSharding)
        and isinstance(target, jax.sharding.NamedSharding)
        and src.mesh == target.mesh
        and src.memory_kind is not None
        and src.memory_kind != target.memory_kind
        and src.spec != target.spec
    ):
      leaf = jax.device_put(leaf, Format(None, target.with_memory_kind(src.memory_kind)))
    return jax.device_put(leaf, Format(None, target))

  def _optimizer_offload_enabled(self) -> bool:
    """Returns whether the optimizer state is kept in pinned host memory between updates."""
    return bool(self._config.optimizer_memory_host_offload)

  def _settle_state(self) -> None:
    """Places every train-state leaf onto its target mesh, Zero-1, and host-offload sharding in one pass.

    `nnx.Optimizer` builds optax's `count` and its own `step` with `jnp.zeros` under no mesh, and
    allocates parameter-shaped moments replicated across the data axis in device memory. Settling
    the state up front commits scalar bookkeeping leaves to the mesh, shards moments over `data`
    when Zero-1 is active, and partitions optimizer leaves across `device` (up to
    `optimizer_device_resident_gib` per device) and `pinned_host` memory when
    `optimizer_memory_host_offload` is enabled. Idempotent: leaves already on their target
    sharding are left alone.
    """
    state_pure = self._read_state_pure()
    zero1 = _zero1_active(self._config, self._mesh) is None
    offload = self._optimizer_offload_enabled()
    selective_offload = m3_offload.is_selective_host_offload_enabled(self._config)
    if selective_offload and float(self._config.optimizer_device_resident_gib) > 0.0:
      raise ValueError("optimizer_device_resident_gib > 0 is not supported with selective_host_offload=True.")
    selected_paths = m3_offload.selected_host_param_paths(self._model) if selective_offload else frozenset()
    all_param_paths = m3_offload.collect_param_paths(self._model) if selected_paths else frozenset()
    moved = False

    def target_base_sharding(path: tuple[Any, ...], leaf: Any, *, is_optimizer: bool) -> Any:
      if not hasattr(leaf, "shape") or not hasattr(leaf, "dtype"):
        return None
      base = self._mesh_sharding(leaf)
      skip_zero1_host = (
          is_optimizer
          and bool(selected_paths)
          and m3_offload.is_selective_host_opt_path(path, selected_paths, all_param_paths)
      )
      return (
          (_zero1_sharding(self._mesh, leaf, base) or base) if (is_optimizer and zero1 and not skip_zero1_host) else base
      )

    def place(path: tuple[Any, ...], leaf: Any, *, is_optimizer: bool, keep_on_device: bool = False) -> Any:
      nonlocal moved
      # `device_put` would turn a Python scalar in the state into a device array.
      target = target_base_sharding(path, leaf, is_optimizer=is_optimizer)
      if target is None:
        return leaf
      if is_optimizer and offload and not selective_offload:
        desired_kind = _DEVICE_MEMORY_KIND if keep_on_device else _HOST_MEMORY_KIND
        if target.memory_kind != desired_kind:
          target = target.with_memory_kind(desired_kind)
      if getattr(leaf, "sharding", None) == target:
        return leaf
      moved = True
      return self._place_leaf(leaf, target)

    resident = None
    if offload and not selective_offload and _OPTIMIZER_STATE_KEY in state_pure:
      opt_subtree = state_pure.raw_mapping[_OPTIMIZER_STATE_KEY]
      # Preserve leaf parity with `opt_subtree` for non-array Python scalars (where `None` would
      # become a 0-leaf PyTree node and break `jax.tree.map` inside `device_resident_optimizer_mask`).
      opt_base_shardings = jax.tree_util.tree_map_with_path(
          lambda path, leaf: target_base_sharding(path, leaf, is_optimizer=True) or False,
          opt_subtree,
      )
      resident = self._optimizer_resident_mask(opt_subtree, opt_base_shardings)
    placed = nnx.State(
        {
            key: (
                jax.tree_util.tree_map_with_path(
                    lambda path, leaf, keep: place(path, leaf, is_optimizer=True, keep_on_device=keep),
                    subtree,
                    resident,
                )
                if key == _OPTIMIZER_STATE_KEY and resident is not None
                else jax.tree_util.tree_map_with_path(
                    functools.partial(place, is_optimizer=key == _OPTIMIZER_STATE_KEY), subtree
                )
            )
            for key, subtree in state_pure.raw_mapping.items()
        }
    )

    if not moved:
      return
    with self._sharding_ctx():
      nnx.update(self.state, placed)
    self._invalidate_pure_state()

  def _optimizer_resident_mask(self, optimizer_pure: Any, optimizer_shardings: Any) -> Any:
    """Returns a boolean mask of optimizer leaves kept in device memory, or None when all are offloaded.

    Uses `train_state_nnx.device_resident_optimizer_mask` to select the largest non-scalar optimizer
    leaves (by per-device shard size under `optimizer_shardings`) up to `optimizer_device_resident_gib`.
    """
    gib = float(self._config.optimizer_device_resident_gib)
    if gib == 0.0:
      return None
    mask, chosen, resident_bytes, offloaded_bytes = train_state_nnx.device_resident_optimizer_mask(
        optimizer_pure,
        optimizer_shardings,
        device_resident_gib=gib,
    )
    names = tuple(path for path, _ in chosen)
    if names != self._opt_resident_logged:
      self._opt_resident_logged = names
      gib_bytes = 1 << 30
      if not chosen:
        if offloaded_bytes > 0:
          logging.warning(
              "optimizer_device_resident_gib=%.6f GiB is smaller than every optimizer leaf; every leaf stays in"
              " pinned host memory (%.3f GiB per device offloaded).",
              gib,
              offloaded_bytes / gib_bytes,
          )
        else:
          logging.info(
              "OPT-RESIDENT: optimizer state has no non-scalar leaves; scalar state stays in pinned host memory."
          )
      else:
        logging.info(
            "OPT-RESIDENT on: %d optimizer leaves (%.3f GiB per device, budget %.3f GiB; %.3f GiB offloaded) "
            "stay in device memory between updates: %s",
            len(chosen),
            resident_bytes / gib_bytes,
            gib,
            offloaded_bytes / gib_bytes,
            ", ".join(f"{path} {size / gib_bytes:.4f}" for path, size in chosen),
        )
    return mask if chosen else None

  def _reshard_model_params(self, state_pure: Any, params_shardings: Any) -> Any:
    """Returns `state_pure` with its `nnx.Param` leaves moved onto `params_shardings`.

    Used twice inside `_update_kernel`, in opposite directions: down to the Zero-1 layout
    the optimizer state lives on, then back up to the replicated one the forward pass and
    the kernel's `out_shardings` expect. Only parameters move -- the optimizer state is
    already where it belongs, and the rngs and batch statistics alongside it have no
    Zero-1 layout to speak of.
    """
    params_pure, rest_pure = nnx.split_state(state_pure[_MODEL_STATE_KEY], nnx.Param, ...)
    params_pure = jax.tree.map(jax.sharding.reshard, params_pure, params_shardings)
    return self._with_model_state(state_pure, nnx.merge_state(params_pure, rest_pure))

  def _to_grad_dtype(self, x: Any, leaf_sharding: Any = None) -> Any:
    """Returns one gradient leaf, or its `jax.ShapeDtypeStruct`, in `grad_dtype`."""
    if not hasattr(x, "dtype") or not jnp.issubdtype(x.dtype, jnp.floating):
      return x
    target = jnp.dtype(self._config.grad_dtype)
    if x.dtype == target:
      return x
    if isinstance(x, jax.ShapeDtypeStruct):
      return x.update(dtype=target)
    if m3_offload.is_selective_host_offload_enabled(self._config):
      return m3_offload.cast_grad_leaf(x, target, sharding=leaf_sharding)
    return x.astype(target)

  def _freeze_mask_for(self, tree: Any) -> Any:
    """Returns which leaves of `tree` `trainable_parameters_mask` freezes, or None if it freezes none."""
    if self._freeze_mask is None and self._freeze_mask_fn is not None:
      self._freeze_mask = self._freeze_mask_fn(tree)
    return self._freeze_mask

  def _stop_frozen_gradients(self, params: Any) -> Any:
    """Returns `params` with `jax.lax.stop_gradient` on every leaf `trainable_parameters_mask` freezes.

    Takes effect only inside the function being differentiated: `_fwd_bwd_kernel`'s `diff_wrapper`
    calls it on the parameters it differentiates. See the comment there for why it changes no number.
    The leaves stay in the gradient tree, as zeros, so every kernel's signature, the accumulator's
    layout and the checkpoint format are unchanged.
    """
    freeze_mask = self._freeze_mask_for(params)
    if freeze_mask is None:
      return params
    return jax.tree.map(lambda x, frozen: jax.lax.stop_gradient(x) if frozen else x, params, freeze_mask)

  def _fwd_bwd_kernel(self, params, rest, batch):
    """Executes a single forward and backward pass.

    Args:
      params: Pure `nnx.Param` state to differentiate against.
      rest: The model's remaining (non-parameter) pure state.
      batch: Loss-function inputs for this micro-batch.

    Returns:
      `(primary_loss, aux_metrics, new_rest, grads, denominator)`: this micro-batch's gradients,
      not yet normalized, in `grad_dtype` except the leaves in `_uncast_grad_mask`, which keep the
      parameters' dtype, and exactly zero for the parameters `trainable_parameters_mask` freezes;
      and the loss denominator to normalize them by.
    """
    loss_callable = self._loss_fn if self._loss_fn is not None else maxtext_train.loss_fn

    def diff_wrapper(p, r, b):
      # Stop gradients on frozen parameters before tracing the backward pass so XLA omits
      # their weight-gradient ops and returns exact zeros; `_update_kernel` then computes
      # `grad_norm`, clipping, and optimizer updates over trainable parameters alone.
      p = self._stop_frozen_gradients(p)
      mdl = nnx.merge(self._model_graphdef, p, r, copy=True)
      if self._gen_model_input_fn is not None:
        # A gen_model_input_fn maps a payload to the loss fn's *keyword arguments* -- see
        # `with_gen_model_input_fn` -- so its output is unpacked rather than passed as the
        # positional `data`. This is how Tunix invokes losses
        # (`loss_fn(model, **gen_model_input_fn(payload))`), which lets a Tunix loss such
        # as `algo_core.grpo_loss_fn` be used with no adapter.
        if not isinstance(b, dict):
          raise TypeError(
              "gen_model_input_fn must return a dict of loss-fn keyword arguments, got " f"{type(b).__name__}."
          )
        out = loss_callable(mdl, **b)
      else:
        # No adapter set: the loss is a MaxText one, called MaxText's way.
        out = loss_callable(mdl, self._config, b, None, None, is_train=True)
      # Strip ephemeral `sow` intermediates so custom losses never widen `new_r` relative to `rest`.
      nnx.pop(mdl, nnx.Intermediate)
      _, _, new_r = nnx.split(mdl, nnx.Param, ...)

      loss_out = _normalize_loss_output(out, self._has_aux)
      return loss_out.primary_loss.unreduced_sum, (loss_out, new_r)

    if self._reduced_params_shardings is not None:
      # Tag the differentiated parameters `reduced` over the data axis, so their cotangents
      # come out `unreduced` and their accumulation stays replica-local -- the
      # cross-replica all-reduce then runs once, in `_update_kernel`. Deliberately outside
      # `diff_wrapper`: autodiff transposes a reshard, so the same call one line further in
      # would put an all-reduce back into every micro-batch.
      params = jax.tree.map(jax.sharding.reshard, params, self._reduced_params_shardings)

    # Every non-raising branch of `diff_wrapper` builds a LossOutput, so `loss_out` is always
    # one. The value returned by `value_and_grad` is the unreduced sum that was
    # differentiated, which `loss_out.primary_loss` already carries, so it is discarded here.
    selective_offload = m3_offload.is_selective_host_offload_enabled(self._config)
    if selective_offload:
      if isinstance(batch, dict):
        engine_input_tokens = batch.get("inputs")
        if engine_input_tokens is None and self._gen_model_input_fn is not None:
          engine_input_tokens = batch.get("input_tokens")
        engine_segment_ids = batch.get("inputs_segmentation")
        if engine_segment_ids is None and self._gen_model_input_fn is not None:
          engine_segment_ids = batch.get("segment_ids")
      else:
        engine_input_tokens = None
        engine_segment_ids = None
      (_, (loss_out, new_rest)), micro_grads = m3_offload.engine_value_and_grad(
          diff_wrapper,
          self._model_graphdef,
          params,
          rest,
          batch,
          input_tokens=engine_input_tokens,
          segment_ids=engine_segment_ids,
          param_shardings=self._selective_grad_shardings,
          freeze_mask=self._freeze_mask_for(params),
      )
    else:
      grad_func = jax.value_and_grad(diff_wrapper, argnums=0, has_aux=True)
      (_, (loss_out, new_rest)), micro_grads = grad_func(params, rest, batch)

    # Summed in `grad_dtype` by `_accumulate_kernel`. A float32 `grad_dtype` holds a float32
    # accumulator tree across kernel calls, and a second one while `fwd_bwd` runs, since these
    # gradients are returned in that dtype.
    if self._uncast_grad_mask is None:
      if selective_offload and self._selective_grad_shardings is not None:
        micro_grads = jax.tree.map(self._to_grad_dtype, micro_grads, self._selective_grad_shardings)
      else:
        micro_grads = jax.tree.map(self._to_grad_dtype, micro_grads)
    else:
      # Leaves whose gradients are summed across devices by an all-reduce alone are cast as they
      # join the running sum instead: `_start_running_sum` for the first micro-batch of an update,
      # `_accumulate_kernel` for the others. See `_all_reduced_grad_mask`.
      if selective_offload and self._selective_grad_shardings is not None:
        micro_grads = jax.tree.map(
            lambda g, uncast, sh: g if uncast else self._to_grad_dtype(g, sh),
            micro_grads,
            self._uncast_grad_mask,
            self._selective_grad_shardings,
        )
      else:
        micro_grads = jax.tree.map(
            lambda g, uncast: g if uncast else self._to_grad_dtype(g), micro_grads, self._uncast_grad_mask
        )

    # Accumulated UNREDUCED, with no `1/denominator` applied: `_update_kernel` divides once
    # by the total, so the optimizer sees `sum(grads)/sum(denom)` rather than a mean of
    # per-micro-batch means, which overweights short micro-batches. Same as
    # `gradient_accumulation.py` in the pre-train path.
    denominator = loss_out.primary_loss.denominator.astype(jnp.float32)
    return loss_out.primary_loss, loss_out.aux_metrics, new_rest, micro_grads, denominator

  @staticmethod
  def _accumulate_kernel(acc_grads, acc_denom, grads, denominator, grad_shardings=None):
    """Adds one micro-batch's gradients and loss denominator to the running sums.

    Each micro-batch runs the same forward/backward program without receiving the running sum.
    Keeping accumulation separate avoids XLA folding the addition into large backward ops such as
    the token embedding's gradient scatter-add, which would gather an unsharded copy of that leaf
    and raise peak memory. Every leaf is summed here by an elementwise addition in `grad_dtype`,
    after casting any leaf `_fwd_bwd_kernel` returned in the parameters' dtype
    (`_uncast_grad_mask`).

    Because `_fwd_bwd_kernel` returns each micro-batch's gradients as its own tree, one extra
    gradient tree in `grad_dtype` is live alongside the running sum between `fwd_bwd` and
    `accumulate`.

    Args:
      acc_grads: Gradients summed over the earlier micro-batches of this update.
      acc_denom: Loss denominators summed alongside `acc_grads`.
      grads: This micro-batch's gradients, as `_fwd_bwd_kernel` returns them.
      denominator: This micro-batch's loss denominator.

    Returns:
      `(acc_grads + grads, acc_denom + denominator)`.
    """
    if m3_offload.has_host_leaves(acc_grads) or m3_offload.has_host_leaves(grads):
      if grad_shardings is not None:
        return (
            jax.tree.map(m3_offload.accumulate_grad_leaves, acc_grads, grads, grad_shardings),
            acc_denom + denominator,
        )
      return jax.tree.map(m3_offload.accumulate_grad_leaves, acc_grads, grads), acc_denom + denominator
    return jax.tree.map(lambda acc, g: acc + g.astype(acc.dtype), acc_grads, grads), acc_denom + denominator

  def _update_kernel(
      self, state_pure, accumulated_grads, accumulated_denominator, mean_loss, optimizer_device_shardings=None
  ):
    """Applies accumulated gradients to update the NNX model state.

    A step whose gradient norm is not finite (`skip_step_on_nan`) leaves the state unchanged.

    Args:
      state_pure: The train state's pure form.
      accumulated_grads: Gradients summed over this step's micro-batches, not yet normalized.
      accumulated_denominator: The summed loss denominators to normalize them by.
      mean_loss: Mean micro-batch loss, read only under `skip_step_on_spikes`.
      optimizer_device_shardings: Device shardings to move a pinned-host optimizer state onto
        under `optimizer_memory_host_offload`, or None when offload is disabled.

    Returns:
      `(new_state_pure, grad_norm, is_skipped)`. `grad_norm` doubles as the throttler's
      handle on this update; see the `add_computation` call in `update()`. `is_skipped` is None
      when no skip rule is on.
    """
    is_skipped_val = (
        jnp.array(0.0, dtype=jnp.float32) if self._config.skip_step_on_nan or self._config.skip_step_on_spikes else None
    )
    if optimizer_device_shardings is not None:
      # Move optimizer state onto device shardings before the update so optimizer arithmetic
      # runs on device arrays (`jax.device_put` is a no-op for leaves already on device);
      # `out_shardings` returns offloaded leaves to pinned host while resident leaves stay on device.
      state_pure = self._with_optimizer_state(
          state_pure,
          jax.device_put(state_pure[_OPTIMIZER_STATE_KEY], optimizer_device_shardings),
      )
    # Where the gradients have to land before the optimizer can use them. Under Zero-1
    # that is the sharded layout the moments live on; otherwise the plain parameter one.
    grad_target = self._zero1_params_shardings
    if grad_target is None:
      grad_target = self._plain_grad_shardings
    if grad_target is not None:
      # Resharding away from `unreduced` -- a per-replica partial sum over this step's
      # micro-batches -- emits the single cross-replica reduction before division,
      # norm, clipping, and the optimizer run. When deferral is off and Zero-1 is on,
      # this slices onto the optimizer's layout locally.
      accumulated_grads = jax.tree.map(jax.sharding.reshard, accumulated_grads, grad_target)
    if self._zero1_params_shardings is not None:
      # Meet the gradients and the moments on the sharded layout. Free -- slicing a
      # replicated array is local -- and it is what makes the optimizer's arithmetic,
      # and the memory traffic under it, run on 1/N of every parameter.
      state_pure = self._reshard_model_params(state_pure, self._zero1_params_shardings)
    # A zero total denominator means every micro-batch was empty; yield zeros rather than a NaN.
    has_weights = accumulated_denominator > 0
    safe_denominator = jnp.where(has_weights, accumulated_denominator, 1.0)

    def normalize(g):
      # Divide in at least float32, then cast back: bf16 holds integers exactly only up to 256,
      # so a bf16 denominator would round the token count. Elementwise, so under `jax.jit` the
      # casts fuse and no float32 copy of the tree is kept.
      wide = jnp.promote_types(g.dtype, jnp.float32)
      return jnp.where(has_weights, (g.astype(wide) / safe_denominator).astype(g.dtype), jnp.zeros_like(g))

    selective_offload = m3_offload.is_selective_host_offload_enabled(self._config)
    active_grad_sh = (
        self._zero1_params_shardings if self._zero1_params_shardings is not None else self._selective_grad_shardings
    )
    if selective_offload:
      inv_denom = jnp.where(has_weights, 1.0 / safe_denominator, jnp.float32(0.0))
      if active_grad_sh is not None:
        grads = jax.tree.map(
            lambda g, sh: m3_offload.scale_grad_leaf(g, inv_denom, sharding=sh), accumulated_grads, active_grad_sh
        )
      else:
        grads = jax.tree.map(lambda g: m3_offload.scale_grad_leaf(g, inv_denom), accumulated_grads)
    else:
      grads = jax.tree.map(normalize, accumulated_grads)
    # Compute global grad_norm in float32 before clipping so a sum of squares over bf16
    # does not overflow. Frozen parameters already have exact zero gradients from
    # `_stop_frozen_gradients` in `_fwd_bwd_kernel`, so they do not contribute to `grad_norm`.
    if selective_offload:
      grad_norm = m3_offload.l2norm_pytree(grads, shardings=active_grad_sh)
    else:
      grad_norm = max_utils.l2norm_pytree(jax.tree.map(lambda g: g.astype(jnp.float32), grads))
    if self._config.skip_step_on_nan:
      should_skip = jnp.logical_not(jnp.isfinite(grad_norm))
      # Zeroed, so a non-finite gradient cannot reach the optimizer's arithmetic either.
      if selective_offload:
        grads = m3_offload.zero_tree_if(should_skip, grads, shardings=active_grad_sh)
      else:
        grads = jax.tree.map(lambda g: jnp.where(should_skip, jnp.zeros_like(g), g), grads)

    if self._config.gradient_clipping_threshold > 0:
      if selective_offload:
        grads = m3_offload.clip_grads_by_global_norm(
            grads, self._config.gradient_clipping_threshold, shardings=active_grad_sh
        )
      else:
        grads = maxtext_utils.apply_gradient_clipping(grads, None, self._config.gradient_clipping_threshold)
    local_state = nnx.merge(self._state_graphdef, state_pure, copy=True)
    sr_seed = self._config.init_weights_seed if self._config.param_update_stochastic_rounding else None
    if selective_offload and sr_seed is not None:
      raise ValueError("selective_host_offload=True is not supported with param_update_stochastic_rounding=True.")
    with m3_offload.active_param_shardings(active_grad_sh if selective_offload else None):
      if self._config.skip_step_on_spikes:
        local_state.apply_gradients(grads, loss=mean_loss, grad_norm=grad_norm, stochastic_rounding_seed=sr_seed)
      else:
        local_state.apply_gradients(grads, stochastic_rounding_seed=sr_seed)
    _, new_state_pure = nnx.split(local_state)
    if self._config.skip_step_on_spikes and _OPTIMIZER_STATE_KEY in new_state_pure:
      opt_state = nnx.to_pure_dict(new_state_pure[_OPTIMIZER_STATE_KEY])["opt_state"]
      if isinstance(opt_state, dict) and "is_skipped" in opt_state:
        is_skipped_val = opt_state["is_skipped"].astype(jnp.float32)
    if self._config.skip_step_on_nan:
      if selective_offload:
        new_state_pure = m3_offload.select_tree_if(
            should_skip, state_pure, new_state_pure, shardings=self._selective_state_shardings
        )
      else:
        new_state_pure = jax.tree.map(lambda new, old: jnp.where(should_skip, old, new), new_state_pure, state_pure)
      is_skipped_val = jnp.where(should_skip, 1.0, is_skipped_val)

    if self._zero1_params_shardings is not None:
      # The one all-gather Zero-1 costs: each replica updated its own slice of every
      # parameter, and the forward pass needs all of them. The moments stay behind,
      # sharded, which is the whole point.
      new_state_pure = self._reshard_model_params(new_state_pure, self._gathered_params_shardings)
    return new_state_pure, grad_norm, is_skipped_val

  def _eval_kernel(self, params, rest, batch):
    """Executes a single forward pass, returning the loss and its aux metrics.

    Returns:
      `(primary_loss, aux_metrics)` -- a `WeightedMetric` and a dict.
    """
    loss_callable = self._loss_fn if self._loss_fn is not None else maxtext_train.loss_fn
    mdl = nnx.merge(self._model_graphdef, params, rest, copy=True)
    if self._gen_model_input_fn is not None:
      if not isinstance(batch, dict):
        raise TypeError(
            "gen_model_input_fn must return a dict of loss-fn keyword arguments, got " f"{type(batch).__name__}."
        )
      out = loss_callable(mdl, **batch)
    else:
      out = loss_callable(mdl, self._config, batch, None, None, is_train=False)

    loss_out = _normalize_loss_output(out, self._has_aux)
    return loss_out.primary_loss, loss_out.aux_metrics

  def _needs_recompile(self, signature: Any, previous: Any) -> bool:
    """Returns whether the compiled kernel is stale for `signature`."""
    if previous is None:
      return True
    if previous[:2] != signature[:2]:
      return True
    try:
      return bool(previous[2] != signature[2])
    except (TypeError, ValueError) as exc:
      raise TypeError(
          "Static loss arguments could not be compared for equality "
          "(for example, a fresh container holding a JAX/NumPy array was returned as a static "
          "argument). Pass arrays as top-level batch entries so they are traced, or reuse the "
          "same config instance across steps."
      ) from exc

  def _prepare_batch(self, payload: Any) -> Any:
    """Maps a payload to the inputs the loss function is called with."""
    if self._gen_model_input_fn is not None:
      return self._gen_model_input_fn(_strip_metadata(payload))

    if dataclasses.is_dataclass(payload):
      return {
          k: getattr(payload, k)
          for k in payload.__dataclass_fields__
          if getattr(payload, k) is not None and k != "metadata"
      }
    return payload

  def _mesh_sharding(self, leaf: Any) -> jax.sharding.Sharding | None:
    """Returns `leaf`'s own sharding when it lives on this mesh, else a replicated one.

    Reading `.sharding` unconditionally mixes device sets inside one `jax.jit`: model
    parameters come from `from_pretrained` as NamedShardings spanning the whole mesh,
    while scalars the optimizer allocates eagerly (adamw's `count`) carry a
    SingleDeviceSharding on device 0. jit rejects that combination with "Received
    incompatible devices for jitted computation", naming two unrelated arrays and no
    cause. Normalizing the strays to a replicated NamedSharding puts every argument on the
    same device set, while leaving genuinely sharded parameters untouched.
    """
    if leaf is None:
      return None
    leaf_sharding = getattr(leaf, "sharding", None)
    if isinstance(leaf_sharding, jax.sharding.NamedSharding) and leaf_sharding.mesh == self._mesh:
      return leaf_sharding
    return jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec())

  def _batch_axis_size(self, axis_names: Any) -> int:
    """Product of mesh dims backing one PartitionSpec entry (None -> 1)."""
    if axis_names is None:
      return 1
    names = axis_names if isinstance(axis_names, tuple) else (axis_names,)
    size = 1
    for name in names:
      size *= self._mesh.shape[name]
    return size

  def _input_data_spec(self) -> tuple[Any, ...]:
    """Returns the PartitionSpec entries MaxText shards a `[batch, sequence]` input by.

    One call to `get_input_data_sharding`, which resolves
    `config.input_data_sharding_logical_axes` against the live mesh and rules. Read once
    per batch rather than per leaf: it is the same answer for all of them.
    """
    return tuple(sharding.get_input_data_sharding(self._config, self._mesh).spec)

  def _leaf_data_sharding(
      self,
      leaf: Any,
      data_spec: tuple[Any, ...],
      fwd_only: bool = False,
  ) -> jax.sharding.NamedSharding | None:
    """Returns where one input leaf goes, given the `[batch, sequence]` spec above.

    `data_spec` describes a rank-2 input, so it cannot be used as a pytree prefix for a
    `gen_model_input_fn` batch or `fwd_only` payload, whose leaves have mixed rank -- a rank-2
    spec applied to a rank-1 array is an error. Each leaf instead takes the leading entries its
    own rank can absorb, so the batch dimension stays sharded and everything below it is
    replicated.

    A leaf whose batch dim doesn't evenly divide the batch axis's mesh size replicates
    that dim instead of sharding it -- every device holds and computes on the same data
    with no cross-device split, which is correct (there's nothing to reduce back together
    afterwards) but wastes compute across the axis for that micro-batch. Because that is an
    N-fold cost, each path (`fwd_bwd` and `fwd_only`) warns once per engine instance.
    Sequence packing reaches this from the distributed packer, whose row count is tunix's
    `train_micro_batch_size` and defaults to 1; the colocated packer sizes its rows as
    `fsdp * dp` and so shards cleanly by construction. Trailing dimensions whose size does
    not divide their corresponding mesh axis size also fall back to replicated (`None`).

    Args:
      leaf: One input array, or None.
      data_spec: The `[batch, sequence]` PartitionSpec entries from `_input_data_spec`.
      fwd_only: When True, tracks warning state with `_fwd_only_replicated_batch_warned`
        and labels the log for forward-only inputs rather than training loss inputs.
    """
    if leaf is None:
      return None
    rank = jnp.ndim(leaf)
    spec = list(data_spec[:rank])
    if spec and spec[0] is not None:
      axis_size = self._batch_axis_size(spec[0])
      if leaf.shape[0] % axis_size:
        # Warn once per path per instance, not per leaf: this runs under a tree_map over
        # every input leaf, and they normally share a batch dim.
        warned = self._fwd_only_replicated_batch_warned if fwd_only else self._replicated_batch_warned
        if not warned:
          if fwd_only:
            self._fwd_only_replicated_batch_warned = True
            input_label = "Forward-only input"
          else:
            self._replicated_batch_warned = True
            input_label = "Loss input"
          logging.warning(_REPLICATED_BATCH_DIM_WARNING, input_label, leaf.shape[0], spec[0], axis_size, axis_size)
        spec[0] = None
    for dim in range(1, len(spec)):
      if spec[dim] is not None and leaf.shape[dim] % self._batch_axis_size(spec[dim]):
        spec[dim] = None
    return jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec(*spec))

  def _batch_data_shardings(self, dynamic_batch: Any) -> Any:
    """Builds a per-leaf sharding tree for the traced part of a training batch.

    `fwd_bwd` uses this for training batches (`fwd_only=False`); `fwd_only` uses
    `_fwd_only_data_shardings` so forward-only payloads keep rank-0/zero-width arrays
    replicated and warn independently on indivisible batches.

    Args:
      dynamic_batch: The traced half of a loss-input batch.

    Returns:
      A sharding tree matching `dynamic_batch`'s structure.
    """
    data_spec = self._input_data_spec()
    return jax.tree.map(lambda leaf: self._leaf_data_sharding(leaf, data_spec), dynamic_batch)

  def _align_batch_inputs(self, inputs: Any) -> Any:
    """Places batch leaves onto the kernel's input data sharding before dispatch.

    On single-host runs (`jax.process_count() == 1`), commits addressable `jax.Array` leaves whose
    sharding differs from the kernel's data sharding via `jax.device_put` and leaves host NumPy
    arrays for the compiled executable's `in_shardings`. On multi-process runs
    (`jax.process_count() > 1`), builds global `jax.Array`s via `jax.make_array_from_callback` for
    host-local NumPy arrays and misaligned addressable `jax.Array` leaves, while leaving
    non-fully-addressable global `jax.Array` leaves untouched.

    Args:
      inputs: The traced batch pytree to place before kernel dispatch.

    Returns:
      A pytree with the same structure as `inputs` and leaves aligned to the engine's input
      sharding.
    """
    data_spec = self._input_data_spec()
    is_multihost = jax.process_count() > 1

    def align(leaf: Any) -> Any:
      if isinstance(leaf, jax.Array):
        if not leaf.is_fully_addressable:
          return leaf
        target = self._leaf_data_sharding(leaf, data_spec)
        if target is None or leaf.sharding == target:
          return leaf
        if is_multihost:
          return _place_multihost_leaf(leaf, target)
        return jax.device_put(leaf, target)
      if is_multihost and isinstance(leaf, (np.ndarray, np.generic)):
        target = self._leaf_data_sharding(leaf, data_spec)
        if target is None:
          return leaf
        return _place_multihost_leaf(leaf, target)
      return leaf

    return jax.tree.map(align, inputs)

  def _fwd_only_data_shardings(self, payload: Any) -> Any:
    """Builds per-leaf input shardings for `fwd_only`, keeping rank-0 and empty arrays replicated."""
    data_spec = self._input_data_spec()
    replicated = jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec())

    def leaf_sharding(leaf: Any) -> jax.sharding.NamedSharding | None:
      if jnp.ndim(leaf) == 0 or 0 in leaf.shape:
        return replicated
      return self._leaf_data_sharding(leaf, data_spec, fwd_only=True)

    return jax.tree.map(leaf_sharding, payload)

  def _place_multihost_fwd_only_inputs(self, payload: Any) -> Any:
    """Places host-local `fwd_only` payload leaves onto global multi-host shardings."""
    shardings = self._fwd_only_data_shardings(payload)

    def place(leaf: Any, target: jax.sharding.NamedSharding | None) -> Any:
      if target is None:
        return leaf
      if isinstance(leaf, (np.ndarray, np.generic)):
        return _place_multihost_leaf(leaf, target)
      if isinstance(leaf, jax.Array) and leaf.is_fully_addressable and not leaf.committed and leaf.sharding != target:
        return _place_multihost_leaf(leaf, target)
      return leaf

    return jax.tree.map(place, payload, shardings)

  def _build_jitted_kernels(self, dynamic_batch: Any, static_batch: dict[str, Any]) -> dict[str, Any]:
    """Builds the sharded `jax.jit` wrappers for one batch structure and populates dispatch shardings."""
    self._settle_state()
    self._refresh_pure_state()
    state_pure = self._read_state_pure()
    params_pure, rest_pure = self._read_model_pure(self._live_model())
    self._freeze_mask_for(params_pure)

    def fwd_bwd(params, rest, dynamic):
      batch = {**dynamic, **static_batch} if isinstance(dynamic, dict) else dynamic
      return self._fwd_bwd_kernel(params, rest, batch)

    def accumulate(acc_grads, acc_denom, grads, denominator):
      return self._accumulate_kernel(acc_grads, acc_denom, grads, denominator, self._selective_grad_shardings)

    def update(state_pure, accumulated_grads, accumulated_denominator, mean_loss):
      return self._update_kernel(
          state_pure, accumulated_grads, accumulated_denominator, mean_loss, self._optimizer_device_shardings
      )

    replicated = jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec())
    state_mesh_shardings = jax.tree.map(self._mesh_sharding, state_pure)
    params_shardings = jax.tree.map(self._mesh_sharding, params_pure)
    rest_shardings = jax.tree.map(self._mesh_sharding, rest_pure)
    batch_shardings = self._batch_data_shardings(dynamic_batch)
    # Defer cross-replica gradient reduction to `_update_kernel` under pure data parallelism.
    self._reduced_params_shardings, self._unreduced_grad_shardings = _deferred_all_reduce_shardings(
        self._config, self._mesh, params_shardings
    )
    self._zero1_params_shardings = self._zero1_shardings_for(params_pure, params_shardings)
    self._gathered_params_shardings = params_shardings if self._zero1_params_shardings is not None else None
    grad_shardings = self._unreduced_grad_shardings
    if grad_shardings is None:
      grad_shardings = params_shardings
      self._plain_grad_shardings = None
    else:
      self._plain_grad_shardings = params_shardings
    self._selective_grad_shardings = grad_shardings
    if self._zero1_params_shardings is not None and _MODEL_STATE_KEY in state_mesh_shardings:
      _, rest_model_sh = nnx.split_state(state_mesh_shardings[_MODEL_STATE_KEY], nnx.Param, ...)
      self._selective_state_shardings = self._with_model_state(
          state_mesh_shardings, nnx.merge_state(self._zero1_params_shardings, rest_model_sh)
      )
    else:
      self._selective_state_shardings = state_mesh_shardings
    self._uncast_grad_mask = _all_reduced_grad_mask(self._config, self._mesh, grad_shardings, params_pure)
    self._cast_uncast_grads = None
    if self._uncast_grad_mask is not None:
      uncast_shardings = [
          leaf_sharding
          for leaf_sharding, uncast in zip(jax.tree.leaves(grad_shardings), jax.tree.leaves(self._uncast_grad_mask))
          if uncast
      ]
      self._cast_uncast_grads = jax.jit(
          lambda leaves: [self._to_grad_dtype(g, sh) for g, sh in zip(leaves, uncast_shardings)],
          in_shardings=(uncast_shardings,),
          out_shardings=uncast_shardings,
      )
    self._optimizer_device_shardings = None
    if self._optimizer_offload_enabled() and not m3_offload.is_selective_host_offload_enabled(self._config):
      self._optimizer_device_shardings = jax.tree.map(
          lambda s: s.with_memory_kind(_DEVICE_MEMORY_KIND),
          state_mesh_shardings[_OPTIMIZER_STATE_KEY],
      )

    # `fwd_bwd` keeps `params` non-donated (same shard-shape would alias weights into gradients);
    # `accumulate` donates running sums; `update` donates `state_pure` (rebound from output).
    accumulate_out_shardings = (grad_shardings, replicated)
    return {
        "fwd_bwd": jax.jit(
            fwd_bwd,
            in_shardings=(params_shardings, rest_shardings, batch_shardings),
            out_shardings=(None, None, rest_shardings, grad_shardings, replicated),
        ),
        "accumulate": jax.jit(
            accumulate,
            in_shardings=accumulate_out_shardings * 2,
            out_shardings=accumulate_out_shardings,
            donate_argnums=(0, 1),
        ),
        "update": jax.jit(
            update,
            in_shardings=(state_mesh_shardings, grad_shardings, replicated, None),
            out_shardings=(state_mesh_shardings, None, None),
            donate_argnums=(0,),
        ),
    }

  def _lower_kernels_for_batch(self, dynamic_batch: Any, static_batch: dict[str, Any]) -> dict[str, jax.stages.Lowered]:
    """Builds and lowers `fwd_bwd`, `accumulate`, and `update` from input avals."""
    jitted = self._build_jitted_kernels(dynamic_batch, static_batch)
    state_aval = self._mesh_avals(self._read_state_pure())
    params_pure, rest_pure = self._read_model_pure(self._live_model())
    params_aval = self._mesh_avals(params_pure)
    rest_aval = self._mesh_avals(rest_pure)
    batch_aval = self._batch_avals(dynamic_batch)
    mean_loss_aval = jax.ShapeDtypeStruct((), jnp.float32) if self._config.skip_step_on_spikes else None

    with self._sharding_ctx():
      fwd_bwd_traced = jitted["fwd_bwd"].trace(params_aval, rest_aval, batch_aval)
      # Read gradient avals from `Traced.out_info` so `unreduced` specs survive lowering.
      _, _, _, grads_aval, denominator_aval = fwd_bwd_traced.out_info
      fwd_bwd = fwd_bwd_traced.lower()
      acc_grads_aval = jax.tree.map(self._to_grad_dtype, grads_aval)
      return {
          "fwd_bwd": fwd_bwd,
          "accumulate": jitted["accumulate"].lower(acc_grads_aval, denominator_aval, grads_aval, denominator_aval),
          "update": jitted["update"].lower(state_aval, acc_grads_aval, denominator_aval, mean_loss_aval),
      }

  def _compile_for_batch(
      self,
      dynamic_batch: Any,
      static_batch: dict[str, Any],
      compiler_options: dict[str, Any] | None = None,
  ) -> None:
    """Lowers and compiles `fwd_bwd`, `accumulate`, and `update` for one batch structure."""
    options = self._xla_options(compiler_options)
    lowered = self._lower_kernels_for_batch(dynamic_batch, static_batch)
    with self._sharding_ctx():
      compiled = {name: lowered[name].compile(compiler_options=options) for name in KERNEL_NAMES}
    self._compiled_fwd_bwd = compiled["fwd_bwd"]
    self._compiled_accumulate = compiled["accumulate"]
    self._compiled_update = compiled["update"]
    self._compiled_signature = _batch_signature(dynamic_batch, static_batch)
    self._compiled = True

  def _compile_eval_for_batch(
      self,
      dynamic_batch: Any,
      static_batch: dict[str, Any],
      compiler_options: dict[str, Any] | None = None,
  ) -> None:
    """Lowers and compiles the forward-only eval kernel for one batch structure."""
    self._settle_state()
    params_pure, rest_pure = self._read_model_pure(self._live_model())
    selective_offload = m3_offload.is_selective_host_offload_enabled(self._config)

    params_shardings = jax.tree.map(self._mesh_sharding, params_pure)
    rest_shardings = jax.tree.map(self._mesh_sharding, rest_pure)

    def kernel(params, rest, dynamic):
      batch = {**dynamic, **static_batch} if isinstance(dynamic, dict) else dynamic
      with m3_offload.active_param_shardings(params_shardings if selective_offload else None):
        return self._eval_kernel(params, rest, batch)

    jitted = jax.jit(
        kernel,
        in_shardings=(params_shardings, rest_shardings, self._batch_data_shardings(dynamic_batch)),
        out_shardings=(None, None),
    )
    with self._sharding_ctx():
      self._compiled_eval = jitted.lower(
          self._mesh_avals(params_pure),
          self._mesh_avals(rest_pure),
          self._batch_avals(dynamic_batch),
      ).compile(compiler_options=self._xla_options(compiler_options))
    self._compiled_eval_signature = _batch_signature(dynamic_batch, static_batch)

  def compile(
      self,
      dummy_data: datatypes.TrainerPayload | None = None,
      compiler_options: dict[str, Any] | None = None,
  ) -> None:
    """Precompiles `fwd_bwd`, `accumulate`, `update`, and `eval` ahead of time when `dummy_data` is given.

    When `dummy_data` is `None`, compilation is deferred until the first `fwd_bwd` / `eval_step`
    provides real batch shapes and types.
    """
    if self._compiled:
      return
    if dummy_data is None:
      logging.info(
          "MaxTextTrainingEngine.compile() was called without dummy_data; compiling "
          "against the first fwd_bwd payload instead."
      )
      return

    if isinstance(dummy_data, datatypes.RLTrainerPayload):
      # Keep lazy: Tunix-free unit tests (e.g. model_sharding_test) import this module without tunix.rl.train.
      from tunix.rl.train import abstract_trainer  # pylint: disable=import-outside-toplevel

      dummy_data = abstract_trainer.resolve_dummy_routed_experts(self, dummy_data)
    dynamic_batch, static_batch = _split_static_and_dynamic(self._prepare_batch(dummy_data))
    self._compile_for_batch(dynamic_batch, static_batch, compiler_options)
    self._compile_eval_for_batch(dynamic_batch, static_batch, compiler_options)

  def compile_kernels(
      self,
      dummy_data: datatypes.TrainerPayload,
      compiler_options: dict[str, Any] | None = None,
  ) -> dict[str, jax.stages.Compiled]:
    """Lowers and compiles every kernel, returning the executables without installing them."""
    options = self._xla_options(compiler_options)
    lowered = self._lower_kernels(dummy_data)
    with self._sharding_ctx():
      return {name: lowered[name].compile(compiler_options=options) for name in KERNEL_NAMES}

  def _xla_options(self, compiler_options: dict[str, Any] | None) -> dict[str, Any] | None:
    """Returns the XLA options to compile with: the caller's, or `config.compile_xla_flags`."""
    if compiler_options is None and self._config.compile_xla_flags:
      return max_utils.parse_libtpu_flags_to_dict(self._config.compile_xla_flags)
    return compiler_options

  def _mesh_avals(self, tree: Any) -> Any:
    """Turns array leaves into `ShapeDtypeStruct`s on their mesh shardings."""
    return jax.tree.map(lambda leaf: to_aval(leaf, self._mesh_sharding(leaf)), tree)

  def _batch_avals(self, dynamic_batch: Any) -> Any:
    """Turns dynamic batch leaves into `ShapeDtypeStruct`s on the engine's input data shardings."""
    return jax.tree.map(to_aval, dynamic_batch, self._batch_data_shardings(dynamic_batch))

  def _lower_kernels(self, dummy_data: datatypes.TrainerPayload) -> dict[str, jax.stages.Lowered]:
    """Lowers `fwd_bwd`, `accumulate`, and `update` from a sample payload without running XLA."""
    if dummy_data is None:
      raise ValueError(
          "compile_kernels() needs a dummy payload -- unlike compile(), it cannot defer to the first real batch."
      )
    dynamic_batch, static_batch = _split_static_and_dynamic(self._prepare_batch(dummy_data))
    return self._lower_kernels_for_batch(dynamic_batch, static_batch)

  def _start_running_sum(self, grads: Any) -> Any:
    """Returns the first micro-batch's gradients as the running sum, every leaf in `grad_dtype`.

    Only the leaves `fwd_bwd` returned uncast (`_uncast_grad_mask`) need converting, and they go
    through one jitted call rather than one dispatch each; the rest pass through untouched.
    """
    if self._uncast_grad_mask is None:
      return grads
    leaves, treedef = jax.tree.flatten(grads)
    uncast = jax.tree.leaves(self._uncast_grad_mask)
    cast = iter(self._cast_uncast_grads([g for g, is_uncast in zip(leaves, uncast) if is_uncast]))
    return treedef.unflatten([next(cast) if is_uncast else g for g, is_uncast in zip(leaves, uncast)])

  @_profiled_step("fwd_bwd", control_profile=True)
  def fwd_bwd(self, payload: datatypes.TrainerPayload) -> jax.Array:
    """Executes a micro-batch forward-backward pass and accumulates gradients.

    Args:
      payload: Packed micro-batch training input.

    Returns:
      An un-donated scalar on-device array tracking completion of this pass.
    """
    model = self._live_model()
    batch = self._prepare_batch(payload)
    dynamic_batch, static_batch = _split_static_and_dynamic(batch)

    # Wait for previous computations to finish before dispatching the next one to TPU.
    self._throttler.wait_for_next()

    signature = _batch_signature(dynamic_batch, static_batch)
    if not self._compiled or self._needs_recompile(signature, self._compiled_signature):
      self._compile_for_batch(dynamic_batch, static_batch)

    # Read cached pure state after any compile so it reflects the settled/split graph.
    params, rest = self._read_model_pure(model)
    with self._sharding_ctx():
      inputs = self._align_batch_inputs(dynamic_batch)
      loss, aux, new_rest, grads, denominator = self._compiled_fwd_bwd(params, rest, inputs)
      if self._accumulated_grads is None:
        acc_grads, acc_denom = self._start_running_sum(grads), denominator
      else:
        acc_grads, acc_denom = self._compiled_accumulate(
            self._accumulated_grads, self._accumulated_denominator, grads, denominator
        )
    nnx.update(model, new_rest)
    self._publish_model_rest(new_rest)

    # Metrics are buffered locally and emitted after the corresponding `update()`.
    self._throttler.add_computation(computation=loss, metrics=None)

    if engine_types.is_weighted_metric(loss):
      self.record_metrics("loss", loss)

    if isinstance(aux, dict):
      for key, value in aux.items():
        if value is not None:
          self.record_metrics(key, value)

    self._cached_losses.append(loss)
    self._accumulated_grads = acc_grads
    self._accumulated_denominator = acc_denom
    self._micro_step_count += 1
    self._total_micro_steps += 1
    return loss.unreduced_sum if engine_types.is_weighted_metric(loss) else loss

  @_profiled_step("update")
  def update(self) -> int:
    """Applies accumulated gradients to update NNX model weights in HBM.

    Returns:
      The train step count after this update. Unchanged when there is nothing to apply.
    """
    if self._accumulated_grads is None:
      return self.train_step

    if self._learning_rate_schedule is not None:
      lr = self._learning_rate_schedule(self.train_step)
      self.record_metrics("learning_rate", lr)

    # Wait for previous computations to finish before dispatching the update step to TPU.
    self._throttler.wait_for_next()

    state = self.state
    state_pure = self._read_state_pure()

    # `_update_kernel` reads `mean_loss` only under `skip_step_on_spikes`, so skip reducing
    # cached losses otherwise to avoid host-device syncs.
    if not self._config.skip_step_on_spikes:
      mean_loss = None
    elif self._cached_losses:
      loss_values = [l.compute() if engine_types.is_weighted_metric(l) else l for l in self._cached_losses]
      mean_loss = jnp.mean(jnp.stack(loss_values)) if len(loss_values) > 1 else loss_values[0]
    else:
      mean_loss = jnp.array(0.0)
    # `state_pure` is donated, so keep this call and `nnx.update(state, ...)` adjacent.
    with self._sharding_ctx():
      new_state_pure, grad_norm, is_skipped = self._compiled_update(
          state_pure, self._accumulated_grads, self._accumulated_denominator, mean_loss
      )
    nnx.update(state, new_state_pure)
    self._publish_state(new_state_pure)

    if grad_norm is not None:
      self.record_metrics("gradient_norm", grad_norm)
    if is_skipped is not None:
      self.record_metrics("step_skipped", is_skipped)

    # Wait on `grad_norm` (same update executable) so the throttler never pins three donated
    # parameter trees until pop time.
    self._throttler.add_computation(
        grad_norm if grad_norm is not None else state,
        self._metrics_recorder.get_step_metrics(self.train_step),
    )

    self.reset_accumulation()
    self._train_step += 1

    return self.train_step

  @contextlib.contextmanager
  def eval_context(self):
    """Brackets a sequence of `eval_step` calls and writes their metrics on exit.

    Usage:

        with trainer.eval_context():
            for micro_batch in eval_ds:
                trainer.eval_step(micro_batch)
    """
    logging.info("Running evaluation on train step %d.", self.train_step)
    # Drain the training queue so that the eval metrics are logged after all training metrics for this step.
    self._throttler.wait_for_all()
    try:
      yield
    finally:
      for buffer in self._eval_metrics_recorder.get_metrics_history(clear_cache=True):
        logging.info("Writing buffered eval metrics for train step %d.", buffer.id)
        self._metrics_logger.write_metrics(buffer, mode=metrics_module.Mode.EVAL)
      self._eval_metrics_recorder.cleanup()

  def eval_step(self, payload: datatypes.TrainerPayload) -> None:
    """Prepares inputs, runs the evaluation, and logs eval metrics.

    Callers should bracket a sequence of eval_step calls with eval_context() so that the metrics
    mode is set to EVAL and buffered metrics are written on exit.

    Args:
      payload: Packed micro-batch evaluation input.
    """
    model = self._live_model()
    self._throttler.wait_for_next()

    batch = self._prepare_batch(payload)
    dynamic_batch, static_batch = _split_static_and_dynamic(batch)
    signature = _batch_signature(dynamic_batch, static_batch)
    if self._compiled_eval is None or self._needs_recompile(signature, self._compiled_eval_signature):
      self._compile_eval_for_batch(dynamic_batch, static_batch)
    params, rest = self._read_model_pure(model)
    with self._sharding_ctx():
      loss, aux = self._compiled_eval(params, rest, self._align_batch_inputs(dynamic_batch))

    self._throttler.add_computation(computation=loss, metrics=None)

    if engine_types.is_weighted_metric(loss):
      self.record_metrics("loss", loss, mode=metrics_module.Mode.EVAL)
    else:
      logging.warning("Eval loss is not a WeightedMetric, so it will not be logged. Got %s.", type(loss).__name__)

    if isinstance(aux, dict):
      for key, value in aux.items():
        if value is not None:
          self.record_metrics(key, value, mode=metrics_module.Mode.EVAL)

  def _live_model(self) -> nnx.Module:
    """Returns the live NNX model from the current `TrainStateNNX`."""
    model = self.state.model
    if not isinstance(model, nnx.Module):
      raise TypeError("MaxTextTrainingEngine requires an NNX model (flax.nnx.Module), got" f" {type(model).__name__}")
    return model

  def _compile_fwd_only_for_batch(
      self,
      model: nnx.Module,
      payload: datatypes.TrainerPayload,
      signature: Any,
  ) -> None:
    """JIT-compiles the forward-only kernel for a single payload signature."""
    assert self._fwd_only_fn is not None
    self._settle_state()
    params_pure, rest_pure = self._read_model_pure(model)
    params_shardings = jax.tree.map(self._mesh_sharding, params_pure)
    rest_shardings = jax.tree.map(self._mesh_sharding, rest_pure)
    selective_offload = m3_offload.is_selective_host_offload_enabled(self._config)
    if selective_offload:
      raw_fwd_only_fn = self._fwd_only_fn

      @functools.wraps(raw_fwd_only_fn)
      def fwd_only(graphdef, params, rest, pld):
        with m3_offload.active_param_shardings(params_shardings):
          return raw_fwd_only_fn(graphdef, params, rest, pld)

      fn_to_jit = fwd_only
    else:
      fn_to_jit = self._fwd_only_fn

    self._compiled_fwd_only = jax.jit(
        fn_to_jit,
        in_shardings=(
            None,
            params_shardings,
            rest_shardings,
            self._fwd_only_data_shardings(payload),
        ),
        donate_argnums=(),
    )
    self._compiled_fwd_only_signature = signature

  def fwd_only(self, payload: datatypes.TrainerPayload) -> Any:
    """Read-only: runs the registered `with_fwd_only_fn` callback on `payload`.

    Strips host `metadata` from `payload`, shards array leaves onto the
    engine's data axis (replicating rank-0 and empty arrays, and raising
    `ValueError` in `jax.jit` if a committed `jax.Array` leaf has a mismatched
    sharding), and executes the callback inside `jax.jit(..., donate_argnums=())`
    on a read-only `eval()`-mode model copy (`nnx.merge(..., copy=True)` and
    `mdl.eval()`; note `TunixMaxTextAdapter` does not forward
    `config.enable_dropout`, so `Transformer`'s default `enable_dropout=True`
    overrides `mdl.eval()` and dropout stays active iff `dropout_rate > 0`),
    caching the compiled executable for the current payload signature without
    touching gradients, accumulators, or metrics.

    Args:
      payload: Input payload to prepare and shard.

    Returns:
      The pytree of arrays returned by the callback.

    Raises:
      ValueError: If `with_fwd_only_fn` has not been called.
      TypeError: If the engine's model is not an NNX module.
    """
    if self._fwd_only_fn is None:
      raise ValueError("MaxTextTrainingEngine.fwd_only needs a callback: call with_fwd_only_fn() first.")
    model = self._live_model()
    payload = _strip_metadata(payload)
    signature = _batch_signature(payload, {})

    self._throttler.wait_for_next()

    with self._sharding_ctx():
      if self._compiled_fwd_only is None or self._needs_recompile(signature, self._compiled_fwd_only_signature):
        self._compile_fwd_only_for_batch(model, payload, signature)
      assert self._compiled_fwd_only is not None
      params, rest = self._read_model_pure(model)
      placed_payload = self._place_multihost_fwd_only_inputs(payload) if jax.process_count() > 1 else payload
      out = self._compiled_fwd_only(self._model_graphdef, params, rest, placed_payload)

    self._throttler.add_computation(
        computation=[leaf for leaf in jax.tree.leaves(out) if isinstance(leaf, jax.Array)],
        metrics=None,
    )
    return out

  @_traced("save_checkpoint")
  def save_checkpoint(self, metadata: Any = None, *, step: int | None = None, force: bool = False) -> None:
    """Saves a checkpoint at a step boundary via Orbax.

    Args:
      metadata: Checkpoint metadata payload from Orchestrator.
      step: Step to save under. Defaults to `metadata["step"]`, then to the current step.
      force: Save even if Orbax's save-interval policy would skip this step.

    Raises:
      ValueError: If called mid-step, with micro-batches accumulated that `update()` has not
        applied yet. Checkpoints are taken between optimizer steps only.
    """
    if self._micro_step_count > 0:
      raise ValueError(
          f"Mid-step checkpointing is not supported; micro_step_count must be 0, got {self._micro_step_count}."
      )
    if not self._checkpoint_dir():
      logging.info("Checkpointing is disabled in config; skipping save_checkpoint.")
      return

    if step is None and isinstance(metadata, Mapping):
      step = metadata.get("step")
    if step is None:
      step = self.train_step
    if not self._checkpoint_manager.should_save(step, force=force):
      return

    # Drain all inflight computations and log pending metrics before checkpointing.
    self._throttler.wait_for_all()
    if not self._compiled:
      self._settle_state()

    logging.info("Saving checkpoint at step %d.", step)

    custom_metadata = {}
    # Metadata from the orchestrator is a black box: stored as given, so falsy values such as
    # `{}` or `0` round-trip too.
    if metadata is not None:
      custom_metadata["additional_metadata"] = metadata

    ckpt_saved = self._checkpoint_manager.save_checkpoint(
        step=step,
        checkpoint_state=checkpointing.CheckpointState(model=self.model, optimizer=self.optimizer),
        custom_metadata=custom_metadata,
        force=True,
    )
    if ckpt_saved:
      logging.info("Checkpoint saved at step %d.", step)

  def restore_checkpoint(self, *, step: int | None = None) -> Any:
    """Restores a checkpoint via Orbax and returns its metadata.

    Args:
      step: Checkpoint step to restore. If None, restores the latest checkpoint.

    Returns:
      The metadata PyTree of the restored checkpoint, or `{"step": restored_step}` if saved
      without custom metadata, or None if checkpointing is disabled or there is no checkpoint
      to restore.

    Raises:
      checkpointing.CheckpointRestoreError: If a checkpoint exists at `step` but cannot be
        restored.
    """
    if not self._checkpoint_dir():
      return None
    if step is None:
      step = self._checkpoint_manager.get_latest_step()
    if step is None:
      return None

    # Settle the state before restoring so Orbax sees target mesh/Zero-1/host-offload shardings.
    self._settle_state()
    restored_step, restored_metadata = self._checkpoint_manager.restore_checkpoint(
        checkpoint_state=checkpointing.CheckpointState(model=self.model, optimizer=self.optimizer),
        step=step,
    )
    if restored_step is None:
      return None

    logging.info("Checkpoint restored from step %d.", restored_step)
    # Re-settle restored arrays and refresh the pure-state cache if compiled.
    self._invalidate_pure_state()
    self._compiled_fwd_only = None
    self._compiled_fwd_only_signature = None
    self._settle_state()
    if self._compiled:
      self._refresh_pure_state()
    self.train_step = restored_step
    # Whatever this engine accumulated before the restore belongs to a different run: the
    # checkpoint is at a step boundary, so the restored step starts with nothing accumulated.
    self._metrics_recorder.cleanup()
    self.reset_accumulation()
    if restored_metadata and "additional_metadata" in restored_metadata:
      return restored_metadata["additional_metadata"]
    return {"step": restored_step}

  def record_metrics(
      self,
      name: str,
      metric: engine_types.WeightedMetricLike | jax.Array | float | int | dict[str, Any],
      aggregation_fn: Callable[[jax.Array], Any] | None = None,
      mode: metrics_module.Mode = metrics_module.Mode.TRAIN,
  ) -> None:
    """Records a metric into the step's buffer (host-side; concatenated once at flush time).

    Args:
      name: The name of the metric.
      metric: The metric to record.
      aggregation_fn: The aggregation function to apply to the metric.
    """
    # `loss_fn` auxiliary outputs can contain `None` entries (disabled optional losses),
    # `"intermediate_outputs"` (sow activations/mutable collections), or tuples/lists
    # (e.g., `(total_loss, aux)`). Skip these so `buffer_metrics` only receives scalar
    # metrics, arrays, or nested metric dicts.
    if metric is None or name == "intermediate_outputs" or isinstance(metric, (tuple, list)):
      return
    if isinstance(metric, dict):
      for sub_k, sub_v in metric.items():
        if sub_v is not None:
          self.record_metrics(
              f"{name}/{sub_k}" if name else sub_k,
              sub_v,
              aggregation_fn=aggregation_fn,
              mode=mode,
          )
    else:
      metric = _to_tunix_weighted_metric(metric)
      if mode == metrics_module.Mode.TRAIN:
        self._metrics_recorder.buffer_metrics(
            train_step=self.train_step,
            name=name,
            metric=metric,
            aggregation_fn=aggregation_fn,
        )
      else:
        self._eval_metrics_recorder.buffer_metrics(
            train_step=self.train_step,
            name=name,
            metric=metric,
            aggregation_fn=aggregation_fn,
        )

  def get_metrics(self, clear_cache: bool = True) -> engine_types.MetricsBuffer:
    """Returns the most recent step's metrics materialized on host.

    One buffer accumulates per train step. Tunix's `AbstractTrainer` declares a
    single buffer, so callers that want every step must reach for
    `MetricsRecorder.get_metrics_history` instead.

    Args:
      clear_cache: Whether to reset cached metrics after retrieval.

    Returns:
      The newest MetricsBuffer materialized to host NumPy arrays (via a single
      batched `jax.device_get`) with a plain `str` mode. When nothing has been
      recorded this is an empty buffer with `id` set to EMPTY_METRICS_BUFFER_ID,
      not None, matching Tunix's `PeftTrainer.get_metrics`. Callers detect that
      case with `buffer.id == EMPTY_METRICS_BUFFER_ID`; a real buffer's id is
      its train step, which is never negative.
    """
    history = self._metrics_recorder.get_metrics_history(clear_cache=clear_cache)
    if not history:
      return engine_types.MetricsBuffer(id=EMPTY_METRICS_BUFFER_ID)
    if len(history) > 1:
      # Returning only the newest would otherwise drop the rest without a word, which is
      # the silent-loss pattern that produced the fabricated 0.0 in the parity harness.
      logging.warning(
          "get_metrics() is returning the buffer for step %s and dropping %d older buffer(s); "
          "call get_metrics() once per update, or use MetricsRecorder.get_metrics_history() "
          "to read every step.",
          history[-1].id,
          len(history) - 1,
      )
    buf = history[-1]
    weighted_host, scalar_host = jax.device_get((dict(buf.weighted_metrics), dict(buf.scalar_metrics)))
    mode = str(buf.mode.value) if isinstance(buf.mode, enum.Enum) else str(buf.mode)
    return engine_types.MetricsBuffer(
        id=buf.id,
        weighted_metrics=weighted_host,
        scalar_metrics=scalar_host,
        aggregation_fns=dict(buf.aggregation_fns),
        mode=mode,
    )

  def _get_trainable_params_state(self) -> Any:
    """Extracts pure parameter weights from the model, excluding optimizer and RNG state."""
    model = self._state.model if self._state is not None else self._model
    if isinstance(model, nnx.Module):
      return nnx.state(model, nnx.Param)
    return self.model

  def set_target_state(self, target_state: Any) -> None:
    """Stores target state shape/dtype pytree for rollout parameter conversion.

    Args:
      target_state: The target state pytree from the rollout worker.
    """
    self._target_state = target_state

  def set_target_metadata(self, metadata: Any) -> None:
    """Stores the rollout target metadata's state for rollout parameter conversion.

    Replaces `set_target_state`, which is kept for the legacy weight-mapping
    path.

    Args:
      metadata: Rollout target metadata exposing `state`, the target state
        shape/dtype pytree or `None` for target-free conversion.
    """
    self._target_state = metadata.state

  def _clear_staged_state(self) -> None:
    """Clears cached staging metadata and step/generation keys."""
    self._last_staged_step = None
    self._last_staged_delta_key = None
    self._staged_metadata = None

  def set_rollout_mesh_shapes(
      self,
      mesh_shapes: Mapping[str, Sequence[int]] | None,
      *,
      replicate_max_bytes: int = weight_converter.DEFAULT_ALIGN_REPLICATE_MAX_BYTES,
  ) -> None:
    """Configures rollout weight mesh shapes for trainer-side ICI sharding alignment.

    Must be called before the first `prepare_weight_sync()` because Raiden FFI
    locks per-shard buffer byte sizes on round 0.

    Args:
      mesh_shapes: Mapping from parameter key to rollout logical mesh shape
        (positive shards per tensor dimension), or None to disable alignment.
      replicate_max_bytes: Global tensor byte threshold below which unused
        trainer mesh axes are left replicated to match the rollout shard grid.

    Raises:
      ValueError: If `replicate_max_bytes` is invalid or `mesh_shapes` contains
        non-positive/non-integer dims or conflicting duplicate canonical keys.
      RuntimeError: If called with changed settings after the first
        `prepare_weight_sync()` has already created `_raiden_sync`.
    """
    validated_max_bytes = weight_converter.validate_replicate_max_bytes(replicate_max_bytes)
    normalized = weight_converter.normalize_rollout_mesh_shapes(mesh_shapes)
    if self._raiden_sync is not None:
      if (normalized, validated_max_bytes) != (self._rollout_mesh_shapes, self._rollout_replicate_max_bytes):
        raise RuntimeError(
            "set_rollout_mesh_shapes must be called before the first prepare_weight_sync() because Raiden locks shard"
            " sizes on round 0."
        )
      return
    self._rollout_mesh_shapes = normalized
    self._rollout_replicate_max_bytes = validated_max_bytes
    if self._use_weight_converter and self._weight_converter is not None:
      self._weight_converter.set_rollout_mesh_shapes(mesh_shapes, replicate_max_bytes=validated_max_bytes)
    elif normalized is not None:
      logging.info(
          "MaxTextTrainingEngine: use_weight_converter is False; rollout mesh shapes will filter delta layers without"
          " trainer ICI resharding."
      )

  def _check_weight_sync_spec(self, converted_state: Any, timer: _StepTimer) -> list[str]:
    """Returns weight spec mismatches against `_target_state`, or `[]` when disabled or skipped."""
    timer.timings["manifest_check_s"] = 0.0
    if not self._weight_sync_manifest_check:
      return []
    if self._target_state is None:
      if not self._manifest_check_skipped_logged:
        logging.warning(
            "weight_sync_manifest_check is enabled, but target_state is None; skipping sampler weight spec check."
        )
        self._manifest_check_skipped_logged = True
      return []
    with timer.measure("manifest_check_s"):
      ns = weights.Names.MAXTEXT if self._rollout_backend == "maxtext" else weights.Names.HF
      return weights.spec_mismatches(
          weights.leaf_specs(converted_state, names=ns),
          weights.leaf_specs(self._target_state, names=ns),
      )

  def prepare_weight_sync(
      self,
      *,
      sync_request: Any = None,
      staging_transport: str = "raiden",
  ) -> Any:
    """Stages weights for transfer and returns access coordinates.

    Args:
      sync_request: The round's request from Tunix's `WeightSyncCoordinator`, forwarded by
        `TrainerWorker`. Forwarded to `RaidenSynchronizer.d2h` when delta weight sync is
        enabled (`raiden_patch_capacity_fn` is set) so it can read the round's generations.
      staging_transport: Weight staging transport ('raiden' or custom).

    Returns:
      Sequence of WorkUnitMetadata or synchronization endpoints.
    """
    timer = _StepTimer()
    if staging_transport == "raiden":
      try:
        from tunix.rl.weight_sync import raiden_synchronizer  # pylint: disable=g-import-not-at-top,import-outside-toplevel
      except ImportError as exc:
        # Fatal, not a warning: Raiden staging was explicitly requested and cannot be
        # provided. Returning empty metadata instead defers the failure to the caller --
        # `WeightSyncCoordinator` eventually raises "metadata collection returned an empty
        # side", which reports a count from another process and never mentions the missing
        # module, leaving the real cause in this worker's log on another host.
        raise RuntimeError(
            "staging_transport='raiden' requires tunix.rl.weight_sync."
            "raiden_synchronizer, which the installed tunix does not provide. Install a"
            " tunix build that ships it, or select a different staging_transport."
        ) from exc

      delta_key = _extract_delta_request_key(sync_request) if self._raiden_patch_capacity_fn is not None else None
      reuse_staged = (
          self._raiden_sync is not None
          and self._last_staged_step == self.train_step
          and self._staged_metadata is not None
      )
      if reuse_staged and self._raiden_patch_capacity_fn is not None:
        # A retry of the same step carries a new uuid and may carry a new base
        # generation; only reuse when both match and are valid non-zero ints.
        reuse_staged = delta_key is not None and delta_key == self._last_staged_delta_key
      if reuse_staged:
        total_variables = sum(len(m.variables) for m in self._staged_metadata)
        logging.info(
            "TRAINER_WEIGHT_SYNC_TIMING step=prepare_weight_sync train_step=%d transport=%s reused=True"
            " total_s=%.3f work_units=%d variables=%d",
            self.train_step,
            staging_transport,
            timer.elapsed(),
            len(self._staged_metadata),
            total_variables,
        )
        return _with_d2h_s(self._staged_metadata, 0.0)

      with jax.profiler.TraceAnnotation("prepare_weight_sync"):
        # 1. Drain in-flight TPU computations so the weights are fully updated, and drop the
        # previous round's converted tree before converting again, so at most one converted
        # tree is alive at a time. Async checkpoint persistence is not waited for: it overlaps
        # with the conversion and transfer.
        with timer.measure("throttler_wait_s"):
          self._throttler.wait_for_all()

        self._clear_staged_state()
        with timer.measure("purge_buffers_s"):
          self._purge_raiden_buffers()

        # 2. Extract clean trainable parameters
        with timer.measure("convert_s"):
          params_state = self._get_trainable_params_state()

          if self._use_weight_converter:
            converted_state = self._weight_converter.convert(params_state, target_state=self._target_state)
          else:
            # Cast floating-point parameters to bfloat16 before unscanning and staging.
            params_state = jax.tree_util.tree_map(
                lambda x: x.astype(jnp.bfloat16) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x,
                params_state,
            )
            if self._config.scan_layers:
              converted_state = raiden_unscan.unscan_layers(
                  params_state,
                  num_layers=self._config.num_decoder_layers,
                  scan_axis=self._config.param_scan_axis,
                  cycle_interval=self._config.inhomogeneous_layer_cycle_interval,
              )
            else:
              converted_state = params_state

          del params_state

        problems = self._check_weight_sync_spec(converted_state, timer)
        if problems:
          # Drop local reference before raising so traceback frames do not pin the converted tree.
          del converted_state
          raise weights.PlanError("weight_spec_mismatch", problems)

        # 3. Bind parameters to the Raiden transport. Construct the synchronizer
        # once, matching the persistent-instance-per-cycle pattern the rebind
        # optimization depends on.
        with timer.measure("bind_s"):
          if self._raiden_sync is None:
            sync_kwargs: dict[str, Any] = {}
            if self._raiden_patch_capacity_fn is not None:
              patch_fn = self._raiden_patch_capacity_fn
              if self._rollout_mesh_shapes is not None:
                patch_fn = _filter_aligned_patch_capacity_fn(patch_fn, dict(self._rollout_mesh_shapes))
              sync_kwargs["patch_capacity_fn"] = patch_fn
            self._raiden_sync = raiden_synchronizer.RaidenSynchronizer(
                job_name="trainer",
                worker_index=jax.process_index(),
                auto_h2d=False,
                parallelism=4,
                **sync_kwargs,
            )

          self._raiden_sync.bind(converted_state)
          del converted_state

        # 4. Initiate Device-to-Host transfer to stage weights for network transfer.
        with timer.measure("d2h_s"):
          if self._raiden_sync.active:
            if self._raiden_patch_capacity_fn is not None and sync_request is not None:
              self._raiden_sync.d2h(sync_request)
            else:
              self._raiden_sync.d2h()

        timer.timings["checksum_s"] = 0.0
        if is_verify_weights_enabled():
          with timer.measure("checksum_s"):
            logging.info("Source weights checksums: %s", self._raiden_sync.checksums())

        with timer.measure("metadata_s"):
          all_metadata = self._raiden_sync.work_unit_metadata_all()
        all_metadata = _with_d2h_s(all_metadata, float(timer.timings["d2h_s"]))
        total_variables = sum(len(m.variables) for m in all_metadata)

        logging.info(
            "Trainer prepared weight sync for step %d: registered %d work unit(s) with %d variables on mesh %s",
            self.train_step,
            len(all_metadata),
            total_variables,
            all_metadata[0].mesh_axes if all_metadata else (),
        )
        logging.info(
            "TRAINER_WEIGHT_SYNC_TIMING step=prepare_weight_sync train_step=%d transport=%s"
            " throttler_wait_s=%.3f purge_buffers_s=%.3f convert_s=%.3f manifest_check_s=%.3f bind_s=%.3f d2h_s=%.3f"
            " checksum_s=%.3f metadata_s=%.3f total_s=%.3f work_units=%d variables=%d",
            self.train_step,
            staging_transport,
            timer.timings["throttler_wait_s"],
            timer.timings["purge_buffers_s"],
            timer.timings["convert_s"],
            timer.timings["manifest_check_s"],
            timer.timings["bind_s"],
            timer.timings["d2h_s"],
            timer.timings["checksum_s"],
            timer.timings["metadata_s"],
            timer.elapsed(),
            len(all_metadata),
            total_variables,
        )
        self._last_staged_step = self.train_step
        self._last_staged_delta_key = delta_key
        self._staged_metadata = all_metadata
        return all_metadata

    # Unknown transport: raise rather than return empty metadata. A typo would otherwise
    # surface only as the coordinator's "empty side" error, with nothing logged anywhere
    # naming the transport that was actually asked for.
    raise ValueError(f"unknown staging_transport {staging_transport!r}; expected 'raiden'.")

  def release_weight_sync(self, *, sync_request: Any = None) -> Any:
    """Releases staged weight buffers after transfer completion.

    Args:
      sync_request: The round's request, forwarded by Tunix's `TrainerWorker`. Unused.
    """
    del sync_request
    timer = _StepTimer()
    self._clear_staged_state()
    timer.timings["purge_buffers_s"] = 0.0
    purged_leaves = 0
    if self._raiden_sync:
      # Read while the converted tree is still bound; releasing it resets what the metrics describe.
      logging.vlog(1, "Trainer Raiden metrics: %s", self._raiden_sync.metrics())
      with timer.measure("purge_buffers_s"):
        purged_leaves = self._purge_raiden_buffers()
    logging.info(
        "TRAINER_WEIGHT_SYNC_TIMING step=release_weight_sync train_step=%d purge_buffers_s=%.3f"
        " purged_leaves=%d total_s=%.3f",
        self.train_step,
        timer.timings["purge_buffers_s"],
        purged_leaves,
        timer.elapsed(),
    )
    return True

  def _purge_raiden_buffers(self) -> int:
    """Drops the converted tree bound to the Raiden synchronizer.

    `bind()` keeps references to the converted arrays until the next `bind()`,
    so without this the previous round's tree stays alive while the next one is
    converted. Staged `jax.Array` buffers not aliased by live model parameters
    are freed directly via `.delete()` rather than running `gc.collect()`.

    Returns:
      The number of array references released.
    """
    if self._raiden_sync is None:
      return 0
    staged_arrays: list[jax.Array] = []
    for arr in self._raiden_sync.arrays:
      raw = arr.get_value() if isinstance(arr, nnx.Variable) else arr
      if isinstance(raw, jax.Array) and not raw.is_deleted():
        staged_arrays.append(raw)
    released = self._raiden_sync.release_buffers()
    if staged_arrays:
      live_ids: set[int] = set()
      for tree in (self._params_pure, self._get_trainable_params_state()):
        if tree is None:
          continue
        leaves = jax.tree_util.tree_leaves(tree, is_leaf=lambda x: isinstance(x, nnx.Variable))
        for leaf in leaves:
          val = leaf.get_value() if isinstance(leaf, nnx.Variable) else leaf
          live_ids.add(id(val))
      seen_ids: set[int] = set()
      for raw in staged_arrays:
        obj_id = id(raw)
        if obj_id in live_ids or obj_id in seen_ids:
          continue
        seen_ids.add(obj_id)
        if not raw.is_deleted():
          raw.delete()
    return released

  def close(self) -> None:
    """Closes the trainer, writes buffered metrics and final checkpoint."""
    if self._profiler is not None:
      self._profiler.close(blocking_object=self._read_state_pure() if self._state is not None else None)

    if self._raiden_sync:
      if hasattr(self._raiden_sync, "close"):
        self._raiden_sync.close()
      self._raiden_sync = None
    self._clear_staged_state()

    try:
      if self._checkpoint_dir():
        try:
          if self._config.save_checkpoint_on_completion:
            if self._micro_step_count > 0:
              # Checkpoints are taken between optimizer steps only; the partial step is lost.
              logging.warning(
                  "Closing mid-step (micro_step_count=%d); skipping the final checkpoint.", self._micro_step_count
              )
            else:
              self.save_checkpoint(metadata={"step": self.train_step}, force=True)
        finally:
          self._checkpoint_manager.close()
    finally:
      try:
        self._throttler.cleanup()
      finally:
        try:
          self._metrics_recorder.cleanup()
        finally:
          self._metrics_logger.cleanup()
