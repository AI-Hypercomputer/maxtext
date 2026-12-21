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

"""Model-independent layer scanning, applied after construction.

Replaces `nnx.Sequential` containers with `ScannedLayers`, stacking parameters
at `config.param_scan_axis` and executing each run of structurally identical
layers with `jax.lax.scan`. Parameter paths retain one layer's submodule
layout for compatibility with legacy scanned checkpoints.

Models hold their repeated blocks in an `nnx.Sequential` and run them with
`carry = self.layers(carry, **kwargs)`. Every `nnx.Sequential` in a model is
treated as such a stack, so models should not use it for anything else.
"""

from collections.abc import MutableMapping, Sequence
import functools
import inspect
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from maxtext.m3.core import remat as m3_core_remat


def _is_variable(x: Any) -> bool:
  return isinstance(x, nnx.Variable)


def _stack_axis(variable: nnx.Variable, param_scan_axis: int, *, stacked: bool = False) -> int:
  """Parameters use the configured axis; other state stacks at axis zero."""
  if not isinstance(variable, nnx.Param):
    return 0
  rank = variable.ndim - (1 if stacked else 0)
  return min(param_scan_axis, rank)


def _stack_variables(variables: Sequence[nnx.Variable], param_scan_axis: int) -> nnx.Variable:
  """Stacks one variable from each layer, keeping its sharding metadata consistent.

  The stacked value is placed explicitly: `jnp.stack` of sharded arrays leaves
  the result's placement to XLA, which would quietly drop the per-layer FSDP
  layout. Placement is skipped when the layers were not built under a mesh.
  """
  first = variables[0]
  axis = _stack_axis(first, param_scan_axis)
  value = jnp.stack([v[...] for v in variables], axis=axis)
  spec = first.get_metadata().get("out_sharding")
  changes: dict[str, Any] = {
      nnx.PARTITION_NAME: "layers",
      "param_scan_axis": axis,
  }
  if isinstance(spec, P):
    entries = list(spec)
    entries.extend([None] * max(0, axis - len(entries)))
    entries.insert(axis, None)
    spec = P(*entries)
    changes["out_sharding"] = spec
    sharding = getattr(first.get_value(), "sharding", None)
    if isinstance(sharding, NamedSharding):
      value = jax.device_put(value, NamedSharding(sharding.mesh, spec))
  return first.replace(value, **changes)


def _strip_layer_axis(state: Any, param_scan_axis: int) -> Any:
  """Returns `state` with per-layer sharding metadata, for the body's merged layer."""

  def strip(variable):
    spec = variable.get_metadata().get("out_sharding")
    if not isinstance(spec, P):
      return variable
    axis = _stack_axis(variable, param_scan_axis, stacked=True)
    entries = list(spec)
    del entries[axis]
    return variable.replace(variable[...], out_sharding=P(*entries))

  return jax.tree.map(strip, state, is_leaf=_is_variable)


def _filter_layer_kwargs(layer_cls: type[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
  """Filters `kwargs` to parameters accepted by `layer_cls.__call__`, matching `nnx.Sequential`."""
  if not kwargs:
    return {}
  params = list(inspect.signature(layer_cls.__call__).parameters.values())
  if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
    return kwargs
  # `self` and `carry` consume the first 2 positional slots.
  pos_consumed = 0
  accepted: set[str] = set()
  for p in params:
    if p.kind == inspect.Parameter.POSITIONAL_ONLY:
      pos_consumed += 1
    elif p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
      if pos_consumed < 2:
        pos_consumed += 1
      else:
        accepted.add(p.name)
    elif p.kind == inspect.Parameter.VAR_POSITIONAL:
      pos_consumed = 2
    elif p.kind == inspect.Parameter.KEYWORD_ONLY:
      accepted.add(p.name)
  return {k: v for k, v in kwargs.items() if k in accepted}


strip_layer_axis = _strip_layer_axis
filter_layer_kwargs = _filter_layer_kwargs


class ScannedLayers(nnx.Module):
  """Structurally identical layers with stacked state, executed via `jax.lax.scan`.

  `scan_run` combines this mixin with the original layer class, preserving
  parameter paths and layer helper methods. Each iteration rebuilds a layer
  from the current graphdef and its state slice, retaining later annotations.
  Parameters are read-only scan inputs; other state is updated after the scan.
  """

  def __init__(
      self,
      layers: Sequence[nnx.Module],
      *,
      param_scan_axis: int = 1,
      remat: Any = None,
      fsdp_prefetch: Any = None,
  ):  # pylint: disable=super-init-not-called
    if not isinstance(param_scan_axis, int) or param_scan_axis < 0:
      raise ValueError("param_scan_axis must be a non-negative integer.")
    if not layers:
      raise ValueError("Cannot scan an empty run of layers.")
    graphdef = nnx.graphdef(layers[0])
    for i, layer in enumerate(layers[1:], start=1):
      if nnx.graphdef(layer) != graphdef:
        raise ValueError(f"Layer {i} is not structurally identical to layer 0, so they cannot share one scan body.")
    states = [nnx.state(layer) for layer in layers]
    stacked = jax.tree.map(lambda *vs: _stack_variables(vs, param_scan_axis), *states, is_leaf=_is_variable)
    stacked_layer = nnx.merge(graphdef, stacked)
    # Adopt the stacked layer's attributes, so this module's parameter tree is
    # one layer's tree with a layer axis -- no wrapper segment.
    for name, value in vars(stacked_layer).items():
      if not name.startswith(("_pytree__", "_object__")):
        setattr(self, name, value)
    self._param_scan_axis = param_scan_axis
    self.num_layers = len(layers)
    self.remat = remat
    self.fsdp_prefetch = fsdp_prefetch

  def __call__(self, carry: Any, **kwargs: Any) -> Any:
    """Executes the layer stack via prefetch runner when enabled, else regular scan."""
    prefetch_runner = getattr(self, "fsdp_prefetch", None)
    if prefetch_runner is not None:
      return prefetch_runner(self, carry, **kwargs)
    return self._run_regular_scan(carry, **kwargs)

  def _run_regular_scan(self, carry: Any, **kwargs: Any) -> Any:
    """Runs standard `jax.lax.scan` over stacked layer parameters without weight prefetch."""
    axis = self._param_scan_axis
    graphdef, params, rest = nnx.split(self, nnx.Param, ...)
    params = jax.tree.map(lambda x: jnp.moveaxis(x, min(axis, x.ndim - 1), 0), params)
    params = _strip_layer_axis(params, axis)
    stacked_rest = rest
    rest = _strip_layer_axis(rest, 0)

    remat_cfg = getattr(self, "remat", None)
    remat_pol = (
        m3_core_remat.scan_safe_policy(remat_cfg) if self.num_layers == 1 else m3_core_remat.policy_callable(remat_cfg)
    )

    mro = type(self).__mro__
    layer_cls = mro[mro.index(ScannedLayers) + 1]
    filtered_kw = _filter_layer_kwargs(layer_cls, kwargs)
    traced_kw = {k: v for k, v in filtered_kw.items() if isinstance(v, jax.Array)}
    static_kw = {k: v for k, v in filtered_kw.items() if k not in traced_kw}

    def _layer_step(carry_in, layer_params, layer_rest, dyn_kw):
      layer = nnx.merge(graphdef, layer_params, layer_rest)
      # The layer class's `__call__`: next in the MRO after this mixin.
      carry_out = super(ScannedLayers, layer).__call__(carry_in, **dyn_kw, **static_kw)
      _, _, new_rest = nnx.split(layer, nnx.Param, ...)
      return carry_out, new_rest

    if remat_pol is None:

      def _unremat_body(carry_in, xs):
        layer_params, layer_rest = xs
        return _layer_step(carry_in, layer_params, layer_rest, traced_kw)

      carry, new_rest = jax.lax.scan(_unremat_body, carry, (params, rest), length=self.num_layers)
    else:
      # Inside `jax.lax.scan`, the loop boundary prevents cross-step CSE (and the trip-count-one
      # barrier preserves that boundary when `num_layers == 1`), matching `should_prevent_cse_in_remat`.
      # Passing `prevent_cse=True` inside `scan` inserts optimization barriers that pin conflicting
      # layouts on pinned-host (`S(5)`) dynamic-update-slice buffers under `minimal_offloaded`.
      step_fn = jax.checkpoint(_layer_step, policy=remat_pol, prevent_cse=False)

      def body(carry_in, xs):
        layer_params, layer_rest = xs
        return step_fn(carry_in, layer_params, layer_rest, traced_kw)

      with m3_core_remat.trip_count_one_scan_barrier(self.num_layers == 1):
        carry, new_rest = jax.lax.scan(body, carry, (params, rest), length=self.num_layers)
    if jax.tree.leaves(new_rest):
      # Restore the stacked metadata stripped for the body.
      new_rest = jax.tree.map(
          lambda original, updated: original.replace(updated[...]),
          stacked_rest,
          new_rest,
          is_leaf=_is_variable,
      )
      nnx.update(self, new_rest)
    return carry


@functools.cache
def _scanned_class(layer_cls: type[nnx.Module]) -> type[ScannedLayers]:
  """Cache the path-transparent wrapper type so runs share graphdefs and JIT caches."""
  return type(f"Scanned{layer_cls.__name__}", (ScannedLayers, layer_cls), {})


def scan_run(
    layers: Sequence[nnx.Module],
    *,
    param_scan_axis: int,
    remat: Any = None,
    fsdp_prefetch: Any = None,
) -> ScannedLayers:
  """Stacks `layers` (all of one class) into a `Scanned<Layer>` instance."""
  if not layers:
    raise ValueError("Cannot scan an empty run of layers.")
  return _scanned_class(type(layers[0]))(
      layers, param_scan_axis=param_scan_axis, remat=remat, fsdp_prefetch=fsdp_prefetch
  )


def _identical_runs(layers: Sequence[nnx.Module]) -> list[list[nnx.Module]]:
  """Splits `layers` into maximal consecutive runs sharing one graphdef."""
  runs: list[list[nnx.Module]] = []
  last_graphdef = None
  for layer in layers:
    graphdef = nnx.graphdef(layer)
    if runs and graphdef == last_graphdef:
      runs[-1].append(layer)
    else:
      runs.append([layer])
    last_graphdef = graphdef
  return runs


def scan_layers(layers: nnx.Sequential, *, param_scan_axis: int) -> nnx.Module:
  """Returns the scanned replacement for one `nnx.Sequential` container.

  One run of identical layers becomes a single `ScannedLayers`. Several runs
  become an `nnx.Sequential` of `ScannedLayers`, one per run.
  """
  prior_remat = getattr(layers, "remat", None)
  prior_prefetch = getattr(layers, "fsdp_prefetch", None)
  # `.layers` rather than iterating the container: `nnx.Sequential` is only iterable from Flax 0.12.12.
  runs = _identical_runs(list(layers.layers))
  scanned = []
  for run in runs:
    if isinstance(run[0], ScannedLayers):
      for item in run:
        if prior_remat is not None and getattr(item, "remat", None) is None:
          item.remat = prior_remat
        if prior_prefetch is not None and getattr(item, "fsdp_prefetch", None) is None:
          item.fsdp_prefetch = prior_prefetch
      scanned.extend(run)
      continue
    scanned.append(scan_run(run, param_scan_axis=param_scan_axis, remat=prior_remat, fsdp_prefetch=prior_prefetch))
  if len(scanned) == 1:
    return scanned[0]
  return nnx.Sequential(*scanned)


def _replace_child(model: nnx.Module, path: tuple, replacement: nnx.Module) -> None:
  parent: Any = model
  for key in path[:-1]:
    parent = parent[key] if isinstance(key, int) or isinstance(parent, MutableMapping) else getattr(parent, key)
  key = path[-1]
  if isinstance(key, int) or isinstance(parent, MutableMapping):
    parent[key] = replacement
  else:
    setattr(parent, key, replacement)


def apply_scan(model: nnx.Module, *, param_scan_axis: int) -> nnx.Module:
  """Replaces every `nnx.Sequential` in `model` with its scanned form, in place.

  Raises for models whose class sets `supports_scan = False` (e.g. Qwen3-VL, whose DeepStack injects visual features
  between individual decoder layers).
  """
  if not getattr(type(model), "supports_scan", True):
    raise ValueError(f"m3 {type(model).__name__} does not support layer scanning. Set scan_layers=false.")
  containers = [
      (path, node)
      for path, node in nnx.iter_graph(model)
      if isinstance(node, nnx.Sequential) and not getattr(node, "_is_pipelined", False)
  ]
  for path, container in containers:
    replacement = scan_layers(container, param_scan_axis=param_scan_axis)
    if not path:
      model = replacement
    else:
      _replace_child(model, path, replacement)
  return model


def maybe_apply_scan(model: nnx.Module, config) -> nnx.Module:
  """Scans the model's layers when `config.scan_layers` is set (see `apply_scan`)."""
  if not config.scan_layers:
    return model
  return apply_scan(model, param_scan_axis=config.param_scan_axis)


def _place_array(value: Any, like: Any) -> Any:
  """Places `value` with `like.sharding` when it is a `NamedSharding` and not already placed there."""
  sharding = getattr(like, "sharding", None)
  if isinstance(sharding, NamedSharding) and getattr(value, "sharding", None) != sharding:
    return jax.device_put(value, sharding)
  return value


def _get_path(tree: dict, path: tuple) -> Any:
  for key in path:
    tree = tree[key]
  return tree


def _set_path(tree: dict, path: tuple, value: Any) -> None:
  for key in path[:-1]:
    tree = tree[key]
  tree[path[-1]] = value


def _validate_structure(path: tuple, value: Any, like: Any) -> None:
  """Checks key and shape compatibility between a source tree and `unscanned`'s target tree."""
  if isinstance(like, dict):
    if not isinstance(value, dict) or set(value) != set(like):
      got = sorted(map(str, value)) if isinstance(value, dict) else type(value).__name__
      raise ValueError(
          f"Cannot unscan: state at {'/'.join(map(str, path)) or '<root>'} is {got}, but the unscanned model "
          f"has {sorted(map(str, like))}."
      )
    for key in like:
      _validate_structure(path + (key,), value[key], like[key])
    return
  if tuple(value.shape) != tuple(like.shape):
    raise ValueError(
        f"Cannot unscan: {'/'.join(map(str, path))} has shape {tuple(value.shape)}, but the unscanned model "
        f"expects {tuple(like.shape)}."
    )


def _unstack_leaf_into_layers(
    leaf_path: tuple,
    var: nnx.Variable,
    param_scan_axis: int,
    num_layers: int,
    layer_targets: Sequence[dict],
    layer_outputs: Sequence[dict],
    *,
    free_source: bool,
) -> None:
  """Slices one stacked variable leaf into per-layer targets, placing each slice before freeing the source."""
  axis = _stack_axis(var, param_scan_axis, stacked=True)
  stacked = var[...]
  for index in range(num_layers):
    like = _get_path(layer_targets[index], leaf_path)
    sliced = jnp.take(stacked, index, axis=axis)
    _set_path(layer_outputs[index], leaf_path, _place_array(sliced, like))
  if free_source and isinstance(stacked, jax.Array) and not stacked.is_deleted():
    stacked.delete()


def unscan(model: nnx.Module, unscanned: nnx.Module, *, free_source: bool = False) -> nnx.Module:
  """Moves the state of a scanned `model` into `unscanned`, its unscanned twin; returns `unscanned`.

  The inverse of `apply_scan` for drivers that run layers one by one, such as
  vLLM serving, where every layer reads and writes its own KV cache: a scanned
  checkpoint is restored into the scanned model, then unstacked once here
  rather than sliced out of the stack on every step.

  `unscanned` is the same model built without the scan transform; an abstract
  one (`nnx.eval_shape`) is enough, and costs no memory. Each `ScannedLayers`
  in `model` must sit where `unscanned` has an `nnx.Sequential`, either
  replacing it (one run of identical layers) or as one of the runs inside it.
  Arrays are placed with the sharding `unscanned` declares for them. When
  `free_source=True`, each stacked source buffer is deleted as soon as its
  per-layer slices are placed, keeping peak memory near one copy of the weights.

  Raises:
    ValueError: If the two models' layer stacks do not line up.
  """
  containers = [(path, node) for path, node in nnx.iter_graph(model) if isinstance(node, ScannedLayers)]
  target = nnx.to_pure_dict(nnx.state(unscanned))
  new_state = nnx.to_pure_dict(nnx.state(model))

  # Group scanned runs by their owning stack path and validate every target slot before slicing or freeing.
  runs_by_stack: dict[tuple, list[ScannedLayers]] = {}
  for path, container in containers:
    # A run inside an `nnx.Sequential` of runs lives at `<stack>/layers/<run>`; a lone run replaces the stack.
    in_runs = len(path) >= 2 and path[-2] == "layers" and isinstance(path[-1], int)
    stack_path = path[:-2] if in_runs else path
    runs_by_stack.setdefault(stack_path, []).append(container)

  for stack_path, runs in runs_by_stack.items():
    # Build shape-only placeholders so structure and shapes are validated before mutating or freeing buffers.
    placeholder_layers: dict[int, Any] = {}
    offset = 0
    for run in runs:
      axis = run._param_scan_axis  # pylint: disable=protected-access
      run_state = nnx.state(run)
      layer_shape_tree = nnx.to_pure_dict(
          jax.tree.map(
              lambda v, axis=axis: jax.ShapeDtypeStruct(
                  v.shape[: _stack_axis(v, axis, stacked=True)] + v.shape[_stack_axis(v, axis, stacked=True) + 1 :],
                  v.dtype,
              ),
              run_state,
              is_leaf=_is_variable,
          )
      )
      for i in range(run.num_layers):
        placeholder_layers[offset + i] = layer_shape_tree
      offset += run.num_layers
    _set_path(new_state, stack_path, {"layers": placeholder_layers})
  _validate_structure((), new_state, target)

  # Place non-scanned leaves directly; skip stacked stacks (populated leaf-by-leaf below).
  stack_paths = set(runs_by_stack)

  def _place_non_scanned(path, value, like):
    if path in stack_paths:
      return {"layers": {}}
    if isinstance(like, dict):
      return {key: _place_non_scanned(path + (key,), value[key], like[key]) for key in like}
    return _place_array(value, like)

  placed_state = _place_non_scanned((), new_state, target)

  # Unstack and place each scanned variable leaf directly into its per-layer targets, freeing source buffers
  # as each leaf finishes when `free_source=True`.
  for stack_path, runs in runs_by_stack.items():
    target_layers = _get_path(target, stack_path)["layers"]
    out_layers = _get_path(placed_state, stack_path)["layers"]
    offset = 0
    for run in runs:
      axis = run._param_scan_axis  # pylint: disable=protected-access
      run_state = nnx.state(run)
      slice_targets = [target_layers[offset + i] for i in range(run.num_layers)]
      slice_outputs = [jax.tree.map(lambda _: None, t) for t in slice_targets]
      for leaf_path, var in nnx.to_flat_state(run_state):
        _unstack_leaf_into_layers(
            leaf_path, var, axis, run.num_layers, slice_targets, slice_outputs, free_source=free_source
        )
      for i, layer_out in enumerate(slice_outputs):
        out_layers[offset + i] = layer_out
      offset += run.num_layers

  nnx.update(unscanned, placed_state)
  return unscanned
