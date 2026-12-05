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

"""The NNX Unified TrainState."""

import collections
import math
from typing import Any

from flax import nnx
from flax.nnx import variablelib
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding

from maxtext.utils import max_logging


class TrainStateNNX(nnx.Module):
  """A unified container for NNX models and optimizers.

  This replaces Linen's TrainState for checkpointing.

  Linen TrainState pytree:
    {"params": {...}, "opt_state": {}...}
  TrainStateNNX state pytree:
    {"model": {...}, "optimizer": {"opt_state": {...}}}
  """

  def __init__(
      self,
      model: nnx.Module,
      optimizer: nnx.Optimizer | None,
  ):
    self.model = model
    self.optimizer = optimizer

  def apply_gradients(self, grads: Any, stochastic_rounding_seed: int | None = None, **kwargs):
    """Mimics the Linen apply_gradients function.

    Updates the optimizer state, applies updates to parameters, and increments
    the step counter. Only updates `self.model`. Extra kwargs (e.g. loss/grad_norm
    for the skip-step-on-spikes optimizer) are forwarded to the optax update.
    With `stochastic_rounding_seed` set, bf16 parameters are updated with stochastic
    rounding seeded from it; None keeps round-to-nearest.
    """
    if self.optimizer is None:
      raise RuntimeError(
          "Cannot call apply_gradients on a TrainStateNNX initialized without"
          " an optimizer. This usually happens when the state was created for"
          " inference only."
      )
    if stochastic_rounding_seed is None:
      return self.optimizer.update(self.model, grads, **kwargs)
    return _update_with_stochastic_rounding(self.optimizer, self.model, grads, stochastic_rounding_seed, **kwargs)


_STOCHASTIC_ROUNDING_STREAM = 0x5EED


def stochastic_round_to(x: jax.Array, dtype, key: jax.Array) -> jax.Array:
  """Unbiased stochastic rounding of an f32 array to bf16 (other dtypes: plain cast)."""
  if jnp.dtype(dtype) != jnp.bfloat16:
    return x.astype(dtype)
  x = x.astype(jnp.float32)
  bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
  noise = jax.random.bits(key, x.shape, jnp.uint32) & jnp.uint32(0xFFFF)
  # Adding uniform noise below the bf16 mantissa to the magnitude bits, then truncating, rounds |x| up with
  # probability (dropped bits / 2^16): E[round(x)] = x. Sign-magnitude makes this correct for both signs.
  rounded = (bits + noise) & jnp.uint32(0xFFFF0000)
  out = jax.lax.bitcast_convert_type(rounded, jnp.float32)
  # Non-finite inputs, and a round-up past the largest bf16, fall back to round-to-nearest.
  out = jnp.where(jnp.isfinite(out), out, x)
  return out.astype(jnp.bfloat16)


def _update_with_stochastic_rounding(optimizer, model, grads, seed, **kwargs):
  """Runs nnx.Optimizer.update, then re-applies its updates in f32 with stochastic rounding into bf16 params.

  optimizer.update advances the optimizer state and step exactly as usual and returns the updates; only the
  parameter write is redone, from a snapshot of the parameters taken before the update.
  """
  graph = getattr(optimizer, "graph", None)
  # Snapshot of the parameters before the update (plain arrays, so the update below does not change them).
  old_params = nnx.as_pure(nnx.state(model, optimizer.wrt, graph=graph))
  step = jnp.asarray(optimizer.step[...]).astype(jnp.uint32)
  # Standard optimizer update: advances optimizer state and step, returns the updates (param write redone below).
  updates = optimizer.update(model, grads, **kwargs)
  # A stream of its own (tagged), so it never repeats the weight-init draws of the same seed.
  key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed), _STOCHASTIC_ROUNDING_STREAM), step)
  leaves, treedef = jax.tree.flatten(old_params)
  # One independent subkey per parameter, in the params' tree structure, so no two parameters share rounding noise.
  keys = treedef.unflatten(list(jax.random.split(key, max(len(leaves), 1))[: len(leaves)]))

  def _apply(p, u, k):
    if u is None:
      return p
    return stochastic_round_to(p.astype(jnp.float32) + u.astype(jnp.float32), p.dtype, k)

  nnx.update(model, jax.tree.map(_apply, old_params, updates, keys))
  return updates


# On-disk checkpoint format.
#
# A run saves in the same on-disk layout that Linen used, so old and new checkpoints are
# interchangeable. The NNX state pure dict differs from Linen's in three ways, all
# reshaped below at save time:
#   1. top-level keys: {model, optimizer:{step, opt_state}} -> {params:{params:...}, step, opt_state}
#   2. weights: model/... -> params/params/... (Linen `params` collection)
#   3. opt_state: int-keyed dict (empty entries skipped) -> list with None for EmptyState,
#      and mu/nu wrapped under the `params` collection
# Persistent NNX state Linen's params/opt_state/step layout can't hold -- rngs/dropout,
# batch stats, and any custom non-Param variable -- is split out by Variable type and stored
# under an `nnx_aux` subtree of `items` (see `to_checkpoint_dict`), so it survives a resume
# instead of resetting.

_NNX_RNG_STATE_KEYS = ("rngs", "dropout")


def _cast_step(step, dtype):
  """Casts the step's dtype, handling both concrete arrays and abstract ShapeDtypeStruct.

  NNX stores step as uint32 and Linen as int32; this also runs on the abstract
  (SDS) state when building a restore target, so it can't assume concrete
  values.
  """
  if isinstance(step, jax.ShapeDtypeStruct):
    return jax.ShapeDtypeStruct(step.shape, dtype, sharding=getattr(step, "sharding", None))
  sharding = getattr(step, "sharding", None)
  if isinstance(sharding, NamedSharding) and getattr(sharding, "memory_kind", None) == "pinned_host":
    out_sharding = sharding if dtype == jnp.uint32 else sharding.with_memory_kind("device")
    return jax.jit(lambda x: jnp.asarray(x, dtype=dtype), in_shardings=sharding, out_shardings=out_sharding)(step)
  return jnp.asarray(step, dtype=dtype)


def _strip_rng_state(tree):
  """Removes the NNX-only 'rngs'/'dropout' subtrees that Linen doesn't carry.

  Subtrees that become empty after stripping are dropped too, so the result has
  no keys Linen wouldn't also have.
  """
  if not isinstance(tree, dict):
    return tree
  out = {}
  for k, v in tree.items():
    if k in _NNX_RNG_STATE_KEYS:
      continue
    stripped = _strip_rng_state(v)
    if isinstance(stripped, dict) and not stripped:
      continue
    out[k] = stripped
  return out


def _wrap_mu_nu_with_params(state):
  """Wraps mu/nu under an inner 'params' key (the Linen collection)."""
  if not isinstance(state, dict):
    return state
  return {k: {"params": v} if k in ("mu", "nu") and isinstance(v, dict) else v for k, v in state.items()}


def _as_chain_index(key):
  """Returns the int index for an int or digit-string key, else None."""
  if isinstance(key, int):
    return key
  if isinstance(key, str) and key.isdigit():
    return int(key)
  return None


def _opt_state_to_linen(opt_state):
  """Reshapes the NNX opt_state to Linen's on-disk layout.

  A chain (optax.adamw) is an int-keyed dict -> list-with-None. An un-chained
  optimizer (adam_pax) is flat (count/mu/nu) and stays a dict.
  """
  if not isinstance(opt_state, dict):
    return opt_state
  indices = [_as_chain_index(k) for k in opt_state.keys()]
  if not indices or any(i is None for i in indices):
    return _wrap_mu_nu_with_params(opt_state)
  chain = [None] * (max(indices) + 1)
  for key, idx in zip(opt_state.keys(), indices):
    chain[idx] = _wrap_mu_nu_with_params(opt_state[key])
  return chain


def to_linen_checkpoint_dict(nnx_pure_dict):
  """Reshapes a TrainStateNNX pure dict ({model, optimizer}) into the Linen on-disk layout."""
  if not isinstance(nnx_pure_dict, dict):
    return nnx_pure_dict
  result = {}
  if "model" in nnx_pure_dict:
    result["params"] = {"params": _strip_rng_state(nnx_pure_dict["model"])}
  optimizer = nnx_pure_dict.get("optimizer")
  if isinstance(optimizer, dict):
    if "step" in optimizer:
      # NNX stores step as uint32; Linen uses int32.
      result["step"] = _cast_step(optimizer["step"], jnp.int32)
    if "opt_state" in optimizer:
      result["opt_state"] = _opt_state_to_linen(optimizer["opt_state"])
  return result


def _strip_mu_nu_params(state):
  """Inverse of `_wrap_mu_nu_with_params`: removes the inner 'params' wrap from mu/nu."""
  if not isinstance(state, dict):
    return state
  return {
      k: (v["params"] if k in ("mu", "nu") and isinstance(v, dict) and "params" in v else v) for k, v in state.items()
  }


def _opt_state_from_linen(opt_state):
  """Inverse of `_opt_state_to_linen`: Linen layout -> NNX opt_state.

  A chain (optax.adamw) is a list -> int-keyed dict. An un-chained state (adam_pax:
  `{count, mu, nu}`) stays flat -- re-wrapping it under a `0` index would not line
  up with the model's opt_state.
  """
  if isinstance(opt_state, list):
    return {i: _strip_mu_nu_params(e) for i, e in enumerate(opt_state) if isinstance(e, dict)}
  if not isinstance(opt_state, dict):
    return opt_state
  return _strip_mu_nu_params(opt_state)


def from_linen_checkpoint_dict(linen_pure_dict):
  """Inverse of `to_linen_checkpoint_dict`: Linen on-disk layout -> NNX layout.

  Doesn't restore NNX-only rngs/dropout (absent from Linen); callers fill those.
  """
  if not isinstance(linen_pure_dict, dict):
    return linen_pure_dict
  result = {}
  params = linen_pure_dict.get("params")
  if isinstance(params, dict) and "params" in params:
    result["model"] = params["params"]
  elif params is not None:
    result["model"] = params
  optimizer = {}
  if "step" in linen_pure_dict:
    # Linen stores step as int32; NNX uses uint32.
    optimizer["step"] = _cast_step(linen_pure_dict["step"], jnp.uint32)
  if "opt_state" in linen_pure_dict:
    optimizer["opt_state"] = _opt_state_from_linen(linen_pure_dict["opt_state"])
  if optimizer:
    result["optimizer"] = optimizer
  return result


def _split_checkpoint_components(state: nnx.State):
  """Partitions an nnx.State by Variable type into `(linen_state, aux, ephemeral, custom_model)`."""
  params, rng_state, batch_stats, caches, intermediates, rest = nnx.split_state(
      state, nnx.Param, nnx.RngState, nnx.BatchStat, nnx.Cache, nnx.Intermediate, ...
  )
  optimizer = nnx.State({"optimizer": rest["optimizer"]}) if "optimizer" in rest else nnx.State({})
  custom_model = rest["model"] if "model" in rest else nnx.State({})
  custom = nnx.State({"model": custom_model}) if "model" in rest else nnx.State({})
  linen_state = nnx.merge_state(params, optimizer)
  aux = nnx.merge_state(rng_state, batch_stats, custom)
  ephemeral = nnx.merge_state(caches, intermediates)
  return linen_state, aux, ephemeral, custom_model


def split_for_checkpoint(state: nnx.State):
  """Partitions an nnx.State by its on-disk destination.

  Named by on-disk destination. Returns `(linen_state, aux, ephemeral)`:
    linen_state: trainable weights (nnx.Param) and the optimizer -> Linen params/opt_state/step.
      Its model side is pure nnx.Param, so it maps to the Linen `params` collection cleanly.
    aux:         rngs/dropout, batch stats, and any other persistent model variable (e.g. a
      frozen routing table) -> nnx_aux.
    ephemeral:   caches and intermediates, which are recomputed and so are not checkpointed.

  The type-based catch-all `rest` mixes the optimizer (under "optimizer") with any custom
  persistent variable (under "model"); they route to different places, so they're split apart
  here. Grouping by the ephemeral types rather than whitelisting nnx.Param means a new Variable
  subclass persists (via `aux`) instead of being silently dropped. Save and restore must
  partition identically, so both go through here.
  """
  linen_state, aux, ephemeral, _ = _split_checkpoint_components(state)
  return linen_state, aux, ephemeral


def to_checkpoint_dict(state: nnx.State | nnx.Module):
  """Reshapes an nnx.State into the on-disk checkpoint layout.

  Weights (nnx.Param) map to the Linen `params` collection and the optimizer to
  opt_state/step, so NNX and Linen checkpoints stay interchangeable. Everything else that
  must persist -- rngs/dropout, batch stats, and any custom variable -- goes under an `nnx_aux`
  subtree. Works on a concrete state (save) or an abstract state (restore target).
  """
  if isinstance(state, nnx.Module):
    state = nnx.state(state)
  linen_state, aux_state, _ = split_for_checkpoint(state)
  pure = linen_state.to_pure_dict()
  linen_dict = to_linen_checkpoint_dict({"model": pure.get("model", {}), "optimizer": pure.get("optimizer", {})})
  aux = aux_state.to_pure_dict()
  if aux:
    linen_dict["nnx_aux"] = aux
  return linen_dict


def to_checkpoint_dict_for_save(state: nnx.State | nnx.Module):
  """Like `to_checkpoint_dict`, plus `params/<col>` copies of custom model variables for params-only loaders.

  Full-state training resume already restores persistent custom non-Param model variables (e.g.
  `MoEBiasVar`) from `nnx_aux` via `split_for_checkpoint`. Params-only loaders
  (`load_params_from_path`, `from_pretrained`) only read the Linen `params` subtree, so mirroring
  each custom collection from the same `_split_checkpoint_components` partition under `params/<col>`
  keeps save and restore in sync without altering `to_checkpoint_dict` (which also builds restore
  targets).
  """
  if isinstance(state, nnx.Module):
    state = nnx.state(state)
  linen_state, aux_state, _, custom_model = _split_checkpoint_components(state)
  pure = linen_state.to_pure_dict()
  linen_dict = to_linen_checkpoint_dict({"model": pure.get("model", {}), "optimizer": pure.get("optimizer", {})})
  aux = aux_state.to_pure_dict()
  if aux:
    linen_dict["nnx_aux"] = aux
  custom_collections: dict[str, dict[tuple[Any, ...], Any]] = collections.defaultdict(dict)
  for path_tuple, leaf in nnx.to_flat_state(custom_model):
    if isinstance(leaf, nnx.Variable):
      col = variablelib.variable_name_from_type(leaf.type, allow_register=True)
      if col != "params":
        custom_collections[col][tuple(path_tuple)] = leaf.get_value()
  if custom_collections and isinstance(linen_dict.get("params"), dict):
    for col, col_flat in custom_collections.items():
      linen_dict["params"][col] = nnx.traversals.unflatten_mapping(col_flat)
  return linen_dict


def apply_checkpoint_aux(aux_state: nnx.State, nnx_aux: dict[str, Any]) -> None:
  """Fills `aux_state` from a checkpoint's `nnx_aux`, skipping entries it no longer has.

  `split_for_checkpoint` routes every persistent non-Param variable to `nnx_aux`, so a
  checkpoint carries whatever RNG streams, batch stats and custom variables the model held
  when it was written. A model that has since stopped holding one of them -- a module that
  no longer keeps an `nnx.Rngs`, say -- would otherwise fail the resume outright with
  "key in pure_dict not available in state".

  Restore is already tolerant in the other direction: an entry the checkpoint lacks keeps
  its fresh init value. This makes it tolerant both ways. Only `nnx_aux` is filtered;
  weights still go through `replace_by_pure_dict` directly, so a genuinely missing weight
  keeps raising.
  """
  present = {tuple(path) for path, _ in nnx.to_flat_state(aux_state)}
  flat = nnx.traversals.flatten_mapping(nnx_aux)
  kept = {path: value for path, value in flat.items() if path in present}
  dropped = [path for path in flat if path not in present]
  if dropped:
    # Log the paths, not just a count: skipping an RNG stream a module stopped holding
    # is routine, but skipping a batch stat or a custom variable means the model and the
    # checkpoint have genuinely diverged, and that should be visible in the log.
    shown = ", ".join("/".join(str(k) for k in path) for path in sorted(dropped)[:20])
    more = f" (+{len(dropped) - 20} more)" if len(dropped) > 20 else ""
    max_logging.log(f"Skipping {len(dropped)} nnx_aux entries absent from this model: {shown}{more}")
  if kept:
    nnx.replace_by_pure_dict(aux_state, nnx.traversals.unflatten_mapping(kept))


_GIB_BYTES = 1 << 30


def _path_to_key_tuple(path: tuple[Any, ...]) -> tuple[Any, ...]:
  """Normalizes a JAX tree path or Flax flat-state path into raw key primitives."""
  out = []
  for entry in path:
    if hasattr(entry, "key"):
      out.append(entry.key)
    elif hasattr(entry, "idx"):
      out.append(entry.idx)
    elif hasattr(entry, "name"):
      out.append(entry.name)
    else:
      out.append(entry)
  return tuple(out)


def _per_device_leaf_bytes(aval: Any, sharding: Any) -> int:
  """Computes per-device byte footprint of an optimizer state leaf (0 for scalars)."""
  shape = getattr(aval, "shape", ())
  dtype = getattr(aval, "dtype", None)
  if dtype is None or len(shape) == 0:
    return 0
  shard_shape_fn = getattr(sharding, "shard_shape", None)
  shard_shape = shard_shape_fn(shape) if callable(shard_shape_fn) else shape
  return int(math.prod(int(d) for d in shard_shape)) * int(jnp.dtype(dtype).itemsize)


def device_resident_optimizer_mask(
    opt_tree: Any,
    opt_sharding_tree: Any,
    device_resident_gib: float,
) -> tuple[Any, list[tuple[str, int]], int, int]:
  """Builds a boolean residency mask and ordered selection summary for `opt_tree`.

  Candidate non-scalar leaves are sorted deterministically by `(-per_device_bytes, canonical_path)`
  so every SPMD process/host makes identical `device` vs `pinned_host` placement decisions across
  both `pre_train` and `MaxTextTrainingEngine`.

  Args:
    opt_tree: Optimizer state PyTree (concrete arrays or abstract `ShapeDtypeStruct`s).
    opt_sharding_tree: Matching sharding PyTree used to compute per-device shard sizes.
    device_resident_gib: Per-device HBM budget in GiB (`>= 0`).

  Returns:
    `(mask_tree, chosen, resident_bytes_per_device, offloaded_bytes_per_device)` where
    `mask_tree` mirrors `opt_tree` with `True` for device-resident leaves and `False` for
    host-offloaded leaves, and `chosen` lists `(jax_keystr, per_device_bytes)` in the greedy
    selection order `(-per_device_bytes, canonical_path)`.
  """
  gib = float(device_resident_gib)
  if not math.isfinite(gib) or gib < 0.0:
    raise ValueError(f"device_resident_gib must be a finite number >= 0, got {device_resident_gib}.")
  budget_bytes = int(gib * _GIB_BYTES) if gib > 0.0 else 0
  aval_leaves, treedef = jax.tree_util.tree_flatten_with_path(opt_tree)
  sharding_leaves, _ = jax.tree_util.tree_flatten_with_path(opt_sharding_tree)
  sharding_by_key = {_path_to_key_tuple(p): s for p, s in sharding_leaves}

  candidates: list[tuple[int, str, int, str]] = []
  total_bytes = 0
  for idx, (aval_path, aval) in enumerate(aval_leaves):
    key_tuple = _path_to_key_tuple(aval_path)
    sharding = sharding_by_key.get(key_tuple, getattr(aval, "sharding", None))
    leaf_bytes = _per_device_leaf_bytes(aval, sharding)
    total_bytes += leaf_bytes
    if leaf_bytes > 0:
      canonical_path = "/".join(f"{type(k).__name__}:{k}" for k in key_tuple)
      candidates.append((leaf_bytes, canonical_path, idx, jax.tree_util.keystr(aval_path)))

  candidates.sort(key=lambda item: (-item[0], item[1]))
  mask_flat = [False] * len(aval_leaves)
  chosen: list[tuple[str, int]] = []
  resident_bytes = 0
  for leaf_bytes, _, idx, path_str in candidates:
    if resident_bytes + leaf_bytes <= budget_bytes:
      mask_flat[idx] = True
      chosen.append((path_str, leaf_bytes))
      resident_bytes += leaf_bytes

  return jax.tree.unflatten(treedef, mask_flat), chosen, resident_bytes, total_bytes - resident_bytes


def partition_optimizer_memory_shardings(
    abstract_state: nnx.State,
    state_mesh_shardings: nnx.State,
    device_resident_gib: float,
) -> nnx.State:
  """Partitions optimizer `NamedSharding`s between HBM (`device`) and `pinned_host` under a GiB budget."""
  resident_mask, chosen, resident_bytes, offloaded_bytes = device_resident_optimizer_mask(
      abstract_state.optimizer,
      state_mesh_shardings.optimizer,
      device_resident_gib=device_resident_gib,
  )
  max_logging.log(
      f"optimizer_device_resident_gib={device_resident_gib:.3f}: keeping {len(chosen)} optimizer leaves "
      f"({resident_bytes / _GIB_BYTES:.3f} GiB/device) on HBM and offloading "
      f"{offloaded_bytes / _GIB_BYTES:.3f} GiB/device to pinned_host."
  )
  state_mesh_shardings.optimizer = jax.tree.map(
      lambda sharding, keep: sharding.with_memory_kind("device" if keep else "pinned_host"),
      state_mesh_shardings.optimizer,
      resident_mask,
  )
  return state_mesh_shardings
