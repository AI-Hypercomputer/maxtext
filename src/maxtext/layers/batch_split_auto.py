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

"""Batch-split regions derived automatically from a layer's own `__call__`.

While the batch-split engine traces one scanned unit (a decoder layer, or one sub-layer of a block) at
microbatch shape, `moe.RoutedMoE.__call__` emits a boundary instead of running inline: a `jax.jit` call
named `maxtext_bs_moe_<k>` whose body is the regular MoE call. The boundary takes the RoutedMoE state
explicitly (`nnx.split` -> pure function -> changed state returned as outputs), so RNG draws and sows inside
the MoE never leak tracers. The traced jaxpr is then split at the boundary into three regions:

  A: everything the routed-MoE inputs depend on (attention, norms, router inputs, ...),
  S: work that neither feeds the MoE nor depends on it (e.g. the shared expert),
  P: everything downstream of the routed output (residual, post-norms, layer scalars, ...).

The engine runs A, S and P around `RoutedMoE.batch_split_{route,dispatch,experts,combine}`, so model files
need no batch-split code. Anything the partition cannot prove equivalent raises `AutoFallback` with a
reason code; the caller logs it and runs the regular scan.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import hashlib
import importlib
import inspect
import math
import re
from typing import Any, Callable

from flax import errors as flax_errors
from flax import nnx
import jax
import jax.extend.core as jex
import jax.numpy as jnp
from maxtext.common.common_types import DecoderBlockType, MODEL_MODE_TRAIN
from maxtext.layers import te_fp8_dense
import numpy as np

MARKER_PREFIX = "maxtext_bs_moe_"
_TRACE = contextvars.ContextVar("maxtext_batch_split_trace", default=None)

_INLINE_PRIMS = frozenset({"jit", "pjit", "closed_call", "core_call"})
_REMAT_PRIMS = frozenset({"remat2", "checkpoint", "remat"})
_PASSTHROUGH_PRIMS = frozenset({"name", "copy", "copy_p", "sharding_constraint", "reshard", "mesh_cast"})
_RNG_PATH_RE = re.compile(r"\['rngs'\]\[.*\]\['(count|key)'\]")
_ADDR_RE = re.compile(r" at 0x[0-9a-fA-F]+|0x[0-9a-fA-F]+")

# Decoder-layer call arguments whose leading axis is the batch axis (split per microbatch).
BATCH_MAJOR_ARGS = frozenset(
    {"decoder_segment_ids", "decoder_positions", "decoder_input_tokens", "bidirectional_mask", "segment_ids", "positions"}
)
# Call arguments that are never split (shared by both microbatches).
BROADCAST_ARGS = frozenset(
    {"deterministic", "model_mode", "previous_chunk", "slot", "page_state", "kv_cache", "attention_metadata", "layer_idx"}
)
# RoutedMoE inputs the RoutedMoE batch-split API consumes today.
_SUPPORTED_MOE_INPUTS = frozenset({"inputs", "gate_inputs", "input_ids", "token_mask"})


# RoutedMoE-internal diagnostics sown on the regular path, with the config predicate that makes them consumed
# without being produced by the batch-split engines. `moe_has_overflow` is produced (ORed across microbatches
# and sown by both engines), so it never triggers a fallback. Metrics whose predicate holds force a loud
# fallback because the batch-split primitives do not emit them yet.
_INNER_METRICS = {
    "moe_has_overflow": lambda _c: False,
    "moe_dropless_fallback": lambda c: getattr(c, "moe_dropless_fallback", None) == "layer",
    "moe_required_rbf": lambda c: bool(getattr(c, "log_required_ragged_buffer_factor", False)),
    "moe_max_load_ratio": lambda c: bool(getattr(c, "moe_log_max_load_ratio", False)),
    "moe_dropped_frac": lambda c: bool(getattr(c, "log_moe_dropped_frac", False)),
}


class AutoFallback(Exception):
  """Raised when a unit cannot be batch-split automatically; `code` is a stable reason code."""

  def __init__(self, code: str, detail: str = ""):
    super().__init__(f"{code}: {detail}" if detail else code)
    self.code = code
    self.detail = detail


# Errors that abstract tracing (`jax.make_jaxpr` / `jax.eval_shape`) raises when a layer, shape, or sharding is not
# supported by a batch-split probe: `TypeError` (including `jax.errors.JAXTypeError` / `ConcretizationTypeError`),
# `ValueError` (shape/divisibility), `NotImplementedError`, and JAX's explicit-sharding `ShardingTypeError` (not
# exported from `jax.errors`, matched by class name in `is_trace_probe_error`). Anything else is a real bug and
# propagates.
TRACE_PROBE_ERRORS = (TypeError, ValueError, NotImplementedError)


def is_trace_probe_error(exc: BaseException) -> bool:
  """Returns True if `exc` is an expected tracing or explicit-sharding probe error."""
  return isinstance(exc, TRACE_PROBE_ERRORS) or any(cls.__name__ == "ShardingTypeError" for cls in type(exc).__mro__)


def active_trace():
  """Returns the active boundary-tracing context, or None (the regular path)."""
  return _TRACE.get()


def uses_te_moe(config) -> bool:
  """Returns whether batch-split uses TransformerEngine MoEBlock (`te_moe_block=True`)."""
  return bool(getattr(config, "te_moe_block", False))


def uses_ragged_a2a(config) -> bool:
  """Returns whether batch-split uses EP ragged all-to-all instead of ring of experts or TE MoE."""
  return (
      bool(getattr(config, "sparse_matmul", False))
      and not bool(getattr(config, "use_ring_of_experts", False))
      and not uses_te_moe(config)
  )


def uses_route_residual(config) -> bool:
  """Returns whether batch-split carries and residualizes per-microbatch routing state across phases."""
  return uses_ragged_a2a(config) or uses_te_moe(config)


def _te_moe_support_reason() -> str | None:
  """Returns an unmet requirement string if TE 3.1 batch-split primitives are unavailable, else None."""
  try:
    mod = importlib.import_module(".batch_split_te_moe", package=__package__)
  except ImportError as exc:
    return f"batch_split_te_moe available ({exc})"
  return mod.check_te_moe_batch_split_supported()


def _is_llama4_decoder_block(config) -> bool:
  block = getattr(config, "decoder_block", None)
  if block == DecoderBlockType.LLAMA4:
    return True
  val = getattr(block, "value", block)
  return isinstance(val, str) and val.lower() == DecoderBlockType.LLAMA4.value


def unsupported_config_reasons(config) -> list[str]:
  """Config conditions required by both batch-split engines; returns the unmet ones (empty if all hold).

  This is the single config guard used at runtime by `batch_split.unsupported_reasons` (homogeneous engine) and
  `batch_split_inhomogeneous` (nested engine), and by `check_config`.
  """
  reqs = {
      "sparse_matmul=True": bool(getattr(config, "sparse_matmul", False)),
      "moe_use_fused_gmm3d=False": not getattr(config, "moe_use_fused_gmm3d", False),
      # The batch-split weight preparation slices the prefused `wi`; the unsliced layout is not supported.
      "moe_unsliced_prefused_wi=False": not (
          getattr(config, "prefuse_moe_weights", False) and getattr(config, "moe_unsliced_prefused_wi", False)
      ),
      "expert_replicas_per_device=0": getattr(config, "expert_replicas_per_device", 0) == 0,
      "num_moe_emb_chunks<=0": getattr(config, "num_moe_emb_chunks", 0) <= 0,
      "num_moe_token_chunks<=1": getattr(config, "num_moe_token_chunks", 1) <= 1,
      # Avoid silently falling through to an unquantized bf16 combine-backward all-gather on SC0.
      "moe_combine_bwd_direct_qarray=False": not getattr(config, "moe_combine_bwd_direct_qarray", False),
      # Batch-split manages its own FSDP weight prefetch and does not implement FP8 weight all-gather yet.
      "prefetch_fsdp_fp8_weights=False (with prefetch_fsdp_weights=True)": not (
          getattr(config, "prefetch_fsdp_weights", False) and getattr(config, "prefetch_fsdp_fp8_weights", False)
      ),
      "record_internal_nn_metrics=False": not getattr(config, "record_internal_nn_metrics", False),
      "dropout_rate=0": getattr(config, "dropout_rate", 0.0) == 0.0,
      "use_random_routing=False": not getattr(config, "use_random_routing", False),
      "moe_ep_prescaled_weights=False": not getattr(config, "moe_ep_prescaled_weights", False),
      # The batch-split experts path sows `moe_has_overflow` (so 'step' replay works) but has no per-layer dropless
      # branch and does not sow the probe metrics below.
      "moe_dropless_fallback!='layer'": getattr(config, "moe_dropless_fallback", None) != "layer",
      "log_required_ragged_buffer_factor=False": not getattr(config, "log_required_ragged_buffer_factor", False),
      "moe_log_max_load_ratio=False": not getattr(config, "moe_log_max_load_ratio", False),
      "log_moe_dropped_frac=False": not getattr(config, "log_moe_dropped_frac", False),
  }
  if uses_te_moe(config):
    te_reason = _te_moe_support_reason()
    if te_reason is not None:
      reqs[te_reason] = False
    moe_routed_output = getattr(config, "moe_routed_output", "remat")
    reqs["moe_routed_output=='remat'"] = getattr(moe_routed_output, "value", moe_routed_output) == "remat"
  if uses_ragged_a2a(config):
    # Llama4 multiplies router scores into the routed inputs before dispatch, so ragged batch-split
    # cannot carry weights separately from the token activations.
    reqs["decoder_block!='llama4'"] = not _is_llama4_decoder_block(config)
    reqs["moe_tc_ragged_3d_dispatch=False"] = not getattr(config, "moe_tc_ragged_3d_dispatch", False)
  return [k for k, ok in reqs.items() if not ok]


def config_enables_batch_split(config) -> bool:
  """Returns True when config-level guards allow batch-split to run (before trace-time layer checks)."""
  if not getattr(config, "enable_batch_split", False):
    return False
  if not getattr(config, "scan_layers", True):
    return False
  if getattr(config, "parameter_memory_host_offload", False):
    return False
  if getattr(config, "quantization", "") == "te_fp8_delayedscaling":
    return False
  return not unsupported_config_reasons(config)


def check_config(config) -> None:
  """Raises AutoFallback if the routed-MoE batch-split primitives do not support `config`."""
  unmet = unsupported_config_reasons(config)
  if unmet:
    raise AutoFallback("unsupported_config", ", ".join(unmet))


def _is_routed_moe(node) -> bool:
  return isinstance(node, nnx.Module) and hasattr(node, "batch_split_route") and hasattr(node, "batch_split_experts")


def has_routed_moe(module) -> bool:
  return any(_is_routed_moe(node) for _, node in nnx.iter_graph(module))


def has_moe_token_chunks(module) -> bool:
  """Returns True if any submodule overrides `num_moe_token_chunks` above 1 (e.g. dropless step retry)."""
  for _, node in nnx.iter_graph(module):
    chunks = getattr(node, "num_moe_token_chunks", None)
    if chunks is not None and chunks > 1:
      return True
  return False


def has_hash_routing(module) -> bool:
  """Returns True if any `RoutedMoE` submodule uses hash routing (`is_hash_routing=True`)."""
  return any(_is_routed_moe(node) and bool(getattr(node, "is_hash_routing", False)) for _, node in nnx.iter_graph(module))


def discover_sublayer_names(block) -> tuple[str, ...] | None:
  """Generic sub-layer discovery for blocks that loop over `layers_<i>` children (no per-model hook)."""
  names = []
  for k in vars(block):
    m = re.fullmatch(r"layers_(\d+)", k)
    if m and isinstance(getattr(block, k), nnx.Module):
      names.append((int(m.group(1)), k))
  if len(names) < 2:
    return None
  return tuple(k for _, k in sorted(names))


class ChildChain(nnx.Module):
  """Runs consecutive sub-layers of a block as one batch-split unit.

  Dense sub-layers ride with the next MoE sub-layer, so every unit has exactly one RoutedMoE call. The children
  are the block's own modules (shared references), called with the block's call arguments in order.
  """

  def __init__(self, children: dict):
    self.child_names = tuple(children)
    for name, child in children.items():
      setattr(self, name, child)

  def __call__(self, inputs, *args, **kwargs):  # pylint: disable=arguments-differ
    y = inputs
    for name in self.child_names:
      out = getattr(self, name)(y, *args, **kwargs)
      y = out[0] if isinstance(out, tuple) else out
    return y


def group_sublayers(block, names):
  """Groups `names` so each group holds exactly one RoutedMoE sub-layer; returns (stages, moe_names) or None.

  Leading dense sub-layers join the following MoE sub-layer (their work lands in region A); trailing dense
  sub-layers join the last MoE sub-layer (region P).
  """
  children = [(n, getattr(block, n)) for n in names]
  is_moe = [has_routed_moe(c) for _, c in children]
  if not any(is_moe):
    return None
  groups, cur = [], []
  for (n, c), m in zip(children, is_moe):
    cur.append((n, c))
    if m:
      groups.append(cur)
      cur = []
  if cur:
    groups[-1].extend(cur)
  stages, moe_names = [], []
  for grp in groups:
    moe_names.append(next(n for n, c in grp if has_routed_moe(c)))
    unit = grp[0][1] if len(grp) == 1 else ChildChain(dict(grp))
    stages.append(nnx.split(unit, nnx.Param, ...))
  return stages, tuple(moe_names)


def _const_key(aval, val):
  arr = np.ascontiguousarray(np.asarray(val))
  if arr.dtype.hasobject:
    return ("const", str(aval), _ADDR_RE.sub("", repr(val)))
  raw = arr.tobytes()
  digest = raw if len(raw) <= 128 else hashlib.sha256(raw).hexdigest()
  return ("const", str(aval), arr.shape, str(arr.dtype), digest)


def _is_noop_slice(e) -> bool:
  if e.primitive.name != "slice" or len(e.invars) != 1 or len(e.outvars) != 1:
    return False
  src, dst = e.invars[0], e.outvars[0]
  if not _is_var(src) or _is_drop(dst) or src.aval.shape != dst.aval.shape:
    return False
  starts = tuple(e.params.get("start_indices", ()))
  strides = e.params.get("strides")
  return all(s == 0 for s in starts) and (strides is None or all(s == 1 for s in strides))


def _is_expand0(e) -> bool:
  """Whether `e` prepends a single size-1 axis 0 without changing values."""
  if len(e.invars) != 1 or len(e.outvars) != 1:
    return False
  src, dst = e.invars[0], e.outvars[0]
  if _is_drop(dst) or src.aval.dtype != dst.aval.dtype:
    return False
  if dst.aval.shape != (1, *src.aval.shape):
    return False
  if e.primitive.name == "broadcast_in_dim":
    return tuple(e.params.get("broadcast_dimensions", ())) == tuple(range(1, len(dst.aval.shape)))
  if e.primitive.name == "reshape":
    return e.params.get("dimensions") is None
  return False


def _is_squeeze0(e) -> bool:
  """Whether `e` removes a leading size-1 axis 0 without changing values."""
  if len(e.invars) != 1 or len(e.outvars) != 1:
    return False
  src, dst = e.invars[0], e.outvars[0]
  if not _is_var(src) or _is_drop(dst) or src.aval.dtype != dst.aval.dtype:
    return False
  if src.aval.shape != (1, *dst.aval.shape):
    return False
  if e.primitive.name == "squeeze":
    return tuple(e.params.get("dimensions", ())) == (0,)
  if e.primitive.name == "reshape":
    return e.params.get("dimensions") is None
  return False


def _scan1_body_and_counts(e):
  """Returns `(jaxpr, consts, num_consts, num_carry)` if `e` is a length-1 scan, else None."""
  if e.primitive.name != "scan" or e.params.get("length") != 1:
    return None
  inner = e.params.get("jaxpr")
  if isinstance(inner, jex.ClosedJaxpr):
    ij, ic = inner.jaxpr, inner.consts
  elif isinstance(inner, jex.Jaxpr):
    ij, ic = inner, list(getattr(inner, "consts", None) or [])
  else:
    return None
  if "num_consts" in e.params and "num_carry" in e.params:
    return ij, ic, int(e.params["num_consts"]), int(e.params["num_carry"])
  ft_in = e.params.get("ft_in")
  elts = getattr(ft_in, "elts", ft_in)
  if elts is not None and len(elts) == 3:
    return ij, ic, len(elts[0]), len(elts[1])
  return None


def _canonical_param_value(v: Any) -> Any:
  """Canonicalizes equation param values, recursively canonicalizing nested `Jaxpr`/`ClosedJaxpr` bodies."""
  if isinstance(v, (jex.ClosedJaxpr, jex.Jaxpr)):
    return canonical_program(v)
  if isinstance(v, tuple):
    return tuple(_canonical_param_value(u) for u in v)
  if isinstance(v, list):
    return [_canonical_param_value(u) for u in v]
  if isinstance(v, dict):
    return sorted((str(k), _canonical_param_value(u)) for k, u in v.items())
  return _ADDR_RE.sub("", str(v))


def canonical_program(closed) -> tuple:
  """Order-canonical, DCE'd form of a ClosedJaxpr (or Jaxpr) for structural equivalence of block vs sub-layer chain.

  Transparently inlines call wrappers (`jit`/`pjit`/`closed_call`), remat wrappers (`remat2`/`checkpoint`),
  and length-1 `scan` wrappers whose `xs` are `x[None]` expansions (as used by per-layer remat helpers),
  recursively canonicalizes nested sub-jaxprs (such as `shard_map` bodies, so cached inner `jit` wrapper
  metadata like `ctx_mesh` cannot cause order-dependent mismatches), and ignores value-preserving passthrough
  primitives (`name`, `sharding_constraint`, `reshard`, `copy`).
  """
  jaxpr, consts = (
      (closed.jaxpr, closed.consts)
      if isinstance(closed, jex.ClosedJaxpr)
      else (closed, list(getattr(closed, "consts", None) or []))
  )
  counter = [0]
  raw_rows: list = []  # (out_tokens, eqn_effects, (name, params_str, in_tokens, out_avals_str))
  expand0: dict[int, Any] = {}  # token -> token before prepending size-1 axis 0

  def fresh():
    counter[0] += 1
    return counter[0]

  def bind_outs(outvars, tokens, scope, *, mark_expand0: bool = False):
    for ov, t in zip(outvars, tokens):
      if _is_drop(ov):
        continue
      if mark_expand0:
        yt = fresh()
        scope[id(ov)] = yt
        expand0[yt] = t
        raw_rows.append(((yt,), (), ("expand0", "", (t,), (str(ov.aval),))))
      else:
        scope[id(ov)] = t

  def walk(jaxpr, consts, scope):
    for cv, c in zip(jaxpr.constvars, consts):
      scope[id(cv)] = _const_key(cv.aval, c)

    def ref(a):
      if not _is_var(a):
        return ("lit", str(a.aval), repr(getattr(a, "val", a)))
      t = scope.get(id(a))
      if t is None:
        t = scope[id(a)] = fresh()
      return t

    for e in jaxpr.eqns:
      name = e.primitive.name
      if _is_passthrough(e) or _is_noop_slice(e):
        if not _is_drop(e.outvars[0]):
          scope[id(e.outvars[0])] = ref(e.invars[0])
        continue
      if _is_squeeze0(e):
        src_t = ref(e.invars[0])
        if isinstance(src_t, int) and src_t in expand0:
          scope[id(e.outvars[0])] = expand0[src_t]
          continue
      inner = e.params.get("jaxpr", e.params.get("call_jaxpr")) if name in _INLINE_PRIMS or name in _REMAT_PRIMS else None
      if inner is not None:
        ij, ic = (
            (inner.jaxpr, inner.consts)
            if isinstance(inner, jex.ClosedJaxpr)
            else (inner, list(getattr(inner, "consts", None) or []))
        )
        outs = walk(ij, ic, {id(iv): ref(a) for iv, a in zip(ij.invars, e.invars)})
        bind_outs(e.outvars, outs, scope)
        continue
      scan1 = _scan1_body_and_counts(e)
      if scan1 is not None:
        ij, ic, nc, ny = scan1
        xs_refs = [ref(a) for a in e.invars[nc + ny :]]
        if all(isinstance(t, int) and t in expand0 for t in xs_refs):
          child_in = [ref(a) for a in e.invars[: nc + ny]] + [expand0[t] for t in xs_refs]
          outs = walk(ij, ic, dict(zip((id(iv) for iv in ij.invars), child_in)))
          bind_outs(e.outvars[:ny], outs[:ny], scope)
          bind_outs(e.outvars[ny:], outs[ny:], scope, mark_expand0=True)
          continue
      ins = tuple(ref(a) for a in e.invars)
      out_toks = [None if _is_drop(o) else fresh() for o in e.outvars]
      for o, out_tok in zip(e.outvars, out_toks):
        if out_tok is not None:
          scope[id(o)] = out_tok
      if _is_expand0(e) and out_toks[0] is not None:
        expand0[out_toks[0]] = ins[0]
      params = _ADDR_RE.sub("", repr(sorted((k, _canonical_param_value(v)) for k, v in e.params.items())))
      eqn_effects = tuple(sorted(_ADDR_RE.sub("", str(ef)) for ef in e.effects))
      raw_rows.append((tuple(out_toks), eqn_effects, (name, params, ins, tuple(str(o.aval) for o in e.outvars))))
    return [ref(a) for a in jaxpr.outvars]

  in_vars = list(jaxpr.constvars)[len(consts) :] + list(jaxpr.invars)
  in_toks = [fresh() for _ in in_vars]
  top = dict(zip((id(v) for v in in_vars), in_toks))
  out_toks = walk(jaxpr, consts, top)

  # Backward DCE from outputs (preserving effectful equations) so wrapper-only setup (e.g. x[None] feeding an inlined
  # length-1 scan) vanishes without dropping side-effecting callbacks.
  live = {t for t in out_toks if isinstance(t, int)}
  kept = []
  for r_outs, eqn_effects, row in reversed(raw_rows):
    if eqn_effects or any(t in live for t in r_outs if isinstance(t, int)):
      kept.append((r_outs, eqn_effects, row))
      live.update(t for t in row[2] if isinstance(t, int))
  kept.reverse()

  # Renumber surviving live tokens canonically and record per-slot live outputs so dead tokens never shift numbering
  # and distinct output slots of multi-output primitives (e.g. sort keys vs values) never alias.
  renum = {t: i + 1 for i, t in enumerate(in_toks)}
  nxt = len(in_toks) + 1

  def rn(t):
    return renum[t] if isinstance(t, int) else t

  rows = []
  for r_outs, eqn_effects, (name, params, ins, out_avals) in kept:
    new_ins = tuple(rn(t) for t in ins)
    out_slots = []
    for out_tok in r_outs:
      if isinstance(out_tok, int) and out_tok in live:
        renum[out_tok] = nxt
        out_slots.append(nxt)
        nxt += 1
      else:
        out_slots.append(None)
    rows.append((name, params, new_ins, tuple(out_slots), out_avals, eqn_effects))
  if jaxpr.effects:
    rows.append(("effects", tuple(sorted(_ADDR_RE.sub("", str(ef)) for ef in jaxpr.effects))))
  rows.append(("outvars", tuple(rn(t) for t in out_toks)))
  return tuple(rows)


def check_composition(block_fn: Callable, chain_fn: Callable, *samples) -> None:
  """Raises AutoFallback('block_glue') unless `block_fn` traces to exactly `chain_fn`.

  Generic `layers_<i>` discovery runs each sub-layer with the block's own call arguments, chaining only the
  carry. A block that adds anything between its sub-layers (extra arguments, values passed from one sub-layer
  to the next, a different order, carry edits, extra outputs) must not be decomposed that way.
  """
  try:
    block_prog = canonical_program(jax.make_jaxpr(block_fn)(*samples))
    chain_prog = canonical_program(jax.make_jaxpr(chain_fn)(*samples))
  except Exception as e:  # pylint: disable=broad-except
    if not is_trace_probe_error(e):
      raise
    raise AutoFallback("block_glue", f"tracing the layers_<i> chain failed ({type(e).__name__}: {str(e)[:200]})") from e
  if block_prog != chain_prog:
    n_same = next(
        (i for i, (a, b) in enumerate(zip(block_prog, chain_prog)) if a != b),
        min(len(block_prog), len(chain_prog)),
    )
    prim_a = block_prog[n_same][0] if n_same < len(block_prog) else "<eof>"
    prim_b = chain_prog[n_same][0] if n_same < len(chain_prog) else "<eof>"
    raise AutoFallback(
        "block_glue",
        "the block's __call__ is not the plain sequence of its layers_<i> calls"
        f" (first difference at equation {n_same} of {len(block_prog) - 1} vs {len(chain_prog) - 1},"
        f" {prim_a} vs {prim_b})",
    )


def carry_split_reason(x_in, leaf_reason: Callable, config=None) -> str | None:
  """Why the layer carry can't be split into two microbatches (None if it can)."""
  del config
  if isinstance(x_in, jax.Array):
    return leaf_reason(x_in)
  leaves = jax.tree_util.tree_leaves(x_in)
  if not leaves:
    return "pytree_carry: the layer carry has no array leaves"
  if any(getattr(t, "ndim", 0) < 1 for t in leaves):
    return "pytree_carry: the layer carry has scalar leaves (e.g. layer counters) that are not batch-major"
  batch = {t.shape[0] for t in leaves}
  if len(batch) != 1:
    return f"pytree_carry: the layer carry leaves do not share a batch dimension ({sorted(batch, key=str)})"
  for t in leaves:
    r = leaf_reason(t)
    if r is not None:
      return f"carry leaf {getattr(t, 'shape', None)}: {r}"
  return None


_BIAS_SOWERS: set[str] = set()


def sows_bias_updates(cls_name: str) -> bool:
  """Whether a traced unit's regular path sowed `moe_bias_updates` on a module of class `cls_name`."""
  return cls_name in _BIAS_SOWERS


def _get_path(module, path):
  node = module
  for key in path:
    node = node[key] if isinstance(key, int) and not hasattr(node, str(key)) else getattr(node, str(key))
  return node


def _sds(x):
  if isinstance(x, jax.ShapeDtypeStruct):
    return x
  if hasattr(x, "shape") and hasattr(x, "dtype"):
    s = getattr(jax.typeof(x), "sharding", None)
    return jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s) if s is not None else jax.ShapeDtypeStruct(x.shape, x.dtype)
  return x


def _aval_key(x):
  """Returns a hashable `(shape, dtype, sharding)` key for matching traced region input avals."""
  if hasattr(x, "shape") and hasattr(x, "dtype"):
    s = (
        getattr(x, "sharding", None)
        if isinstance(x, (jax.ShapeDtypeStruct, jax.core.ShapedArray))
        else getattr(jax.typeof(x), "sharding", None)
    )
    try:
      hash(s)
    except TypeError:
      s = str(s)
    return (tuple(x.shape), str(x.dtype), s)
  return ("static", repr(x))


def _is_var(a) -> bool:
  return isinstance(a, jex.Var)


def _is_drop(a) -> bool:
  return type(a).__name__ == "DropVar"


# ---------------------------------------------------------------------------
# Boundary (emitted from RoutedMoE.__call__ while tracing)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class BoundaryRecord:
  """Metadata captured for one `RoutedMoE.__call__` boundary during unit tracing."""

  index: int
  path: tuple
  n_state_in: int
  arrays_treedef: Any
  array_names: tuple
  static: dict
  out_treedef: Any
  n_out: int
  changed_paths: tuple
  is_hash_routing: bool


def _te_moe_boundary_placeholder(m, arrays: dict[str, Any], static: dict[str, Any]):
  """Synthesizes `RoutedMoE._te_moe_block` outputs without tracing monolithic `te_moe.moe`.

  Monolithic `te_moe.moe` lacks `AxisType.Explicit` and FSDP-prefetched `reduced` weight support,
  while `build_plan` treats the `_marker` equation as an opaque boundary and discards its body.
  """
  inputs = arrays["inputs"]
  cfg = getattr(m, "config", None)
  dtype = getattr(m, "dtype", inputs.dtype)
  mesh = getattr(m, "mesh", None)
  axis_types = getattr(mesh, "axis_types", ()) if mesh is not None else ()
  is_explicit = mesh is not None and any(t == jax.sharding.AxisType.Explicit for t in axis_types)

  ep_axis = getattr(m, "_expert_parallelism_name", "expert")
  ep_axes = (ep_axis,) if isinstance(ep_axis, str) else tuple(ax for ax in (ep_axis or ()) if ax is not None)
  active_batch = (
      tuple(dict.fromkeys(ax for ax in ("data", "fsdp", *ep_axes) if ax in mesh.shape and mesh.shape[ax] > 1))
      if mesh is not None
      else ()
  )
  n_ranks = math.prod(mesh.shape[ax] for ax in active_batch) if active_batch else 1
  has_lb = (
      getattr(cfg, "load_balance_loss_weight", 0.0) > 0.0
      and not getattr(m, "is_hash_routing", False)
      and not getattr(cfg, "use_random_routing", False)
  )
  should_bias = callable(getattr(m, "should_update_load_balance", None)) and m.should_update_load_balance()
  out_sh = static.get("out_sharding")

  if is_explicit:
    if out_sh is None:
      out_sh = getattr(jax.typeof(inputs), "sharding", None)
    elif isinstance(out_sh, jax.sharding.PartitionSpec):
      out_sh = jax.sharding.NamedSharding(mesh, out_sh)
    rep_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    b_spec = active_batch if len(active_batch) > 1 else (active_batch[0] if active_batch else None)
    tot_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(b_spec, None))
    output = jnp.zeros(inputs.shape, dtype=dtype, out_sharding=out_sh)
    lb_loss = jnp.zeros((), dtype=dtype, out_sharding=rep_sh) if has_lb else None
    total_recv = jnp.zeros((n_ranks, 1), dtype=jnp.int32, out_sharding=tot_sh)
    recv_cap = jnp.zeros((), dtype=jnp.int32, out_sharding=rep_sh)
    bias_updates = jnp.zeros((m.num_experts,), dtype=jnp.float32, out_sharding=rep_sh) if should_bias else None
  else:
    output = jnp.zeros(inputs.shape, dtype=dtype)
    if out_sh is not None:
      output = jax.lax.with_sharding_constraint(output, out_sh)
    lb_loss = jnp.zeros((), dtype=dtype) if has_lb else None
    total_recv = jnp.zeros((n_ranks, 1), dtype=jnp.int32)
    recv_cap = jnp.zeros((), dtype=jnp.int32)
    bias_updates = jnp.zeros((m.num_experts,), dtype=jnp.float32) if should_bias else None

  return output, lb_loss, (total_recv, recv_cap, bias_updates)


class _TraceCtx:
  """Collects boundaries while one unit's `__call__` is traced."""

  def __init__(self, module_paths: dict[int, tuple]):
    self.module_paths = module_paths
    self.records: list[BoundaryRecord] = []

  def boundary(self, moe, call_kwargs: dict):
    """Emits a functional `jax.jit` marker for `moe` and records its state/input/output structure."""
    path = self.module_paths.get(id(moe))
    if path is None:
      raise AutoFallback("unknown_moe_instance", f"{type(moe).__name__} is not a submodule of the traced unit")
    override_chunks = getattr(moe, "num_moe_token_chunks", None)
    if override_chunks is not None and override_chunks > 1:
      raise AutoFallback("unsupported_config", f"num_moe_token_chunks={override_chunks} > 1")
    if getattr(moe, "is_hash_routing", False):
      raise AutoFallback("unsupported_config", "is_hash_routing=True")
    arrays = {
        k: v
        for k, v in call_kwargs.items()
        if v is not None
        and jax.tree_util.tree_leaves(v)
        and all(hasattr(l, "dtype") for l in jax.tree_util.tree_leaves(v))
    }
    static = {k: v for k, v in call_kwargs.items() if k not in arrays}
    arr_leaves, arr_def = jax.tree_util.tree_flatten(arrays)
    gdef, st = nnx.split(moe)
    st_kv, st_def = jax.tree_util.tree_flatten_with_path(st)
    st_paths = [jax.tree_util.keystr(p) for p, _ in st_kv]
    st_leaves = [l for _, l in st_kv]
    box: dict[str, Any] = {}

    def _marker(st_in, arr_in):
      m = nnx.merge(gdef, jax.tree_util.tree_unflatten(st_def, st_in))
      a = jax.tree_util.tree_unflatten(arr_def, arr_in)
      tok = _TRACE.set(None)
      try:
        if uses_te_moe(getattr(m, "config", None)) and hasattr(m, "_te_moe_block") and "inputs" in a:
          out = _te_moe_boundary_placeholder(m, a, static)
        else:
          out = m(**a, **static)
      finally:
        _TRACE.reset(tok)
      _, st2 = nnx.split(m)
      kv2, def2 = jax.tree_util.tree_flatten_with_path(st2)
      before = dict(zip(st_paths, st_in))
      paths2 = [jax.tree_util.keystr(p) for p, _ in kv2]
      changed = [(p, l) for p, (_, l) in zip(paths2, kv2) if before.get(p) is not l]
      out_leaves, out_def = jax.tree_util.tree_flatten(out)
      box.update(def2=def2, paths2=paths2, changed=[p for p, _ in changed], out_def=out_def, n_out=len(out_leaves))
      return out_leaves, [l for _, l in changed]

    _marker.__name__ = f"{MARKER_PREFIX}{len(self.records)}"
    out_leaves, changed_leaves = jax.jit(_marker, keep_unused=True)(st_leaves, arr_leaves)
    outer_before = dict(zip(st_paths, st_leaves))
    changed_map = dict(zip(box["changed"], changed_leaves))
    if changed_map:  # write back only real changes (RNG draws, sows); nothing to do on the common path
      new_leaves = [changed_map[p] if p in changed_map else outer_before[p] for p in box["paths2"]]
      try:
        nnx.update(moe, jax.tree_util.tree_unflatten(box["def2"], new_leaves))
      except flax_errors.TraceContextError as e:
        raise AutoFallback(
            "nested_state_update", f"RoutedMoE updates {sorted(changed_map)[:2]} inside a nested transform"
        ) from e
    self.records.append(
        BoundaryRecord(
            index=len(self.records),
            path=tuple(path),
            n_state_in=len(st_leaves),
            arrays_treedef=arr_def,
            array_names=tuple(arrays.keys()),
            static=static,
            out_treedef=box["out_def"],
            n_out=box["n_out"],
            changed_paths=tuple(box["changed"]),
            is_hash_routing=bool(getattr(moe, "is_hash_routing", False)),
        )
    )
    return jax.tree_util.tree_unflatten(box["out_def"], out_leaves)


# ---------------------------------------------------------------------------
# Jaxpr flattening (inline wrappers that contain the boundary)
# ---------------------------------------------------------------------------


def _is_marker(eqn) -> bool:
  return eqn.primitive.name in ("jit", "pjit") and str(eqn.params.get("name", "")).startswith(MARKER_PREFIX)


def _sub_jaxprs(eqn):
  for v in eqn.params.values():
    vals = v if isinstance(v, (tuple, list)) else (v,)
    for u in vals:
      if isinstance(u, jex.ClosedJaxpr):
        yield u.jaxpr
      elif isinstance(u, jex.Jaxpr):
        yield u


def _contains_marker(jaxpr) -> bool:
  for e in jaxpr.eqns:
    if _is_marker(e) or any(_contains_marker(s) for s in _sub_jaxprs(e)):
      return True
  return False


@dataclasses.dataclass(frozen=True)
class RematTag:
  """Remat wrapper inlined because it contained the boundary; its slices are re-wrapped with the same policy."""

  uid: int
  policy: Any
  prevent_cse: bool


@dataclasses.dataclass
class Program:
  constvars: list
  consts: list
  invars: list
  outvars: list
  eqns: list
  tags: list  # per eqn: RematTag or None


def flatten_program(closed) -> Program:
  """Inlines `jit`/`closed_call`/`remat` eqns that contain a boundary; raises for other containers."""
  prog = Program(list(closed.jaxpr.constvars), list(closed.consts), list(closed.jaxpr.invars), [], [], [])
  subst: dict[int, Any] = {}

  def sub(a):
    # Chase substitutions transitively so nested inlineable wrappers (e.g. jit inside remat) resolve cleanly.
    while _is_var(a) and id(a) in subst:
      nxt = subst[id(a)]
      if nxt is a:
        break
      a = nxt
    return a

  def emit(eqns, tag, rename):
    for e in eqns:
      new_in = [sub(a) for a in e.invars]
      if _is_marker(e) or not any(_contains_marker(s) for s in _sub_jaxprs(e)):
        if rename:
          new_out = []
          for o in e.outvars:
            if _is_drop(o):
              new_out.append(o)
            else:
              nv = jex.Var(o.aval)
              subst[id(o)] = nv
              new_out.append(nv)
          e = e.replace(invars=new_in, outvars=new_out)
        else:
          e = e.replace(invars=new_in)
        prog.eqns.append(e)
        prog.tags.append(tag)
        continue
      name = e.primitive.name
      if name in _INLINE_PRIMS or name in _REMAT_PRIMS:
        p = e.params.get("jaxpr", e.params.get("call_jaxpr"))
        if isinstance(p, jex.ClosedJaxpr):
          inner, inner_consts = p.jaxpr, list(p.consts)
        else:
          inner, inner_consts = p, list(getattr(p, "consts", None) or [])
        for cv, c in zip(inner.constvars, inner_consts):
          ncv = jex.Var(cv.aval)
          prog.constvars.append(ncv)
          prog.consts.append(c)
          subst[id(cv)] = ncv
        for iv, a in zip(inner.invars, new_in):
          subst[id(iv)] = a
        new_tag = tag
        if name in _REMAT_PRIMS:
          new_tag = RematTag(
              uid=id(e), policy=e.params.get("policy"), prevent_cse=bool(e.params.get("prevent_cse", True))
          )
        emit(inner.eqns, new_tag, rename=True)
        for ov, iv in zip(e.outvars, inner.outvars):
          if not _is_drop(ov):
            subst[id(ov)] = sub(iv)
        continue
      raise AutoFallback("nested_boundary", f"the MoE boundary is nested inside a `{name}` equation")

  emit(closed.jaxpr.eqns, None, rename=False)
  prog.outvars = [sub(a) for a in closed.jaxpr.outvars]
  return prog


# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------


def _uses(eqns) -> list:
  seen, out = set(), []
  for e in eqns:
    for a in e.invars:
      if _is_var(a) and id(a) not in seen:
        seen.add(id(a))
        out.append(a)
  return out


_PREFETCH_EQN_HOOK = contextvars.ContextVar("maxtext_batch_split_prefetch_eqn_hook", default=None)


@contextlib.contextmanager
def prefetch_eqn_hook(hook: Callable):
  """While active, `Region` replays route every `te_fp8_dense` kernel-prefetch call through `hook`.

  `hook(bind, invals) -> outvals`, where `bind(vals)` evaluates the original call on `vals` and the outputs are
  `(data, scale_inv, wgrad_carrier)`. Batch-split uses it to hand the two microbatches' denses one shared
  weight-gradient reduction.
  """
  token = _PREFETCH_EQN_HOOK.set(hook)
  try:
    yield
  finally:
    _PREFETCH_EQN_HOOK.reset(token)


def _is_prefetch_eqn(e) -> bool:
  return e.primitive.name in ("jit", "pjit") and e.params.get("name") == te_fp8_dense.PREFETCH_CALL_NAME


def _call_jaxpr(e):
  p = e.params.get("jaxpr")
  return p if isinstance(p, jex.ClosedJaxpr) else None


def _contains_prefetch(jaxpr) -> bool:
  for e in jaxpr.eqns:
    if _is_prefetch_eqn(e):
      return True
    p = _call_jaxpr(e) if e.primitive.name in ("jit", "pjit") else None
    if p is not None and _contains_prefetch(p.jaxpr):
      return True
  return False


def _bind_eqn(e, invals) -> list:
  """Binds equation `e`'s primitive on `invals` (like `jax.core.eval_jaxpr`), returning its outputs as a list."""
  bind_params = e.primitive.get_bind_params(e.params)
  # Older JAX returns `(subfuns, params)`; newer JAX returns `params` only.
  if isinstance(bind_params, tuple):
    subfuns, bind_params = bind_params
  else:
    subfuns = ()
  ctx = getattr(getattr(e, "ctx", None), "manager", None)
  with ctx if ctx is not None else contextlib.nullcontext():
    out = e.primitive.bind(*subfuns, *invals, **bind_params)
  return list(out) if e.primitive.multiple_results else [out]


def _eval_jaxpr_with_prefetch_hook(jaxpr, consts, *args, hook: Callable) -> list:
  """`jax.core.eval_jaxpr` that sends kernel-prefetch calls (also inside `jit` calls) through `hook`."""
  env: dict[int, Any] = {}

  def read(v):
    return v.val if isinstance(v, jex.Literal) else env[id(v)]

  for v, c in zip(jaxpr.constvars, consts):
    env[id(v)] = c
  for v, a in zip(jaxpr.invars, args):
    env[id(v)] = a
  for e in jaxpr.eqns:
    invals = [read(v) for v in e.invars]
    inner = _call_jaxpr(e) if e.primitive.name in ("jit", "pjit") else None
    if _is_prefetch_eqn(e):
      outs = list(hook(lambda vals, e=e: _bind_eqn(e, vals), invals))
    elif inner is not None and _contains_prefetch(inner.jaxpr):
      outs = _eval_jaxpr_with_prefetch_hook(inner.jaxpr, inner.consts, *invals, hook=hook)
    else:
      outs = _bind_eqn(e, invals)
    for v, o in zip(e.outvars, outs):
      if not isinstance(v, jex.DropVar):
        env[id(v)] = o
  return [read(v) for v in jaxpr.outvars]


class Region:
  """A slice of a Program evaluated on explicit inputs; remat-tagged runs are re-wrapped in jax.checkpoint."""

  def __init__(self, prog: Program, eqn_idx, in_vars, out_vars, name: str):
    self.name = name
    self.in_vars = list(in_vars)
    self.out_vars = list(out_vars)
    idx = sorted(eqn_idx)
    self.n_eqns = len(idx)
    const_ids = {id(v) for v in prog.constvars}
    runs, cur, cur_tag = [], [], object()
    for i in idx:
      t = prog.tags[i]
      if cur and t != cur_tag:
        runs.append((cur_tag, cur))
        cur = []
      cur.append(prog.eqns[i])
      cur_tag = t
    if cur:
      runs.append((cur_tag, cur))
    # Live analysis: each run outputs the vars it defines that later runs or the region outputs need.
    later_needed = [set() for _ in runs]
    need = {id(v) for v in self.out_vars if _is_var(v)}
    for r in range(len(runs) - 1, -1, -1):
      later_needed[r] = set(need)
      for e in runs[r][1]:
        need.update(id(a) for a in e.invars if _is_var(a))
    self._runs = []
    defined_before: set[int] = {id(v) for v in self.in_vars}
    for r, (tag, eqns) in enumerate(runs):
      defs = {id(o) for e in eqns for o in e.outvars if not _is_drop(o)}
      r_in = [a for a in _uses(eqns) if id(a) not in defs and id(a) not in const_ids]
      missing = [a for a in r_in if id(a) not in defined_before]
      if missing:
        raise AutoFallback(
            "region_not_closed", f"{name}: {len(missing)} input(s) are not region inputs, e.g. {missing[0]}"
        )
      r_out, seen = [], set()
      for e in eqns:
        for o in e.outvars:
          if not _is_drop(o) and id(o) in later_needed[r] and id(o) not in seen:
            seen.add(id(o))
            r_out.append(o)
      dbg = jex.DebugInfo(
          f"batch_split_auto_{name}",
          name,
          tuple(f"a{k}" for k in range(len(r_in))),
          tuple(f"r{k}" for k in range(len(r_out))),
      )
      jaxpr = jex.Jaxpr(
          list(prog.constvars),
          r_in,
          r_out,
          eqns,
          frozenset().union(*(e.effects for e in eqns)),
          debug_info=dbg,
      )
      self._runs.append((tag, jaxpr, r_in, r_out))
      defined_before |= defs
    self._consts = list(prog.consts)
    for v in self.out_vars:
      if _is_var(v) and id(v) not in defined_before and id(v) not in const_ids:
        raise AutoFallback("region_not_closed", f"{name}: output {v} is not defined")
    self._const_map = {id(cv): c for cv, c in zip(prog.constvars, prog.consts)}

  def __call__(self, *vals):
    env = {id(v): x for v, x in zip(self.in_vars, vals)}
    for tag, jaxpr, r_in, r_out in self._runs:
      args = [env[id(a)] for a in r_in]

      def _run(*a, jaxpr=jaxpr):
        hook = _PREFETCH_EQN_HOOK.get()
        if hook is not None:
          return _eval_jaxpr_with_prefetch_hook(jaxpr, self._consts, *a, hook=hook)
        return jax.core.eval_jaxpr(jaxpr, self._consts, *a)

      if tag is not None:
        outs = jax.checkpoint(_run, policy=tag.policy, prevent_cse=tag.prevent_cse)(*args)
      else:
        outs = _run(*args)
      for o, x in zip(r_out, outs):
        env[id(o)] = x

    def _read(v):
      if not _is_var(v):
        return v.val
      if id(v) in env:
        return env[id(v)]
      return self._const_map[id(v)]

    return [_read(v) for v in self.out_vars]


# ---------------------------------------------------------------------------
# Unit plan
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class UnitPlan:
  """A/S/P regions of one scanned unit with exactly one routed-MoE boundary."""

  record: BoundaryRecord
  region_a: Region  # (x, w, s, da, dk) leaves -> marker arrays + h_skip values
  region_s: Region | None  # engine slot: (moe_in, w, s) leaves -> shared output
  region_p: Region  # (mlp_sum, *h_skip) -> y
  s_mode: str  # "engine" | "hskip" | "none"
  n_marker_arrays: int
  additive_index: int | None  # index into h_skip if P(y) == mlp_sum + h_skip[i]
  hs_avals: tuple
  aux_paths: tuple
  rng_paths: tuple
  summary: dict
  x_treedef: Any = None
  out_treedef: Any = None
  sows_lb: bool = False
  sows_bias: bool = False
  sows_te_moe_capacity: bool = False

  @property
  def additive(self) -> bool:
    return self.additive_index is not None


def _closure_back(eqns, start_vars) -> set[int]:
  """Indices of equations transitively defining `start_vars`."""
  defs = {id(o): i for i, e in enumerate(eqns) for o in e.outvars if not _is_drop(o)}
  need, stack = set(), [v for v in start_vars if _is_var(v)]
  while stack:
    v = stack.pop()
    i = defs.get(id(v))
    if i is None or i in need:
      continue
    need.add(i)
    stack.extend(a for a in eqns[i].invars if _is_var(a))
  return need


def _depends_only_on_vars(eqns, target_var, allowed_vars, const_ids) -> bool:
  """Returns True if `target_var` is computed solely from `allowed_vars` and `const_ids`."""
  if not _is_var(target_var):
    return False
  allowed_ids = {id(a) for a in allowed_vars if _is_var(a)} | const_ids
  if id(target_var) in allowed_ids:
    return True
  def_of = {id(o): i for i, e in enumerate(eqns) for o in e.outvars if not _is_drop(o)}
  seen: set[int] = set()
  work = [target_var]
  while work:
    cur = work.pop()
    if not _is_var(cur) or id(cur) in allowed_ids or id(cur) in seen:
      continue
    seen.add(id(cur))
    idx = def_of.get(id(cur))
    if idx is None:
      return False
    for a in eqns[idx].invars:
      if _is_var(a) and id(a) not in allowed_ids and id(a) not in seen:
        work.append(a)
  return True


def _closure_fwd(eqns, start_vars, after: int) -> set[int]:
  live = {id(v) for v in start_vars if _is_var(v)}
  dep = set()
  for i in range(after + 1, len(eqns)):
    if any(_is_var(a) and id(a) in live for a in eqns[i].invars):
      dep.add(i)
      live.update(id(o) for o in eqns[i].outvars if not _is_drop(o))
  return dep


def _is_passthrough(e) -> bool:
  """Whether `e` is a 1-in-1-out value-preserving annotation/copy with unchanged shape, dtype, sharding, and memory."""
  if len(e.invars) != 1 or len(e.outvars) != 1:
    return False
  src, dst = e.invars[0], e.outvars[0]
  if (
      not _is_var(src)
      or _is_drop(dst)
      or src.aval.shape != dst.aval.shape
      or src.aval.dtype != dst.aval.dtype
      or getattr(src.aval, "sharding", None) != getattr(dst.aval, "sharding", None)
      or getattr(src.aval, "memory_space", None) != getattr(dst.aval, "memory_space", None)
  ):
    return False
  return e.primitive.name in _PASSTHROUGH_PRIMS or e.primitive.name == "convert_element_type"


def _additive_index(p_eqns, mlp_sum_var, y_var, hs_vars) -> int | None:
  """Returns i if P computes y = mlp_sum + hs[i] through value-preserving ops only, else None."""
  defs = {id(o): e for e in p_eqns for o in e.outvars if not _is_drop(o)}
  chain = []

  def strip(v):
    while _is_var(v) and id(v) in defs and _is_passthrough(defs[id(v)]):
      chain.append(defs[id(v)])
      v = defs[id(v)].invars[0]
    return v

  top = strip(y_var)
  if not _is_var(top) or id(top) not in defs:
    return None
  add = defs[id(top)]
  if add.primitive.name != "add" or len(add.invars) != 2:
    return None
  chain.append(add)
  a, b = strip(add.invars[0]), strip(add.invars[1])
  hs_ids = {id(h): i for i, h in enumerate(hs_vars)}
  if len(chain) != len(p_eqns):
    return None
  for m, h in ((a, b), (b, a)):
    if m is mlp_sum_var and _is_var(h) and id(h) in hs_ids and h.aval.shape == y_var.aval.shape:
      if h.aval.dtype == y_var.aval.dtype:
        return hs_ids[id(h)]
  return None


def build_plan(
    closed,
    info: dict,
    in_counts: tuple,
    moe_in_dtype,
    config=None,
    *,
    allow_carry_growth: bool = False,
    allow_nondiff_skip: bool = False,
) -> UnitPlan:
  """Partitions a traced unit at its single routed-MoE boundary (see module docstring)."""
  ctx: _TraceCtx = info["ctx"]
  if not ctx.records:
    raise AutoFallback("no_boundary", "the unit's __call__ never called a RoutedMoE")
  if len(ctx.records) > 1:
    raise AutoFallback("multiple_boundaries", f"{len(ctx.records)} RoutedMoE calls in one unit (needs the chain engine)")
  rec = ctx.records[0]
  if closed.jaxpr.effects:
    raise AutoFallback("effects", str(closed.jaxpr.effects))
  unsupported = [n for n in rec.array_names if n not in _SUPPORTED_MOE_INPUTS]
  if unsupported:
    raise AutoFallback("unsupported_moe_input", f"RoutedMoE batch-split primitives do not take {unsupported} yet")
  if "inputs" not in rec.array_names:
    raise AutoFallback("unsupported_moe_input", "RoutedMoE was called without `inputs`")
  rec_mode = rec.static.get("model_mode")
  if rec_mode is not None and rec_mode != MODEL_MODE_TRAIN:
    raise AutoFallback("unsupported_moe_static", f"RoutedMoE called with model_mode={rec_mode!r}")
  # `out_sharding` is forwarded to `batch_split_combine` when `te_moe_block=True` and is a no-op on
  # non-TE `sparse_matmul`, so callers like Mixtral and RoutedAndSharedMoE may pass it safely.
  unexpected_static = [k for k, v in rec.static.items() if k not in ("model_mode", "out_sharding") and v is not None]
  if unexpected_static:
    raise AutoFallback("unsupported_moe_static", f"RoutedMoE called with unsupported static args {unexpected_static}")

  prog = flatten_program(closed)
  marker_idx = [i for i, e in enumerate(prog.eqns) if _is_marker(e)]
  if len(marker_idx) != 1:
    raise AutoFallback("multiple_boundaries", f"found {len(marker_idx)} boundary equations after inlining")
  b = marker_idx[0]
  marker = prog.eqns[b]
  m_state_in = marker.invars[: rec.n_state_in]
  m_arr_in = marker.invars[rec.n_state_in :]
  m_out = marker.outvars[: rec.n_out]
  m_changed = marker.outvars[rec.n_out :]

  n_x, n_w, n_s, n_da, n_dk = in_counts
  del n_da, n_dk
  invars = prog.invars
  w_vars = invars[n_x : n_x + n_w]
  s_vars = invars[n_x + n_w : n_x + n_w + n_s]
  state_in_ids = {id(v) for v in list(w_vars) + list(s_vars)}
  if any(not (_is_var(v) and id(v) in state_in_ids) for v in m_state_in):
    raise AutoFallback(
        "moe_state_not_leaf", "RoutedMoE state is computed inside the unit, not read from its weights/state"
    )

  # Outputs: [unit out leaves..., changed unit-state leaves...]. Normally the unit output mirrors its input
  # carry; when `allow_carry_growth=True` (a single sub-layer inside a block whose composition with block-exit
  # projection was verified), a dict carry may also add intra-block shared keys consumed by later sub-layers.
  n_out = info["n_out"]
  out_def = info.get("out_def")
  x_def = info.get("x_def")
  y_vars = list(prog.outvars[:n_out])
  if n_out == n_x and out_def == x_def:
    for yv, xv in zip(y_vars, invars[:n_x]):
      if not _is_var(yv) or yv.aval.shape != xv.aval.shape or yv.aval.dtype != xv.aval.dtype:
        raise AutoFallback("output_mismatch", "the unit's output does not match its input carry")
  elif allow_carry_growth and x_def is not None and out_def is not None:
    x_struct = jax.tree_util.tree_unflatten(x_def, invars[:n_x])
    y_struct = jax.tree_util.tree_unflatten(out_def, y_vars)
    if not (isinstance(x_struct, dict) and isinstance(y_struct, dict) and set(x_struct).issubset(y_struct)):
      raise AutoFallback(
          "extra_outputs", f"the unit returns {n_out} array leaves that do not mirror its {n_x}-leaf input carry"
      )
    for k, xv in x_struct.items():
      yv = y_struct[k]
      if not _is_var(yv) or yv.aval.shape != xv.aval.shape or yv.aval.dtype != xv.aval.dtype:
        raise AutoFallback("output_mismatch", f"carry key {k!r} shape/dtype changed across the unit")
    if any(not _is_var(yv) for yv in y_vars):
      raise AutoFallback("output_mismatch", "an added carry key is a constant rather than a traced array")
  else:
    raise AutoFallback(
        "extra_outputs", f"the unit returns {n_out} array leaves that do not mirror its {n_x}-leaf input carry"
    )
  y_var = y_vars[0]

  # Routed output / aux outputs of the RoutedMoE call.
  out_struct = jax.tree_util.tree_unflatten(rec.out_treedef, list(range(rec.n_out)))
  if not isinstance(out_struct, tuple) or len(out_struct) != 3 or out_struct[0] is None:
    raise AutoFallback("moe_output", "RoutedMoE did not return (output, lb_loss, bias_updates)")
  routed_var = m_out[out_struct[0]]
  lb_var = m_out[out_struct[1]] if out_struct[1] is not None else None
  is_te_moe = uses_te_moe(config)
  if is_te_moe and isinstance(out_struct[2], tuple) and len(out_struct[2]) == 3:
    te_recv_var = m_out[out_struct[2][0]] if out_struct[2][0] is not None else None
    te_cap_var = m_out[out_struct[2][1]] if out_struct[2][1] is not None else None
    bias_var = m_out[out_struct[2][2]] if out_struct[2][2] is not None else None
  else:
    te_recv_var = None
    te_cap_var = None
    bias_var = m_out[out_struct[2]] if out_struct[2] is not None else None
  m_changed_ids = {id(v) for v in m_changed}
  const_ids_pre = {id(v) for v in prog.constvars}

  aux_paths, rng_paths, dropped = [], [], []
  for path, v in zip(info["changed"], prog.outvars[n_out:]):
    metric = next((m for m in _INNER_METRICS if f"['{m}']" in path), None)
    if "moe_lb_loss" in path or "moe_bias_updates" in path:
      want = lb_var if "moe_lb_loss" in path else bias_var
      if want is None or v is not want:
        raise AutoFallback("aux_transformed", f"{path} is not the raw RoutedMoE aux output")
      aux_paths.append(path)
    elif is_te_moe and "te_moe_total_recv_tokens" in path:
      if te_recv_var is None or v is not te_recv_var:
        raise AutoFallback("aux_transformed", f"{path} is not the raw TE MoE total_recv_tokens output")
      aux_paths.append(path)
    elif is_te_moe and "te_moe_recv_capacity_per_rank" in path:
      if te_cap_var is None or v is not te_cap_var:
        raise AutoFallback("aux_transformed", f"{path} is not the raw TE MoE recv_capacity_per_rank output")
      aux_paths.append(path)
    elif is_te_moe and "te_moe_capacity_overflow" in path:
      if (
          te_recv_var is None
          or te_cap_var is None
          or not _is_var(v)
          or v.aval.dtype != jnp.bool_
          or not _depends_only_on_vars(prog.eqns, v, (te_recv_var, te_cap_var), const_ids_pre)
      ):
        raise AutoFallback("aux_transformed", f"{path} is not derived solely from TE MoE receive capacity")
      aux_paths.append(path)
    elif _RNG_PATH_RE.search(path):
      raise AutoFallback(
          "rng_mutation",
          f"{path} advances during the unit (batch-split does not split or update RNG state)",
      )
    elif metric is not None and _is_var(v) and id(v) in m_changed_ids:
      consumer = _INNER_METRICS[metric]
      if consumer(config):
        raise AutoFallback(
            "unproduced_metric",
            f"`{metric}` is consumed by this config but the batch-split MoE primitives do not emit it",
        )
      dropped.append(path)
    else:
      raise AutoFallback("unknown_intermediate", f"the unit writes `{path}`")

  eqns = prog.eqns
  need_a = _closure_back(eqns, m_arr_in)
  need_y = _closure_back(eqns, y_vars)
  dep = _closure_fwd(eqns, marker.outvars, b)
  if b not in need_y:
    raise AutoFallback("output_independent_of_moe", "the unit output does not depend on the routed MoE")
  # y may only depend on the routed output (not on lb / bias / MoE state changes).
  bad = {id(v) for v in marker.outvars if v is not routed_var}
  for i in need_y & dep:
    if any(_is_var(a) and id(a) in bad for a in eqns[i].invars):
      raise AutoFallback("output_depends_on_aux", "the unit output consumes the MoE aux outputs or state")
  if any(_is_var(v) and id(v) in bad for v in y_vars):
    raise AutoFallback("output_depends_on_aux", "the unit returns an aux output")

  a_idx = need_a
  p_idx = (need_y & dep) - {b}
  s_idx = need_y - need_a - dep - {b}
  const_ids = {id(v) for v in prog.constvars}

  def _ext_inputs(idx_set):
    """Vars used by eqns in `idx_set` that are defined outside it (excluding consts)."""
    defs = {id(o) for i in idx_set for o in eqns[i].outvars if not _is_drop(o)}
    return [a for a in _uses([eqns[i] for i in sorted(idx_set)]) if id(a) not in defs and id(a) not in const_ids]

  inputs_var = jax.tree_util.tree_unflatten(rec.arrays_treedef, list(m_arr_in))["inputs"]
  s_defs = {id(o) for i in s_idx for o in eqns[i].outvars if not _is_drop(o)}
  if n_out == 1 and id(y_var) in s_defs:
    raise AutoFallback("output_independent_of_moe", "the unit output comes from the side region")

  # Shared-expert placement. The part of S that reads only the MoE input (+ weights/state/consts) and whose output
  # P combines with the routed output through a single `add` runs in the engine's F4 shared slot (as the hand
  # adapters do). The rest of S (e.g. DeepSeek-V4's mHC residual mappings) is computed with A and rides in h_skip.
  s_mode = "none" if not s_idx else "hskip"
  mlp_sum_var = routed_var
  p_drop = set()
  s_eng_idx: set[int] = set()
  sh_var = None
  w_s_ids = {id(v) for v in list(w_vars) + list(s_vars)}
  if s_idx and inputs_var.aval.dtype == jnp.dtype(moe_in_dtype):
    ok_vars = {id(inputs_var)} | w_s_ids | const_ids
    s_pure = set()
    for i in sorted(s_idx):
      if all((not _is_var(a)) or id(a) in ok_vars for a in eqns[i].invars):
        s_pure.add(i)
        ok_vars.update(id(o) for o in eqns[i].outvars if not _is_drop(o))
    s_pure_defs = {id(o) for i in s_pure for o in eqns[i].outvars if not _is_drop(o)}
    for i in sorted(p_idx):
      e = eqns[i]
      if e.primitive.name != "add" or len(e.invars) != 2:
        continue
      a0, a1 = e.invars
      sh = a1 if a0 is routed_var else (a0 if a1 is routed_var else None)
      if sh is None or not _is_var(sh) or id(sh) not in s_pure_defs:
        continue
      closure = _closure_back(eqns, [sh]) & s_pure
      closure_defs = {id(o) for j in closure for o in eqns[j].outvars if not _is_drop(o)}
      others = (s_idx - closure) | (p_idx - {i})
      leaks = any(_is_var(a) and (id(a) in closure_defs or a is routed_var) for j in others for a in eqns[j].invars)
      if not leaks and not any(id(y) in closure_defs or y is routed_var for y in y_vars):
        s_mode, s_eng_idx, sh_var = "engine", closure, sh
        p_drop = {i}
        mlp_sum_var = e.outvars[0]
        break
  p_idx_final = p_idx - p_drop

  # h_skip: everything P needs besides the combined MoE output (A/S values, weights/state/args hoisted by A),
  # plus carry leaves that are produced before the MoE and only passed through to the unit output.
  hs_vars = [a for a in _ext_inputs(p_idx_final) if a is not mlp_sum_var]
  p_defs = {id(o) for i in p_idx_final for o in eqns[i].outvars if not _is_drop(o)}
  hs_ids = {id(h) for h in hs_vars}
  for y in y_vars:
    if id(y) not in p_defs and y is not mlp_sum_var and id(y) not in hs_ids:
      hs_vars.append(y)
      hs_ids.add(id(y))
  if any(id(a) in m_changed_ids or (a is not mlp_sum_var and a is routed_var) for a in hs_vars):
    raise AutoFallback("output_depends_on_aux", "P reads MoE outputs other than the combined routed output")
  has_nondiff_skip = any(not jnp.issubdtype(h.aval.dtype, jnp.inexact) for h in hs_vars)
  if has_nondiff_skip and not allow_nondiff_skip:
    bad_h = next(h for h in hs_vars if not jnp.issubdtype(h.aval.dtype, jnp.inexact))
    raise AutoFallback("integer_skip_value", f"P needs a non-float value {bad_h.aval} from before the MoE")

  marker_arr_list = list(m_arr_in)
  s_rest = s_idx - s_eng_idx
  region_a = Region(prog, a_idx | s_rest, invars, marker_arr_list + hs_vars, "A+S'" if s_rest else "A")
  region_s = None
  if s_mode == "engine":
    region_s = Region(prog, s_eng_idx, [inputs_var] + list(w_vars) + list(s_vars), [sh_var], "S")
  region_p = Region(prog, p_idx_final, [mlp_sum_var] + hs_vars, y_vars, "P")
  add_idx = (
      _additive_index([eqns[i] for i in sorted(p_idx_final)], mlp_sum_var, y_var, hs_vars)
      if n_out == 1 and not has_nondiff_skip and jnp.issubdtype(y_var.aval.dtype, jnp.inexact)
      else None
  )
  summary = {
      "path": "/".join(str(k) for k in rec.path),
      "eqns_total": len(eqns),
      "eqns_a": len(a_idx),
      "eqns_s": len(s_idx),
      "eqns_s_in_f4": len(s_eng_idx),
      "eqns_p": len(p_idx_final),
      "s_mode": s_mode,
      "additive": add_idx is not None,
      "n_h_skip": len(hs_vars),
      "remat_tags": len({t.uid for t in prog.tags if t is not None}),
      "moe_inputs": list(rec.array_names),
      "aux": list(aux_paths),
      "rng": list(rng_paths),
      "dropped_metrics": list(dropped),
      "carry_leaves": n_out,
  }
  return UnitPlan(
      record=rec,
      region_a=region_a,
      region_s=region_s,
      region_p=region_p,
      s_mode=s_mode,
      n_marker_arrays=len(marker_arr_list),
      additive_index=add_idx,
      hs_avals=tuple(h.aval for h in hs_vars),
      aux_paths=tuple(aux_paths),
      rng_paths=tuple(rng_paths),
      summary=summary,
      x_treedef=x_def,
      out_treedef=out_def,
      sows_lb=any("moe_lb_loss" in p for p in aux_paths),
      sows_bias=any("moe_bias_updates" in p for p in aux_paths),
      sows_te_moe_capacity=(
          any("te_moe_total_recv_tokens" in p for p in aux_paths)
          or any("te_moe_recv_capacity_per_rank" in p for p in aux_paths)
          or any("te_moe_capacity_overflow" in p for p in aux_paths)
      ),
  )


def trace_unit(merge_fn: Callable, call_fn: Callable, x, w, s, da, dk):
  """Traces `call_fn(merge_fn(w, s), x, da, dk)` with boundaries active; returns (ClosedJaxpr, info)."""
  info: dict[str, Any] = {}

  def traced(x_, w_, s_, da_, dk_):
    layer = merge_fn(w_, s_)
    paths = {id(node): tuple(p) for p, node in nnx.iter_graph(layer) if isinstance(node, nnx.Module)}
    _, st_b = nnx.split(layer)
    kv_b, _ = jax.tree_util.tree_flatten_with_path(st_b)
    before = {jax.tree_util.keystr(p): l for p, l in kv_b}
    ctx = _TraceCtx(paths)
    tok = _TRACE.set(ctx)
    try:
      out = call_fn(layer, x_, da_, dk_)
    finally:
      _TRACE.reset(tok)
    _, st_a = nnx.split(layer)
    kv_a, _ = jax.tree_util.tree_flatten_with_path(st_a)
    changed = [(jax.tree_util.keystr(p), l) for p, l in kv_a if before.get(jax.tree_util.keystr(p)) is not l]
    if isinstance(out, tuple) and out and all(o is None for o in out[1:]):
      out = out[0]
    out_leaves, out_def = jax.tree_util.tree_flatten(out)
    sowers = sorted(
        {
            type(n).__name__
            for _, n in nnx.iter_graph(layer)
            if isinstance(n, nnx.Module) and hasattr(n, "moe_bias_updates")
        }
    )
    info.update(
        ctx=ctx,
        changed=[p for p, _ in changed],
        n_out=len(out_leaves),
        out_def=out_def,
        x_def=jax.tree_util.tree_structure(x_),
        bias_sowers=sowers,
    )
    return out_leaves, [l for _, l in changed]

  samples = jax.tree_util.tree_map(_sds, (x, w, s, da, dk))
  closed = jax.make_jaxpr(traced)(*samples)
  counts = tuple(len(jax.tree_util.tree_leaves(t)) for t in (x, w, s, da, dk))
  return closed, info, counts


class AutoUnit:
  """Derived batch-split adapter for one scanned unit (one per graphdef); hashable by identity."""

  def __init__(self, name: str, config, engine: str, *, allow_carry_growth: bool = False):
    self.name = name
    self.config = config
    self.moe_in_dtype = config.dtype
    self.engine = engine  # "homogeneous" (needs additive P) | "nested"
    self.allow_carry_growth = allow_carry_growth
    self._plans: dict[Any, UnitPlan] = {}
    self.main: UnitPlan | None = None

  def plan(self, merge_fn, call_fn, x, w, s, da, dk) -> UnitPlan:
    """Traces and caches the A/S/P `UnitPlan` for the given abstract input shapes."""
    key = tuple(_aval_key(l) for l in jax.tree_util.tree_leaves((x, w, s, da, dk)))
    p = self._plans.get(key)
    if p is None:
      closed, info, counts = trace_unit(merge_fn, call_fn, x, w, s, da, dk)
      p = build_plan(
          closed,
          info,
          counts,
          self.moe_in_dtype,
          self.config,
          allow_carry_growth=self.allow_carry_growth,
          allow_nondiff_skip=(self.engine == "nested"),
      )
      if self.engine == "homogeneous" and not p.additive:
        raise AutoFallback(
            "non_additive_post", "the post-MoE region is not a plain residual add (needs the nested/unified engine)"
        )
      if self.main is not None and (p.record.path != self.main.record.path or p.s_mode != self.main.s_mode):
        raise AutoFallback("unstable_plan", "the unit partitions differently for different input avals")
      self._plans[key] = p
      _BIAS_SOWERS.update(info.get("bias_sowers", ()))
      if self.main is None:
        self.main = p
    return p

  def moe(self, layer):
    return _get_path(layer, self.main.record.path)

  def moe_out_sharding(self):
    if self.main is None:
      return None
    return self.main.record.static.get("out_sharding")

  def attn_route(self, merge_fn, call_fn, x, w, s, da, dk):
    """Runs region A and `RoutedMoE.batch_split_route`, returning `(h_skip, moe_in, route_in, seq_lb)`."""
    p = self.plan(merge_fn, call_fn, x, w, s, da, dk)
    outs = p.region_a(*jax.tree_util.tree_leaves((x, w, s, da, dk)))
    arrays = jax.tree_util.tree_unflatten(p.record.arrays_treedef, outs[: p.n_marker_arrays])
    hs = tuple(outs[p.n_marker_arrays :])
    moe = _get_path(merge_fn(w, s), p.record.path)
    route_kwargs = {"gate_inputs": arrays.get("gate_inputs"), "input_ids": arrays.get("input_ids")}
    if arrays.get("token_mask") is not None:
      route_kwargs["token_mask"] = arrays["token_mask"]
    moe_in, route_in, seq_lb = moe.batch_split_route(arrays["inputs"], **route_kwargs)
    h_skip = hs[p.additive_index] if self.engine == "homogeneous" else hs
    return h_skip, moe_in, route_in, seq_lb

  def _match_plan(self, region_attr: str, flat_args) -> UnitPlan | None:
    """Returns the cached `UnitPlan` whose `region_attr` input avals match `flat_args`."""
    if not self._plans:
      return self.main
    arg_keys = tuple(_aval_key(a) for a in flat_args)
    for p in reversed(self._plans.values()):
      reg = getattr(p, region_attr, None)
      if reg is not None and tuple(_aval_key(v.aval) for v in reg.in_vars) == arg_keys:
        return p
    return self.main

  def shared(self, moe_in, w, s):
    if self.main is None or self.main.s_mode != "engine":
      return jnp.zeros_like(moe_in)
    flat_args = (moe_in, *jax.tree_util.tree_leaves(w), *jax.tree_util.tree_leaves(s))
    p = self._match_plan("region_s", flat_args)
    if p is None or p.region_s is None:
      return jnp.zeros_like(moe_in)
    return p.region_s(*flat_args)[0]

  def post_combine(self, mlp_sum, h_skip):
    flat_args = (mlp_sum, *jax.tree_util.tree_leaves(h_skip))
    p = self._match_plan("region_p", flat_args)
    outs = p.region_p(*flat_args)
    out_def = p.out_treedef if p.out_treedef is not None else p.x_treedef
    return jax.tree_util.tree_unflatten(out_def, outs) if out_def is not None else outs[0]


# ---------------------------------------------------------------------------
# Call-argument classification (no `shape[0] == global_batch` guessing)
# ---------------------------------------------------------------------------


def classify_call_leaves(layer_cls, args, kwargs, x_in, config) -> tuple[list[str], list[str]]:
  """Classifies every array leaf of the layer call as 'batch' (split) or 'broadcast'; raises when unsure."""
  del config
  try:
    params = list(inspect.signature(layer_cls.__call__).parameters)[2:]
  except (TypeError, ValueError):
    params = []
  global_batch = x_in.shape[0]
  x_spec0 = None
  s = getattr(jax.typeof(x_in), "sharding", None)
  if s is not None and hasattr(s, "spec") and len(s.spec) > 0:
    x_spec0 = s.spec[0]

  def _one(name, leaf):
    if not (hasattr(leaf, "dtype") and hasattr(leaf, "shape")):
      return "static"
    if jnp.issubdtype(leaf.dtype, jnp.inexact):
      raise AutoFallback(
          "float_side_input",
          f"`{name}` is a float side input; its cotangent is not propagated by the batch-split engine yet",
      )
    if leaf.ndim == 0 or leaf.shape[0] != global_batch:
      if name in BATCH_MAJOR_ARGS:
        raise AutoFallback("side_input_shape", f"`{name}` should be batch-major but has shape {leaf.shape}")
      return "broadcast"
    if name in BATCH_MAJOR_ARGS:
      return "batch"
    if name in BROADCAST_ARGS:
      return "broadcast"
    ls = getattr(jax.typeof(leaf), "sharding", None)
    spec0 = ls.spec[0] if ls is not None and hasattr(ls, "spec") and len(ls.spec) > 0 else None
    if x_spec0 is not None and spec0 == x_spec0:
      return "batch"
    raise AutoFallback(
        "ambiguous_side_input",
        f"cannot tell whether `{name}` (shape {leaf.shape}) is batch-major; add it to BATCH_MAJOR_ARGS",
    )

  # Aligned with the engine's flattening: tree_flatten(tuple(args)) and tree_flatten(tuple(kwargs.items())).
  arg_kv, _ = jax.tree_util.tree_flatten_with_path(tuple(args))
  arg_cls = []
  for path, leaf in arg_kv:
    i = path[0].idx
    arg_cls.append(_one(params[i] if i < len(params) else f"arg{i}", leaf))
  items = tuple(kwargs.items())
  kw_kv, _ = jax.tree_util.tree_flatten_with_path(items)
  kw_cls = []
  for path, leaf in kw_kv:
    is_value = len(path) > 1 and getattr(path[1], "idx", None) == 1
    kw_cls.append(_one(items[path[0].idx][0], leaf) if is_value else "static")
  return arg_cls, kw_cls
