# Copyright 2023–2027 Google LLC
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

"""Multi-GPU parity and host-offload unit tests for batch-split and FSDP prefetch."""

from __future__ import annotations

import contextlib
import gc
import importlib
import os
import re
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax import ad_checkpoint
from jax.experimental import multihost_utils
import jax.numpy as jnp
from jax.sharding import AxisType, PartitionSpec
import numpy as np
import pytest

from maxtext.common.common_types import DECODING_ACTIVE_SEQUENCE_INDICATOR, MODEL_MODE_TRAIN, ShardMode
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.layers import batch_split
from maxtext.layers import fsdp_prefetch
from maxtext.layers import moe
from maxtext.layers import nnx_scan
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from tests.utils.test_helpers import get_test_config_path


def _gpu_hardware_mode() -> str:
  if jax.distributed.is_initialized() and jax.local_device_count() == 1:
    return "gpu_multiprocess"
  return "gpu"


def _make_gpu_dsv3_cfg(**overrides):
  """Builds a tiny BF16 DeepSeek-V3 config for fast multi-GPU batch-split tests."""
  defaults = {
      "model_name": "deepseek3-671b",
      "decoder_block": "deepseek",
      "override_model_config": True,
      "run_name": "batch_split_gpu_test",
      "hardware": _gpu_hardware_mode(),
      "skip_jax_distributed_system": True,
      "enable_checkpointing": False,
      "base_emb_dim": 32,
      "base_mlp_dim": 32,
      "base_moe_mlp_dim": 32,
      "base_num_query_heads": 4,
      "base_num_kv_heads": 4,
      "head_dim": 8,
      "q_lora_rank": 16,
      "kv_lora_rank": 16,
      "qk_nope_head_dim": 4,
      "qk_rope_head_dim": 4,
      "v_head_dim": 8,
      "vocab_size": 64,
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "n_routing_groups": 2,
      "topk_routing_group": 1,
      "shared_experts": 1,
      "first_num_dense_layers": 0,
      "base_num_decoder_layers": 1,
      "num_decoder_layers": 1,
      "max_target_length": 8,
      "per_device_batch_size": 2.0,
      "ici_data_parallelism": -1,
      "ici_fsdp_parallelism": 2,
      "ici_expert_parallelism": 2,
      "ici_tensor_parallelism": 1,
      "scan_layers": True,
      "sparse_matmul": True,
      "use_ring_of_experts": False,
      "use_ragged_sort": False,
      "ragged_buffer_factor": 2.0,
      "megablox": False,
      "use_tokamax_gmm": False,
      "use_gmm_v2": False,
      "attention": "dot_product",
      "dtype": "bfloat16",
      "weight_dtype": "bfloat16",
      "float32_gate_logits": True,
      "quantization": "",
      "use_qwix_quantization": False,
      "remat_policy": "full",
      "dropout_rate": 0.0,
      "load_balance_loss_weight": 0.05,
      "routed_bias": True,
      "routed_bias_update_rate": 0.01,
      "routed_score_func": "sigmoid",
      "enable_batch_split": False,
      "prefetch_fsdp_weights": False,
      "prefetch_fsdp_defer_grad_reduce_scatter": False,
      "shard_mode": "explicit",
      "param_scan_axis": 1,
  }
  defaults.update(overrides)
  args = ["", get_test_config_path()]
  for k, v in defaults.items():
    args.append(f"{k}={v}")
  return pyconfig.initialize(args)


class _TinyGpuMoELayer(nnx.Module):
  """Lightweight MoE layer exercising full homogeneous batch-split without attention overhead."""

  def __init__(self, cfg, mesh, *, rngs: nnx.Rngs):
    self.config = cfg
    self.mesh = mesh
    self.pre_proj = nnx.Param(jax.random.normal(rngs.params(), (cfg.emb_dim, cfg.emb_dim), cfg.weight_dtype) * 0.2)
    self.moe = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=cfg.moe_mlp_dim,
        rngs=rngs,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
    )

  def __call__(self, inputs, decoder_segment_ids, decoder_positions, deterministic, model_mode):
    del decoder_segment_ids, decoder_positions, deterministic
    inputs = ad_checkpoint.checkpoint_name(inputs, "decoder_layer_input")
    w_pre = self.pre_proj[...].astype(inputs.dtype)
    h = inputs + jnp.einsum("bse,ef->bsf", inputs, w_pre)
    out, lb_loss, bias_updates = self.moe(h, model_mode=model_mode)
    if lb_loss is not None:
      self.sow(nnx.Intermediate, "moe_lb_loss", lb_loss)
    if self.config.te_moe_block and isinstance(bias_updates, tuple) and len(bias_updates) == 3:
      total_recv_tokens, recv_capacity_per_rank, bias_updates = bias_updates
      self.sow(nnx.Intermediate, "te_moe_total_recv_tokens", total_recv_tokens)
      self.sow(nnx.Intermediate, "te_moe_recv_capacity_per_rank", recv_capacity_per_rank)
      self.sow(nnx.Intermediate, "te_moe_capacity_overflow", jnp.any(total_recv_tokens > recv_capacity_per_rank))
    if bias_updates is not None:
      self.sow(nnx.Intermediate, "moe_bias_updates", bias_updates)
    return h + out, None


class _ToyFsdpLayer(nnx.Module):
  """Minimal layer tagging `decoder_layer_input` and `mlpwi` for FSDP prefetch offload checks."""

  def __init__(self, dim: int, rngs: nnx.Rngs):
    self.kernel = nnx.Param(jax.random.normal(rngs.params(), (dim, dim)) / dim**0.5)

  def __call__(self, x):
    x = ad_checkpoint.checkpoint_name(x, "decoder_layer_input")
    h = ad_checkpoint.checkpoint_name(jnp.tanh(x @ self.kernel[...]), "mlpwi")
    return jnp.tanh(h), None


def _custom_remat_policy(cfg):
  if cfg.remat_policy != "custom":
    return None
  save_names, offload_names = maxtext_utils.get_save_and_offload_names(cfg)
  return jax.checkpoint_policies.save_and_offload_only_these_names(
      names_which_can_be_saved=save_names,
      names_which_can_be_offloaded=offload_names,
      offload_src="device",
      offload_dst="pinned_host",
  )


def _put_global(arr: jax.Array, sh) -> jax.Array:
  if jax.process_count() > 1 and isinstance(sh, jax.sharding.NamedSharding):
    host = np.asarray(arr)
    return jax.make_array_from_callback(host.shape, sh, lambda idx: host[idx])
  return jax.device_put(arr, sh)


def _to_host_np(arr) -> np.ndarray:
  if jax.process_count() > 1 and isinstance(arr, jax.Array) and arr.ndim > 0:
    arr = multihost_utils.process_allgather(arr, tiled=True)
  return np.asarray(arr, dtype=np.float32)


def _is_gate_bias_path(path) -> bool:
  names = tuple(getattr(k, "key", getattr(k, "name", str(k))) for k in path)
  return names[-2:] == ("gate", "bias") or names[-3:] == ("gate", "bias", "value")


_TIE_FREE_ROUTING_DIMS = 8


def _tie_free_router_rows(cfg) -> np.ndarray:
  """Returns `[_TIE_FREE_ROUTING_DIMS, num_experts]` router rows giving each token category a well-separated top-2.

  Category `c` selects routing group `c % n_routing_groups` and two adjacent in-group experts, so every expert serves
  the same number of categories. Logits are 2.0 / 1.5 for the chosen pair, <= 0.5 for the rest of the group and -1.0
  outside it, so top-2 and group selection have >= 1.0 logit margins that batch-split rounding cannot flip.
  """
  num_experts, n_groups = cfg.num_experts, cfg.n_routing_groups
  if cfg.num_experts_per_tok != 2 or cfg.topk_routing_group != 1 or num_experts % n_groups:
    raise ValueError("Tie-free routing expects num_experts_per_tok=2, topk_routing_group=1 and equal-size groups.")
  group_size = num_experts // n_groups
  rows = np.full((_TIE_FREE_ROUTING_DIMS, num_experts), -1.0)
  for c in range(_TIE_FREE_ROUTING_DIMS):
    base = (c % n_groups) * group_size
    first = (c // n_groups) % group_size
    for rank in range(group_size):
      rows[c, base + (first + rank) % group_size] = (2.0, 1.5)[rank] if rank < 2 else 0.5 - 0.25 * (rank - 2)
  return rows


def _tie_free_param(cfg, path, arr: np.ndarray, matched: set[str]) -> np.ndarray:
  """Makes routing depend only on input dims `[:_TIE_FREE_ROUTING_DIMS]`, which every layer passes through unchanged.

  Zeroing those output columns of `pre_proj` and `wo` keeps them bit-exactly equal to the one-hot token category
  from `_make_inputs(..., tie_free_routing=True)` in every layer, and the router reads only those rows.
  """
  names = tuple(getattr(k, "key", getattr(k, "name", str(k))) for k in path)
  names = names[:-1] if names and names[-1] == "value" else names
  dims = _TIE_FREE_ROUTING_DIMS
  if names[-2:] == ("gate", "kernel"):
    if arr.shape[0] != cfg.emb_dim or arr.shape[-1] != cfg.num_experts:
      raise AssertionError(f"Unexpected gate.kernel shape {arr.shape}")
    rows = _tie_free_router_rows(cfg)
    arr = np.zeros_like(arr)
    arr[:dims] = rows.reshape((dims,) + (1,) * (arr.ndim - 2) + (cfg.num_experts,))
    matched.add("gate")
  elif names[-1:] == ("pre_proj",) or names[-2:] == ("moe", "wo"):
    if arr.shape[-1] != cfg.emb_dim:
      raise AssertionError(f"Unexpected {names[-1]} shape {arr.shape}")
    arr = arr.copy()
    arr[..., :dims] = 0.0
    matched.add(names[-1])
  elif _is_gate_bias_path(path):
    arr = np.zeros_like(arr)
  return arr


def _init_stack(cfg, mesh, *, length: int, skew_expert0: bool = False, tie_free_routing: bool = False):
  """Initializes a deterministic sharded `_TinyGpuMoELayer` stack."""

  def _make():
    stack = nnx_scan.create_scanned_layers(
        lambda r: _TinyGpuMoELayer(cfg, mesh, rngs=r),
        length=length,
        param_scan_axis=cfg.param_scan_axis,
        metadata_axis_name="layers",
        rngs=nnx.Rngs(params=0),
    )
    nnx.pop(stack, nnx.RngState, nnx.RngCount)
    return stack

  abs_stack = nnx.eval_shape(_make)
  gd, abs_params, abs_state = nnx.split(abs_stack, nnx.Param, ...)
  rng = np.random.default_rng(17)
  param_std = 0.1 * min(1.0, (32.0 / cfg.emb_dim) ** 0.5)
  skewed = False
  tie_free_matched: set[str] = set()

  def _skewed_bias(shape, dtype, *, scan_axis: int):
    arr_np = np.full(shape, -10.0, dtype=np.float32)
    # Unscanned gate.bias is 1D (num_experts,); state vars (MoEBiasVar) scan on axis 0 -> (length, num_experts).
    expert_axis = 0 if (scan_axis == 1 and len(shape) > 1) else -1
    assert shape[expert_axis] == cfg.num_experts, f"Unexpected gate.bias shape {shape} (num_experts={cfg.num_experts})"
    idx = [slice(None)] * len(shape)
    idx[expert_axis] = 0
    arr_np[tuple(idx)] = 20.0
    return jnp.asarray(arr_np, dtype=dtype)

  def _fill_param(path, leaf, sh):
    nonlocal skewed
    if not hasattr(leaf, "shape"):
      return leaf
    if skew_expert0 and _is_gate_bias_path(path):
      arr = _skewed_bias(leaf.shape, leaf.dtype, scan_axis=cfg.param_scan_axis)
      skewed = True
    elif jnp.issubdtype(leaf.dtype, jnp.floating):
      arr_np = rng.normal(0.0, param_std, size=leaf.shape)
      if tie_free_routing:
        arr_np = _tie_free_param(cfg, path, arr_np, tie_free_matched)
      arr = jnp.asarray(arr_np, dtype=leaf.dtype)
    else:
      arr = jnp.zeros(leaf.shape, dtype=leaf.dtype)
    return _put_global(arr, sh)

  def _fill_state(path, leaf, sh):
    nonlocal skewed
    if not hasattr(leaf, "shape"):
      return leaf
    if skew_expert0 and _is_gate_bias_path(path):
      arr = _skewed_bias(leaf.shape, leaf.dtype, scan_axis=0)
      skewed = True
    else:
      arr = jnp.zeros(leaf.shape, dtype=leaf.dtype)
    return _put_global(arr, sh)

  param_shardings = sharding.nnx_construct_named_sharding(abs_params, mesh)
  state_shardings = sharding.nnx_construct_named_sharding(abs_state, mesh)
  params = jax.tree_util.tree_map_with_path(_fill_param, abs_params, param_shardings)
  state = jax.tree_util.tree_map_with_path(_fill_state, abs_state, state_shardings)
  if skew_expert0 and not skewed:
    raise AssertionError("skew_expert0=True did not match any gate.bias variable.")
  if tie_free_routing and tie_free_matched != {"gate", "pre_proj", "wo"}:
    raise AssertionError(f"tie_free_routing matched {sorted(tie_free_matched)}, expected gate/pre_proj/wo.")
  return gd, params, state


def _make_graphdef(cfg, mesh, *, length: int):
  """Returns the NNX GraphDef for a scanned `_TinyGpuMoELayer` stack."""

  def _make():
    stack = nnx_scan.create_scanned_layers(
        lambda r: _TinyGpuMoELayer(cfg, mesh, rngs=r),
        length=length,
        param_scan_axis=cfg.param_scan_axis,
        metadata_axis_name="layers",
        rngs=nnx.Rngs(params=0),
    )
    nnx.pop(stack, nnx.RngState, nnx.RngCount)
    return stack

  return nnx.split(nnx.eval_shape(_make), nnx.Param, ...)[0]


def _make_inputs(cfg, mesh, *, tie_free_routing: bool = False):
  """Creates deterministic sharded input activations, segment IDs, and positions."""
  batch = int(cfg.global_batch_size_to_train_on)
  seq_len = cfg.max_target_length
  x_np = np.random.default_rng(7).normal(0.0, 0.5, size=(batch, seq_len, cfg.emb_dim))
  if tie_free_routing:
    # One-hot token category (position mod 8) in the routing dims; see `_tie_free_param`.
    x_np[..., :_TIE_FREE_ROUTING_DIMS] = 0.0
    x_np[:, np.arange(seq_len), np.arange(seq_len) % _TIE_FREE_ROUTING_DIMS] = 1.0
  x = jnp.asarray(x_np, dtype=cfg.dtype)
  seg = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR, dtype=jnp.int32)
  pos = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None], (batch, seq_len))
  if cfg.shard_mode == ShardMode.EXPLICIT or jax.process_count() > 1:
    act_sh = jax.sharding.NamedSharding(
        mesh,
        sharding.logical_to_mesh_axes(
            ("activation_batch", "activation_length", "activation_embed"), mesh, rules=cfg.logical_axis_rules
        ),
    )
    tok_sh = jax.sharding.NamedSharding(
        mesh,
        sharding.logical_to_mesh_axes(("activation_batch", "activation_length"), mesh, rules=cfg.logical_axis_rules),
    )
    x = _put_global(x, act_sh)
    seg = _put_global(seg, tok_sh)
    pos = _put_global(pos, tok_sh)
  return x, seg, pos


def _find_by_suffix(tree, suffix: str) -> list:
  found = []
  if isinstance(tree, dict):
    for k, v in tree.items():
      if k == suffix:
        found.append(v)
      else:
        found.extend(_find_by_suffix(v, suffix))
  return found


def _run_stack(cfg, mesh, gd, params, state, x, seg, pos, *, length: int, trace_jaxpr: bool = False):
  """Runs forward + backward on `_TinyGpuMoELayer` stack (batch-split when `cfg.enable_batch_split`)."""
  layer_args = (seg, pos, True, MODEL_MODE_TRAIN)
  policy = _custom_remat_policy(cfg)

  def loss_fn(p, x_in):
    layers = nnx.merge(gd, p, state, copy=True)
    if cfg.enable_batch_split:
      out = batch_split.apply_layers_with_batch_split(
          layers,
          x_in,
          *layer_args,
          length=length,
          mesh=mesh,
          config=cfg,
          remat_policy=policy,
          prevent_cse=False,
      )
      if out is None:
        raise AssertionError("enable_batch_split=True unexpectedly fell back to the regular scan.")
      y = out[0]
    else:
      y = nnx_scan.apply_scanned_layers(
          layers,
          x_in,
          length=length,
          param_scan_axis=cfg.param_scan_axis,
          apply_fn=lambda lyr, carry: lyr(carry, *layer_args)[0],
          remat=True,
      )
    inter = nnx.pop(layers, nnx.Intermediate)
    inter_dict = inter.to_pure_dict() if len(inter) > 0 else {}
    loss = jnp.mean(y.astype(jnp.float32) ** 2)
    lb_vals = _find_by_suffix(inter_dict, "moe_lb_loss")
    if lb_vals:
      lb_stacked = jnp.concatenate([jnp.ravel(jnp.asarray(v[0] if isinstance(v, tuple) else v)) for v in lb_vals])
      loss = loss + jnp.sum(lb_stacked)
    return loss, inter_dict

  vg = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)
  compiler_options = _gpu_ragged_a2a_compiler_options()
  (loss, inter_dict), grads = jax.jit(vg, compiler_options=compiler_options)(params, x)
  jax.block_until_ready((loss, grads, inter_dict))
  loss_np = _to_host_np(loss)
  jaxpr_text = str(jax.make_jaxpr(vg)(params, x)) if trace_jaxpr else None
  jax.clear_caches()
  gc.collect()
  return loss_np, grads, inter_dict, jaxpr_text


def _gpu_ragged_a2a_compiler_options() -> dict[str, bool] | None:
  """Returns compiler_options for single-host GPU `ragged_all_to_all` tests.

  XLA enables `--xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl`
  by default, which registers NCCL symmetric memory windows per executable. On
  single-host GPUs (including pre-Hopper A100s where symmetric-memory barriers
  are not supported, and when compiling consecutive `ragged_all_to_all`
  executables in one process), disable the NCCL barrier unless explicitly
  configured via `XLA_FLAGS` so XLA uses the direct peer-to-peer one-shot
  barrier kernel instead.
  """
  if jax.process_count() != 1:
    return None
  xla_flags = os.environ.get("XLA_FLAGS", "")
  if any(
      flag in xla_flags
      for flag in (
          "xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl",
          "xla_gpu_experimental_enable_nccl_symmetric_buffers",
          "xla_gpu_experimental_ragged_all_to_all_use_device_kernel",
      )
  ):
    return None
  if not any(d.platform == "gpu" for d in jax.local_devices()):
    return None
  return {"xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl": False}


def _te_moe_gpu_skip_reason(*, require_mxfp8: bool) -> str | None:
  """Returns a skip reason if this GPU environment cannot execute TE 3.1 MoE batch-split tests."""
  try:
    from maxtext.layers import batch_split_te_moe  # pylint: disable=import-outside-toplevel
  except ImportError as exc:
    return f"batch_split_te_moe unavailable: {exc}"
  reason = batch_split_te_moe.check_te_moe_batch_split_supported()
  if reason is not None:
    return reason
  cc = _min_gpu_compute_capability()
  min_cc = (10, 0) if require_mxfp8 else (9, 0)
  if cc is None or cc < min_cc:
    return f"TE MoE batch-split requires SM >= {min_cc[0]}.{min_cc[1]}, got {cc}."
  if jax.local_device_count() != 1:
    try:
      from transformer_engine.jax.cpp_extensions import ep as te_ep  # pylint: disable=import-outside-toplevel

      use_borrowed = getattr(te_ep, "use_nccl_comm_from_xla", None)
      if not callable(use_borrowed) or not use_borrowed():
        return "TE MoE EP requires 1 local GPU per process or borrowed XLA NCCL comm."
    except ImportError as exc:
      return f"TE EP unavailable: {exc}"
  return None


@contextlib.contextmanager
def _te_shard_guard():
  """Enters TE's global_shard_guard with MaxText's MeshResource without swallowing body exceptions."""
  try:
    te_sharding = importlib.import_module("transformer_engine.jax.sharding")
  except ImportError:
    yield
    return
  mesh_resource = te_sharding.MeshResource(
      dp_resource="data",
      tp_resource="tensor",
      tpsp_resource="tensor_sequence",
      fsdp_resource="fsdp",
      pp_resource=None,
      cp_resource="context",
      ep_resource="expert",
  )
  with te_sharding.global_shard_guard(mesh_resource):
    yield


_ACTIVE_TE_MOE_MESH: list[jax.sharding.Mesh | None] = [None]


def _as_auto_mesh(mesh):
  """Returns an AxisType.Auto view of `mesh` suitable for TE EP bootstrap/finalize."""
  if isinstance(mesh, jax.sharding.Mesh) and any(
      ax_type == AxisType.Explicit for ax_type in getattr(mesh, "axis_types", ())
  ):
    return jax.sharding.Mesh(mesh.devices, mesh.axis_names)
  return mesh


def _finalize_te_moe_ep(mesh=None, *, enter_shard_guard: bool = True) -> None:
  """Finalizes any active TE NCCL-EP group and resets MaxText's cached bootstrap signature."""
  if getattr(max_utils, "_te_moe_bootstrap_signature", None) is None:
    _ACTIVE_TE_MOE_MESH[0] = None
    return
  try:
    te_ep = importlib.import_module("transformer_engine.jax.ep")
  except ImportError:
    return
  finalize_fn = getattr(te_ep, "ep_finalize", None)
  if not callable(finalize_fn):
    return
  jax.effects_barrier()
  finalize_mesh = _ACTIVE_TE_MOE_MESH[0] if _ACTIVE_TE_MOE_MESH[0] is not None else _as_auto_mesh(mesh)
  guard_ctx = _te_shard_guard() if enter_shard_guard else contextlib.nullcontext()
  with guard_ctx:
    if isinstance(finalize_mesh, jax.sharding.Mesh):
      with jax.set_mesh(finalize_mesh), finalize_mesh:
        finalize_fn()
    else:
      finalize_fn()
  max_utils._te_moe_bootstrap_signature = None  # pylint: disable=protected-access
  _ACTIVE_TE_MOE_MESH[0] = None


@contextlib.contextmanager
def _te_moe_ep_context(cfg, mesh, shaped_batch):
  """Enters TE's shard guard and bootstraps TE EP, finalizing first if switching EP topologies."""
  with _te_shard_guard():
    try:
      max_utils.maybe_bootstrap_te_moe(cfg, mesh, shaped_batch)
    except ValueError as exc:
      if "already bootstrapped" not in str(exc):
        raise
      te_ep = importlib.import_module("transformer_engine.jax.ep")
      if not callable(getattr(te_ep, "ep_finalize", None)):
        raise
      _finalize_te_moe_ep(mesh, enter_shard_guard=False)
      max_utils.maybe_bootstrap_te_moe(cfg, mesh, shaped_batch)
    _ACTIVE_TE_MOE_MESH[0] = _as_auto_mesh(mesh)
    yield


def _min_gpu_compute_capability() -> tuple[int, int] | None:
  """Returns the minimum local GPU `(major, minor)` compute capability, or None."""
  ccs = []
  for dev in jax.local_devices():
    if dev.platform != "gpu":
      return None
    raw = getattr(dev, "compute_capability", None)
    if raw is None:
      return None
    parts = str(raw).split(".")
    ccs.append((int(parts[0]), int(parts[1]) if len(parts) > 1 else 0))
  return min(ccs) if ccs else None


@pytest.mark.gpu_only
class BatchSplitGpuTest(parameterized.TestCase):
  """Multi-GPU parity and pinned-host offload tests for batch-split and FSDP prefetch."""

  def tearDown(self):
    super().tearDown()
    jax.clear_caches()
    gc.collect()

  @classmethod
  def tearDownClass(cls):
    try:
      _finalize_te_moe_ep()
    finally:
      super().tearDownClass()

  def _require_devices(self, count: int) -> None:
    """Skips the test when fewer than `count` GPU devices are visible."""
    if jax.device_count() < count:
      self.skipTest(f"Requires at least {count} GPU devices, got {jax.device_count()}.")

  def _assert_loss_and_grads_close(
      self, got_loss, ref_loss, got_grads, ref_grads, *, rtol=5e-2, atol=2e-2, scale_atol_to_ref=False
  ):
    """Asserts scalar loss and every gradient leaf are finite and match within tolerance."""
    self.assertTrue(bool(np.isfinite(got_loss)), f"Non-finite loss: {got_loss}")
    self.assertTrue(bool(np.isfinite(ref_loss)), f"Non-finite ref loss: {ref_loss}")
    np.testing.assert_allclose(got_loss, ref_loss, rtol=rtol, atol=atol, err_msg="Loss mismatch")
    ref_items, ref_def = jax.tree_util.tree_flatten_with_path(ref_grads)
    got_items, got_def = jax.tree_util.tree_flatten_with_path(got_grads)
    self.assertEqual(got_def, ref_def)
    for (path, r), (_, g) in zip(ref_items, got_items):
      r_np = _to_host_np(r)
      g_np = _to_host_np(g)
      self.assertTrue(bool(np.all(np.isfinite(g_np))), f"Non-finite grad at {jax.tree_util.keystr(path)}")
      leaf_atol = atol * max(float(np.max(np.abs(r_np))), 1e-6) if scale_atol_to_ref else atol
      np.testing.assert_allclose(
          g_np, r_np, rtol=rtol, atol=leaf_atol, err_msg=f"Grad mismatch at {jax.tree_util.keystr(path)}"
      )

  def _run_parity(self, ref_cfg, bs_cfg, *, length: int, expect_ragged: bool, skew_expert0: bool = False):
    """Runs regular scan vs batch-split, asserting pipeline engagement and loss/grad parity."""
    mesh = maxtext_utils.get_mesh_from_config(ref_cfg)
    pipe_fn = batch_split._custom_vjp_batch_split_pipeline  # pylint: disable=protected-access
    with nn_partitioning.axis_rules(ref_cfg.logical_axis_rules), jax.set_mesh(mesh):
      gd_ref, params, state = _init_stack(ref_cfg, mesh, length=length, skew_expert0=skew_expert0)
      gd_bs = _make_graphdef(bs_cfg, mesh, length=length)
      x, seg, pos = _make_inputs(ref_cfg, mesh)
      ref_loss, ref_grads, _, _ = _run_stack(ref_cfg, mesh, gd_ref, params, state, x, seg, pos, length=length)
      with mock.patch.object(batch_split, "_custom_vjp_batch_split_pipeline", wraps=pipe_fn) as bs_spy:
        bs_loss, bs_grads, bs_inter, _ = _run_stack(bs_cfg, mesh, gd_bs, params, state, x, seg, pos, length=length)
    self.assertEqual(bs_spy.call_count, 1, "Homogeneous batch-split pipeline did not engage.")
    self.assertEqual(bs_spy.call_args.args[10].ragged_a2a, expect_ragged)
    self._assert_loss_and_grads_close(bs_loss, ref_loss, bs_grads, ref_grads)
    return bs_inter

  # PR coverage: `test_ragged_a2a_ep2_fsdp2_explicit_prefetch_parity` (`rbf2`).
  @pytest.mark.scheduled_only
  def test_ragged_a2a_ep2_fsdp1_auto_parity(self):
    self._require_devices(2)
    common = {
        "ici_fsdp_parallelism": 1,
        "ici_expert_parallelism": 2,
        "shard_mode": "auto",
        "ragged_buffer_factor": 2.0,
        "use_ring_of_experts": False,
    }
    self._run_parity(
        _make_gpu_dsv3_cfg(enable_batch_split=False, **common),
        _make_gpu_dsv3_cfg(enable_batch_split=True, **common),
        length=2,
        expect_ragged=True,
    )

  @parameterized.named_parameters(("rbf2", 2.0))
  def test_ragged_a2a_ep2_fsdp2_explicit_prefetch_parity(self, rbf: float):
    self._run_ragged_a2a_ep2_fsdp2_explicit_prefetch_parity(rbf)

  # PR coverage: `test_ragged_a2a_ep2_fsdp2_explicit_prefetch_parity` (`rbf2`).
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(("dropless", -1.0))
  def test_ragged_a2a_ep2_fsdp2_explicit_prefetch_parity_extended(self, rbf: float):
    self._run_ragged_a2a_ep2_fsdp2_explicit_prefetch_parity(rbf)

  def _run_ragged_a2a_ep2_fsdp2_explicit_prefetch_parity(self, rbf: float):
    """Runs EP=2, FSDP=2 explicit-sharding ragged A2A parity with FSDP prefetch."""
    self._require_devices(4)
    common = {
        "ici_fsdp_parallelism": 2,
        "ici_expert_parallelism": 2,
        "shard_mode": "explicit",
        "ragged_buffer_factor": rbf,
        "use_ring_of_experts": False,
    }
    pin_fn = fsdp_prefetch._pin_scatter_dim_major  # pylint: disable=protected-access
    with mock.patch.object(fsdp_prefetch, "_pin_scatter_dim_major", wraps=pin_fn) as pin_spy:
      self._run_parity(
          _make_gpu_dsv3_cfg(enable_batch_split=False, **common),
          _make_gpu_dsv3_cfg(
              enable_batch_split=True,
              prefetch_fsdp_weights=True,
              prefetch_fsdp_defer_grad_reduce_scatter=True,
              **common,
          ),
          length=2,
          expect_ragged=True,
      )
    self.assertEqual(pin_spy.call_count, 0, "TPU layout pin must not fire on GPU.")

  # PR coverage: `test_ragged_a2a_ep2_fsdp2_explicit_prefetch_parity` (`rbf2`).
  @pytest.mark.scheduled_only
  def test_ragged_a2a_ep4_prefuse_parity(self):
    self._require_devices(4)
    common = {
        "ici_fsdp_parallelism": 1,
        "ici_expert_parallelism": 4,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "n_routing_groups": 2,
        "topk_routing_group": 1,
        "per_device_batch_size": 4.0,
        "shard_mode": "explicit",
        "ragged_buffer_factor": 2.0,
        "prefuse_moe_weights": True,
        "use_ring_of_experts": False,
    }
    with mock.patch.object(max_logging, "warning", wraps=max_logging.warning) as warn_spy:
      self._run_parity(
          _make_gpu_dsv3_cfg(enable_batch_split=False, **common),
          _make_gpu_dsv3_cfg(enable_batch_split=True, **common),
          length=2,
          expect_ragged=True,
      )
    sc_warns = [str(c) for c in warn_spy.call_args_list if "moe_sc_gather_reduce" in str(c)]
    self.assertEqual(sc_warns, [], f"Unexpected TPU SparseCore warning on GPU: {sc_warns}")

  # PR coverage: `test_ragged_a2a_ep2_fsdp2_explicit_prefetch_parity` (`rbf2`).
  @pytest.mark.scheduled_only
  def test_roe_ep2_fsdp2_ragged_sort_parity(self):
    self._require_devices(4)
    common = {
        "ici_fsdp_parallelism": 2,
        "ici_expert_parallelism": 2,
        "shard_mode": "explicit",
        "use_ring_of_experts": True,
        "use_ragged_sort": True,
        "ragged_buffer_factor": 2.0,
    }
    self._run_parity(
        _make_gpu_dsv3_cfg(enable_batch_split=False, **common),
        _make_gpu_dsv3_cfg(enable_batch_split=True, prefetch_fsdp_weights=True, **common),
        length=2,
        expect_ragged=False,
    )

  # PR coverage: `test_fsdp_prefetch_decoder_layer_input_offload` and `fsdp_prefetch_test.py`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("explicit", "explicit", 2, 2, True),
      ("auto", "auto", 1, 4, False),
  )
  def test_batch_split_decoder_layer_input_offload(
      self, shard_mode: str, fsdp: int, ep: int, prefetch_fsdp_weights: bool
  ):
    self._require_devices(4)
    # length=6 engages ordered unroll=2 host-stack offloading (`(length - 2) // 2 >= 2`).
    length = 6
    common = {
        "ici_fsdp_parallelism": fsdp,
        "ici_expert_parallelism": ep,
        "shard_mode": shard_mode,
        "use_ring_of_experts": False,
        "ragged_buffer_factor": 2.0,
        "enable_batch_split": True,
        "prefetch_fsdp_weights": prefetch_fsdp_weights,
        "remat_policy": "custom",
    }
    cfg_dev = _make_gpu_dsv3_cfg(decoder_layer_input="device", **common)
    cfg_off = _make_gpu_dsv3_cfg(decoder_layer_input="offload", **common)
    mesh = maxtext_utils.get_mesh_from_config(cfg_dev)
    with nn_partitioning.axis_rules(cfg_dev.logical_axis_rules), jax.set_mesh(mesh):
      gd_dev, params, state = _init_stack(cfg_dev, mesh, length=length)
      gd_off = _make_graphdef(cfg_off, mesh, length=length)
      x, seg, pos = _make_inputs(cfg_dev, mesh)
      loss_dev, grads_dev, _, jaxpr_dev = _run_stack(
          cfg_dev, mesh, gd_dev, params, state, x, seg, pos, length=length, trace_jaxpr=True
      )
      loss_off, grads_off, _, jaxpr_off = _run_stack(
          cfg_off, mesh, gd_off, params, state, x, seg, pos, length=length, trace_jaxpr=True
      )
    self._assert_loss_and_grads_close(loss_off, loss_dev, grads_off, grads_dev, rtol=2e-2, atol=1e-2)
    self.assertRegex(jaxpr_off, r"= device_put\b")
    self.assertRegex(jaxpr_off, r"MemorySpace\.Host|pinned_host")
    self.assertNotRegex(jaxpr_dev, r"MemorySpace\.Host|pinned_host")

  # PR coverage: `test_fsdp_prefetch_decoder_layer_input_offload` and `fsdp_prefetch_test.py`.
  @pytest.mark.scheduled_only
  def test_batch_split_moe_x_sorted_offload(self):
    self._require_devices(4)
    length = 4
    common = {
        "ici_fsdp_parallelism": 2,
        "ici_expert_parallelism": 2,
        "shard_mode": "explicit",
        "use_ring_of_experts": False,
        "ragged_buffer_factor": 2.0,
        "enable_batch_split": True,
        "prefetch_fsdp_weights": True,
        "remat_policy": "custom",
        "decoder_layer_input": "device",
    }
    cfg_remat = _make_gpu_dsv3_cfg(moe_x_sorted="remat", **common)
    cfg_off = _make_gpu_dsv3_cfg(moe_x_sorted="offload", **common)
    mesh = maxtext_utils.get_mesh_from_config(cfg_remat)
    with nn_partitioning.axis_rules(cfg_remat.logical_axis_rules), jax.set_mesh(mesh):
      gd_remat, params, state = _init_stack(cfg_remat, mesh, length=length)
      gd_off = _make_graphdef(cfg_off, mesh, length=length)
      x, seg, pos = _make_inputs(cfg_remat, mesh)
      loss_remat, grads_remat, _, jaxpr_remat = _run_stack(
          cfg_remat, mesh, gd_remat, params, state, x, seg, pos, length=length, trace_jaxpr=True
      )
      loss_off, grads_off, _, jaxpr_off = _run_stack(
          cfg_off, mesh, gd_off, params, state, x, seg, pos, length=length, trace_jaxpr=True
      )
    self._assert_loss_and_grads_close(loss_off, loss_remat, grads_off, grads_remat, rtol=2e-2, atol=1e-2)
    self.assertRegex(jaxpr_off, r"= device_put\b", "Expected moe_x_sorted='offload' to emit device_put.")
    self.assertRegex(
        jaxpr_off,
        r"MemorySpace\.Host|pinned_host",
        "Expected moe_x_sorted='offload' to target host memory.",
    )
    self.assertNotRegex(jaxpr_remat, r"= device_put\b", "Expected moe_x_sorted='remat' to emit no device_put.")

  def test_fsdp_prefetch_decoder_layer_input_offload(self):
    self._require_devices(4)
    n_dev = jax.device_count()
    length = 6
    dim = ((16 + n_dev - 1) // n_dev) * n_dev
    batch = ((8 + n_dev - 1) // n_dev) * n_dev
    mesh = jax.make_mesh((n_dev,), ("fsdp",), axis_types=(AxisType.Explicit,))
    layers = [_ToyFsdpLayer(dim, nnx.Rngs(params=i)) for i in range(length)]
    graphdef = nnx.graphdef(layers[0])
    params = jax.tree.map(lambda *xs: jnp.stack(xs), *[nnx.state(l, nnx.Param) for l in layers])
    x_np = np.random.default_rng(0).standard_normal((batch, dim)).astype(np.float32)

    def _run_mode(mode: str):
      cfg = types.SimpleNamespace(
          param_scan_axis=0,
          shard_mode=ShardMode.EXPLICIT,
          debug_sharding=False,
          prefetch_fsdp_defer_grad_reduce_scatter=True,
          remat_policy="custom",
          decoder_layer_input=mode,
      )
      offload = mode == "offload"
      policy = jax.checkpoint_policies.save_and_offload_only_these_names(
          names_which_can_be_saved=["mlpwi"] + ([] if offload else ["decoder_layer_input"]),
          names_which_can_be_offloaded=["decoder_layer_input"] if offload else [],
          offload_src="device",
          offload_dst="pinned_host",
      )

      def loss(p, x):
        y, _, _ = fsdp_prefetch.apply_layers_with_fsdp_prefetch(
            nnx.merge(graphdef, p), x, length=length, mesh=mesh, config=cfg, remat_policy=policy
        )
        return (y * y).sum()

      p_sharding = jax.sharding.NamedSharding(mesh, PartitionSpec(None, "fsdp", None))
      x_sharding = jax.sharding.NamedSharding(mesh, PartitionSpec("fsdp", None))
      with jax.set_mesh(mesh):
        p_sh = jax.tree.map(lambda v: _put_global(v, p_sharding), params)
        x_sh = _put_global(x_np, x_sharding)
        grads = jax.jit(jax.grad(loss))(p_sh, x_sh)
        jaxpr = str(jax.make_jaxpr(jax.grad(loss))(p_sh, x_sh))
      return grads, jaxpr

    g_dev, j_dev = _run_mode("device")
    g_off, j_off = _run_mode("offload")
    for gd_leaf, go_leaf in zip(jax.tree.leaves(g_dev), jax.tree.leaves(g_off)):
      np.testing.assert_allclose(_to_host_np(go_leaf), _to_host_np(gd_leaf), rtol=1e-5, atol=1e-5)
    self.assertEqual(len(re.findall(r"= device_put\b", j_off)), 4, j_off)
    self.assertNotRegex(j_dev, r"= device_put\b")

  # PR coverage: `test_ragged_a2a_ep2_fsdp2_explicit_prefetch_parity` and `moe_test.py::TeGroupedGemmV2UnitTest`.
  @pytest.mark.scheduled_only
  def test_ragged_a2a_te_grouped_gemm_v2_parity(self):
    self._require_devices(4)
    cc = _min_gpu_compute_capability()
    if cc is None or cc < (9, 0):
      self.skipTest(f"TE v2 grouped GEMM requires SM >= 9.0, got {cc}.")
    is_v2_supported = getattr(config_types, "is_te_grouped_gemm_v2_supported", None)
    if not callable(is_v2_supported) or not is_v2_supported(jnp.bfloat16):  # pylint: disable=not-callable
      self.skipTest("TE v2 grouped GEMM is not supported for bfloat16 in this environment.")

    cases = (
        ("ep4_rbf2", 4, 1, 8, False, False, 2.0, False),
        ("ep2_fsdp2_bias_prefuse", 2, 2, 4, True, True, 2.0, False),
        ("ep4_rbf1p5_empty_shards", 4, 1, 8, False, False, 1.5, True),
    )
    for name, ep, fsdp, num_experts, mlp_bias, prefuse, rbf, skew in cases:
      with self.subTest(case=name):
        common = {
            "ici_expert_parallelism": ep,
            "ici_fsdp_parallelism": fsdp,
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "n_routing_groups": 2,
            "topk_routing_group": 1,
            "per_device_batch_size": 4.0 if ep == 4 else 2.0,
            "shard_mode": "explicit",
            "use_ring_of_experts": False,
            "ragged_buffer_factor": rbf,
            "mlp_bias": mlp_bias,
            "prefuse_moe_weights": prefuse,
            "enable_batch_split": True,
            "prefetch_fsdp_weights": fsdp > 1,
        }
        ref_cfg = _make_gpu_dsv3_cfg(use_te_grouped_gemm=False, **common)
        te_cfg = _make_gpu_dsv3_cfg(use_te_grouped_gemm=True, **common)
        mesh = maxtext_utils.get_mesh_from_config(ref_cfg)
        with nn_partitioning.axis_rules(ref_cfg.logical_axis_rules), jax.set_mesh(mesh):
          gd_ref, params, state = _init_stack(ref_cfg, mesh, length=2, skew_expert0=skew)
          gd_te = _make_graphdef(te_cfg, mesh, length=2)
          x, seg, pos = _make_inputs(ref_cfg, mesh)
          ref_loss, ref_grads, _, _ = _run_stack(ref_cfg, mesh, gd_ref, params, state, x, seg, pos, length=2)
          te_loss, te_grads, _, _ = _run_stack(te_cfg, mesh, gd_te, params, state, x, seg, pos, length=2)
        self._assert_loss_and_grads_close(te_loss, ref_loss, te_grads, ref_grads)

  @parameterized.named_parameters(
      ("mxfp8_remat", "te_mxfp8", "remat", 1e-1, 5e-2),
      ("mxfp8_device", "te_mxfp8", "device", 1e-1, 5e-2),
      ("bf16_device", "te_no_quant", "device", 1e-1, 5e-2),
  )
  def test_te_moe_ep4_fsdp1_parity(self, te_gmm_quant: str, disp_loc: str, rtol: float, atol: float):
    self._require_devices(4)
    skip = _te_moe_gpu_skip_reason(require_mxfp8=te_gmm_quant == "te_mxfp8")
    if skip is not None:
      self.skipTest(skip)
    common = {
        "base_emb_dim": 512,
        "base_mlp_dim": 256,
        "base_moe_mlp_dim": 256,
        "max_target_length": 64,
        "per_device_batch_size": 4.0,
        "ici_expert_parallelism": 4,
        "ici_fsdp_parallelism": 1,
        "num_experts": 8,  # 2 local experts/rank keeps int64 offsets 16B-aligned for MXFP8 requantize.
        "num_experts_per_tok": 2,
        "n_routing_groups": 2,
        "topk_routing_group": 1,
        "shard_mode": "auto",
        "te_moe_block": True,
        "te_gmm_quantization": te_gmm_quant,
        "prefuse_moe_weights": True,
        "ragged_buffer_factor": 2.0,
        "remat_policy": "custom",
        "decoder_layer_input": "device",
        "te_moe_dispatch_remat_location": disp_loc,
        "check_vma": False,
        # TE's batch-level aux loss (sum_e P_e * N_e / T^2) is evaluated per microbatch under batch-split
        # (as with gradient_accumulation_steps=2), so exact grad parity uses aux-loss-free DSv3 routing.
        "load_balance_loss_weight": 0.0,
        "routed_bias_update_rate": 0.001,
    }
    ref_cfg = _make_gpu_dsv3_cfg(enable_batch_split=False, **common)
    bs_cfg = _make_gpu_dsv3_cfg(enable_batch_split=True, **common)
    mesh = maxtext_utils.get_mesh_from_config(ref_cfg)
    shaped_batch = maxtext_utils.get_shaped_batch(ref_cfg)
    try:
      with _te_moe_ep_context(ref_cfg, mesh, shaped_batch):
        with nn_partitioning.axis_rules(ref_cfg.logical_axis_rules), jax.set_mesh(mesh):
          gd_ref, params, state = _init_stack(ref_cfg, mesh, length=2, tie_free_routing=True)
          gd_bs = _make_graphdef(bs_cfg, mesh, length=2)
          x, seg, pos = _make_inputs(ref_cfg, mesh, tie_free_routing=True)
          ref_loss, ref_grads, _, _ = _run_stack(ref_cfg, mesh, gd_ref, params, state, x, seg, pos, length=2)
          bs_loss, bs_grads, bs_inter, _ = _run_stack(bs_cfg, mesh, gd_bs, params, state, x, seg, pos, length=2)
    except ValueError as exc:
      if "already bootstrapped" in str(exc):
        self.skipTest(str(exc))
      raise
    self._assert_loss_and_grads_close(
        bs_loss, ref_loss, bs_grads, ref_grads, rtol=rtol, atol=atol, scale_atol_to_ref=True
    )
    for key in ("te_moe_total_recv_tokens", "te_moe_recv_capacity_per_rank", "te_moe_capacity_overflow"):
      self.assertTrue(_find_by_suffix(bs_inter, key), f"Missing {key} in {bs_inter}")

  @parameterized.named_parameters(
      ("auto_nopf", "auto", False),
      ("auto_pf", "auto", True),
      ("explicit_pf", "explicit", True),
  )
  def test_te_moe_ep2_fsdp2_parity(self, shard_mode: str, prefetch: bool):
    self._require_devices(4)
    skip = _te_moe_gpu_skip_reason(require_mxfp8=True)
    if skip is not None:
      self.skipTest(skip)
    common = {
        "base_emb_dim": 512,
        "base_mlp_dim": 256,
        "base_moe_mlp_dim": 256,
        "max_target_length": 64,
        "per_device_batch_size": 4.0,
        "ici_expert_parallelism": 2,
        "ici_fsdp_parallelism": 2,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "n_routing_groups": 2,
        "topk_routing_group": 1,
        "shard_mode": shard_mode,
        "te_moe_block": True,
        "te_gmm_quantization": "te_mxfp8",
        "prefuse_moe_weights": True,
        "ragged_buffer_factor": 2.0,
        "remat_policy": "custom",
        "decoder_layer_input": "device",
        "te_moe_dispatch_remat_location": "device",
        "check_vma": False,
        "prefetch_fsdp_weights": prefetch,
        "prefetch_fsdp_defer_grad_reduce_scatter": prefetch,
        # TE's batch-level aux loss (sum_e P_e * N_e / T^2) is evaluated per microbatch under batch-split
        # (as with gradient_accumulation_steps=2), so exact grad parity uses aux-loss-free DSv3 routing.
        "load_balance_loss_weight": 0.0,
        "routed_bias_update_rate": 0.001,
    }
    # Monolithic te_moe.moe does not wrap AxisType.Explicit, so compare explicit bs_cfg against auto ref_cfg
    # initialized with identical deterministic seeds.
    ref_common = dict(common, shard_mode="auto") if shard_mode == "explicit" else common
    ref_cfg = _make_gpu_dsv3_cfg(enable_batch_split=False, **ref_common)
    bs_cfg = _make_gpu_dsv3_cfg(enable_batch_split=True, **common)
    ref_mesh = maxtext_utils.get_mesh_from_config(ref_cfg)
    bs_mesh = ref_mesh if shard_mode != "explicit" else maxtext_utils.get_mesh_from_config(bs_cfg)
    shaped_batch = maxtext_utils.get_shaped_batch(ref_cfg)
    try:
      with _te_moe_ep_context(ref_cfg, ref_mesh, shaped_batch):
        with nn_partitioning.axis_rules(ref_cfg.logical_axis_rules), jax.set_mesh(ref_mesh):
          gd_ref, ref_params, ref_state = _init_stack(ref_cfg, ref_mesh, length=2, tie_free_routing=True)
          ref_x, ref_seg, ref_pos = _make_inputs(ref_cfg, ref_mesh, tie_free_routing=True)
          ref_loss, ref_grads, _, _ = _run_stack(
              ref_cfg, ref_mesh, gd_ref, ref_params, ref_state, ref_x, ref_seg, ref_pos, length=2
          )
        with nn_partitioning.axis_rules(bs_cfg.logical_axis_rules), jax.set_mesh(bs_mesh):
          if shard_mode == "explicit":
            gd_bs, bs_params, bs_state = _init_stack(bs_cfg, bs_mesh, length=2, tie_free_routing=True)
            bs_x, bs_seg, bs_pos = _make_inputs(bs_cfg, bs_mesh, tie_free_routing=True)
          else:
            gd_bs = _make_graphdef(bs_cfg, bs_mesh, length=2)
            bs_params, bs_state = ref_params, ref_state
            bs_x, bs_seg, bs_pos = ref_x, ref_seg, ref_pos
          bs_loss, bs_grads, bs_inter, _ = _run_stack(
              bs_cfg, bs_mesh, gd_bs, bs_params, bs_state, bs_x, bs_seg, bs_pos, length=2
          )
    except ValueError as exc:
      if "already bootstrapped" in str(exc):
        self.skipTest(str(exc))
      raise
    self._assert_loss_and_grads_close(
        bs_loss, ref_loss, bs_grads, ref_grads, rtol=1e-1, atol=5e-2, scale_atol_to_ref=True
    )
    for key in ("te_moe_total_recv_tokens", "te_moe_recv_capacity_per_rank", "te_moe_capacity_overflow"):
      self.assertTrue(_find_by_suffix(bs_inter, key), f"Missing {key} in {bs_inter}")


if __name__ == "__main__":
  absltest.main()
