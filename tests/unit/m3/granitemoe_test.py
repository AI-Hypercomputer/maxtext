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

"""M3 8-check conformance, `PerturbSpec` negative controls, HLO audit, and PyTorch parity tests for GraniteMoe."""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
if __name__ == "__main__" and "TEST_SRCDIR" not in os.environ:
  for _candidate_path in (os.path.join(_REPO_ROOT, "src"), _REPO_ROOT):
    if os.path.isdir(_candidate_path) and _candidate_path not in sys.path:
      sys.path.append(_candidate_path)

if "pytest" not in sys.modules and "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
  existing_xla = os.environ.get("XLA_FLAGS", "").strip()
  os.environ["XLA_FLAGS"] = f"{existing_xla} --xla_force_host_platform_device_count=8".strip()

from collections.abc import Callable, Mapping, Sequence
import copy
import dataclasses
import json
import math
import re
import subprocess
import tempfile
import types
from typing import Any
import unittest
from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.checkpoint_conversion.utils import hf_shape
from maxtext.checkpoint_conversion.utils import param_mapping
from maxtext.configs import pyconfig
from maxtext.m3 import models as m3_models
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.core import moe as m3_moe
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.core.interfaces import CausalLM, CausalLMOutput
from maxtext.m3.models.granitemoe import checkpoint_mappings_granitemoe
from maxtext.m3.models.granitemoe import granitemoe_config
from maxtext.m3.models.granitemoe import modeling_granitemoe
from maxtext.m3.models.granitemoe import utils_granitemoe
from maxtext.m3.train import setup as m3_setup
from maxtext.utils.vocabulary_tiling import vocab_tiling_nnx_loss
from tests.utils import m3_test_utils
import numpy as np
import optax
import pytest

try:
  import torch
  from transformers.models.granitemoe import configuration_granitemoe as hf_granitemoe_cfg
  from transformers.models.granitemoe import modeling_granitemoe as hf_granitemoe_mod

  HAS_TORCH = True
except ImportError:
  torch = None  # type: ignore[assignment]
  hf_granitemoe_cfg = None  # type: ignore[assignment]
  hf_granitemoe_mod = None  # type: ignore[assignment]
  HAS_TORCH = False


# Non-square synthetic dimensions (2 * intermediate_size = 96 != hidden_size = 64)
# so accidental expert weight transposes fail immediately.
def _make_mini_config(**overrides: Any) -> granitemoe_config.GraniteMoeModelConfig:
  """Builds a tiny non-square GraniteMoeModelConfig for fast unit and parity tests."""
  model_overrides: dict[str, Any] = {
      "intermediate_size": 48,
      "num_local_experts": 8,
      "router_aux_loss_coef": 0.01,
      "compute_dtype": "float32",
      "param_dtype": "float32",
  }
  for key, val in overrides.items():
    if key == "dtype":
      model_overrides["compute_dtype"] = val
    elif key == "weight_dtype":
      model_overrides["param_dtype"] = val
    else:
      model_overrides[key] = val
  base = m3_test_utils.tiny_model_config("granite-3.0-1b-a400m", **model_overrides)
  assert isinstance(base, granitemoe_config.GraniteMoeModelConfig)
  return base


def _flatten_nnx_vars(state: Any) -> list[tuple[str, Any]]:
  """Flattens an NNX `State` with `is_leaf=isinstance(..., nnx.Variable)` into `('a.b', var)` pairs."""
  flat, _ = jax.tree_util.tree_flatten_with_path(state, is_leaf=lambda x: isinstance(x, nnx.Variable))
  out: list[tuple[str, Any]] = []
  for path, leaf in flat:
    key = ".".join(str(getattr(p, "key", p)) for p in path)
    out.append((key, leaf))
  return out


def _rel_l2_error(got: np.ndarray, ref: np.ndarray) -> float:
  got_f64 = np.asarray(got, dtype=np.float64)
  ref_f64 = np.asarray(ref, dtype=np.float64)
  denom = max(float(np.linalg.norm(ref_f64)), 1e-12)
  return float(np.linalg.norm(got_f64 - ref_f64) / denom)


_PARENT_RUNNER_ENV_VARS = (
    "XML_OUTPUT_FILE",
    "TEST_SHARD_INDEX",
    "TEST_TOTAL_SHARDS",
    "TEST_SHARD_STATUS_FILE",
    "TESTBRIDGE_TEST_ONLY",
)


def _build_8dev_subprocess_env_and_cmd(
    ndev: int,
    ref_cache_file: str,
    test_target: str,
    *,
    base_env: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
  """Builds isolated environment and command for the 8-device CPU subprocess."""
  src_env = os.environ if base_env is None else base_env
  child_env = {k: v for k, v in src_env.items() if k not in _PARENT_RUNNER_ENV_VARS}
  cleaned_xla = " ".join(
      re.sub(r"--xla_force_host_platform_device_count=\d+", "", child_env.get("XLA_FLAGS", "")).split()
  )
  child_env["XLA_FLAGS"] = f"{cleaned_xla} --xla_force_host_platform_device_count={ndev}".strip()
  child_env["JAX_PLATFORMS"] = "cpu"
  child_env["GRANITEMOE_ONLY_8DEV_SUBPROCESS"] = "1"
  child_env["GRANITEMOE_REF_CACHE_FILE"] = ref_cache_file

  pp_entries = [p for p in child_env.get("PYTHONPATH", "").split(os.pathsep) if p]
  if m3_test_utils.__name__.startswith("maxtext."):
    pp_entries.extend(os.path.abspath(p) for p in sys.path if p)
  else:
    src_dir = os.path.join(_REPO_ROOT, "src")
    if os.path.isdir(src_dir):
      pp_entries.append(src_dir)
    pp_entries.append(_REPO_ROOT)
  child_env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(pp_entries))

  cmd = [sys.executable, os.path.abspath(__file__), test_target] if sys.executable else [sys.argv[0], test_target]
  return child_env, cmd


def _get_devices(count: int) -> list[jax.Device]:
  default_devs = list(jax.devices())
  if len(default_devs) >= count:
    return default_devs[:count]
  cpu_devs = list(jax.devices("cpu"))
  if len(cpu_devs) >= count:
    return cpu_devs[:count]
  raise unittest.SkipTest(f"Needs >= {count} JAX devices; got {len(default_devs)} default and {len(cpu_devs)} CPU.")


# ==============================================================================
# Taint & HLO Inspection Helpers (Mirroring M3 Conformance Checks 6 & 8)
# ==============================================================================

_UNARY_TAINT_PRIMS = frozenset(
    {
        "broadcast_in_dim",
        "convert_element_type",
        "copy",
        "device_put",
        "dynamic_slice",
        "optimization_barrier",
        "pad",
        "reshape",
        "reshard",
        "rev",
        "sharding_constraint",
        "slice",
        "squeeze",
        "stop_gradient",
        "transpose",
    }
)
_ALL_GATHER_RE = re.compile(r"\ball-gather(?:-start|-done)?(?:\.\d+)?\b")
_HLO_SHAPE_RE = re.compile(r"[a-z0-9]+\[([0-9,]+)\]")


def _walk_jaxpr_for_param_constraints(
    jaxpr_like: Any,
    in_taints: Sequence[str | None],
    violations: list[tuple[str, str]],
) -> list[str | None]:
  """Walks `jaxpr` equations recording any `sharding_constraint` / `reshard` / `device_put` on param-tainted vars."""
  jaxpr_obj = jaxpr_like.jaxpr if hasattr(jaxpr_like, "jaxpr") else jaxpr_like
  local_taint: dict[int, str] = {}
  for v, src in zip(jaxpr_obj.invars, in_taints):
    if src is not None:
      local_taint[id(v)] = src

  for eqn in jaxpr_obj.eqns:
    prim = eqn.primitive.name
    eqn_in = [local_taint.get(id(v)) for v in eqn.invars]
    in0 = eqn_in[0] if eqn_in else None
    if prim in ("sharding_constraint", "reshard", "device_put") and in0 is not None:
      violations.append((in0, prim))

    if prim in _UNARY_TAINT_PRIMS and in0 is not None:
      for out_v in eqn.outvars:
        local_taint[id(out_v)] = in0
    elif prim == "scan" and "jaxpr" in eqn.params:
      sub_j = eqn.params["jaxpr"].jaxpr
      n_c = eqn.params.get("num_consts", 0)
      n_k = eqn.params.get("num_carry", 0)
      carry = list(eqn_in[n_c : n_c + n_k])
      sub_outs = _walk_jaxpr_for_param_constraints(sub_j, [*eqn_in[:n_c], *carry, *eqn_in[n_c + n_k :]], violations)
      for out_v, src in zip(eqn.outvars, sub_outs):
        if src is not None:
          local_taint[id(out_v)] = src
    elif "jaxpr" in eqn.params or "call_jaxpr" in eqn.params:
      sub_ref = eqn.params.get("jaxpr") or eqn.params.get("call_jaxpr")
      sub_j = sub_ref.jaxpr if hasattr(sub_ref, "jaxpr") else sub_ref
      if len(sub_j.invars) == len(eqn_in):
        sub_outs = _walk_jaxpr_for_param_constraints(sub_j, eqn_in, violations)
        for out_v, src in zip(eqn.outvars, sub_outs):
          if src is not None:
            local_taint[id(out_v)] = src

  return [local_taint.get(id(v)) for v in jaxpr_obj.outvars]


def _forbidden_expert_shapes(
    model: modeling_granitemoe.GraniteMoeModel,
    tp_size: int = 1,
) -> dict[tuple[int, ...], str]:
  """Collects full, unstacked, TP-sliced full-E, and 3-D collapsed expert shapes forbidden in `all-gather`."""
  forbidden: dict[tuple[int, ...], str] = {}
  n_layers = model.config.num_hidden_layers
  n_exp = model.config.num_local_experts
  h_dim = model.config.hidden_size
  i_dim = model.config.intermediate_size

  def _register_unstacked(unstacked: tuple[int, ...], label: str) -> None:
    forbidden[(n_layers, *unstacked)] = label
    forbidden[unstacked] = label
    forbidden[(1, *unstacked)] = label
    if len(unstacked) == 4:
      d0, d1, d2, d3 = unstacked
      for collapsed in ((d0, d1, d2 * d3), (d0, d1 * d2, d3)):
        forbidden[collapsed] = label
        forbidden[(1, *collapsed)] = label
        forbidden[(n_layers, *collapsed)] = label

  for path, var in _flatten_nnx_vars(nnx.state(model, nnx.Param)):
    if ".experts." not in path:
      continue
    _register_unstacked(var.get_raw_value().shape[1:], path)

  if tp_size > 1 and i_dim % tp_size == 0:
    i_tp = i_dim // tp_size
    _register_unstacked((n_exp, h_dim, 2, i_tp), "layers.block_sparse_moe.experts.gate_up_proj[tp_shard]")
    _register_unstacked((n_exp, i_tp, h_dim), "layers.block_sparse_moe.experts.down_proj[tp_shard]")

  return forbidden


def _assert_zero_expert_all_gather(hlo_text: str, forbidden: Mapping[tuple[int, ...], str], tag: str) -> None:
  """Asserts that compiled HLO contains zero all-gather ops producing expert weight shapes."""
  for line in hlo_text.splitlines():
    stripped = line.strip()
    if stripped.startswith("//") or "=" not in stripped:
      continue
    rhs = stripped.split("=", 1)[1]
    m = _ALL_GATHER_RE.search(rhs)
    if m is None:
      continue
    shape_prefix = rhs[: m.start()]
    for dims_str in _HLO_SHAPE_RE.findall(shape_prefix):
      shape = tuple(int(d) for d in dims_str.split(",") if d.strip())
      if shape in forbidden:
        raise AssertionError(f"[{tag}] Forbidden expert weight all-gather of {forbidden[shape]} {shape}: {stripped}")


def _grad_jaxpr_text(module: nnx.Module, x: jax.Array, cot: jax.Array, *call_args: jax.Array) -> str:
  """Returns the jaxpr text of `grad(sum(module(x, *call_args) * cot))` w.r.t. module state and `x`."""
  graphdef, state = nnx.split(module)

  def _pure(st, x_in):
    return jnp.sum(nnx.merge(graphdef, st)(x_in, *call_args) * cot)

  return str(jax.make_jaxpr(jax.grad(_pure, argnums=(0, 1)))(state, x))


@dataclasses.dataclass(frozen=True)
class PerturbSpec:
  """Single programmatic perturbation negative control."""

  name: str
  apply: Callable[[modeling_granitemoe.GraniteMoeModel], modeling_granitemoe.GraniteMoeModel]


def _scale_into_rel_band(
    arr: jax.Array,
    direction: jax.Array,
    target_rel_norm: float = 1e-2,
) -> jax.Array:
  """Adds a perturbation vector scaled to `target_rel_norm` (`5e-3 <= rel_norm <= 2e-2`) of `arr`."""
  base_norm = jnp.maximum(jnp.linalg.norm(arr.astype(jnp.float32)), 1e-6)
  dir_norm = jnp.maximum(jnp.linalg.norm(direction.astype(jnp.float32)), 1e-6)
  delta = direction.astype(jnp.float32) * (target_rel_norm * base_norm / dir_norm)
  return (arr.astype(jnp.float32) + delta).astype(arr.dtype)


# ==============================================================================
# Suite 1: M3 8-Check Conformance + Sharding + FLOPs + Registry Tests (No Torch)
# ==============================================================================


class GraniteMoeConformanceTest(absltest.TestCase):
  """Runs all 8 M3 conformance checks, registry/YAML checks, and multi-mesh HLO audits."""

  def test_check1_scan_equivalence_and_path_transparency(self):
    mesh = m3_sharding.create_mesh(devices=_get_devices(1))
    cfg = _make_mini_config()

    with self.assertRaises((TypeError, ValueError)):
      modeling_granitemoe.create_granitemoe_model(
          cfg,
          mesh=mesh,
          rngs=None,  # type: ignore[arg-type]
          scan_layers=True,
          remat_policy="none",
          matmul_precision="highest",
      )

    model_scan = modeling_granitemoe.create_granitemoe_model(
        cfg, mesh=mesh, rngs=nnx.Rngs(0), scan_layers=True, remat_policy="none", matmul_precision="highest"
    )
    model_unroll = modeling_granitemoe.create_granitemoe_model(
        cfg, mesh=mesh, rngs=nnx.Rngs(1), scan_layers=False, remat_policy="none", matmul_precision="highest"
    )

    meta_scan = [
        (p, type(v), v.get_raw_value().shape, v.get_raw_value().dtype)
        for p, v in _flatten_nnx_vars(nnx.state(model_scan))
    ]
    meta_unroll = [
        (p, type(v), v.get_raw_value().shape, v.get_raw_value().dtype)
        for p, v in _flatten_nnx_vars(nnx.state(model_unroll))
    ]
    self.assertEqual(meta_scan, meta_unroll)

    # Ensure zero Python int `layer_idx` attributes exist on any decoder submodule.
    for path, node in nnx.iter_graph(model_scan.layers):
      self.assertFalse(hasattr(node, "layer_idx"), f"Submodule {path} must not store Python int layer_idx.")

    nnx.update(model_unroll, nnx.clone(nnx.state(model_scan)))
    tokens = jax.random.randint(jax.random.PRNGKey(7), (2, 12), 0, cfg.vocab_size)
    # Jitted forwards: eager dispatch of the unrolled layers is much slower than one compile per variant.
    fwd = nnx.jit(lambda m, t: m(t))
    fwd_train = nnx.jit(lambda m, t, r: m(t, deterministic=False, dropout_rng=r).logits)
    with jax.sharding.set_mesh(mesh):
      out_scan = fwd(model_scan, tokens)
      out_unroll = fwd(model_unroll, tokens)
      default_logits = out_scan.logits
      self.assertIsInstance(default_logits, jax.Array)
      logits_scan, aux_scan = out_scan.logits, out_scan.aux_metrics
      logits_unroll, aux_unroll = out_unroll.logits, out_unroll.aux_metrics

    np.testing.assert_allclose(np.asarray(logits_scan), np.asarray(logits_unroll), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(aux_scan["moe_lb_loss"]), np.asarray(aux_unroll["moe_lb_loss"]), rtol=1e-5, atol=1e-5
    )

    # Also verify `attention_dropout > 0` is active when `deterministic=False` and matches across scan vs unroll.
    drop_cfg = _make_mini_config(attention_dropout=0.25)
    drop_scan = modeling_granitemoe.create_granitemoe_model(
        drop_cfg, mesh=mesh, rngs=nnx.Rngs(0), scan_layers=True, matmul_precision="highest"
    )
    drop_unroll = modeling_granitemoe.create_granitemoe_model(
        drop_cfg, mesh=mesh, rngs=nnx.Rngs(1), scan_layers=False, matmul_precision="highest"
    )
    nnx.update(drop_scan, nnx.clone(nnx.state(model_scan)))
    nnx.update(drop_unroll, nnx.clone(nnx.state(model_scan)))
    with jax.sharding.set_mesh(mesh):
      det_out = fwd(drop_scan, tokens).logits
      train_scan = fwd_train(drop_scan, tokens, jax.random.PRNGKey(77))
      train_unroll = fwd_train(drop_unroll, tokens, jax.random.PRNGKey(77))
    np.testing.assert_allclose(np.asarray(det_out), np.asarray(logits_scan), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(train_scan), np.asarray(train_unroll), rtol=1e-5, atol=1e-5)
    self.assertGreater(float(np.max(np.abs(np.asarray(train_scan) - np.asarray(det_out)))), 1e-4)

  def test_check2_all_leaf_and_all_expert_grad_health(self):
    mesh = m3_sharding.create_mesh(devices=_get_devices(1))
    cfg = _make_mini_config(router_aux_loss_coef=0.05, tie_word_embeddings=False)
    model = modeling_granitemoe.create_granitemoe_model(
        cfg, mesh=mesh, rngs=nnx.Rngs(3), scan_layers=True, matmul_precision="highest"
    )

    all_vars = _flatten_nnx_vars(nnx.state(model))
    self.assertNotEmpty(all_vars)
    for path, var in all_vars:
      self.assertIsInstance(var, nnx.Param, f"Non-Param variable {path} found on model.")

    tokens = jax.random.randint(jax.random.PRNGKey(11), (4, 16), 0, cfg.vocab_size)
    targets = jax.random.randint(jax.random.PRNGKey(12), (4, 16), 0, cfg.vocab_size)
    mask = jnp.ones((4, 16), dtype=jnp.int32)

    with jax.sharding.set_mesh(mesh):
      (loss, aux), grads = nnx.jit(
          nnx.value_and_grad(
              lambda m: modeling_granitemoe.compute_granitemoe_loss(
                  m, tokens=tokens, decoder_target_tokens=targets, decoder_target_mask=mask
              ),
              has_aux=True,
          )
      )(model)

    self.assertTrue(bool(np.isfinite(np.asarray(loss))))
    self.assertGreater(float(aux["moe_lb_loss"]), 0.0)

    for path, grad_var in _flatten_nnx_vars(grads):
      g_np = np.asarray(grad_var.get_raw_value())
      self.assertTrue(bool(np.all(np.isfinite(g_np))), f"Non-finite gradient at {path}")
      self.assertTrue(bool(np.any(g_np != 0.0)), f"Zero/dead gradient at {path}")
      if ".experts." in path:
        # Shape (num_layers, num_experts, ...): verify every individual expert slice gets non-zero gradient.
        for exp_id in range(cfg.num_local_experts):
          self.assertTrue(
              bool(np.any(g_np[:, exp_id] != 0.0)),
              f"Expert {exp_id} received zero gradient in {path}.",
          )

  def test_check3_remat_equivalence_and_non_param_state_stability(self):
    mesh = m3_sharding.create_mesh(devices=_get_devices(1))
    cfg = _make_mini_config()
    ref_model = modeling_granitemoe.create_granitemoe_model(
        cfg, mesh=mesh, rngs=nnx.Rngs(5), scan_layers=False, remat_policy="none", matmul_precision="highest"
    )
    ref_state = nnx.clone(nnx.state(ref_model))

    _, _, init_non_param = nnx.split(ref_model, nnx.Param, ...)
    init_np_treedef = jax.tree.structure(init_non_param)

    tokens = jax.random.randint(jax.random.PRNGKey(21), (2, 10), 0, 256)
    targets = jax.random.randint(jax.random.PRNGKey(22), (2, 10), 0, 256)
    mask = jnp.ones((2, 10), dtype=jnp.int32)

    # Jitted: one compile per (scan, remat) variant instead of eager op-by-op value_and_grad.
    @nnx.jit
    def _eval_loss_and_grads(mod: modeling_granitemoe.GraniteMoeModel):
      return nnx.value_and_grad(
          lambda m: modeling_granitemoe.compute_granitemoe_loss(
              m, tokens=tokens, decoder_target_tokens=targets, decoder_target_mask=mask
          ),
          has_aux=True,
      )(mod)

    with jax.sharding.set_mesh(mesh):
      (ref_loss, ref_aux), ref_grads = _eval_loss_and_grads(ref_model)
      ref_grad_map = {p: np.asarray(v.get_raw_value()) for p, v in _flatten_nnx_vars(ref_grads)}

      for scan_layers in (False, True):
        for remat_policy in ("none", "full", "minimal"):
          if (scan_layers, remat_policy) == (False, "none"):
            continue
          var_model = modeling_granitemoe.create_granitemoe_model(
              cfg,
              mesh=mesh,
              rngs=nnx.Rngs(99),
              scan_layers=scan_layers,
              remat_policy=remat_policy,
              matmul_precision="highest",
          )
          nnx.update(var_model, nnx.clone(ref_state))
          (var_loss, var_aux), var_grads = _eval_loss_and_grads(var_model)

          # Check non-Param state stability (no sowed nnx.Intermediate).
          for path, v_node in _flatten_nnx_vars(nnx.state(var_model)):
            self.assertNotIsInstance(v_node, nnx.Intermediate, f"Sowed Intermediate at {path}")
          _, _, after_non_param = nnx.split(var_model, nnx.Param, ...)
          self.assertEqual(jax.tree.structure(after_non_param), init_np_treedef)

          np.testing.assert_allclose(np.asarray(var_loss), np.asarray(ref_loss), rtol=1e-5, atol=1e-5)
          np.testing.assert_allclose(
              np.asarray(var_aux["moe_lb_loss"]), np.asarray(ref_aux["moe_lb_loss"]), rtol=1e-5, atol=1e-5
          )
          for path, g_var in _flatten_nnx_vars(var_grads):
            np.testing.assert_allclose(
                np.asarray(g_var.get_raw_value()),
                ref_grad_map[path],
                rtol=1e-5,
                atol=1e-5,
                err_msg=f"Mismatch at (scan={scan_layers}, remat={remat_policy}) grad {path}",
            )

  def test_check4_aux_loss_masking_and_engine_grad_coupling(self):
    mesh = m3_sharding.create_mesh(devices=_get_devices(1))
    cfg = _make_mini_config(router_aux_loss_coef=0.0)
    model = modeling_granitemoe.create_granitemoe_model(cfg, mesh=mesh, rngs=nnx.Rngs(9))

    # 1. Verify padding mask excludes masked positions from Switch load-balancing loss.
    tokens_a = jnp.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=jnp.int32)
    tokens_b = jnp.array([[1, 2, 3, 4, 99, 100, 101, 102]], dtype=jnp.int32)
    pad_mask = jnp.array([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=jnp.int32)

    # Jitted forwards/losses: eager op-by-op dispatch dominated this test's runtime.
    fwd_aux = nnx.jit(lambda m, t, am: m(t, attention_mask=am))
    with jax.sharding.set_mesh(mesh):
      aux_a = fwd_aux(model, tokens_a, pad_mask).aux_metrics
      aux_b = fwd_aux(model, tokens_b, pad_mask).aux_metrics
      aux_unmasked_a = fwd_aux(model, tokens_a, None).aux_metrics
      aux_unmasked = fwd_aux(model, tokens_b, None).aux_metrics

    self.assertEqual(set(aux_a.keys()), {"moe_lb_loss"})
    self.assertGreater(float(aux_a["moe_lb_loss"]), 0.0)
    # Causal prefix [0..3] has identical hidden states, and [4..7] are masked out -> identical moe_lb_loss!
    np.testing.assert_allclose(np.asarray(aux_a["moe_lb_loss"]), np.asarray(aux_b["moe_lb_loss"]), rtol=1e-6, atol=1e-6)
    self.assertNotAlmostEqual(float(aux_a["moe_lb_loss"]), float(aux_unmasked["moe_lb_loss"]), places=4)

    # 2. Verify SFT prompt masking (`decoder_target_mask` = 0 on prompt [0..3], 1 on response [4..7],
    # `decoder_segment_ids=None`) masks ONLY CE loss without altering `moe_lb_loss` or blinding response to prompt!
    sft_target_mask = jnp.array([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=jnp.int32)
    tokens_alt_prompt = jnp.array([[91, 92, 93, 94, 5, 6, 7, 8]], dtype=jnp.int32)
    sft_loss = nnx.jit(
        lambda m, t: modeling_granitemoe.compute_granitemoe_loss(
            m, tokens=t, decoder_target_tokens=tokens_b, decoder_target_mask=sft_target_mask
        )
    )
    with jax.sharding.set_mesh(mesh):
      _, sft_aux_1 = sft_loss(model, tokens_a)
      _, sft_aux_2 = sft_loss(model, tokens_alt_prompt)
    self.assertAlmostEqual(float(sft_aux_1["total_weights"]), 4.0, places=6)
    np.testing.assert_allclose(
        np.asarray(sft_aux_1["moe_lb_loss"]), np.asarray(aux_unmasked_a["moe_lb_loss"]), rtol=1e-6, atol=1e-6
    )
    self.assertGreater(abs(float(sft_aux_1["ce_loss"]) - float(sft_aux_2["ce_loss"])), 1e-4)

    # 3. Verify MODEL_ENGINE_CONFIG_REGISTRY loss hook wires router_aux_loss_coef into router gradients.
    class _DummyEngine:
      """Minimal training-engine stub for verifying configure_engine hooks."""

      def __init__(self, model_name: str):
        self._config = type("Cfg", (), {"model_name": model_name, "router_aux_loss_coef": 0.5})()
        self.loss_fn = None
        self.has_aux = False
        self.gen_input_fn = "sentinel"

      def with_loss_fn(self, fn: Any, has_aux: bool = False):
        self.loss_fn = fn
        self.has_aux = has_aux
        return self

      def with_gen_model_input_fn(self, fn: Any):
        self.gen_input_fn = fn
        return self

    dummy_engine = _DummyEngine("granite-3.0-1b-a400m")
    m3_models.configure_engine(dummy_engine)
    self.assertTrue(dummy_engine.has_aux)
    self.assertIsNone(dummy_engine.gen_input_fn)
    self.assertIsNotNone(dummy_engine.loss_fn)

    batch = {
        "inputs": tokens_a,
        "targets": tokens_b,
        "inputs_segmentation": pad_mask,
        "targets_segmentation": pad_mask,
    }
    cfg_zero = type("CfgZero", (), {"router_aux_loss_coef": 0.0})()
    cfg_pos = type("CfgPos", (), {"router_aux_loss_coef": 1.0})()

    def _engine_scalar_loss(mod, eng_cfg):
      wm, aux_d = dummy_engine.loss_fn(mod, eng_cfg, batch, is_train=True)
      return wm.unreduced_sum / jnp.maximum(wm.denominator, 1.0), aux_d

    with jax.sharding.set_mesh(mesh):
      (_, aux_z), grads_z = nnx.jit(nnx.value_and_grad(lambda m: _engine_scalar_loss(m, cfg_zero), has_aux=True))(model)
      (_, aux_p), grads_p = nnx.jit(nnx.value_and_grad(lambda m: _engine_scalar_loss(m, cfg_pos), has_aux=True))(model)

    self.assertGreater(float(aux_z["moe_lb_loss"]), 0.0)
    self.assertGreater(float(aux_p["moe_lb_loss"]), 0.0)
    g_router_z = np.asarray(nnx.to_pure_dict(grads_z)["layers"]["block_sparse_moe"]["router"]["weight"])
    g_router_p = np.asarray(nnx.to_pure_dict(grads_p)["layers"]["block_sparse_moe"]["router"]["weight"])
    self.assertGreater(float(np.max(np.abs(g_router_p - g_router_z))), 1e-5)

    # 4. Verify explicit `attention_mask` is combined (not dropped) when `decoder_segment_ids` is also passed.
    seg_ids = jnp.array([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=jnp.int32)
    extra_attn_mask = jnp.array([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=jnp.int32)
    with jax.sharding.set_mesh(mesh):
      _, comb_a = modeling_granitemoe.compute_granitemoe_loss(
          model,
          tokens=tokens_a,
          decoder_target_tokens=tokens_a,
          decoder_target_mask=extra_attn_mask,
          decoder_segment_ids=seg_ids,
          attention_mask=extra_attn_mask,
      )
      _, comb_b = modeling_granitemoe.compute_granitemoe_loss(
          model,
          tokens=tokens_b,
          decoder_target_tokens=tokens_a,
          decoder_target_mask=extra_attn_mask,
          decoder_segment_ids=seg_ids,
          attention_mask=extra_attn_mask,
      )
    np.testing.assert_allclose(np.asarray(comb_a["ce_loss"]), np.asarray(comb_b["ce_loss"]), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(comb_a["moe_lb_loss"]), np.asarray(comb_b["moe_lb_loss"]), rtol=1e-6, atol=1e-6)

  def test_check5_driver_mesh_and_axis_names(self):
    driver_mesh = m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=_get_devices(4))
    valid_axes = frozenset(m3_sharding.MESH_AXIS_NAMES)
    cfg = _make_mini_config(vocab_size=255, tie_word_embeddings=False)
    model = modeling_granitemoe.create_granitemoe_model(cfg, mesh=driver_mesh, rngs=nnx.Rngs(29))

    self.assertIs(model.mesh, driver_mesh)
    for path, node in nnx.iter_graph(model, graph=True):
      if isinstance(node, jax.sharding.Mesh):
        self.assertIs(node, driver_mesh, f"Private Mesh found at {path}")

    for path, var in _flatten_nnx_vars(nnx.state(model)):
      for meta_key in ("out_sharding", "sharding"):
        meta_val = var.get_metadata(meta_key, None)
        if meta_val is None:
          continue
        if isinstance(meta_val, jax.sharding.NamedSharding):
          self.assertIs(meta_val.mesh, driver_mesh, f"Non-driver mesh in {path}.{meta_key}")
          spec_obj = meta_val.spec
        else:
          spec_obj = meta_val
        for entry in spec_obj:
          axes = (entry,) if isinstance(entry, str) else (entry or ())
          for ax in axes:
            self.assertIn(ax, valid_axes, f"Invalid axis {ax!r} in {path}.{meta_key}")

      arr = var.get_raw_value()
      self.assertIsInstance(arr.sharding, jax.sharding.NamedSharding)
      self.assertIs(arr.sharding.mesh, driver_mesh)
      for entry in arr.sharding.spec:
        axes = (entry,) if isinstance(entry, str) else (entry or ())
        for ax in axes:
          self.assertIn(ax, valid_axes, f"Invalid axis {ax!r} in {path}")

  def test_check6_no_post_init_param_constraints(self):
    driver_mesh = m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=_get_devices(4))
    cfg = _make_mini_config(vocab_size=255, tie_word_embeddings=False)
    model = modeling_granitemoe.create_granitemoe_model(cfg, mesh=driver_mesh, rngs=nnx.Rngs(29))

    with jax.sharding.set_mesh(driver_mesh):
      tokens = jax.device_put(
          jnp.ones((4, 8), dtype=jnp.int32),
          jax.sharding.NamedSharding(driver_mesh, jax.sharding.PartitionSpec(("data", "fsdp", "expert"), None)),
      )
      graphdef, params_st, rest_st = nnx.split(model, nnx.Param, ...)
      params_pure = nnx.to_pure_dict(params_st)
      flat_p, _ = jax.tree_util.tree_flatten_with_path(params_pure)

      def _pure_fwd(p_dict, toks):
        mod = nnx.merge(graphdef, p_dict, rest_st)
        return mod(toks)

      closed = jax.make_jaxpr(_pure_fwd)(params_pure, tokens)
      in_taints: list[str | None] = [None] * len(closed.jaxpr.invars)
      for idx, (kp, _) in enumerate(flat_p):
        in_taints[idx] = ".".join(str(getattr(k, "key", k)) for k in kp)
      violations: list[tuple[str, str]] = []
      _walk_jaxpr_for_param_constraints(closed.jaxpr, in_taints, violations)
      self.assertEmpty(violations, f"Post-init param sharding constraints found: {violations}")

  def test_check7_weight_sharding_coverage_and_odd_vocab_guard(self):
    driver_mesh = m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=_get_devices(4))
    # Use odd vocab_size=255 (like real 49155) to verify TP=2 non-divisible vocab guard + full 2D+ weight sharding!
    cfg_odd = _make_mini_config(vocab_size=255, tie_word_embeddings=False)
    model = modeling_granitemoe.create_granitemoe_model(cfg_odd, mesh=driver_mesh, rngs=nnx.Rngs(29))

    seen_axes: set[str] = set()
    for path, var in _flatten_nnx_vars(nnx.state(model, nnx.Param)):
      arr = var.get_raw_value()
      self.assertIsInstance(arr.sharding, jax.sharding.NamedSharding)
      self.assertIs(arr.sharding.mesh, driver_mesh)
      unstacked = arr.shape[1:] if path.startswith("layers.") else arr.shape
      if len(unstacked) >= 2 and math.prod(unstacked) >= 256:
        self.assertNotEqual(arr.sharding.spec, jax.sharding.PartitionSpec(), f"Unsharded 2D+ weight {path}")
        shard_elems = math.prod(arr.addressable_shards[0].data.shape)
        self.assertLess(shard_elems, math.prod(arr.shape), f"Weight {path} shard not smaller than global shape")
        for entry in arr.sharding.spec:
          if isinstance(entry, str):
            seen_axes.add(entry)
          elif isinstance(entry, tuple):
            seen_axes.update(entry)

    self.assertIn("fsdp", seen_axes)
    self.assertIn("tensor", seen_axes)

  def test_gate9_kv_cache_prefill_decode_and_segment_mask_equivalence(self):
    # `forward_with_details` slices and restacks the KV cache separately in its scan and unrolled branches, so both
    # run the prefill/decode equivalence on PRs. Mask and segment handling is shared per-layer attention code; the
    # unscanned re-run of those checks is nightly-only.
    self._run_gate9_kv_cache_equivalence(scan_layers=True, mask_and_segment_checks=True)
    self._run_gate9_kv_cache_equivalence(scan_layers=False, mask_and_segment_checks=False)

  @pytest.mark.scheduled_only
  def test_gate9_kv_cache_prefill_decode_and_segment_mask_equivalence_unscanned(self):
    self._run_gate9_kv_cache_equivalence(scan_layers=False, mask_and_segment_checks=True)

  def _run_gate9_kv_cache_equivalence(self, scan_layers: bool, mask_and_segment_checks: bool):
    """Gate 9 on a 4-device sharded mesh with B=1, so the small-T decode fallback is exercised too."""
    mesh = m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=_get_devices(4))

    # Jit every forward: eager execution dispatches each op separately on the sharded mesh (minutes per mode).
    # `cache_position` is a traced int32 scalar, so all decode steps (same (1, 1) token shape) share one compile.
    @nnx.jit
    def _forward(mdl, toks, segment_ids):
      return mdl(toks, segment_ids=segment_ids).logits

    @nnx.jit
    def _forward_cached(mdl, toks, kv, cache_position, attention_mask, segment_ids):
      out = mdl.forward_with_details(
          toks, attention_mask=attention_mask, segment_ids=segment_ids, kv_cache=kv, cache_position=cache_position
      )
      return out.logits, out.kv_cache

    def _pos(p: int) -> jax.Array:
      return jnp.asarray(p, dtype=jnp.int32)

    cfg = _make_mini_config()
    model = modeling_granitemoe.create_granitemoe_model(
        cfg, mesh=mesh, rngs=nnx.Rngs(17), scan_layers=scan_layers, matmul_precision="highest"
    )
    seq = jax.random.randint(jax.random.PRNGKey(31), (1, 8), 0, cfg.vocab_size)

    with jax.sharding.set_mesh(mesh):
      full_logits = _forward(model, seq, None)
      kv_cache = modeling_granitemoe.init_kv_cache(
          cfg, batch_size=1, max_seq_len=8, mesh=mesh, sharding=model.sharding  # type: ignore[arg-type]
      )
      prefill_logits, prefill_kv = _forward_cached(model, seq[:, :5], kv_cache, _pos(0), None, None)
      if mask_and_segment_checks:
        # Verify prefix-length `attention_mask` (cur_len=5 < max_seq_len=8) right-pads cleanly without broadcast error.
        prefill_masked_logits, _ = _forward_cached(
            model, seq[:, :5], kv_cache, _pos(0), jnp.ones((1, 5), dtype=jnp.int32), None
        )
        np.testing.assert_allclose(np.asarray(prefill_masked_logits), np.asarray(prefill_logits), rtol=1e-6, atol=1e-6)
      kv_cache = prefill_kv
      step_logits = [prefill_logits]
      for pos in range(5, 8):
        dec_logits, kv_cache = _forward_cached(model, seq[:, pos : pos + 1], kv_cache, _pos(pos), None, None)
        step_logits.append(dec_logits)
      cached_logits = jnp.concatenate(step_logits, axis=1)

    np.testing.assert_allclose(
        np.asarray(cached_logits),
        np.asarray(full_logits),
        rtol=1e-5,
        atol=1e-5,
        err_msg=f"KV-cache decode mismatch for scan_layers={scan_layers}",
    )

    if not mask_and_segment_checks:
      return

    # Verify `segment_ids` handling in both non-cached and KV-cache modes:
    # 1. Packed segments `[1,1,1,0,2,2,2,0]` never attend across segments OR to `segment_ids == 0` padding keys.
    # 2. Mutating a padding token (`idx 3`, `segment_ids == 0`) does NOT change any valid token (`segment != 0`) OR
    #    any later padding token (`idx 7`, `segment_ids == 0`) because `segment 0` keys are masked out.
    packed_seg = jnp.array([[1, 1, 1, 0, 2, 2, 2, 0]], dtype=jnp.int32)
    seq_pad_mut = seq.at[:, 3].set((seq[:, 3] + 17) % cfg.vocab_size)
    with jax.sharding.set_mesh(mesh):
      packed_full = _forward(model, seq, packed_seg)
      packed_mut = _forward(model, seq_pad_mut, packed_seg)
      np.testing.assert_allclose(
          np.asarray(packed_full[:, [0, 1, 2, 4, 5, 6, 7]]),
          np.asarray(packed_mut[:, [0, 1, 2, 4, 5, 6, 7]]),
          rtol=1e-5,
          atol=1e-5,
      )

      kv_seg = modeling_granitemoe.init_kv_cache(
          cfg, batch_size=1, max_seq_len=8, mesh=mesh, sharding=model.sharding  # type: ignore[arg-type]
      )
      pf_seg_logits, kv_seg = _forward_cached(model, seq[:, :5], kv_seg, _pos(0), None, packed_seg)
      seg_steps = [pf_seg_logits]
      for pos in range(5, 8):
        d_seg_logits, kv_seg = _forward_cached(model, seq[:, pos : pos + 1], kv_seg, _pos(pos), None, packed_seg)
        seg_steps.append(d_seg_logits)
      cached_seg_logits = jnp.concatenate(seg_steps, axis=1)

    np.testing.assert_allclose(
        np.asarray(cached_seg_logits),
        np.asarray(packed_full),
        rtol=1e-5,
        atol=1e-5,
        err_msg=f"KV-cache segment_ids mismatch for scan_layers={scan_layers}",
    )

  def test_gate10_centralized_checkpoint_mappings_and_roundtrip_completeness(self):
    # 1. Verify centralized registry wiring (`PARAM_MAPPING`, `HOOK_FNS`, `HF_SHAPE`) against
    #    `nnx.eval_shape` of full 24-layer `granite-3.0-1b-a400m` across `scan_layers` in `(False, True)`.
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    base_yml = os.path.join(repo_root, "src", "maxtext", "configs", "base.yml")
    mesh_1 = m3_sharding.create_mesh(devices=_get_devices(1))

    self.assertIn("granite-3.0-1b-a400m", param_mapping.PARAM_MAPPING)
    self.assertIn("granite-3.0-1b-a400m", param_mapping.HOOK_FNS)
    self.assertIn("granite-3.0-1b-a400m", hf_shape.HF_SHAPE)

    try:
      from maxtext.checkpoint_conversion.utils import hf_model_configs  # pylint: disable=g-import-not-at-top,import-outside-toplevel

      hf_cfg_obj: Any = hf_model_configs.HF_MODEL_CONFIGS["granite-3.0-1b-a400m"]
      hf_cfg_dict: dict[str, Any] = hf_cfg_obj.to_dict()
    except ImportError:
      hf_cfg_dict = granitemoe_config.GraniteMoeModelConfig.granite_3_0_1b_a400m().model_dump()
      hf_cfg_obj = hf_cfg_dict

    expected_hf_shapes = hf_shape.HF_SHAPE["granite-3.0-1b-a400m"](hf_cfg_dict)
    self.assertLen(expected_hf_shapes, 2 + 24 * 9)

    for scanned in (False, True):
      mt_cfg = pyconfig.initialize(
          [None, base_yml],
          model_name="granite-3.0-1b-a400m",
          scan_layers=scanned,
          skip_jax_distributed_system=True,
      )
      self.assertEqual(mt_cfg.param_scan_axis, 0)
      abs_full = nnx.eval_shape(
          lambda c=mt_cfg: m3_models.create_model(c, mesh_1, rngs=nnx.Rngs(0), quant_mode_str="train")
      )
      abs_mt_shapes = {
          f"params-{p.replace('.', '-')}": v.get_raw_value().shape
          for p, v in _flatten_nnx_vars(nnx.state(abs_full, nnx.Param))
      }
      for cfg_variant in (hf_cfg_dict, hf_cfg_obj):
        pmap = param_mapping.PARAM_MAPPING["granite-3.0-1b-a400m"](cfg_variant, mt_cfg, scan_layers=scanned)
        hooks_to_mt = param_mapping.HOOK_FNS["granite-3.0-1b-a400m"](
            cfg_variant, mt_cfg, scan_layers=scanned, saving_to_hf=False
        )
        self.assertEqual(set(pmap.keys()), set(abs_mt_shapes.keys()))
        mapped_hf_keys: list[str] = []
        for mt_key, hf_val in pmap.items():
          hook_fn = hooks_to_mt.get(mt_key)
          if isinstance(hf_val, list):
            mapped_hf_keys.extend(hf_val)
            dummy_hf = np.zeros(expected_hf_shapes[hf_val[0]], dtype=np.float32)
            conv_slice = hook_fn(dummy_hf, None) if hook_fn is not None else dummy_hf
            self.assertEqual((len(hf_val), *conv_slice.shape), abs_mt_shapes[mt_key])
          else:
            mapped_hf_keys.append(hf_val)
            dummy_hf = np.zeros(expected_hf_shapes[hf_val], dtype=np.float32)
            conv_full = hook_fn(dummy_hf, abs_mt_shapes[mt_key]) if hook_fn is not None else dummy_hf
            self.assertEqual(conv_full.shape, abs_mt_shapes[mt_key])
        self.assertEqual(set(mapped_hf_keys), set(expected_hf_shapes.keys()))

    # 2. Verify lossless bidirectional tensor roundtrip across tied/untied & fp32/bf16 (including
    #    `conversion_utils.process_maxtext_param` used by centralized `to_huggingface.py` when installed).
    proc_mt_param: Any = None
    try:
      from orbax.checkpoint import v1 as ocp_v1  # pylint: disable=g-import-not-at-top,import-outside-toplevel

      if not hasattr(ocp_v1.training, "pathways"):
        ocp_v1.training.pathways = type("_StubPathways", (), {"Snapshotter": object})()  # type: ignore[attr-defined]
      from maxtext.checkpoint_conversion.utils import utils as conversion_utils  # pylint: disable=g-import-not-at-top,import-outside-toplevel

      proc_mt_param = conversion_utils.process_maxtext_param
    except ImportError:
      proc_mt_param = None

    for tie in (True, False):
      for dt in ("float32", "bfloat16"):
        cfg = _make_mini_config(tie_word_embeddings=tie, dtype=dt, weight_dtype=dt)
        model = modeling_granitemoe.create_granitemoe_model(cfg, mesh=mesh_1, rngs=nnx.Rngs(23))
        hf_dict = checkpoint_mappings_granitemoe.export_model_to_hf_weights(model, naming="hub")
        expected_keys = 2 + cfg.num_hidden_layers * 9 + (0 if tie else 1)
        self.assertLen(hf_dict, expected_keys)

        pure_rt = checkpoint_mappings_granitemoe.hf_weights_to_m3_pure_dict(hf_dict, cfg, target_dtype=dt)
        hf_rt = checkpoint_mappings_granitemoe.m3_pure_dict_to_hf_weights(pure_rt, cfg, naming="hub")
        self.assertEqual(set(hf_rt.keys()), set(hf_dict.keys()))
        for k, orig_arr in hf_dict.items():
          diff = float(np.max(np.abs(hf_rt[k].astype(np.float32) - orig_arr.astype(np.float32))))
          self.assertEqual(diff, 0.0, f"Non-zero roundtrip diff on {k} (tie={tie}, dt={dt})")

        if proc_mt_param is not None:
          mini_hf_cfg = cfg.model_dump()
          mini_pmap = param_mapping.PARAM_MAPPING["granite-3.0-1b-a400m"](mini_hf_cfg, cfg, scan_layers=True)
          mini_hooks_hf = param_mapping.HOOK_FNS["granite-3.0-1b-a400m"](
              mini_hf_cfg, cfg, scan_layers=True, saving_to_hf=True
          )
          mini_shapes = hf_shape.HF_SHAPE["granite-3.0-1b-a400m"](mini_hf_cfg)
          exported_via_central: dict[str, np.ndarray] = {}
          scan_cfg = type(
              "_ScanCfg",
              (),
              {
                  "param_scan_axis": 0,
                  "scan_layers": True,
                  "weight_dtype": dt,
                  "base_num_decoder_layers": cfg.num_hidden_layers,
              },
          )()
          for flat_p, leaf_arr in checkpoint_mappings_granitemoe._flatten_pure_dict(pure_rt).items():  # pylint: disable=protected-access
            mt_k = f"params-{flat_p.replace('.', '-')}"
            pairs = proc_mt_param(
                mt_k,
                jnp.asarray(leaf_arr),
                mini_pmap,
                mini_hooks_hf,
                mini_shapes,
                scan_cfg,
            )
            for out_k, out_v in pairs:
              exported_via_central[out_k] = np.asarray(out_v)
          self.assertEqual(set(exported_via_central.keys()), set(hf_dict.keys()))
          for k, orig_arr in hf_dict.items():
            c_diff = float(np.max(np.abs(exported_via_central[k].astype(np.float32) - orig_arr.astype(np.float32))))
            self.assertEqual(c_diff, 0.0, f"Central process_maxtext_param diff on {k}")

        # Negative completeness controls: unexpected HF key or missing HF key must fail fast.
        bad_extra = dict(hf_dict)
        bad_extra["model.unexpected.weight"] = np.ones((4,), dtype=np.float32)
        with self.assertRaises(ValueError):
          checkpoint_mappings_granitemoe.hf_weights_to_m3_pure_dict(bad_extra, cfg)

        bad_missing = dict(hf_dict)
        bad_missing.pop("model.norm.weight")
        with self.assertRaises(KeyError):
          checkpoint_mappings_granitemoe.hf_weights_to_m3_pure_dict(bad_missing, cfg)

  def test_check8_multi_mesh_zero_expert_all_gather_and_grad_parity(self):
    # PR-time meshes: fsdp2_tp2 (the driver mesh) and tp2_ep2 together cover the fsdp, tensor and expert axes.
    self._run_check8_multi_mesh(
        [
            ("fsdp2_tp2", {"fsdp": 2, "tensor": 2}, 4),
            ("tp2_ep2", {"tensor": 2, "expert": 2}, 4),
        ]
    )

  def test_check8_8dev_subprocess_env_includes_repo_root_and_preserves_pythonpath(self):
    target = "GraniteMoeConformanceTest.test_check8_remaining_meshes_and_8dev_compound_parity"
    src_dir = os.path.join(_REPO_ROOT, "src")
    for mock_mod_name, expect_repo_root in (
        ("tests.utils.m3_test_utils", True),
        ("maxtext.tests.utils.m3_test_utils", False),
    ):
      with mock.patch.object(m3_test_utils, "__name__", mock_mod_name):
        child_env, cmd = _build_8dev_subprocess_env_and_cmd(
            8,
            "/tmp/ref.npz",
            target,
            base_env={
                "PYTHONPATH": "/custom/path",
                "XLA_FLAGS": (
                    "--xla_backend_optimization_level=0 "
                    "--xla_force_host_platform_device_count=4 "
                    "--xla_cpu_multi_thread_eigen=false"
                ),
                "XML_OUTPUT_FILE": "/tmp/parent.xml",
                "TEST_TOTAL_SHARDS": "16",
                "TEST_SHARD_INDEX": "3",
                "TEST_SHARD_STATUS_FILE": "/tmp/shard.status",
                "TESTBRIDGE_TEST_ONLY": "OtherTest.*",
            },
        )
      self.assertEqual(child_env["JAX_PLATFORMS"], "cpu")
      self.assertEqual(child_env["GRANITEMOE_ONLY_8DEV_SUBPROCESS"], "1")
      self.assertEqual(child_env["GRANITEMOE_REF_CACHE_FILE"], "/tmp/ref.npz")
      self.assertEqual(
          child_env["XLA_FLAGS"],
          "--xla_backend_optimization_level=0 --xla_cpu_multi_thread_eigen=false "
          "--xla_force_host_platform_device_count=8",
      )
      for var in _PARENT_RUNNER_ENV_VARS:
        self.assertNotIn(var, child_env)
      pp_parts = child_env["PYTHONPATH"].split(os.pathsep)
      self.assertEqual(pp_parts[0], "/custom/path")
      if expect_repo_root:
        self.assertIn(_REPO_ROOT, pp_parts)
        if os.path.isdir(src_dir):
          self.assertIn(src_dir, pp_parts)
          self.assertLess(pp_parts.index(src_dir), pp_parts.index(_REPO_ROOT))
      else:
        for sys_entry in (os.path.abspath(p) for p in sys.path if p):
          self.assertIn(sys_entry, pp_parts)
      self.assertEqual(cmd[-1], target)

    with mock.patch.object(sys, "executable", ""):
      _, fallback_cmd = _build_8dev_subprocess_env_and_cmd(8, "/tmp/ref.npz", target, base_env={})
      self.assertEqual(fallback_cmd, [sys.argv[0], target])

    if sys.executable:
      env_without_pp = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
      live_env, _ = _build_8dev_subprocess_env_and_cmd(8, "/tmp/ref.npz", target, base_env=env_without_pp)
      probe = (
          "import importlib.util, sys; "
          "missing = [m for m in sys.argv[1:] if importlib.util.find_spec(m) is None]; "
          "assert not missing, f'Unresolvable in child: {missing}'"
      )
      with tempfile.TemporaryDirectory() as probe_cwd:
        proc = subprocess.run(
            [sys.executable, "-P", "-c", probe, m3_test_utils.__name__, pyconfig.__name__],
            cwd=probe_cwd,
            env=live_env,
            capture_output=True,
            text=True,
            check=False,
        )
      self.assertEqual(proc.returncode, 0, msg=f"Child import probe failed:\n{proc.stdout}\n{proc.stderr}")

  @pytest.mark.scheduled_only
  def test_check8_remaining_meshes_and_8dev_compound_parity(self):
    """Remaining meshes, including the 8-device compound mesh that re-runs this test in a subprocess."""
    self._run_check8_multi_mesh(
        [
            ("fsdp2_ep2", {"fsdp": 2, "expert": 2}, 4),
            ("fsdp4", {"fsdp": 4}, 4),
            ("dp2_fsdp2", {"data": 2, "fsdp": 2}, 4),
            ("compound_fsdp2_tp2_ep2", {"fsdp": 2, "tensor": 2, "expert": 2}, 8),
        ]
    )

  def _run_check8_multi_mesh(self, mesh_specs: list[tuple[str, dict[str, int], int]]):
    """Check 8 on each `(name, mesh axes, device count)` in `mesh_specs` against a single-device reference."""
    # Reference single-device forward + backward values in fp32 (Precision.HIGHEST).
    cfg = _make_mini_config(router_aux_loss_coef=0.05)
    tokens_np = np.random.default_rng(7).integers(0, cfg.vocab_size, size=(8, 4), dtype=np.int32)
    targets_np = np.random.default_rng(8).integers(0, cfg.vocab_size, size=(8, 4), dtype=np.int32)
    mask_np = np.ones((8, 4), dtype=np.int32)

    mesh_1 = m3_sharding.create_mesh(devices=_get_devices(1))
    ref_model = modeling_granitemoe.create_granitemoe_model(
        cfg, mesh=mesh_1, rngs=nnx.Rngs(41), scan_layers=True, matmul_precision="highest"
    )
    ref_gdef, ref_params_st, ref_rest_st = nnx.split(ref_model, nnx.Param, ...)
    ref_pure = jax.tree.map(np.asarray, nnx.to_pure_dict(ref_params_st))

    only_8dev = os.environ.get("GRANITEMOE_ONLY_8DEV_SUBPROCESS") == "1"
    ref_cache_file = os.environ.get("GRANITEMOE_REF_CACHE_FILE")
    if only_8dev and ref_cache_file and os.path.exists(ref_cache_file):
      with np.load(ref_cache_file) as npz:
        ref_loss = float(npz["__loss__"])
        ref_aux = {"moe_lb_loss": float(npz["__lb_loss__"])}
        ref_grad_flat = {k: npz[k] for k in npz.files if not k.startswith("__")}
    else:

      @jax.jit
      def _ref_step(p_dict, t_in, t_tgt, t_msk):
        def _loss(p_inner):
          mod = nnx.merge(ref_gdef, p_inner, ref_rest_st)
          return modeling_granitemoe.compute_granitemoe_loss(
              mod, tokens=t_in, decoder_target_tokens=t_tgt, decoder_target_mask=t_msk
          )

        return jax.value_and_grad(_loss, has_aux=True)(p_dict)

      with jax.sharding.set_mesh(mesh_1):
        (ref_loss, ref_aux), ref_grads = _ref_step(
            nnx.to_pure_dict(ref_params_st),
            jnp.asarray(tokens_np),
            jnp.asarray(targets_np),
            jnp.asarray(mask_np),
        )
        ref_grad_pure = jax.tree.map(np.asarray, ref_grads)
      ref_grad_flat = checkpoint_mappings_granitemoe._flatten_pure_dict(ref_grad_pure)  # pylint: disable=protected-access

    if only_8dev:
      mesh_specs = [ms for ms in mesh_specs if ms[2] > 4]

    avail_devs = max(len(jax.devices()), len(jax.devices("cpu")))
    for tag, ici, ndev in mesh_specs:
      if ndev > 4 and avail_devs < ndev:
        if only_8dev:
          self.fail(f"Expected >= {ndev} devices in 8-device subprocess, got {avail_devs}.")
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
          tmp_ref_path = tf.name
          np.savez(tf, __loss__=np.asarray(ref_loss), __lb_loss__=np.asarray(ref_aux["moe_lb_loss"]), **ref_grad_flat)
        try:
          child_env, cmd = _build_8dev_subprocess_env_and_cmd(
              ndev,
              tmp_ref_path,
              f"GraniteMoeConformanceTest.{self._testMethodName}",
          )
          proc = subprocess.run(
              cmd,
              env=child_env,
              capture_output=True,
              text=True,
              check=False,
          )
        finally:
          if os.path.exists(tmp_ref_path):
            os.remove(tmp_ref_path)
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"8-device compound HLO/grad subprocess failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}",
        )
        continue
      mesh = m3_sharding.create_mesh(ici=ici, devices=_get_devices(ndev))
      model = modeling_granitemoe.create_granitemoe_model(
          cfg, mesh=mesh, rngs=nnx.Rngs(41), scan_layers=True, matmul_precision="highest"
      )
      checkpoint_mappings_granitemoe.load_pure_dict_into_model(model, ref_pure)
      forbidden = _forbidden_expert_shapes(model, tp_size=int(mesh.shape["tensor"]))

      batch_spec = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(("data", "fsdp", "expert"), None))
      toks = jax.device_put(jnp.asarray(tokens_np), batch_spec)
      tgts = jax.device_put(jnp.asarray(targets_np), batch_spec)
      msk = jax.device_put(jnp.asarray(mask_np), batch_spec)

      graphdef, params_st, rest_st = nnx.split(model, nnx.Param, ...)
      params_pure = nnx.to_pure_dict(params_st)

      @jax.jit
      def _step(p_dict, t_in, t_tgt, t_msk, *, gdef=graphdef, rst=rest_st):
        def _loss(p_inner):
          mod = nnx.merge(gdef, p_inner, rst)
          return modeling_granitemoe.compute_granitemoe_loss(
              mod, tokens=t_in, decoder_target_tokens=t_tgt, decoder_target_mask=t_msk
          )

        return jax.value_and_grad(_loss, has_aux=True)(p_dict)

      with jax.sharding.set_mesh(mesh):
        compiled = _step.lower(params_pure, toks, tgts, msk).compile()
        hlo_text = compiled.as_text()
        self.assertIsNotNone(hlo_text)
        _assert_zero_expert_all_gather(hlo_text, forbidden, tag)

        (got_loss, got_aux), got_grads = compiled(params_pure, toks, tgts, msk)

      np.testing.assert_allclose(np.asarray(got_loss), np.asarray(ref_loss), rtol=1e-5, atol=1e-5, err_msg=tag)
      np.testing.assert_allclose(
          np.asarray(got_aux["moe_lb_loss"]), np.asarray(ref_aux["moe_lb_loss"]), rtol=1e-5, atol=1e-5, err_msg=tag
      )
      got_grad_flat = checkpoint_mappings_granitemoe._flatten_pure_dict(got_grads)  # pylint: disable=protected-access
      for k_path, g_ref in ref_grad_flat.items():
        g_got = np.asarray(got_grad_flat[k_path])
        self.assertLessEqual(
            _rel_l2_error(g_got, g_ref),
            1e-5,
            msg=f"[{tag}] Gradient parity failed on {k_path}",
        )

  def test_yaml_config_registry_and_flops_analytical_accuracy(self):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    base_yml = os.path.join(repo_root, "src", "maxtext", "configs", "base.yml")
    # Verify `pyconfig.initialize` resolves `granite-3.0-1b-a400m` via `MODEL_GARDEN_REGISTRY`
    # with no model YAML on disk and enforces `use_m3_model=True`.
    mt_cfg = pyconfig.initialize(
        [None, base_yml],
        model_name="granite-3.0-1b-a400m",
        per_device_batch_size=2,
        max_target_length=1024,
        gradient_accumulation_steps=1,
        skip_jax_distributed_system=True,
    )
    self.assertEqual(mt_cfg.model_name, "granite-3.0-1b-a400m")
    self.assertTrue(mt_cfg.use_m3_model)
    self.assertEqual(mt_cfg.param_scan_axis, 0)
    self.assertEqual(mt_cfg.load_balance_loss_weight, 0.0)
    self.assertFalse(mt_cfg.megablox)
    self.assertFalse(mt_cfg.use_tokamax_gmm)
    self.assertFalse(mt_cfg.use_gmm_v2)
    m3_models.validate_model_moe_config(mt_cfg)
    self.assertEqual(m3_moe.moe_from_config(mt_cfg).kind, "ragged_dot")
    with self.assertRaises(ValueError):
      pyconfig.initialize(
          [None, base_yml],
          model_name="granite-3.0-1b-a400m",
          use_m3_model=False,
          override_model_config=True,
          skip_jax_distributed_system=True,
      )

    total_tflops, weight_tflops, attn_tflops = m3_models.calculate_tflops_per_device(mt_cfg, log=False)
    mt_total_tflops, _, _ = utils_granitemoe.calculate_granitemoe_tflops_per_device(mt_cfg, log=False)
    self.assertAlmostEqual(total_tflops, mt_total_tflops, places=9)
    # Analytical check for Granite-3.0-1B-A400M:
    # B=2, S=1024, H=1024, I=512, L=24, H_q=16, H_kv=8, D=64, E=32, k=8, V=49155
    b, s, h, i, l, h_q, h_kv, d, e, k, v = 2.0, 1024.0, 1024.0, 512.0, 24.0, 16.0, 8.0, 64.0, 32.0, 8.0, 49155.0
    expected_w_fwd = 2 * b * s * (h * v + l * (h * (2 * h_q * d + 2 * h_kv * d) + h * e + k * 3 * h * i))
    expected_a_fwd = l * 2 * b * (s**2) * h_q * d
    expected_total = 3.0 * (expected_w_fwd + expected_a_fwd) / 1e12
    rel_diff = abs(total_tflops - expected_total) / expected_total
    self.assertLess(rel_diff, 5e-3)
    self.assertAlmostEqual(total_tflops, weight_tflops + attn_tflops, places=9)

    # Verify lazy `m3.models.create_model` dispatch with `quant_mode_str="train"`, `nnx.eval_shape`
    # (`model_creation_utils.py:625,725`), and `m3.train.loop.{loss_fn,train_step}` (`m3/train/loop.py:104-117`).
    mini_overrides = {
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
    }
    mesh = m3_sharding.create_mesh(devices=_get_devices(1))
    mini_m3 = m3_models.create_model(
        mt_cfg,
        mesh,
        rngs=nnx.Rngs(0),
        quant_mode_str="train",
        **mini_overrides,
    )
    self.assertIsInstance(mini_m3, modeling_granitemoe.GraniteMoeModel)

    with jax.sharding.set_mesh(mesh):
      from orbax.checkpoint import v1 as ocp_v1  # pylint: disable=g-import-not-at-top,import-outside-toplevel

      if not hasattr(ocp_v1.training, "pathways"):
        ocp_v1.training.pathways = type("_StubPathways", (), {"Snapshotter": object})()  # type: ignore[attr-defined]
      from maxtext.m3.train import loop as m3_loop  # pylint: disable=g-import-not-at-top,import-outside-toplevel

      loop_batch = {
          "inputs": jnp.ones((2, 8), dtype=jnp.int32),
          "positions": jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32), (2, 8)),
          "targets": jnp.ones((2, 8), dtype=jnp.int32),
      }
      loop_loss_0 = m3_loop.loss_fn(mini_m3, loop_batch)
      self.assertEqual(loop_loss_0.shape, ())
      self.assertTrue(bool(np.isfinite(np.asarray(loop_loss_0))))
      optimizer = nnx.Optimizer(mini_m3, optax.adamw(1e-3), wrt=nnx.Param)
      step_loss = m3_loop.train_step(mini_m3, optimizer, loop_batch)
      loop_loss_1 = m3_loop.loss_fn(mini_m3, loop_batch)
      self.assertTrue(bool(np.isfinite(np.asarray(step_loss))))
      self.assertLess(float(loop_loss_1), float(loop_loss_0))

    mesh_fsdp4 = m3_sharding.create_mesh(ici={"fsdp": 4}, devices=_get_devices(4))
    m3_models.validate_model_moe_config(mt_cfg, mesh=mesh_fsdp4)
    abs_fsdp4 = nnx.eval_shape(
        lambda: m3_models.create_model(mt_cfg, mesh_fsdp4, rngs=nnx.Rngs(0), quant_mode_str="train", **mini_overrides)
    )
    self.assertIs(abs_fsdp4.mesh, mesh_fsdp4)
    mesh_ep = m3_sharding.create_mesh(ici={"fsdp": 2, "expert": 2}, devices=_get_devices(4))
    m3_models.validate_model_moe_config(mt_cfg, mesh=mesh_ep)
    abs_ep = nnx.eval_shape(
        lambda: m3_models.create_model(mt_cfg, mesh_ep, rngs=nnx.Rngs(0), quant_mode_str="train", **mini_overrides)
    )
    self.assertIs(abs_ep.mesh, mesh_ep)
    mesh_4 = m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=_get_devices(4))
    m3_models.validate_model_moe_config(mt_cfg, mesh=mesh_4)
    abs_m3 = nnx.eval_shape(
        lambda: m3_models.create_model(mt_cfg, mesh_4, rngs=nnx.Rngs(0), quant_mode_str="train", **mini_overrides)
    )
    abs_gmm_v2 = nnx.eval_shape(
        lambda: m3_models.create_model(
            mt_cfg,
            mesh_4,
            rngs=nnx.Rngs(0),
            quant_mode_str="train",
            moe=MoEConfig(kernel="gmm_v2"),
            **mini_overrides,
        )
    )
    self.assertIs(abs_gmm_v2.mesh, mesh_4)
    self.assertIs(abs_m3.mesh, mesh_4)
    for path, var in _flatten_nnx_vars(nnx.state(abs_m3, nnx.Param)):
      self.assertIsNotNone(var.get_metadata("out_sharding", None), f"Missing out_sharding in eval_shape at {path}")


# ==============================================================================
# Suite 2: Torch-Free Committed Mini-Twin Golden Parity & `PerturbSpec` Controls
# ==============================================================================

_GOLDEN_JSON_PATH = os.path.join(os.path.dirname(__file__), "testdata", "granitemoe_hf_golden.json")


def _build_deterministic_hf_weights(cfg: Mapping[str, Any], *, tie: bool, seed: int) -> dict[str, np.ndarray]:
  """Reproduces the exact float32 HF state_dict used to generate `granitemoe_hf_golden.json` without PyTorch."""
  rng = np.random.default_rng(seed)
  v, h, inter = int(cfg["vocab_size"]), int(cfg["hidden_size"]), int(cfg["intermediate_size"])
  hq, hkv = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"])
  d = h // hq
  e = int(cfg["num_local_experts"])
  sd: dict[str, np.ndarray] = {}
  sd["model.embed_tokens.weight"] = (rng.standard_normal((v, h)) * 0.02).astype(np.float32)
  sd["model.norm.weight"] = (1.0 + 0.15 * rng.standard_normal((h,))).astype(np.float32)
  if not tie:
    sd["lm_head.weight"] = (rng.standard_normal((v, h)) * 0.02).astype(np.float32)
  for idx in range(int(cfg["num_hidden_layers"])):
    pfx = f"model.layers.{idx}"
    sd[f"{pfx}.input_layernorm.weight"] = (1.0 + 0.15 * rng.standard_normal((h,))).astype(np.float32)
    sd[f"{pfx}.post_attention_layernorm.weight"] = (1.0 + 0.15 * rng.standard_normal((h,))).astype(np.float32)
    sd[f"{pfx}.self_attn.q_proj.weight"] = (rng.standard_normal((hq * d, h)) * 0.05).astype(np.float32)
    sd[f"{pfx}.self_attn.k_proj.weight"] = (rng.standard_normal((hkv * d, h)) * 0.05).astype(np.float32)
    sd[f"{pfx}.self_attn.v_proj.weight"] = (rng.standard_normal((hkv * d, h)) * 0.05).astype(np.float32)
    sd[f"{pfx}.self_attn.o_proj.weight"] = (rng.standard_normal((h, hq * d)) * 0.05).astype(np.float32)
    sd[f"{pfx}.block_sparse_moe.router.layer.weight"] = (rng.standard_normal((e, h)) * 0.1).astype(np.float32)
    sd[f"{pfx}.block_sparse_moe.input_linear.weight"] = (rng.standard_normal((e, 2 * inter, h)) * 0.05).astype(np.float32)
    sd[f"{pfx}.block_sparse_moe.output_linear.weight"] = (rng.standard_normal((e, h, inter)) * 0.05).astype(np.float32)
  return sd


class GraniteMoeGoldenParityAndPerturbTest(absltest.TestCase):
  """Torch-free HF mini-twin forward/loss/backward parity & `PerturbSpec` negative controls for PR CI."""

  def _load_golden(self) -> dict[str, Any]:
    with open(_GOLDEN_JSON_PATH, "r", encoding="utf-8") as f:
      return json.load(f)

  def test_golden_e2e_logits_loss_aux_and_backward_grad_parity(self):
    payload = self._load_golden()
    cfg_raw = payload["config"]
    tokens_jax = jnp.asarray(payload["tokens"], dtype=jnp.int32)
    mask_np = np.asarray(payload["attention_mask"], dtype=np.int32)
    mask_jax = jnp.asarray(mask_np, dtype=jnp.int32)
    valid_bool = mask_np.astype(bool)
    mesh = m3_sharding.create_mesh(devices=_get_devices(1))

    for label in ("tied", "untied"):
      case = payload["cases"][label]
      tie = bool(case["tie_word_embeddings"])
      cfg = granitemoe_config.GraniteMoeModelConfig(
          tie_word_embeddings=tie,
          compute_dtype="float32",
          param_dtype="float32",
          **cfg_raw,
      )
      m3_model = modeling_granitemoe.create_granitemoe_model(
          cfg, mesh=mesh, rngs=nnx.Rngs(0), scan_layers=True, remat_policy="none", matmul_precision="highest"
      )
      np_sd = _build_deterministic_hf_weights(cfg_raw, tie=tie, seed=int(case["seed"]))
      checkpoint_mappings_granitemoe.load_hf_weights_into_model(m3_model, np_sd)

      with jax.sharding.set_mesh(mesh):
        m3_masked_out = m3_model(tokens_jax, attention_mask=mask_jax)
        m3_masked_logits, m3_masked_aux = m3_masked_out.logits, m3_masked_out.aux_metrics
        m3_ce_masked, _, _ = modeling_granitemoe.compute_granitemoe_cross_entropy_loss(
            m3_masked_logits[:, :-1, :], tokens_jax[:, 1:], mask_jax[:, 1:]
        )

        def _unpadded_loss(mod: modeling_granitemoe.GraniteMoeModel, aux_coef: float = cfg.router_aux_loss_coef):
          out_u = mod(tokens_jax)
          logits_u, aux_u = out_u.logits, out_u.aux_metrics
          ce_u, _, _ = modeling_granitemoe.compute_granitemoe_cross_entropy_loss(logits_u[:, :-1, :], tokens_jax[:, 1:])
          return ce_u + jnp.float32(aux_coef) * aux_u["moe_lb_loss"], logits_u

        (m3_tot, m3_unpadded_logits), m3_grads = nnx.value_and_grad(_unpadded_loss, has_aux=True)(m3_model)

      ref_masked_logits = np.asarray(case["masked_logits"], dtype=np.float32)
      ref_unpadded_logits = np.asarray(case["unpadded_logits"], dtype=np.float32)
      self.assertLessEqual(
          _rel_l2_error(np.asarray(m3_masked_logits)[valid_bool], ref_masked_logits[valid_bool]),
          1e-5,
          msg=f"[{label}] Masked logits parity failed",
      )
      self.assertLessEqual(
          _rel_l2_error(np.asarray(m3_unpadded_logits), ref_unpadded_logits),
          1e-5,
          msg=f"[{label}] Unpadded logits parity failed",
      )
      np.testing.assert_allclose(float(m3_masked_aux["moe_lb_loss"]), float(case["masked_lb_loss"]), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(float(m3_ce_masked), float(case["masked_ce_loss"]), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(float(m3_tot), float(case["unpadded_total_loss"]), rtol=1e-5, atol=1e-5)

      m3_grad_hf = checkpoint_mappings_granitemoe.m3_pure_dict_to_hf_weights(
          nnx.to_pure_dict(m3_grads), cfg, naming="hub"
      )
      for key, ref_g_list in case["unpadded_grads"].items():
        ref_g = np.asarray(ref_g_list, dtype=np.float32)
        self.assertIn(key, m3_grad_hf)
        self.assertLessEqual(
            _rel_l2_error(m3_grad_hf[key], ref_g),
            1e-5,
            msg=f"[{label}] Backward grad mismatch vs committed HF golden at {key}",
        )

  def test_golden_perturb_spec_negative_controls_fire_without_torch(self):
    payload = self._load_golden()
    cfg_raw = payload["config"]
    case = payload["cases"]["tied"]
    cfg = granitemoe_config.GraniteMoeModelConfig(
        tie_word_embeddings=True,
        compute_dtype="float32",
        param_dtype="float32",
        **cfg_raw,
    )
    mesh = m3_sharding.create_mesh(devices=_get_devices(1))
    base_model = modeling_granitemoe.create_granitemoe_model(
        cfg, mesh=mesh, rngs=nnx.Rngs(0), scan_layers=True, remat_policy="none", matmul_precision="highest"
    )
    checkpoint_mappings_granitemoe.load_hf_weights_into_model(
        base_model, _build_deterministic_hf_weights(cfg_raw, tie=True, seed=int(case["seed"]))
    )

    tokens_jax = jnp.asarray(payload["tokens"], dtype=jnp.int32)
    ref_logits = np.asarray(case["unpadded_logits"], dtype=np.float32)

    def _assert_parity(mod: modeling_granitemoe.GraniteMoeModel) -> None:
      with jax.sharding.set_mesh(mesh):
        got_logits = mod(tokens_jax).logits
      err = _rel_l2_error(np.asarray(got_logits), ref_logits)
      if err > 1e-5:
        raise AssertionError(f"Parity failed as expected: rel_l2={err:.4e}")

    _assert_parity(base_model)

    def _clone_with_cfg(**cfg_overrides: Any) -> modeling_granitemoe.GraniteMoeModel:
      new_cfg = granitemoe_config.GraniteMoeModelConfig.from_config(base_model.config, **cfg_overrides)
      cloned = modeling_granitemoe.create_granitemoe_model(
          new_cfg, mesh=mesh, rngs=nnx.Rngs(0), scan_layers=True, remat_policy="none", matmul_precision="highest"
      )
      nnx.update(cloned, nnx.clone(nnx.state(base_model)))
      return cloned

    def _perturb_router(_mod: modeling_granitemoe.GraniteMoeModel) -> modeling_granitemoe.GraniteMoeModel:
      cloned = _clone_with_cfg()
      r_var = cloned.layers.block_sparse_moe.router.weight
      noise = jax.random.normal(jax.random.PRNGKey(601), r_var[...].shape, dtype=r_var[...].dtype)
      r_var[...] = _scale_into_rel_band(r_var[...], noise, target_rel_norm=1.5e-2)
      return cloned

    def _perturb_expert_gate_up(_mod: modeling_granitemoe.GraniteMoeModel) -> modeling_granitemoe.GraniteMoeModel:
      cloned = _clone_with_cfg()
      gu_var = cloned.layers.block_sparse_moe.experts.gate_up_proj
      noise = jax.random.normal(jax.random.PRNGKey(602), gu_var[...].shape, dtype=gu_var[...].dtype)
      gu_var[...] = _scale_into_rel_band(gu_var[...], noise, target_rel_norm=1.5e-2)
      return cloned

    perturb_specs = [
        PerturbSpec("embedding_multiplier", lambda _m: _clone_with_cfg(embedding_multiplier=1.0)),
        PerturbSpec(
            "attention_multiplier", lambda _m: _clone_with_cfg(attention_multiplier=1.0 / math.sqrt(cfg.head_dim))
        ),
        PerturbSpec("residual_multiplier", lambda _m: _clone_with_cfg(residual_multiplier=1.0)),
        PerturbSpec("logits_scaling", lambda _m: _clone_with_cfg(logits_scaling=1.0)),
        PerturbSpec("router.weight", _perturb_router),
        PerturbSpec("experts.gate_up_proj", _perturb_expert_gate_up),
    ]

    for spec in perturb_specs:
      perturbed_model = spec.apply(copy.copy(base_model))
      with self.assertRaises(AssertionError, msg=f"Torch-free PerturbSpec {spec.name!r} failed to trip!"):
        _assert_parity(perturbed_model)

  def test_extract_hf_router_logits_handles_legacy_and_v5_22_tuple_layouts(self):
    num_tokens, num_experts, top_k = 20, 8, 2
    expected_logits = np.arange(num_tokens * num_experts, dtype=np.float32).reshape(num_tokens, num_experts)

    # Legacy HF GraniteMoeTopKGating (transformers <= 5.12.1):
    # (index_sorted_experts, batch_index, batch_gates, expert_size, logits)
    legacy_out = (
        np.zeros((num_tokens * top_k,), dtype=np.int64),
        np.zeros((num_tokens * top_k,), dtype=np.int64),
        np.ones((num_tokens * top_k,), dtype=np.float32),
        [5] * num_experts,
        expected_logits,
    )
    self.assertIs(_extract_hf_router_logits(legacy_out, num_experts), expected_logits)

    # Modern HF GraniteMoeTopKRouter (transformers >= 5.22.1):
    # (router_logits, top_k_weights, top_k_index) where out[-1] is Long!
    modern_out = (
        expected_logits,
        np.ones((num_tokens, top_k), dtype=np.float32),
        np.zeros((num_tokens, top_k), dtype=np.int64),
    )
    self.assertIs(_extract_hf_router_logits(modern_out, num_experts), expected_logits)

    # Direct tensor pass-through:
    self.assertIs(_extract_hf_router_logits(expected_logits, num_experts), expected_logits)


class GraniteMoeTokamaxExecutionTest(absltest.TestCase):
  """Config validation, single-device, and multi-device Tokamax tests for GraniteMoe."""

  def setUp(self):
    super().setUp()
    # Keep eager sharding on across full-suite collection (e.g., wan modules flip flax_always_shard_variable=False).
    self.enter_context(nnx.use_eager_sharding(True))

  def _sync_nnx_vars(self, src_mod: Any, dst_mod: Any) -> None:
    for (_, s_var), (_, d_var) in zip(
        _flatten_nnx_vars(nnx.state(src_mod)),
        _flatten_nnx_vars(nnx.state(dst_mod)),
        strict=True,
    ):
      shd = getattr(d_var.get_value(), "sharding", None)
      d_var.set_value(jax.device_put(s_var.get_value(), shd) if shd is not None else jnp.asarray(s_var.get_value()))

  def test_sparse_matmul_config_validation_and_sharding_axes(self):
    self.assertEqual(granitemoe_config.GraniteMoeModelConfig.granite_3_0_1b_a400m().default_moe_kernel(), "ragged_dot")
    mini = _make_mini_config(hidden_size=32, intermediate_size=16, num_local_experts=4, num_experts_per_tok=2)
    exp_default = modeling_granitemoe.GraniteMoeExperts(mini, rngs=nnx.Rngs(0), matmul_precision="highest")
    self.assertTrue(exp_default.sparse_matmul)
    self.assertEqual(exp_default.executor.kind, "ragged_dot")
    exp_dense = modeling_granitemoe.GraniteMoeExperts(
        mini, rngs=nnx.Rngs(0), moe=MoEConfig(kernel="dense"), matmul_precision="highest"
    )
    self.assertFalse(exp_dense.sparse_matmul)
    self.assertEqual(exp_dense.executor.kind, "dense")

    with self.assertRaises(ValueError):
      MoEConfig(kernel="bogus_kernel")  # type: ignore[arg-type]
    with self.assertRaises(ValueError):
      MoEConfig.from_pyconfig(
          types.SimpleNamespace(sparse_matmul=True, megablox=False, use_tokamax_gmm=False, use_gmm_v2=True)
      )
    for bad_bool in ("not_a_bool", None):
      with self.assertRaises(ValueError):
        MoEConfig(use_ragged_sort=bad_bool)  # type: ignore[arg-type]

    ns_moe = types.SimpleNamespace(
        sparse_matmul=True,
        use_tokamax_gmm=True,
        use_gmm_v2=False,
        megablox=False,
        capacity_factor=1.25,
        ragged_buffer_factor=1.5,
        moe_dropless_buffer_factor=-1.0,
        use_ragged_sort=True,
    )
    moe_cfg = MoEConfig.from_pyconfig(ns_moe)
    self.assertEqual(moe_cfg.kernel, "tokamax")
    self.assertEqual(moe_cfg.capacity_factor, 1.25)
    self.assertEqual(moe_cfg.ragged_buffer_factor, 1.5)
    self.assertTrue(moe_cfg.use_ragged_sort)
    mesh_1 = m3_sharding.create_mesh(devices=jax.devices()[:1])
    with jax.set_mesh(mesh_1):
      exp_moe = modeling_granitemoe.GraniteMoeExperts(
          mini,
          sharding=modeling_granitemoe.GraniteMoeSharding(),
          rngs=nnx.Rngs(0),
          moe=moe_cfg,
          matmul_precision="highest",
      )
    self.assertEqual(exp_moe.executor.kind, "tokamax")
    self.assertEqual(exp_moe.executor.capacity_factor, 1.25)
    self.assertEqual(exp_moe.executor.ragged_buffer_factor, 1.5)
    self.assertTrue(exp_moe.executor.use_ragged_sort)

    ns_dbf = types.SimpleNamespace(
        sparse_matmul=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        megablox=False,
        capacity_factor=-1.0,
        ragged_buffer_factor=-1.0,
        moe_dropless_buffer_factor=1.5,
        use_ragged_sort=False,
    )
    moe_dbf = MoEConfig.from_pyconfig(ns_dbf)
    self.assertEqual(moe_dbf.dropless_buffer_factor, 1.5)
    with jax.set_mesh(mesh_1):
      exp_dbf = modeling_granitemoe.GraniteMoeExperts(
          mini,
          sharding=modeling_granitemoe.GraniteMoeSharding(),
          rngs=nnx.Rngs(0),
          moe=moe_dbf,
          matmul_precision="highest",
      )
    self.assertEqual(exp_dbf.executor.dropless_buffer_factor, 1.5)
    for bad_dbf in (True, -2.0):
      with self.assertRaises(ValueError):
        MoEConfig(dropless_buffer_factor=bad_dbf)

    shd = modeling_granitemoe.GraniteMoeSharding()
    self.assertEqual(
        shd("input_linear", ("experts", "expert_embed", "expert_mlp")),
        jax.sharding.PartitionSpec(("fsdp", "expert"), None, "tensor"),
    )
    self.assertEqual(
        shd("logits", ("batch_sequence", "vocab"), m3_sharding.TensorType.ACTIVATION),
        jax.sharding.PartitionSpec(("data", "fsdp", "expert"), None),
    )
    with self.assertRaises(KeyError):
      shd("bad_w", ("batch_sequence",), m3_sharding.TensorType.WEIGHT)
    shd_4 = modeling_granitemoe.GraniteMoeSharding(fsdp_size=2, ep_size=2)
    abs_mesh = jax.sharding.AbstractMesh(
        (1, 2, 1, 2),
        ("data", "fsdp", "tensor", "expert"),
        axis_types=(jax.sharding.AxisType.Auto,) * 4,
    )
    with jax.sharding.use_abstract_mesh(abs_mesh):
      # pylint: disable=protected-access
      div_jaxpr = str(
          jax.make_jaxpr(
              lambda x: modeling_granitemoe._constrain_activation(shd_4, x, "logits", ("batch_sequence", "vocab"))
          )(jax.ShapeDtypeStruct((4, 8), jnp.float32))
      )
      indiv_jaxpr = str(
          jax.make_jaxpr(
              lambda x: modeling_granitemoe._constrain_activation(shd_4, x, "logits", ("batch_sequence", "vocab"))
          )(jax.ShapeDtypeStruct((3, 8), jnp.float32))
      )
      # pylint: enable=protected-access
      self.assertIn("('data', 'fsdp', 'expert')", div_jaxpr)
      self.assertNotIn("('data', 'fsdp', 'expert')", indiv_jaxpr)

  def test_from_config_legacy_and_untyped_fallbacks(self):
    # 1. `base_mlp_dim` is preserved when `base_moe_mlp_dim` is omitted (MaxTextConfig default -1).
    mlp_ns = types.SimpleNamespace(
        base_emb_dim=64,
        base_mlp_dim=48,
        base_num_decoder_layers=2,
        base_num_query_heads=4,
        base_num_kv_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
    )
    mlp_cfg = granitemoe_config.GraniteMoeModelConfig.from_config(mlp_ns)
    self.assertEqual(mlp_cfg.intermediate_size, 48)

    # 2. `torch.dtype`-like `dtype` / `torch_dtype` attributes normalize cleanly without importing torch.
    class _FakeTorchDtype:

      def __init__(self, name: str):
        self._name = name

      def __str__(self) -> str:
        return f"torch.{self._name}"

    hf_like = types.SimpleNamespace(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        torch_dtype=_FakeTorchDtype("float32"),
    )
    hf_cfg = granitemoe_config.GraniteMoeModelConfig.from_config(hf_like)
    self.assertEqual(hf_cfg.compute_dtype.value, "float32")
    hf_like_dtype = types.SimpleNamespace(**{**vars(hf_like), "dtype": _FakeTorchDtype("bfloat16")})
    self.assertEqual(granitemoe_config.GraniteMoeModelConfig.from_config(hf_like_dtype).compute_dtype.value, "bfloat16")

    # 3. `GraniteMoeModel` and `create_granitemoe_model` accept dicts, partial namespaces, and `matmul_precision=None`.
    raw_dict = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 48,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "scan_layers": False,
        "matmul_precision": None,
    }
    m_dict = nnx.eval_shape(lambda: modeling_granitemoe.GraniteMoeModel(raw_dict, rngs=nnx.Rngs(0)))
    self.assertFalse(m_dict.scan_layers)
    self.assertEqual(m_dict.matmul_precision, "default")
    m_ns = nnx.eval_shape(
        lambda: modeling_granitemoe.create_granitemoe_model(
            types.SimpleNamespace(**raw_dict), rngs=nnx.Rngs(0), num_hidden_layers=2
        )
    )
    self.assertEqual(m_ns.config.num_hidden_layers, 2)
    self.assertFalse(m_ns.scan_layers)
    self.assertEqual(m_ns.matmul_precision, "default")

    # Unsupported legacy MoE knobs on partial namespaces (without `sparse_matmul`) are still rejected.
    with self.assertRaisesRegex(NotImplementedError, "use_ring_of_experts"):
      nnx.eval_shape(
          lambda: modeling_granitemoe.GraniteMoeModel(
              types.SimpleNamespace(**raw_dict, use_ring_of_experts=True), rngs=nnx.Rngs(0)
          )
      )
    with self.assertRaisesRegex(ValueError, "fp8_moe"):
      nnx.eval_shape(
          lambda: modeling_granitemoe.GraniteMoeModel(types.SimpleNamespace(**raw_dict, fp8_moe=True), rngs=nnx.Rngs(0))
      )

    # 4. `supports_routed_bias_update()` is False and `train_cfg` guards reject unsupported settings.
    self.assertFalse(mlp_cfg.supports_routed_bias_update())
    for bad_kw, pat in (
        ({"num_vocab_tiling": 2, "routed_bias_update_rate": 0.0}, "num_vocab_tiling"),
        ({"num_vocab_tiling": 1, "routed_bias_update_rate": 0.005}, "routed_bias_update_rate"),
    ):
      fake_train = types.SimpleNamespace(
          **bad_kw,
          moe=MoEConfig(),
          transforms=types.SimpleNamespace(scan_layers=True, remat_policy="none"),
          matmul_precision="default",
      )
      with self.assertRaisesRegex(ValueError, pat):
        nnx.eval_shape(lambda tc=fake_train: modeling_granitemoe.GraniteMoeModel(mlp_cfg, rngs=nnx.Rngs(0), train_cfg=tc))

  def test_multidevice_compound_ep_rejects_bounded_dropless_buffer_factor(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest(f"Requires >= 4 devices; got {len(devices)}.")
    mesh_ep4 = m3_sharding.create_mesh(ici={"expert": 4}, devices=devices[:4])
    cfg_ep_dbf = _make_mini_config(num_local_experts=8)
    moe_ep_dbf = MoEConfig(kernel="gmm_v2", dropless_buffer_factor=1.5)
    with jax.set_mesh(mesh_ep4):
      exp_ep_dbf = modeling_granitemoe.GraniteMoeExperts(
          cfg_ep_dbf,
          sharding=modeling_granitemoe.GraniteMoeSharding(ep_size=4, num_experts=8),
          rngs=nnx.Rngs(0),
          moe=moe_ep_dbf,
          matmul_precision="highest",
      )
      with self.assertRaisesRegex(NotImplementedError, "moe_dropless_buffer_factor"):
        exp_ep_dbf(
            jnp.zeros((4, 2, cfg_ep_dbf.hidden_size), dtype=jnp.float32),
            jnp.zeros((4, 2, cfg_ep_dbf.num_experts_per_tok), dtype=jnp.int32),
            jnp.ones((4, 2, cfg_ep_dbf.num_experts_per_tok), dtype=jnp.float32),
        )

  def test_single_device_tokamax_forward_vjp_parity(self):
    cfg = _make_mini_config()
    moe_dense = MoEConfig(kernel="dense")
    moe_gmm_v2 = MoEConfig(kernel="gmm_v2")
    exp_ref = modeling_granitemoe.GraniteMoeExperts(cfg, rngs=nnx.Rngs(5), moe=moe_dense, matmul_precision="highest")
    exp_tok = modeling_granitemoe.GraniteMoeExperts(cfg, rngs=nnx.Rngs(5), moe=moe_gmm_v2, matmul_precision="highest")
    self._sync_nnx_vars(exp_ref, exp_tok)

    # Small token count (2 * 3 = 6 tokens * top_k=2 -> M=12 < 128) + sentinel -1 unassigned slot (F6, F8).
    x = jax.random.normal(jax.random.PRNGKey(13), (2, 3, cfg.hidden_size), dtype=jnp.float32)
    idx = jnp.array([[[0, 1], [2, -1], [4, 5]], [[1, 3], [6, 7], [0, -1]]], dtype=jnp.int32)
    gates = jnp.array(
        [[[0.6, 0.4], [1.0, 0.9], [0.5, 0.5]], [[0.7, 0.3], [0.2, 0.8], [1.0, 0.5]]],
        dtype=jnp.float32,
    )
    cot = jax.random.normal(jax.random.PRNGKey(17), x.shape, dtype=jnp.float32)

    out_ref = exp_ref(x, idx, gates)
    out_tok = exp_tok(x, idx, gates)
    np.testing.assert_allclose(np.asarray(out_tok), np.asarray(out_ref), rtol=1e-5, atol=1e-5)

    def _loss(mod, x_in):
      return jnp.sum(mod(x_in, idx, gates) * cot)

    _, (gmod_ref, gx_ref) = nnx.value_and_grad(_loss, argnums=(0, 1))(exp_ref, x)
    _, (gmod_tok, gx_tok) = nnx.value_and_grad(_loss, argnums=(0, 1))(exp_tok, x)
    np.testing.assert_allclose(np.asarray(gx_tok), np.asarray(gx_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(gmod_tok.gate_up_proj.get_value()),
        np.asarray(gmod_ref.gate_up_proj.get_value()),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(gmod_tok.down_proj.get_value()),
        np.asarray(gmod_ref.down_proj.get_value()),
        rtol=1e-5,
        atol=1e-5,
    )

    # Negative control: perturbing gate_up_proj breaks output parity.
    exp_bad = modeling_granitemoe.GraniteMoeExperts(cfg, rngs=nnx.Rngs(5), moe=moe_gmm_v2, matmul_precision="highest")
    self._sync_nnx_vars(exp_ref, exp_bad)
    exp_bad.gate_up_proj.set_value(exp_bad.gate_up_proj.get_value() + 2.0)
    self.assertGreater(float(jnp.max(jnp.abs(exp_bad(x, idx, gates) - out_ref))), 1e-3)

    # Single-device ragged_dot capacity_factor and ragged_buffer_factor parity vs dense.
    exp_cap_d = modeling_granitemoe.GraniteMoeExperts(
        cfg, rngs=nnx.Rngs(5), moe=MoEConfig(kernel="dense", capacity_factor=0.5), matmul_precision="highest"
    )
    exp_cap_r = modeling_granitemoe.GraniteMoeExperts(
        cfg, rngs=nnx.Rngs(5), moe=MoEConfig(kernel="ragged_dot", capacity_factor=0.5), matmul_precision="highest"
    )
    self._sync_nnx_vars(exp_ref, exp_cap_d)
    self._sync_nnx_vars(exp_ref, exp_cap_r)
    idx_skew = jnp.zeros_like(idx)
    np.testing.assert_allclose(
        np.asarray(exp_cap_r(x, idx_skew, gates)),
        np.asarray(exp_cap_d(x, idx_skew, gates)),
        rtol=1e-5,
        atol=1e-5,
    )
    self.assertGreater(float(jnp.max(jnp.abs(exp_cap_r(x, idx_skew, gates) - exp_ref(x, idx_skew, gates)))), 1e-3)

  def test_multidevice_tokamax_forward_vjp_parity_and_no_weight_all_gather(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest(f"Requires >= 4 devices; got {len(devices)}.")
    cfg = _make_mini_config()
    moe_dense = MoEConfig(kernel="dense")
    moe_gmm_v2 = MoEConfig(kernel="gmm_v2")

    def _moe_forbidden_shapes(m_cfg: granitemoe_config.GraniteMoeModelConfig, tp_size: int) -> dict[tuple[int, ...], str]:
      n_exp = m_cfg.num_local_experts
      h_dim = m_cfg.hidden_size
      i_dim = m_cfg.intermediate_size
      forbidden: dict[tuple[int, ...], str] = {
          (n_exp, h_dim, 2, i_dim): "experts.gate_up_proj",
          (n_exp, h_dim, 2 * i_dim): "experts.gate_up_proj[collapsed]",
          (n_exp, h_dim * 2, i_dim): "experts.gate_up_proj[collapsed]",
          (n_exp, i_dim, h_dim): "experts.down_proj",
      }
      if tp_size > 1 and i_dim % tp_size == 0:
        i_tp = i_dim // tp_size
        forbidden[(n_exp, h_dim, 2, i_tp)] = "experts.gate_up_proj[tp_shard]"
        forbidden[(n_exp, h_dim, 2 * i_tp)] = "experts.gate_up_proj[tp_shard_collapsed]"
        forbidden[(n_exp, h_dim * 2, i_tp)] = "experts.gate_up_proj[tp_shard_collapsed]"
        forbidden[(n_exp, i_tp, h_dim)] = "experts.down_proj[tp_shard]"
      return forbidden

    moe_ref = modeling_granitemoe.GraniteMoeMoE(cfg, rngs=nnx.Rngs(31), moe=moe_dense, matmul_precision="highest")
    x3d = jax.random.normal(jax.random.PRNGKey(37), (4, 4, cfg.hidden_size), dtype=jnp.float32)
    cot3d = jax.random.normal(jax.random.PRNGKey(41), x3d.shape, dtype=jnp.float32)

    @nnx.jit
    def _ref_moe_step(m, inp, c):
      def _l(mod, z):
        y, _, _ = mod(z)
        return jnp.sum(y * c), y

      (loss_v, y_v), (gmod_v, dx_v) = nnx.value_and_grad(_l, argnums=(0, 1), has_aux=True)(m, inp)
      return loss_v, y_v, gmod_v, dx_v

    _, ref_y, ref_gmod, ref_dx = _ref_moe_step(moe_ref, x3d, cot3d)
    ref_gmod_flat = list(nnx.to_flat_state(ref_gmod))

    full_expert_ag_re = rf"f32\[{cfg.num_local_experts},[0-9,]+\].*all-gather(?:-start)?\("
    h_dim = cfg.hidden_size
    i_dim = cfg.intermediate_size
    local_expert_wt_ag_re = (
        rf"f32\[[0-9]+,{h_dim},2,{i_dim}\].*all-gather(?:-start)?\(|"
        rf"f32\[[0-9]+,{i_dim},{h_dim}\].*all-gather(?:-start)?\("
    )

    for ici in ({"data": 4}, {"fsdp": 2, "expert": 2}, {"fsdp": 2, "tensor": 2}):
      mesh = m3_sharding.create_mesh(ici=ici, devices=devices[:4])
      shd = modeling_granitemoe.GraniteMoeSharding.from_mesh(mesh, cfg)
      with jax.set_mesh(mesh):
        moe_tok = modeling_granitemoe.GraniteMoeMoE(
            cfg, sharding=shd, rngs=nnx.Rngs(31), moe=moe_gmm_v2, matmul_precision="highest"
        )
        self._sync_nnx_vars(moe_ref, moe_tok)
        x_shd = jax.device_put(
            x3d,
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(("data", "fsdp", "expert"), None, None)),
        )
        cot_shd = jax.device_put(cot3d, x_shd.sharding)

        @nnx.jit
        def _step(m, inp, c):
          def _l(mod, z):
            y, _, _ = mod(z)
            return jnp.sum(y * c), y

          (loss_v, y_v), (gmod_v, dx_v) = nnx.value_and_grad(_l, argnums=(0, 1), has_aux=True)(m, inp)
          return loss_v, y_v, gmod_v, dx_v

        hlo = _step.lower(moe_tok, x_shd, cot_shd).compile().as_text()
        forbidden = _moe_forbidden_shapes(cfg, tp_size=int(mesh.shape["tensor"]))
        _assert_zero_expert_all_gather(hlo, forbidden, tag=f"granite_tokamax_{ici}")
        full_expert_ag = re.findall(full_expert_ag_re, hlo)
        self.assertEmpty(
            full_expert_ag,
            msg=f"Found forbidden full-expert weight all-gather on ici={ici}: {full_expert_ag}",
        )
        local_wt_ag = re.findall(local_expert_wt_ag_re, hlo)
        self.assertEmpty(
            local_wt_ag,
            msg=f"Expected zero expert-weight all-gather on compound ici={ici}; got {local_wt_ag}",
        )

        if ici == {"fsdp": 2, "expert": 2}:
          self.assertIsInstance(moe_tok.experts.gate_up_proj.get_value().sharding, jax.sharding.NamedSharding)
          replicated_s = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None, None, None))
          hlo_pos = (
              jax.jit(lambda v, s=replicated_s: jax.lax.with_sharding_constraint(v, s))
              .lower(moe_tok.experts.gate_up_proj.get_value())
              .compile()
              .as_text()
          )
          with self.assertRaisesRegex(AssertionError, "Forbidden expert weight all-gather"):
            _assert_zero_expert_all_gather(hlo_pos, forbidden, tag="granite_tokamax_pos_control")
          self.assertNotEmpty(re.findall(full_expert_ag_re, hlo_pos))

        _, y_tok, gmod_tok, dx_tok = _step(moe_tok, x_shd, cot_shd)
        np.testing.assert_allclose(np.asarray(y_tok), np.asarray(ref_y), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(dx_tok), np.asarray(ref_dx), rtol=1e-4, atol=1e-4)
        tok_gmod_flat = list(nnx.to_flat_state(gmod_tok))
        self.assertLen(tok_gmod_flat, len(ref_gmod_flat))
        for (p_ref, g_ref), (p_tok, g_tok) in zip(ref_gmod_flat, tok_gmod_flat):
          self.assertEqual(p_tok, p_ref)
          np.testing.assert_allclose(
              np.asarray(g_tok),
              np.asarray(g_ref),
              rtol=1e-4,
              atol=1e-4,
              err_msg=f"Param grad mismatch for {p_tok} on ici={ici}",
          )

    # Non-compound EP > 1 layout (6 experts on fsdp=2, expert=2: 6 % (2*2) != 0, 6 % 2 == 0).
    cfg_nc = _make_mini_config(num_local_experts=6)
    moe_nc_ref = modeling_granitemoe.GraniteMoeMoE(cfg_nc, rngs=nnx.Rngs(43), moe=moe_dense, matmul_precision="highest")
    x_dec = jax.random.normal(jax.random.PRNGKey(47), (1, 1, cfg_nc.hidden_size), dtype=jnp.float32)
    _, ref_nc_y, ref_nc_gmod, ref_nc_dx = _ref_moe_step(moe_nc_ref, x3d, cot3d)
    ref_nc_gmod_flat = list(nnx.to_flat_state(ref_nc_gmod))
    ref_nc_dec_y, _, _ = nnx.jit(lambda m, inp: m(inp))(moe_nc_ref, x_dec)

    mesh_nc = m3_sharding.create_mesh(ici={"fsdp": 2, "expert": 2}, devices=devices[:4])
    shd_nc = modeling_granitemoe.GraniteMoeSharding.from_mesh(mesh_nc, cfg_nc)
    self.assertFalse(shd_nc.compound_ep)
    with jax.set_mesh(mesh_nc):
      moe_nc_tok = modeling_granitemoe.GraniteMoeMoE(
          cfg_nc, sharding=shd_nc, rngs=nnx.Rngs(43), moe=moe_gmm_v2, matmul_precision="highest"
      )
      self._sync_nnx_vars(moe_nc_ref, moe_nc_tok)
      x_nc_shd = jax.device_put(
          x3d,
          jax.sharding.NamedSharding(mesh_nc, jax.sharding.PartitionSpec(("data", "fsdp", "expert"), None, None)),
      )
      cot_nc_shd = jax.device_put(cot3d, x_nc_shd.sharding)

      @nnx.jit
      def _step_nc(m, inp, c):
        def _l(mod, z):
          y, _, _ = mod(z)
          return jnp.sum(y * c), y

        (loss_v, y_v), (gmod_v, dx_v) = nnx.value_and_grad(_l, argnums=(0, 1), has_aux=True)(m, inp)
        return loss_v, y_v, gmod_v, dx_v

      hlo_nc = _step_nc.lower(moe_nc_tok, x_nc_shd, cot_nc_shd).compile().as_text()
      forbidden_nc = _moe_forbidden_shapes(cfg_nc, tp_size=int(mesh_nc.shape["tensor"]))
      _assert_zero_expert_all_gather(hlo_nc, forbidden_nc, tag="granite_tokamax_non_compound_fsdp2_ep2")
      full_nc_ag = re.findall(rf"f32\[{cfg_nc.num_local_experts},[0-9,]+\].*all-gather(?:-start)?\(", hlo_nc)
      self.assertEmpty(
          full_nc_ag,
          msg=f"Found forbidden full-expert weight all-gather on non-compound EP=2: {full_nc_ag}",
      )

      _, nc_y_tok, nc_gmod_tok, nc_dx_tok = _step_nc(moe_nc_tok, x_nc_shd, cot_nc_shd)
      np.testing.assert_allclose(np.asarray(nc_y_tok), np.asarray(ref_nc_y), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(nc_dx_tok), np.asarray(ref_nc_dx), rtol=1e-4, atol=1e-4)
      nc_tok_gmod_flat = list(nnx.to_flat_state(nc_gmod_tok))
      self.assertLen(nc_tok_gmod_flat, len(ref_nc_gmod_flat))
      for (p_ref, g_ref), (p_tok, g_tok) in zip(ref_nc_gmod_flat, nc_tok_gmod_flat):
        self.assertEqual(p_tok, p_ref)
        np.testing.assert_allclose(
            np.asarray(g_tok),
            np.asarray(g_ref),
            rtol=1e-4,
            atol=1e-4,
            err_msg=f"Non-compound EP param grad mismatch for {p_tok}",
        )

      x_dec_shd = jax.device_put(x_dec, jax.sharding.NamedSharding(mesh_nc, jax.sharding.PartitionSpec(None, None, None)))
      nc_dec_y_tok, _, _ = nnx.jit(lambda m, inp: m(inp))(moe_nc_tok, x_dec_shd)
      np.testing.assert_allclose(np.asarray(nc_dec_y_tok), np.asarray(ref_nc_dec_y), rtol=1e-4, atol=1e-4)

    # Compound EP (fsdp=2, expert=2) capacity_factor & ragged_buffer_factor parity vs dense.
    mesh_c = m3_sharding.create_mesh(ici={"fsdp": 2, "expert": 2}, devices=devices[:4])
    shd_c = modeling_granitemoe.GraniteMoeSharding.from_mesh(mesh_c, cfg)
    self.assertTrue(shd_c.compound_ep)
    exp_c_ref = modeling_granitemoe.GraniteMoeExperts(
        cfg, rngs=nnx.Rngs(53), moe=MoEConfig(kernel="dense", capacity_factor=0.5), matmul_precision="highest"
    )
    exp_c_unb = modeling_granitemoe.GraniteMoeExperts(cfg, rngs=nnx.Rngs(53), moe=moe_dense, matmul_precision="highest")
    self._sync_nnx_vars(exp_c_ref, exp_c_unb)
    idx_c_skew = jnp.zeros((4, 4, cfg.num_experts_per_tok), dtype=jnp.int32)
    gates_c = jnp.full((4, 4, cfg.num_experts_per_tok), 0.5, dtype=jnp.float32)
    y_c_cap_ref = exp_c_ref(x3d, idx_c_skew, gates_c)
    y_c_unb_ref = exp_c_unb(x3d, idx_c_skew, gates_c)
    with jax.set_mesh(mesh_c):
      exp_c_cap = modeling_granitemoe.GraniteMoeExperts(
          cfg,
          sharding=shd_c,
          rngs=nnx.Rngs(53),
          moe=MoEConfig(kernel="gmm_v2", capacity_factor=0.5),
          matmul_precision="highest",
      )
      exp_c_rbf = modeling_granitemoe.GraniteMoeExperts(
          cfg,
          sharding=shd_c,
          rngs=nnx.Rngs(53),
          moe=MoEConfig(kernel="gmm_v2", ragged_buffer_factor=0.25),
          matmul_precision="highest",
      )
      self._sync_nnx_vars(exp_c_ref, exp_c_cap)
      self._sync_nnx_vars(exp_c_ref, exp_c_rbf)
      act_s = jax.sharding.NamedSharding(mesh_c, jax.sharding.PartitionSpec(("data", "fsdp", "expert"), None, None))
      x_c_s = jax.device_put(x3d, act_s)
      i_c_s = jax.device_put(idx_c_skew, act_s)
      g_c_s = jax.device_put(gates_c, act_s)
      y_c_cap = nnx.jit(lambda m, a, b, c: m(a, b, c))(exp_c_cap, x_c_s, i_c_s, g_c_s)
      y_c_rbf = nnx.jit(lambda m, a, b, c: m(a, b, c))(exp_c_rbf, x_c_s, i_c_s, g_c_s)
    np.testing.assert_allclose(np.asarray(y_c_cap), np.asarray(y_c_cap_ref), rtol=1e-4, atol=1e-4)
    self.assertGreater(float(jnp.max(jnp.abs(np.asarray(y_c_cap) - np.asarray(y_c_unb_ref)))), 1e-3)
    self.assertGreater(float(jnp.max(jnp.abs(np.asarray(y_c_rbf) - np.asarray(y_c_unb_ref)))), 1e-3)

  def test_multidevice_non_compound_fsdp_only_uses_gspmd_ragged_dot(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest(f"Requires >= 4 devices; got {len(devices)}.")

    for num_experts, ici, kernel in (
        (6, {"fsdp": 4}, "tokamax"),
        (3, {"fsdp": 2, "tensor": 2}, "gmm_v2"),
    ):
      cfg = _make_mini_config(num_local_experts=num_experts)
      moe_ref = modeling_granitemoe.GraniteMoeMoE(
          cfg, rngs=nnx.Rngs(71), moe=MoEConfig(kernel="dense"), matmul_precision="highest"
      )
      x3d = jax.random.normal(jax.random.PRNGKey(73), (4, 4, cfg.hidden_size), dtype=jnp.float32)
      cot3d = jax.random.normal(jax.random.PRNGKey(79), x3d.shape, dtype=jnp.float32)

      @nnx.jit
      def _step(m, inp, c):
        def _l(mod, z):
          y, _, _ = mod(z)
          return jnp.sum(y * c), y

        (_, y_v), (gmod_v, dx_v) = nnx.value_and_grad(_l, argnums=(0, 1), has_aux=True)(m, inp)
        return y_v, gmod_v, dx_v

      ref_y, ref_gmod, ref_dx = _step(moe_ref, x3d, cot3d)
      ref_gmod_flat = list(nnx.to_flat_state(ref_gmod))

      mesh = m3_sharding.create_mesh(ici=ici, devices=devices[:4])
      shd = modeling_granitemoe.GraniteMoeSharding.from_mesh(mesh, cfg)
      self.assertFalse(shd.compound_ep)
      self.assertEqual(shd.ep_size, 1)
      self.assertGreater(shd.fsdp_size, 1)

      with jax.set_mesh(mesh):
        moe_sp = modeling_granitemoe.GraniteMoeMoE(
            cfg, sharding=shd, rngs=nnx.Rngs(71), moe=MoEConfig(kernel=kernel), matmul_precision="highest"
        )
        self._sync_nnx_vars(moe_ref, moe_sp)
        x_shd = jax.device_put(
            x3d, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(("data", "fsdp", "expert"), None, None))
        )
        cot_shd = jax.device_put(cot3d, x_shd.sharding)

        graphdef, state = nnx.split(moe_sp)
        with (
            mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
            mock.patch.object(m3_moe, "grouped_matmul", wraps=m3_moe.grouped_matmul) as gmm_spy,
        ):

          def _loss_for_jaxpr(st, z, gd=graphdef, cs=cot_shd):
            return jnp.sum(nnx.merge(gd, st)(z)[0] * cs)

          jaxpr_txt = str(jax.make_jaxpr(jax.grad(_loss_for_jaxpr, argnums=(0, 1)))(state, x_shd))
          self.assertIn("ragged_dot", jaxpr_txt)
          self.assertEmpty(gmm_spy.call_args_list)

        hlo = _step.lower(moe_sp, x_shd, cot_shd).compile().as_text()
        full_ag = re.findall(rf"f32\[{num_experts},[0-9,]+\].*all-gather(?:-start)?\(", hlo)
        self.assertEmpty(full_ag, msg=f"Unexpected full-expert all-gather for ici={ici}: {full_ag}")

        y_sp, gmod_sp, dx_sp = _step(moe_sp, x_shd, cot_shd)
        np.testing.assert_allclose(np.asarray(y_sp), np.asarray(ref_y), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(dx_sp), np.asarray(ref_dx), rtol=1e-4, atol=1e-4)
        for (p_ref, g_ref), (p_sp, g_sp) in zip(ref_gmod_flat, nnx.to_flat_state(gmod_sp), strict=True):
          self.assertEqual(p_sp, p_ref)
          np.testing.assert_allclose(np.asarray(g_sp), np.asarray(g_ref), rtol=1e-4, atol=1e-4)

  def test_multidevice_non_compound_fsdp_only_skips_sparsecore_ragged_sort(self):
    """Proves SparseCore ragged_sort is off outside shard_map (FSDP > 1, EP == 1) and active inside."""
    from maxtext.kernels.ragged import ragged_sort  # pylint: disable=import-outside-toplevel

    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest(f"Requires >= 4 devices; got {len(devices)}.")

    cfg_nc = _make_mini_config(num_local_experts=6)
    moe_rsort = MoEConfig(kernel="gmm_v2", use_ragged_sort=True)
    moe_ref = modeling_granitemoe.GraniteMoeMoE(
        cfg_nc, rngs=nnx.Rngs(71), moe=MoEConfig(kernel="dense"), matmul_precision="highest"
    )
    x3d = jax.random.normal(jax.random.PRNGKey(73), (4, 4, cfg_nc.hidden_size), dtype=jnp.float32)
    cot3d = jax.random.normal(jax.random.PRNGKey(79), x3d.shape, dtype=jnp.float32)

    @nnx.jit
    def _step(m, inp, c):
      def _l(mod, z):
        y, _, _ = mod(z)
        return jnp.sum(y * c), y

      (_, y_v), (gmod_v, dx_v) = nnx.value_and_grad(_l, argnums=(0, 1), has_aux=True)(m, inp)
      return y_v, gmod_v, dx_v

    ref_y, _, ref_dx = _step(moe_ref, x3d, cot3d)
    mesh_nc = m3_sharding.create_mesh(ici={"fsdp": 4}, devices=devices[:4])
    shd_nc = modeling_granitemoe.GraniteMoeSharding.from_mesh(mesh_nc, cfg_nc)
    self.assertFalse(shd_nc.compound_ep)
    with jax.set_mesh(mesh_nc):
      moe_nc = modeling_granitemoe.GraniteMoeMoE(
          cfg_nc, sharding=shd_nc, rngs=nnx.Rngs(71), moe=moe_rsort, matmul_precision="highest"
      )
      self._sync_nnx_vars(moe_ref, moe_nc)
      x_shd = jax.device_put(
          x3d, jax.sharding.NamedSharding(mesh_nc, jax.sharding.PartitionSpec(("data", "fsdp", "expert"), None, None))
      )
      cot_shd = jax.device_put(cot3d, x_shd.sharding)
      with (
          mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
          mock.patch.object(m3_moe, "_can_use_sparsecore_ragged_sort", return_value=True),
          mock.patch.object(ragged_sort, "a2a_ragged_sort", side_effect=AssertionError("must not run outside shard_map")),
          mock.patch.object(
              ragged_sort, "a2a_ragged_unsort", side_effect=AssertionError("must not run outside shard_map")
          ),
          mock.patch.object(m3_moe, "permute_ragged_rows", wraps=m3_moe.permute_ragged_rows) as perm_spy,
          mock.patch.object(m3_moe, "unpermute_ragged_rows", wraps=m3_moe.unpermute_ragged_rows) as unperm_spy,
      ):
        y_nc, _, dx_nc = _step(moe_nc, x_shd, cot_shd)
        self.assertEmpty(perm_spy.call_args_list)
        self.assertEmpty(unperm_spy.call_args_list)
    np.testing.assert_allclose(np.asarray(y_nc), np.asarray(ref_y), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dx_nc), np.asarray(ref_dx), rtol=1e-4, atol=1e-4)

    # Positive control: compound shard_map still enables permute_ragged_rows/unpermute_ragged_rows.
    cfg_ep = _make_mini_config(num_local_experts=8)
    mesh_ep = m3_sharding.create_mesh(ici={"fsdp": 2, "expert": 2}, devices=devices[:4])
    shd_ep = modeling_granitemoe.GraniteMoeSharding.from_mesh(mesh_ep, cfg_ep)
    self.assertTrue(shd_ep.compound_ep)
    with jax.set_mesh(mesh_ep):
      moe_ep = modeling_granitemoe.GraniteMoeMoE(
          cfg_ep, sharding=shd_ep, rngs=nnx.Rngs(71), moe=moe_rsort, matmul_precision="highest"
      )
      x_ep = jax.device_put(
          x3d, jax.sharding.NamedSharding(mesh_ep, jax.sharding.PartitionSpec(("data", "fsdp", "expert"), None, None))
      )
      with (
          mock.patch.object(m3_moe, "permute_ragged_rows", wraps=m3_moe.permute_ragged_rows) as ep_perm_spy,
          mock.patch.object(m3_moe, "unpermute_ragged_rows", wraps=m3_moe.unpermute_ragged_rows) as ep_unperm_spy,
      ):
        _ = moe_ep(x_ep)
        self.assertNotEmpty(ep_perm_spy.call_args_list)
        self.assertNotEmpty(ep_unperm_spy.call_args_list)

  def test_single_device_sparse_matmul_false_executes_dense_without_ragged_dot(self):
    cfg = _make_mini_config()
    exp_dense = modeling_granitemoe.GraniteMoeExperts(
        cfg, rngs=nnx.Rngs(11), moe=MoEConfig(kernel="dense"), matmul_precision="highest"
    )
    exp_rdot = modeling_granitemoe.GraniteMoeExperts(
        cfg, rngs=nnx.Rngs(11), moe=MoEConfig(kernel="ragged_dot"), matmul_precision="highest"
    )
    self.assertEqual(exp_dense.executor.kind, "dense")
    self.assertEqual(exp_rdot.executor.kind, "ragged_dot")
    self._sync_nnx_vars(exp_dense, exp_rdot)

    x = jax.random.normal(jax.random.PRNGKey(21), (2, 3, cfg.hidden_size), dtype=jnp.float32)
    idx = jnp.array([[[0, 1], [2, -1], [4, 5]], [[1, 3], [6, 7], [0, -1]]], dtype=jnp.int32)
    gates = jnp.array(
        [[[0.6, 0.4], [1.0, 0.9], [0.5, 0.5]], [[0.7, 0.3], [0.2, 0.8], [1.0, 0.5]]],
        dtype=jnp.float32,
    )
    cot = jax.random.normal(jax.random.PRNGKey(23), x.shape, dtype=jnp.float32)

    @nnx.jit
    def _step(mod, x_in):
      def _loss(m, inp):
        y = m(inp, idx, gates)
        return jnp.sum(y * cot), y

      (_, y_out), (gmod, gx) = nnx.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(mod, x_in)
      return y_out, gmod, gx

    # Positive control on the jaxpr: CPU lowering decomposes `ragged_dot` into masked dots before HLO.
    self.assertIn("ragged_dot", _grad_jaxpr_text(exp_rdot, x, cot, idx, gates))
    self.assertNotIn("ragged_dot", _grad_jaxpr_text(exp_dense, x, cot, idx, gates))
    self.assertNotIn("ragged-dot", _step.lower(exp_dense, x).compile().as_text())

    y_dense, gmod_dense, gx_dense = _step(exp_dense, x)
    y_rdot, gmod_rdot, gx_rdot = _step(exp_rdot, x)
    np.testing.assert_allclose(np.asarray(y_dense), np.asarray(y_rdot), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(gx_dense), np.asarray(gx_rdot), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(gmod_dense.gate_up_proj.get_value()),
        np.asarray(gmod_rdot.gate_up_proj.get_value()),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(gmod_dense.down_proj.get_value()),
        np.asarray(gmod_rdot.down_proj.get_value()),
        rtol=1e-5,
        atol=1e-5,
    )

  def test_multidevice_sparse_matmul_false_compound_dense_and_ep_guard(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 JAX devices; got {jax.device_count()}.")
    devices = jax.devices()[:4]
    cfg_dense = _make_mini_config()
    moe_dense = MoEConfig(kernel="dense")
    moe_ref = modeling_granitemoe.GraniteMoeMoE(cfg_dense, rngs=nnx.Rngs(51), moe=moe_dense, matmul_precision="highest")
    x3d = jax.random.normal(jax.random.PRNGKey(53), (4, 4, cfg_dense.hidden_size), dtype=jnp.float32)
    cot3d = jax.random.normal(jax.random.PRNGKey(59), x3d.shape, dtype=jnp.float32)

    @nnx.jit
    def _step(m, inp, c):
      def _l(mod, z):
        y, _, _ = mod(z)
        return jnp.sum(y * c), y

      (_, y_v), (gmod_v, dx_v) = nnx.value_and_grad(_l, argnums=(0, 1), has_aux=True)(m, inp)
      return y_v, gmod_v, dx_v

    ref_y, ref_gmod, ref_dx = _step(moe_ref, x3d, cot3d)
    ref_gmod_flat = list(nnx.to_flat_state(ref_gmod))

    for ici in ({"data": 4}, {"fsdp": 2, "tensor": 2}, {"fsdp": 2, "expert": 2}):
      mesh = m3_sharding.create_mesh(ici=ici, devices=devices)
      shd = modeling_granitemoe.GraniteMoeSharding.from_mesh(mesh, cfg_dense)
      self.assertTrue(shd.compound_ep)
      with jax.set_mesh(mesh):
        moe_dist = modeling_granitemoe.GraniteMoeMoE(
            cfg_dense, sharding=shd, rngs=nnx.Rngs(51), moe=moe_dense, matmul_precision="highest"
        )
        self._sync_nnx_vars(moe_ref, moe_dist)
        x_shd = jax.device_put(
            x3d,
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(("data", "fsdp", "expert"), None, None)),
        )
        cot_shd = jax.device_put(cot3d, x_shd.sharding)
        hlo_dist = _step.lower(moe_dist, x_shd, cot_shd).compile().as_text()
        self.assertNotIn("ragged-dot", hlo_dist, msg=f"Unexpected ragged-dot for sparse_matmul=False on ici={ici}")
        got_y, got_gmod, got_dx = _step(moe_dist, x_shd, cot_shd)
        np.testing.assert_allclose(np.asarray(got_y), np.asarray(ref_y), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(got_dx), np.asarray(ref_dx), rtol=1e-4, atol=1e-4)
        for (p_ref, g_ref), (p_got, g_got) in zip(ref_gmod_flat, nnx.to_flat_state(got_gmod)):
          self.assertEqual(p_got, p_ref)
          np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-4, atol=1e-4)

    # Inferred-mesh call outside `jax.set_mesh` also executes dense without ragged-dot.
    mesh_ft = m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=devices)
    exp_unshd = modeling_granitemoe.GraniteMoeExperts(
        cfg_dense, rngs=nnx.Rngs(61), moe=moe_dense, matmul_precision="highest"
    )
    idx3d = jnp.zeros((4, 4, cfg_dense.num_experts_per_tok), dtype=jnp.int32)
    w3d = jnp.full((4, 4, cfg_dense.num_experts_per_tok), 0.5, dtype=jnp.float32)
    x_ft = jax.device_put(x3d, jax.sharding.NamedSharding(mesh_ft, jax.sharding.PartitionSpec("fsdp", None, None)))
    hlo_inf = nnx.jit(lambda m, inp: m(inp, idx3d, w3d)).lower(exp_unshd, x_ft).compile().as_text()
    self.assertNotIn("ragged-dot", hlo_inf)

    # Non-compound EP > 1 (`6 % (2 * 2) != 0`) still raises NotImplementedError under `sparse_matmul=False`.
    cfg_nc_dense = _make_mini_config(num_local_experts=6)
    mesh_nc = m3_sharding.create_mesh(ici={"fsdp": 2, "expert": 2}, devices=devices)
    shd_nc = modeling_granitemoe.GraniteMoeSharding.from_mesh(mesh_nc, cfg_nc_dense)
    self.assertFalse(shd_nc.compound_ep)
    with jax.set_mesh(mesh_nc):
      moe_nc_dense = modeling_granitemoe.GraniteMoeMoE(
          cfg_nc_dense, sharding=shd_nc, rngs=nnx.Rngs(67), moe=moe_dense, matmul_precision="highest"
      )
      x_nc = jax.device_put(
          x3d, jax.sharding.NamedSharding(mesh_nc, jax.sharding.PartitionSpec(("data", "fsdp", "expert"), None, None))
      )
      with self.assertRaisesRegex(NotImplementedError, "Non-compound EP"):
        nnx.jit(lambda m, inp: m(inp))(moe_nc_dense, x_nc)


# ==============================================================================
# Suite 3: Live PyTorch Weight-Copy Parity & `PerturbSpec` Negative Controls
# ==============================================================================


def _extract_hf_router_logits(out: Any, num_experts: int) -> Any:
  """Extracts `(num_tokens, num_experts)` float router logits across HF transformers versions.

  - `transformers <= 5.12.1` (`GraniteMoeTopKGating`) returns
    `(index_sorted_experts, batch_index, batch_gates, expert_size, logits)` with `logits` at `out[-1]`.
  - `transformers >= 5.22.1` (`GraniteMoeTopKRouter`) returns
    `(router_logits, top_k_weights, top_k_index)` with float `router_logits` at `out[0]` and integer
    `top_k_index` at `out[-1]`.
  """
  if not isinstance(out, tuple):
    return out
  for item in out:
    if getattr(item, "ndim", None) != 2 or item.shape[-1] != num_experts:
      continue
    if HAS_TORCH and torch.is_tensor(item):
      if torch.is_floating_point(item):
        return item
    elif hasattr(item, "dtype") and np.issubdtype(np.asarray(item).dtype, np.floating):
      return item
  raise ValueError(f"Could not find (num_tokens, {num_experts}) float router_logits in router output: {out!r}")


@unittest.skipUnless(HAS_TORCH, "PyTorch + transformers required for HF reference parity tests.")
class GraniteMoePyTorchParityAndPerturbTest(absltest.TestCase):
  """Verifies module-level, E2E forward/backward/loss parity, and `PerturbSpec` negative controls vs HF PyTorch."""

  def _make_hf_config(self, m3_cfg: granitemoe_config.GraniteMoeModelConfig) -> Any:
    """Constructs a matching HuggingFace GraniteMoeConfig in eager attention mode."""
    hf_cfg = hf_granitemoe_cfg.GraniteMoeConfig(  # pylint: disable=unexpected-keyword-arg
        vocab_size=m3_cfg.vocab_size,
        hidden_size=m3_cfg.hidden_size,
        intermediate_size=m3_cfg.intermediate_size,
        num_hidden_layers=m3_cfg.num_hidden_layers,
        num_attention_heads=m3_cfg.num_attention_heads,
        num_key_value_heads=m3_cfg.num_key_value_heads,
        num_local_experts=m3_cfg.num_local_experts,
        num_experts_per_tok=m3_cfg.num_experts_per_tok,
        rms_norm_eps=m3_cfg.rms_norm_eps,
        rope_theta=m3_cfg.rope_theta,
        attention_bias=m3_cfg.attention_bias,
        attention_dropout=0.0,
        hidden_act=m3_cfg.hidden_act,
        tie_word_embeddings=m3_cfg.tie_word_embeddings,
        embedding_multiplier=m3_cfg.embedding_multiplier,
        attention_multiplier=m3_cfg.attention_multiplier,
        residual_multiplier=m3_cfg.residual_multiplier,
        logits_scaling=m3_cfg.logits_scaling,
        router_aux_loss_coef=m3_cfg.router_aux_loss_coef,
    )
    hf_cfg._attn_implementation = "eager"  # pylint: disable=protected-access
    return hf_cfg

  def _build_paired_models(
      self,
      m3_cfg: granitemoe_config.GraniteMoeModelConfig,
      *,
      seed: int = 123,
  ) -> tuple[Any, modeling_granitemoe.GraniteMoeModel, jax.sharding.Mesh]:
    """Builds weight-identical HF PyTorch and MaxText M3 GraniteMoe models."""
    torch.manual_seed(seed)
    hf_cfg = self._make_hf_config(m3_cfg)
    hf_model = hf_granitemoe_mod.GraniteMoeForCausalLM(hf_cfg).to(torch.float32).eval()
    # Randomize norm weights away from all-ones so RMSNorm scale bugs cannot hide.
    with torch.no_grad():
      for name, param in hf_model.named_parameters():
        if "norm" in name:
          param.copy_(1.0 + 0.15 * torch.randn_like(param))

    mesh = m3_sharding.create_mesh(devices=_get_devices(1))
    m3_model = modeling_granitemoe.create_granitemoe_model(
        m3_cfg, mesh=mesh, rngs=nnx.Rngs(0), matmul_precision="highest"
    )
    checkpoint_mappings_granitemoe.load_hf_weights_into_model(m3_model, hf_model.state_dict())
    return hf_model, m3_model, mesh

  def test_layerwise_rmsnorm_attention_moe_and_decoder_layer_parity(self):
    cfg = _make_mini_config(num_hidden_layers=1)
    hf_model, m3_model, mesh = self._build_paired_models(cfg, seed=101)
    hf_layer = hf_model.model.layers[0]

    rng = np.random.default_rng(55)
    x_np = rng.standard_normal((2, 9, cfg.hidden_size)).astype(np.float32)
    x_pt = torch.tensor(x_np, dtype=torch.float32)
    x_jax = jnp.asarray(x_np)
    pos_pt = torch.arange(9, dtype=torch.long).unsqueeze(0).expand(2, -1)
    pos_jax = jnp.broadcast_to(jnp.arange(9, dtype=jnp.int32)[None, :], (2, 9))

    # Slice stacked single-layer M3 decoder block for direct module-by-module comparison.
    gdef, p_st, np_st = nnx.split(m3_model.layers, nnx.Param, ...)
    m3_layer = nnx.merge(
        gdef,
        modeling_granitemoe._slice_stacked_state(p_st, 0),  # pylint: disable=protected-access
        modeling_granitemoe._slice_stacked_state(np_st, 0),  # pylint: disable=protected-access
    )

    with torch.no_grad(), jax.sharding.set_mesh(mesh):
      # 1. RMSNorm
      pt_norm = hf_layer.input_layernorm(x_pt).numpy()
      jax_norm = np.asarray(m3_layer.input_layernorm(x_jax))
      self.assertLessEqual(_rel_l2_error(jax_norm, pt_norm), 1e-6)

      # 2. GQA Attention (with RoPE + attention_multiplier)
      pos_emb = hf_model.model.rotary_emb(x_pt, pos_pt)
      causal_4d = torch.triu(torch.full((1, 1, 9, 9), torch.finfo(torch.float32).min), diagonal=1)
      pt_attn, _ = hf_layer.self_attn(x_pt, position_embeddings=pos_emb, attention_mask=causal_4d)
      jax_attn, _ = m3_layer.self_attn(x_jax, pos_jax)
      self.assertLessEqual(_rel_l2_error(np.asarray(jax_attn), pt_attn.numpy()), 1e-5)

      # 3. Sparse MoE (non-square H=64, I=48 -> 2*I=96 != H)
      pt_moe_res = hf_layer.block_sparse_moe(x_pt)
      pt_moe = pt_moe_res[0] if isinstance(pt_moe_res, tuple) else pt_moe_res
      jax_moe, _, _ = m3_layer.block_sparse_moe(x_jax)
      self.assertLessEqual(_rel_l2_error(np.asarray(jax_moe), pt_moe.numpy()), 1e-5)

      # 4. Full Decoder Layer (including residual_multiplier = 0.22 on both sublayers)
      pt_dec = hf_layer(x_pt, attention_mask=causal_4d, position_ids=pos_pt, position_embeddings=pos_emb)
      pt_dec_h = pt_dec[0] if isinstance(pt_dec, tuple) else pt_dec
      jax_dec_h, _, _, _ = m3_layer(x_jax, pos_jax)
      self.assertLessEqual(_rel_l2_error(np.asarray(jax_dec_h), pt_dec_h.numpy()), 1e-5)

  def _run_e2e_logits_loss_aux_loss_and_backward_grad_parity(
      self,
      *,
      tie_values: tuple[bool, ...] = (True, False),
      num_hidden_layers: int = 2,
  ) -> None:
    """Runs E2E forward logits, masked/unmasked loss, Switch aux loss, and backward gradient parity."""
    for tie in tie_values:
      cfg = _make_mini_config(
          tie_word_embeddings=tie,
          num_hidden_layers=num_hidden_layers,
          router_aux_loss_coef=0.05,
      )
      hf_model, m3_model, mesh = self._build_paired_models(cfg, seed=202 if tie else 303)
      hf_model.train(False)

      tokens_np = np.array(
          [
              [5, 19, 42, 7, 88, 13, 64, 31, 0, 0],
              [12, 77, 3, 200, 14, 9, 51, 6, 44, 0],
          ],
          dtype=np.int64,
      )
      attn_mask_np = np.array(
          [
              [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
              [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
          ],
          dtype=np.int64,
      )

      # Capture HF router_logits via forward hooks across both legacy (<=5.12.1) and v5.22+ router return tuples.
      num_experts = cfg.num_local_experts
      captured_router_logits: list[Any] = []
      hooks = []
      for layer in hf_model.model.layers:
        hooks.append(
            layer.block_sparse_moe.router.register_forward_hook(
                lambda _mod, _inp, out, buf=captured_router_logits, ne=num_experts: buf.append(
                    _extract_hf_router_logits(out, ne)
                )
            )
        )

      try:
        with torch.enable_grad():
          hf_model.zero_grad(set_to_none=True)
          tokens_pt = torch.tensor(tokens_np, dtype=torch.long)
          mask_pt = torch.tensor(attn_mask_np, dtype=torch.long)
          labels_pt = tokens_pt.clone()
          labels_pt[mask_pt == 0] = -100

          hf_out = hf_model(input_ids=tokens_pt, attention_mask=mask_pt, labels=labels_pt)
          hf_logits = hf_out.logits.detach().numpy()
          hf_ce_loss = float(hf_out.loss.detach().item())
          hf_lb_loss_t = hf_granitemoe_mod.load_balancing_loss_func(
              tuple(captured_router_logits),
              cfg.num_local_experts,
              cfg.num_experts_per_tok,
              attention_mask=mask_pt,
          )
          hf_total_loss = hf_out.loss + cfg.router_aux_loss_coef * hf_lb_loss_t
          hf_total_loss.backward()
      finally:
        for h in hooks:
          h.remove()

      tokens_jax = jnp.asarray(tokens_np, dtype=jnp.int32)
      mask_jax = jnp.asarray(attn_mask_np, dtype=jnp.int32)

      with jax.sharding.set_mesh(mesh):
        m3_out = m3_model(tokens_jax, attention_mask=mask_jax)
        m3_logits, m3_aux = m3_out.logits, m3_out.aux_metrics
        # Compare valid non-padding token logits:
        valid_bool = attn_mask_np.astype(bool)
        self.assertLessEqual(_rel_l2_error(np.asarray(m3_logits)[valid_bool], hf_logits[valid_bool]), 1e-5)

        # Compare Switch load-balancing loss (both masked and unmasked):
        np.testing.assert_allclose(
            float(m3_aux["moe_lb_loss"]),
            float(hf_lb_loss_t.detach().item()),
            rtol=1e-5,
            atol=1e-5,
        )

        # Compare pre-shifted CE + aux total loss and backward parameter gradients on full unpadded batch:
        hf_model.zero_grad(set_to_none=True)
        captured_unpadded: list[Any] = []
        hooks2 = [
            layer.block_sparse_moe.router.register_forward_hook(
                lambda _m, _i, o, buf=captured_unpadded, ne=num_experts: buf.append(_extract_hf_router_logits(o, ne))
            )
            for layer in hf_model.model.layers
        ]
        try:
          with torch.enable_grad():
            out2 = hf_model(input_ids=tokens_pt, labels=tokens_pt)
            lb2 = hf_granitemoe_mod.load_balancing_loss_func(
                tuple(captured_unpadded), cfg.num_local_experts, cfg.num_experts_per_tok, attention_mask=None
            )
            tot_pt = out2.loss + cfg.router_aux_loss_coef * lb2
            tot_pt.backward()
        finally:
          for h in hooks2:
            h.remove()

        def _m3_full_seq_loss(
            mod: modeling_granitemoe.GraniteMoeModel,
            toks_in: jax.Array = tokens_jax,
            aux_coef: float = cfg.router_aux_loss_coef,
        ) -> jax.Array:
          out_full = mod(toks_in)
          logits_full, aux_full = out_full.logits, out_full.aux_metrics
          ce, _, _ = modeling_granitemoe.compute_granitemoe_cross_entropy_loss(logits_full[:, :-1, :], toks_in[:, 1:])
          return ce + jnp.float32(aux_coef) * aux_full["moe_lb_loss"]

        m3_tot, m3_grads = nnx.value_and_grad(_m3_full_seq_loss)(m3_model)

      np.testing.assert_allclose(float(m3_tot), float(tot_pt.detach().item()), rtol=1e-5, atol=1e-5)
      # Pre-shifted compute_granitemoe_cross_entropy_loss on masked batch matches hf_ce_loss:
      m3_ce_masked, _, _ = modeling_granitemoe.compute_granitemoe_cross_entropy_loss(
          m3_logits[:, :-1, :], tokens_jax[:, 1:], mask_jax[:, 1:]
      )
      np.testing.assert_allclose(float(m3_ce_masked), hf_ce_loss, rtol=1e-5, atol=1e-5)

      # Verify E2E backward gradient parity across embedding, attention, router, experts, and final norm!
      m3_grad_hf_layout = checkpoint_mappings_granitemoe.m3_pure_dict_to_hf_weights(
          nnx.to_pure_dict(m3_grads), cfg, naming="hub"
      )
      hf_grad_dict = checkpoint_mappings_granitemoe.normalize_granitemoe_hf_keys(
          {name: p.grad.detach().numpy() for name, p in hf_model.named_parameters() if p.grad is not None}
      )
      for key, pt_g in hf_grad_dict.items():
        if tie and key == "lm_head.weight":
          continue
        self.assertIn(key, m3_grad_hf_layout)
        self.assertLessEqual(
            _rel_l2_error(m3_grad_hf_layout[key], pt_g),
            1e-5,
            msg=f"[tie={tie}] Backward grad mismatch at {key}",
        )

  def test_e2e_logits_loss_aux_loss_and_backward_grad_parity(self):
    self._run_e2e_logits_loss_aux_loss_and_backward_grad_parity()

  def test_e2e_backward_parity_when_global_torch_grad_disabled(self):
    # Regression guard for b/583197649: simulate a prior test module on the same `pytest-xdist`
    # worker leaving autograd disabled without poisoning subsequent tests.
    with torch.no_grad():
      self._run_e2e_logits_loss_aux_loss_and_backward_grad_parity(tie_values=(True,), num_hidden_layers=1)

  def test_perturb_spec_negative_controls_fire_on_all_6_targets(self):
    cfg = _make_mini_config()
    hf_model, base_model, mesh = self._build_paired_models(cfg, seed=404)
    tokens_np = np.random.default_rng(91).integers(0, cfg.vocab_size, size=(2, 8), dtype=np.int64)
    with torch.no_grad():
      ref_logits = hf_model(input_ids=torch.tensor(tokens_np, dtype=torch.long)).logits.numpy()

    tokens_jax = jnp.asarray(tokens_np, dtype=jnp.int32)

    def _assert_parity(mod: modeling_granitemoe.GraniteMoeModel) -> None:
      with jax.sharding.set_mesh(mesh):
        got_logits = mod(tokens_jax).logits
      err = _rel_l2_error(np.asarray(got_logits), ref_logits)
      if err > 1e-5:
        raise AssertionError(f"Parity failed as expected: rel_l2={err:.4e}")

    # Baseline unperturbed model MUST pass parity.
    _assert_parity(base_model)

    def _clone_with_cfg(**cfg_overrides: Any) -> modeling_granitemoe.GraniteMoeModel:
      new_cfg = granitemoe_config.GraniteMoeModelConfig.from_config(base_model.config, **cfg_overrides)
      cloned = modeling_granitemoe.create_granitemoe_model(
          new_cfg, mesh=mesh, rngs=nnx.Rngs(0), scan_layers=True, remat_policy="none", matmul_precision="highest"
      )
      nnx.update(cloned, nnx.clone(nnx.state(base_model)))
      return cloned

    def _perturb_router(mod: modeling_granitemoe.GraniteMoeModel) -> modeling_granitemoe.GraniteMoeModel:
      cloned = _clone_with_cfg()
      del mod
      r_var = cloned.layers.block_sparse_moe.router.weight
      noise = jax.random.normal(jax.random.PRNGKey(501), r_var[...].shape, dtype=r_var[...].dtype)
      # Large enough router perturbation to flip top-k expert assignments / softmax weights.
      r_var[...] = _scale_into_rel_band(r_var[...], noise, target_rel_norm=1.5e-2)
      return cloned

    def _perturb_expert_gate_up(mod: modeling_granitemoe.GraniteMoeModel) -> modeling_granitemoe.GraniteMoeModel:
      cloned = _clone_with_cfg()
      del mod
      gu_var = cloned.layers.block_sparse_moe.experts.gate_up_proj
      noise = jax.random.normal(jax.random.PRNGKey(502), gu_var[...].shape, dtype=gu_var[...].dtype)
      gu_var[...] = _scale_into_rel_band(gu_var[...], noise, target_rel_norm=1.5e-2)
      return cloned

    perturb_specs = [
        PerturbSpec("embedding_multiplier", lambda _m: _clone_with_cfg(embedding_multiplier=1.0)),
        PerturbSpec(
            "attention_multiplier", lambda _m: _clone_with_cfg(attention_multiplier=1.0 / math.sqrt(cfg.head_dim))
        ),
        PerturbSpec("residual_multiplier", lambda _m: _clone_with_cfg(residual_multiplier=1.0)),
        PerturbSpec("logits_scaling", lambda _m: _clone_with_cfg(logits_scaling=1.0)),
        PerturbSpec("router.weight", _perturb_router),
        PerturbSpec("experts.gate_up_proj", _perturb_expert_gate_up),
    ]

    for spec in perturb_specs:
      perturbed_model = spec.apply(copy.copy(base_model))
      with self.assertRaises(AssertionError, msg=f"PerturbSpec {spec.name!r} failed to trip parity assertion!"):
        _assert_parity(perturbed_model)

  def test_committed_golden_matches_live_hf_pytorch(self):
    with open(_GOLDEN_JSON_PATH, "r", encoding="utf-8") as f:
      payload = json.load(f)
    cfg_raw = payload["config"]
    tokens_pt = torch.tensor(payload["tokens"], dtype=torch.long)
    mask_pt = torch.tensor(payload["attention_mask"], dtype=torch.long)
    labels_pt = tokens_pt.clone()
    labels_pt[mask_pt == 0] = -100
    valid_bool = np.asarray(payload["attention_mask"], dtype=bool)

    for label in ("tied", "untied"):
      case = payload["cases"][label]
      tie = bool(case["tie_word_embeddings"])
      m3_cfg = granitemoe_config.GraniteMoeModelConfig(
          tie_word_embeddings=tie, compute_dtype="float32", param_dtype="float32", **cfg_raw
      )
      hf_model = hf_granitemoe_mod.GraniteMoeForCausalLM(self._make_hf_config(m3_cfg)).to(torch.float32).eval()
      np_sd = _build_deterministic_hf_weights(cfg_raw, tie=tie, seed=int(case["seed"]))
      with torch.no_grad():
        for name, param in hf_model.named_parameters():
          if tie and name == "lm_head.weight":
            continue
          hub_name = next(iter(checkpoint_mappings_granitemoe.normalize_granitemoe_hf_keys({name: None})))
          param.copy_(torch.from_numpy(np_sd[hub_name]))
        masked_out = hf_model(input_ids=tokens_pt, attention_mask=mask_pt, labels=labels_pt)
        unpadded_out = hf_model(input_ids=tokens_pt, labels=tokens_pt)

      self.assertLessEqual(
          _rel_l2_error(
              masked_out.logits.numpy()[valid_bool], np.asarray(case["masked_logits"], dtype=np.float32)[valid_bool]
          ),
          1e-6,
      )
      self.assertLessEqual(
          _rel_l2_error(unpadded_out.logits.numpy(), np.asarray(case["unpadded_logits"], dtype=np.float32)),
          1e-6,
      )
      np.testing.assert_allclose(float(masked_out.loss.item()), float(case["masked_ce_loss"]), rtol=1e-6, atol=1e-6)


@pytest.mark.cpu_only
class GraniteMoeCausalLMContractTest(absltest.TestCase):
  """Verifies `GraniteMoeModel` conforms to `m3.core.interfaces.CausalLM`."""

  def test_causal_lm_contract_and_tied_vocab_tiling_head_grads(self):
    mesh = m3_sharding.create_mesh(devices=_get_devices(1))
    cfg = m3_test_utils.tiny_model_config(
        "granite-3.0-1b-a400m",
        compute_dtype="float32",
        param_dtype="float32",
        router_aux_loss_coef=0.01,
    )
    moe = MoEConfig(kernel="ragged_dot") if cfg.uses_moe_executor() else None
    model = m3_models.create_model(cfg, mesh, moe=moe, rngs=nnx.Rngs(0))
    vocab_size = int(cfg.vocab_size)
    self.assertIsInstance(model, CausalLM)

    batch_size, seq_len = 2, 8
    inputs = jax.random.randint(jax.random.key(0), (batch_size, seq_len), 1, vocab_size, dtype=jnp.int32)
    targets = jnp.roll(inputs, shift=-1, axis=-1)
    positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch_size, seq_len))
    segment_ids = jnp.ones((batch_size, seq_len), dtype=jnp.int32)
    weights = jnp.ones((batch_size, seq_len), dtype=jnp.float32)

    @nnx.jit
    def _run_full(m: CausalLM) -> CausalLMOutput:
      return m(inputs, positions, segment_ids, targets=targets, weights=weights, return_logits=True, deterministic=True)

    @nnx.jit
    def _run_hidden(m: CausalLM) -> tuple[CausalLMOutput, jax.Array, jax.Array, jax.Array]:
      out = m(inputs, positions, segment_ids, targets=targets, weights=weights, return_logits=False, deterministic=True)
      assert out.hidden_states is not None
      head_3d = m.apply_output_head(out.hidden_states)
      flat_h = out.hidden_states.reshape(-1, out.hidden_states.shape[-1])
      head_2d = m.apply_output_head(flat_h).reshape(batch_size, seq_len, vocab_size)
      head_1d = m.apply_output_head(out.hidden_states[0, 0])
      return out, head_3d, head_2d, head_1d

    with jax.set_mesh(mesh):
      out_full = _run_full(model)
      out_hidden, head_3d, head_2d, head_1d = _run_hidden(model)

    self.assertIsInstance(out_full, CausalLMOutput)
    self.assertIsInstance(out_hidden, CausalLMOutput)
    assert out_full.logits is not None
    self.assertIsNone(out_hidden.logits)
    self.assertIsNotNone(out_hidden.hidden_states)
    self.assertEqual(out_full.logits.shape, (batch_size, seq_len, vocab_size))
    self.assertTrue(bool(jnp.all(jnp.isfinite(out_full.logits))))
    np.testing.assert_allclose(np.asarray(head_3d), np.asarray(out_full.logits), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(head_2d), np.asarray(out_full.logits), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(head_1d), np.asarray(out_full.logits[0, 0]), rtol=1e-5, atol=1e-5)
    with self.assertRaisesRegex(ValueError, "1D, 2D, or 3D"):
      model.apply_output_head(jnp.zeros((1, 1, 1, cfg.hidden_size), dtype=jnp.float32))

    assert out_full.aux_loss is not None
    self.assertTrue(bool(jnp.isfinite(out_full.aux_loss)))
    self.assertIn("moe_lb_loss", out_full.aux_metrics)
    self.assertGreater(float(out_full.aux_loss), 0.0)
    np.testing.assert_allclose(
        float(out_full.aux_loss),
        float(cfg.router_aux_loss_coef) * float(out_full.aux_metrics["moe_lb_loss"]),
        rtol=1e-6,
        atol=1e-6,
    )

    params = nnx.state(model, nnx.Param)
    mask = model.trainable_mask(params)
    self.assertEqual(jax.tree.structure(mask), jax.tree.structure(params))
    mask_leaves = jax.tree.leaves(mask)
    self.assertTrue(all(isinstance(v, bool) for v in mask_leaves))
    self.assertTrue(all(mask_leaves))

    # Real tied-embedding GraniteMoE (`embed_tokens`) gets exact non-zero head grads under vocab tiling.
    with jax.set_mesh(mesh):
      model.mesh = mesh
      tiling_cfg = m3_test_utils.tiny_config("qwen3-0.6b", vocab_size=vocab_size, num_vocab_tiling=2)
      r_inputs = jax.random.randint(jax.random.key(3), (1, seq_len), 1, vocab_size, dtype=jnp.int32)
      r_targets = jnp.roll(r_inputs, shift=-1, axis=-1)
      r_pos = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (1, seq_len))
      r_seg = jnp.array([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=jnp.int32)
      r_data = {"targets": r_targets, "targets_segmentation": r_seg}
      r_gd, r_params, r_rest = nnx.split(model, nnx.Param, ...)

      def _untiled_ce(p):
        m = nnx.merge(r_gd, p, r_rest)
        logits = m(r_inputs, r_pos, r_seg, return_logits=True).logits
        assert logits is not None
        ce = optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), r_targets)
        return jnp.sum(ce * (r_seg != 0).astype(jnp.float32))

      def _tiled_ce(p):
        m = nnx.merge(r_gd, p, r_rest)
        hidden = m(r_inputs, r_pos, r_seg, return_logits=False).hidden_states
        total_loss, _ = vocab_tiling_nnx_loss(m, hidden, r_data, tiling_cfg, is_train=True)
        return total_loss

      val_u, grad_u = jax.jit(jax.value_and_grad(_untiled_ce))(r_params)
      val_t, grad_t = jax.jit(jax.value_and_grad(_tiled_ce))(r_params)
      np.testing.assert_allclose(float(val_t), float(val_u), rtol=1e-4, atol=1e-4)
      head_u = nnx.to_pure_dict(grad_u)["embed_tokens"]["embedding"]
      head_t = nnx.to_pure_dict(grad_t)["embed_tokens"]["embedding"]
      self.assertGreater(float(jnp.max(jnp.abs(head_t))), 0.0)
      np.testing.assert_allclose(np.asarray(head_t), np.asarray(head_u), rtol=1e-4, atol=1e-4)

  def test_attention_dropout_via_m3_setup_loss_fn(self):
    """Verifies `m3.train.setup.loss_fn` draws fresh per-step dropout keys when `attention_dropout > 0`."""
    mesh = m3_sharding.create_mesh(devices=_get_devices(1))
    cfg = m3_test_utils.tiny_model_config(
        "granite-3.0-1b-a400m",
        compute_dtype="float32",
        param_dtype="float32",
        attention_dropout=0.25,
        router_aux_loss_coef=0.01,
    )
    moe = MoEConfig(kernel="ragged_dot") if cfg.uses_moe_executor() else None
    model = m3_models.create_model(cfg, mesh, moe=moe, rngs=nnx.Rngs(params=0))
    batch_size, seq_len = 2, 8
    inputs = jax.random.randint(jax.random.key(5), (batch_size, seq_len), 1, int(cfg.vocab_size), dtype=jnp.int32)
    targets = jnp.roll(inputs, shift=-1, axis=-1)
    positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch_size, seq_len))
    batch = {"inputs": inputs, "targets": targets, "positions": positions}

    step_fn = nnx.jit(nnx.value_and_grad(m3_setup.loss_fn))
    det_fn = nnx.jit(lambda m: m(inputs, positions, deterministic=True).logits)
    with jax.set_mesh(mesh):
      det_logits = det_fn(model)
      loss_0, grads_0 = step_fn(model, batch)
      loss_1, grads_1 = step_fn(model, batch)
      stoch_logits = nnx.jit(lambda m: m(inputs, positions, deterministic=False).logits)(model)

    self.assertTrue(bool(jnp.isfinite(loss_0)))
    self.assertTrue(bool(jnp.isfinite(loss_1)))
    self.assertNotAlmostEqual(float(loss_0), float(loss_1), places=5)
    self.assertGreater(float(jnp.max(jnp.abs(stoch_logits - det_logits))), 1e-4)
    self.assertGreater(float(jnp.linalg.norm(grads_0.layers.block_sparse_moe.router.weight[...])), 0.0)
    self.assertGreater(float(jnp.linalg.norm(grads_1.layers.block_sparse_moe.router.weight[...])), 0.0)


if __name__ == "__main__":
  absltest.main()
