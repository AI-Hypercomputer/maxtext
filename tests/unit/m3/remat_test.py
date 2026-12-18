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

"""Unit and numerical parity tests for `maxtext.m3.infra.remat` and savepoints."""

import ast
from collections.abc import Sequence
import dataclasses
import importlib.util
import os
import types as pytypes
from typing import Any
from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
from jax import checkpoint_policies as cp
import jax.extend as jex
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np
import pytest

from flax.core.spmd import logical_axis_rules as axis_rules
from maxtext.common.common_types import MODEL_MODE_PREFILL, MODEL_MODE_TRAIN
from maxtext.configs import pyconfig, types
from maxtext.trainers.pre_train import train, train_compile
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding as maxtext_sharding
from maxtext.m3 import models as m3_models
from maxtext.m3.core import moe as m3_moe
from maxtext.m3.core import remat as m3_core_remat
from maxtext.m3.core.sharding import DefaultSharding, create_mesh
from maxtext.m3.infra import remat as m3_remat
from maxtext.m3.infra import scan as m3_scan
from maxtext.m3.models.glm5_3_flash import glm5_config
from maxtext.m3.models.glm5_3_flash import modeling_glm5_3_flash
from maxtext.m3.models.granitemoe import modeling_granitemoe
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next
from maxtext.utils import globals as maxtext_globals  # pylint: disable=no-name-in-module
from maxtext.utils import model_creation_utils
from tests.utils import glm5_test_utils
from tests.utils.test_helpers import get_test_config_path


@dataclasses.dataclass
class _PolicyStub:
  """Minimal config stub carrying rematerialization fields for unit tests."""

  remat_policy: Any = "none"
  tensors_on_device: Sequence[str] = ()
  tensors_to_offload: Sequence[str] = ()
  scan_layers: bool = True
  param_scan_axis: int = 0
  max_target_length: int = 0
  global_batch_size_to_train_on: int = 0


def _iter_all_eqns(jaxpr: jex.core.Jaxpr):
  """Yields `(depth, eqn)` recursively across nested jaxprs."""
  for eqn in jaxpr.eqns:
    yield 0, eqn
    for val in eqn.params.values():
      for sub in m3_remat._jaxprs_in(val):  # pylint: disable=protected-access
        for sub_depth, sub_eqn in _iter_all_eqns(sub):
          yield sub_depth + 1, sub_eqn


def _count_primitives(jaxpr: jex.core.Jaxpr, names: set[str]) -> int:
  return sum(1 for _, eqn in _iter_all_eqns(jaxpr) if eqn.primitive.name in names)


def _param_signature(model: nnx.Module) -> list[tuple[tuple[Any, ...], tuple[int, ...], Any]]:
  flat = nnx.to_flat_state(nnx.state(model, nnx.Param))
  return [(tuple(path), tuple(var.shape), var.dtype) for path, var in flat]


def _assert_grad_trees_close(grads_a: Any, grads_b: Any, *, atol: float = 1e-5, rtol: float = 1e-5) -> None:
  flat_a = dict(nnx.to_flat_state(grads_a))
  flat_b = dict(nnx.to_flat_state(grads_b))
  assert set(flat_a.keys()) == set(flat_b.keys()), f"Mismatched grad paths: {set(flat_a) ^ set(flat_b)}"
  for path, ga in flat_a.items():
    gb = flat_b[path]
    np.testing.assert_allclose(
        np.asarray(ga[...]),
        np.asarray(gb[...]),
        atol=atol,
        rtol=rtol,
        err_msg=f"Gradient mismatch at {path}",
    )


def _qwen3_mini_config(output_dir: str, **overrides: Any):
  """Builds a fast 2-layer float32 Qwen3-0.6B config for CPU remat tests."""
  args: dict[str, Any] = {
      "model_name": "qwen3-0.6b",
      "use_m3_model": "true",
      "override_model_config": "true",
      "scan_layers": "false",
      "remat_policy": "none",
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "float32_logits": "true",
      "attention": "dot_product",
      "base_num_decoder_layers": "2",
      "base_emb_dim": "64",
      "base_mlp_dim": "128",
      "base_num_query_heads": "4",
      "base_num_kv_heads": "2",
      "head_dim": "16",
      "vocab_size": "256",
      "per_device_batch_size": "1",
      "max_target_length": "16",
      "steps": "1",
      "enable_checkpointing": "false",
      "base_output_directory": output_dir,
      "run_name": "m3_remat_test",
  }
  args.update(overrides)
  cli = ["", get_test_config_path()]
  for k, v in args.items():
    if isinstance(v, (list, tuple)):
      cli.append(f"{k}={list(v)}")
    else:
      cli.append(f"{k}={v}")
  return pyconfig.initialize(cli)


def _qwen3_8_mini_config(*, scan_layers: bool = True, remat_policy: str = "none", **overrides: Any):
  """Builds a fast 4-layer float32 Qwen3.8-Flash-Next mini config for CPU tests."""
  kw: dict[str, Any] = {
      "model_name": "qwen3.8-flash-next-mini",
      "use_m3_model": True,
      "override_model_config": True,
      "skip_jax_distributed_system": True,
      "scan_layers": scan_layers,
      "remat_policy": remat_policy,
      "packing": False,
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "base_num_decoder_layers": 4,
      # Small seq/batch keeps the qwix calibration forward pass and the abstract `check_model_tags` trace cheap.
      "max_target_length": 32,
      "per_device_batch_size": 1,
      "run_name": "qwen3_8_remat_test",
  }
  kw.update(overrides)
  return pyconfig.initialize(
      [None, f"{maxtext_globals.MAXTEXT_CONFIGS_DIR}/base.yml"],
      **kw,
  )


def _make_glm5_mini_cfg(
    *,
    num_hidden_layers: int = 5,
    scan_layers: bool = True,
    remat_policy: str = "none",
    tensors_on_device: tuple[str, ...] = (),
) -> pytypes.SimpleNamespace:
  """Constructs a compact float32 GLM-5.3 pyconfig stub for CPU execution across tokamax versions."""
  base_cfg, _ = glm5_test_utils._make_cfg(  # pylint: disable=protected-access
      num_hidden_layers=max(num_hidden_layers, 3),
      dtype="float32",
      weight_dtype="float32",
  )
  overrides: dict[str, Any] = {
      "kda_implementation": "xla",
      # Two Sinkhorn iterations still run the unrolled normalization loop body while keeping the CPU graph small.
      "hc_sinkhorn_iters": 2,
  }
  if num_hidden_layers < 3:
    overrides["num_hidden_layers"] = num_hidden_layers
    overrides["first_k_dense_replace"] = min(base_cfg.first_k_dense_replace, num_hidden_layers)
  if importlib.util.find_spec("tokamax._src.ops.kda") is None:
    overrides.update(
        num_hidden_layers=2,
        first_k_dense_replace=1,
        layer_types=("full_attention", "full_attention"),
        indexer_types=("full", "full"),
    )
  model_cfg = glm5_config.Glm5ModelConfig.from_config(base_cfg, **overrides)
  cfg_dict = dict(model_cfg.to_pyconfig_dict() or {})
  cfg_dict.update(model_cfg.model_dump())
  cfg_dict.update(
      model_name="glm5.3-flash",
      dtype="float32",
      weight_dtype="float32",
      scan_layers=scan_layers,
      remat_policy=remat_policy,
      use_m3_model=True,
      param_scan_axis=0,
      tensors_on_device=list(tensors_on_device),
      tensors_to_offload=[],
      quantization="",
      capacity_factor=-1.0,
      ragged_buffer_factor=-1.0,
      moe_dropless_buffer_factor=-1.0,
      use_ragged_sort=False,
  )
  return pytypes.SimpleNamespace(**cfg_dict)


# Qwen3.8 mini settings for virtual `tpu7x-8` AOT host-offload tests (`fsdp=2 x expert=4`). 512 tokens per device keep
# activations well above the sharded weights and optimizer state.
_Q38_TPU7X_COMMON = (
    "model_name=qwen3.8-flash-next-mini",
    "override_model_config=true",
    "max_target_length=512",
    "per_device_batch_size=1",
    "ici_fsdp_parallelism=2",
    "ici_expert_parallelism=4",
)

# The same Qwen3.8 settings compiled for the local CPU devices. Remat and CSE decisions are made before backend code
# generation, so the compiled train step's temp memory shows the remat savings without a virtual TPU compile.
_Q38_CPU_MEMORY_COMMON = (
    "model_name=qwen3.8-flash-next-mini",
    "max_target_length=512",
    "per_device_batch_size=1",
    "ici_fsdp_parallelism=-1",
    "ici_expert_parallelism=1",
    "mtp_num_layers=0",
    "num_experts=4",
)


class _ToyLayerA(nnx.Module):
  """Single-projection toy block for heterogeneous `nnx.Sequential` tests."""

  def __init__(self, dim: int, *, rngs: nnx.Rngs):
    self.proj = nnx.Linear(dim, dim, use_bias=False, rngs=rngs)

  def __call__(self, x: jax.Array, scale: float = 1.0) -> jax.Array:
    return jnp.tanh(self.proj(x)) * scale


class _ToyLayerB(nnx.Module):
  """Two-projection toy block for heterogeneous `nnx.Sequential` tests."""

  def __init__(self, dim: int, *, rngs: nnx.Rngs):
    self.w1 = nnx.Linear(dim, dim, use_bias=False, rngs=rngs)
    self.w2 = nnx.Linear(dim, dim, use_bias=False, rngs=rngs)

  def __call__(self, x: jax.Array, mask: jax.Array | None = None) -> jax.Array:
    y = self.w2(jax.nn.silu(self.w1(x)))
    return y if mask is None else y * mask


class _ToyHeterogeneousModel(nnx.Module):
  """Heterogeneous `[LayerA, LayerB, LayerB]` container testing scan/remat order."""

  def __init__(self, dim: int, *, rngs: nnx.Rngs):
    self.blocks = nnx.Sequential(
        _ToyLayerA(dim, rngs=rngs),
        _ToyLayerB(dim, rngs=rngs),
        _ToyLayerB(dim, rngs=rngs),
    )

  def __call__(self, x: jax.Array, mask: jax.Array | None = None) -> jax.Array:
    return self.blocks(x, scale=1.0, mask=mask)


class _ToyStatefulLayer(nnx.Module):
  """Toy module updating a non-`Param` `BatchStat` counter inside `RematSequential`."""

  def __init__(self, dim: int, *, rngs: nnx.Rngs):
    self.proj = nnx.Linear(dim, dim, use_bias=False, rngs=rngs)
    self.steps = nnx.BatchStat(jnp.zeros((), dtype=jnp.int32))

  def __call__(self, x: jax.Array) -> jax.Array:
    self.steps[...] = self.steps[...] + 1
    return self.proj(x)


class RematPolicyAndContainerTest(parameterized.TestCase):
  """Tests policy resolution, PR #6111/#5878 API compatibility, and path-transparency."""

  def setUp(self):
    super().setUp()
    self.output_dir = self.create_tempdir().full_path

  def test_remat_policies_cover_pr6111_and_standard_names(self):
    expected = {
        "none",
        "full",
        "minimal",
        "minimal_with_context",
        "minimal_flash",
        "minimal_with_quantization",
        "minimal_with_context_and_quantization",
        "save_dot_with_context_except_mlp",
        "save_qkv_proj",
        "save_dot_except_mlp",
        "save_dot_except_mlpwi",
        "save_out_proj",
        "qkv_proj_offloaded",
        "minimal_offloaded",
        "matmul_without_batch",
        "offload_matmul_without_batch",
        "custom",
        "hidden_state_with_offload",
    }
    self.assertEqual(set(m3_remat.REMAT_POLICIES), expected)
    self.assertTrue({e.value for e in types.RematPolicy}.issubset(set(m3_remat.REMAT_POLICIES)))
    self.assertIsNone(m3_remat.remat_policy(None))
    self.assertIsNone(m3_remat.remat_policy("none"))
    self.assertIsNone(m3_remat.remat_policy("NONE"))
    for name in expected - {"none"}:
      pol = m3_remat.remat_policy(name.upper(), names_which_can_be_saved=["out_proj"])
      self.assertTrue(callable(pol), f"Expected callable for {name}")

    with self.assertRaises(ValueError):
      m3_remat.remat_policy("invalid_policy_name")
    with self.assertRaises(ValueError):
      m3_remat.remat_policy(123)  # type: ignore[arg-type]

  def test_policy_callable_and_resolve_policy_invariants(self):
    self.assertIsNone(m3_remat.policy_callable(None))
    self.assertIs(m3_remat.policy_callable(m3_remat.Remat(policy=None)), cp.nothing_saveable)
    self.assertIs(m3_remat.policy_callable(cp.everything_saveable), cp.everything_saveable)
    with self.assertRaises(TypeError):
      m3_remat.policy_callable("not_a_remat_or_callable")  # type: ignore[arg-type]

    for empty in (None, "", "none", "None"):
      self.assertIsNone(m3_remat.resolve_policy(_PolicyStub(remat_policy=empty)))
    with self.assertRaises(ValueError):
      m3_remat.resolve_policy(_PolicyStub(remat_policy=True))

    remat_min = m3_remat.resolve_policy(_PolicyStub(remat_policy="minimal"))
    remat_ctx = m3_remat.resolve_policy(_PolicyStub(remat_policy="minimal_with_context"))
    remat_flash = m3_remat.resolve_policy(_PolicyStub(remat_policy="minimal_flash"))
    assert remat_min is not None and remat_ctx is not None and remat_flash is not None
    assert remat_min.names is not None and remat_ctx.names is not None and remat_flash.names is not None
    self.assertNotIn("context", remat_min.names)
    self.assertIn("context", remat_ctx.names)
    self.assertEqual(remat_flash.names, remat_ctx.names)

    remat_qkv_off = m3_remat.resolve_policy(_PolicyStub(remat_policy="qkv_proj_offloaded"))
    assert remat_qkv_off is not None and remat_qkv_off.names is not None
    self.assertEqual(remat_qkv_off.names, ("query_proj", "value_proj", "key_proj", "kv_proj"))
    self.assertNotIn("qkv_proj", remat_qkv_off.names)

    remat_custom = m3_remat.resolve_policy(
        _PolicyStub(
            remat_policy="custom",
            tensors_on_device=("moe_routed_output",),
            tensors_to_offload=("context",),
        )
    )
    assert remat_custom is not None
    self.assertEqual(remat_custom.names, ("moe_routed_output", "context"))

    # Verify native `m3` `TrainerConfig` field names (`names_which_can_be_saved` / `names_which_can_be_offloaded`).
    trainer_stub = dataclasses.make_dataclass(
        "TrainerStub",
        ["remat_policy", "names_which_can_be_saved", "names_which_can_be_offloaded"],
    )(
        remat_policy="custom",
        names_which_can_be_saved=["moe_routed_output"],
        names_which_can_be_offloaded=["context"],
    )
    remat_trainer = m3_remat.resolve_policy(trainer_stub)
    assert remat_trainer is not None
    self.assertEqual(remat_trainer.names, ("moe_routed_output", "context"))

    # Verify `pyconfig` per-tensor save/offload flags populate `tensors_on_device` and `tensors_to_offload`.
    cfg_flag = _qwen3_mini_config(self.output_dir, remat_policy="custom", moe_routed_output="device", context="offload")
    self.assertIn("moe_routed_output", cfg_flag.tensors_on_device)
    self.assertEqual(list(cfg_flag.tensors_to_offload), ["context"])

    # Verify `m3_remat` saves compact QSA bitmap/position tags across `full` and `custom` policies.
    from jax import ad_checkpoint  # pylint: disable=import-outside-toplevel
    from jax.extend import core as jex_core  # pylint: disable=import-outside-toplevel

    name_prim = jex_core.Primitive("name")
    for pol_obj in (
        m3_remat.remat_policy("full"),
        m3_remat.remat_policy("custom", names_which_can_be_saved=["out_proj"]),
        m3_remat.policy_callable(m3_remat.resolve_policy(_PolicyStub(remat_policy="full"))),
    ):
      assert pol_obj is not None
      self.assertEqual(pol_obj(name_prim, name="qsa_packed_mask"), ad_checkpoint.Saveable)
      self.assertEqual(pol_obj(name_prim, name="qsa_local_pos"), ad_checkpoint.Saveable)
      self.assertNotEqual(pol_obj(name_prim, name="unrelated_act"), ad_checkpoint.Saveable)

  def test_remat_sequential_chaining_root_replacement_and_state_updates(self):
    rngs = nnx.Rngs(0)
    stateful = _ToyStatefulLayer(8, rngs=rngs)
    seq = nnx.Sequential(
        stateful,
        lambda h: (h, jnp.ones_like(h)),
        lambda a, b: {"x": a + b},
        lambda x: x * 2.0,
    )
    remat_seq = m3_remat.apply_remat(seq, m3_remat.Remat(policy=cp.nothing_saveable))
    self.assertIsInstance(remat_seq, m3_remat.RematSequential)
    self.assertLen(remat_seq, 4)
    x = jnp.ones((2, 8), dtype=jnp.float32)
    y = remat_seq(x)
    self.assertEqual(y.shape, (2, 8))
    self.assertEqual(int(stateful.steps[...]), 1)
    # Direct iteration yields underlying `nnx.Module` / callable items, while `call_layer` checkpoints.
    iter_items = list(remat_seq)
    self.assertIs(iter_items[0], stateful)
    self.assertIsInstance(iter_items[0], nnx.Module)
    self.assertTrue(hasattr(iter_items[0], "proj"))
    gd_seq, st_seq = nnx.split(remat_seq)
    self.assertIn("remat2[", str(jax.make_jaxpr(lambda s, z: nnx.merge(gd_seq, s).call_layer(0, z))(st_seq, x)))

    # Disabling remat falls back to `nnx.Sequential.__call__` and un-checkpointed `call_layer`.
    m3_remat.apply_remat(remat_seq, None)
    gd_off, st_off = nnx.split(remat_seq)
    self.assertNotIn("remat2[", str(jax.make_jaxpr(lambda s, z: nnx.merge(gd_off, s).call_layer(0, z))(st_off, x)))
    y2 = remat_seq(x)
    np.testing.assert_allclose(np.asarray(y), np.asarray(y2), atol=1e-6, rtol=1e-6)
    self.assertEqual(int(stateful.steps[...]), 2)

  def test_zero_m3_infra_imports_in_models_and_configs(self):
    """Enforces `m3/README.md` Rule 4: zero `m3.infra` imports in `m3/models/` or `m3/configs/`."""
    self.assertIs(m3_remat.REMAT_POLICIES, m3_core_remat.REMAT_POLICIES)
    self.assertIs(m3_remat.policy_callable, m3_core_remat.policy_callable)
    self.assertIs(m3_remat.scan_safe_policy, m3_core_remat.scan_safe_policy)
    self.assertIs(m3_remat.trip_count_one_scan_barrier, m3_core_remat.trip_count_one_scan_barrier)

    infra_pkg = m3_remat.__package__ or "maxtext.m3.infra"
    m3_pkg = infra_pkg.rsplit(".", 1)[0]
    infra_targets = ("maxtext.m3.infra", infra_pkg)
    infra_prefixes = ("maxtext.m3.infra.", f"{infra_pkg}.")
    m3_targets = ("maxtext.m3", m3_pkg)

    def _find_infra_imports(source: str, pkg: str) -> list[str]:
      hits: list[str] = []
      for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
          for alias in node.names:
            if alias.name in infra_targets or alias.name.startswith(infra_prefixes):
              hits.append(f"L{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
          mod = node.module or ""
          if node.level > 0:
            parts = pkg.split(".")
            base = ".".join(parts[: len(parts) - node.level + 1])
            resolved = f"{base}.{mod}".strip(".")
          else:
            resolved = mod
          if resolved in infra_targets or resolved.startswith(infra_prefixes):
            hits.append(f"L{node.lineno}: from {resolved} import ...")
          elif resolved in m3_targets and any(a.name == "infra" for a in node.names):
            hits.append(f"L{node.lineno}: from maxtext.m3 import infra")
      return hits

    # Negative control: detector catches both absolute and relative `m3.infra` imports.
    self.assertNotEmpty(
        _find_infra_imports("from maxtext.m3.infra import remat\n", "maxtext.m3.models.qwen3"),
    )
    self.assertNotEmpty(
        _find_infra_imports("from ...infra import remat\n", "maxtext.m3.models.qwen3"),
    )

    m3_dir = os.path.dirname(os.path.dirname(os.path.abspath(m3_core_remat.__file__)))
    violations: list[str] = []
    for sub in ("models", "configs"):
      sub_root = os.path.join(m3_dir, sub)
      for dirpath, _, filenames in os.walk(sub_root):
        for fname in sorted(filenames):
          if not fname.endswith(".py"):
            continue
          fpath = os.path.join(dirpath, fname)
          rel = os.path.relpath(fpath, m3_dir).replace(os.sep, "/")
          pkg_parts = ["maxtext", "m3"] + rel[:-3].split("/")[:-1]
          if fname == "__init__.py":
            pkg_parts = ["maxtext", "m3"] + [p for p in rel.split("/")[:-1] if p]
          with open(fpath, encoding="utf-8") as f:
            for hit in _find_infra_imports(f.read(), ".".join(pkg_parts)):
              violations.append(f"{rel}:{hit}")
    self.assertEmpty(violations, f"Forbidden m3.infra imports in models/configs: {violations}")

  def test_qwen3_vl_decoder_iterates_modules_and_checkpoints_via_call_layer(self):
    """Verifies `Qwen3VLDecoder` preserves `nnx.Module` iteration and checkpoints layers via `call_layer`."""
    mesh = create_mesh(devices=jax.devices()[:1])
    rep = NamedSharding(mesh, P())
    toks = jax.device_put(jnp.array([[2, 9, 15, 31, 4, 18, 22, 7]], dtype=jnp.int32), rep)
    pos = jax.device_put(jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32), (1, 8)), rep)
    common = {
        "model_name": "qwen3-vl-2b",
        "use_multimodal": "false",
        "scan_layers": "false",
        "max_target_length": "8",
        # `mrope_section` must sum to `head_dim // 2`; the preset's (24, 20, 20) is for `head_dim=128`.
        "mrope_section": "[3,3,2]",
    }
    with jax.set_mesh(mesh), nnx.use_eager_sharding(True), jax.default_matmul_precision("highest"):
      cfg_none = _qwen3_mini_config(self.output_dir, remat_policy="none", **common)
      cfg_full = _qwen3_mini_config(self.output_dir, remat_policy="full", **common)
      m_none = model_creation_utils.create_model(cfg_none, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      m_full = model_creation_utils.create_model(cfg_full, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(1))
      nnx.update(m_full, nnx.state(m_none))

      self.assertIsInstance(m_full.decoder.layers, m3_remat.RematSequential)
      iter_layers = list(m_full.decoder.layers)
      self.assertLen(iter_layers, 2)
      for lyr in iter_layers:
        self.assertIsInstance(lyr, nnx.Module)
        self.assertTrue(hasattr(lyr, "self_attention"))

      gd_none, st_none = nnx.split(m_none)
      gd_full, st_full = nnx.split(m_full)
      j_none = jax.make_jaxpr(lambda s, t, p: nnx.merge(gd_none, s)(t, p))(st_none, toks, pos).jaxpr
      j_full = jax.make_jaxpr(lambda s, t, p: nnx.merge(gd_full, s)(t, p))(st_full, toks, pos).jaxpr
      self.assertEqual(_count_primitives(j_none, {"remat2"}), 0)
      self.assertEqual(_count_primitives(j_full, {"remat2"}), 2)

      loss_none, grad_none = nnx.jit(nnx.value_and_grad(lambda m: jnp.mean(m(toks, pos) ** 2)))(m_none)
      loss_full, grad_full = nnx.jit(nnx.value_and_grad(lambda m: jnp.mean(m(toks, pos) ** 2)))(m_full)
      np.testing.assert_allclose(loss_full, loss_none, atol=1e-5, rtol=1e-5)
      _assert_grad_trees_close(grad_full, grad_none, atol=1e-5, rtol=1e-5)

  def test_heterogeneous_sequential_scan_and_remat_order_commutativity(self):
    m_remat_then_scan = _ToyHeterogeneousModel(16, rngs=nnx.Rngs(7))
    m_scan_then_remat = _ToyHeterogeneousModel(16, rngs=nnx.Rngs(7))
    remat = m3_remat.Remat(policy=cp.nothing_saveable)
    scan_cfg = _PolicyStub(scan_layers=True, param_scan_axis=0)

    m3_remat.apply_remat(m_remat_then_scan, remat)
    m3_scan.maybe_apply_scan(m_remat_then_scan, scan_cfg)

    m3_scan.maybe_apply_scan(m_scan_then_remat, scan_cfg)
    m3_remat.apply_remat(m_scan_then_remat, remat)

    self.assertIs(type(m_remat_then_scan.blocks), nnx.Sequential)
    self.assertIs(type(m_scan_then_remat.blocks), nnx.Sequential)
    self.assertEqual(_param_signature(m_remat_then_scan), _param_signature(m_scan_then_remat))
    for child_a, child_b in zip(m_remat_then_scan.blocks.layers, m_scan_then_remat.blocks.layers):
      self.assertIsInstance(child_a, m3_scan.ScannedLayers)
      self.assertIsInstance(child_b, m3_scan.ScannedLayers)
      self.assertEqual(child_a.remat, remat)
      self.assertEqual(child_b.remat, remat)

    x = jax.random.normal(jax.random.key(3), (2, 4, 16), dtype=jnp.float32)
    mask = jnp.ones((2, 4, 1), dtype=jnp.float32)
    loss_a, grad_a = nnx.value_and_grad(lambda m: jnp.mean(m(x, mask=mask) ** 2))(m_remat_then_scan)
    loss_b, grad_b = nnx.value_and_grad(lambda m: jnp.mean(m(x, mask=mask) ** 2))(m_scan_then_remat)
    np.testing.assert_allclose(loss_a, loss_b, atol=1e-6, rtol=1e-6)
    _assert_grad_trees_close(grad_a, grad_b, atol=1e-6, rtol=1e-6)

  @parameterized.parameters(False, True)
  def test_qwen3_param_paths_invariant_across_policies_and_transform_order(self, scan_layers: bool):
    mesh = create_mesh(devices=jax.devices()[:1])
    base_cfg = _qwen3_mini_config(self.output_dir, scan_layers=str(scan_layers).lower(), remat_policy="none")
    with jax.set_mesh(mesh), nnx.use_eager_sharding(True):
      base_model = model_creation_utils.create_model(base_cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      ref_sig = _param_signature(base_model)

      for policy in ("full", "minimal", "minimal_with_context", "custom"):
        cfg = _qwen3_mini_config(
            self.output_dir,
            scan_layers=str(scan_layers).lower(),
            remat_policy=policy,
            out_proj="device" if policy == "custom" else "remat",
        )
        m_post_scan = model_creation_utils.create_model(cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
        self.assertEqual(_param_signature(m_post_scan), ref_sig)

        # Reverse order: apply remat first, then scan.
        m_pre_scan = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
        m_pre_scan = m3_remat.maybe_apply_remat(m_pre_scan, cfg, model_mode=MODEL_MODE_TRAIN)
        m_pre_scan = m3_scan.maybe_apply_scan(m_pre_scan, cfg)
        self.assertEqual(_param_signature(m_pre_scan), ref_sig)

  def test_single_layer_scan_retains_while_loop_barrier_in_compiled_hlo(self):
    model = _ToyHeterogeneousModel(16, rngs=nnx.Rngs(11))
    # First segment `_ToyLayerA` has length 1 (`num_layers == 1`), second `_ToyLayerB` has length 2.
    m3_scan.maybe_apply_scan(model, _PolicyStub(scan_layers=True, param_scan_axis=0))
    m3_remat.apply_remat(model, m3_remat.Remat(policy=cp.nothing_saveable))
    self.assertEqual(model.blocks.layers[0].num_layers, 1)

    single_seg = model.blocks.layers[0]
    graphdef, state = nnx.split(single_seg)
    x = jnp.ones((2, 4, 16), dtype=jnp.float32)

    @jax.jit
    def grad_step(st, inp):
      def loss_fn(s):
        return jnp.sum(nnx.merge(graphdef, s)(inp) ** 2)

      return jax.grad(loss_fn)(st)

    hlo_text = grad_step.lower(state, x).compile().as_text()
    self.assertIn("while(", hlo_text)


class CheckTagsModeGateAndLoopSetupTest(parameterized.TestCase):
  """Tests `checkpoint_names`, fail-closed `check_tags`, non-train mode gating, and `loop.setup_model`."""

  def setUp(self):
    super().setUp()
    self.output_dir = self.create_tempdir().full_path

  @parameterized.parameters("dot_product", "autoselected")
  def test_qwen3_tags_emitted_on_xla_and_splash_attention_and_fail_closed_check_tags(self, attn_kernel: str):
    mesh = create_mesh(devices=jax.devices()[:1])
    cfg = _qwen3_mini_config(
        self.output_dir,
        scan_layers="true",
        remat_policy="minimal_with_context",
        attention=attn_kernel,
        max_target_length="128",
    )
    toks = jax.ShapeDtypeStruct((1, 128), jnp.int32)
    pos = jax.ShapeDtypeStruct((1, 128), jnp.int32)
    with jax.set_mesh(mesh), nnx.use_eager_sharding(True):
      model = model_creation_utils.create_model(cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      names = m3_remat.check_tags(model, cfg, toks, pos)
      self.assertTrue(
          {
              "decoder_layer_input",
              "query_proj",
              "key_proj",
              "value_proj",
              "context",
              "out_proj",
              "mlpwi_0",
              "mlpwi_1",
              "mlpwo",
          }.issubset(names),
          f"Missing expected Qwen3 savepoint tags for attention={attn_kernel}: {names}",
      )

      bad_cfg = _PolicyStub(
          remat_policy="custom",
          tensors_on_device=("nonexistent_savepoint_tag",),
          tensors_to_offload=(),
      )
      with self.assertRaisesRegex(ValueError, "nonexistent_savepoint_tag"):
        m3_remat.check_tags(model, bad_cfg, toks, pos)

      # Partial-typo custom list must still fail closed even when another tag matches.
      partial_typo_cfg = _PolicyStub(
          remat_policy="custom",
          tensors_on_device=("query_proj", "typo_savepoint_tag"),
          tensors_to_offload=(),
      )
      with self.assertRaisesRegex(ValueError, "typo_savepoint_tag"):
        m3_remat.check_tags(model, partial_typo_cfg, toks, pos)

      empty_custom = _PolicyStub(remat_policy="custom", tensors_on_device=(), tensors_to_offload=())
      with warnings.catch_warnings(record=True) as caught_empty:
        warnings.simplefilter("always")
        self.assertEqual(m3_remat.check_tags(model, empty_custom, toks, pos), frozenset())
      self.assertTrue(any("empty save and offload lists" in str(w.message) for w in caught_empty))

      trainer_custom = dataclasses.make_dataclass(
          "TrainerTagStub",
          ["remat_policy", "names_which_can_be_saved", "names_which_can_be_offloaded"],
      )(
          remat_policy="custom",
          names_which_can_be_saved=["out_proj"],
          names_which_can_be_offloaded=[],
      )
      found_trainer = m3_remat.check_tags(model, trainer_custom, toks, pos)
      self.assertIn("out_proj", found_trainer)

      if len(jax.devices()) < 4:
        self.skipTest("Requires >= 4 host devices")
      ctx_mesh = create_mesh(ici={"fsdp": 1, "context": 4}, devices=jax.devices()[:4])
      seen_batch: list[int] = []

      class _BatchProbeModel(nnx.Module):
        """Records synthetic batch size passed by `check_model_tags`."""

        def __call__(self, input_tokens: jax.Array, positions: jax.Array | None = None) -> jax.Array:
          seen_batch.append(int(input_tokens.shape[0]))
          return jax.ad_checkpoint.checkpoint_name(input_tokens.astype(jnp.float32), "out_proj")

      ctx_cfg = _PolicyStub(
          remat_policy="save_out_proj",
          max_target_length=64,
          global_batch_size_to_train_on=1,
      )
      with jax.set_mesh(ctx_mesh):
        found_ctx = m3_remat.check_model_tags(_BatchProbeModel(), ctx_cfg, mesh=ctx_mesh, sharding=DefaultSharding())
      self.assertIn("out_proj", found_ctx)
      self.assertEqual(seen_batch, [1])

  @parameterized.parameters("auto", "explicit")
  def test_loop_setup_model_wires_remat_and_check_tags_under_auto_and_explicit_meshes(self, shard_mode: str):
    from maxtext.m3.train import loop  # pylint: disable=import-outside-toplevel

    cfg = _qwen3_mini_config(
        self.output_dir,
        scan_layers="true",
        shard_mode=shard_mode,
        remat_policy="minimal_with_context",
        per_device_batch_size="1",
    )
    mesh = loop.mesh_from_config(cfg)
    sharding = DefaultSharding()
    with jax.set_mesh(mesh), nnx.use_eager_sharding(True):
      model, _ = loop.setup_model(cfg, mesh, sharding)
      self.assertIsNotNone(model.decoder.layers.remat)

      # Default `base.yml` custom settings (`decoder_layer_input='device'`) and legacy
      # `save_dot_with_context_except_mlp` succeed in both `loop.setup_model` and `create_model`.
      for ok_pol in ("custom", "save_dot_with_context_except_mlp", "minimal_flash"):
        ok_cfg = _qwen3_mini_config(
            self.output_dir,
            scan_layers="true",
            shard_mode=shard_mode,
            remat_policy=ok_pol,
            per_device_batch_size="1",
        )
        m_loop, _ = loop.setup_model(ok_cfg, mesh, sharding)
        m_mcu = model_creation_utils.create_model(ok_cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
        self.assertIsNotNone(m_loop.decoder.layers.remat)
        self.assertIsNotNone(m_mcu.decoder.layers.remat)

      # Both drivers fail closed when custom per-tensor flags request a tag absent on dense Qwen3.
      bad_cfg = _qwen3_mini_config(
          self.output_dir,
          scan_layers="true",
          shard_mode=shard_mode,
          remat_policy="custom",
          query_proj="device",
          moe_routed_output="device",
          per_device_batch_size="1",
      )
      with self.assertRaisesRegex(ValueError, "moe_routed_output"):
        loop.setup_model(bad_cfg, mesh, sharding)
      with self.assertRaisesRegex(ValueError, "moe_routed_output"):
        model_creation_utils.create_model(bad_cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))

  @parameterized.parameters(False, True)
  def test_non_train_mode_skips_remat_on_qwen3_and_qwen3_8(self, scan_layers: bool):
    mesh = create_mesh(devices=jax.devices()[:1])
    rep = NamedSharding(mesh, P())
    q3_cfg = _qwen3_mini_config(self.output_dir, scan_layers=str(scan_layers).lower(), remat_policy="full")
    toks = jax.device_put(jnp.ones((1, 16), dtype=jnp.int32), rep)
    pos = jax.device_put(jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32), (1, 16)), rep)
    with jax.set_mesh(mesh), nnx.use_eager_sharding(True):
      m_train = model_creation_utils.create_model(q3_cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      m_eval = model_creation_utils.create_model(q3_cfg, mesh, model_mode=MODEL_MODE_PREFILL, rngs=nnx.Rngs(0))

      gd_tr, st_tr = nnx.split(m_train)
      gd_ev, st_ev = nnx.split(m_eval)
      j_tr = jax.make_jaxpr(lambda s, t, p: nnx.merge(gd_tr, s)(t, p))(st_tr, toks, pos).jaxpr
      j_ev = jax.make_jaxpr(lambda s, t, p: nnx.merge(gd_ev, s)(t, p))(st_ev, toks, pos).jaxpr
      self.assertGreater(_count_primitives(j_tr, {"remat2"}), 0)
      self.assertEqual(_count_primitives(j_ev, {"remat2"}), 0)

    q38_cfg = _qwen3_8_mini_config(scan_layers=scan_layers, remat_policy="full")
    toks38 = jax.device_put(jnp.ones((1, 8), dtype=jnp.int32), rep)
    with jax.set_mesh(mesh), nnx.use_eager_sharding(True):
      m38_train = model_creation_utils.create_model(q38_cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      m38_eval = model_creation_utils.create_model(q38_cfg, mesh, model_mode=MODEL_MODE_PREFILL, rngs=nnx.Rngs(0))
      self.assertTrue(m38_train.decoder.remat)
      self.assertFalse(m38_eval.decoder.remat)
      gd38_tr, st38_tr = nnx.split(m38_train)
      gd38_ev, st38_ev = nnx.split(m38_eval)
      j38_tr = jax.make_jaxpr(lambda s, t: nnx.merge(gd38_tr, s)(t)[0])(st38_tr, toks38).jaxpr
      j38_ev = jax.make_jaxpr(lambda s, t: nnx.merge(gd38_ev, s)(t)[0])(st38_ev, toks38).jaxpr
      self.assertGreater(_count_primitives(j38_tr, {"remat2"}), 0)
      self.assertEqual(_count_primitives(j38_ev, {"remat2"}), 0)


class HybridCycleAndMoESavepointTest(parameterized.TestCase):
  """Tests Qwen3.8 per-sublayer checkpointing, MoE `moe_routed_output` DCE, and numerical gradient parity."""

  def setUp(self):
    super().setUp()
    self.output_dir = self.create_tempdir().full_path

  def test_qwen3_8_scanned_and_unscanned_per_sublayer_remat_and_tags(self):
    mesh = create_mesh(devices=jax.devices()[:1])
    rep = NamedSharding(mesh, P())
    toks = jax.device_put(jnp.ones((1, 8), dtype=jnp.int32), rep)
    with jax.set_mesh(mesh), nnx.use_eager_sharding(True):
      cfg_scan = _qwen3_8_mini_config(
          scan_layers=True,
          base_num_decoder_layers=8,
          remat_policy="custom",
          moe_routed_output="device",
      )
      m_scan = model_creation_utils.create_model(cfg_scan, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      found_tags = m3_remat.check_tags(m_scan, cfg_scan, toks)
      expected_tags = frozenset(
          {
              "decoder_layer_input",
              "hidden_states",
              "self_attn",
              "moe_routing",
              "moe_disp_ep",
              "moe_disp_ep_half",
              "moe_disp_ep_qtr",
              "moe_gate_up",
              "moe_swiglu_hidden",
              "moe_routed_slots",
              "moe_routed_output",
              "qkv_proj",
              "query_proj",
              "key_proj",
              "value_proj",
              "context",
              "out_proj",
              "mlpwi_0",
              "mlpwi_1",
              "mlpwo",
          }
      )
      self.assertEqual(
          found_tags - {"qsa_packed_mask", "qsa_local_pos"},
          expected_tags,
          f"Unexpected Qwen3.8 savepoint tags: {found_tags}",
      )
      gdn_tags = m3_remat.checkpoint_names(
          m_scan.decoder.first_cycle.gdn_0.linear_attn,
          jnp.ones((1, 8, cfg_scan.emb_dim), dtype=jnp.float32),
      )
      self.assertEqual(gdn_tags, frozenset({"qkv_proj", "context", "out_proj"}))

      gd, st = nnx.split(m_scan.decoder)
      dec_jaxpr = jax.make_jaxpr(lambda s, t: nnx.merge(gd, s)(t)[0])(st, toks).jaxpr
      # Top-level decoder jaxpr has 4 per-sublayer `remat2` calls for `first_cycle` (`prevent_cse=True`)
      # and 1 `scan` call for `cycles` whose body has 4 per-sublayer `remat2` calls (`prevent_cse=True`).
      top_remat = [eqn for eqn in dec_jaxpr.eqns if eqn.primitive.name == "remat2"]
      self.assertLen(top_remat, 4)
      for eqn in top_remat:
        self.assertTrue(eqn.params.get("prevent_cse", False))
      scan_eqns = [eqn for eqn in dec_jaxpr.eqns if eqn.primitive.name == "scan"]
      self.assertLen(scan_eqns, 1)
      scan_body_jaxpr = scan_eqns[0].params["jaxpr"].jaxpr
      inner_remat = [eqn for eqn in scan_body_jaxpr.eqns if eqn.primitive.name == "remat2"]
      # 4 decoder sublayers (`gdn_0`, `gdn_1`, `gdn_2`, `qsa_3`) inside `cycles`.
      self.assertGreaterEqual(len(inner_remat), 4)
      for eqn in inner_remat:
        self.assertTrue(eqn.params.get("prevent_cse", False))

      # Single-stacked-cycle (`num_stacked_cycles == 1`, `base_num_decoder_layers == 8`) HLO preserves `while(`.
      toks_arr = jax.device_put(jnp.ones((1, 8), dtype=jnp.int32), rep)
      hlo_1cyc = jax.jit(lambda s, t: nnx.merge(gd, s)(t)[0]).lower(st, toks_arr).compile().as_text()
      self.assertIn("while(", hlo_1cyc)

      # Unscanned Qwen3.8 must also wrap each sublayer in `remat2`.
      cfg_unscan = _qwen3_8_mini_config(scan_layers=False, remat_policy="full")
      m_unscan = model_creation_utils.create_model(cfg_unscan, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      gd_u, st_u = nnx.split(m_unscan.decoder)
      unscan_jaxpr = jax.make_jaxpr(lambda s, t: nnx.merge(gd_u, s)(t)[0])(st_u, toks).jaxpr
      top_unscan_remat = [eqn for eqn in unscan_jaxpr.eqns if eqn.primitive.name == "remat2"]
      self.assertGreaterEqual(len(top_unscan_remat), 4)

  @parameterized.parameters("dense", "ragged_dot", "tokamax")
  def test_moe_routed_output_savepoint_skips_wo_recompute_single_device(self, kind: str):
    mesh = create_mesh(devices=jax.devices()[:1])
    rep = NamedSharding(mesh, P())
    key = jax.random.key(19)
    kx, kw, k0, k1, k2, kc = jax.random.split(key, 6)
    x = jax.device_put(jax.random.normal(kx, (2, 8, 16), dtype=jnp.float32), rep)
    logits = jax.random.normal(kw, (2, 8, 4), dtype=jnp.float32)
    vals, idx = jax.lax.top_k(jax.nn.softmax(logits, axis=-1), 2)
    weights = jax.device_put(vals / jnp.sum(vals, axis=-1, keepdims=True), rep)
    idx = jax.device_put(idx, rep)
    wi_0 = jax.device_put(jax.random.normal(k0, (4, 16, 12), dtype=jnp.float32) * 0.1, rep)
    wi_1 = jax.device_put(jax.random.normal(k1, (4, 16, 12), dtype=jnp.float32) * 0.1, rep)
    wo = jax.device_put(jax.random.normal(k2, (4, 12, 16), dtype=jnp.float32) * 0.1, rep)
    w_gu = jax.device_put(jnp.concatenate([wi_0, wi_1], axis=-1), rep)
    cot = jax.device_put(jax.random.normal(kc, (2, 8, 16), dtype=jnp.float32), rep)

    executor = m3_moe.MoEExecutor(kind=kind)  # type: ignore[arg-type]
    save_moe_pol = m3_remat.remat_policy("custom", names_which_can_be_saved=["moe_routed_output"])
    dot_prims = {"dot_general", "ragged_dot", "ragged_dot_general", "gmm"}

    with jax.set_mesh(mesh):
      for use_fused in (False, True):

        def make_loss(pol, fused=use_fused):
          def block(x_in, w0, w1, w_out, gu):
            h = jnp.tanh(x_in)
            if fused:
              routed = executor.fused(h, weights, idx, gu, w_out)
            else:
              routed = executor(h, weights, idx, w0, w1, w_out)
            # Post-MoE RMSNorm (matching Gemma4 `PR #6099` / `mHC` post-op) requires `routed` in backward.
            routed_normed = routed * jax.lax.rsqrt(jnp.mean(routed * routed, axis=-1, keepdims=True) + 1e-6)
            return h + routed_normed

          ckpt_block = jax.checkpoint(block, policy=pol, prevent_cse=True)
          return lambda x_in, w0, w1, w_out, gu: jnp.sum(ckpt_block(x_in, w0, w1, w_out, gu) * cot)

        grad_full_fn = jax.grad(make_loss(cp.nothing_saveable), argnums=(0, 1, 2, 3, 4))
        grad_saved_fn = jax.grad(make_loss(save_moe_pol), argnums=(0, 1, 2, 3, 4))

        j_full = jax.make_jaxpr(grad_full_fn)(x, wi_0, wi_1, wo, w_gu).jaxpr
        j_saved = jax.make_jaxpr(grad_saved_fn)(x, wi_0, wi_1, wo, w_gu).jaxpr
        self.assertLess(
            _count_primitives(j_saved, dot_prims),
            _count_primitives(j_full, dot_prims),
            f"Saving moe_routed_output must eliminate recomputed expert matmuls (kind={kind}, fused={use_fused})",
        )

        grads_full = jax.jit(grad_full_fn)(x, wi_0, wi_1, wo, w_gu)
        grads_saved = jax.jit(grad_saved_fn)(x, wi_0, wi_1, wo, w_gu)
        for gf, gs in zip(grads_full, grads_saved):
          np.testing.assert_allclose(np.asarray(gs), np.asarray(gf), atol=1e-5, rtol=1e-5)

  def test_moe_routed_output_savepoint_skips_ep_recompute_on_multi_device_mesh(self):
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 CPU devices for EP=2, FSDP=2.")
    mesh = create_mesh(ici={"fsdp": 2, "expert": 2, "tensor": 1}, devices=jax.devices()[:4])
    sharding = DefaultSharding()
    executor = m3_moe.MoEExecutor(
        kind="tokamax",
        batch=("data", "fsdp", "expert"),
        experts="expert",
        mlp="tensor",
    )
    key = jax.random.key(29)
    kx, kw, k0, k1, k2, kc = jax.random.split(key, 6)
    x = jax.random.normal(kx, (4, 8, 16), dtype=jnp.float32)
    logits = jax.random.normal(kw, (4, 8, 4), dtype=jnp.float32)
    vals, idx = jax.lax.top_k(jax.nn.softmax(logits, axis=-1), 2)
    weights = vals / jnp.sum(vals, axis=-1, keepdims=True)
    wi_0 = jax.random.normal(k0, (4, 16, 16), dtype=jnp.float32) * 0.1
    wi_1 = jax.random.normal(k1, (4, 16, 16), dtype=jnp.float32) * 0.1
    wo = jax.random.normal(k2, (4, 16, 16), dtype=jnp.float32) * 0.1
    cot = jax.random.normal(kc, (4, 8, 16), dtype=jnp.float32)
    save_moe_pol = m3_remat.remat_policy("custom", names_which_can_be_saved=["moe_routed_output"])
    dot_prims = {"dot_general", "ragged_dot", "ragged_dot_general", "gmm"}

    with jax.set_mesh(mesh):
      tok_s = NamedSharding(mesh, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
      rk_s = NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None))
      w0_s = NamedSharding(mesh, sharding("wi_0", ("experts", "expert_embed", "expert_mlp")))
      wo_s = NamedSharding(mesh, sharding("wo", ("experts", "expert_mlp", "expert_embed")))

      x_d = jax.device_put(x, tok_s)
      w_d = jax.device_put(weights, rk_s)
      idx_d = jax.device_put(idx, rk_s)
      cot_d = jax.device_put(cot, tok_s)
      wi0_d = jax.device_put(wi_0, w0_s)
      wi1_d = jax.device_put(wi_1, w0_s)
      wo_d = jax.device_put(wo, wo_s)

      def make_ep_grad(pol):
        def block(x_in, w0, w1, w_out):
          h = jnp.tanh(x_in)
          routed = executor(h, w_d, idx_d, w0, w1, w_out)
          routed_normed = routed * jax.lax.rsqrt(jnp.mean(routed * routed, axis=-1, keepdims=True) + 1e-6)
          return h + routed_normed

        ckpt = jax.checkpoint(block, policy=pol, prevent_cse=True)
        return jax.grad(lambda x_in, w0, w1, w_out: jnp.sum(ckpt(x_in, w0, w1, w_out) * cot_d), argnums=(0, 1, 2, 3))

      g_full_fn = make_ep_grad(cp.nothing_saveable)
      g_save_fn = make_ep_grad(save_moe_pol)
      j_full = jax.make_jaxpr(g_full_fn)(x_d, wi0_d, wi1_d, wo_d).jaxpr
      j_save = jax.make_jaxpr(g_save_fn)(x_d, wi0_d, wi1_d, wo_d).jaxpr
      self.assertLess(_count_primitives(j_save, dot_prims), _count_primitives(j_full, dot_prims))

      g_full = jax.jit(g_full_fn)(x_d, wi0_d, wi1_d, wo_d)
      g_save = jax.jit(g_save_fn)(x_d, wi0_d, wi1_d, wo_d)
      for gf, gs in zip(g_full, g_save):
        np.testing.assert_allclose(np.asarray(gs), np.asarray(gf), atol=1e-5, rtol=1e-5)

      w_gu_d = jax.device_put(
          jnp.concatenate([wi_0, wi_1], axis=-1),
          NamedSharding(mesh, P("expert", None, None)),
      )
      pol_routed = m3_remat.remat_policy(
          "custom", names_which_can_be_saved=["moe_routing", "moe_routed_slots", "moe_routed_output"]
      )
      pol_all_moe = m3_remat.remat_policy(
          "custom",
          names_which_can_be_saved=["moe_routing", "moe_disp_ep", "moe_gate_up", "moe_routed_slots", "moe_routed_output"],
      )

      def make_diff_router_grad(pol):
        def block(x_in, w_in, gu, w_out):
          h = jnp.tanh(x_in)
          routed = executor.fused(h, w_in, idx_d, gu, w_out)
          routed_normed = routed * jax.lax.rsqrt(jnp.mean(routed * routed, axis=-1, keepdims=True) + 1e-6)
          return h + routed_normed

        ckpt = jax.checkpoint(block, policy=pol, prevent_cse=True)
        return jax.grad(lambda x_in, w_in, gu, w_out: jnp.sum(ckpt(x_in, w_in, gu, w_out) * cot_d), argnums=(0, 1, 2, 3))

      dr_full_fn = make_diff_router_grad(cp.nothing_saveable)
      dr_routed_fn = make_diff_router_grad(pol_routed)
      dr_all_fn = make_diff_router_grad(pol_all_moe)

      j_dr_full = jax.make_jaxpr(dr_full_fn)(x_d, w_d, w_gu_d, wo_d).jaxpr
      j_dr_routed = jax.make_jaxpr(dr_routed_fn)(x_d, w_d, w_gu_d, wo_d).jaxpr
      j_dr_all = jax.make_jaxpr(dr_all_fn)(x_d, w_d, w_gu_d, wo_d).jaxpr

      self.assertLess(_count_primitives(j_dr_routed, dot_prims), _count_primitives(j_dr_full, dot_prims))
      self.assertLess(_count_primitives(j_dr_all, dot_prims), _count_primitives(j_dr_routed, dot_prims))
      self.assertLess(_count_primitives(j_dr_routed, {"all_to_all"}), _count_primitives(j_dr_full, {"all_to_all"}))
      self.assertLess(_count_primitives(j_dr_all, {"all_to_all"}), _count_primitives(j_dr_routed, {"all_to_all"}))
      self.assertLess(_count_primitives(j_dr_routed, {"sort"}), _count_primitives(j_dr_full, {"sort"}))

      dr_full = jax.jit(dr_full_fn)(x_d, w_d, w_gu_d, wo_d)
      dr_routed = jax.jit(dr_routed_fn)(x_d, w_d, w_gu_d, wo_d)
      dr_all = jax.jit(dr_all_fn)(x_d, w_d, w_gu_d, wo_d)
      for gf, gr, ga in zip(dr_full, dr_routed, dr_all):
        np.testing.assert_allclose(np.asarray(gr), np.asarray(gf), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(ga), np.asarray(gf), atol=1e-5, rtol=1e-5)

  @parameterized.parameters(False, True)
  def test_qwen3_numerical_grad_parity_and_negative_control(self, scan_layers: bool):
    mesh = create_mesh(devices=jax.devices()[:1])
    rep = NamedSharding(mesh, P())
    toks = jax.device_put(jnp.array([[3, 11, 25, 41, 7, 19, 88, 12, 5, 33, 60, 72, 9, 14, 27, 45]], dtype=jnp.int32), rep)
    targets = jax.device_put(jnp.roll(toks, -1, axis=-1), rep)
    pos = jax.device_put(jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32), (1, 16)), rep)

    @nnx.jit
    def loss_and_grad(model, t_in, t_tgt, p_in):
      def loss_fn(m):
        logits = m(t_in, p_in)
        log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
        return -jnp.mean(jnp.take_along_axis(log_probs, t_tgt[..., None], axis=-1))

      return nnx.value_and_grad(loss_fn)(model)

    with jax.set_mesh(mesh), nnx.use_eager_sharding(True), jax.default_matmul_precision("highest"):
      cfg_none = _qwen3_mini_config(self.output_dir, scan_layers=str(scan_layers).lower(), remat_policy="none")
      m_none = model_creation_utils.create_model(cfg_none, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      ref_state = nnx.state(m_none)
      ref_loss, ref_grads = loss_and_grad(m_none, toks, targets, pos)

      models_by_policy = {}
      for pol in ("full", "minimal_with_context", "save_qkv_proj"):
        cfg_p = _qwen3_mini_config(self.output_dir, scan_layers=str(scan_layers).lower(), remat_policy=pol)
        m_p = model_creation_utils.create_model(cfg_p, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(1))
        nnx.update(m_p, ref_state)
        got_loss, got_grads = loss_and_grad(m_p, toks, targets, pos)
        np.testing.assert_allclose(got_loss, ref_loss, atol=1e-5, rtol=1e-5)
        _assert_grad_trees_close(got_grads, ref_grads, atol=1e-5, rtol=1e-5)
        models_by_policy[pol] = m_p

      # Weight perturbation negative control: perturbing a parameter must break gradient parity. Reuses the
      # `remat_policy=full` model (already holding `ref_state`) so the compiled step is reused.
      m_pert = models_by_policy["full"]
      nnx.update(m_pert, ref_state)
      m_pert.token_embedder.embedding[...] = m_pert.token_embedder.embedding[...] + 0.05
      _, pert_grads = loss_and_grad(m_pert, toks, targets, pos)
      with self.assertRaises(AssertionError):
        _assert_grad_trees_close(pert_grads, ref_grads, atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(
      (f"_{'scanned' if scan else 'unscanned'}_{pol}", scan, pol, moe_loc)
      for scan in (False, True)
      for pol, moe_loc in (("full", "remat"), ("minimal_with_context", "remat"), ("custom", "device"))
  )
  def test_qwen3_8_numerical_grad_parity_with_mtp_and_negative_control(self, scan_layers: bool, pol: str, moe_loc: str):
    """Checks Qwen3.8 loss/grad parity (with MTP) vs `remat_policy=none` for one policy.

    Each policy is its own case so the per-policy compiles run in parallel; the `custom` case also runs the
    `lm_head` perturbation negative control.

    Args:
      scan_layers: Whether decoder cycles are scanned.
      pol: Remat policy under test.
      moe_loc: Placement of the `moe_routed_output` savepoint.
    """
    mesh = create_mesh(devices=jax.devices()[:1])
    rep = NamedSharding(mesh, P())
    toks = jax.device_put(jnp.array([[3, 17, 42, 88, 3, 50, 61, 99]], dtype=jnp.int32), rep)
    targets = jax.device_put(jnp.array([[17, 42, 88, 3, 50, 61, 99, 5]], dtype=jnp.int32), rep)
    seg = jax.device_put(jnp.ones((1, 8), dtype=jnp.int32).at[:, 4:].set(2), rep)

    @nnx.jit
    def loss_and_grad(model, t_in, t_tgt, s_in):
      def loss_fn(m):
        loss, _ = modeling_qwen3_8_flash_next.compute_total_loss(
            m, t_in, t_tgt, segment_ids=s_in, router_aux_coeff=0.01, use_mtp=True
        )
        return loss

      return nnx.value_and_grad(loss_fn)(model)

    with jax.set_mesh(mesh), nnx.use_eager_sharding(True), jax.default_matmul_precision("highest"):
      cfg_none = _qwen3_8_mini_config(scan_layers=scan_layers, remat_policy="none")
      m_none = model_creation_utils.create_model(cfg_none, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      ref_state = nnx.state(m_none)
      ref_loss, ref_grads = loss_and_grad(m_none, toks, targets, seg)

      cfg_p = _qwen3_8_mini_config(scan_layers=scan_layers, remat_policy=pol, moe_routed_output=moe_loc)
      m_p = model_creation_utils.create_model(cfg_p, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(1))
      nnx.update(m_p, ref_state)
      got_loss, got_grads = loss_and_grad(m_p, toks, targets, seg)
      np.testing.assert_allclose(got_loss, ref_loss, atol=1e-5, rtol=1e-5)
      _assert_grad_trees_close(got_grads, ref_grads, atol=1e-5, rtol=1e-5)

      if pol != "custom":
        return

      # Negative control: scaling `lm_head` weights breaks softmax shift-invariance and must fail parity. Reuses the
      # `custom` model (`moe_routed_output=device`) so the compiled step is reused.
      m_pert = m_p
      nnx.update(m_pert, ref_state)
      m_pert.lm_head.kernel[...] = m_pert.lm_head.kernel[...] * 2.0
      _, pert_grads = loss_and_grad(m_pert, toks, targets, seg)
      with self.assertRaises(AssertionError):
        _assert_grad_trees_close(pert_grads, ref_grads, atol=1e-5, rtol=1e-5)

  def test_qwen3_8_scanned_cycles_do_not_stack_ple_weights_in_backward_residuals(self):
    mesh = create_mesh(devices=jax.devices()[:1])
    toks = jnp.ones((1, 8), dtype=jnp.int32)
    with jax.set_mesh(mesh), nnx.use_eager_sharding(True):
      cfg = _qwen3_8_mini_config(
          scan_layers=True,
          remat_policy="full",
          base_num_decoder_layers=12,
          dtype="bfloat16",
          weight_dtype="bfloat16",
      )
      # Only shapes are needed (the backward is lowered, not run), so build the 12-layer model abstractly.
      model = nnx.eval_shape(
          lambda: model_creation_utils.create_model(cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      )
      ple_shape = model.decoder.first_cycle.gdn_1.ple.ple_embedding.ngram_embedding.embedding.shape
      num_cycles = model.decoder.num_cycles
      stacked_sig = f"{num_cycles}x{ple_shape[0]}x{ple_shape[1]}"
      stacked_rem_sig = f"{model.decoder.num_stacked_cycles}x{ple_shape[0]}x{ple_shape[1]}"
      gdef, params, rest = nnx.split(model, nnx.Param, ...)

      for pol_name in ("full", "minimal_with_context", "custom"):
        pol = m3_remat.remat_policy(pol_name, names_which_can_be_saved=["moe_routed_output"])

        def loss_fn(p, r, r_pol=pol):
          m = nnx.merge(gdef, p, r)
          m.decoder.set_remat(m3_remat.Remat(policy=r_pol))
          out = m(toks)
          logits = out[0] if isinstance(out, tuple) else out
          return jnp.sum(logits.astype(jnp.float32) ** 2)

        mlir = jax.jit(jax.grad(loss_fn)).lower(params, rest).as_text()
        self.assertNotIn(stacked_sig, mlir, f"PLE weights stacked across cycles under {pol_name}: {stacked_sig}")
        self.assertNotIn(stacked_rem_sig, mlir, f"PLE weights stacked across cycles under {pol_name}: {stacked_rem_sig}")

  @parameterized.named_parameters(
      (f"_{'scanned' if scan else 'unscanned'}_{pol}", scan, pol, saved)
      for scan in (False, True)
      for pol, saved in (
          ("full", ()),
          ("minimal", ()),
          ("save_dot_except_mlp", ()),
          ("custom", ("moe_routed_output",)),
      )
  )
  def test_glm5_3_set_remat_tags_eval_gate_and_grad_parity(self, scan_layers: bool, pol: str, saved: tuple[str, ...]):
    """Checks GLM-5.3 remat tags and gradient parity vs `remat_policy=none` for one policy.

    Each policy is its own case so the per-policy compiles run in parallel. The `custom` case also checks the
    non-train eval gate and the weight-perturbation negative control.

    Args:
      scan_layers: Whether decoder layers are scanned.
      pol: Remat policy under test.
      saved: Tensors kept on device for the `custom` policy.
    """
    mesh = create_mesh(devices=jax.devices()[:1])
    rep = NamedSharding(mesh, P())
    toks = jax.device_put(jnp.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=jnp.int32), rep)
    targets = jax.device_put(jnp.roll(toks, -1, axis=-1), rep)
    mask = jax.device_put(jnp.ones_like(targets, dtype=jnp.float32), rep)

    @nnx.jit
    def loss_and_grad(model, t_in, t_tgt, m_in):
      def loss_fn(m):
        loss, _ = modeling_glm5_3_flash.compute_glm5_loss(m, t_in, t_tgt, m_in, is_train=True)
        return loss

      return nnx.value_and_grad(loss_fn)(model)

    with jax.set_mesh(mesh), nnx.use_eager_sharding(True), jax.default_matmul_precision("highest"):
      cfg_none = _make_glm5_mini_cfg(scan_layers=scan_layers, remat_policy="none")
      m_none = model_creation_utils.create_model(cfg_none, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      # Use O(1) unit-variance synthetic embeddings so input RMSNorm has ~1x backward gain rather than 50x (1 / 0.02).
      emb_raw = m_none.embed_tokens.embedding.get_raw_value()
      m_none.embed_tokens.embedding.set_raw_value(
          jax.device_put(jax.random.normal(jax.random.key(42), emb_raw.shape, dtype=emb_raw.dtype), emb_raw.sharding)
      )
      ref_state = nnx.state(m_none)
      ref_loss, ref_grads = loss_and_grad(m_none, toks, targets, mask)

      cfg_p = _make_glm5_mini_cfg(
          scan_layers=scan_layers,
          remat_policy=pol,
          tensors_on_device=saved,
      )
      m_p = model_creation_utils.create_model(cfg_p, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(1))
      nnx.update(m_p, ref_state)
      self.assertIsNotNone(m_p.remat_policy)
      tags = m3_remat.check_tags(m_p, cfg_p, toks)
      if pol == "full":
        self.assertEqual(tags, frozenset())
      else:
        self.assertTrue(
            {
                "moe_routed_output",
                "query_proj",
                "kv_proj",
                "context",
                "out_proj",
                "mlpwi_0",
                "mlpwi_1",
                "mlpwo",
            }.issubset(tags),
            f"Missing GLM-5.3 savepoint tags: {tags}",
        )
      got_loss, got_grads = loss_and_grad(m_p, toks, targets, mask)
      np.testing.assert_allclose(got_loss, ref_loss, atol=1e-5, rtol=1e-5)
      _assert_grad_trees_close(got_grads, ref_grads, atol=1e-5, rtol=1e-5)

      if pol != "custom":
        return

      # Non-train mode clears `Glm5Model.remat_policy`.
      m_eval = model_creation_utils.create_model(cfg_p, mesh, model_mode=MODEL_MODE_PREFILL, rngs=nnx.Rngs(0))
      self.assertIsNone(m_eval.remat_policy)

      # Negative control: scaling `lm_head` weights breaks softmax shift-invariance and must fail parity. Reuses the
      # `custom` model so the compiled step is reused.
      m_pert = m_p
      nnx.update(m_pert, ref_state)
      m_pert.lm_head.kernel[...] = m_pert.lm_head.kernel[...] * 2.0
      _, pert_grads = loss_and_grad(m_pert, toks, targets, mask)
      with self.assertRaises(AssertionError):
        _assert_grad_trees_close(pert_grads, ref_grads, atol=1e-5, rtol=1e-5)

  def test_qwen3_8_unscanned_sublayer_preserves_non_param_state(self):
    """Verifies unscanned Qwen3_8Decoder preserves non-Param updates across _run_qwen3_8_sublayer."""
    # pylint: disable=protected-access
    mesh = create_mesh(devices=jax.devices()[:1])
    cfg = _qwen3_8_mini_config(scan_layers=False, remat_policy="full")
    with jax.set_mesh(mesh):
      decoder = modeling_qwen3_8_flash_next.Qwen3_8Decoder(cfg, rngs=nnx.Rngs(0))
      m3_remat.maybe_apply_remat(decoder, cfg)
      layer0 = decoder.first_cycle.gdn_0

      class _CustomIntermediate(nnx.Intermediate):
        """Probe Intermediate variable."""

      class _InstrumentedSublayer(nnx.Module):
        """Sublayer wrapper mutating a non-Param probe."""

        def __init__(self, inner):
          self.inner = inner
          self.probe = _CustomIntermediate(jnp.array(0.0))

        def __call__(self, h, **kwargs):
          self.probe = _CustomIntermediate(jnp.array(42.0))
          return self.inner(h, **kwargs)

      inst = _InstrumentedSublayer(layer0)
      h = jnp.ones((1, 8, cfg.emb_dim * int(cfg.hc_count)), dtype=jnp.float32)
      _ = modeling_qwen3_8_flash_next._run_qwen3_8_sublayer(
          inst,
          h,
          eff_policy=decoder.remat_policy,
          return_aux=False,
      )
      self.assertEqual(float(inst.probe.get_value()), 42.0)

  def test_qwen3_8_unscanned_sublayer_uses_prevent_cse_true_and_matches_no_remat(self):
    """Verifies unscanned _run_qwen3_8_sublayer uses prevent_cse=True, cuts AOT HBM vs none, and keeps <1e-5 grad drift."""
    # pylint: disable=protected-access
    mesh = create_mesh(devices=jax.devices()[:1])
    cfg_none = _qwen3_8_mini_config(scan_layers=False, base_num_decoder_layers=8, remat_policy="none")
    cfg_full = _qwen3_8_mini_config(scan_layers=False, base_num_decoder_layers=8, remat_policy="full")
    cfg_scan = _qwen3_8_mini_config(scan_layers=True, base_num_decoder_layers=8, remat_policy="full")
    with jax.set_mesh(mesh):
      m_none = model_creation_utils.create_model(cfg_none, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      m_full = model_creation_utils.create_model(cfg_full, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      # The scanned model is only traced to a jaxpr, so it is built abstractly.
      m_scan = nnx.eval_shape(
          lambda: model_creation_utils.create_model(cfg_scan, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      )
      nnx.update(m_full, nnx.state(m_none, nnx.Param))
      toks = jax.random.randint(jax.random.PRNGKey(3), (1, 16), 0, cfg_none.vocab_size)

      def _collect_remat_eqns(jaxpr_or_closed: Any, parent: str = "root") -> list[tuple[str, Any]]:
        jx = jaxpr_or_closed.jaxpr if hasattr(jaxpr_or_closed, "jaxpr") else jaxpr_or_closed
        found: list[tuple[str, Any]] = []
        for eqn in jx.eqns:
          prim = eqn.primitive.name
          if prim == "remat2":
            found.append((parent, eqn))
          for val in eqn.params.values():
            if hasattr(val, "eqns") or (hasattr(val, "jaxpr") and hasattr(val.jaxpr, "eqns")):
              found.extend(_collect_remat_eqns(val, prim))
        return found

      self.assertEmpty(_collect_remat_eqns(jax.make_jaxpr(m_none)(toks)))

      unscanned_remat = _collect_remat_eqns(jax.make_jaxpr(m_full)(toks))
      outer_unscanned = [(parent, eqn) for parent, eqn in unscanned_remat if parent != "scan"]
      scan_unscanned = [eqn for parent, eqn in unscanned_remat if parent == "scan"]
      self.assertLen(outer_unscanned, cfg_full.base_num_decoder_layers)
      for parent, eqn in outer_unscanned:
        self.assertEqual(parent, "root")
        self.assertTrue(eqn.params.get("prevent_cse", False))
      # GDN intra-chunk `jax.lax.scan` checkpoints `_chunk_step` with `prevent_cse=False`.
      self.assertLen(scan_unscanned, 3 * (cfg_full.base_num_decoder_layers // 4))
      for eqn in scan_unscanned:
        self.assertFalse(eqn.params.get("prevent_cse", True))

      gd_scan, st_scan = nnx.split(m_scan)
      scanned_jaxpr = jax.make_jaxpr(lambda s, t: nnx.merge(gd_scan, s)(t))(st_scan, toks).jaxpr
      first_sublayer_remat = [eqn for eqn in scanned_jaxpr.eqns if eqn.primitive.name == "remat2"]
      self.assertGreaterEqual(len(first_sublayer_remat), 4)
      for eqn in first_sublayer_remat:
        self.assertTrue(eqn.params.get("prevent_cse", False))
      first_scan_remat = [
          eqn
          for top in first_sublayer_remat
          for parent, eqn in _collect_remat_eqns(top.params["jaxpr"], "remat2")
          if parent == "scan"
      ]
      self.assertLen(first_scan_remat, 3)
      cycle_scans = [eqn for eqn in scanned_jaxpr.eqns if eqn.primitive.name == "scan"]
      self.assertLen(cycle_scans, 1)
      cycle_body = cycle_scans[0].params["jaxpr"]
      cycle_body = cycle_body.jaxpr if hasattr(cycle_body, "jaxpr") else cycle_body
      cycle_sublayer_remat = [eqn for eqn in cycle_body.eqns if eqn.primitive.name == "remat2"]
      self.assertGreaterEqual(len(cycle_sublayer_remat), 4)
      for eqn in cycle_sublayer_remat:
        self.assertTrue(eqn.params.get("prevent_cse", False))
      cycle_scan_remat = [eqn for parent, eqn in _collect_remat_eqns(cycle_body) if parent == "scan"]
      self.assertLen(cycle_scan_remat, 3)
      all_scan_remat = first_scan_remat + cycle_scan_remat
      self.assertLen(all_scan_remat, 3 * (cfg_scan.base_num_decoder_layers // 4))
      for eqn in all_scan_remat:
        self.assertFalse(eqn.params.get("prevent_cse", True))

      def _loss(m, x):
        logits = m(x)
        return jnp.mean(logits.astype(jnp.float32) ** 2)

      l_none, g_none = nnx.jit(nnx.value_and_grad(_loss))(m_none, toks)
      l_full, g_full = nnx.jit(nnx.value_and_grad(_loss))(m_full, toks)
      self.assertLess(abs(float(l_full - l_none)), 1e-5)
      _assert_grad_trees_close(nnx.state(g_full, nnx.Param), nnx.state(g_none, nnx.Param), atol=1e-5, rtol=1e-5)

  @parameterized.parameters(False, True)
  def test_qwen3_8_ple_ngram_lookup_hoisted_outside_remat_checkpoint(self, scan_layers: bool):
    """Verifies PLE n-gram table gather is hoisted outside `prevent_cse=True` remat and matches `remat_policy=none`."""
    mesh = create_mesh(devices=jax.devices()[:1])
    toks = jax.random.randint(jax.random.PRNGKey(7), (1, 16), 0, 128)
    with jax.set_mesh(mesh), nnx.use_eager_sharding(True), jax.default_matmul_precision("highest"):
      cfg_none = _qwen3_8_mini_config(scan_layers=scan_layers, base_num_decoder_layers=8, remat_policy="none")
      cfg_full = _qwen3_8_mini_config(scan_layers=scan_layers, base_num_decoder_layers=8, remat_policy="full")
      m_none = model_creation_utils.create_model(cfg_none, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      m_full = model_creation_utils.create_model(cfg_full, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      nnx.update(m_full, nnx.state(m_none, nnx.Param))

      ple_shape = m_full.decoder.first_cycle.gdn_1.ple.ple_embedding.ngram_embedding.embedding.shape
      self.assertNotEqual(ple_shape, m_full.decoder.token_embedder.embedding.shape)
      gdef, params, rest = nnx.split(m_full, nnx.Param, ...)

      def _loss_from_params(p):
        m = nnx.merge(gdef, p, rest)
        logits = m(toks)
        return jnp.mean(logits.astype(jnp.float32) ** 2)

      fwd_jaxpr = jax.make_jaxpr(_loss_from_params)(params).jaxpr
      ple_gathers_in_remat = 0
      ple_gathers_outside_remat = 0
      remat_seen = 0

      def _walk(jaxpr, in_remat: bool):
        nonlocal ple_gathers_in_remat, ple_gathers_outside_remat, remat_seen
        for eqn in jaxpr.eqns:
          is_remat = eqn.primitive.name == "remat2"
          if is_remat:
            remat_seen += 1
          now_remat = in_remat or is_remat
          if eqn.primitive.name == "gather" and tuple(eqn.invars[0].aval.shape) == ple_shape:
            if now_remat:
              ple_gathers_in_remat += 1
            else:
              ple_gathers_outside_remat += 1
          for val in eqn.params.values():
            for sub in m3_remat._jaxprs_in(val):  # pylint: disable=protected-access
              _walk(sub, now_remat)

      _walk(fwd_jaxpr, False)
      self.assertGreater(remat_seen, 0)
      self.assertEqual(ple_gathers_outside_remat, 1)
      self.assertEqual(ple_gathers_in_remat, 0)

      grad_jaxpr = jax.make_jaxpr(jax.grad(_loss_from_params))(params).jaxpr
      grad_ple_gathers = sum(
          1
          for _, eqn in _iter_all_eqns(grad_jaxpr)
          if eqn.primitive.name == "gather" and tuple(eqn.invars[0].aval.shape) == ple_shape
      )
      self.assertEqual(grad_ple_gathers, 1)

      def _loss(m, x):
        logits = m(x)
        return jnp.mean(logits.astype(jnp.float32) ** 2)

      l_none, g_none = nnx.jit(nnx.value_and_grad(_loss))(m_none, toks)
      l_full, g_full = nnx.jit(nnx.value_and_grad(_loss))(m_full, toks)
      np.testing.assert_allclose(l_full, l_none, atol=1e-5, rtol=1e-5)
      _assert_grad_trees_close(nnx.state(g_full, nnx.Param), nnx.state(g_none, nnx.Param), atol=1e-5, rtol=1e-5)
      ple_grad = np.asarray(g_full.decoder.first_cycle.gdn_1.ple.ple_embedding.ngram_embedding.embedding[...])
      self.assertGreater(float(np.abs(ple_grad).max()), 0.0)

      ple_layer = m_none.decoder.first_cycle.gdn_1.ple
      h = jnp.ones((1, 16, int(cfg_none.emb_dim) * int(cfg_none.hc_count)), dtype=jnp.float32)
      out_ids = ple_layer(h, toks)
      out_pre = ple_layer(h, precomputed_embeds=ple_layer.ple_embedding(toks))
      np.testing.assert_allclose(np.asarray(out_pre), np.asarray(out_ids), atol=1e-6, rtol=1e-6)
      with self.assertRaises(ValueError):
        ple_layer(h)

  def _compile_tpu7x8_memory(self, extra_argv: Sequence[str]):
    """Compiles one `train_step` AOT for `tpu7x-8` on a CPU host and returns `memory_analysis()`."""
    os.environ.setdefault("ALLOW_MULTIPLE_LIBTPU_LOAD", "1")
    argv = [
        "train_compile.py",
        get_test_config_path(),
        f"base_output_directory={self.output_dir}",
        "use_m3_model=true",
        "override_model_config=true",
        "compile_topology=tpu7x-8",
        "compile_topology_num_slices=1",
        "enable_checkpointing=false",
        *extra_argv,
    ]
    cfg = pyconfig.initialize(argv)
    try:
      topo_mesh = train_compile.get_topology_mesh(cfg)
    except TypeError as exc:
      if "chip_config_name" not in str(exc):
        raise
      cfg = pyconfig.initialize(
          [*argv, "internal_compile=true", "internal_compile_num_devices=8", "compile_topology=tpu7x:2x2x1"]
      )
      topo_mesh = train_compile.get_topology_mesh(cfg)
    return self._compile_train_step_memory(cfg, topo_mesh)

  def _compile_cpu_memory(self, extra_argv: Sequence[str]):
    """Compiles one `train_step` for the local CPU devices and returns `memory_analysis()`."""
    argv = [
        "train_compile.py",
        get_test_config_path(),
        f"base_output_directory={self.output_dir}",
        "use_m3_model=true",
        "override_model_config=true",
        "hardware=cpu",
        "skip_jax_distributed_system=true",
        "enable_checkpointing=false",
        *extra_argv,
    ]
    cfg = pyconfig.initialize(argv)
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg, jax.devices()), cfg.mesh_axes)
    return self._compile_train_step_memory(cfg, mesh)

  def _compile_train_step_memory(self, cfg, topo_mesh):
    """Compiles `train.train_step` for `cfg` on `topo_mesh` and returns `memory_analysis()`."""
    shaped_args, shaped_kw, state_sh, _, model = train_compile.get_shaped_inputs(topo_mesh, cfg)
    p_sh, state_sh = maxtext_sharding.maybe_update_params_sharding_with_opt(cfg, state_sh)
    in_state_sh = maxtext_sharding.build_zero1_input_state_mesh_shardings(cfg, state_sh, p_sh)
    data_sh = maxtext_sharding.get_input_data_sharding(cfg, topo_mesh)
    fn, in_sh, out_sh, static_nums, donate_nums = maxtext_utils.get_functional_train_with_signature(
        train.train_step, data_sh, in_state_sh, model, cfg, p_sh
    )
    compiled = train_compile.jit_and_compile(
        fn,
        shaped_args,
        shaped_kw,
        topo_mesh,
        in_sh,
        out_sh,
        static_nums,
        donate_nums,
        cfg,
        axis_rules(cfg.logical_axis_rules),
    )
    return compiled.memory_analysis()

  @parameterized.product(num_layers=(1, 2), pol=("qkv_proj_offloaded", "minimal_offloaded"))
  @pytest.mark.tpu_backend
  def test_tpu7x_aot_qwen3_offload_policies_memory(self, num_layers: int, pol: str):
    """Compiles a 1L or 2L Qwen3 offload policy on virtual `tpu7x-8` and checks host residual placement."""
    q3_common = (
        "model_name=qwen3-0.6b",
        "base_emb_dim=128",
        "base_num_query_heads=4",
        "base_num_kv_heads=2",
        "head_dim=32",
        "base_mlp_dim=256",
        "vocab_size=512",
        "max_target_length=512",
        "per_device_batch_size=1",
        "ici_fsdp_parallelism=8",
        "scan_layers=true",
    )
    ma = self._compile_tpu7x8_memory((*q3_common, f"base_num_decoder_layers={num_layers}", f"remat_policy={pol}"))
    self.assertGreater(ma.peak_memory_in_bytes, 0)
    if num_layers == 1:
      # 1-layer scanned offload policies keep residuals on device across the trip-count-one barrier.
      self.assertEqual(ma.host_temp_size_in_bytes, 0)
    else:
      # 2-layer scanned offload policies compile cleanly and place offloaded residuals in pinned host memory.
      self.assertGreater(ma.host_temp_size_in_bytes, 0)

  @pytest.mark.cpu_only
  def test_qwen3_8_unscanned_remat_cuts_memory(self):
    """Verifies unscanned Qwen3.8 `remat_policy=full` (`prevent_cse=True`) cuts compiled train-step temp memory."""
    q38_common = (*_Q38_CPU_MEMORY_COMMON, "scan_layers=false")
    ma_none = self._compile_cpu_memory((*q38_common, "remat_policy=none"))
    ma_full = self._compile_cpu_memory((*q38_common, "remat_policy=full"))
    self.assertLess(ma_full.temp_size_in_bytes, int(0.75 * ma_none.temp_size_in_bytes))

  @parameterized.named_parameters(("vs_none", "none"), ("vs_no_cse", "no_cse"))
  @pytest.mark.cpu_only
  def test_scanned_qwen3_8_remat_cuts_memory(self, baseline: str):
    """Verifies 2-cycle scanned Qwen3.8 `remat_policy=full` (`prevent_cse=True`) cuts compiled train-step temp memory.

    The `none` and `prevent_cse=False` baselines are separate cases so their compiles can run in parallel.

    Args:
      baseline: `none` compares against `remat_policy=none`; `no_cse` compares against `remat_policy=full` with
        `jax.checkpoint(prevent_cse=False)`.
    """
    q38_2cyc = (*_Q38_CPU_MEMORY_COMMON, "base_num_decoder_layers=8", "scan_layers=true")
    ma_full = self._compile_cpu_memory((*q38_2cyc, "remat_policy=full"))
    if baseline == "none":
      ma_none = self._compile_cpu_memory((*q38_2cyc, "remat_policy=none"))
      self.assertLess(ma_full.temp_size_in_bytes, int(0.5 * ma_none.temp_size_in_bytes))
    else:
      orig_checkpoint = jax.checkpoint
      with mock.patch.object(
          jax,
          "checkpoint",
          side_effect=lambda fn, *a, **kw: orig_checkpoint(fn, *a, **{**kw, "prevent_cse": False}),
      ):
        ma_no_cse = self._compile_cpu_memory((*q38_2cyc, "remat_policy=full"))
      self.assertLess(ma_full.temp_size_in_bytes, int(0.8 * ma_no_cse.temp_size_in_bytes))

  # Qwen3.8 cycle-scan offload compiles take minutes each on a CPU host, so they run on scheduled runs. PR runs cover
  # the same 1-layer (device) vs 2-layer (host) scanned offload placement with Qwen3 in
  # `test_tpu7x_aot_qwen3_offload_policies_memory`.
  @pytest.mark.scheduled_only
  @pytest.mark.tpu_backend
  def test_tpu7x_aot_scanned_qwen3_8_one_cycle_offload_places_residuals_on_host(self):
    """Verifies 1-cycle scanned Qwen3.8 `minimal_offloaded` offloads `first_cycle` residuals to host on `tpu7x-8`."""
    ma = self._compile_tpu7x8_memory(
        (*_Q38_TPU7X_COMMON, "base_num_decoder_layers=4", "scan_layers=true", "remat_policy=minimal_offloaded")
    )
    self.assertGreater(ma.peak_memory_in_bytes, 0)
    # Under always-stacked `first_cycle + cycles`, a 1-cycle (4-layer) model runs entirely in unstacked
    # `first_cycle` (no trip-count-1 scan), so `minimal_offloaded` offloads directly to pinned host memory.
    self.assertGreater(ma.host_temp_size_in_bytes, 0)

  @pytest.mark.scheduled_only
  @pytest.mark.tpu_backend
  def test_tpu7x_aot_scanned_qwen3_8_two_cycle_offload_places_residuals_on_host(self):
    """Verifies 2-cycle scanned Qwen3.8 `minimal_offloaded` places offloaded residuals in host memory on `tpu7x-8`."""
    ma = self._compile_tpu7x8_memory(
        (*_Q38_TPU7X_COMMON, "base_num_decoder_layers=8", "scan_layers=true", "remat_policy=minimal_offloaded")
    )
    self.assertGreater(ma.peak_memory_in_bytes, 0)
    self.assertGreater(ma.host_temp_size_in_bytes, 0)

  def test_create_model_scan_remat_quantize_with_qwix(self):
    """Verifies model_creation_utils.create_model applies scan -> remat -> quantize cleanly with Qwix quantization."""
    mesh = create_mesh(devices=jax.devices()[:1])
    for scan in (True, False):
      cfg = _qwen3_8_mini_config(
          scan_layers=scan,
          remat_policy="full",
          quantization="int8",
          use_qwix_quantization="true",
          per_device_batch_size=1.0,
          max_target_length=32,
      )
      with jax.set_mesh(mesh):
        # Abstract construction runs the same scan -> remat -> quantize pipeline without eager per-op execution.
        model = nnx.eval_shape(
            lambda c=cfg: model_creation_utils.create_model(c, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
        )
        self.assertTrue(hasattr(type(model), "_unquantized_type"))
        self.assertTrue(model.decoder.remat)
        self.assertIsNotNone(model.decoder.remat_policy)

  def test_granitemoe_moe_routed_output_savepoint_and_glm5_none_and_cross_compile(self):
    """Verifies GraniteMoE moe_routed_output tag, Glm5 None normalization, and Glm5 CPU/virtual-TPU custom remat."""
    mesh_1 = create_mesh(devices=jax.devices()[:1])

    # 1. GraniteMoE emits moe_routed_output and passes check_model_tags under remat_policy=custom.
    granite_cfg = pyconfig.initialize(
        [
            "",
            get_test_config_path(),
            "model_name=granite-3.0-1b-a400m",
            "use_m3_model=true",
            "override_model_config=true",
            "base_num_decoder_layers=2",
            "base_emb_dim=64",
            "base_mlp_dim=64",
            "base_moe_mlp_dim=64",
            "base_num_query_heads=4",
            "base_num_kv_heads=2",
            "num_experts=4",
            "num_experts_per_tok=2",
            "scan_layers=true",
            "remat_policy=custom",
            "moe_routed_output=device",
            "per_device_batch_size=1",
            "max_target_length=16",
            "quantization=",
            "enable_checkpointing=false",
            "base_output_directory=/tmp/m3_remat_granite",
        ]
    )
    with jax.set_mesh(mesh_1):
      granite_model = model_creation_utils.create_model(
          granite_cfg, mesh_1, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0)
      )
      granite_tags = m3_remat.checkpoint_names(granite_model, jnp.ones((1, 16), dtype=jnp.int32))
    self.assertIn("moe_routed_output", granite_tags)
    self.assertEqual(granite_model.config.remat_policy, "custom")
    self.assertEqual(modeling_granitemoe.GraniteMoeConfig(remat_policy="custom").remat_policy, "custom")
    self.assertEqual(
        modeling_granitemoe.GraniteMoeConfig.from_config({"remat_policy": "minimal_offloaded"}).remat_policy,
        "minimal_offloaded",
    )
    with self.assertRaises(ValueError):
      modeling_granitemoe.GraniteMoeConfig(remat_policy="bogus_policy")
    with self.assertRaises(ValueError):
      modeling_granitemoe.GraniteMoeConfig.from_config({"remat_policy": "bogus_policy"})
    standalone_custom = modeling_granitemoe.GraniteMoeModel(
        modeling_granitemoe.GraniteMoeConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_local_experts=4,
            num_experts_per_tok=2,
            remat_policy="custom",
        ),
        rngs=nnx.Rngs(0),
    )
    with self.assertRaises(ValueError):
      standalone_custom(jnp.ones((1, 4), dtype=jnp.int32))

    for g1_pol, expect_barrier in (("full", True), ("none", False)):
      g1_cfg = pyconfig.initialize(
          [
              "",
              get_test_config_path(),
              "model_name=granite-3.0-1b-a400m",
              "use_m3_model=true",
              "override_model_config=true",
              "base_num_decoder_layers=1",
              "base_emb_dim=64",
              "base_mlp_dim=64",
              "base_moe_mlp_dim=64",
              "base_num_query_heads=4",
              "base_num_kv_heads=2",
              "num_experts=4",
              "num_experts_per_tok=2",
              "scan_layers=true",
              f"remat_policy={g1_pol}",
              "per_device_batch_size=1",
              "max_target_length=16",
              "quantization=",
              "enable_checkpointing=false",
              "base_output_directory=/tmp/m3_remat_granite_1l",
          ]
      )
      with jax.set_mesh(mesh_1):
        g1_model = model_creation_utils.create_model(g1_cfg, mesh_1, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
        g1_stablehlo = nnx.jit(lambda m, t: m(t)).lower(g1_model, jnp.ones((1, 16), dtype=jnp.int32)).as_text() or ""
      if expect_barrier:
        self.assertIn("skip-simplify-while-loops_trip-count-one", g1_stablehlo)
      else:
        self.assertNotIn("skip-simplify-while-loops_trip-count-one", g1_stablehlo)

    # 2. create_glm5_3_flash_model normalizes remat_policy=None -> none on legacy pyconfigs while rejecting non-str.
    glm_none_cfg = _make_glm5_mini_cfg(num_hidden_layers=2, scan_layers=False, remat_policy="none")
    glm_none_cfg.remat_policy = None
    with jax.set_mesh(mesh_1):
      self.assertIsNotNone(modeling_glm5_3_flash.create_glm5_3_flash_model(glm_none_cfg, mesh_1, rngs=nnx.Rngs(0)))
      glm_bad_cfg = _make_glm5_mini_cfg(num_hidden_layers=2, scan_layers=False, remat_policy="none")
      glm_bad_cfg.remat_policy = 123
      with self.assertRaises(TypeError):
        modeling_glm5_3_flash.create_glm5_3_flash_model(glm_bad_cfg, mesh_1, rngs=nnx.Rngs(0))

    # 3. Glm5 CPU check_model_tags + virtual-TPU (tpu7x:2x2x1) kda_implementation=mosaic cross-compile succeed.
    glm_cfg = _make_glm5_mini_cfg(
        num_hidden_layers=5,
        scan_layers=True,
        remat_policy="custom",
        tensors_on_device=("moe_routed_output",),
    )
    with jax.set_mesh(mesh_1):
      glm_model = model_creation_utils.create_model(glm_cfg, mesh_1, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      glm_tags = m3_remat.checkpoint_names(glm_model, jnp.ones((1, 64), dtype=jnp.int32))
    self.assertIn("moe_routed_output", glm_tags)

    if importlib.util.find_spec("tokamax._src.ops.kda") is not None:
      from jax.experimental import topologies  # pylint: disable=import-outside-toplevel

      try:
        tpu_devs = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1").devices
      except Exception:  # pylint: disable=broad-exception-caught
        tpu_devs = None
      if tpu_devs is not None:
        tpu_mesh = create_mesh(ici={"fsdp": 8}, devices=tpu_devs)
        glm_tpu_cfg = _make_glm5_mini_cfg(
            num_hidden_layers=5,
            scan_layers=True,
            remat_policy="custom",
            tensors_on_device=("moe_routed_output",),
        )
        object.__setattr__(glm_tpu_cfg, "kda_implementation", "mosaic")
        tok_struct = jax.ShapeDtypeStruct(
            (8, 128), jnp.int32, sharding=jax.sharding.NamedSharding(tpu_mesh, jax.sharding.PartitionSpec("fsdp", None))
        )
        with jax.set_mesh(tpu_mesh):
          glm_tpu_model = nnx.eval_shape(
              lambda: model_creation_utils.create_model(
                  glm_tpu_cfg, tpu_mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0)
              )
          )
          tpu_tags = m3_remat.checkpoint_names(glm_tpu_model, tok_struct)
          lowered = nnx.jit(lambda m, t: m(t)).lower(glm_tpu_model, tok_struct)
        self.assertIn("moe_routed_output", tpu_tags)
        self.assertIsNotNone(lowered)

  def test_checkpoint_names_cross_compile_disabled_on_cpu_and_enabled_on_virtual_tpu(self):
    """Verifies `checkpoint_names` does not force tokamax `cross_compile` on real CPU runs."""
    if importlib.util.find_spec("tokamax") is None:
      self.skipTest("tokamax is not installed")
    from tokamax import config as tokamax_config  # pylint: disable=import-outside-toplevel

    seen_cross_compile: list[bool] = []

    class _CrossCompileProbe(nnx.Module):

      def __call__(self, x: jax.Array) -> jax.Array:
        seen_cross_compile.append(bool(tokamax_config.cross_compile.value))
        return jax.ad_checkpoint.checkpoint_name(x, "out_proj")

    probe = _CrossCompileProbe()
    cpu_mesh = create_mesh(devices=jax.devices()[:1])
    x_cpu = jax.ShapeDtypeStruct((1, 16), jnp.float32)

    # Empty abstract mesh and real CPU mesh must keep cross_compile disabled.
    self.assertIn("out_proj", m3_remat.checkpoint_names(probe, x_cpu))
    with jax.set_mesh(cpu_mesh):
      self.assertIn("out_proj", m3_remat.checkpoint_names(probe, x_cpu))
    self.assertEqual(seen_cross_compile, [False, False])

    # Real CPU Qwen3 with attention=tokamax and small seq_len=16 must trace cleanly under check_tags.
    tmp = self.create_tempdir().full_path
    qwen_tokamax_cfg = _qwen3_mini_config(
        tmp,
        scan_layers="true",
        remat_policy="save_out_proj",
        attention="tokamax",
        max_target_length="16",
    )
    with jax.set_mesh(cpu_mesh), nnx.use_eager_sharding(True):
      qwen_model = model_creation_utils.create_model(
          qwen_tokamax_cfg, cpu_mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0)
      )
      qwen_tags = m3_remat.check_tags(
          qwen_model,
          qwen_tokamax_cfg,
          jax.ShapeDtypeStruct((1, 16), jnp.int32),
          jax.ShapeDtypeStruct((1, 16), jnp.int32),
      )
    self.assertIn("out_proj", qwen_tags)

    # Virtual TPU abstract mesh on a non-TPU host enables tokamax cross_compile.
    from jax.experimental import topologies  # pylint: disable=import-outside-toplevel

    try:
      tpu_devs = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1").devices
    except Exception:  # pylint: disable=broad-exception-caught
      tpu_devs = None
    if tpu_devs is not None:
      tpu_mesh = create_mesh(ici={"fsdp": 8}, devices=tpu_devs)
      x_tpu = jax.ShapeDtypeStruct(
          (8, 16), jnp.float32, sharding=jax.sharding.NamedSharding(tpu_mesh, jax.sharding.PartitionSpec("fsdp", None))
      )
      with jax.set_mesh(tpu_mesh):
        self.assertIn("out_proj", m3_remat.checkpoint_names(probe, x_tpu))
      self.assertEqual(seen_cross_compile, [False, False, True])


if __name__ == "__main__":
  absltest.main()
