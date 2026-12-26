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

"""Pure-JAX/NumPy unit tests for MaxText Flint (`flint-40b`, `flint-v1.1`).

Runs on every PR `cpu-unit` job without requiring `torch` or optional post-training packages.
"""

from __future__ import annotations

import ast
import importlib.resources
import os
import types
import typing
import unittest
from unittest import mock

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import optax
import pytest
import yaml

from maxtext.common.common_types import (
    AttentionType,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_PREFILL,
    MODEL_MODE_TRAIN,
    ShardMode,
)
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.layers import moe, nnx_decoders
from maxtext.layers.attentions import Attention
from maxtext.layers.normalizations import RMSNorm
from maxtext.models import flint, flint_layout
from maxtext.utils import maxtext_utils, model_creation_utils, sharding
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR

BASE_CONFIG = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")

# Minimal layout hitting dense prefix, 1x2 scanned MoE cycle [SWA+RoPE, Full+NoPE], and MoE tail: (1, 1, 3).
# Production 49L / 13L `first_dense=2, cycle=4` schedules are checked in `FlintConfigAndScheduleTest` and
# `flint_vs_reference_test.py`.
EMB, Q_HEADS, KV_HEADS, HEAD_DIM = 32, 4, 2, 8
MLP_DIM, MOE_MLP_DIM, EXPERTS, TOPK, SHARED_EXPERTS = 48, 16, 4, 2, 2
CYCLE, FIRST_DENSE, SWA_WINDOW, VOCAB = 2, 1, 3, 64
COMPACT_LAYERS = 4


def make_config(**kwargs):
  """Builds a small MaxText `flint-v1.1` config for fast CPU unit tests."""
  overrides = {
      "model_name": "flint-v1.1",
      "override_model_config": True,
      "base_emb_dim": EMB,
      "base_num_query_heads": Q_HEADS,
      "base_num_kv_heads": KV_HEADS,
      "head_dim": HEAD_DIM,
      "base_mlp_dim": MLP_DIM,
      "base_moe_mlp_dim": MOE_MLP_DIM,
      "num_experts": EXPERTS,
      "num_experts_per_tok": TOPK,
      "shared_experts": SHARED_EXPERTS,
      "first_num_dense_layers": FIRST_DENSE,
      "inhomogeneous_layer_cycle_interval": CYCLE,
      "sliding_window_size": SWA_WINDOW,
      "vocab_size": VOCAB,
      "base_num_decoder_layers": COMPACT_LAYERS,
      "per_device_batch_size": 1,
      "max_target_length": 16,
      "max_prefill_predict_length": 4,
      "max_position_embeddings": 64,
      "scan_layers": False,
      "attention": "dot_product",
      "sparse_matmul": False,
      "megablox": False,
      "use_tokamax_gmm": False,
      "use_tokamax_splash": False,
      "remat_policy": "none",
      "capacity_factor": -1,
      "load_balance_loss_weight": 0.0,
      "matmul_precision": "highest",
      "dtype": "float32",
      "weight_dtype": "float32",
      "float32_logits": True,
      "float32_qk_product": True,
      "float32_gate_logits": True,
      "logits_dot_in_fp32": True,
      "dropout_rate": 0.0,
      "skip_jax_distributed_system": True,
      "hardware": "cpu",
  }
  overrides.update(kwargs)
  return pyconfig.initialize(["", BASE_CONFIG], **overrides)


def make_single_mesh(cfg) -> Mesh:
  return Mesh(np.array(jax.devices()[:1]).reshape((1,) * len(cfg.mesh_axes)), cfg.mesh_axes)


def _place(arr: np.ndarray | jax.Array, spec):
  out = jnp.asarray(arr, dtype=spec.dtype)
  if getattr(spec, "sharding", None) is not None:
    return jax.device_put(out, spec.sharding)
  return out


def _materialize_rest(abs_rest):
  flat = []
  for path, var in nnx.to_flat_state(abs_rest):
    spec = var.get_value()
    flat.append((path, var.replace(_place(np.zeros(spec.shape, dtype=np.float32), spec))))
  return nnx.from_flat_state(flat)


def build_random_unscanned(cfg, mesh: Mesh, seed: int = 0, model_mode: str = MODEL_MODE_TRAIN):
  """Builds a concrete unscanned Flint model from its abstract graphdef with deterministic weights."""
  _, abs_model = model_creation_utils.create_nnx_abstract_model(cfg, mesh=mesh, model_mode=model_mode)
  nnx.pop(abs_model, nnx.RngState, nnx.RngCount)
  graphdef, abs_params, abs_rest = nnx.split(abs_model, nnx.Param, ...)
  rng = np.random.RandomState(seed)
  flat = []
  for path, var in nnx.to_flat_state(abs_params):
    key = tuple(map(str, path))
    spec = var.get_value()
    if key[-1] == "scale":
      val = 1.0 + 0.08 * rng.randn(*spec.shape).astype(np.float32)
    elif key[-1] == "sinks":
      val = 0.5 * rng.randn(*spec.shape).astype(np.float32)
    else:
      val = 0.08 * rng.randn(*spec.shape).astype(np.float32)
    flat.append((path, var.replace(_place(val, spec))))
  return nnx.merge(graphdef, nnx.from_flat_state(flat), _materialize_rest(abs_rest))


def stack_unscanned_to_scanned_map(src_map: dict[tuple[str, ...], np.ndarray], dst_flat, cfg_s):
  """Stacks unscanned flat parameter/gradient arrays into a scanned Flint tree layout."""
  num_prefix, num_blocks, _ = flint.scan_layout(cfg_s)
  cycle = cfg_s.inhomogeneous_layer_cycle_interval
  out = {}
  for path, var in dst_flat:
    key = tuple(map(str, path))
    if "scanned_blocks" in key:
      idx = key.index("scanned_blocks")
      sub_id = int(key[idx + 1].split("_")[1])
      slices = [
          src_map[key[:idx] + (f"layers_{num_prefix + b * cycle + sub_id}",) + key[idx + 2 :]] for b in range(num_blocks)
      ]
      value = np.stack(slices, axis=0)
      if value.ndim > cfg_s.param_scan_axis:
        value = np.moveaxis(value, 0, cfg_s.param_scan_axis)
    else:
      value = src_map[key]
    expected_shape = var.get_value().shape
    assert value.shape == expected_shape, f"Shape mismatch at {key}: {value.shape} vs {expected_shape}"
    out[key] = value
  return out


def build_scanned_from_unscanned(mu, cfg_s, mesh: Mesh, model_mode: str = MODEL_MODE_TRAIN):
  """Materializes a scanned (or alternative-mode) Flint model directly from unscanned weights."""
  _, abs_model = model_creation_utils.create_nnx_abstract_model(cfg_s, mesh=mesh, model_mode=model_mode)
  nnx.pop(abs_model, nnx.RngState, nnx.RngCount)
  graphdef, abs_params, abs_rest = nnx.split(abs_model, nnx.Param, ...)
  src_map = {
      tuple(map(str, k)): np.asarray(jax.device_get(v.get_value()))
      for k, v in nnx.to_flat_state(nnx.state(mu, nnx.Param))
  }
  abs_flat = list(nnx.to_flat_state(abs_params))
  stacked = stack_unscanned_to_scanned_map(src_map, abs_flat, cfg_s)
  new_flat = [(path, var.replace(_place(stacked[tuple(map(str, path))], var.get_value()))) for path, var in abs_flat]
  return nnx.merge(graphdef, nnx.from_flat_state(new_flat), _materialize_rest(abs_rest))


def make_jit_forward(model, cfg, mesh: Mesh):
  """Returns `(run, params, rest)` for stateless `enable_dropout=False` calls without mutating `model`."""
  view = nnx.merge(*nnx.split(model), copy=True)
  nnx.pop(view, nnx.RngState, nnx.RngCount)
  graphdef, params, rest = nnx.split(view, nnx.Param, ...)

  @jax.jit
  def _run(p, r, kw):
    return nnx.merge(graphdef, p, r, copy=True)(**kw, enable_dropout=False)

  def run(p=params, r=rest, /, **call_kwargs):
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      return _run(p, r, call_kwargs)

  return run, params, rest


def make_jit_cached_step(model, cfg, mesh: Mesh, model_mode: str):
  """Returns a jitted `(p, r, kw) -> (logits, new_r)` runner that returns updated KV-cache state."""
  view = nnx.merge(*nnx.split(model), copy=True)
  nnx.pop(view, nnx.RngState, nnx.RngCount)
  graphdef, params, rest = nnx.split(view, nnx.Param, ...)

  @jax.jit
  def _run(p, r, kw):
    mod = nnx.merge(graphdef, p, r, copy=True)
    logits = mod(**kw, enable_dropout=False, model_mode=model_mode)
    _, _, new_r = nnx.split(mod, nnx.Param, ...)
    return logits, new_r

  def run(p, r, /, **call_kwargs):
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      return _run(p, r, call_kwargs)

  return run, params, rest


def make_jit_value_and_grad(model, cfg, mesh: Mesh, *, return_logits: bool = False):
  """Returns a reusable jitted `value_and_grad` over `nnx.Param` with optional logits aux output."""
  view = nnx.merge(*nnx.split(model), copy=True)
  nnx.pop(view, nnx.RngState, nnx.RngCount)
  graphdef, params, rest = nnx.split(view, nnx.Param, ...)

  @jax.jit
  def _step(p, r, ids, pos, seg, targets):
    def loss_fn(p_inner):
      logits = nnx.merge(graphdef, p_inner, r, copy=True)(
          decoder_input_tokens=ids,
          decoder_positions=pos,
          decoder_segment_ids=seg,
          enable_dropout=False,
      )
      loss = optax.softmax_cross_entropy_with_integer_labels(logits, targets).mean()
      return (loss, logits) if return_logits else loss

    return jax.value_and_grad(loss_fn, has_aux=return_logits)(p)

  def run(ids, pos, seg, targets, p=params, r=rest):
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      return _step(p, r, ids, pos, seg, targets)

  return run, params, rest


def _make_attention(cfg, mesh: Mesh, seq: int, **overrides) -> Attention:
  """Constructs a Flint-configured `Attention` module with optional overrides."""
  kwargs = {
      "config": cfg,
      "num_query_heads": Q_HEADS,
      "num_kv_heads": KV_HEADS,
      "head_dim": HEAD_DIM,
      "max_target_length": cfg.max_target_length,
      "max_prefill_predict_length": cfg.max_prefill_predict_length,
      "attention_kernel": "dot_product",
      "inputs_q_shape": (1, seq, EMB),
      "inputs_kv_shape": (1, seq, EMB),
      "mesh": mesh,
      "dtype": jnp.float32,
      "weight_dtype": jnp.float32,
      "float32_qk_product": True,
      "float32_logits": True,
      "use_bias_in_projections": False,
      "attention_type": AttentionType.GLOBAL,
      "sliding_window_size": None,
      "query_pre_attn_scalar": HEAD_DIM**-0.5,
      "use_qk_norm": True,
      "qk_norm_scale_in_fp32": True,
      "sinks_dtype": jnp.float32,
      "is_nope_layer": True,
      "model_mode": MODEL_MODE_TRAIN,
      "rngs": nnx.Rngs(params=0, dropout=1),
  }
  kwargs.update(overrides)
  return Attention(**kwargs)


def _collect_jaxpr_primitives(jaxpr) -> set[str]:
  """Collects primitive names recursively across a jaxpr and its nested subjaxprs."""
  names: set[str] = set()
  stack = [jaxpr]
  while stack:
    cur = stack.pop()
    cur = getattr(cur, "jaxpr", cur)
    for eqn in cur.eqns:
      names.add(eqn.primitive.name)
      for val in eqn.params.values():
        items = val if isinstance(val, (tuple, list)) else (val,)
        stack.extend(item for item in items if hasattr(item, "eqns") or hasattr(item, "jaxpr"))
  return names


def _trace_mode_primitives(
    model, cfg, mesh: Mesh, model_mode: str, kw: dict[str, typing.Any], rest_override=None
) -> set[str]:
  """Traces `model` in `model_mode` without compiling and returns all nested jaxpr primitive names."""
  view = nnx.merge(*nnx.split(model), copy=True)
  nnx.pop(view, nnx.RngState, nnx.RngCount)
  graphdef, params, rest = nnx.split(view, nnx.Param, ...)
  if rest_override is not None:
    rest = rest_override
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    jaxpr = jax.make_jaxpr(
        lambda p, r, call_kw: nnx.merge(graphdef, p, r, copy=True)(**call_kw, enable_dropout=False, model_mode=model_mode)
    )(params, rest, kw)
  return _collect_jaxpr_primitives(jaxpr)


def _read_distill_unsupported_offload_blocks() -> set[str]:
  """Reads `_UNSUPPORTED_TEACHER_OFFLOAD_DECODER_BLOCKS` via AST so pre-train CI need not import `tunix`."""
  source = (
      importlib.resources.files("maxtext")
      .joinpath("trainers/post_train/distillation/train_distill.py")
      .read_text(encoding="utf-8")
  )
  tree = ast.parse(source)
  for node in tree.body:
    if isinstance(node, ast.Assign):
      if any(isinstance(t, ast.Name) and t.id == "_UNSUPPORTED_TEACHER_OFFLOAD_DECODER_BLOCKS" for t in node.targets):
        if isinstance(node.value, ast.Call) and node.value.args:
          return set(ast.literal_eval(node.value.args[0]))
        return set(ast.literal_eval(node.value))
  raise AssertionError("_UNSUPPORTED_TEACHER_OFFLOAD_DECODER_BLOCKS not found in train_distill.py")


class FlintConfigAndScheduleTest(unittest.TestCase):
  """Tests Flint layer schedule, scan layout, FLOPs, alias parity, and config/offload guards."""

  def test_layer_schedule_and_scan_layout(self):
    self.assertIs(flint.is_full_attention_layer, flint_layout.is_full_attention_layer)
    self.assertIs(flint.is_moe_layer, flint_layout.is_moe_layer)
    self.assertIs(flint.scan_layout, flint_layout.scan_layout)

    def stub(num_layers: int, cycle: int = 4, num_experts: int = 256, first_dense: int = 2):
      return types.SimpleNamespace(
          first_num_dense_layers=first_dense,
          inhomogeneous_layer_cycle_interval=cycle,
          num_decoder_layers=num_layers,
          num_experts=num_experts,
      )

    for num_layers in (1, 2, 3, 5, 6, 7, 9, 10, 13, 49):
      cfg = stub(num_layers)
      for i in range(num_layers):
        expected_full = i < 2 or i == num_layers - 1 or (i - 2) % 4 == 3
        self.assertEqual(flint.is_full_attention_layer(i, cfg), expected_full, f"N={num_layers} layer {i}")
        self.assertEqual(flint.is_moe_layer(i, cfg), i >= 2, f"N={num_layers} layer {i}")

      num_prefix, num_blocks, rem_start = flint.scan_layout(cfg)
      self.assertEqual(rem_start, num_prefix + num_blocks * 4)
      for b in range(num_blocks):
        for sub_id in range(4):
          lyr = num_prefix + b * 4 + sub_id
          self.assertEqual(flint.is_full_attention_layer(lyr, cfg), sub_id == 3, f"N={num_layers} scanned lyr {lyr}")
          self.assertTrue(flint.is_moe_layer(lyr, cfg), f"N={num_layers} scanned lyr {lyr}")

    self.assertEqual(flint.scan_layout(stub(49)), (2, 11, 46))
    self.assertEqual(flint.scan_layout(stub(13)), (2, 2, 10))
    self.assertEqual(flint.scan_layout(stub(7)), (2, 1, 6))
    self.assertEqual(flint.scan_layout(stub(6)), (2, 1, 6))
    self.assertEqual(flint.scan_layout(stub(1)), (1, 0, 1))
    self.assertEqual(flint.scan_layout(stub(4, cycle=0)), (4, 0, 4))
    self.assertEqual(flint.scan_layout(stub(4, cycle=-1)), (4, 0, 4))
    self.assertTrue(all(flint.is_full_attention_layer(i, stub(4, cycle=0)) for i in range(4)))
    self.assertEqual(flint.scan_layout(stub(6, num_experts=1)), (6, 0, 6))
    self.assertFalse(any(flint.is_moe_layer(i, stub(6, num_experts=1)) for i in range(6)))

    cfg49 = stub(49)
    full_indices = [i for i in range(49) if flint.is_full_attention_layer(i, cfg49)]
    self.assertEqual(full_indices, [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48])

  def test_flops_calculation_full_proxy_short_seq_and_n1(self):
    cases = (
        (49, 4096, 4, 14, 35, 2, 47),
        (13, 4096, 4, 5, 8, 2, 11),
        (13, 128, 4, 5, 8, 2, 11),  # max_target_length < sliding_window_size=513
        (1, 256, 4, 1, 0, 1, 0),
        (4, 1024, 0, 4, 0, 2, 2),  # cycle=0: all global, no ZeroDivisionError
    )
    for num_layers, seq, cycle, exp_global, exp_local, exp_dense, exp_moe in cases:
      cfg = pyconfig.initialize(
          ["", BASE_CONFIG],
          model_name="flint-v1.1",
          override_model_config=True,
          base_num_decoder_layers=num_layers,
          inhomogeneous_layer_cycle_interval=cycle,
          per_device_batch_size=2,
          max_target_length=seq,
          skip_jax_distributed_system=True,
          hardware="cpu",
      )
      self.assertEqual(maxtext_utils.get_dense_moe_layers(cfg), (exp_dense, exp_moe))
      total_tflops, learnable_tflops, attn_tflops = maxtext_utils.calculate_tflops_training_per_device(cfg, log=False)
      self.assertAlmostEqual(total_tflops, attn_tflops + learnable_tflops, places=6)

      b, d = cfg.per_device_batch_size, cfg.emb_dim
      q, kv, hd = cfg.num_query_heads, cfg.num_kv_heads, cfg.head_dim
      w = min(cfg.sliding_window_size, seq)

      expected_global_attn = 2 * b * (seq**2) * q * hd * exp_global
      expected_local_attn = 4 * b * (seq * w - 0.5 * w**2) * q * hd * exp_local
      expected_attn_tflops = (expected_global_attn + expected_local_attn) * 3 / 1e12

      qkv_proj = 2 * b * seq * d * (q + 2 * kv) * hd
      o_proj = 2 * b * seq * d * q * hd
      dense_ffn = 6 * b * seq * d * cfg.mlp_dim * exp_dense
      gate_ffn = 2 * b * seq * d * cfg.num_experts
      shared_ffn = 6 * b * seq * d * (cfg.shared_experts * cfg.moe_mlp_dim)
      routed_ffn = 6 * b * seq * d * cfg.moe_mlp_dim * cfg.num_experts_per_tok
      moe_ffn = (gate_ffn + shared_ffn + routed_ffn) * exp_moe
      lm_head = 2 * b * seq * d * cfg.vocab_size
      expected_learnable_tflops = ((qkv_proj + o_proj) * num_layers + dense_ffn + moe_ffn + lm_head) * 3 / 1e12

      self.assertAlmostEqual(attn_tflops, expected_attn_tflops, places=6)
      self.assertAlmostEqual(learnable_tflops, expected_learnable_tflops, places=6)

  def test_flint_40b_alias_matches_flint_v1_1_all_yaml_keys(self):
    """`flint-40b` and `flint-v1.1` share all 35 non-tokenizer YAML keys and initialize cleanly."""
    model_names = set(typing.get_args(config_types.ModelName))
    self.assertIn("flint-40b", model_names)
    self.assertIn("flint-v1.1", model_names)

    with open(os.path.join(MAXTEXT_CONFIGS_DIR, "models", "flint-40b.yml"), encoding="utf-8") as f:
      raw_v1 = yaml.safe_load(f)
    with open(os.path.join(MAXTEXT_CONFIGS_DIR, "models", "flint-v1.1.yml"), encoding="utf-8") as f:
      raw_v11 = yaml.safe_load(f)
    self.assertEqual(len(raw_v1), 36)
    self.assertEqual(raw_v1.pop("tokenizer_path"), "RecursiveSI/flint")
    self.assertEqual(raw_v11.pop("tokenizer_path"), "RecursiveSI/flint-v1.1")
    self.assertEqual(raw_v1, raw_v11)

    cfg_v1 = pyconfig.initialize(
        ["", BASE_CONFIG], model_name="flint-40b", skip_jax_distributed_system=True, hardware="cpu"
    )
    cfg_v11 = pyconfig.initialize(
        ["", BASE_CONFIG], model_name="flint-v1.1", skip_jax_distributed_system=True, hardware="cpu"
    )
    self.assertEqual(cfg_v1.tokenizer_path, "RecursiveSI/flint")
    self.assertEqual(cfg_v11.tokenizer_path, "RecursiveSI/flint-v1.1")

  def test_config_and_offload_guards(self):
    # Pipeline parallelism rejected in MaxTextConfig, RLConfig, and NNXDecoder.
    rl_base = {
        "model_name": "flint-v1.1",
        "tokenizer_path": "RecursiveSI/flint-v1.1",
        "decoder_block": config_types.DecoderBlockType.FLINT,
        "num_experts": EXPERTS,
    }
    with self.assertRaisesRegex(ValueError, "flint does not support pipeline parallelism"):
      make_config(ici_pipeline_parallelism=2, remat_policy="full")
    with self.assertRaisesRegex(ValueError, "flint does not support pipeline parallelism"):
      config_types.RLConfig(**rl_base, ici_pipeline_parallelism=2)
    cfg = make_config()
    mesh = make_single_mesh(cfg)
    pp_cfg = cfg.replace(using_pipeline_parallelism=True)
    with self.assertRaisesRegex(ValueError, "flint does not support pipeline parallelism"):
      nnx_decoders.NNXDecoder(pp_cfg, mesh=mesh, rngs=nnx.Rngs(0))

    # MTP and parameter_memory_host_offload rejected across MaxTextConfig, RLConfig, and NNXDecoder.
    with self.assertRaisesRegex(ValueError, "flint does not support multi-token prediction"):
      make_config(mtp_num_layers=1)
    with self.assertRaisesRegex(ValueError, "flint does not support multi-token prediction"):
      config_types.RLConfig(**rl_base, mtp_num_layers=1)
    with self.assertRaisesRegex(ValueError, "flint does not support parameter_memory_host_offload"):
      make_config(parameter_memory_host_offload=True)
    with self.assertRaisesRegex(ValueError, "flint does not support parameter_memory_host_offload"):
      config_types.RLConfig(**rl_base, parameter_memory_host_offload=True)
    with self.assertRaisesRegex(ValueError, "flint does not support parameter_memory_host_offload"):
      nnx_decoders.NNXDecoder(cfg.replace(parameter_memory_host_offload=True), mesh=mesh, rngs=nnx.Rngs(0))
    for scan_layers, expected_cls in (
        (False, flint.FlintDecoderLayer),
        (True, flint.FlintScannableBlock),
    ):
      decoder_stub = types.SimpleNamespace(config=cfg.replace(scan_layers=scan_layers))
      self.assertEqual(nnx_decoders.NNXDecoder.get_decoder_layers(decoder_stub), [expected_cls])

    # Explicit sharding requires sparse_matmul=True for MoE Flint, allows sparse_matmul=True and dense-only.
    with self.assertRaisesRegex(ValueError, "requires `sparse_matmul=True`"):
      make_config(shard_mode=ShardMode.EXPLICIT.value, sparse_matmul=False)
    with self.assertRaisesRegex(ValueError, "requires `sparse_matmul=True`"):
      config_types.RLConfig(**rl_base, shard_mode=ShardMode.EXPLICIT.value, sparse_matmul=False)
    self.assertEqual(make_config(shard_mode=ShardMode.EXPLICIT.value, sparse_matmul=True).shard_mode, ShardMode.EXPLICIT)
    self.assertEqual(make_config(shard_mode=ShardMode.EXPLICIT.value, sparse_matmul=False, num_experts=1).num_experts, 1)

    # Distillation teacher offload denylist includes "flint".
    self.assertIn("flint", _read_distill_unsupported_offload_blocks())


class FlintSharedLayerContractsTest(unittest.TestCase):
  """Tests shared `RMSNorm`/`Attention` opt-in flags, defaults, guards, and `FlintDecoderLayer` contracts."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.cfg = make_config()
    cls.mesh = make_single_mesh(cls.cfg)

  def test_rmsnorm_scale_in_fp32_contracts_and_guard(self):
    rng = np.random.RandomState(7)
    x_np = rng.randn(2, 6, EMB).astype(np.float32) * 3.0
    w_np = rng.randn(EMB).astype(np.float32) * 5.0 + 10.0

    # Default scale_in_fp32 is False.
    norm_default = RMSNorm(
        num_features=EMB, dtype=jnp.bfloat16, weight_dtype=jnp.bfloat16, epsilon=1e-6, rngs=nnx.Rngs(0)
    )
    self.assertFalse(norm_default.scale_in_fp32)
    norm_default.scale.set_value(jnp.asarray(w_np, dtype=jnp.bfloat16))

    norm_fp32_scale = RMSNorm(
        num_features=EMB,
        dtype=jnp.bfloat16,
        weight_dtype=jnp.bfloat16,
        epsilon=1e-6,
        scale_in_fp32=True,
        rngs=nnx.Rngs(0),
    )
    norm_fp32_scale.scale.set_value(jnp.asarray(w_np, dtype=jnp.bfloat16))

    x_bf16 = jnp.asarray(x_np, dtype=jnp.bfloat16)
    w_bf16 = jnp.asarray(w_np, dtype=jnp.bfloat16)
    x_f32 = x_bf16.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + 1e-6)
    expected_fp32_scale = (x_f32 * inv_rms * w_bf16.astype(jnp.float32)).astype(jnp.bfloat16)
    expected_bf16_scale = (x_f32 * inv_rms).astype(jnp.bfloat16) * w_bf16

    out_default = norm_default(x_bf16)
    out_fp32_scale = norm_fp32_scale(x_bf16)
    self.assertEqual(out_fp32_scale.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        np.asarray(out_fp32_scale, np.float32), np.asarray(expected_fp32_scale, np.float32), atol=1e-2
    )
    np.testing.assert_allclose(
        np.asarray(out_default, np.float32), np.asarray(expected_bf16_scale, np.float32), atol=1e-2
    )
    self.assertGreater(float(jnp.max(jnp.abs(out_fp32_scale.astype(jnp.float32) - out_default.astype(jnp.float32)))), 0.0)

    # Mixed weight_dtype=bfloat16, dtype=float32 preserves float32 output.
    norm_mixed = RMSNorm(
        num_features=EMB,
        dtype=jnp.float32,
        weight_dtype=jnp.bfloat16,
        epsilon=1e-6,
        scale_in_fp32=True,
        rngs=nnx.Rngs(0),
    )
    norm_mixed.scale.set_value(w_bf16)
    x_in_f32 = jnp.asarray(x_np, dtype=jnp.float32)
    out_mixed = norm_mixed(x_in_f32)
    expected_mixed = (
        x_in_f32 * jax.lax.rsqrt(jnp.mean(x_in_f32**2, axis=-1, keepdims=True) + 1e-6) * w_bf16.astype(jnp.float32)
    )
    self.assertEqual(out_mixed.dtype, jnp.float32)
    np.testing.assert_allclose(np.asarray(out_mixed), np.asarray(expected_mixed), atol=1e-5, rtol=1e-5)

    # defer_scale_grad_allreduce + scale_in_fp32=True raises ValueError.
    norm_deferred = RMSNorm(
        num_features=EMB,
        dtype=jnp.bfloat16,
        weight_dtype=jnp.bfloat16,
        epsilon=1e-6,
        scale_in_fp32=True,
        defer_scale_grad_allreduce=True,
        mesh=self.mesh,
        rngs=nnx.Rngs(0),
    )
    with self.assertRaisesRegex(ValueError, "scale_in_fp32==False"):
      norm_deferred(x_bf16)

  def test_attention_sinks_dtype_nope_rope_and_fused_qkv_guard(self):
    seq = 6  # > SWA_WINDOW=3
    # Build abstractly when only inspecting attribute defaults and dtypes (invoke outside jax.set_mesh).
    with nn_partitioning.axis_rules(self.cfg.logical_axis_rules):
      attn_default = nnx.eval_shape(
          lambda: _make_attention(
              self.cfg,
              self.mesh,
              seq,
              dtype=jnp.bfloat16,
              weight_dtype=jnp.bfloat16,
              qk_norm_scale_in_fp32=False,
              sinks_dtype=None,
          )
      )
      attn_fp32_sinks = nnx.eval_shape(
          lambda: _make_attention(
              self.cfg,
              self.mesh,
              seq,
              dtype=jnp.bfloat16,
              weight_dtype=jnp.bfloat16,
              qk_norm_scale_in_fp32=True,
              sinks_dtype=jnp.float32,
          )
      )
    self.assertFalse(attn_default.query_norm.scale_in_fp32)
    self.assertFalse(attn_default.key_norm.scale_in_fp32)
    self.assertEqual(attn_default.sinks.dtype, jnp.bfloat16)
    self.assertTrue(attn_fp32_sinks.query_norm.scale_in_fp32)
    self.assertTrue(attn_fp32_sinks.key_norm.scale_in_fp32)
    self.assertEqual(attn_fp32_sinks.sinks.dtype, jnp.float32)

    # _try_fused_qkv_kernel raises NotImplementedError when qk_norm_scale_in_fp32=True.
    cfg_fused = make_config(use_fused_qkv_kernel=True)
    with nn_partitioning.axis_rules(cfg_fused.logical_axis_rules):
      attn_fused = nnx.eval_shape(
          lambda: _make_attention(
              cfg_fused,
              self.mesh,
              seq,
              attention_type=AttentionType.LOCAL_SLIDING,
              sliding_window_size=SWA_WINDOW,
              is_nope_layer=False,
              qk_norm_scale_in_fp32=True,
          )
      )
    x = jnp.asarray(np.random.RandomState(11).randn(1, seq, EMB).astype(np.float32))
    pos = jnp.arange(seq, dtype=jnp.int32)[None]
    seg = jnp.ones((1, seq), dtype=jnp.int32)
    with self.assertRaisesRegex(NotImplementedError, "use_fused_qkv_kernel requires self-attention"):
      attn_fused._try_fused_qkv_kernel(  # pylint: disable=protected-access
          x, x, pos, ("activation_batch", "activation_length", "activation_embed"), MODEL_MODE_TRAIN, False
      )

    # Full+NoPE is position-invariant; SWA+RoPE depends on relative positions; sinks affect outputs.
    for is_full in (True, False):
      attn = _make_attention(
          self.cfg,
          self.mesh,
          seq,
          attention_type=AttentionType.GLOBAL if is_full else AttentionType.LOCAL_SLIDING,
          sliding_window_size=None if is_full else SWA_WINDOW,
          is_nope_layer=is_full,
      )
      attn.sinks.set_value(jnp.asarray(np.random.RandomState(12).randn(Q_HEADS) * 0.5, jnp.float32))
      nnx.pop(attn, nnx.RngState, nnx.RngCount)
      gd, params, rest = nnx.split(attn, nnx.Param, ...)

      @jax.jit
      def _run_attn(p, r, pos_in, graphdef=gd):
        return nnx.merge(graphdef, p, r, copy=True)(
            x, x, pos_in, decoder_segment_ids=seg, deterministic=True, model_mode=MODEL_MODE_TRAIN
        )[0]

      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(self.cfg.logical_axis_rules):
        out = _run_attn(params, rest, pos)
        out_scaled = _run_attn(params, rest, pos * 3)
        params["sinks"].set_value(params["sinks"].get_value() + 3.0)
        out_sink = _run_attn(params, rest, pos)
      if is_full:
        np.testing.assert_allclose(np.asarray(out_scaled), np.asarray(out), atol=1e-6, rtol=0.0)
      else:
        self.assertGreater(float(jnp.max(jnp.abs(out_scaled - out))), 1e-3)
      self.assertGreater(float(jnp.max(jnp.abs(out_sink - out))), 1e-2)

  def test_decoder_layer_bf16_dtypes_and_sparse_vs_dense_moe(self):
    cfg_bf16 = make_config(dtype="bfloat16", weight_dtype="bfloat16")
    with nn_partitioning.axis_rules(cfg_bf16.logical_axis_rules):
      layer_bf16 = nnx.eval_shape(
          lambda: flint.FlintDecoderLayer(cfg_bf16, mesh=self.mesh, layer_idx=1, rngs=nnx.Rngs(0))
      )
    self.assertEqual(layer_bf16.self_attention.sinks.dtype, jnp.float32)
    self.assertTrue(layer_bf16.self_attention.query_norm.scale_in_fp32)
    self.assertEqual(layer_bf16.moe_block.MoeBlock_0.gate.kernel.dtype, jnp.bfloat16)

    # Starved-expert case (seq=2 < EXPERTS=4) on SWA+RoPE MoE layer 1: sparse_matmul=True matches dense fallback.
    cfg_dense = make_config(sparse_matmul=False)
    cfg_sparse = make_config(sparse_matmul=True)
    x = jnp.asarray(np.random.RandomState(19).randn(1, 2, EMB).astype(np.float32))
    pos = jnp.arange(2, dtype=jnp.int32)[None]
    seg = jnp.ones((1, 2), dtype=jnp.int32)

    def _run_layer(cfg):
      lyr = flint.FlintDecoderLayer(cfg, mesh=self.mesh, layer_idx=1, rngs=nnx.Rngs(1))
      nnx.pop(lyr, nnx.RngState, nnx.RngCount)
      gd, params, rest = nnx.split(lyr, nnx.Param, ...)

      @jax.jit
      def _step(p, r):
        return nnx.merge(gd, p, r, copy=True)(
            x, decoder_segment_ids=seg, decoder_positions=pos, deterministic=True, model_mode=MODEL_MODE_TRAIN
        )[0]

      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        return _step(params, rest)

    np.testing.assert_allclose(
        np.asarray(_run_layer(cfg_sparse)), np.asarray(_run_layer(cfg_dense)), atol=1e-5, rtol=1e-5
    )


class FlintScanAndInvariantsTest(unittest.TestCase):
  """Tests small-N/zero-block scan parity, `param_scan_axis=0`, padding/packing, KV-cache, and routing."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.cfg_u = make_config(scan_layers=False)
    cls.cfg_s = make_config(scan_layers=True)
    cls.mesh = make_single_mesh(cls.cfg_u)
    cls.mu = build_random_unscanned(cls.cfg_u, cls.mesh, seed=20)
    cls.ms = build_scanned_from_unscanned(cls.mu, cls.cfg_s, cls.mesh)
    cls.run_u, cls.params_u, cls.rest_u = make_jit_forward(cls.mu, cls.cfg_u, cls.mesh)
    cls.run_u = staticmethod(cls.run_u)
    cls.run_s = staticmethod(make_jit_forward(cls.ms, cls.cfg_s, cls.mesh)[0])
    cls._pad_runner = None

  @classmethod
  def tearDownClass(cls):
    cls.mu = cls.ms = cls.params_u = cls.rest_u = cls._pad_runner = None
    super().tearDownClass()

  @classmethod
  def _get_pad_runner(cls) -> typing.Callable[..., typing.Any]:
    runner = cls._pad_runner
    if runner is None:
      cfg_pad = cls.cfg_s.replace(per_device_batch_size=2, moe_exclude_padding_from_routing=True)
      runner, _, _ = make_jit_forward(build_scanned_from_unscanned(cls.mu, cfg_pad, cls.mesh), cfg_pad, cls.mesh)
      cls._pad_runner = runner
    return runner

  def _assert_scan_parity(self, num_layers: int, extra: dict[str, typing.Any], ids, pos, seg):
    """Checks scanned-vs-unscanned forward parity for a given layer count and config override."""
    cfg_u = self.cfg_u.replace(num_decoder_layers=num_layers, **extra)
    cfg_s = cfg_u.replace(scan_layers=True)
    mu = build_random_unscanned(cfg_u, self.mesh, seed=50 + num_layers)
    ms = build_scanned_from_unscanned(mu, cfg_s, self.mesh)
    run_u, _, _ = make_jit_forward(mu, cfg_u, self.mesh)
    run_s, _, _ = make_jit_forward(ms, cfg_s, self.mesh)
    out_u = run_u(decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg)
    out_s = run_s(decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out_s))))
    np.testing.assert_allclose(
        np.asarray(out_s), np.asarray(out_u), atol=1e-5, rtol=1e-5, err_msg=f"N={num_layers} {extra}"
    )

  def test_small_n_zero_block_and_param_scan_axis_parity(self):
    # Shared seq=6 matches `test_kv_cache_prefill_and_ar_matches_full_forward` so `self.run_u` compiles once.
    ids = jnp.asarray(np.random.RandomState(41).randint(0, VOCAB, (1, 6)), jnp.int32)
    pos = jnp.arange(6, dtype=jnp.int32)[None]
    seg = jnp.ones((1, 6), dtype=jnp.int32)

    # Reuse the shared `(1, 1, 3)` models for `param_scan_axis=1` and `self.mu`/`self.run_u` for `axis=0`.
    ref_u = self.run_u(decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg)
    ref_s = self.run_s(decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg)
    self.assertTrue(bool(jnp.all(jnp.isfinite(ref_s))))
    np.testing.assert_allclose(np.asarray(ref_s), np.asarray(ref_u), atol=1e-5, rtol=1e-5, err_msg="N=4 axis=1")

    cfg_ax0 = self.cfg_u.replace(scan_layers=True, param_scan_axis=0)
    run_ax0, _, _ = make_jit_forward(build_scanned_from_unscanned(self.mu, cfg_ax0, self.mesh), cfg_ax0, self.mesh)
    out_ax0 = run_ax0(decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out_ax0))))
    np.testing.assert_allclose(np.asarray(out_ax0), np.asarray(ref_u), atol=1e-5, rtol=1e-5, err_msg="N=4 axis=0")

    # Keep one zero-block case `(3, cycle=3) -> (1, 0, 1)` ([SWA, Full] MoE tail) on PR runs; remaining
    # shape variants live in `test_small_n_extended_layouts_parity` under `scheduled_only`.
    self._assert_scan_parity(3, {"inhomogeneous_layer_cycle_interval": 3}, ids[:, :4], pos[:, :4], seg[:, :4])

  # Scheduled-only secondary shape variants `(1, {})`, `(5, {})`, and `(2, cycle=0)`; PR runs cover
  # `(1, 1, 3)` axis=0/1 and zero-block `(3, cycle=3)` in `test_small_n_zero_block_and_param_scan_axis_parity`
  # (and `num_experts=1` scanned in `test_router_replay_and_return_routed_experts_contract`).
  @pytest.mark.scheduled_only
  def test_small_n_extended_layouts_parity(self):
    ids4 = jnp.asarray(np.random.RandomState(41).randint(0, VOCAB, (1, 4)), jnp.int32)
    pos4 = jnp.arange(4, dtype=jnp.int32)[None]
    seg4 = jnp.ones((1, 4), dtype=jnp.int32)
    for num_layers, extra in (
        (1, {}),
        (5, {}),
        (2, {"inhomogeneous_layer_cycle_interval": 0}),
    ):
      self._assert_scan_parity(num_layers, extra, ids4, pos4, seg4)

  def test_padded_batch_invariance_and_packed_documents(self):
    run_pad = self._get_pad_runner()
    rng = np.random.RandomState(77)
    doc1 = rng.randint(1, VOCAB, (4,), dtype=np.int32)
    doc2 = rng.randint(1, VOCAB, (4,), dtype=np.int32)
    doc3 = rng.randint(1, VOCAB, (6,), dtype=np.int32)
    # Row 0: two packed docs + padding. Row 1: single right-padded doc (> SWA_WINDOW=3).
    ids_a = np.stack(
        [
            np.concatenate([doc1, doc2, rng.randint(1, VOCAB, (2,), dtype=np.int32)]),
            np.concatenate([doc3, rng.randint(1, VOCAB, (4,), dtype=np.int32)]),
        ]
    )
    ids_b = ids_a.copy()
    ids_b[0, :4] = (doc1 + 7) % VOCAB
    ids_b[0, 8:] = (ids_a[0, 8:] + 13) % VOCAB
    ids_b[1, 6:] = (ids_a[1, 6:] + 13) % VOCAB
    seg = jnp.asarray([[1] * 4 + [2] * 4 + [0] * 2, [1] * 6 + [0] * 4], dtype=jnp.int32)
    pos = jnp.asarray([[0, 1, 2, 3, 0, 1, 2, 3, 0, 0], list(range(6)) + [0] * 4], dtype=jnp.int32)
    out_a = run_pad(decoder_input_tokens=jnp.asarray(ids_a), decoder_positions=pos, decoder_segment_ids=seg)
    out_b = run_pad(decoder_input_tokens=jnp.asarray(ids_b), decoder_positions=pos, decoder_segment_ids=seg)
    np.testing.assert_allclose(np.asarray(out_a[0, 4:8]), np.asarray(out_b[0, 4:8]), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(out_a[1, :6]), np.asarray(out_b[1, :6]), atol=1e-5, rtol=1e-5)

    # Compare both packed docs against a single batched unpadded forward pass (shape (2, 4)).
    pos4 = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None], (2, 4))
    ref_docs = run_pad(
        decoder_input_tokens=jnp.asarray(np.stack([doc1, doc2])),
        decoder_positions=pos4,
        decoder_segment_ids=jnp.ones((2, 4), dtype=jnp.int32),
    )
    np.testing.assert_allclose(np.asarray(out_a[0, :4]), np.asarray(ref_docs[0]), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(out_a[0, 4:8]), np.asarray(ref_docs[1]), atol=1e-5, rtol=1e-5)

  def test_kv_cache_prefill_and_ar_matches_full_forward(self):
    # Scanned `(1, 1, 3)` covers unrolled prefix, scanned SWA+Full cycle, and unrolled tail KV caches;
    # unscanned KV-cache parity stays covered on scheduled CI in `flint_vs_reference_test.py`.
    # `remat_policy="full"` also locks in `remat_train_only=True`: remat primitives are emitted in train mode
    # and omitted across both unrolled and scanned blocks during prefill and decode.
    total, prompt, pad = 6, 3, 4  # total > SWA_WINDOW=3; matches `test_small_n` `self.run_u` shape.
    ids = jnp.asarray(np.random.RandomState(88).randint(0, VOCAB, (1, total)), jnp.int32)
    ref_logits = self.run_u(
        decoder_input_tokens=ids,
        decoder_positions=jnp.arange(total, dtype=jnp.int32)[None],
        decoder_segment_ids=jnp.ones((1, total), dtype=jnp.int32),
    )
    ids_p = jnp.concatenate([ids[:, :prompt], jnp.zeros((1, pad - prompt), jnp.int32)], axis=1)
    pos_p = jnp.arange(pad, dtype=jnp.int32)[None]
    seg_p = (jnp.arange(pad) < prompt).astype(jnp.int32)[None]

    cfg_inf = make_config(scan_layers=True, remat_policy="full", max_prefill_predict_length=pad, max_target_length=16)
    m_inf = build_scanned_from_unscanned(self.mu, cfg_inf, self.mesh, model_mode=MODEL_MODE_PREFILL)
    run_prefill, p_inf, r_inf = make_jit_cached_step(m_inf, cfg_inf, self.mesh, MODEL_MODE_PREFILL)
    run_ar, _, _ = make_jit_cached_step(m_inf, cfg_inf, self.mesh, MODEL_MODE_AUTOREGRESSIVE)
    remat_prims = {"remat", "remat2", "checkpoint"}
    # Trace-only positive control confirming the jaxpr check catches remat primitives in train mode.
    cfg_tr = make_config(scan_layers=True, remat_policy="full")
    m_tr = build_scanned_from_unscanned(self.mu, cfg_tr, self.mesh, model_mode=MODEL_MODE_TRAIN)
    tr_prims = _trace_mode_primitives(
        m_tr,
        cfg_tr,
        self.mesh,
        MODEL_MODE_TRAIN,
        {"decoder_input_tokens": ids_p, "decoder_positions": pos_p, "decoder_segment_ids": seg_p},
    )
    self.assertTrue(tr_prims & remat_prims)

    prefill_prims = _trace_mode_primitives(
        m_inf,
        cfg_inf,
        self.mesh,
        MODEL_MODE_PREFILL,
        {"decoder_input_tokens": ids_p, "decoder_positions": pos_p, "decoder_segment_ids": seg_p},
        rest_override=r_inf,
    )
    self.assertFalse(prefill_prims & remat_prims, f"Unexpected remat in prefill: {prefill_prims & remat_prims}")
    logits_p, r_inf = run_prefill(
        p_inf, r_inf, decoder_input_tokens=ids_p, decoder_positions=pos_p, decoder_segment_ids=seg_p
    )
    np.testing.assert_allclose(np.asarray(logits_p[:, :prompt]), np.asarray(ref_logits[:, :prompt]), atol=1e-4, rtol=1e-4)
    ar_prims = _trace_mode_primitives(
        m_inf,
        cfg_inf,
        self.mesh,
        MODEL_MODE_AUTOREGRESSIVE,
        {
            "decoder_input_tokens": ids[:, prompt : prompt + 1],
            "decoder_positions": jnp.array([[prompt]], dtype=jnp.int32),
            "decoder_segment_ids": None,
        },
        rest_override=r_inf,
    )
    self.assertFalse(ar_prims & remat_prims, f"Unexpected remat in AR: {ar_prims & remat_prims}")
    for t in range(prompt, total):
      logits_t, r_inf = run_ar(
          p_inf,
          r_inf,
          decoder_input_tokens=ids[:, t : t + 1],
          decoder_positions=jnp.array([[t]], dtype=jnp.int32),
          decoder_segment_ids=None,
      )
      np.testing.assert_allclose(np.asarray(logits_t[:, 0]), np.asarray(ref_logits[:, t]), atol=1e-4, rtol=1e-4)

  def test_router_replay_and_return_routed_experts_contract(self):
    seq = 4
    ids = jnp.asarray(np.random.RandomState(91).randint(0, VOCAB, (1, seq)), jnp.int32)
    pos = jnp.arange(seq, dtype=jnp.int32)[None]
    seg = jnp.ones((1, seq), dtype=jnp.int32)

    orig_dense_matmul = moe.RoutedMoE.dense_matmul

    def _recording_dense_matmul(routed_self, inputs, gate_logits, *args, **kw):
      if routed_self.config.return_routed_experts:
        _, top_k = jax.lax.top_k(gate_logits.reshape(-1, routed_self.num_experts), routed_self.num_experts_per_tok)
        routed_self.selected_experts = nnx.Intermediate(top_k)
      return orig_dense_matmul(routed_self, inputs, gate_logits, *args, **kw)

    cfg_ru = self.cfg_u.replace(return_routed_experts=True)
    cfg_rs = self.cfg_s.replace(return_routed_experts=True)
    m_ru = build_scanned_from_unscanned(self.mu, cfg_ru, self.mesh)
    m_rs = build_scanned_from_unscanned(self.mu, cfg_rs, self.mesh)

    def _run_decoder_jit(mod, cfg):
      view = nnx.merge(*nnx.split(mod), copy=True)
      nnx.pop(view, nnx.RngState, nnx.RngCount)
      gd, params, rest = nnx.split(view, nnx.Param, ...)

      @jax.jit
      def _step(p, r):
        merged = nnx.merge(gd, p, r, copy=True)
        return merged.decoder(
            shared_embedding=merged.token_embedder,
            decoder_input_tokens=ids,
            decoder_positions=pos,
            decoder_segment_ids=seg,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )

      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        return _step(params, rest)

    with mock.patch.object(moe.RoutedMoE, "dense_matmul", _recording_dense_matmul):
      out_u = _run_decoder_jit(m_ru, cfg_ru)
      out_s = _run_decoder_jit(m_rs, cfg_rs)
      self.assertEqual(len(out_u), 4)
      self.assertEqual(len(out_s), 4)
      logits_u, _, _, idx_u = out_u
      _, _, _, idx_s = out_s
      self.assertEqual(idx_u.shape, (COMPACT_LAYERS, seq, TOPK))
      self.assertEqual(idx_s.shape, (COMPACT_LAYERS, seq, TOPK))
      np.testing.assert_array_equal(np.asarray(idx_s), np.asarray(idx_u))
      np.testing.assert_array_equal(np.asarray(idx_s[:FIRST_DENSE]), -1)
      self.assertTrue(bool(jnp.all((idx_s[FIRST_DENSE:] >= 0) & (idx_s[FIRST_DENSE:] < EXPERTS))))

      # Scanned return_routed_experts with external kv_caches fails fast before tracing layers (C01).
      with (
          jax.set_mesh(self.mesh),
          nn_partitioning.axis_rules(cfg_rs.logical_axis_rules),
          self.assertRaisesRegex(NotImplementedError, "return_routed_experts is not supported"),
      ):
        m_rs.decoder(
            shared_embedding=m_rs.token_embedder,
            decoder_input_tokens=ids,
            decoder_positions=pos,
            decoder_segment_ids=seg,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
            kv_caches=[None] * COMPACT_LAYERS,
        )

      # cycle=0 keeps all layers in prefix: prepend only first_num_dense_layers (1), not num_prefix_layers (2).
      cfg_c0 = self.cfg_s.replace(num_decoder_layers=2, inhomogeneous_layer_cycle_interval=0, return_routed_experts=True)
      out_c0 = _run_decoder_jit(build_random_unscanned(cfg_c0, self.mesh, seed=92), cfg_c0)
      self.assertEqual(len(out_c0), 4)
      idx_c0 = out_c0[3]
      self.assertEqual(idx_c0.shape, (2, seq, TOPK))
      np.testing.assert_array_equal(np.asarray(idx_c0[:FIRST_DENSE]), -1)
      self.assertTrue(bool(jnp.all((idx_c0[FIRST_DENSE:] >= 0) & (idx_c0[FIRST_DENSE:] < EXPERTS))))

      # Dense-only (num_experts=1) under scan_layers=True emits no selected_experts, returning the usual 3-tuple.
      cfg_d1 = self.cfg_s.replace(num_decoder_layers=2, num_experts=1, return_routed_experts=True)
      self.assertEqual(len(_run_decoder_jit(build_random_unscanned(cfg_d1, self.mesh, seed=93), cfg_d1)), 3)

    # Round-trip expert_indices into forced_routed_experts [B, S, N, K] + distinct forcing & -1 slot.
    forced_rt = jnp.transpose(idx_s, (1, 0, 2))[None]
    replayed_u = self.run_u(
        decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg, forced_routed_experts=forced_rt
    )
    replayed_s = self.run_s(
        decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg, forced_routed_experts=forced_rt
    )
    np.testing.assert_allclose(np.asarray(replayed_u), np.asarray(logits_u), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(replayed_s), np.asarray(replayed_u), atol=1e-5, rtol=1e-5)

    forced_alt = np.asarray(forced_rt).copy()
    forced_alt[:, :, FIRST_DENSE:, :] = (forced_alt[:, :, FIRST_DENSE:, :] + 2) % EXPERTS
    forced_alt[:, -1, FIRST_DENSE:, 1] = -1
    alt_u = self.run_u(
        decoder_input_tokens=ids,
        decoder_positions=pos,
        decoder_segment_ids=seg,
        forced_routed_experts=jnp.asarray(forced_alt),
    )
    alt_s = self.run_s(
        decoder_input_tokens=ids,
        decoder_positions=pos,
        decoder_segment_ids=seg,
        forced_routed_experts=jnp.asarray(forced_alt),
    )
    self.assertTrue(bool(jnp.all(jnp.isfinite(alt_s))))
    np.testing.assert_allclose(np.asarray(alt_s), np.asarray(alt_u), atol=1e-5, rtol=1e-5)
    self.assertGreater(float(jnp.max(jnp.abs(alt_s - replayed_s))), 1e-3)


class FlintGradAndShardingTest(unittest.TestCase):
  """Tests all-leaf scanned-vs-unscanned & remat grads with an unrolled tail, plus 4-device sharding."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.cfg_u = make_config(scan_layers=False, remat_policy="none")
    cls.mesh = make_single_mesh(cls.cfg_u)
    cls.mu = build_random_unscanned(cls.cfg_u, cls.mesh, seed=40)
    # Shared (bsz=2, seq=4) reference (> SWA_WINDOW=3, divisible by FSDP=2) compiled once for both tests.
    seq = 4
    rng = np.random.RandomState(55)
    cls.ids = jnp.asarray(rng.randint(0, VOCAB, (2, seq)), jnp.int32)
    cls.targets = jnp.asarray(rng.randint(0, VOCAB, (2, seq)), jnp.int32)
    cls.pos = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None], (2, seq))
    cls.seg = jnp.ones((2, seq), jnp.int32)
    vg_u, _, _ = make_jit_value_and_grad(cls.mu, cls.cfg_u, cls.mesh, return_logits=True)
    (cls.ref_loss, cls.ref_logits), ref_grads_u = vg_u(cls.ids, cls.pos, cls.seg, cls.targets)
    cls.ref_grad_map = {
        tuple(map(str, k)): np.asarray(jax.device_get(v.get_value())) for k, v in nnx.to_flat_state(ref_grads_u)
    }

  @classmethod
  def tearDownClass(cls):
    cls.mu = cls.ref_loss = cls.ref_logits = cls.ref_grad_map = None
    super().tearDownClass()

  def test_scanned_vs_unscanned_and_remat_all_leaf_grads_with_tail(self):
    # COMPACT_LAYERS=4 has scan_layout=(1, 1, 3), exercising remat backward through the unrolled tail (layer 3).
    cfg_none = self.cfg_u.replace(scan_layers=True, remat_policy="none")
    cfg_full = self.cfg_u.replace(scan_layers=True, remat_policy="full")
    ms_none = build_scanned_from_unscanned(self.mu, cfg_none, self.mesh)
    ms_full = build_scanned_from_unscanned(self.mu, cfg_full, self.mesh)

    vg_none, _, _ = make_jit_value_and_grad(ms_none, cfg_none, self.mesh)
    vg_full, _, _ = make_jit_value_and_grad(ms_full, cfg_full, self.mesh)
    loss_none, grads_none = vg_none(self.ids, self.pos, self.seg, self.targets)
    loss_full, grads_full = vg_full(self.ids, self.pos, self.seg, self.targets)

    np.testing.assert_allclose(np.asarray(loss_none), np.asarray(self.ref_loss), atol=1e-5)
    np.testing.assert_allclose(np.asarray(loss_full), np.asarray(loss_none), atol=1e-5)

    none_flat = list(nnx.to_flat_state(grads_none))
    expected_s = stack_unscanned_to_scanned_map(self.ref_grad_map, none_flat, cfg_none)
    for (p_n, g_n), (_, g_f) in zip(none_flat, nnx.to_flat_state(grads_full), strict=True):
      key = tuple(map(str, p_n))
      gn_val, gf_val = np.asarray(g_n.get_value()), np.asarray(g_f.get_value())
      self.assertTrue(np.all(np.isfinite(gn_val)), f"Non-finite grad at {key}")
      np.testing.assert_allclose(gn_val, expected_s[key], atol=1e-4, rtol=1e-4, err_msg=f"Scanned grad mismatch {key}")
      np.testing.assert_allclose(gf_val, gn_val, atol=1e-5, rtol=1e-4, err_msg=f"remat=full grad mismatch {key}")

  def test_multi_device_sharding_auto_and_explicit(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 JAX devices for 2x2 sharding test; found {jax.device_count()}")

    for shard_mode_str in (ShardMode.AUTO.value, ShardMode.EXPLICIT.value):
      cfg_sharded = make_config(
          scan_layers=True,
          per_device_batch_size=0.5,
          ici_fsdp_parallelism=2,
          ici_tensor_parallelism=2,
          shard_mode=shard_mode_str,
          sparse_matmul=True,
      )
      mesh_4 = maxtext_utils.get_mesh_from_config(cfg_sharded)
      m_sharded = build_scanned_from_unscanned(self.mu, cfg_sharded, mesh_4)
      run_sharded, _, _ = make_jit_forward(m_sharded, cfg_sharded, mesh_4)
      ids_in, pos_in, seg_in = self.ids, self.pos, self.seg
      if shard_mode_str == ShardMode.EXPLICIT.value:
        with jax.set_mesh(mesh_4), nn_partitioning.axis_rules(cfg_sharded.logical_axis_rules):
          tok_sharding = sharding.create_sharding(mesh_4, ("activation_batch", "activation_length"))
        ids_in = jax.device_put(ids_in, tok_sharding)
        pos_in = jax.device_put(pos_in, tok_sharding)
        seg_in = jax.device_put(seg_in, tok_sharding)
      out = jax.device_get(run_sharded(decoder_input_tokens=ids_in, decoder_positions=pos_in, decoder_segment_ids=seg_in))
      np.testing.assert_allclose(
          np.asarray(out), np.asarray(self.ref_logits), atol=2e-4, rtol=1e-4, err_msg=shard_mode_str
      )


if __name__ == "__main__":
  unittest.main()
