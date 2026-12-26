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
import re
import tempfile
import types
import typing
import unittest
from unittest import mock

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import numpy as np
import optax
import orbax.checkpoint as ocp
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
from maxtext.trainers.pre_train import train as train_lib
from maxtext.utils import gradient_accumulation, maxtext_utils, model_creation_utils, sharding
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
      if cfg.shard_mode == ShardMode.EXPLICIT:
        # optax.softmax_cross_entropy_with_integer_labels gathers along the vocab axis, which cannot stay sharded
        # under explicit mode; replicate only the vocab dimension here while keeping the model itself explicit.
        logits = sharding.maybe_shard_with_logical(
            logits, ("activation_batch", "activation_length", None), mesh, ShardMode.EXPLICIT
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

  # Scheduled-only: exercises bare `optax.adamw` + `ocp.StandardCheckpointer` rather than Flint-specific logic.
  # PR runs cover scanned grads in `test_scanned_vs_unscanned_and_remat_all_leaf_grads_with_tail` and weight
  # serialization round-trips in `flint_checkpoint_conversion_test.py`.
  @pytest.mark.scheduled_only
  def test_optax_adamw_midrun_standard_checkpointer_restore_and_no_retrace(self):
    """Verifies scanned mid-run `ocp.StandardCheckpointer` restore reproduces step-3 params & `opt_state` bit-exactly.

    Note: exercises bare `optax.adamw` and `ocp.StandardCheckpointer` directly with MaxText's own gradients
    (not MaxText's optimizer builder or `checkpointing.py` manager).
    """
    seq = 4
    rng = np.random.RandomState(83)
    ids = jnp.asarray(rng.randint(0, VOCAB, (1, seq)), jnp.int32)
    targets = jnp.asarray(rng.randint(0, VOCAB, (1, seq)), jnp.int32)
    pos = jnp.arange(seq, dtype=jnp.int32)[None]
    seg = jnp.ones((1, seq), dtype=jnp.int32)

    tx = optax.adamw(learning_rate=1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.1)
    view = nnx.merge(*nnx.split(self.ms), copy=True)
    nnx.pop(view, nnx.RngState, nnx.RngCount)
    graphdef, params, rest = nnx.split(view, nnx.Param, ...)
    rep = NamedSharding(self.mesh, PartitionSpec())
    params = jax.tree.map(lambda x: jax.device_put(x, rep), params)
    rest = jax.tree.map(lambda x: jax.device_put(x, rep), rest)
    opt_state = jax.tree.map(lambda x: jax.device_put(x, rep), tx.init(params))
    traces = []

    @jax.jit
    def train_step(p, r, o_state):
      traces.append(1)

      def loss_fn(q):
        logits = nnx.merge(graphdef, q, r, copy=True)(
            decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg, enable_dropout=False
        )
        return optax.softmax_cross_entropy_with_integer_labels(logits, targets).mean()

      loss, grads = jax.value_and_grad(loss_fn)(p)
      updates, new_o_state = tx.update(grads, o_state, p)
      return optax.apply_updates(p, updates), new_o_state, loss

    with tempfile.TemporaryDirectory() as tmpdir, ocp.StandardCheckpointer() as ckptr:
      ckpt_dir = os.path.join(tmpdir, "step_2")
      opt_leaves, opt_treedef, payload, loss = [], None, {}, jnp.array(0.0)
      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(self.cfg_s.logical_axis_rules):
        for step in range(1, 4):
          params, opt_state, loss = train_step(params, rest, opt_state)
          if step == 2:
            opt_leaves, opt_treedef = jax.tree_util.tree_flatten(opt_state)
            payload = {"params": nnx.to_pure_dict(params), "opt": {str(i): leaf for i, leaf in enumerate(opt_leaves)}}
            ckptr.save(ckpt_dir, payload)
            ckptr.wait_until_finished()

        restored = ckptr.restore(ckpt_dir, payload)
        params_r = nnx.state(nnx.merge(*nnx.split(self.ms), copy=True), nnx.Param)
        nnx.replace_by_pure_dict(params_r, restored["params"])
        params_r = jax.tree.map(lambda x: jax.device_put(x, rep), params_r)
        opt_leaves_r = [jax.device_put(restored["opt"][str(i)], rep) for i in range(len(opt_leaves))]
        opt_state_r = jax.tree_util.tree_unflatten(opt_treedef, opt_leaves_r)
        params_r3, opt_state_r3, loss_r3 = train_step(params_r, rest, opt_state_r)

    self.assertEqual(len(traces), 1, f"train_step retraced {len(traces)} times across steps and restore")
    np.testing.assert_array_equal(np.asarray(loss_r3), np.asarray(loss))
    for (k, v_ref), (_, v_res) in zip(nnx.to_flat_state(params), nnx.to_flat_state(params_r3), strict=True):
      np.testing.assert_array_equal(np.asarray(v_res.get_value()), np.asarray(v_ref.get_value()), err_msg=str(k))
    for idx, (o_ref, o_res) in enumerate(
        zip(jax.tree_util.tree_leaves(opt_state), jax.tree_util.tree_leaves(opt_state_r3), strict=True)
    ):
      np.testing.assert_array_equal(np.asarray(o_res), np.asarray(o_ref), err_msg=f"opt_state_r3 leaf {idx}")

  def test_boundary_token_ids_left_padding_and_mutation_sensitivity(self):
    # Shapes `(2, 10)` and `(2, 4)` match `test_padded_batch_invariance_and_packed_documents` (zero extra compiles).
    seq, valid = 10, 4  # valid > SWA_WINDOW=3
    body = np.random.RandomState(61).randint(1, VOCAB - 1, (valid,)).astype(np.int32)
    body[0], body[1], body[-1] = 0, VOCAB - 1, VOCAB - 1

    run_pad = self._get_pad_runner()
    pos4 = jnp.broadcast_to(jnp.arange(valid, dtype=jnp.int32)[None], (2, valid))
    ref = run_pad(
        decoder_input_tokens=jnp.asarray(np.stack([body, body])),
        decoder_positions=pos4,
        decoder_segment_ids=jnp.ones((2, valid), dtype=jnp.int32),
    )[0]

    ids = np.zeros((2, seq), dtype=np.int32)
    seg = np.zeros((2, seq), dtype=np.int32)
    pos = np.zeros((2, seq), dtype=np.int32)
    ids[0, :valid], seg[0, :valid], pos[0, :valid] = body, 1, np.arange(valid)
    ids[1, seq - valid :], seg[1, seq - valid :], pos[1, seq - valid :] = body, 1, np.arange(valid)
    ids[1, : seq - valid] = VOCAB - 1
    out = run_pad(
        decoder_input_tokens=jnp.asarray(ids), decoder_positions=jnp.asarray(pos), decoder_segment_ids=jnp.asarray(seg)
    )
    np.testing.assert_allclose(np.asarray(out[0, :valid]), np.asarray(ref), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(out[1, seq - valid :]), np.asarray(ref), atol=1e-4, rtol=1e-4)

    # Mutation sensitivity: reuse `self.run_u` at `(1, 6)` (shared with `test_small_n` and `test_kv_cache`).
    m_seq = 6
    m_kw = {
        "decoder_input_tokens": jnp.asarray(np.random.RandomState(63).randint(0, VOCAB, (1, m_seq)), jnp.int32),
        "decoder_positions": jnp.arange(m_seq, dtype=jnp.int32)[None],
        "decoder_segment_ids": jnp.ones((1, m_seq), jnp.int32),
    }
    params_u, rest_u = self.params_u, self.rest_u
    baseline = np.asarray(self.run_u(**m_kw))
    swa = params_u["decoder"]["layers_1"]
    full = params_u["decoder"]["layers_2"]
    targets_to_perturb = (
        ("sinks", swa["self_attention"]["sinks"]),
        ("query_norm.scale", full["self_attention"]["query_norm"]["scale"]),
        ("router gate.kernel", swa["moe_block"]["MoeBlock_0"]["gate"]["kernel"]),
        ("shared_experts.wo", full["moe_block"]["shared_experts"]["wo"]["kernel"]),
        ("decoder_norm.scale", params_u["decoder"]["decoder_norm"]["scale"]),
    )
    for name, var in targets_to_perturb:
      orig = var.get_value()
      try:
        var.set_value(orig + 0.5 * jnp.sign(orig + 1e-3))
        diff = float(np.max(np.abs(np.asarray(self.run_u(params_u, rest_u, **m_kw)) - baseline)))
      finally:
        var.set_value(orig)
      self.assertGreater(diff, 1e-2, f"Perturbing {name} did not change logits significantly")
    np.testing.assert_array_equal(np.asarray(self.run_u(params_u, rest_u, **m_kw)), baseline)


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
      vg_sharded, _, _ = make_jit_value_and_grad(m_sharded, cfg_sharded, mesh_4, return_logits=True)
      ids_in, pos_in, seg_in, tgt_in = self.ids, self.pos, self.seg, self.targets
      if shard_mode_str == ShardMode.EXPLICIT.value:
        with jax.set_mesh(mesh_4), nn_partitioning.axis_rules(cfg_sharded.logical_axis_rules):
          tok_sharding = sharding.create_sharding(mesh_4, ("activation_batch", "activation_length"))
        ids_in = jax.device_put(ids_in, tok_sharding)
        pos_in = jax.device_put(pos_in, tok_sharding)
        seg_in = jax.device_put(seg_in, tok_sharding)
        tgt_in = jax.device_put(tgt_in, tok_sharding)
      (loss_s, out), grads_s = vg_sharded(ids_in, pos_in, seg_in, tgt_in)
      np.testing.assert_allclose(
          np.asarray(jax.device_get(out)), np.asarray(self.ref_logits), atol=2e-4, rtol=1e-4, err_msg=shard_mode_str
      )
      np.testing.assert_allclose(
          float(jax.device_get(loss_s)), float(jax.device_get(self.ref_loss)), atol=1e-4, rtol=1e-4
      )
      s_flat = list(nnx.to_flat_state(grads_s))
      expected_s = stack_unscanned_to_scanned_map(self.ref_grad_map, s_flat, cfg_sharded)
      for path, var in s_flat:
        key = tuple(map(str, path))
        np.testing.assert_allclose(
            np.asarray(jax.device_get(var.get_value())),
            expected_s[key],
            atol=5e-4,
            rtol=5e-4,
            err_msg=f"Sharded grad mismatch ({shard_mode_str}) at {key}",
        )


def _assert_no_expert_axis_all_gather(
    test_case: unittest.TestCase,
    hlo_text: str,
    mesh_name: str,
    *,
    num_experts: int,
    bsz: int,
    seq: int,
    scan_layers: bool,
    param_scan_axis: int,
):
  """Verifies HLO emits collectives and never all-gathers any MoE expert tensor along its expert axis."""
  test_case.assertRegex(hlo_text, r"\b(all-gather|all-reduce|all-to-all)(?:-start)?\(")
  scanned_expert_axis = 1 if param_scan_axis == 0 else 0
  # Check 4D scanned expert tensors (if scan_layers) and 3D unrolled expert tensors (e.g. tail layers).
  checks = [(4, scanned_expert_axis), (3, 0)] if scan_layers else [(3, 0)]
  for line in hlo_text.splitlines():
    match = re.search(r"=\s*(.*?)\s+all-gather(-start)?\(", line)
    if not match:
      continue
    shapes = [tuple(int(d) for d in s.split(",") if d) for s in re.findall(r"\w+\[([\d,]*)\]", match.group(1))]
    out_shapes = shapes[len(shapes) // 2 :] if match.group(2) else shapes
    dm = re.search(r"dimensions=\{([\d,]+)\}", line)
    dims = {int(d) for d in dm.group(1).split(",")} if dm else set()
    is_expert_meta = "MoeBlock_0" in line and any(f"'{k}'" in line for k in ("wi_0", "wi_1", "wo"))
    for expected_ndim, expert_axis in checks:
      if expert_axis not in dims:
        continue
      is_expert_shape = any(
          len(s) == expected_ndim and s[expert_axis] == num_experts and s != (bsz, seq, EMB) for s in out_shapes
      )
      if is_expert_meta or is_expert_shape:
        test_case.fail(f"Expert axis {expert_axis} all-gathered under {mesh_name}: {line.strip()}")


def _assert_expert_entry_sharded(
    test_case: unittest.TestCase, params, *, ep: int, num_experts: int, scan_layers: bool, param_scan_axis: int
):
  """Asserts every `wi_0`/`wi_1`/`wo` leaf enters sharded along its expert axis."""
  checked = 0
  for path, var in nnx.to_flat_state(params):
    key = tuple(map(str, path))
    if key[-1] in ("wi_0", "wi_1", "wo") and "MoeBlock_0" in key:
      ax = 1 if (scan_layers and "scanned_blocks" in key and param_scan_axis == 0) else 0
      shard_shape = var.get_value().addressable_shards[0].data.shape
      test_case.assertEqual(shard_shape[ax], num_experts // ep, f"Entry shard mismatch at {key}: {shard_shape}")
      checked += 1
  test_case.assertGreater(checked, 0)


class FlintEpShardingTest(unittest.TestCase):
  """Tests EP×TP and FSDP×EP CPU sharding (HLO no-expert-all-gather + forward/grad parity)."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # num_experts=6 is distinct from bsz=2, seq=4, Q_HEADS=4, KV_HEADS=2, HEAD_DIM=8, EMB=32, and divisible by EP=2.
    cls.num_experts = 6
    cls.bsz = 2
    cls.seq = 4  # > SWA_WINDOW=3
    cls.cfg_u = make_config(
        base_num_decoder_layers=COMPACT_LAYERS, scan_layers=False, num_experts=cls.num_experts, sparse_matmul=False
    )
    cls.mesh = make_single_mesh(cls.cfg_u)
    cls.mu = build_random_unscanned(cls.cfg_u, cls.mesh, seed=84)
    rng = np.random.RandomState(85)
    cls.ids = jnp.asarray(rng.randint(0, VOCAB, (cls.bsz, cls.seq)), jnp.int32)
    cls.targets = jnp.asarray(rng.randint(0, VOCAB, (cls.bsz, cls.seq)), jnp.int32)
    cls.pos = jnp.broadcast_to(jnp.arange(cls.seq, dtype=jnp.int32)[None], (cls.bsz, cls.seq))
    cls.seg = jnp.ones((cls.bsz, cls.seq), jnp.int32)
    vg_u, _, _ = make_jit_value_and_grad(cls.mu, cls.cfg_u, cls.mesh, return_logits=True)
    (cls.ref_loss, cls.ref_logits), ref_grads = vg_u(cls.ids, cls.pos, cls.seg, cls.targets)
    cls.ref_grad_map = {
        tuple(map(str, k)): np.asarray(jax.device_get(v.get_value())) for k, v in nnx.to_flat_state(ref_grads)
    }

  @classmethod
  def tearDownClass(cls):
    cls.mu = cls.ref_loss = cls.ref_logits = cls.ref_grad_map = None
    super().tearDownClass()

  def _check_ep_case(self, mesh_name: str, *, scan_layers: bool, param_scan_axis: int, check_grads: bool, **mesh_kw):
    """Verifies entry sharding, no expert-axis all-gather, forward logits, and optional grads in one compile."""
    cfg = make_config(
        base_num_decoder_layers=COMPACT_LAYERS,
        scan_layers=scan_layers,
        param_scan_axis=param_scan_axis,
        num_experts=self.num_experts,
        per_device_batch_size=0.5,
        sparse_matmul=False,
        **mesh_kw,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    model = build_scanned_from_unscanned(self.mu, cfg, mesh)
    view = nnx.merge(*nnx.split(model), copy=True)
    nnx.pop(view, nnx.RngState, nnx.RngCount)
    graphdef, params, rest = nnx.split(view, nnx.Param, ...)
    _assert_expert_entry_sharded(
        self, params, ep=2, num_experts=self.num_experts, scan_layers=scan_layers, param_scan_axis=param_scan_axis
    )

    if check_grads:

      @jax.jit
      def step(p, r, ids, pos, seg, targets):
        def loss_fn(pi):
          logits = nnx.merge(graphdef, pi, r, copy=True)(
              decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg, enable_dropout=False
          )
          return optax.softmax_cross_entropy_with_integer_labels(logits, targets).mean(), logits

        return jax.value_and_grad(loss_fn, has_aux=True)(p)

      args = (params, rest, self.ids, self.pos, self.seg, self.targets)
      with (
          jax.set_mesh(mesh),
          nn_partitioning.axis_rules(cfg.logical_axis_rules),
          jax.default_matmul_precision("highest"),
      ):
        compiled = step.lower(*args).compile()
        hlo_text = compiled.as_text()
        (loss, out), grads = compiled(*args)
      out = jax.device_get(out)
    else:

      @jax.jit
      def forward(p, r, ids, pos, seg):
        return nnx.merge(graphdef, p, r, copy=True)(
            decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg, enable_dropout=False
        )

      args = (params, rest, self.ids, self.pos, self.seg)
      with (
          jax.set_mesh(mesh),
          nn_partitioning.axis_rules(cfg.logical_axis_rules),
          jax.default_matmul_precision("highest"),
      ):
        compiled = forward.lower(*args).compile()
        hlo_text = compiled.as_text()
        out = jax.device_get(compiled(*args))
      loss = grads = None

    np.testing.assert_allclose(np.asarray(out), np.asarray(self.ref_logits), atol=2e-4, rtol=1e-4, err_msg=mesh_name)
    _assert_no_expert_axis_all_gather(
        self,
        hlo_text,
        mesh_name,
        num_experts=self.num_experts,
        bsz=self.bsz,
        seq=self.seq,
        scan_layers=scan_layers,
        param_scan_axis=param_scan_axis,
    )

    if check_grads:
      np.testing.assert_allclose(float(jax.device_get(loss)), float(jax.device_get(self.ref_loss)), atol=1e-4, rtol=1e-4)
      g_flat = list(nnx.to_flat_state(grads))
      expected = stack_unscanned_to_scanned_map(self.ref_grad_map, g_flat, cfg) if scan_layers else self.ref_grad_map
      for path, var in g_flat:
        key = tuple(map(str, path))
        np.testing.assert_allclose(
            np.asarray(jax.device_get(var.get_value())),
            expected[key],
            atol=5e-4,
            rtol=5e-4,
            err_msg=f"EP grad mismatch ({mesh_name}) at {key}",
        )

  # Scanned `EP×TP` (`axis=1`, covering both 4D scanned and 3D unrolled tail MoE tensors) runs on every PR in
  # `test_ep_sharding_hlo_and_grads_scanned`; extended unscanned `EP×TP` and `FSDP×EP` meshes run on schedule.
  @pytest.mark.scheduled_only
  def test_ep_sharding_hlo_and_grads_unscanned(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 JAX devices for 2x2 EP sharding test; found {jax.device_count()}")
    self._check_ep_case(
        "unscanned expertx2 tensorx2",
        scan_layers=False,
        param_scan_axis=1,
        check_grads=True,
        ici_expert_parallelism=2,
        ici_tensor_parallelism=2,
    )
    self._check_ep_case(
        "unscanned fsdpx2 expertx2",
        scan_layers=False,
        param_scan_axis=1,
        check_grads=True,
        ici_fsdp_parallelism=2,
        ici_expert_parallelism=2,
    )

  def test_ep_sharding_hlo_and_grads_scanned(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 JAX devices for 2x2 EP sharding test; found {jax.device_count()}")
    self._check_ep_case(
        "scanned(axis=1) expertx2 tensorx2",
        scan_layers=True,
        param_scan_axis=1,
        check_grads=True,
        ici_expert_parallelism=2,
        ici_tensor_parallelism=2,
    )

  # Scheduled-only `param_scan_axis=0` variant of scanned `EP×TP` HLO parity; PR runs cover `axis=1` with grads in
  # `test_ep_sharding_hlo_and_grads_scanned` and `axis=0` forward parity in
  # `test_small_n_zero_block_and_param_scan_axis_parity`.
  @pytest.mark.scheduled_only
  def test_ep_sharding_hlo_scanned_axis0(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 JAX devices for 2x2 EP sharding test; found {jax.device_count()}")
    self._check_ep_case(
        "scanned(axis=0) expertx2 tensorx2",
        scan_layers=True,
        param_scan_axis=0,
        check_grads=False,
        ici_expert_parallelism=2,
        ici_tensor_parallelism=2,
    )


@pytest.mark.tpu_only
class FlintTpuSparseEpTest(unittest.TestCase):
  """Pure-JAX TPU sparse `ragged_all_to_all` EP forward and gradient parity against replicated baseline."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    if jax.device_count() < 4:
      raise unittest.SkipTest(f"Requires >= 4 TPU devices for 2x2 sparse EP test; found {jax.device_count()}")
    # 4 layers with FIRST_DENSE=1, CYCLE=2 gives scan_layout=(1, 1, 3): dense prefix, 1 scanned [MoE SWA, MoE Full]
    # block, and an unrolled MoE Full tail; num_experts=4 is divisible by EP=2.
    cls.num_layers, cls.num_experts, cls.bsz, cls.seq = COMPACT_LAYERS, 4, 4, 4
    cls.cfg_ref = make_config(
        hardware="tpu",
        base_num_decoder_layers=cls.num_layers,
        num_experts=cls.num_experts,
        scan_layers=False,
        per_device_batch_size=1,
        sparse_matmul=True,
    )
    mesh_ref = make_single_mesh(cls.cfg_ref)
    cls.m_ref = build_random_unscanned(cls.cfg_ref, mesh_ref, seed=88)
    rng = np.random.RandomState(89)
    cls.ids = jnp.asarray(rng.randint(0, VOCAB, (cls.bsz, cls.seq)), jnp.int32)
    cls.targets = jnp.asarray(rng.randint(0, VOCAB, (cls.bsz, cls.seq)), jnp.int32)
    cls.pos = jnp.broadcast_to(jnp.arange(cls.seq, dtype=jnp.int32)[None], (cls.bsz, cls.seq))
    cls.seg = jnp.ones((cls.bsz, cls.seq), jnp.int32)
    with jax.default_matmul_precision("highest"):
      vg_ref, _, _ = make_jit_value_and_grad(cls.m_ref, cls.cfg_ref, mesh_ref, return_logits=True)
      (cls.ref_loss, cls.ref_logits), grads_ref = vg_ref(cls.ids, cls.pos, cls.seg, cls.targets)
    cls.ref_grad_map = {
        tuple(map(str, k)): np.asarray(jax.device_get(v.get_value())) for k, v in nnx.to_flat_state(grads_ref)
    }

  @classmethod
  def tearDownClass(cls):
    cls.m_ref = cls.ref_loss = cls.ref_logits = cls.ref_grad_map = None
    super().tearDownClass()

  def _assert_sparse_ep_parity(self, *, scan_layers: bool):
    """Checks 2x2 FSDP×EP sparse `ragged_all_to_all` forward and all-leaf grads against the replicated baseline."""
    cfg_ep = make_config(
        hardware="tpu",
        base_num_decoder_layers=self.num_layers,
        num_experts=self.num_experts,
        scan_layers=scan_layers,
        per_device_batch_size=1,
        ici_fsdp_parallelism=2,
        ici_expert_parallelism=2,
        sparse_matmul=True,
    )
    mesh_ep = maxtext_utils.get_mesh_from_config(cfg_ep)
    m_ep = build_scanned_from_unscanned(self.m_ref, cfg_ep, mesh_ep)
    _assert_expert_entry_sharded(
        self, nnx.state(m_ep, nnx.Param), ep=2, num_experts=self.num_experts, scan_layers=scan_layers, param_scan_axis=1
    )
    with jax.default_matmul_precision("highest"):
      vg_ep, _, _ = make_jit_value_and_grad(m_ep, cfg_ep, mesh_ep, return_logits=True)
      (loss_ep, out_ep), grads_ep = vg_ep(self.ids, self.pos, self.seg, self.targets)
    np.testing.assert_allclose(
        np.asarray(jax.device_get(out_ep)), np.asarray(jax.device_get(self.ref_logits)), atol=1e-3, rtol=1e-3
    )
    np.testing.assert_allclose(float(jax.device_get(loss_ep)), float(jax.device_get(self.ref_loss)), atol=1e-3, rtol=1e-3)
    g_flat = list(nnx.to_flat_state(grads_ep))
    expected = stack_unscanned_to_scanned_map(self.ref_grad_map, g_flat, cfg_ep) if scan_layers else self.ref_grad_map
    for path, g_e in g_flat:
      key = tuple(map(str, path))
      np.testing.assert_allclose(
          np.asarray(jax.device_get(g_e.get_value())),
          expected[key],
          atol=2e-3,
          rtol=2e-3,
          err_msg=f"TPU sparse EP (scan={scan_layers}) grad mismatch at {key}",
      )

  def test_sparse_ep_matches_replicated_forward_and_grads(self):
    self._assert_sparse_ep_parity(scan_layers=False)

  def test_sparse_ep_scanned_matches_replicated_forward_and_grads(self):
    self._assert_sparse_ep_parity(scan_layers=True)


def _make_lm_batch(ids: np.ndarray, seg: np.ndarray, pos: np.ndarray, target_mask: np.ndarray | None = None) -> dict:
  seq = seg.shape[1]
  return {
      "inputs": jnp.asarray(ids[:, :seq], jnp.int32),
      "targets": jnp.asarray(ids[:, 1 : seq + 1], jnp.int32),
      "inputs_position": jnp.asarray(pos, jnp.int32),
      "inputs_segmentation": jnp.asarray(seg, jnp.int32),
      "targets_segmentation": jnp.asarray(seg if target_mask is None else target_mask, jnp.int32),
  }


class FlintLossAndGaTest(unittest.TestCase):
  """Tests scanned `train.loss_fn` decomposition/masking and `gradient_accumulation` with `moe_lb_loss`."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.cfg_base = make_config(base_num_decoder_layers=COMPACT_LAYERS, scan_layers=False)
    cls.mesh = make_single_mesh(cls.cfg_base)
    cls.mu = build_random_unscanned(cls.cfg_base, cls.mesh, seed=76)

  @classmethod
  def tearDownClass(cls):
    cls.mu = None
    super().tearDownClass()

  def _make_loss_runner(self, cfg, model):
    """Returns a jitted `(data) -> (loss, xent_sum, total_weights, moe_lb_loss)` helper."""
    view = nnx.merge(*nnx.split(model), copy=True)
    nnx.pop(view, nnx.RngState, nnx.RngCount)
    gd, params, rest = nnx.split(view, nnx.Param, ...)

    @jax.jit
    def _run(p, r, data):
      mod = nnx.merge(gd, p, r, copy=True)
      loss, aux = train_lib.loss_fn(mod, cfg, data, None, None, is_train=True)
      return loss, aux["xent_sum"], aux["total_weights"], aux["moe_lb_loss"]

    def run(data):
      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        vals = _run(params, rest, dict(data))
      return tuple(float(v) for v in vals)

    return run

  def test_scanned_train_loss_fn_decomposition_and_lb_loss_masking(self):
    bsz, seq, lb_weight = 2, 8, 0.01
    rng = np.random.RandomState(77)
    ids = rng.randint(1, VOCAB, (bsz, seq + 1)).astype(np.int32)
    # Row 0: two packed docs + padding. Row 1: SFT prompt (3) + completion (3) + padding.
    seg = np.array([[1] * 3 + [2] * 3 + [0] * 2, [1] * 6 + [0] * 2], dtype=np.int32)
    pos = np.array([list(range(3)) * 2 + [0, 0], list(range(6)) + [0, 0]], dtype=np.int32)
    completion_mask = seg.copy()
    completion_mask[1, :3] = 0
    batch = _make_lm_batch(ids, seg, pos, completion_mask)
    batch_full_mask = _make_lm_batch(ids, seg, pos)
    batch_alt_pad = dict(batch)
    batch_alt_pad["inputs"] = jnp.where(seg != 0, batch["inputs"], (batch["inputs"] + 17) % VOCAB)

    def runner(scan_layers: bool, lb: float, exclude_pad: bool):
      cfg = self.cfg_base.replace(
          scan_layers=scan_layers,
          per_device_batch_size=bsz,
          load_balance_loss_weight=lb,
          moe_exclude_padding_from_routing=exclude_pad,
      )
      return self._make_loss_runner(cfg, build_scanned_from_unscanned(self.mu, cfg, self.mesh))

    # Reuse each of the 3 scanned (lb, exclude_pad) configs across multiple batches.
    r_no_lb = runner(True, 0.0, False)
    r_excl = runner(True, lb_weight, True)
    r_incl = runner(True, lb_weight, False)

    loss, xent, weights, lb = r_no_lb(batch)
    self.assertEqual(weights, float(np.sum(completion_mask != 0)))
    np.testing.assert_allclose(loss, xent / weights, rtol=1e-6)
    self.assertEqual(lb, 0.0)
    loss_with_prompt, *_ = r_no_lb(batch_full_mask)
    self.assertGreater(abs(loss_with_prompt - loss), 1e-4)

    loss_m, xent_m, weights_m, lb_m = r_excl(batch)
    self.assertGreater(lb_m, 0.0)
    np.testing.assert_allclose(loss_m, xent_m / weights_m + lb_m, rtol=1e-6)
    _, xent_alt, _, lb_alt = r_excl(batch_alt_pad)
    np.testing.assert_allclose(xent_alt, xent_m, rtol=1e-6)
    np.testing.assert_allclose(lb_alt, lb_m, rtol=1e-6)

    # Scanned matches unscanned on both xent_sum and moe_lb_loss (incl. tail layer); `param_scan_axis=0`
    # does not alter `nnx.Intermediate` `moe_lb_loss` axes and is forward-tested in `FlintScanAndInvariantsTest`.
    l_cmp, x_cmp, w_cmp, lb_cmp = runner(False, lb_weight, True)(batch)
    self.assertEqual(w_cmp, weights_m)
    np.testing.assert_allclose(x_cmp, xent_m, rtol=1e-5)
    np.testing.assert_allclose(lb_cmp, lb_m, rtol=1e-5)
    np.testing.assert_allclose(l_cmp, loss_m, rtol=1e-5)

    # Default moe_exclude_padding_from_routing=False counts padding tokens in moe_lb_loss.
    _, _, _, lb_u = r_incl(batch)
    _, _, _, lb_u_alt = r_incl(batch_alt_pad)
    self.assertGreater(abs(lb_u - lb_u_alt), 1e-9)

  def _assert_ga_parity(self, lengths: list[int], lb_weight: float):
    """Checks that 2-step manual GA matches full-batch loss, aux loss, and all-leaf gradients."""
    seq = 6  # > SWA_WINDOW=3
    ids = np.random.RandomState(79).randint(1, VOCAB, (4, seq + 1)).astype(np.int32)
    seg = np.zeros((4, seq), dtype=np.int32)
    pos = np.zeros((4, seq), dtype=np.int32)
    for b, length in enumerate(lengths):
      seg[b, :length] = 1
      pos[b, :length] = np.arange(length)
    batch = _make_lm_batch(ids, seg, pos)
    common = {
        "scan_layers": True,
        "load_balance_loss_weight": lb_weight,
        "moe_exclude_padding_from_routing": True,
    }
    cfg_full = self.cfg_base.replace(per_device_batch_size=4, **common)
    cfg_ga = make_config(per_device_batch_size=2, gradient_accumulation_steps=2, **common)
    m_full = build_scanned_from_unscanned(self.mu, cfg_full, self.mesh)
    m_ga = build_scanned_from_unscanned(self.mu, cfg_ga, self.mesh)

    v_full = nnx.merge(*nnx.split(m_full), copy=True)
    nnx.pop(v_full, nnx.RngState, nnx.RngCount)
    gd_full, p_full, r_full = nnx.split(v_full, nnx.Param, ...)

    @jax.jit
    def full_vg(p, r, data):
      return jax.value_and_grad(
          lambda pi: train_lib.loss_fn(nnx.merge(gd_full, pi, r, copy=True), cfg_full, data, None, None, is_train=True),
          has_aux=True,
      )(p)

    v_ga = nnx.merge(*nnx.split(m_ga), copy=True)
    nnx.pop(v_ga, nnx.RngState, nnx.RngCount)
    gd_ga, p_ga, r_ga = nnx.split(v_ga, nnx.Param, ...)
    params_shardings = sharding.nnx_construct_named_sharding(p_ga, self.mesh)

    @jax.jit
    def ga_vg(p, r, data):
      mod = nnx.merge(gd_ga, p, r, copy=True)
      return gradient_accumulation.gradient_accumulation_loss_and_grad(
          train_lib.loss_fn, cfg_ga, mod, None, params_shardings, data, None
      )

    with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg_full.logical_axis_rules):
      (loss_full, aux_full), grads_full = full_vg(p_full, r_full, dict(batch))
      loss_ga, aux_ga, grads_ga = ga_vg(p_ga, r_ga, dict(batch))

    self.assertEqual(int(aux_ga["total_weights"]), int(aux_full["total_weights"]))
    if lb_weight > 0.0:
      self.assertGreater(float(aux_full["moe_lb_loss"]), 0.0)
    np.testing.assert_allclose(float(aux_ga["moe_lb_loss"]), float(aux_full["moe_lb_loss"]), rtol=1e-5)
    np.testing.assert_allclose(float(loss_ga), float(loss_full), rtol=1e-5)
    full_map = {tuple(map(str, k)): np.asarray(v.get_value()) for k, v in nnx.to_flat_state(grads_full)}
    ga_map = {tuple(map(str, k)): np.asarray(v.get_value()) for k, v in nnx.to_flat_state(grads_ga)}
    self.assertEqual(set(full_map), set(ga_map))
    for key, grad in full_map.items():
      np.testing.assert_allclose(
          ga_map[key], grad, atol=1e-5, rtol=1e-4, err_msg=f"GA grad mismatch (lb={lb_weight}) at {key}"
      )
    return cfg_ga, m_ga, batch, aux_full

  def test_scanned_gradient_accumulation_matches_full_batch(self):
    # Under manual GA, train.loss_fn weights each microbatch's moe_lb_loss by its token count, giving exact 1/GA
    # aux-loss gradient weight when interleaved microbatches hold equal valid token counts (rows [0, 2]=8, [1, 3]=8).
    self._assert_ga_parity([6, 2, 2, 6], lb_weight=0.01)

  # Flint scanned GA + `train.loss_fn` runs on every PR in `test_scanned_gradient_accumulation_matches_full_batch`,
  # and model-agnostic uneven padded-row GA (`lb=0`) is covered in
  # `gradient_accumulation_nnx_test.py::test_zero_segmentation_padded_rows_preserve_loss_and_grads`.
  @pytest.mark.scheduled_only
  def test_scanned_gradient_accumulation_uneven_tokens_no_lb(self):
    # Uneven valid token counts across interleaved microbatches (rows [0, 2]=11 vs [1, 3]=4): exact xent GA parity.
    cfg_ga, m_ga, batch_uneven, aux_uneven = self._assert_ga_parity([6, 1, 5, 3], lb_weight=0.0)
    # Negative control: global token mean differs from the unweighted mean of microbatch cross-entropy means.
    r_mb = self._make_loss_runner(cfg_ga, m_ga)
    mb_xent_means = []
    for offset in (0, 1):
      mb = {k: v[offset::2] for k, v in batch_uneven.items()}
      _, x_mb, w_mb, _ = r_mb(mb)
      mb_xent_means.append(x_mb / w_mb)
    global_xent_mean = float(aux_uneven["xent_sum"]) / float(aux_uneven["total_weights"])
    self.assertGreater(abs(np.mean(mb_xent_means) - global_xent_mean), 1e-4)


if __name__ == "__main__":
  unittest.main()
