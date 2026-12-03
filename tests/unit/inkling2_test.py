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

"""Torch-free CPU unit tests for Inkling 2 Mini (`decoder_block: inkling2`)."""

import functools
import os
import subprocess
import sys
import unittest

from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec
import numpy as np
import optax
from optax.contrib._muon import MuonDimensionNumbers as mdn
import pytest

from maxtext.common.common_types import (
    DecoderBlockType,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_PREFILL,
    MODEL_MODE_TRAIN,
)
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.layers import initializers
from maxtext.layers import moe
from maxtext.models import inkling2
from maxtext.trainers.pre_train import train as pre_train
from maxtext.utils import lora_utils
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils import muon_utils
from maxtext.utils import sharding
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR

pytestmark = [pytest.mark.cpu_only]

_BASE_CONFIG_PATH = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")

# Non-square toy dimensions exercising GQA, sliding + full attention, static + dynamic
# short convolutions, Block AttnRes, 3-pass looped core + message gates, SiTU MoE, and
# unpadded vocabulary masking.
_TOY_EMB_DIM = 64
_TOY_VOCAB_SIZE = 96
_TOY_UNPADDED_VOCAB_SIZE = 88
_TOY_SEQ_LEN = 10


def _toy_config(**overrides):
  """Builds an `inkling2-mini` config at minimal non-square toy scale for CPU tests."""
  kwargs = {
      "model_name": "inkling2-mini",
      "override_model_config": True,
      "base_emb_dim": _TOY_EMB_DIM,
      "base_num_query_heads": 4,
      "base_num_kv_heads": 2,
      "head_dim": 16,
      "base_mlp_dim": 48,
      "base_moe_mlp_dim": 48,
      "base_num_decoder_layers": 6,
      "attn_res_block_size": 2,
      "inkling2_core_start": 2,
      "inkling2_core_end": 4,
      "inkling2_num_passes": 3,
      "inkling2_message_gate_rank": 16,
      "inkling2_d_rel": 8,
      "inkling2_rel_extent": 16,
      "sliding_window_size": 6,
      "short_conv_kernel_size": 4,
      "inkling2_log_scaling_n_floor": 4.0,
      "inkling2_log_scaling_alpha": 0.1,
      "vocab_size": _TOY_VOCAB_SIZE,
      "unpadded_vocab_size": _TOY_UNPADDED_VOCAB_SIZE,
      "num_experts": 8,
      "num_experts_per_tok": 2,
      "shared_experts": 0,
      "sparse_matmul": False,
      "megablox": False,
      "capacity_factor": -1,
      "per_device_batch_size": 2,
      "max_target_length": _TOY_SEQ_LEN,
      "max_prefill_predict_length": 4,
      "scan_layers": False,
      "remat_policy": "none",
      "packing": False,
      "enable_checkpointing": False,
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "dropout_rate": 0.0,
      "skip_jax_distributed_system": True,
      "hardware": "cpu",
  }
  kwargs.update(overrides)
  return pyconfig.initialize(["", _BASE_CONFIG_PATH], **kwargs)


def _make_mesh(cfg, devices=None):
  return maxtext_utils.get_mesh_from_config(cfg, devices=jax.devices()[:1] if devices is None else devices)


def _build_model(cfg, mesh, seed: int = 0):
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    return model_creation_utils.from_config(cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(seed))


def _randomize_inkling2_state(model, seed: int = 123):
  """Populates zero/unit-initialized parameters and `MoEBiasVar` with non-trivial seeded values."""
  var_filter = nnx.Any(nnx.Param, moe.MoEBiasVar)
  rng = np.random.RandomState(seed)
  new_flat = []
  for path, var in nnx.to_flat_state(nnx.state(model, var_filter)):
    val = var.get_value()
    key = "/".join(str(p) for p in path)
    if key.endswith(("layernorm/scale", "embed_norm/scale", "decoder_norm/scale", "l2_clip_scale")):
      arr = 1.0 + 0.1 * rng.randn(*val.shape)
    elif key.endswith(("/query", "/bias", "/static_w", "/kernel")) and any(
        tag in key for tag in ("attention_input", "mlp_input", "final_input", "message_input", "sconv", "convolution")
    ):
      arr = 0.15 * rng.randn(*val.shape)
    else:
      arr = 0.08 * rng.randn(*val.shape)
    new_arr = jnp.asarray(arr, dtype=val.dtype)
    if getattr(val, "sharding", None) is not None:
      new_arr = jax.device_put(new_arr, val.sharding)
    new_flat.append((path, var.replace(new_arr)))
  nnx.update(model, nnx.from_flat_state(new_flat))


def _copy_state(src_model, dst_model, *, scanned_cfg=None):
  """Copies `Param` and `MoEBiasVar` values (optionally stacking unscanned -> scanned)."""
  var_filter = nnx.Any(nnx.Param, moe.MoEBiasVar)
  src = {tuple(map(str, k)): v.get_value() for k, v in nnx.to_flat_state(nnx.state(src_model, var_filter))}
  new_flat = []
  for path, var in nnx.to_flat_state(nnx.state(dst_model, var_filter)):
    key = tuple(map(str, path))
    if scanned_cfg is not None and "scanned_blocks" in key:
      bs = scanned_cfg.attn_res_block_size
      num_blocks = (scanned_cfg.inkling2_core_end - scanned_cfg.inkling2_core_start) // bs
      idx = key.index("scanned_blocks")
      sub_idx = int(key[idx + 1].rsplit("_", 1)[-1])
      slices = [
          src[key[:idx] + (f"layers_{scanned_cfg.inkling2_core_start + b * bs + sub_idx}",) + key[idx + 2 :]]
          for b in range(num_blocks)
      ]
      value = jnp.stack(slices, axis=scanned_cfg.param_scan_axis if isinstance(var, nnx.Param) else 0)
    else:
      value = src[key]
    target_val = var.get_value()
    assert value.shape == target_val.shape, f"Shape mismatch at {key}: {value.shape} vs {target_val.shape}"
    if getattr(target_val, "sharding", None) is not None:
      value = jax.device_put(value, target_val.sharding)
    new_flat.append((path, var.replace(value)))
  nnx.update(dst_model, nnx.from_flat_state(new_flat))


def _unstack_scanned_grads(scanned_grads, scanned_cfg):
  """Unstacks `scanned_blocks` gradient leaves back to flat `layers_{i}` keys."""
  bs = scanned_cfg.attn_res_block_size
  core_start = scanned_cfg.inkling2_core_start
  num_blocks = (scanned_cfg.inkling2_core_end - core_start) // bs
  out = {}
  for path, var in nnx.to_flat_state(scanned_grads):
    key = tuple(map(str, path))
    arr = np.asarray(var.get_value(), dtype=np.float32)
    if "scanned_blocks" in key:
      idx = key.index("scanned_blocks")
      sub_idx = int(key[idx + 1].rsplit("_", 1)[-1])
      for b in range(num_blocks):
        out[key[:idx] + (f"layers_{core_start + b * bs + sub_idx}",) + key[idx + 2 :]] = np.take(
            arr, b, axis=scanned_cfg.param_scan_axis
        )
    else:
      out[key] = arr
  return out


@functools.partial(jax.jit, static_argnames=("model_mode",))
def _compiled_forward(graphdef, state, inputs, model_mode):
  """Cached JIT forward pass avoiding duplicate compiles across calls on the same model."""
  tokens, positions, segment_ids, forced = inputs
  return nnx.merge(graphdef, state)(
      decoder_input_tokens=tokens,
      decoder_positions=positions,
      decoder_segment_ids=segment_ids,
      model_mode=model_mode,
      enable_dropout=False,
      forced_routed_experts=forced,
  )


def _jitted_forward(model, cfg, mesh, *, tokens, positions, segment_ids=None, model_mode=MODEL_MODE_TRAIN, forced=None):
  """Runs a deterministic JIT forward pass under `mesh` and `cfg.logical_axis_rules`."""
  graphdef, state = nnx.split(model)
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    return _compiled_forward(graphdef, state, (tokens, positions, segment_ids, forced), model_mode)


@functools.partial(jax.jit, static_argnames=("vocab_size",))
def _compiled_ce_loss_and_grads(graphdef, params, rest, batch_in, vocab_size):
  """Cached JIT cross-entropy loss and parameter gradients."""
  t_in, p_in, tgt_in, s_in = batch_in

  def _loss(ps):
    logits = nnx.merge(graphdef, ps, rest)(
        decoder_input_tokens=t_in,
        decoder_positions=p_in,
        decoder_segment_ids=s_in,
        model_mode=MODEL_MODE_TRAIN,
        enable_dropout=False,
    )
    xent, _ = max_utils.cross_entropy_with_logits(
        logits.astype(jnp.float32), jax.nn.one_hot(tgt_in, vocab_size, dtype=jnp.float32), z_loss=0.0
    )
    if s_in is not None:
      mask = (s_in != 0).astype(jnp.float32)
      loss = jnp.sum(xent * mask) / jnp.maximum(jnp.sum(mask), 1.0)
    else:
      loss = jnp.mean(xent)
    return loss, logits

  return jax.value_and_grad(_loss, has_aux=True)(params)


def _jitted_ce_loss_and_grads(model, cfg, mesh, *, tokens, positions, targets, segment_ids=None):
  """Computes mean valid-token CE loss, logits, and per-`Param` gradients."""
  graphdef, params, rest = nnx.split(model, nnx.Param, ...)
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    (loss, logits), grads = _compiled_ce_loss_and_grads(
        graphdef, params, rest, (tokens, positions, targets, segment_ids), cfg.vocab_size
    )
  return loss, logits, grads


def _make_inputs(batch: int, seq_len: int, vocab_limit: int, seed: int = 7):
  rng = np.random.RandomState(seed)
  tokens = jnp.asarray(rng.randint(1, vocab_limit, size=(batch, seq_len)), dtype=jnp.int32)
  targets = jnp.asarray(rng.randint(1, vocab_limit, size=(batch, seq_len)), dtype=jnp.int32)
  positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (batch, seq_len))
  return tokens, positions, targets, jnp.ones((batch, seq_len), dtype=jnp.int32)


class Inkling2ConfigTest(unittest.TestCase):
  """Config, validator, `RLConfig`, and non-Inkling router-dtype regression tests."""

  def test_released_config_and_rl_config_parity(self):
    cfg = pyconfig.initialize(
        ["", _BASE_CONFIG_PATH], model_name="inkling2-mini", skip_jax_distributed_system=True, hardware="cpu"
    )
    self.assertEqual(cfg.decoder_block, DecoderBlockType.INKLING2)
    self.assertEqual(inkling2.total_logical_layers(cfg), 48)
    self.assertEqual(cfg.unpadded_vocab_size, 200058)
    self.assertEqual(cfg.gate_matmul_precision, "highest")

    rl_yml = os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "rl.yml")
    cfg_llama = pyconfig.initialize_pydantic(
        ["", rl_yml],
        config_class=config_types.RLConfig,
        run_name="inkling2_rl_llama_check",
        model_name="llama3.1-8b",
        override_model_config=True,
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        hardware="cpu",
        attention="dot_product",
        base_num_decoder_layers=1,
        base_emb_dim=64,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        base_mlp_dim=128,
        vocab_size=64,
        max_target_length=8,
        max_prefill_predict_length=4,
        per_device_batch_size=1,
        dtype="float32",
        weight_dtype="float32",
    )
    self.assertEqual(cfg_llama.unpadded_vocab_size, 0)
    mesh = _make_mesh(cfg_llama)
    llama_model = _build_model(cfg_llama, mesh)
    toks, pos, _, seg = _make_inputs(1, 8, 64, seed=5)
    logits = _jitted_forward(llama_model, cfg_llama, mesh, tokens=toks, positions=pos, segment_ids=seg)
    self.assertEqual(tuple(logits.shape), (1, 8, 64))
    self.assertTrue(bool(jnp.all(jnp.isfinite(logits))))

    cfg_ink_rl = pyconfig.initialize_pydantic(
        ["", rl_yml],
        config_class=config_types.RLConfig,
        run_name="inkling2_rl_init",
        model_name="inkling2-mini",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        hardware="cpu",
    )
    self.assertEqual(cfg_ink_rl.decoder_block, DecoderBlockType.INKLING2)
    with self.assertRaisesRegex(ValueError, "context parallelism"):
      pyconfig.initialize_pydantic(
          ["", rl_yml],
          config_class=config_types.RLConfig,
          run_name="inkling2_rl_cp_reject",
          model_name="inkling2-mini",
          enable_checkpointing=False,
          skip_jax_distributed_system=True,
          hardware="cpu",
          ici_context_parallelism=2,
      )

  def test_negative_config_validators(self):
    self.assertEqual(_toy_config().decoder_block, DecoderBlockType.INKLING2)
    invalid_cases = [
        ("layers_not_divisible", {"base_num_decoder_layers": 7, "attn_res_block_size": 2}, "divisible"),
        ("core_start_zero", {"inkling2_core_start": 0, "inkling2_core_end": 4}, "0 < inkling2_core_start"),
        ("core_start_not_multiple", {"inkling2_core_start": 1, "inkling2_core_end": 4}, "divisible"),
        ("core_end_not_multiple", {"inkling2_core_start": 2, "inkling2_core_end": 5}, "divisible"),
        ("core_start_ge_core_end", {"inkling2_core_start": 4, "inkling2_core_end": 4}, "0 < inkling2_core_start"),
        ("core_end_gt_layers", {"inkling2_core_start": 2, "inkling2_core_end": 8}, "0 < inkling2_core_start"),
        ("unpadded_vocab_gt_vocab", {"vocab_size": 96, "unpadded_vocab_size": 100}, "unpadded_vocab_size"),
        ("auto_ici_cp", {"shard_mode": "auto", "ici_context_parallelism": 2}, "context parallelism"),
        ("explicit_ici_cp", {"shard_mode": "explicit", "ici_context_parallelism": 2}, "context parallelism"),
        ("ulysses_cp", {"shard_mode": "auto", "ici_context_usp_ulysses_parallelism": 2}, "context parallelism"),
        ("pipeline_parallelism", {"ici_pipeline_parallelism": 2}, "pipeline parallelism"),
        ("explicit_tsp", {"shard_mode": "explicit", "ici_tensor_sequence_parallelism": 2}, "tensor_sequence"),
        ("mtp_enabled", {"mtp_num_layers": 1}, "mtp_num_layers"),
        ("routed_bias_update_positive", {"routed_bias_update_rate": 1e-3}, "routed_bias_update_rate|Loss-free"),
        ("chunked_prefill", {"use_chunked_prefill": True}, "use_chunked_prefill"),
    ]
    for name, bad_overrides, err_regex in invalid_cases:
      with self.subTest(case=name), self.assertRaisesRegex(ValueError, err_regex):
        _toy_config(**bad_overrides)

  def test_float32_gate_logits_preserves_non_inkling_gate_weight_dtype(self):
    """Non-Inkling `float32_gate_logits=True` keeps `gate.kernel` in `weight_dtype`; Inkling 2 stores FP32."""
    cfg_other = pyconfig.initialize(
        ["", _BASE_CONFIG_PATH],
        model_name="deepseek3-test",
        override_model_config=True,
        float32_gate_logits=True,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        megablox=False,
        sparse_matmul=False,
        skip_jax_distributed_system=True,
        hardware="cpu",
    )
    mesh = _make_mesh(cfg_other)

    def _init_other_moe():
      return moe.RoutedMoE(
          config=cfg_other,
          num_experts=cfg_other.num_experts,
          num_experts_per_tok=cfg_other.num_experts_per_tok,
          mesh=mesh,
          kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", None),
          intermediate_dim=cfg_other.moe_mlp_dim,
          dtype=cfg_other.dtype,
          weight_dtype=cfg_other.weight_dtype,
          rngs=nnx.Rngs(0),
      )

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_other.logical_axis_rules):
      abs_other = nnx.eval_shape(_init_other_moe)
    self.assertEqual(abs_other.gate.kernel.get_value().dtype, jnp.bfloat16)

    cfg_ink = _toy_config(dtype="bfloat16", weight_dtype="bfloat16")
    _, abs_ink = model_creation_utils.create_nnx_abstract_model(cfg_ink, mesh=_make_mesh(cfg_ink))
    self.assertEqual(abs_ink.decoder.layers_0.moe_block.gate.kernel.get_value().dtype, jnp.float32)
    self.assertEqual(abs_ink.decoder.layers_0.moe_block.wi_0.get_value().dtype, jnp.bfloat16)


class Inkling2ModelTest(parameterized.TestCase):
  """Synthetic Inkling 2 forward, backward, scan, remat, packing, LoRA, Muon, and warm-start tests."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._prev_matmul = jax.config.jax_default_matmul_precision
    jax.config.update("jax_default_matmul_precision", "highest")

  @classmethod
  def tearDownClass(cls):
    jax.config.update("jax_default_matmul_precision", cls._prev_matmul)
    super().tearDownClass()

  @parameterized.named_parameters(
      ("one_core_block_axis0", 6, 2, 4, 0),
      ("two_core_blocks_axis1", 8, 2, 6, 1),
  )
  def test_scan_layers_equivalence_forward_and_grad(self, num_layers, core_start, core_end, param_scan_axis):
    common = {
        "base_num_decoder_layers": num_layers,
        "inkling2_core_start": core_start,
        "inkling2_core_end": core_end,
        "param_scan_axis": param_scan_axis,
    }
    cfg_u = _toy_config(scan_layers=False, **common)
    cfg_s = _toy_config(scan_layers=True, **common)
    mesh = _make_mesh(cfg_u)

    model_u = _build_model(cfg_u, mesh, seed=0)
    model_s = _build_model(cfg_s, mesh, seed=1)
    _randomize_inkling2_state(model_u, seed=42)
    _copy_state(model_u, model_s, scanned_cfg=cfg_s)

    tokens, positions, targets, seg = _make_inputs(2, _TOY_SEQ_LEN, _TOY_UNPADDED_VOCAB_SIZE, seed=11)
    loss_u, logits_u, grads_u = _jitted_ce_loss_and_grads(
        model_u, cfg_u, mesh, tokens=tokens, positions=positions, targets=targets, segment_ids=seg
    )
    loss_s, logits_s, grads_s = _jitted_ce_loss_and_grads(
        model_s, cfg_s, mesh, tokens=tokens, positions=positions, targets=targets, segment_ids=seg
    )

    np.testing.assert_allclose(np.asarray(loss_s), np.asarray(loss_u), rtol=1e-5, atol=1e-5)
    v = _TOY_UNPADDED_VOCAB_SIZE
    np.testing.assert_allclose(np.asarray(logits_s)[..., :v], np.asarray(logits_u)[..., :v], rtol=1e-4, atol=1e-4)

    flat_u = {tuple(map(str, p)): np.asarray(val.get_value(), dtype=np.float32) for p, val in nnx.to_flat_state(grads_u)}
    flat_s = _unstack_scanned_grads(grads_s, cfg_s)
    self.assertEqual(set(flat_u.keys()), set(flat_s.keys()))

    num_core_blocks = (core_end - core_start) // cfg_s.attn_res_block_size
    for key, gu in flat_u.items():
      gs = flat_s[key]
      self.assertTrue(np.all(np.isfinite(gu)) and np.all(np.isfinite(gs)), f"Non-finite grad at {key}")
      np.testing.assert_allclose(gs, gu, rtol=1e-4, atol=1e-4, err_msg=f"Grad mismatch at {key}")
      if num_core_blocks == 1 and key == ("decoder", "message_input", "query"):
        self.assertEqual(float(np.linalg.norm(gu)), 0.0)
      else:
        self.assertGreater(np.linalg.norm(gu), 0.0, f"Zero/dead gradient on Param leaf {key}")

  @parameterized.named_parameters(("unscanned", False), ("scanned", True))
  def test_remat_none_vs_full_forward_and_grad(self, scan_layers):
    cfg_none = _toy_config(scan_layers=scan_layers, remat_policy="none")
    cfg_full = _toy_config(scan_layers=scan_layers, remat_policy="full")
    mesh = _make_mesh(cfg_none)

    m_none = _build_model(cfg_none, mesh, seed=0)
    m_full = _build_model(cfg_full, mesh, seed=1)
    _randomize_inkling2_state(m_none, seed=19)
    _copy_state(m_none, m_full)

    tokens, positions, targets, seg = _make_inputs(2, _TOY_SEQ_LEN, _TOY_UNPADDED_VOCAB_SIZE, seed=21)
    loss_n, logits_n, grads_n = _jitted_ce_loss_and_grads(
        m_none, cfg_none, mesh, tokens=tokens, positions=positions, targets=targets, segment_ids=seg
    )
    loss_f, logits_f, grads_f = _jitted_ce_loss_and_grads(
        m_full, cfg_full, mesh, tokens=tokens, positions=positions, targets=targets, segment_ids=seg
    )

    np.testing.assert_allclose(np.asarray(loss_f), np.asarray(loss_n), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(logits_f), np.asarray(logits_n), rtol=1e-4, atol=1e-4)
    for (p_n, v_n), (p_f, v_f) in zip(nnx.to_flat_state(grads_n), nnx.to_flat_state(grads_f), strict=True):
      self.assertEqual(p_n, p_f)
      np.testing.assert_allclose(
          np.asarray(v_f.get_value(), dtype=np.float32),
          np.asarray(v_n.get_value(), dtype=np.float32),
          rtol=1e-4,
          atol=1e-4,
          err_msg=f"Remat grad mismatch at {p_n}",
      )

  @parameterized.named_parameters(("unscanned", False), ("scanned", True))
  def test_packed_segment_ids_and_positions_invariance(self, scan_layers):
    packed_len = 14
    cfg = _toy_config(scan_layers=scan_layers, per_device_batch_size=1, max_target_length=packed_len)
    mesh = _make_mesh(cfg)
    model = _build_model(cfg, mesh, seed=0)
    _randomize_inkling2_state(model, seed=31)

    doc1 = jnp.array([[3, 17, 42, 8, 55, 71, 12]], dtype=jnp.int32)
    doc2 = jnp.array([[61, 5, 29, 80, 14]], dtype=jnp.int32)
    packed_a = jnp.concatenate([doc1, doc2, jnp.array([[1, 2]], dtype=jnp.int32)], axis=1)
    packed_b = jnp.concatenate([doc1, doc2, jnp.array([[77, 85]], dtype=jnp.int32)], axis=1)
    packed_pos = jnp.array([[0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 0, 0]], dtype=jnp.int32)
    packed_seg = jnp.array([[1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 0, 0]], dtype=jnp.int32)

    def _pad_single(doc_toks):
      n = doc_toks.shape[1]
      toks = jnp.pad(doc_toks, ((0, 0), (0, packed_len - n)))
      pos = jnp.pad(jnp.arange(n, dtype=jnp.int32)[None, :], ((0, 0), (0, packed_len - n)))
      seg = jnp.pad(jnp.ones((1, n), dtype=jnp.int32), ((0, 0), (0, packed_len - n)))
      return np.asarray(_jitted_forward(model, cfg, mesh, tokens=toks, positions=pos, segment_ids=seg))

    logits_a = np.asarray(
        _jitted_forward(model, cfg, mesh, tokens=packed_a, positions=packed_pos, segment_ids=packed_seg)
    )
    logits_b = np.asarray(
        _jitted_forward(model, cfg, mesh, tokens=packed_b, positions=packed_pos, segment_ids=packed_seg)
    )
    logits_prefill = np.asarray(
        _jitted_forward(
            model, cfg, mesh, tokens=packed_a, positions=packed_pos, segment_ids=packed_seg, model_mode=MODEL_MODE_PREFILL
        )
    )
    self.assertTrue(np.all(np.isfinite(logits_a)))
    v = _TOY_UNPADDED_VOCAB_SIZE
    np.testing.assert_allclose(logits_a[..., v:], -1e9, rtol=0, atol=1e-3)
    np.testing.assert_allclose(logits_a[:, :7, :v], _pad_single(doc1)[:, :7, :v], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(logits_a[:, 7:12, :v], _pad_single(doc2)[:, :5, :v], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(logits_a[:, :12, :v], logits_b[:, :12, :v], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(logits_prefill[..., :v], logits_a[..., :v], rtol=1e-5, atol=1e-5)

    loss, _, grads = _jitted_ce_loss_and_grads(
        model,
        cfg,
        mesh,
        tokens=packed_a,
        positions=packed_pos,
        targets=jnp.roll(packed_a, -1, axis=1),
        segment_ids=packed_seg,
    )
    self.assertTrue(bool(jnp.isfinite(loss)))
    for path, var in nnx.to_flat_state(grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(var.get_value()))), f"Non-finite grad at {path}")

  def test_autoregressive_decode_raises_not_implemented(self):
    cfg = _toy_config(per_device_batch_size=1)
    mesh = _make_mesh(cfg)
    model = _build_model(cfg, mesh)
    toks, pos, _, _ = _make_inputs(1, 1, _TOY_UNPADDED_VOCAB_SIZE, seed=3)
    with self.assertRaisesRegex(NotImplementedError, "MODEL_MODE_AUTOREGRESSIVE"):
      _jitted_forward(model, cfg, mesh, tokens=toks, positions=pos, model_mode=MODEL_MODE_AUTOREGRESSIVE)

  @parameterized.named_parameters(("unscanned", False), ("scanned", True))
  def test_forced_routed_experts_replay_and_pre_bias_weights(self, scan_layers):
    cfg = _toy_config(scan_layers=scan_layers, per_device_batch_size=1)
    mesh = _make_mesh(cfg)
    model = _build_model(cfg, mesh, seed=0)
    _randomize_inkling2_state(model, seed=61)

    n_visits = inkling2.total_logical_layers(cfg)
    toks, pos, _, seg = _make_inputs(1, 6, _TOY_UNPADDED_VOCAB_SIZE, seed=62)
    forced_a = jnp.broadcast_to(jnp.array([0, 1], dtype=jnp.int32), (1, 6, n_visits, cfg.num_experts_per_tok))
    forced_b = forced_a.at[:, :, -1, :].set(jnp.array([6, 7], dtype=jnp.int32))

    logits_a = np.asarray(_jitted_forward(model, cfg, mesh, tokens=toks, positions=pos, segment_ids=seg, forced=forced_a))
    logits_b = np.asarray(_jitted_forward(model, cfg, mesh, tokens=toks, positions=pos, segment_ids=seg, forced=forced_b))
    self.assertGreater(float(np.max(np.abs(logits_a - logits_b))), 1e-4)

    # Shifting `MoEBiasVar` must not perturb expert weights when indices are forced.
    bias_state = nnx.state(model, moe.MoEBiasVar)
    shifted = [(p, v.replace(v.get_value() + 2.5)) for p, v in nnx.to_flat_state(bias_state)]
    nnx.update(model, nnx.from_flat_state(shifted))
    logits_shifted = np.asarray(
        _jitted_forward(model, cfg, mesh, tokens=toks, positions=pos, segment_ids=seg, forced=forced_a)
    )
    np.testing.assert_allclose(logits_shifted, logits_a, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(("unscanned", False), ("scanned", True))
  def test_qwix_lora_under_full_remat_scanned_and_unscanned(self, scan_layers):
    lora_regex = "decoder/(layers(_[0-9]+)?|scanned_blocks)/.*self_attention/(query|key|value|out)"
    cfg = _toy_config(
        scan_layers=scan_layers,
        remat_policy="full",
        per_device_batch_size=1,
        lora={"enable_lora": True, "lora_rank": 4, "lora_alpha": 8.0, "lora_module_path": lora_regex},
    )
    mesh = _make_mesh(cfg)
    model = _build_model(cfg, mesh)
    _randomize_inkling2_state(model, seed=111)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      lora_model = lora_utils.apply_lora_to_model(model, mesh, cfg)

    tokens, positions, targets, seg = _make_inputs(1, _TOY_SEQ_LEN, _TOY_UNPADDED_VOCAB_SIZE, seed=112)

    def _lora_loss(m):
      logits = m(
          decoder_input_tokens=tokens,
          decoder_positions=positions,
          decoder_segment_ids=seg,
          model_mode=MODEL_MODE_TRAIN,
          enable_dropout=False,
      )
      xent, _ = max_utils.cross_entropy_with_logits(
          logits.astype(jnp.float32), jax.nn.one_hot(targets, cfg.vocab_size, dtype=jnp.float32), z_loss=0.0
      )
      return jnp.mean(xent)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      loss, lora_grads = nnx.jit(nnx.value_and_grad(_lora_loss, argnums=nnx.DiffState(0, nnx.LoRAParam)))(lora_model)

    self.assertTrue(bool(jnp.isfinite(loss)))
    core_tag = "scanned_blocks" if scan_layers else "layers_2"
    prelude_norms, core_norms = [], []
    for path, var in nnx.to_flat_state(lora_grads):
      p_str = "/".join(str(p) for p in path)
      arr = np.asarray(var.get_value(), dtype=np.float32)
      self.assertTrue(np.all(np.isfinite(arr)), f"Non-finite LoRA grad at {p_str}")
      if "layers_0" in p_str:
        prelude_norms.append(float(np.linalg.norm(arr)))
      elif core_tag in p_str:
        core_norms.append(float(np.linalg.norm(arr)))
    self.assertTrue(prelude_norms and any(n > 0.0 for n in prelude_norms), "Zero prelude LoRA grads")
    self.assertTrue(core_norms and any(n > 0.0 for n in core_norms), f"Zero {core_tag} LoRA grads")

  def test_muon_dimension_numbers_and_prefused_moe_wi(self):
    cfg_u = _toy_config(scan_layers=False, muon_include_routers=True)
    cfg_s = _toy_config(scan_layers=True, param_scan_axis=0, muon_include_routers=True)
    cfg_u_nr = _toy_config(scan_layers=False, muon_include_routers=False)
    cfg_s_nr = _toy_config(scan_layers=True, param_scan_axis=0, muon_include_routers=False)
    mesh = _make_mesh(cfg_u)

    _, m_u = model_creation_utils.create_nnx_abstract_model(cfg_u, mesh=mesh)
    _, m_s = model_creation_utils.create_nnx_abstract_model(cfg_s, mesh=mesh)

    dims_u = {
        tuple(map(str, p)): v for p, v in nnx.to_flat_state(muon_utils.get_muon_weight_dimension_numbers(m_u, cfg_u))
    }
    dims_s = {
        tuple(map(str, p)): v for p, v in nnx.to_flat_state(muon_utils.get_muon_weight_dimension_numbers(m_s, cfg_s))
    }
    dims_u_nr = {
        tuple(map(str, p)): v for p, v in nnx.to_flat_state(muon_utils.get_muon_weight_dimension_numbers(m_u, cfg_u_nr))
    }
    dims_s_nr = {
        tuple(map(str, p)): v for p, v in nnx.to_flat_state(muon_utils.get_muon_weight_dimension_numbers(m_s, cfg_s_nr))
    }

    for leaf in ("wi_0", "wi_1", "wo"):
      self.assertEqual(dims_u[("decoder", "layers_2", "moe_block", leaf)], mdn((-2,), (-1,)))
      self.assertEqual(dims_s[("decoder", "scanned_blocks", "sub_layer_0", "moe_block", leaf)], mdn((-2,), (-1,)))

    self.assertTrue(muon_utils.is_prefused_moe_wi_path(("decoder", "layers_2", "moe_block", "wi"), (8, 64, 96)))
    self.assertTrue(
        muon_utils.is_prefused_moe_wi_path(
            ("decoder", "scanned_blocks", "sub_layer_0", "moe_block", "wi"), (2, 8, 64, 96)
        )
    )
    # Dense gated MLP `mlp.gate.kernel` must stay a standard 2D matrix even when `include_routers=False`.
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "layers_0", "mlp", "gate", "kernel"), (64, 256), include_routers=False),
        mdn((0,), (-1,)),
    )

    self.assertEqual(dims_u[("decoder", "layers_2", "moe_block", "gate", "kernel")], mdn((0,), (-1,)))
    self.assertIsNotNone(dims_s[("decoder", "scanned_blocks", "sub_layer_0", "moe_block", "gate", "kernel")])
    self.assertIsNone(dims_u_nr[("decoder", "layers_2", "moe_block", "gate", "kernel")])
    self.assertIsNone(dims_s_nr[("decoder", "scanned_blocks", "sub_layer_0", "moe_block", "gate", "kernel")])

    for key in (
        ("decoder", "layers_2", "post_attention_convolution", "kernel"),
        ("decoder", "layers_2", "post_mlp_convolution", "kernel"),
        ("decoder", "layers_2", "self_attention", "k_sconv", "kernel"),
        ("decoder", "layers_3", "self_attention", "k_sconv", "static_w"),
        ("decoder", "layers_2", "attention_input", "query"),
        ("decoder", "layers_2", "mlp_input", "query"),
        ("decoder", "final_input", "query"),
        ("decoder", "message_input", "query"),
    ):
      self.assertIsNone(dims_u[key], f"Expected None Muon dim for {key}")

    for key in (
        ("decoder", "layers_2", "self_attention", "gate_attn", "kernel"),
        ("decoder", "layers_2", "self_attention", "rel_proj", "kernel"),
        ("decoder", "layers_3", "self_attention", "k_sconv", "weight_proj", "kernel"),
    ):
      self.assertEqual(dims_u[key], mdn((0,), (-2, -1)), f"Unexpected Muon dim for {key}")

    for key_s, val_s in dims_s.items():
      if "scanned_blocks" in key_s:
        idx = key_s.index("scanned_blocks")
        sub_idx = int(key_s[idx + 1].rsplit("_", 1)[-1])
        key_u = key_s[:idx] + (f"layers_{cfg_s.inkling2_core_start + sub_idx}",) + key_s[idx + 2 :]
      else:
        key_u = key_s
      self.assertEqual(val_s is None, dims_u[key_u] is None, f"Scan/unscan Muon mismatch: {key_s}")

  def test_moe_intermediates_scan_vs_unscan_parity(self):
    use_ep2 = len(jax.devices()) >= 2
    common = {
        "base_num_decoder_layers": 8,
        "inkling2_core_start": 2,
        "inkling2_core_end": 6,
        "load_balance_loss_weight": 0.05,
        "sparse_matmul": True,
        "use_ring_of_experts": use_ep2,
        "use_ragged_sort": use_ep2,
        "moe_log_max_load_ratio": use_ep2,
        "ici_expert_parallelism": 2 if use_ep2 else 1,
        "per_device_batch_size": 1,
    }
    cfg_u = _toy_config(scan_layers=False, **common)
    cfg_s = _toy_config(scan_layers=True, **common)
    mesh = _make_mesh(cfg_u, devices=jax.devices()[: 2 if use_ep2 else 1])

    m_u = _build_sharded_model(cfg_u, mesh, seed=131)
    m_s = _build_model(cfg_s, mesh, seed=1)
    _copy_state(m_u, m_s, scanned_cfg=cfg_s)
    m_s = _build_sharded_model(cfg_s, mesh, src_model=m_s)

    d_sh = sharding.get_input_data_sharding(cfg_u, mesh)
    toks, pos, tgts, seg = (
        jax.device_put(x, d_sh)
        for x in _make_inputs(2 if use_ep2 else 1, _TOY_SEQ_LEN, _TOY_UNPADDED_VOCAB_SIZE, seed=132)
    )
    batch = {
        "inputs": toks,
        "inputs_position": pos,
        "inputs_segmentation": seg,
        "targets": tgts,
        "targets_position": pos,
        "targets_segmentation": seg,
    }

    def _run_loss(model, cfg):
      gd, st = nnx.split(model)
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        return jax.jit(lambda s: pre_train.loss_fn(nnx.merge(gd, s), cfg, batch, None, None, is_train=True))(st)

    loss_u, aux_u = _run_loss(m_u, cfg_u)
    loss_s, aux_s = _run_loss(m_s, cfg_s)
    self.assertGreater(float(aux_u["moe_lb_loss"]), 0.0)
    np.testing.assert_allclose(float(aux_s["moe_lb_loss"]), float(aux_u["moe_lb_loss"]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(float(loss_s), float(loss_u), rtol=1e-5, atol=1e-5)
    if use_ep2:
      np.testing.assert_allclose(
          float(aux_s["moe_max_load_ratio"]), float(aux_u["moe_max_load_ratio"]), rtol=1e-5, atol=1e-5
      )
      np.testing.assert_allclose(
          float(aux_s["moe_max_load_ratio_mean"]), float(aux_u["moe_max_load_ratio_mean"]), rtol=1e-5, atol=1e-5
      )

  def test_untied_final_logits_soft_cap_preserves_dtype_and_values(self):
    common = {
        "dtype": "bfloat16",
        "weight_dtype": "bfloat16",
        "logits_via_embedding": False,
        "final_logits_soft_cap": 30.0,
        "per_device_batch_size": 1,
    }
    cfg_bf16 = _toy_config(cast_logits_to_fp32=False, **common)
    cfg_fp32 = _toy_config(cast_logits_to_fp32=True, **common)
    mesh = _make_mesh(cfg_bf16)

    m_bf16 = _build_model(cfg_bf16, mesh, seed=0)
    _randomize_inkling2_state(m_bf16, seed=140)
    m_fp32 = _build_model(cfg_fp32, mesh, seed=1)
    _copy_state(m_bf16, m_fp32)

    toks, pos, _, seg = _make_inputs(1, _TOY_SEQ_LEN, _TOY_UNPADDED_VOCAB_SIZE, seed=141)
    logits_bf16 = _jitted_forward(m_bf16, cfg_bf16, mesh, tokens=toks, positions=pos, segment_ids=seg)
    logits_fp32 = _jitted_forward(m_fp32, cfg_fp32, mesh, tokens=toks, positions=pos, segment_ids=seg)

    self.assertEqual(logits_bf16.dtype, jnp.bfloat16)
    self.assertEqual(logits_fp32.dtype, jnp.float32)
    v = _TOY_UNPADDED_VOCAB_SIZE
    self.assertLessEqual(float(jnp.max(jnp.abs(logits_bf16[..., :v]))), 30.0 + 1e-2)
    np.testing.assert_allclose(
        np.asarray(logits_bf16[..., :v].astype(jnp.float32)),
        np.asarray(logits_fp32[..., :v]),
        rtol=1e-2,
        atol=2.5e-1,
    )

  @parameterized.named_parameters(("unscanned", False), ("scanned", True))
  def test_message_gate_zero_init_warm_start_and_step1_grads(self, scan_layers):
    common = {
        "base_num_decoder_layers": 8,
        "inkling2_core_start": 2,
        "inkling2_core_end": 6,
        "scan_layers": scan_layers,
        "per_device_batch_size": 2,
    }
    cfg_p1 = _toy_config(inkling2_num_passes=1, **common)
    cfg_p3 = _toy_config(inkling2_num_passes=3, **common)
    mesh = _make_mesh(cfg_p1)

    m1 = _build_model(cfg_p1, mesh, seed=0)
    m3 = _build_model(cfg_p3, mesh, seed=7)
    _copy_state(m1, m3)

    zero_gate_count = 0
    for path, var in nnx.to_flat_state(nnx.state(m3, nnx.Param)):
      key = "/".join(str(p) for p in path)
      val_np = np.asarray(var.get_value(), dtype=np.float32)
      if key.endswith(("forget_gate_proj/kernel", "message_gate_proj/kernel")):
        self.assertEqual(float(np.max(np.abs(val_np))), 0.0, key)
        zero_gate_count += 1
      elif "_message_gate/down_proj/kernel" in key:
        self.assertGreater(float(np.linalg.norm(val_np)), 0.0, key)
    self.assertGreater(zero_gate_count, 0)

    tokens, positions, targets, seg = _make_inputs(2, _TOY_SEQ_LEN, _TOY_UNPADDED_VOCAB_SIZE, seed=161)
    v = _TOY_UNPADDED_VOCAB_SIZE

    # Train 1-pass model for 1 AdamW step, transfer weights to 3-pass model, and confirm step-0 identity.
    tx = optax.adamw(learning_rate=1e-2, weight_decay=0.01)
    _, _, grads_p1 = _jitted_ce_loss_and_grads(
        m1, cfg_p1, mesh, tokens=tokens, positions=positions, targets=targets, segment_ids=seg
    )
    p1_params = nnx.state(m1, nnx.Param)
    upd_p1, _ = tx.update(grads_p1, tx.init(p1_params), p1_params)
    nnx.update(m1, optax.apply_updates(p1_params, upd_p1))
    _copy_state(m1, m3)

    logits_p1 = np.asarray(_jitted_forward(m1, cfg_p1, mesh, tokens=tokens, positions=positions, segment_ids=seg))
    loss_s0, logits_p3, grads_s0 = _jitted_ce_loss_and_grads(
        m3, cfg_p3, mesh, tokens=tokens, positions=positions, targets=targets, segment_ids=seg
    )
    self.assertTrue(bool(jnp.isfinite(loss_s0)))
    np.testing.assert_allclose(np.asarray(logits_p3)[..., :v], logits_p1[..., :v], rtol=0, atol=1e-5)

    for path, var in nnx.to_flat_state(grads_s0):
      key = "/".join(str(p) for p in path)
      if key.endswith(("forget_gate_proj/kernel", "message_gate_proj/kernel")):
        self.assertGreater(float(np.linalg.norm(np.asarray(var.get_value(), dtype=np.float32))), 0.0, key)

    # After one 3-pass AdamW update, every parameter leaf (including `down_proj` and `message_input.query`) is live.
    p3_params = nnx.state(m3, nnx.Param)
    upd_p3, _ = tx.update(grads_s0, tx.init(p3_params), p3_params)
    nnx.update(m3, optax.apply_updates(p3_params, upd_p3))

    t2, p2, tgt2, s2 = _make_inputs(2, _TOY_SEQ_LEN, _TOY_UNPADDED_VOCAB_SIZE, seed=162)
    loss_s1, _, grads_s1 = _jitted_ce_loss_and_grads(
        m3, cfg_p3, mesh, tokens=t2, positions=p2, targets=tgt2, segment_ids=s2
    )
    self.assertTrue(bool(jnp.isfinite(loss_s1)))
    for path, var in nnx.to_flat_state(grads_s1):
      g_arr = np.asarray(var.get_value(), dtype=np.float32)
      self.assertTrue(np.all(np.isfinite(g_arr)) and float(np.linalg.norm(g_arr)) > 0.0, f"Dead step-1 grad at {path}")


def _build_sharded_model(cfg, mesh, *, src_model=None, seed: int = 91):
  """Builds `model` and places every variable onto its abstract `NamedSharding`."""
  _, abs_model = model_creation_utils.create_nnx_abstract_model(cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN)
  abs_sh = {tuple(map(str, p)): v.get_value().sharding for p, v in nnx.to_flat_state(nnx.state(abs_model))}
  replicated = NamedSharding(mesh, PartitionSpec())
  model = _build_model(cfg, mesh, seed=0)
  if src_model is None:
    _randomize_inkling2_state(model, seed=seed)
  else:
    _copy_state(src_model, model)
  sharded = [
      (p, v.replace(jax.device_put(v.get_value(), abs_sh.get(tuple(map(str, p)), replicated))))
      for p, v in nnx.to_flat_state(nnx.state(model))
  ]
  nnx.update(model, nnx.from_flat_state(sharded))
  return model


def _run_8dev_sharding_checks():
  """8-device `FSDP=2, TP=2, EP=2` parity (`auto` & `explicit`, scanned & unscanned) vs 1-device ref."""
  jax.config.update("jax_default_matmul_precision", "highest")
  devices = jax.devices()
  assert len(devices) >= 8, f"Expected >= 8 CPU devices, got {len(devices)}"
  tokens, positions, targets, seg = _make_inputs(4, 8, _TOY_UNPADDED_VOCAB_SIZE, seed=92)

  for scan_layers in (False, True):
    cfg_ref = _toy_config(scan_layers=scan_layers, per_device_batch_size=4, max_target_length=8, sparse_matmul=True)
    mesh_ref = _make_mesh(cfg_ref, devices=devices[:1])
    m_ref = _build_model(cfg_ref, mesh_ref)
    _randomize_inkling2_state(m_ref, seed=91)
    loss_ref, logits_ref, grads_ref = _jitted_ce_loss_and_grads(
        m_ref, cfg_ref, mesh_ref, tokens=tokens, positions=positions, targets=targets, segment_ids=seg
    )
    g_ref = {tuple(map(str, p)): np.asarray(v.get_value(), dtype=np.float32) for p, v in nnx.to_flat_state(grads_ref)}

    for shard_mode in ("auto", "explicit"):
      cfg_sh = _toy_config(
          scan_layers=scan_layers,
          per_device_batch_size=0.5,
          max_target_length=8,
          sparse_matmul=True,
          use_ring_of_experts=True,
          ici_fsdp_parallelism=2,
          ici_tensor_parallelism=2,
          ici_expert_parallelism=2,
          shard_mode=shard_mode,
      )
      mesh_sh = _make_mesh(cfg_sh, devices=devices[:8])
      m_sh = _build_sharded_model(cfg_sh, mesh_sh, src_model=m_ref)
      d_sh = sharding.get_input_data_sharding(cfg_sh, mesh_sh)
      sh_t, sh_p, sh_tgt, sh_s = (jax.device_put(x, d_sh) for x in (tokens, positions, targets, seg))
      loss_sh, logits_sh, grads_sh = _jitted_ce_loss_and_grads(
          m_sh, cfg_sh, mesh_sh, tokens=sh_t, positions=sh_p, targets=sh_tgt, segment_ids=sh_s
      )
      v = _TOY_UNPADDED_VOCAB_SIZE
      np.testing.assert_allclose(np.asarray(loss_sh), np.asarray(loss_ref), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(logits_sh)[..., :v], np.asarray(logits_ref)[..., :v], rtol=1e-4, atol=1e-4)
      for path, var in nnx.to_flat_state(grads_sh):
        key = tuple(map(str, path))
        np.testing.assert_allclose(np.asarray(var.get_value(), dtype=np.float32), g_ref[key], rtol=1e-4, atol=1e-4)
  print("INKLING2_8DEV_SHARDING_PASSED")


def _run_4dev_vocab_tiling_explicit_checks():
  """4-device `FSDP=2, TP=2` `shard_mode='explicit'` `num_vocab_tiling=2` vs `1` loss/grad parity."""
  jax.config.update("jax_default_matmul_precision", "highest")
  devices = jax.devices()
  assert len(devices) >= 4, f"Expected >= 4 CPU devices, got {len(devices)}"
  tokens, positions, targets, seg = _make_inputs(4, 8, _TOY_UNPADDED_VOCAB_SIZE, seed=152)

  for scan_layers in (False, True):
    common = {
        "scan_layers": scan_layers,
        "remat_policy": "full",
        "per_device_batch_size": 1,
        "max_target_length": 8,
        "sparse_matmul": True,
        "ici_fsdp_parallelism": 2,
        "ici_tensor_parallelism": 2,
        "shard_mode": "explicit",
    }
    cfg_t1 = _toy_config(num_vocab_tiling=1, **common)
    cfg_t2 = _toy_config(num_vocab_tiling=2, **common)
    mesh = _make_mesh(cfg_t1, devices=devices[:4])
    m_t1 = _build_sharded_model(cfg_t1, mesh, seed=151)
    m_t2 = _build_sharded_model(cfg_t2, mesh, src_model=m_t1)

    d_sh = sharding.get_input_data_sharding(cfg_t1, mesh)
    batch = {
        "inputs": jax.device_put(tokens, d_sh),
        "inputs_position": jax.device_put(positions, d_sh),
        "inputs_segmentation": jax.device_put(seg, d_sh),
        "targets": jax.device_put(targets, d_sh),
        "targets_position": jax.device_put(positions, d_sh),
        "targets_segmentation": jax.device_put(seg, d_sh),
    }

    def _pretrain_loss_and_grads(model, cfg, target_mesh, batch_in):
      gd, p_st, r_st = nnx.split(model, nnx.Param, ...)
      with jax.set_mesh(target_mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        return jax.jit(
            jax.value_and_grad(lambda ps: pre_train.loss_fn(nnx.merge(gd, ps, r_st), cfg, batch_in, None, None)[0])
        )(p_st)

    loss_1, grads_1 = _pretrain_loss_and_grads(m_t1, cfg_t1, mesh, batch)
    loss_2, grads_2 = _pretrain_loss_and_grads(m_t2, cfg_t2, mesh, batch)
    np.testing.assert_allclose(np.asarray(loss_2), np.asarray(loss_1), rtol=1e-4, atol=1e-4)
    g1 = {tuple(map(str, p)): np.asarray(v.get_value(), dtype=np.float32) for p, v in nnx.to_flat_state(grads_1)}
    for path, var in nnx.to_flat_state(grads_2):
      np.testing.assert_allclose(
          np.asarray(var.get_value(), dtype=np.float32), g1[tuple(map(str, path))], rtol=1e-4, atol=1e-4
      )
  print("INKLING2_4DEV_VOCAB_TILING_PASSED")


class Inkling2ShardingTest(unittest.TestCase):
  """Multi-device CPU sharding parity (`FSDP/TP/EP` and `vocabulary_tiling`, `auto` & `explicit`)."""

  def _run_with_min_devices(self, min_devices: int, fn, mode: str, marker: str):
    """Runs `fn` in-process if enough CPU devices exist, else in an isolated CPU subprocess."""
    if len(jax.devices()) >= min_devices:
      fn()
      return
    env = os.environ.copy()
    env["XLA_FLAGS"] = f"{env.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count={min_devices}".strip()
    env["JAX_PLATFORMS"] = "cpu"
    env["_INKLING2_SHARDING_SUBPROC"] = mode
    result = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True, check=False)
    self.assertEqual(result.returncode, 0, f"{mode} failed:\n{result.stdout}\n{result.stderr}")
    self.assertIn(marker, result.stdout)

  def test_8_device_fsdp_tp_ep_auto_and_explicit_sharding_parity(self):
    self._run_with_min_devices(8, _run_8dev_sharding_checks, "8dev", "INKLING2_8DEV_SHARDING_PASSED")

  def test_vocabulary_tiling_4dev_explicit_sharding(self):
    self._run_with_min_devices(4, _run_4dev_vocab_tiling_explicit_checks, "vt4", "INKLING2_4DEV_VOCAB_TILING_PASSED")


class Inkling2FlopsTest(unittest.TestCase):
  """Verifies `calculate_tflops_training_per_device` for Inkling 2 Mini (48 logical visits)."""

  def _cfg(self, **overrides):
    """Builds a full-scale `inkling2-mini` config for TFLOPs accounting checks."""
    kwargs = {
        "model_name": "inkling2-mini",
        "per_device_batch_size": 1,
        "max_target_length": 2048,
        "gradient_accumulation_steps": 1,
        "skip_jax_distributed_system": True,
        "hardware": "cpu",
    }
    kwargs.update(overrides)
    return pyconfig.initialize(["", _BASE_CONFIG_PATH], **kwargs)

  def test_pinned_tflops_pass_ratio_swa_and_grad_accum_scaling(self):
    total3, weight3, attn3 = maxtext_utils.calculate_tflops_training_per_device(self._cfg(), log=False)
    self.assertAlmostEqual(weight3, 60.241566, places=3)
    self.assertAlmostEqual(attn3, 2.937864, places=3)
    self.assertAlmostEqual(total3, weight3 + attn3, places=6)

    total1, weight1, attn1 = maxtext_utils.calculate_tflops_training_per_device(
        self._cfg(override_model_config=True, inkling2_num_passes=1), log=False
    )
    self.assertAlmostEqual(attn3 / attn1, 2.0, places=5)
    self.assertGreater(total3 / total1, 1.8)
    self.assertGreater(weight3, weight1 * 1.8)

    # Sliding-window attention (40/48 visits, W=1024) scales sub-quadratically from 2048 -> 4096.
    _, _, attn_4k = maxtext_utils.calculate_tflops_training_per_device(self._cfg(max_target_length=4096), log=False)
    self.assertGreater(attn_4k / attn3, 2.0)
    self.assertLess(attn_4k / attn3, 4.0)

    total_ga2, weight_ga2, attn_ga2 = maxtext_utils.calculate_tflops_training_per_device(
        self._cfg(gradient_accumulation_steps=2), log=False
    )
    self.assertAlmostEqual(total_ga2, 2.0 * total3, places=5)
    self.assertAlmostEqual(weight_ga2, 2.0 * weight3, places=5)
    self.assertAlmostEqual(attn_ga2, 2.0 * attn3, places=5)


if __name__ == "__main__":
  _mode = os.environ.get("_INKLING2_SHARDING_SUBPROC")
  if _mode == "8dev":
    _run_8dev_sharding_checks()
  elif _mode == "vt4":
    _run_4dev_vocab_tiling_explicit_checks()
  else:
    unittest.main()
