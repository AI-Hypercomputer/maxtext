# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Whole tiny Qwen3 text models (dense `qwen3`, MoE `qwen3_moe`) vs the HF reference, through the converter.

Every HF parameter is randomised (norm scales included). The HF model is written with `save_pretrained` (hub
tensor names, e.g. `mlp.experts.{e}.gate_proj.weight`) and moved into MaxText with the checkpoint converter's own
loading path (`to_maxtext`: `PARAM_MAPPING` / `HOOK_FNS`, `_get_hf_loading_function`, `_get_maxtext_weight`,
`LazyHFLoader`), scanned and unscanned. Every MaxText parameter must receive a value. MaxText runs in float32.

Catching tests (fail on the base commit, pass with the fix):
  * test_tied_head_float32_table: the tied LM head cast the embedding table to bfloat16 even in float32 runs
    (`attend_on_embedding`), while the input lookup used the float32 table.
  * test_exported_config_rope_theta: the MaxText -> HF export of `qwen3-4b-thinking-2507` wrote the Qwen3-4B
    config (rope_theta 1e6 instead of 5e6), and the export did not check rope_theta against the MaxText model.

Needs torch + transformers (like the other *_vs_reference / HF-comparison tests, add it to the pytest.ini
`--ignore` list for default CI). Run: python -m pytest tests/unit/qwen3_text_test.py
"""

import copy
import os
import tempfile
import unittest

import numpy as np
import torch
import jax
import jax.numpy as jnp
from flax import nnx
from flax.core.spmd import logical_axis_rules
from flax.nnx import variablelib
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from maxtext.configs import pyconfig
from maxtext.utils.globals import MAXTEXT_REPO_ROOT
from maxtext.utils import maxtext_utils, model_creation_utils
from maxtext.checkpoint_conversion import to_maxtext
from maxtext.checkpoint_conversion.utils.utils import param_key_parts_from_path, validate_and_filter_param_map_keys

torch.set_grad_enabled(False)

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, MLP, LAYERS, VOCAB = 96, 4, 2, 32, 160, 2, 128
EXPERTS, TOPK, MOE_MLP = 8, 2, 48
BATCH, SEQ = 2, 16
TOL = 1e-4  # max |MaxText - HF| / max |HF|, float32 run (float32 noise is ~1e-6)

MODELS = {  # kind -> (MaxText model name, rope theta of that yml, family, tied)
    "dense_tied": ("qwen3-0.6b", 1e6, "dense", True),
    "dense_untied": ("qwen3-8b", 1e6, "dense", False),
    "moe": ("qwen3-30b-a3b", 1e7, "moe", False),
}


def _hf_config(family, theta, tied, norm_topk_prob=True):
  """Tiny HF Qwen3 (dense) or Qwen3-MoE config, eager attention."""
  common = {
      "hidden_size": HIDDEN,
      "num_hidden_layers": LAYERS,
      "num_attention_heads": HEADS,
      "num_key_value_heads": KV_HEADS,
      "head_dim": HEAD_DIM,
      "vocab_size": VOCAB,
      "rms_norm_eps": 1e-6,
      "rope_parameters": {"rope_type": "default", "rope_theta": theta},
      "intermediate_size": MLP,
      "tie_word_embeddings": tied,
  }
  if family == "dense":
    cfg = Qwen3Config(**common)
  else:
    cfg = Qwen3MoeConfig(
        moe_intermediate_size=MOE_MLP,
        num_experts=EXPERTS,
        num_experts_per_tok=TOPK,
        norm_topk_prob=norm_topk_prob,
        **common,
    )
  cfg._attn_implementation = "eager"  # pylint: disable=protected-access
  return cfg


def _build_hf(cfg, bf16_valued=True, seed=0):
  """HF model in float32 with every parameter randomised (bf16-valued unless `bf16_valued=False`)."""
  torch.manual_seed(seed)
  model = (Qwen3MoeForCausalLM if cfg.model_type == "qwen3_moe" else Qwen3ForCausalLM)(cfg).eval().float()
  done = set()
  for name, p in model.named_parameters():
    if id(p) in done:
      continue
    done.add(id(p))
    if "norm" in name:
      v = 1.0 + 0.3 * torch.randn_like(p)
    elif "embed_tokens" in name:
      v = torch.randn_like(p)
    elif "mlp.gate.weight" in name:
      v = 0.3 * torch.randn_like(p)
    else:
      v = torch.randn_like(p) * p.shape[-1] ** -0.5
    p.copy_(v.to(torch.bfloat16).float() if bf16_valued else v)
  return model


def _mt_config(name, scan_layers, **overrides):
  """MaxText config of the shipped model `name`, shrunk to the tiny HF shapes, float32."""
  args = {
      "model_name": name,
      "run_name": "qwen3_text_test",
      "override_model_config": True,
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "float32_logits": True,
      "float32_qk_product": True,
      "attention": "dot_product",
      "skip_jax_distributed_system": True,
      "dropout_rate": 0.0,
      "enable_dropout": False,
      "scan_layers": scan_layers,
      "per_device_batch_size": 1,
      "max_target_length": SEQ,
      "enable_checkpointing": False,
      "base_emb_dim": HIDDEN,
      "base_num_query_heads": HEADS,
      "base_num_kv_heads": KV_HEADS,
      "head_dim": HEAD_DIM,
      "base_num_decoder_layers": LAYERS,
      "vocab_size": VOCAB,
      "base_mlp_dim": MLP,
  }
  if "moe" in name or "a3b" in name:
    args.update(
        num_experts=EXPERTS, num_experts_per_tok=TOPK, base_moe_mlp_dim=MOE_MLP, base_mlp_dim=MOE_MLP, sparse_matmul=False
    )
  args.update(overrides)
  return pyconfig.initialize([None, os.path.join(MAXTEXT_REPO_ROOT, "src", "maxtext", "configs", "base.yml")], **args)


def _yml_config(name, **overrides):
  """The shipped yml (full size), as `to_huggingface.main` sees it."""
  args = {
      "model_name": name,
      "run_name": "qwen3_text_test",
      "skip_jax_distributed_system": True,
      "enable_checkpointing": False,
  }
  args.update(overrides)
  return pyconfig.initialize([None, os.path.join(MAXTEXT_REPO_ROOT, "src", "maxtext", "configs", "base.yml")], **args)


def _convert(cfg, hf_dir, hf_cfg_dict, save_dtype):
  """HF checkpoint directory -> {MaxText key: array}, as `to_maxtext.main` does it (eager)."""
  getter = to_maxtext.LazyHFLoader(hf_dir, None, save_dtype=save_dtype).get_tensor
  param_map = to_maxtext.PARAM_MAPPING[cfg.model_name](hf_cfg_dict, cfg, cfg.scan_layers)
  hooks = to_maxtext.HOOK_FNS[cfg.model_name](hf_cfg_dict, cfg, cfg.scan_layers, saving_to_hf=False)
  abstract, _ = to_maxtext.get_maxtext_model_info(cfg)
  final = [None] * len(abstract)
  for key in validate_and_filter_param_map_keys(param_map.keys(), abstract.keys()):
    idx, shape = to_maxtext._get_maxtext_indices_and_shapes(key, abstract)  # pylint: disable=protected-access
    load_fn = to_maxtext._get_hf_loading_function(param_map[key], getter, hooks.get(key), shape, cfg, key)  # pylint: disable=protected-access
    to_maxtext._get_maxtext_weight(load_fn, idx, shape, key, final, save_dtype, False)  # pylint: disable=protected-access
  names = list(abstract.keys())
  missing = [n for n, v in zip(names, final) if v is None]
  assert not missing, f"MaxText parameters without an HF source: {missing}"
  return dict(zip(names, final))


def _mt_logits(cfg, weights, tokens):
  """Builds the NNX model, places every converted weight (asserted) and returns the logits for `tokens`."""
  mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
  with logical_axis_rules(cfg.logical_axis_rules):
    model = model_creation_utils.get_nnx_create_model_fn(cfg, mesh)()
  placed = set()
  for path, var in nnx.to_flat_state(nnx.state(model)):
    if isinstance(var, nnx.RngState):
      continue
    key = "-".join(
        [variablelib.variable_name_from_type(type(var), allow_register=True)] + list(param_key_parts_from_path(path))
    )
    if key in weights:
      var.set_value(jnp.asarray(np.asarray(weights[key], np.float32)))
      placed.add(key)
  assert placed == set(weights), sorted(set(weights) - placed)
  positions = np.broadcast_to(np.arange(tokens.shape[1], dtype=np.int32), tokens.shape)
  with jax.set_mesh(mesh), logical_axis_rules(cfg.logical_axis_rules):
    logits = model(
        jnp.asarray(tokens, jnp.int32),
        jnp.asarray(positions),
        decoder_segment_ids=jnp.ones(tokens.shape, jnp.int32),
        enable_dropout=False,
    )
  return np.asarray(logits, np.float32)


def max_relative_error(kind, scan_layers, bf16_valued=True, save_dtype="bfloat16", norm_topk_prob=True):
  """max |MaxText - HF| / max |HF| over the logits of the whole tiny model."""
  name, theta, family, tied = MODELS[kind]
  hf_cfg = _hf_config(family, theta, tied, norm_topk_prob)
  hf = _build_hf(hf_cfg, bf16_valued)
  overrides = {"norm_topk_prob": norm_topk_prob} if family == "moe" else {}
  cfg = _mt_config(name, scan_layers, **overrides)
  tokens = np.random.default_rng(0).integers(0, VOCAB, (BATCH, SEQ))
  with tempfile.TemporaryDirectory() as d:
    hf.save_pretrained(d)
    weights = _convert(cfg, d, hf_cfg.to_dict(), save_dtype)
  got = _mt_logits(cfg, weights, tokens)
  ref = hf(input_ids=torch.from_numpy(tokens)).logits.numpy()
  return float(np.abs(got - ref).max() / np.abs(ref).max())


class Qwen3TextVsHFTest(unittest.TestCase):

  def test_dense_tied(self):
    for scan in (False, True):
      self.assertLess(max_relative_error("dense_tied", scan), TOL, f"scan_layers={scan}")

  def test_dense_untied(self):
    for scan in (False, True):
      self.assertLess(max_relative_error("dense_untied", scan), TOL, f"scan_layers={scan}")

  def test_moe(self):
    for scan in (False, True):
      self.assertLess(max_relative_error("moe", scan), TOL, f"scan_layers={scan}")

  def test_tied_head_float32_table(self):
    """float32 checkpoint (`--save_dtype float32`) / float32 training: the tied head must use the same table as
    the input lookup (base: rounded to bfloat16, rel error ~1e-3)."""
    err = max_relative_error("dense_tied", False, bf16_valued=False, save_dtype="float32")
    self.assertLess(err, TOL)


class Qwen3ExportConfigTest(unittest.TestCase):

  YMLS = (
      "qwen3-0.6b",
      "qwen3-1.7b",
      "qwen3-4b",
      "qwen3-4b-thinking-2507",
      "qwen3-8b",
      "qwen3-14b",
      "qwen3-32b",
      "qwen3-30b-a3b",
      "qwen3-30b-a3b-base",
      "qwen3-235b-a22b",
      "qwen3-480b-a35b",
  )

  def test_exported_config_rope_theta(self):
    """The config.json written by to_huggingface (HF_MODEL_CONFIGS[model]) carries the yml's rope theta."""
    from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS  # pylint: disable=import-outside-toplevel

    for name in self.YMLS:
      cfg = _yml_config(name)
      exported = HF_MODEL_CONFIGS[name].to_dict()
      theta = (exported.get("rope_parameters") or {}).get("rope_theta", exported.get("rope_theta"))
      self.assertEqual(float(theta), float(cfg.rope_max_timescale), name)

  def test_export_validation_checks_rope_theta(self):
    """`_validate_or_update_architecture` must refuse an HF config whose rope theta differs from the model's."""
    from maxtext.checkpoint_conversion import to_huggingface  # pylint: disable=import-outside-toplevel
    from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS  # pylint: disable=import-outside-toplevel

    cfg = _yml_config("qwen3-4b", override_model_config=True, rope_max_timescale=5000000)
    with self.assertRaises(ValueError):
      to_huggingface._validate_or_update_architecture(  # pylint: disable=protected-access
          copy.deepcopy(HF_MODEL_CONFIGS["qwen3-4b"]), cfg, override=False
      )

  def test_export_validation_accepts_shipped_moe_configs(self):
    """Exporting a shipped Qwen3-MoE yml must not need --override_model_architecture (base: qwen3-480b-a35b raised
    on intermediate_size, HF 8192 vs MaxText 8 * 2560: the dense FFN width is unused in all-sparse models)."""
    from maxtext.checkpoint_conversion import to_huggingface  # pylint: disable=import-outside-toplevel
    from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS  # pylint: disable=import-outside-toplevel

    for name in ("qwen3-30b-a3b", "qwen3-30b-a3b-base", "qwen3-235b-a22b", "qwen3-480b-a35b"):
      cfg = _yml_config(name)
      to_huggingface._validate_or_update_architecture(  # pylint: disable=protected-access
          copy.deepcopy(HF_MODEL_CONFIGS[name]), cfg, override=False
      )


if __name__ == "__main__":
  unittest.main()
