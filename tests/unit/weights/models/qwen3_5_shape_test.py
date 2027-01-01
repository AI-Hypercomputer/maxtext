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

"""Checkpoint 1 shape parity gate: `build_plan` HF shapes vs. `hf_shape.QWEN3_5_HF_WEIGHTS_TO_SHAPE`."""

from __future__ import annotations

import time
import types
import unittest

import ml_dtypes
import numpy as np

from maxtext.checkpoint_conversion.utils import hf_shape
from maxtext.weights import models
from maxtext.weights import plan as w_plan
from maxtext.weights.layout import Layout, LeafSpec, Names, ScanInfo
from maxtext.weights.rules import ModelSpec


def _qwen35_cfg(
    model_name: str,
    *,
    num_layers: int,
    emb: int,
    nq: int,
    nkv: int,
    hd: int,
    mlp: int,
    num_experts: int,
    moe_mlp: int,
    vocab: int,
    gdn_hk: int,
    gdn_hv: int,
    gdn_dk: int,
    gdn_dv: int,
) -> tuple[types.SimpleNamespace, dict[str, int]]:
  """Builds a paired MaxText config namespace and HF config dict for Qwen3.5 shape checks."""
  cfg = types.SimpleNamespace(
      model_name=model_name,
      decoder_block="qwen3_5",
      num_decoder_layers=num_layers,
      emb_dim=emb,
      num_query_heads=nq,
      num_kv_heads=nkv,
      head_dim=hd,
      mlp_dim=mlp,
      moe_mlp_dim=moe_mlp,
      vocab_size=vocab,
      num_experts=num_experts,
      shared_experts=1 if num_experts > 1 else 0,
      logits_via_embedding=False,
      inhomogeneous_layer_cycle_interval=4,
      param_scan_axis=1,
      scan_layers=True,
      weight_dtype="bfloat16",
      weight_block_size=None,
      gdn_num_key_heads=gdn_hk,
      gdn_num_value_heads=gdn_hv,
      gdn_key_head_dim=gdn_dk,
      gdn_value_head_dim=gdn_dv,
      gdn_conv_kernel_dim=4,
      use_multimodal=False,
  )
  hf_cfg = {
      "hidden_size": emb,
      "num_hidden_layers": num_layers,
      "vocab_size": vocab,
      "num_attention_heads": nq,
      "num_key_value_heads": nkv,
      "num_experts": num_experts if num_experts > 1 else 0,
      "head_dim": hd,
      "linear_conv_kernel_dim": 4,
      "linear_key_head_dim": gdn_dk,
      "linear_value_head_dim": gdn_dv,
      "linear_num_key_heads": gdn_hk,
      "linear_num_value_heads": gdn_hv,
      "moe_intermediate_size": moe_mlp,
      "shared_expert_intermediate_size": moe_mlp,
      "intermediate_size": mlp,
      "full_attention_interval": 4,
  }
  return cfg, hf_cfg


def _scanned_leaf_specs(cfg: types.SimpleNamespace) -> tuple[dict[str, LeafSpec], ScanInfo]:
  """Builds metadata-only scanned MaxText `LeafSpec`s for a Qwen3.5 config (zero tensor allocation)."""
  bf16, f32 = np.dtype(ml_dtypes.bfloat16), np.dtype(np.float32)
  cycle = cfg.inhomogeneous_layer_cycle_interval
  blocks, slots = cfg.num_decoder_layers // cycle, cycle - 1
  emb, nq, nkv, hd = cfg.emb_dim, cfg.num_query_heads, cfg.num_kv_heads, cfg.head_dim
  hk, hv, dk, dv = cfg.gdn_num_key_heads, cfg.gdn_num_value_heads, cfg.gdn_key_head_dim, cfg.gdn_value_head_dim
  conv_c = 2 * hk * dk + hv * dv
  qkvz = 2 * hk * dk + 2 * hv * dv

  leaves: dict[str, LeafSpec] = {
      "params-token_embedder-embedding": LeafSpec((cfg.vocab_size, emb), bf16),
      "params-decoder-decoder_norm-scale": LeafSpec((emb,), bf16),
      "params-decoder-logits_dense-kernel": LeafSpec((emb, cfg.vocab_size), bf16),
      "params-decoder-layers-local_layers-input_layernorm-scale": LeafSpec((emb, blocks, slots), bf16),
      "params-decoder-layers-local_layers-post_attention_layernorm-scale": LeafSpec((emb, blocks, slots), bf16),
      "params-decoder-layers-local_layers-attention-in_proj_qkvz-kernel": LeafSpec((emb, blocks, slots, qkvz), bf16),
      "params-decoder-layers-local_layers-attention-in_proj_ba-kernel": LeafSpec((emb, blocks, slots, 2 * hv), bf16),
      "params-decoder-layers-local_layers-attention-conv1d-kernel": LeafSpec(
          (cfg.gdn_conv_kernel_dim, blocks, slots, 1, conv_c), bf16
      ),
      "params-decoder-layers-local_layers-attention-A_log": LeafSpec((hv, blocks, slots), f32),
      "params-decoder-layers-local_layers-attention-dt_bias": LeafSpec((hv, blocks, slots), bf16),
      "params-decoder-layers-local_layers-attention-norm-rms_norm-scale": LeafSpec((dv, blocks, slots), bf16),
      "params-decoder-layers-local_layers-attention-out_proj-kernel": LeafSpec((hv * dv, blocks, slots, emb), bf16),
      "params-decoder-layers-global_layer-input_layernorm-scale": LeafSpec((emb, blocks), bf16),
      "params-decoder-layers-global_layer-post_attention_layernorm-scale": LeafSpec((emb, blocks), bf16),
      "params-decoder-layers-global_layer-attention-attention-query-kernel": LeafSpec((emb, blocks, nq, 2 * hd), bf16),
      "params-decoder-layers-global_layer-attention-attention-key-kernel": LeafSpec((emb, blocks, nkv, hd), bf16),
      "params-decoder-layers-global_layer-attention-attention-value-kernel": LeafSpec((emb, blocks, nkv, hd), bf16),
      "params-decoder-layers-global_layer-attention-attention-out-kernel": LeafSpec((nq * hd, blocks, emb), bf16),
      "params-decoder-layers-global_layer-attention-attention-query_norm-scale": LeafSpec((hd, blocks), bf16),
      "params-decoder-layers-global_layer-attention-attention-key_norm-scale": LeafSpec((hd, blocks), bf16),
  }
  for sub, ax_dims in (("local_layers", (blocks, slots)), ("global_layer", (blocks,))):
    p = f"params-decoder-layers-{sub}-mlp"
    if cfg.num_experts > 1:
      e, moe = cfg.num_experts, cfg.moe_mlp_dim
      leaves[f"{p}-routed_experts-gate-kernel"] = LeafSpec((emb, *ax_dims, e), bf16)
      leaves[f"{p}-shared_expert-wi_0-kernel"] = LeafSpec((emb, *ax_dims, moe), bf16)
      leaves[f"{p}-shared_expert-wi_1-kernel"] = LeafSpec((emb, *ax_dims, moe), bf16)
      leaves[f"{p}-shared_expert-wo-kernel"] = LeafSpec((moe, *ax_dims, emb), bf16)
      leaves[f"{p}-shared_expert_gate-kernel"] = LeafSpec((emb, *ax_dims, 1), bf16)
      leaves[f"{p}-routed_experts-wi_0"] = LeafSpec((e, *ax_dims, emb, moe), bf16)
      leaves[f"{p}-routed_experts-wi_1"] = LeafSpec((e, *ax_dims, emb, moe), bf16)
      leaves[f"{p}-routed_experts-wo"] = LeafSpec((e, *ax_dims, moe, emb), bf16)
    else:
      leaves[f"{p}-wi_0-kernel"] = LeafSpec((emb, *ax_dims, cfg.mlp_dim), bf16)
      leaves[f"{p}-wi_1-kernel"] = LeafSpec((emb, *ax_dims, cfg.mlp_dim), bf16)
      leaves[f"{p}-wo-kernel"] = LeafSpec((cfg.mlp_dim, *ax_dims, emb), bf16)
  return leaves, ScanInfo(num_layers=cfg.num_decoder_layers, cycle=cycle, scan_axis=1)


def _canonical_expected_shapes(hf_cfg: dict[str, int]) -> dict[str, tuple[int, ...]]:
  """Translates `QWEN3_5_HF_WEIGHTS_TO_SHAPE` string keys into Protocol §3 3-key MoE shapes."""
  raw = {k: tuple(v) for k, v in hf_shape.QWEN3_5_HF_WEIGHTS_TO_SHAPE(hf_cfg).items() if isinstance(k, str)}
  expected: dict[str, tuple[int, ...]] = {}
  for key, shape in raw.items():
    if key.endswith(".mlp.experts.gate_up_proj"):
      base = key[: -len("gate_up_proj")]
      half = (shape[0], shape[1] // 2, shape[2])
      expected[f"{base}gate_proj.weight"] = half
      expected[f"{base}up_proj.weight"] = half
    elif key.endswith(".mlp.experts.down_proj"):
      expected[f"{key}.weight"] = shape
    else:
      expected[key] = shape
  return expected


class Qwen35ShapeParityTest(unittest.TestCase):
  """Verifies derived `build_plan` HF shapes against `QWEN3_5_HF_WEIGHTS_TO_SHAPE`."""

  def _assert_matches_hf_shape(self, cfg: types.SimpleNamespace, hf_cfg: dict[str, int]) -> float:
    """Asserts derived `build_plan` HF shapes match `QWEN3_5_HF_WEIGHTS_TO_SHAPE` and returns build time."""
    spec = ModelSpec.from_configs(cfg, hf_cfg)
    leaves, scan = _scanned_leaf_specs(cfg)
    src = Layout(
        names=Names.MAXTEXT,
        leaves=leaves,
        rules=scan.layout_rules(leaves),
        expert_axis_grouped=True if cfg.num_experts > 1 else None,
    )
    t0 = time.monotonic()
    plan = w_plan.build_plan(models.rules_for(cfg.model_name, spec), src, Layout(names=Names.HF))
    elapsed = time.monotonic() - t0
    expected = _canonical_expected_shapes(hf_cfg)
    got = {k: v.shape for k, v in plan.targets.items()}
    self.assertEqual(set(got), set(expected))
    self.assertEqual(got, expected)
    self.assertGreater(len(got), 0)
    return elapsed

  def test_qwen35_9b_dense_and_35b_moe_shapes_match(self):
    self._assert_matches_hf_shape(
        *_qwen35_cfg(
            "qwen3.5-9b",
            num_layers=8,
            emb=128,
            nq=4,
            nkv=2,
            hd=256,
            mlp=256,
            num_experts=1,
            moe_mlp=0,
            vocab=512,
            gdn_hk=2,
            gdn_hv=4,
            gdn_dk=16,
            gdn_dv=16,
        )
    )
    self._assert_matches_hf_shape(
        *_qwen35_cfg(
            "qwen3.5-35b-a3b",
            num_layers=8,
            emb=128,
            nq=4,
            nkv=2,
            hd=256,
            mlp=0,
            num_experts=8,
            moe_mlp=64,
            vocab=512,
            gdn_hk=2,
            gdn_hv=4,
            gdn_dk=16,
            gdn_dv=16,
        )
    )

  def test_qwen35_397b_full_geometry_shapes_and_plan_time_under_5s(self):
    cfg, hf_cfg = _qwen35_cfg(
        "qwen3.5-397b-a17b",
        num_layers=60,
        emb=4096,
        nq=32,
        nkv=2,
        hd=256,
        mlp=0,
        num_experts=512,
        moe_mlp=1024,
        vocab=248320,
        gdn_hk=16,
        gdn_hv=64,
        gdn_dk=128,
        gdn_dv=128,
    )
    elapsed = self._assert_matches_hf_shape(cfg, hf_cfg)
    self.assertLess(elapsed, 5.0, f"397B plan build took {elapsed:.2f}s (gate < 5.0s)")


if __name__ == "__main__":
  unittest.main()
