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

"""Unit tests for DeepSeek4VllmTorchLayout."""

from __future__ import annotations

import types
import unittest

from flax import nnx, traverse_util
import jax
import jax.numpy as jnp
from maxtext.integration.vllm.vllm_torch_deepseek4 import DeepSeek4VllmTorchLayout
import numpy as np


def _make_dsv4_layer(rng: np.random.Generator, *, comp_type: str, dims: dict) -> dict:
  h = dims["emb_dim"]
  q_lora = dims["q_lora_rank"]
  n_heads = dims["num_query_heads"]
  head_dim = dims["head_dim"]
  o_groups = dims["o_groups"]
  o_lora = dims["o_lora_rank"]
  in_per_group = (n_heads * head_dim) // o_groups
  hc_k = dims["mhc_expansion_rate"]
  idx_heads = dims["indexer_n_heads"]
  idx_dim = dims["indexer_head_dim"]
  n_exp = dims["num_experts"]
  moe_i = dims["moe_mlp_dim"]

  def r(*shape):
    return jnp.asarray(rng.standard_normal(shape).astype(np.float32))

  layer = {
      "pre_self_attention_layer_norm": {"scale": r(h)},
      "post_self_attention_layer_norm": {"scale": r(h)},
      "mhc_attention": {
          "mhc_norm": {"scale": jnp.ones((h,), dtype=jnp.float32)},
          "pre_alpha": r(hc_k * h, hc_k),
          "post_alpha": r(hc_k * h, hc_k),
          "res_alpha": r(hc_k * h, hc_k * hc_k),
          "pre_beta": r(hc_k),
          "post_beta": r(hc_k),
          "res_beta": r(hc_k, hc_k),
          "pre_alpha_scale": r(1),
          "post_alpha_scale": r(1),
          "res_alpha_scale": r(1),
      },
      "mhc_mlp": {
          "mhc_norm": {"scale": jnp.ones((h,), dtype=jnp.float32)},
          "pre_alpha": r(hc_k * h, hc_k),
          "post_alpha": r(hc_k * h, hc_k),
          "res_alpha": r(hc_k * h, hc_k * hc_k),
          "pre_beta": r(hc_k),
          "post_beta": r(hc_k),
          "res_beta": r(hc_k, hc_k),
          "pre_alpha_scale": r(1),
          "post_alpha_scale": r(1),
          "res_alpha_scale": r(1),
      },
      "self_attention": {
          "q_norm": {"scale": r(q_lora)},
          "kv_norm": {"scale": r(head_dim)},
          "wq_a": {"kernel": r(h, q_lora)},
          "wq_b": {"kernel": r(q_lora, n_heads, head_dim)},
          "wkv": {"kernel": r(h, 1, head_dim)},
          "sinks": r(n_heads),
          "o_a_proj": {"kernel": r(o_groups, in_per_group, o_lora)},
          "o_b_proj": {"kernel": r(o_groups * o_lora, h)},
      },
      "mlp": {
          "MoeBlock_0": {
              "gate": {"kernel": r(h, n_exp)},
              "wi_0": r(n_exp, h, moe_i),
              "wi_1": r(n_exp, h, moe_i),
              "wo": r(n_exp, moe_i, h),
          },
          "shared_experts": {
              "wi_0": {"kernel": r(h, moe_i)},
              "wi_1": {"kernel": r(h, moe_i)},
              "wo": {"kernel": r(moe_i, h)},
          },
      },
  }
  if comp_type == "hca":
    layer["self_attention"]["hca_compressor"] = {
        "kv_proj": {"kernel": r(h, head_dim)},
        "gate_proj": {"kernel": r(h, head_dim)},
        "kv_norm": {"scale": r(head_dim)},
        "position_bias": r(128, head_dim),
    }
  elif comp_type == "csa":
    # CSA uses overlap=True (coff=2): kv_proj/gate_proj have width 2*head_dim
    # while kv_norm.scale stays head_dim (and 2*idx_dim vs idx_dim for indexer).
    layer["self_attention"]["csa_compressor"] = {
        "kv_proj": {"kernel": r(h, 2 * head_dim)},
        "gate_proj": {"kernel": r(h, 2 * head_dim)},
        "kv_norm": {"scale": r(head_dim)},
        "position_bias": r(4, 2 * head_dim),
        "indexer": {
            "kv_proj": {"kernel": r(h, 2 * idx_dim)},
            "gate_proj": {"kernel": r(h, 2 * idx_dim)},
            "kv_norm": {"scale": r(idx_dim)},
            "position_bias": r(4, 2 * idx_dim),
            "q_proj": {"kernel": r(q_lora, idx_heads, idx_dim)},
            "weights_proj": {"kernel": r(h, idx_heads)},
        },
    }
  return layer


class DeepSeek4VllmTorchLayoutTest(unittest.TestCase):

  def test_hybrid_scanned_fp4_and_fp8_parity(self):
    rng = np.random.default_rng(42)
    dims = {
        "num_layers": 7,
        "vocab_size": 256,
        "emb_dim": 256,
        "q_lora_rank": 64,
        "num_query_heads": 16,
        "head_dim": 64,
        "o_groups": 4,
        "o_lora_rank": 32,
        "mhc_expansion_rate": 4,
        "indexer_n_heads": 8,
        "indexer_head_dim": 32,
        "num_experts": 8,
        "moe_mlp_dim": 128,
    }
    scan_axis = 1
    raw_layers = [
        _make_dsv4_layer(rng, comp_type="hca", dims=dims),
        _make_dsv4_layer(rng, comp_type="hca", dims=dims),
        _make_dsv4_layer(rng, comp_type="csa", dims=dims),
        _make_dsv4_layer(rng, comp_type="hca", dims=dims),
        _make_dsv4_layer(rng, comp_type="csa", dims=dims),
        _make_dsv4_layer(rng, comp_type="hca", dims=dims),
        _make_dsv4_layer(rng, comp_type="csa", dims=dims),
    ]
    hc_k = dims["mhc_expansion_rate"]
    h = dims["emb_dim"]
    src_tree = {
        "params": {
            "token_embedder": {
                "embedding": jnp.asarray(rng.standard_normal((dims["vocab_size"], h)).astype(np.float32))
            },
            "decoder": {
                "decoder_norm": {"scale": jnp.asarray(rng.standard_normal((h,)).astype(np.float32))},
                "logits_dense": {
                    "kernel": jnp.asarray(rng.standard_normal((h, dims["vocab_size"])).astype(np.float32))
                },
                "hc_head": {
                    "hc_fn": jnp.asarray(rng.standard_normal((hc_k * h, hc_k)).astype(np.float32)),
                    "hc_base": jnp.asarray(rng.standard_normal((hc_k,)).astype(np.float32)),
                    "hc_scale": jnp.asarray(rng.standard_normal((1,)).astype(np.float32)),
                },
                "layers_0": raw_layers[0],
                "layers_1": raw_layers[1],
                "layers_2": raw_layers[2],
                "scanned_blocks": {
                    "layers_0": jax.tree_util.tree_map(
                        lambda *xs: jnp.stack(xs, axis=scan_axis), raw_layers[3], raw_layers[5]
                    ),
                    "layers_1": jax.tree_util.tree_map(
                        lambda *xs: jnp.stack(xs, axis=scan_axis), raw_layers[4], raw_layers[6]
                    ),
                },
            },
        }
    }
    cfg = types.SimpleNamespace(
        num_decoder_layers=dims["num_layers"],
        param_scan_axis=scan_axis,
        emb_dim=h,
        moe_mlp_dim=dims["moe_mlp_dim"],
        base_moe_mlp_dim=dims["moe_mlp_dim"],
        fp8_moe=False,
        rollout_fp8_moe=False,
        moe_weight_block_size=256,
    )

    out = DeepSeek4VllmTorchLayout(cfg, mesh=None, sampler_tp=1).convert(src_tree)
    flat_out = {
        ".".join(k): (v.get_value() if isinstance(v, nnx.Variable) else v)
        for k, v in traverse_util.flatten_dict(out).items()
    }
    self.assertEqual(len(flat_out), 241)
    self.assertEqual(flat_out["hc_head_fn"].shape, (hc_k, hc_k * h))

    for idx in range(dims["num_layers"]):
      pfx = f"layers.{idx}."
      ref = raw_layers[idx]
      is_csa = idx in (2, 4, 6)

      wo_a_w = flat_out[pfx + "attn.wo_a.weight"]
      wo_a_s = flat_out[pfx + "attn.wo_a.weight_scale"]
      self.assertEqual(wo_a_w.dtype, jnp.float8_e4m3fn)
      self.assertEqual(wo_a_w.shape, (256, 128))
      self.assertEqual(wo_a_s.shape, (128,))
      ref_wo_a_t = np.asarray(ref["self_attention"]["o_a_proj"]["kernel"]).transpose(1, 0, 2).reshape(256, 128)
      deq_wo_a = np.asarray(wo_a_w.astype(jnp.float32)) * np.asarray(wo_a_s)[None, :]
      self.assertLess(np.linalg.norm(deq_wo_a - ref_wo_a_t) / np.linalg.norm(ref_wo_a_t), 0.05)

      coff = 2 if is_csa else 1
      self.assertEqual(
          flat_out[pfx + "attn.compressor.fused_wkv_wgate.weight"].shape,
          (h, 2 * coff * dims["head_dim"]),
      )
      self.assertEqual(flat_out[pfx + "attn.compressor.norm.weight"].shape, (dims["head_dim"],))
      self.assertEqual((pfx + "attn.indexer.wq_b.weight") in flat_out, is_csa)
      if is_csa:
        self.assertEqual(
            flat_out[pfx + "attn.indexer.compressor.fused_wkv_wgate.weight"].shape,
            (h, 4 * dims["indexer_head_dim"]),
        )
        self.assertEqual(
            flat_out[pfx + "attn.indexer.compressor.norm.weight"].shape,
            (dims["indexer_head_dim"],),
        )
        self.assertEqual(
            flat_out[pfx + "attn.indexer.weights_proj.weight"].shape,
            (dims["indexer_n_heads"], h),
        )

      w13 = flat_out[pfx + "ffn.experts.routed_experts.w13_weight"]
      w2 = flat_out[pfx + "ffn.experts.routed_experts.w2_weight"]
      w2_s = flat_out[pfx + "ffn.experts.routed_experts.w2_weight_scale"]
      self.assertEqual(w13.dtype, jnp.float4_e2m1fn)
      self.assertEqual(w13.shape, (dims["num_experts"], h, 2 * dims["moe_mlp_dim"]))
      self.assertEqual(w2.dtype, jnp.float4_e2m1fn)
      self.assertEqual(w2_s.shape, (dims["num_experts"], 1, 1, h))
      deq_w2 = np.asarray(w2.astype(jnp.float32)) * np.asarray(w2_s)[:, 0, 0, :][:, None, :]
      ref_w2 = np.asarray(ref["mlp"]["MoeBlock_0"]["wo"])
      self.assertLess(np.linalg.norm(deq_w2 - ref_w2) / np.linalg.norm(ref_w2), 0.25)

    # Verify FP8 routed experts emit per-channel [E, 1, 1, N] scales even when block_size < K.
    cfg_fp8 = types.SimpleNamespace(**{**vars(cfg), "fp8_moe": True, "moe_weight_block_size": 64})
    out_fp8 = DeepSeek4VllmTorchLayout(cfg_fp8, mesh=None, sampler_tp=1).convert(src_tree)
    flat_fp8 = {
        ".".join(k): (v.get_value() if isinstance(v, nnx.Variable) else v)
        for k, v in traverse_util.flatten_dict(out_fp8).items()
    }
    self.assertEqual(
        flat_fp8["layers.0.ffn.experts.routed_experts.w13_weight_scale_inv"].shape,
        (dims["num_experts"], 1, 1, 2 * dims["moe_mlp_dim"]),
    )
    self.assertEqual(
        flat_fp8["layers.0.ffn.experts.routed_experts.w2_weight_scale_inv"].shape,
        (dims["num_experts"], 1, 1, h),
    )


if __name__ == "__main__":
  unittest.main()
