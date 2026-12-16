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

"""Pure-Python Qwen3.5 family weight-conversion rules (dense, MoE, FP8)."""

from __future__ import annotations

from maxtext.weights import ops
from maxtext.weights.errors import PlanError
from maxtext.weights.rules import (
    Concat,
    Drop,
    Family,
    ModelSpec,
    Names,
    PermuteConv,
    Reshape,
    Rule,
    Split,
    Transpose,
    Unpad,
    WeightConverter,
    WeightRenaming,
)


def _scale_dim(dim: int, block_size: int) -> int:
  return dim if dim < block_size else dim // block_size


def _qkvz_chain(
    mt_key: str,
    hf_qkv: str,
    hf_z: str,
    tmp_prefix: str,
    *,
    h_k: int,
    d_k: int,
    d_v_per_k: int,
    emb: int,
) -> list[Rule]:
  """Emits a linear single-use `__tmp__:*` chain matching legacy concat_qkvz[_scales]_and_transpose."""
  block_size = 2 * d_k + 2 * d_v_per_k
  total_out = h_k * block_size
  q_dim = h_k * d_k
  v_dim = h_k * d_v_per_k
  tq, tk, tv, tz = f"{tmp_prefix}:q", f"{tmp_prefix}:k", f"{tmp_prefix}:v", f"{tmp_prefix}:z"
  tqf, tkf, tvf = f"{tmp_prefix}:qf", f"{tmp_prefix}:kf", f"{tmp_prefix}:vf"
  return [
      WeightConverter(
          mt_key,
          (tq, tk, tv, tz),
          [
              Transpose((1, 0)),
              Reshape((total_out, emb), (h_k, block_size, emb)),
              Split(1, (d_k, d_k, d_v_per_k, d_v_per_k)),
          ],
      ),
      WeightConverter((tq, tk), (tqf, tkf), [Reshape((h_k, d_k, emb), (q_dim, emb))]),
      WeightConverter(tv, tvf, [Reshape((h_k, d_v_per_k, emb), (v_dim, emb))]),
      WeightConverter((tqf, tkf, tvf), hf_qkv, [Concat(0, (q_dim, q_dim, v_dim))]),
      WeightConverter(tz, hf_z, [Reshape((h_k, d_v_per_k, emb), (v_dim, emb))]),
  ]


def _full_attn_rules(mt: str, hf: str, spec: ModelSpec, *, is_fp8: bool) -> list[Rule]:
  """Rules for one full-attention layer's q/k/v/o projections, norms, and blockwise FP8 scales."""
  emb, nq, nkv, hd = spec.emb_dim, spec.num_query_heads, spec.num_kv_heads, spec.head_dim
  out: list[Rule] = [
      WeightConverter(
          f"{mt}-attention-attention-query-kernel",
          f"{hf}.self_attn.q_proj.weight",
          [Reshape((emb, nq, 2 * hd), (emb, 2 * nq * hd)), Transpose((1, 0))],
      ),
      WeightConverter(
          f"{mt}-attention-attention-key-kernel",
          f"{hf}.self_attn.k_proj.weight",
          [Reshape((emb, nkv, hd), (emb, nkv * hd)), Transpose((1, 0))],
      ),
      WeightConverter(
          f"{mt}-attention-attention-value-kernel",
          f"{hf}.self_attn.v_proj.weight",
          [Reshape((emb, nkv, hd), (emb, nkv * hd)), Transpose((1, 0))],
      ),
      WeightConverter(f"{mt}-attention-attention-out-kernel", f"{hf}.self_attn.o_proj.weight", [Transpose((1, 0))]),
      WeightRenaming(f"{mt}-attention-attention-query_norm-scale", f"{hf}.self_attn.q_norm.weight"),
      WeightRenaming(f"{mt}-attention-attention-key_norm-scale", f"{hf}.self_attn.k_norm.weight"),
  ]
  if is_fp8 and spec.weight_block_size is not None:
    b = spec.weight_block_size
    # MaxText blocks the heads and width axes separately; HF blocks their flattened product.
    bad = [
        f"{name} scale: per-axis blocks of (heads={h}, width={w}) differ from HF 2D blocks at weight_block_size={b}"
        for name, h, w in (("query", nq, 2 * hd), ("key/value", nkv, hd))
        if _scale_dim(h, b) * _scale_dim(w, b) != _scale_dim(h * w, b)
    ]
    if bad:
      raise PlanError("quant_block_indivisible", bad)
    eb, nqb, nkvb = _scale_dim(emb, b), _scale_dim(nq, b), _scale_dim(nkv, b)
    hb, h2b = _scale_dim(hd, b), _scale_dim(2 * hd, b)
    out.extend(
        [
            WeightConverter(
                f"{mt}-attention-attention-query-kernel_scale",
                f"{hf}.self_attn.q_proj.weight_scale_inv",
                [Reshape((eb, nqb, h2b), (eb, nqb * h2b)), Transpose((1, 0))],
            ),
            WeightConverter(
                f"{mt}-attention-attention-key-kernel_scale",
                f"{hf}.self_attn.k_proj.weight_scale_inv",
                [Reshape((eb, nkvb, hb), (eb, nkvb * hb)), Transpose((1, 0))],
            ),
            WeightConverter(
                f"{mt}-attention-attention-value-kernel_scale",
                f"{hf}.self_attn.v_proj.weight_scale_inv",
                [Reshape((eb, nkvb, hb), (eb, nkvb * hb)), Transpose((1, 0))],
            ),
            WeightConverter(
                f"{mt}-attention-attention-out-kernel_scale",
                f"{hf}.self_attn.o_proj.weight_scale_inv",
                [Transpose((1, 0))],
            ),
        ]
    )
  return out


def _gdn_rules(layer_idx: int, mt: str, hf: str, spec: ModelSpec, *, is_fp8: bool) -> list[Rule]:
  """Rules for one Gated DeltaNet layer: qkvz chain, b/a split, conv, norms, out_proj, and FP8 scales."""
  h_k, h_v = spec.gdn_num_key_heads, spec.gdn_num_value_heads
  d_k, d_v = spec.gdn_key_head_dim, spec.gdn_value_head_dim
  v_per_k = h_v // h_k
  emb = spec.emb_dim
  out = _qkvz_chain(
      f"{mt}-attention-in_proj_qkvz-kernel",
      f"{hf}.linear_attn.in_proj_qkv.weight",
      f"{hf}.linear_attn.in_proj_z.weight",
      f"{ops.TMP_KEY_PREFIX}l{layer_idx}_qkvz",
      h_k=h_k,
      d_k=d_k,
      d_v_per_k=v_per_k * d_v,
      emb=emb,
  )
  out.extend(
      [
          WeightConverter(
              f"{mt}-attention-in_proj_ba-kernel",
              (f"{hf}.linear_attn.in_proj_b.weight", f"{hf}.linear_attn.in_proj_a.weight"),
              [
                  Transpose((1, 0)),
                  Reshape((2 * h_v, emb), (h_k, 2 * v_per_k, emb)),
                  Split(1, (v_per_k, v_per_k)),
                  Reshape((h_k, v_per_k, emb), (h_v, emb)),
              ],
          ),
          WeightConverter(f"{mt}-attention-conv1d-kernel", f"{hf}.linear_attn.conv1d.weight", [PermuteConv((2, 1, 0))]),
          WeightRenaming(f"{mt}-attention-A_log", f"{hf}.linear_attn.A_log"),
          WeightRenaming(f"{mt}-attention-dt_bias", f"{hf}.linear_attn.dt_bias"),
          WeightRenaming(f"{mt}-attention-norm-rms_norm-scale", f"{hf}.linear_attn.norm.weight"),
          WeightConverter(f"{mt}-attention-out_proj-kernel", f"{hf}.linear_attn.out_proj.weight", [Transpose((1, 0))]),
      ]
  )
  if is_fp8 and spec.weight_block_size is not None:
    b = spec.weight_block_size
    out.extend(
        _qkvz_chain(
            f"{mt}-attention-in_proj_qkvz-kernel_scale",
            f"{hf}.linear_attn.in_proj_qkv.weight_scale_inv",
            f"{hf}.linear_attn.in_proj_z.weight_scale_inv",
            f"{ops.TMP_KEY_PREFIX}l{layer_idx}_qkvz_scale",
            h_k=h_k,
            d_k=d_k // b,
            d_v_per_k=(v_per_k * d_v) // b,
            emb=_scale_dim(emb, b),
        )
    )
    out.append(
        WeightConverter(
            f"{mt}-attention-out_proj-kernel_scale",
            f"{hf}.linear_attn.out_proj.weight_scale_inv",
            [Transpose((1, 0))],
        )
    )
  return out


def _mlp_rules(mt: str, hf: str, spec: ModelSpec, *, is_fp8: bool) -> list[Rule]:
  """Rules for one layer's dense MLP, or its router, shared expert, and routed experts when MoE."""
  if spec.num_experts <= 1:
    dense_keys = (("wi_0", "gate_proj"), ("wi_1", "up_proj"), ("wo", "down_proj"))
    dense: list[Rule] = [
        WeightConverter(f"{mt}-mlp-{mt_key}-kernel", f"{hf}.mlp.{hf_key}.weight", [Transpose((1, 0))])
        for mt_key, hf_key in dense_keys
    ]
    if is_fp8:
      dense.extend(
          WeightConverter(f"{mt}-mlp-{mt_key}-kernel_scale", f"{hf}.mlp.{hf_key}.weight_scale_inv", [Transpose((1, 0))])
          for mt_key, hf_key in dense_keys
      )
    return dense
  out: list[Rule] = [
      WeightConverter(f"{mt}-mlp-routed_experts-gate-kernel", f"{hf}.mlp.gate.weight", [Transpose((1, 0))])
  ]
  if spec.shared_experts > 0:
    out.extend(
        [
            WeightConverter(
                f"{mt}-mlp-shared_expert-wi_0-kernel", f"{hf}.mlp.shared_expert.gate_proj.weight", [Transpose((1, 0))]
            ),
            WeightConverter(
                f"{mt}-mlp-shared_expert-wi_1-kernel", f"{hf}.mlp.shared_expert.up_proj.weight", [Transpose((1, 0))]
            ),
            WeightConverter(
                f"{mt}-mlp-shared_expert-wo-kernel", f"{hf}.mlp.shared_expert.down_proj.weight", [Transpose((1, 0))]
            ),
            WeightConverter(
                f"{mt}-mlp-shared_expert_gate-kernel", f"{hf}.mlp.shared_expert_gate.weight", [Transpose((1, 0))]
            ),
        ]
    )
    if is_fp8:
      out.extend(
          [
              WeightConverter(
                  f"{mt}-mlp-shared_expert-wi_0-kernel_scale",
                  f"{hf}.mlp.shared_expert.gate_proj.weight_scale_inv",
                  [Transpose((1, 0))],
              ),
              WeightConverter(
                  f"{mt}-mlp-shared_expert-wi_1-kernel_scale",
                  f"{hf}.mlp.shared_expert.up_proj.weight_scale_inv",
                  [Transpose((1, 0))],
              ),
              WeightConverter(
                  f"{mt}-mlp-shared_expert-wo-kernel_scale",
                  f"{hf}.mlp.shared_expert.down_proj.weight_scale_inv",
                  [Transpose((1, 0))],
              ),
          ]
      )
  # Protocol §3 canonical 3D MoE uses 3 separate .weight keys; offline disk fusion lives in HF Layout.rules.
  out.extend(
      [
          WeightConverter(f"{mt}-mlp-routed_experts-wi_0", f"{hf}.mlp.experts.gate_proj.weight", [Transpose((0, 2, 1))]),
          WeightConverter(f"{mt}-mlp-routed_experts-wi_1", f"{hf}.mlp.experts.up_proj.weight", [Transpose((0, 2, 1))]),
          WeightConverter(f"{mt}-mlp-routed_experts-wo", f"{hf}.mlp.experts.down_proj.weight", [Transpose((0, 2, 1))]),
      ]
  )
  if is_fp8:
    out.extend(
        [
            WeightConverter(
                f"{mt}-mlp-routed_experts-wi_0_scale",
                f"{hf}.mlp.experts.gate_proj.weight_scale_inv",
                [Transpose((0, 2, 1))],
            ),
            WeightConverter(
                f"{mt}-mlp-routed_experts-wi_1_scale",
                f"{hf}.mlp.experts.up_proj.weight_scale_inv",
                [Transpose((0, 2, 1))],
            ),
            WeightConverter(
                f"{mt}-mlp-routed_experts-wo_scale",
                f"{hf}.mlp.experts.down_proj.weight_scale_inv",
                [Transpose((0, 2, 1))],
            ),
        ]
    )
  return out


def _embed_and_lm_head_rules(spec: ModelSpec) -> list[Rule]:
  """Rules for token embeddings, final decoder norm, and tied/untied LM head with optional vocab unpadding."""
  hf_prefix = spec.hf_prefix
  vocab_pad = (spec.vocab_size - spec.hf_vocab_size) if spec.hf_vocab_size is not None else 0
  embed_rule: Rule = (
      WeightConverter("params-token_embedder-embedding", f"{hf_prefix}.embed_tokens.weight", [Unpad(0, (0, vocab_pad))])
      if vocab_pad > 0
      else WeightRenaming("params-token_embedder-embedding", f"{hf_prefix}.embed_tokens.weight")
  )
  out: list[Rule] = [
      embed_rule,
      WeightRenaming("params-decoder-decoder_norm-scale", f"{hf_prefix}.norm.weight"),
  ]
  if spec.tie_word_embeddings:
    out.append(Drop(Names.HF, "lm_head.weight", "tied to embed_tokens", optional=True))
  else:
    lm_steps = [Transpose((1, 0)), Unpad(0, (0, vocab_pad))] if vocab_pad > 0 else [Transpose((1, 0))]
    out.append(WeightConverter("params-decoder-logits_dense-kernel", "lm_head.weight", lm_steps))
  return out


def qwen3_5_rules(spec: ModelSpec) -> list[Rule]:
  """Builds the flat canonical bidirectional rule list for Qwen3.5 dense, MoE, and FP8 text variants."""
  is_fp8 = spec.weight_dtype == ops.np_dtype("float8_e4m3fn")
  if is_fp8 and spec.weight_block_size is None:
    raise PlanError("invalid_rule", ["Qwen3.5 FP8 rules cover blockwise scales only (weight_block_size is None)"])
  hf_prefix = spec.hf_prefix
  out = _embed_and_lm_head_rules(spec)

  cycle = spec.inhomogeneous_layer_cycle_interval
  for i in range(spec.num_decoder_layers):
    mt = f"params-decoder-layers_{i}"
    hf = f"{hf_prefix}.layers.{i}"
    out.append(WeightRenaming(f"{mt}-input_layernorm-scale", f"{hf}.input_layernorm.weight"))
    out.append(WeightRenaming(f"{mt}-post_attention_layernorm-scale", f"{hf}.post_attention_layernorm.weight"))
    if (i % cycle + 1) % cycle == 0:
      out.extend(_full_attn_rules(mt, hf, spec, is_fp8=is_fp8))
    else:
      out.extend(_gdn_rules(i, mt, hf, spec, is_fp8=is_fp8))
    out.extend(_mlp_rules(mt, hf, spec, is_fp8=is_fp8))

  return out


QWEN3_5_DENSE_FAMILY = Family(
    name="qwen3_5_dense",
    rules=qwen3_5_rules,
    model_names=("qwen3.5-9b",),
    test_configs=("qwen3.5-9b",),
)

QWEN3_5_MOE_FAMILY = Family(
    name="qwen3_5_moe",
    rules=qwen3_5_rules,
    model_names=(
        "qwen3.5-35b-a3b",
        "qwen3.5-35b-a3b-fp8",
        "qwen3.5-35b-fp8",
        "qwen3.5-397b-a17b",
        "qwen3.5-397b-a17b-fp8",
    ),
    test_configs=(
        "qwen3.5-35b-a3b",
        "qwen3.5-35b-a3b-fp8",
        "qwen3.5-397b-a17b",
        "qwen3.5-397b-a17b-fp8",
    ),
)

FAMILIES: tuple[Family, ...] = (QWEN3_5_DENSE_FAMILY, QWEN3_5_MOE_FAMILY)
