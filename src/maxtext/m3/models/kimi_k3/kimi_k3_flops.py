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

"""Per-device training TFLOPs calculation for the Kimi-K3 m3 model family.

Registered in `maxtext.m3.models.MODEL_FLOPS_REGISTRY` so
`maxtext_utils.calculate_tflops_training_per_device` dispatches here when
`use_m3_model=True` without introducing a dependency cycle back into
`maxtext.utils.maxtext_utils`.
"""

from typing import Any


def _kda_flops_per_layer(config: Any) -> tuple[float, float]:
  """Forward FLOPs for one KDA linear attention layer, split into `(weight_flops, attention_flops)`."""
  batch = config.per_device_batch_size
  seq_len = config.max_target_length
  emb_dim = config.emb_dim
  num_heads = config.num_query_heads
  head_dim = config.head_dim
  proj_size = num_heads * head_dim
  conv_k = config.short_conv_kernel_size
  tokens = batch * seq_len

  # Projections: q, k, v, g (each E -> H*D), f_a (E -> D), f_b (D -> H*D), b (E -> H), out (H*D -> E).
  proj_flops = (
      2 * tokens * (emb_dim * (4 * proj_size + head_dim + num_heads) + head_dim * proj_size + proj_size * emb_dim)
  )
  # 3 depthwise causal 1D convolutions (Q, K, V) of width `conv_k` over `proj_size` channels.
  conv_flops = 2 * tokens * 3 * conv_k * proj_size
  # Core KDA chunked / recurrent state update: 8 * H * D^2 FLOPs per token (4 O(D^2) FMA ops).
  core_flops = tokens * num_heads * head_dim * head_dim * 8
  return proj_flops + conv_flops, core_flops


def _mla_flops_per_layer(config: Any) -> tuple[float, float]:
  """Forward FLOPs for one output-gated NoPE MLA layer, split into `(weight_flops, attention_flops)`."""
  batch = config.per_device_batch_size
  seq_len = config.max_target_length
  emb_dim = config.emb_dim
  num_heads = config.num_query_heads
  qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
  v_head_dim = config.v_head_dim
  tokens = batch * seq_len

  if config.q_lora_rank == 0:
    q_flops = 2 * tokens * emb_dim * num_heads * qk_head_dim
  else:
    q_flops = 2 * tokens * (emb_dim * config.q_lora_rank + config.q_lora_rank * num_heads * qk_head_dim)

  kv_flops = (
      2
      * tokens
      * (
          emb_dim * (config.kv_lora_rank + config.qk_rope_head_dim)
          + config.kv_lora_rank * num_heads * (config.qk_nope_head_dim + v_head_dim)
      )
  )
  # Output gate `g_proj` (E -> H * V) + output projection `out` (H * V -> E).
  out_and_gate_flops = 4 * tokens * emb_dim * num_heads * v_head_dim
  # Causal attention core: 0.5 * 2 * B * S^2 * H * (qk_head_dim + v_head_dim).
  attn_flops = tokens * seq_len * num_heads * (qk_head_dim + v_head_dim)
  return q_flops + kv_flops + out_and_gate_flops, attn_flops


def _ffn_flops(tokens: int, in_dim: int, mlp_dim: int, num_up_projs: int = 2) -> float:
  """Forward matmul FLOPs for one gated MLP (`num_up_projs` up projections + 1 down projection)."""
  return 2 * tokens * in_dim * mlp_dim * (num_up_projs + 1)


def calculate_kimi_k3_tflops_per_device(config: Any, log: bool = True) -> tuple[float, float, float]:
  """Calculates `(total_tflops, learnable_weight_tflops, attention_tflops)` per device for Kimi-K3."""
  batch = config.per_device_batch_size
  seq_len = config.max_target_length
  tokens = batch * seq_len
  emb_dim = config.emb_dim
  num_layers = config.num_decoder_layers
  num_up_projs = len(config.mlp_activations)

  full_attn_set = set(config.full_attn_layers)
  num_mla_layers = sum(1 for i in range(num_layers) if i in full_attn_set)
  num_kda_layers = num_layers - num_mla_layers

  kda_weight_flops, kda_attn_flops = _kda_flops_per_layer(config)
  mla_weight_flops, mla_attn_flops = _mla_flops_per_layer(config)

  attn_weight_flops = num_kda_layers * kda_weight_flops + num_mla_layers * mla_weight_flops
  attn_core_flops = num_kda_layers * kda_attn_flops + num_mla_layers * mla_attn_flops

  num_dense_layers = min(config.first_num_dense_layers, num_layers)
  num_moe_layers = num_layers - num_dense_layers
  dense_ffn_flops = num_dense_layers * _ffn_flops(tokens, emb_dim, config.mlp_dim, num_up_projs)

  latent_dim = config.routed_expert_hidden_size
  moe_mlp_dim = config.moe_intermediate_size if config.moe_intermediate_size is not None else config.moe_mlp_dim
  num_shared = config.num_shared_experts if config.num_shared_experts is not None else config.shared_experts
  shared_dim = (
      config.shared_intermediate_size if config.shared_intermediate_size is not None else moe_mlp_dim * num_shared
  )

  # Latent MoE per layer: router (E -> num_experts) + down/up projections (E <-> latent) +
  # top_k routed experts (at latent width) + shared experts (at full hidden width).
  gate_flops = 2 * tokens * emb_dim * config.num_experts
  latent_proj_flops = 4 * tokens * emb_dim * latent_dim
  routed_ffn_flops = _ffn_flops(tokens, latent_dim, moe_mlp_dim, num_up_projs) * config.num_experts_per_tok
  shared_ffn_flops = _ffn_flops(tokens, emb_dim, shared_dim, num_up_projs) if shared_dim > 0 else 0.0
  moe_ffn_flops = num_moe_layers * (gate_flops + latent_proj_flops + routed_ffn_flops + shared_ffn_flops)

  embedding_flops = 2 * tokens * emb_dim * config.vocab_size
  grad_accum = getattr(config, "gradient_accumulation_steps", 1)

  learnable_weight_tflops = (
      (dense_ffn_flops + moe_ffn_flops + attn_weight_flops + embedding_flops) * 3 / 10**12 * grad_accum
  )
  attention_tflops = attn_core_flops * 3 / 10**12 * grad_accum

  if getattr(config, "use_dpo", False):
    reference_model_tflops = learnable_weight_tflops / 3
    attention_tflops = attention_tflops + (attention_tflops / 3)
  else:
    reference_model_tflops = 0.0

  total_tflops = learnable_weight_tflops + attention_tflops + reference_model_tflops
  if log:
    print(
        "Per train step:\n",
        f"Total TFLOPs: {total_tflops:.2f} \n",
        f"split as {100 * learnable_weight_tflops / total_tflops:.2f}% learnable weight flops",
        f"and {100 * attention_tflops / total_tflops:.2f}% attention flops",
    )
  return total_tflops, learnable_weight_tflops, attention_tflops
