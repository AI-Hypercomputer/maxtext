# Copyright 2023–2025 Google LLC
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

"""Hugging Face shape checkpoint conversion utils."""

import math
from maxtext.m3.models.granitemoe import checkpoint_mappings_granitemoe

from maxtext.utils import index_share_utils


def GEMMA3_HF_WEIGHTS_TO_SHAPE(config):
  """Generates a shape mapping for Hugging Face Gemma3 parameters.

  This function computes the expected shapes for all parameters in a Hugging
  Face Gemma3 model, including both the text and vision components. The shapes
  are derived from the provided model configuration.

  Args:
    config (dict): The Hugging Face model configuration dictionary. It must
      contain 'text_config' and 'vision_config' sub-dictionaries with all
      necessary architectural details (e.g., hidden_size, num_layers).

  Returns:
    dict: A dictionary where keys are Hugging Face parameter names (e.g.,
    'model.language_model.embed_tokens.weight') and values are lists of
    integers representing the tensor's shape.
  """
  shapes = {}

  # Config-derived dimensions
  text_config = config["text_config"]
  vision_config = config["vision_config"]

  lm_hidden_size = text_config["hidden_size"]
  lm_intermediate_size = text_config["intermediate_size"]
  lm_num_layers = text_config["num_hidden_layers"]
  lm_q_heads = text_config["num_attention_heads"]
  lm_kv_heads = text_config["num_key_value_heads"]
  lm_head_dim = text_config["head_dim"]
  lm_q_dim = lm_q_heads * lm_head_dim
  lm_kv_dim = lm_kv_heads * lm_head_dim

  vision_hidden_size = vision_config["hidden_size"]
  vision_intermediate_size = vision_config["intermediate_size"]
  vision_num_layers = vision_config["num_hidden_layers"]
  vision_patch_size = vision_config["patch_size"]
  vision_num_channels = vision_config["num_channels"]
  vision_image_size = vision_config["image_size"]
  vision_num_positions = (vision_image_size // vision_patch_size) ** 2

  vocab_size = text_config["vocab_size"]

  # Vision Tower embeddings
  shapes["model.vision_tower.vision_model.embeddings.patch_embedding.weight"] = [
      vision_hidden_size,
      vision_num_channels,
      vision_patch_size,
      vision_patch_size,
  ]
  shapes["model.vision_tower.vision_model.embeddings.patch_embedding.bias"] = [vision_hidden_size]
  shapes["model.vision_tower.vision_model.embeddings.position_embedding.weight"] = [
      vision_num_positions,
      vision_hidden_size,
  ]

  # Vision Encoder layers
  for i in range(vision_num_layers):
    # LayerNorm 1
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.layer_norm1.weight"] = [vision_hidden_size]
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.layer_norm1.bias"] = [vision_hidden_size]
    # Attention
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.self_attn.q_proj.weight"] = [
        vision_hidden_size,
        vision_hidden_size,
    ]
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.self_attn.q_proj.bias"] = [vision_hidden_size]
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.self_attn.k_proj.weight"] = [
        vision_hidden_size,
        vision_hidden_size,
    ]
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.self_attn.k_proj.bias"] = [vision_hidden_size]
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.self_attn.v_proj.weight"] = [
        vision_hidden_size,
        vision_hidden_size,
    ]
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.self_attn.v_proj.bias"] = [vision_hidden_size]
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.self_attn.out_proj.weight"] = [
        vision_hidden_size,
        vision_hidden_size,
    ]
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.self_attn.out_proj.bias"] = [vision_hidden_size]
    # MLP
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.layer_norm2.weight"] = [vision_hidden_size]
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.layer_norm2.bias"] = [vision_hidden_size]
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.mlp.fc1.weight"] = [
        vision_intermediate_size,
        vision_hidden_size,
    ]
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.mlp.fc1.bias"] = [vision_intermediate_size]
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.mlp.fc2.weight"] = [
        vision_hidden_size,
        vision_intermediate_size,
    ]
    shapes[f"model.vision_tower.vision_model.encoder.layers.{i}.mlp.fc2.bias"] = [vision_hidden_size]

  # Vision post-norm
  shapes["model.vision_tower.vision_model.post_layernorm.weight"] = [vision_hidden_size]
  shapes["model.vision_tower.vision_model.post_layernorm.bias"] = [vision_hidden_size]

  # Multi-Modal Projector
  shapes["model.multi_modal_projector.mm_input_projection_weight"] = [vision_hidden_size, lm_hidden_size]
  shapes["model.multi_modal_projector.mm_soft_emb_norm.weight"] = [vision_hidden_size]

  # Language Model embeddings
  shapes["model.language_model.embed_tokens.weight"] = [vocab_size, lm_hidden_size]

  # Language Model layers
  for i in range(lm_num_layers):
    # Self-Attn
    shapes[f"model.language_model.layers.{i}.self_attn.q_proj.weight"] = [lm_q_dim, lm_hidden_size]
    shapes[f"model.language_model.layers.{i}.self_attn.q_proj.bias"] = [lm_q_dim]
    shapes[f"model.language_model.layers.{i}.self_attn.k_proj.weight"] = [lm_kv_dim, lm_hidden_size]
    shapes[f"model.language_model.layers.{i}.self_attn.k_proj.bias"] = [lm_kv_dim]
    shapes[f"model.language_model.layers.{i}.self_attn.v_proj.weight"] = [lm_kv_dim, lm_hidden_size]
    shapes[f"model.language_model.layers.{i}.self_attn.v_proj.bias"] = [lm_kv_dim]
    shapes[f"model.language_model.layers.{i}.self_attn.o_proj.weight"] = [lm_hidden_size, lm_q_dim]
    shapes[f"model.language_model.layers.{i}.self_attn.o_proj.bias"] = [lm_hidden_size]
    # Norms
    shapes[f"model.language_model.layers.{i}.self_attn.q_norm.weight"] = [lm_head_dim]
    shapes[f"model.language_model.layers.{i}.self_attn.k_norm.weight"] = [lm_head_dim]
    shapes[f"model.language_model.layers.{i}.input_layernorm.weight"] = [lm_hidden_size]
    shapes[f"model.language_model.layers.{i}.post_attention_layernorm.weight"] = [lm_hidden_size]
    shapes[f"model.language_model.layers.{i}.pre_feedforward_layernorm.weight"] = [lm_hidden_size]
    shapes[f"model.language_model.layers.{i}.post_feedforward_layernorm.weight"] = [lm_hidden_size]
    # MLP
    shapes[f"model.language_model.layers.{i}.mlp.gate_proj.weight"] = [lm_intermediate_size, lm_hidden_size]
    shapes[f"model.language_model.layers.{i}.mlp.gate_proj.bias"] = [lm_intermediate_size]
    shapes[f"model.language_model.layers.{i}.mlp.up_proj.weight"] = [lm_intermediate_size, lm_hidden_size]
    shapes[f"model.language_model.layers.{i}.mlp.up_proj.bias"] = [lm_intermediate_size]
    shapes[f"model.language_model.layers.{i}.mlp.down_proj.weight"] = [lm_hidden_size, lm_intermediate_size]
    shapes[f"model.language_model.layers.{i}.mlp.down_proj.bias"] = [lm_hidden_size]

  # Final norm & LM head
  shapes["model.language_model.norm.weight"] = [lm_hidden_size]
  shapes["lm_head.weight"] = [vocab_size, lm_hidden_size]
  return shapes


def _get_gemma4_layer_attention_dims(text_cfg: dict, layer_idx: int, is_global: bool):
  """Extracts (q_dim, kv_dim, norm_dim) for a Gemma 4 layer accounting for per_layer_config overrides."""
  num_attention_heads = text_cfg["num_attention_heads"]
  num_key_value_heads = text_cfg["num_key_value_heads"]
  head_dim = text_cfg["head_dim"]
  global_head_dim = text_cfg.get("global_head_dim") or head_dim
  num_global_key_value_heads = text_cfg.get("num_global_key_value_heads") or num_key_value_heads

  per_layer_config = text_cfg.get("per_layer_config") or {}
  if isinstance(per_layer_config, list):
    layer_override = (
        per_layer_config[layer_idx]
        if layer_idx < len(per_layer_config) and isinstance(per_layer_config[layer_idx], dict)
        else {}
    )
  elif isinstance(per_layer_config, dict):
    layer_override = (
        per_layer_config.get(layer_idx)
        or per_layer_config.get(str(layer_idx))
        or per_layer_config.get(f"{layer_idx:02d}")
        or {}
    )
  else:
    layer_override = {}

  l_heads = layer_override.get("num_attention_heads") or num_attention_heads
  l_kv_heads = layer_override.get("num_key_value_heads") or (
      num_global_key_value_heads if is_global else num_key_value_heads
  )
  l_head_dim = layer_override.get("head_dim") or (global_head_dim if is_global else head_dim)
  return l_heads * l_head_dim, l_kv_heads * l_head_dim, l_head_dim


def GEMMA4_HF_WEIGHTS_TO_SHAPE(config):
  """Generates shape mapping for Hugging Face Gemma4 parameters.

  Handles both multimodal (with vision tower) and text-only variants, as well
  as MoE (26B) and dense (31B) text configurations. Shapes are per-layer aware:
  local (sliding) attention layers use head_dim, while global (full) attention
  layers use global_head_dim and num_global_key_value_heads.

  Args:
    config (dict): The Hugging Face model configuration dictionary. Must contain
      'text_config' with architectural details. May contain 'vision_config' for
      multimodal models.

  Returns:
    dict: A dictionary mapping Hugging Face parameter names to their shapes.
  """
  shapes = {}

  text_cfg = config.get("text_config", config)
  vision_cfg = config.get("vision_config", {})
  # text_base matches GEMMA4_MAXTEXT_TO_HF_PARAM_MAPPING logic
  text_base = "model.language_model" if vision_cfg else "model"

  hidden_size = text_cfg["hidden_size"]
  intermediate_size = text_cfg["intermediate_size"]
  num_hidden_layers = text_cfg["num_hidden_layers"]
  vocab_size = text_cfg["vocab_size"]

  num_experts = text_cfg.get("num_experts")
  num_experts = num_experts if num_experts is not None else 1
  # "moe_intermediate_size" is the canonical key in Gemma4 config; fall back to "expert_intermediate_size"
  expert_intermediate_size = text_cfg.get("moe_intermediate_size") or text_cfg.get("expert_intermediate_size")
  layer_types = text_cfg.get("layer_types", [])

  shapes[f"{text_base}.embed_tokens.weight"] = [vocab_size, hidden_size]
  shapes[f"{text_base}.norm.weight"] = [hidden_size]

  for i in range(num_hidden_layers):
    hf_prefix = f"{text_base}.layers.{i}"
    is_global = (i < len(layer_types) and layer_types[i] == "full_attention") if layer_types else (i % 6) == 5

    q_dim, kv_dim, norm_dim = _get_gemma4_layer_attention_dims(text_cfg, i, is_global)

    shapes[f"{hf_prefix}.self_attn.q_proj.weight"] = [q_dim, hidden_size]
    shapes[f"{hf_prefix}.self_attn.k_proj.weight"] = [kv_dim, hidden_size]
    if not (text_cfg.get("attention_k_eq_v") and is_global):
      shapes[f"{hf_prefix}.self_attn.v_proj.weight"] = [kv_dim, hidden_size]
    shapes[f"{hf_prefix}.self_attn.o_proj.weight"] = [hidden_size, q_dim]
    shapes[f"{hf_prefix}.self_attn.q_norm.weight"] = [norm_dim]
    shapes[f"{hf_prefix}.self_attn.k_norm.weight"] = [norm_dim]
    # v_norm is conditional on maxtext_config.v_norm_with_scale; included here for completeness
    shapes[f"{hf_prefix}.self_attn.v_norm.weight"] = [norm_dim]

    shapes[f"{hf_prefix}.input_layernorm.weight"] = [hidden_size]
    shapes[f"{hf_prefix}.post_attention_layernorm.weight"] = [hidden_size]
    shapes[f"{hf_prefix}.pre_feedforward_layernorm.weight"] = [hidden_size]
    shapes[f"{hf_prefix}.post_feedforward_layernorm.weight"] = [hidden_size]
    shapes[f"{hf_prefix}.layer_scalar"] = [1]

    if num_experts > 1:
      shapes[f"{hf_prefix}.pre_feedforward_layernorm_2.weight"] = [hidden_size]
      shapes[f"{hf_prefix}.post_feedforward_layernorm_1.weight"] = [hidden_size]
      shapes[f"{hf_prefix}.post_feedforward_layernorm_2.weight"] = [hidden_size]
      # router.scale has shape [hidden_size] (pre_forward_scale_2 in MaxText)
      shapes[f"{hf_prefix}.router.scale"] = [hidden_size]
      shapes[f"{hf_prefix}.router.proj.weight"] = [num_experts, hidden_size]
      shapes[f"{hf_prefix}.router.per_expert_scale"] = [num_experts]
      # Routed experts fused: gate_up [E, 2*FF, H], down [E, H, FF]
      shapes[f"{hf_prefix}.experts.gate_up_proj"] = [num_experts, 2 * expert_intermediate_size, hidden_size]
      shapes[f"{hf_prefix}.experts.down_proj"] = [num_experts, hidden_size, expert_intermediate_size]
      # Shared expert dense MLP
      shapes[f"{hf_prefix}.mlp.gate_proj.weight"] = [intermediate_size, hidden_size]
      shapes[f"{hf_prefix}.mlp.up_proj.weight"] = [intermediate_size, hidden_size]
      shapes[f"{hf_prefix}.mlp.down_proj.weight"] = [hidden_size, intermediate_size]
    else:
      shapes[f"{hf_prefix}.mlp.gate_proj.weight"] = [intermediate_size, hidden_size]
      shapes[f"{hf_prefix}.mlp.up_proj.weight"] = [intermediate_size, hidden_size]
      shapes[f"{hf_prefix}.mlp.down_proj.weight"] = [hidden_size, intermediate_size]

  if vision_cfg and vision_cfg.get("num_hidden_layers", 0) > 0:
    vis_hidden = vision_cfg["hidden_size"]
    vis_intermediate = vision_cfg["intermediate_size"]
    vis_num_layers = vision_cfg["num_hidden_layers"]
    vis_num_heads = vision_cfg["num_attention_heads"]
    vis_head_dim = vision_cfg["head_dim"]
    vis_q_dim = vis_num_heads * vis_head_dim
    vis_kv_heads = vision_cfg.get("num_key_value_heads", vis_num_heads)
    vis_kv_dim = vis_kv_heads * vis_head_dim
    vis_pos_emb_size = vision_cfg.get("position_embedding_size", 10240)
    vis_patch_size = vision_cfg.get("patch_size", 16)
    num_channels = 3  # RGB
    patch_flat = num_channels * vis_patch_size * vis_patch_size

    # VisionEntry: input_proj is a linear [patch_flat, vis_hidden] transposed to [vis_hidden, patch_flat]
    shapes["model.vision_tower.patch_embedder.input_proj.weight"] = [vis_hidden, patch_flat]
    # pos_emb_param MaxText shape (N, 2, D) -> transpose(1,0,2) -> HF (2, N, D)
    shapes["model.vision_tower.patch_embedder.position_embedding_table"] = [2, vis_pos_emb_size, vis_hidden]
    shapes["model.vision_tower.std_scale"] = [vis_hidden]
    shapes["model.vision_tower.std_bias"] = [vis_hidden]
    # Vision projector: [vis_hidden, hidden_size] -> reshape_kernel -> [hidden_size, vis_hidden]
    shapes["model.embed_vision.embedding_projection.weight"] = [hidden_size, vis_hidden]

    for i in range(vis_num_layers):
      vis_prefix = f"model.vision_tower.encoder.layers.{i}"
      shapes[f"{vis_prefix}.self_attn.q_proj.linear.weight"] = [vis_q_dim, vis_hidden]
      shapes[f"{vis_prefix}.self_attn.k_proj.linear.weight"] = [vis_kv_dim, vis_hidden]
      shapes[f"{vis_prefix}.self_attn.v_proj.linear.weight"] = [vis_kv_dim, vis_hidden]
      shapes[f"{vis_prefix}.self_attn.o_proj.linear.weight"] = [vis_hidden, vis_q_dim]
      shapes[f"{vis_prefix}.self_attn.q_norm.weight"] = [vis_head_dim]
      shapes[f"{vis_prefix}.self_attn.k_norm.weight"] = [vis_head_dim]
      shapes[f"{vis_prefix}.input_layernorm.weight"] = [vis_hidden]
      shapes[f"{vis_prefix}.post_attention_layernorm.weight"] = [vis_hidden]
      shapes[f"{vis_prefix}.pre_feedforward_layernorm.weight"] = [vis_hidden]
      shapes[f"{vis_prefix}.post_feedforward_layernorm.weight"] = [vis_hidden]
      shapes[f"{vis_prefix}.mlp.gate_proj.linear.weight"] = [vis_intermediate, vis_hidden]
      shapes[f"{vis_prefix}.mlp.up_proj.linear.weight"] = [vis_intermediate, vis_hidden]
      shapes[f"{vis_prefix}.mlp.down_proj.linear.weight"] = [vis_hidden, vis_intermediate]
  elif vision_cfg and "mm_embed_dim" in vision_cfg:
    # Encoder-free multimodal (e.g. Gemma 4 12B): vision_embedder + embed_vision/embed_audio projections.
    mm_embed_dim = vision_cfg["mm_embed_dim"]
    vis_out_dim = vision_cfg.get("output_proj_dims", hidden_size)
    model_patch_size = vision_cfg.get("model_patch_size") or (
        vision_cfg.get("patch_size", 16) * vision_cfg.get("pooling_kernel_size", 3)
    )
    patch_flat = 3 * model_patch_size * model_patch_size
    mm_posemb_size = vision_cfg.get("mm_posemb_size", 1120)
    shapes["model.embed_vision.embedding_projection.weight"] = [hidden_size, vis_out_dim]
    shapes["model.vision_embedder.patch_dense.weight"] = [mm_embed_dim, patch_flat]
    shapes["model.vision_embedder.patch_dense.bias"] = [mm_embed_dim]
    shapes["model.vision_embedder.patch_ln1.weight"] = [patch_flat]
    shapes["model.vision_embedder.patch_ln1.bias"] = [patch_flat]
    shapes["model.vision_embedder.patch_ln2.weight"] = [mm_embed_dim]
    shapes["model.vision_embedder.patch_ln2.bias"] = [mm_embed_dim]
    shapes["model.vision_embedder.pos_embedding"] = [mm_posemb_size, 2, mm_embed_dim]
    shapes["model.vision_embedder.pos_norm.weight"] = [mm_embed_dim]
    shapes["model.vision_embedder.pos_norm.bias"] = [mm_embed_dim]
    audio_cfg = config.get("audio_config") or {}
    if audio_cfg:
      audio_proj = audio_cfg.get("output_proj_dims") or audio_cfg.get("audio_embed_dim") or audio_cfg["hidden_size"]
      shapes["model.embed_audio.embedding_projection.weight"] = [hidden_size, audio_proj]

  return shapes


def GEMMA4_SMALL_HF_WEIGHTS_TO_SHAPE(config):
  """Generates HF parameter shapes for Gemma 4 small (E2B / E4B).

  Differs from GEMMA4_HF_WEIGHTS_TO_SHAPE in that it:
    * derives global-vs-sliding from the per-model ``layer_types`` list
      (E2B has period-5, E4B has period-6),
    * emits the Per-Layer-Embedding parameters when ``hidden_size_per_layer_input`` > 0,
      * omits k_proj/v_proj/k_norm/v_norm shapes on KV-shared layers, and
    * doubles ``intermediate_size`` on shared layers when ``use_double_wide_mlp``
      is set (E2B).
  """
  shapes = {}

  text_cfg = config.get("text_config", config)
  vision_cfg = config.get("vision_config", {})
  text_base = "model.language_model" if vision_cfg else "model"

  hidden_size = text_cfg["hidden_size"]
  intermediate_size = text_cfg["intermediate_size"]
  num_hidden_layers = text_cfg["num_hidden_layers"]
  vocab_size = text_cfg["vocab_size"]
  layer_types = text_cfg.get("layer_types", [])

  ple_dim = text_cfg.get("hidden_size_per_layer_input", 0) or 0
  vocab_ple = text_cfg.get("vocab_size_per_layer_input", 0) or 0
  num_kv_shared = text_cfg.get("num_kv_shared_layers", 0) or 0
  first_shared = max(0, num_hidden_layers - num_kv_shared) if num_kv_shared > 0 else num_hidden_layers
  use_double_wide_mlp = bool(text_cfg.get("use_double_wide_mlp", False))

  shapes[f"{text_base}.embed_tokens.weight"] = [vocab_size, hidden_size]
  shapes[f"{text_base}.norm.weight"] = [hidden_size]

  if ple_dim > 0:
    shapes[f"{text_base}.embed_tokens_per_layer.weight"] = [vocab_ple, num_hidden_layers * ple_dim]
    shapes[f"{text_base}.per_layer_model_projection.weight"] = [num_hidden_layers * ple_dim, hidden_size]
    shapes[f"{text_base}.per_layer_projection_norm.weight"] = [ple_dim]

  for i in range(num_hidden_layers):
    hf_prefix = f"{text_base}.layers.{i}"
    is_global = i < len(layer_types) and layer_types[i] == "full_attention"
    is_shared = num_kv_shared > 0 and i >= first_shared
    q_dim, kv_dim, norm_dim = _get_gemma4_layer_attention_dims(text_cfg, i, is_global)

    shapes[f"{hf_prefix}.self_attn.q_proj.weight"] = [q_dim, hidden_size]
    shapes[f"{hf_prefix}.self_attn.o_proj.weight"] = [hidden_size, q_dim]
    shapes[f"{hf_prefix}.self_attn.q_norm.weight"] = [norm_dim]
    if not is_shared:
      shapes[f"{hf_prefix}.self_attn.k_proj.weight"] = [kv_dim, hidden_size]
      shapes[f"{hf_prefix}.self_attn.v_proj.weight"] = [kv_dim, hidden_size]
      shapes[f"{hf_prefix}.self_attn.k_norm.weight"] = [norm_dim]
      # v_norm only when scale is enabled in MaxText; param_mapping suppresses
      # this key otherwise, so emit the shape unconditionally — extras are ignored.
      shapes[f"{hf_prefix}.self_attn.v_norm.weight"] = [norm_dim]

    shapes[f"{hf_prefix}.input_layernorm.weight"] = [hidden_size]
    shapes[f"{hf_prefix}.post_attention_layernorm.weight"] = [hidden_size]
    shapes[f"{hf_prefix}.pre_feedforward_layernorm.weight"] = [hidden_size]
    shapes[f"{hf_prefix}.post_feedforward_layernorm.weight"] = [hidden_size]
    shapes[f"{hf_prefix}.layer_scalar"] = [1]

    mlp_dim = intermediate_size * 2 if (is_shared and use_double_wide_mlp) else intermediate_size
    shapes[f"{hf_prefix}.mlp.gate_proj.weight"] = [mlp_dim, hidden_size]
    shapes[f"{hf_prefix}.mlp.up_proj.weight"] = [mlp_dim, hidden_size]
    shapes[f"{hf_prefix}.mlp.down_proj.weight"] = [hidden_size, mlp_dim]

    if ple_dim > 0:
      shapes[f"{hf_prefix}.per_layer_input_gate.weight"] = [ple_dim, hidden_size]
      shapes[f"{hf_prefix}.per_layer_projection.weight"] = [hidden_size, ple_dim]
      shapes[f"{hf_prefix}.post_per_layer_input_norm.weight"] = [hidden_size]

  # The vision tower of GEMMA4_HF_WEIGHTS_TO_SHAPE; E2B / E4B store no std weights and add clip bounds.
  if vision_cfg:
    vis_hidden = vision_cfg["hidden_size"]
    vis_intermediate = vision_cfg["intermediate_size"]
    vis_num_layers = vision_cfg["num_hidden_layers"]
    vis_num_heads = vision_cfg["num_attention_heads"]
    vis_head_dim = vision_cfg["head_dim"]
    vis_q_dim = vis_num_heads * vis_head_dim
    vis_kv_heads = vision_cfg.get("num_key_value_heads", vis_num_heads)
    vis_kv_dim = vis_kv_heads * vis_head_dim
    vis_pos_emb_size = vision_cfg.get("position_embedding_size", 10240)
    vis_patch_size = vision_cfg.get("patch_size", 16)
    num_channels = vision_cfg.get("num_channels", 3)  # RGB
    patch_flat = num_channels * vis_patch_size * vis_patch_size

    # VisionEntry: input_proj is a linear [patch_flat, vis_hidden] transposed to [vis_hidden, patch_flat]
    shapes["model.vision_tower.patch_embedder.input_proj.weight"] = [vis_hidden, patch_flat]
    # pos_emb_param MaxText shape (N, 2, D) -> transpose(1, 0, 2) -> HF (2, N, D)
    shapes["model.vision_tower.patch_embedder.position_embedding_table"] = [2, vis_pos_emb_size, vis_hidden]
    if vision_cfg.get("standardize", False):
      shapes["model.vision_tower.std_scale"] = [vis_hidden]
      shapes["model.vision_tower.std_bias"] = [vis_hidden]
    # Vision projector: [vis_hidden, hidden_size] -> reshape_kernel -> [hidden_size, vis_hidden]
    shapes["model.embed_vision.embedding_projection.weight"] = [hidden_size, vis_hidden]

    for i in range(vis_num_layers):
      vis_prefix = f"model.vision_tower.encoder.layers.{i}"
      shapes[f"{vis_prefix}.self_attn.q_proj.linear.weight"] = [vis_q_dim, vis_hidden]
      shapes[f"{vis_prefix}.self_attn.k_proj.linear.weight"] = [vis_kv_dim, vis_hidden]
      shapes[f"{vis_prefix}.self_attn.v_proj.linear.weight"] = [vis_kv_dim, vis_hidden]
      shapes[f"{vis_prefix}.self_attn.o_proj.linear.weight"] = [vis_hidden, vis_q_dim]
      shapes[f"{vis_prefix}.self_attn.q_norm.weight"] = [vis_head_dim]
      shapes[f"{vis_prefix}.self_attn.k_norm.weight"] = [vis_head_dim]
      shapes[f"{vis_prefix}.input_layernorm.weight"] = [vis_hidden]
      shapes[f"{vis_prefix}.post_attention_layernorm.weight"] = [vis_hidden]
      shapes[f"{vis_prefix}.pre_feedforward_layernorm.weight"] = [vis_hidden]
      shapes[f"{vis_prefix}.post_feedforward_layernorm.weight"] = [vis_hidden]
      shapes[f"{vis_prefix}.mlp.gate_proj.linear.weight"] = [vis_intermediate, vis_hidden]
      shapes[f"{vis_prefix}.mlp.up_proj.linear.weight"] = [vis_intermediate, vis_hidden]
      shapes[f"{vis_prefix}.mlp.down_proj.linear.weight"] = [vis_hidden, vis_intermediate]

      if vision_cfg.get("use_clipped_linears", False):
        projections = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
        projections += ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
        for projection in projections:
          for bound in ("input_min", "input_max", "output_min", "output_max"):
            shapes[f"{vis_prefix}.{projection}.{bound}"] = []  # a scalar

  return shapes


def GEMMA2_HF_WEIGHTS_TO_SHAPE(config):
  """Returns mapping between HuggingFace weights path and weights shape.

  Args:
      config (dict): Model configuration dictionary, defined in `model_configs.py`

  Returns:
      dict: A mapping where:
          - Keys are HuggingFace model parameter paths
          - Values are parameter shape as a list
  """

  mapping = {
      "model.embed_tokens.weight": [config["vocab_size"], config["hidden_size"]],
      "model.norm.weight": [config["hidden_size"]],
  }
  for layer_idx in range(config["num_hidden_layers"]):
    layer_mapping = {
        f"model.layers.{layer_idx}.input_layernorm.weight": [config["hidden_size"]],
        f"model.layers.{layer_idx}.mlp.down_proj.weight": [
            config["hidden_size"],
            config["intermediate_size"],
        ],
        f"model.layers.{layer_idx}.mlp.up_proj.weight": [
            config["intermediate_size"],
            config["hidden_size"],
        ],
        f"model.layers.{layer_idx}.mlp.gate_proj.weight": [
            config["intermediate_size"],
            config["hidden_size"],
        ],
        f"model.layers.{layer_idx}.post_attention_layernorm.weight": [config["hidden_size"]],
        f"model.layers.{layer_idx}.post_feedforward_layernorm.weight": [config["hidden_size"]],
        f"model.layers.{layer_idx}.pre_feedforward_layernorm.weight": [config["hidden_size"]],
        f"model.layers.{layer_idx}.self_attn.k_proj.weight": [
            config["num_key_value_heads"] * config["head_dim"],
            config["hidden_size"],
        ],
        f"model.layers.{layer_idx}.self_attn.o_proj.weight": [
            config["hidden_size"],
            config["num_attention_heads"] * config["head_dim"],
        ],
        f"model.layers.{layer_idx}.self_attn.q_proj.weight": [
            config["num_attention_heads"] * config["head_dim"],
            config["hidden_size"],
        ],
        f"model.layers.{layer_idx}.self_attn.v_proj.weight": [
            config["num_key_value_heads"] * config["head_dim"],
            config["hidden_size"],
        ],
    }
    mapping = {**mapping, **layer_mapping}
  return mapping


def DEEPSEEK_HF_WEIGHTS_TO_SHAPE(config):
  """Returns mapping between HuggingFace weights path and their shape derived from HF config.

  Args:
      config (dict): HF configuration dictionary
        e.g., https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/blob/main/config.json

  Returns:
      dict: A mapping where:
          - Keys are HuggingFace model parameter paths
          - Values are parameter shape as a list

  To check expected mapping:
    from transformers import AutoModelForCausalLM
    model_name = "deepseek-ai/DeepSeek-V2-Lite"
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto")
    for name, val in model.named_parameters():
      print(name, val.shape)
  """
  # --- Core Config Values ---
  hidden_size = config["hidden_size"]
  num_hidden_layers = config["num_hidden_layers"]
  vocab_size = config["vocab_size"]
  attention_bias = config.get("attention_bias", False)

  # --- Attention-related Dimensions ---
  q_lora_rank = config["q_lora_rank"]
  kv_lora_rank = config["kv_lora_rank"]
  num_attention_heads = config["num_attention_heads"]

  # qk_head_dim is present in DeepseekV3Config, but missing from DeepseekV2Config
  qk_head_dim = config.get("qk_head_dim", config["qk_nope_head_dim"] + config["qk_rope_head_dim"])
  # Q projection dim
  q_dim = num_attention_heads * qk_head_dim

  # kv_b_proj output dim
  kv_b_dim = num_attention_heads * (config["qk_nope_head_dim"] + config["v_head_dim"])
  # Output projection dim (input)
  o_proj_in_dim = num_attention_heads * config["v_head_dim"]
  # kv_a_proj_with_mqa output dim
  kv_a_proj_out_dim = config["kv_lora_rank"] + config["qk_rope_head_dim"]

  # --- MLP-related Dimensions ---
  intermediate_size = config["intermediate_size"]  # For dense layers
  moe_intermediate_size = config["moe_intermediate_size"]  # For expert layers
  n_routed_experts = config["n_routed_experts"]
  n_shared_experts = config.get("n_shared_experts", 0)
  # This key determines which layers are dense vs. MoE
  first_k_dense = config.get("first_k_dense_replace", 0)

  # --- Indexer Configuration (Optional) ---
  index_head_dim = config.get("index_head_dim")
  index_n_heads = config.get("index_n_heads")

  # --- Non-layer-specific weights ---
  mapping = {
      "model.embed_tokens.weight": [vocab_size, hidden_size],
      "model.norm.weight": [hidden_size],
      "lm_head.weight": [vocab_size, hidden_size],
  }

  mtp_num_layers = config.get(
      "num_nextn_predict_layers",
      config.get("num_mtp_layers", config.get("mtp_num_layers", 0)),
  )

  # --- Loop Over Layers (including MTP layers if present) ---
  for layer_idx in range(num_hidden_layers + mtp_num_layers):
    layer_prefix = f"model.layers.{layer_idx}"

    # --- Attention weights ---
    layer_mapping = {
        # norm
        f"{layer_prefix}.input_layernorm.weight": [hidden_size],
        f"{layer_prefix}.post_attention_layernorm.weight": [hidden_size],
        # kv projection
        f"{layer_prefix}.self_attn.kv_a_proj_with_mqa.weight": [kv_a_proj_out_dim, hidden_size],
        f"{layer_prefix}.self_attn.kv_a_layernorm.weight": [kv_lora_rank],
        f"{layer_prefix}.self_attn.kv_b_proj.weight": [kv_b_dim, kv_lora_rank],
        # output projection
        f"{layer_prefix}.self_attn.o_proj.weight": [hidden_size, o_proj_in_dim],
    }

    if layer_idx >= num_hidden_layers:
      layer_mapping.update(
          {
              f"{layer_prefix}.enorm.weight": [hidden_size],
              f"{layer_prefix}.hnorm.weight": [hidden_size],
              f"{layer_prefix}.eh_proj.weight": [hidden_size, 2 * hidden_size],
              f"{layer_prefix}.shared_head.norm.weight": [hidden_size],
          }
      )

    # query projection
    if q_lora_rank is None:
      layer_mapping[f"{layer_prefix}.self_attn.q_proj.weight"] = [q_dim, hidden_size]
    else:
      layer_mapping.update(
          {
              f"{layer_prefix}.self_attn.q_a_proj.weight": [q_lora_rank, hidden_size],
              f"{layer_prefix}.self_attn.q_a_layernorm.weight": [q_lora_rank],
              f"{layer_prefix}.self_attn.q_b_proj.weight": [q_dim, q_lora_rank],
          }
      )

    # bias
    if attention_bias:
      if q_lora_rank is not None:
        layer_mapping[f"{layer_prefix}.self_attn.q_a_proj.bias"] = [q_lora_rank]
      layer_mapping.update(
          {
              f"{layer_prefix}.self_attn.kv_a_proj_with_mqa.bias": [kv_a_proj_out_dim],
              f"{layer_prefix}.self_attn.o_proj.bias": [hidden_size],
          }
      )

    # indexer for sparse attention
    if index_head_dim is not None and index_n_heads is not None and q_lora_rank is not None:
      wq_b_dim_out = index_n_heads * index_head_dim
      indexer_prefix = f"{layer_prefix}.self_attn.indexer"
      layer_mapping.update(
          {
              f"{indexer_prefix}.k_norm.bias": [index_head_dim],
              f"{indexer_prefix}.k_norm.weight": [index_head_dim],
              f"{indexer_prefix}.weights_proj.weight": [index_n_heads, hidden_size],
              f"{indexer_prefix}.wk.weight": [index_head_dim, hidden_size],
              f"{indexer_prefix}.wq_b.weight": [wq_b_dim_out, q_lora_rank],
          }
      )

    # --- MLP weights (Dense vs. MoE) ---
    if layer_idx < first_k_dense:
      # This is a DENSE MLP layer
      layer_mapping.update(
          {
              f"{layer_prefix}.mlp.gate_proj.weight": [intermediate_size, hidden_size],
              f"{layer_prefix}.mlp.up_proj.weight": [intermediate_size, hidden_size],
              f"{layer_prefix}.mlp.down_proj.weight": [hidden_size, intermediate_size],
          }
      )
    else:
      # This is a MoE MLP layer
      # Add the router gate
      layer_mapping.update(
          {
              f"{layer_prefix}.mlp.gate.weight": [n_routed_experts, hidden_size],
              f"{layer_prefix}.mlp.gate.e_score_correction_bias": [n_routed_experts],
          }
      )

      # Add routed experts
      for expert_j in range(n_routed_experts):
        expert_prefix = f"{layer_prefix}.mlp.experts.{expert_j}"
        layer_mapping.update(
            {
                f"{expert_prefix}.gate_proj.weight": [moe_intermediate_size, hidden_size],
                f"{expert_prefix}.up_proj.weight": [moe_intermediate_size, hidden_size],
                f"{expert_prefix}.down_proj.weight": [hidden_size, moe_intermediate_size],
            }
        )

      # Add shared experts (if any)
      if n_shared_experts > 0:
        shared_intermediate_size = moe_intermediate_size * n_shared_experts
        layer_mapping.update(
            {
                f"{layer_prefix}.mlp.shared_experts.gate_proj.weight": [shared_intermediate_size, hidden_size],
                f"{layer_prefix}.mlp.shared_experts.up_proj.weight": [shared_intermediate_size, hidden_size],
                f"{layer_prefix}.mlp.shared_experts.down_proj.weight": [hidden_size, shared_intermediate_size],
            }
        )

    mapping.update(layer_mapping)

  return mapping


def normalize_glm_hf_config(config) -> dict:
  """Normalizes a GLM-5.1/5.2 HF config (dict or PreTrainedConfig) so first_k_dense_replace is always populated."""
  cfg = config.to_dict() if hasattr(config, "to_dict") else dict(config)
  if cfg.get("first_k_dense_replace") is None:
    mlp_layer_types = cfg.get("mlp_layer_types")
    if isinstance(mlp_layer_types, (list, tuple)):
      first_dense = 0
      for layer_type in mlp_layer_types:
        if layer_type == "dense":
          first_dense += 1
        else:
          break
      cfg["first_k_dense_replace"] = first_dense
    else:
      cfg["first_k_dense_replace"] = min(3, int(cfg["num_hidden_layers"]))
  return cfg


def _get_glm5_2_shared_layers(cfg: dict) -> set[int]:
  """Returns the set of Shared (S) layer indices for a GLM-5.2 HF config dictionary."""
  num_hidden_layers = int(cfg["num_hidden_layers"])
  indexer_types = cfg.get("indexer_types")
  if isinstance(indexer_types, (list, tuple)):
    if len(indexer_types) != num_hidden_layers:
      raise ValueError(f"indexer_types length ({len(indexer_types)}) must match num_hidden_layers ({num_hidden_layers}).")
    return {i for i, t in enumerate(indexer_types) if t == "shared"}

  pattern = cfg.get("index_share_pattern")
  if isinstance(pattern, str) and pattern:
    pattern_tuple = index_share_utils.parse_index_share_pattern(pattern, num_hidden_layers)
    return {i for i in range(num_hidden_layers) if index_share_utils.is_shared_layer(i, pattern_tuple)}

  freq = max(int(cfg.get("index_topk_freq", 4)), 1)
  offset = int(cfg.get("index_skip_topk_offset", cfg.get("first_k_dense_replace", 3)))
  return {i for i in range(num_hidden_layers) if (max(i - offset + 1, 0) % freq) != 0}


def GLM5_1_HF_WEIGHTS_TO_SHAPE(config):
  """Returns HuggingFace parameter shapes for GLM-5.1 (all decoder layers carry full DSA indexer weights)."""
  return DEEPSEEK_HF_WEIGHTS_TO_SHAPE(normalize_glm_hf_config(config))


def GLM5_2_HF_WEIGHTS_TO_SHAPE(config):
  """Returns HuggingFace parameter shapes for GLM-5.2 (indexer weights emitted only on Full layers)."""
  cfg = normalize_glm_hf_config(config)
  shapes = DEEPSEEK_HF_WEIGHTS_TO_SHAPE(cfg)
  shared_layers = _get_glm5_2_shared_layers(cfg)
  if not shared_layers:
    return shapes
  shared_indexer_prefixes = tuple(f"model.layers.{i}.self_attn.indexer." for i in sorted(shared_layers))
  return {k: v for k, v in shapes.items() if not (isinstance(k, str) and k.startswith(shared_indexer_prefixes))}


def QWEN3_NEXT_HF_WEIGHTS_TO_SHAPE(config):
  """Returns mapping between HuggingFace Qwen3-Next weights path and their shape."""
  # --- Extract Core Config Values ---
  hidden_size = config["hidden_size"]
  num_hidden_layers = config["num_hidden_layers"]
  vocab_size = config["vocab_size"]
  num_attention_heads = config["num_attention_heads"]
  num_key_value_heads = config["num_key_value_heads"]
  num_experts = config["num_experts"]
  head_dim = config["head_dim"]
  linear_conv_kernel_dim = config["linear_conv_kernel_dim"]
  linear_key_head_dim = config["linear_key_head_dim"]
  linear_num_key_heads = config["linear_num_key_heads"]
  linear_num_value_heads = config["linear_num_value_heads"]
  moe_intermediate_size = config["moe_intermediate_size"]
  shared_expert_intermediate_size = config["shared_expert_intermediate_size"]
  cycle_interval = config["full_attention_interval"]

  # --- Calculated Values ---
  q_dim = num_attention_heads * head_dim
  kv_dim = num_key_value_heads * head_dim

  linear_k_dim = linear_num_key_heads * linear_key_head_dim
  linear_v_dim = linear_num_value_heads * head_dim
  conv_dim = 2 * linear_k_dim + linear_v_dim
  qkvz_dim = 2 * linear_k_dim + 2 * linear_v_dim
  ba_dim = 2 * linear_num_value_heads

  # --- Initialize Mapping ---
  mapping = {
      "model.embed_tokens.weight": [vocab_size, hidden_size],
      "model.norm.weight": [hidden_size],
      "lm_head.weight": [vocab_size, hidden_size],
  }

  for layer_idx in range(num_hidden_layers):
    layer_prefix = f"model.layers.{layer_idx}"

    # Standard Layer Norms
    mapping[f"{layer_prefix}.input_layernorm.weight"] = [hidden_size]
    mapping[f"{layer_prefix}.post_attention_layernorm.weight"] = [hidden_size]

    is_full_attention_layer = (layer_idx + 1) % cycle_interval == 0

    if is_full_attention_layer:
      # Full Attention Block
      mapping.update(
          {
              f"{layer_prefix}.self_attn.q_proj.weight": [2 * q_dim, hidden_size],
              f"{layer_prefix}.self_attn.k_proj.weight": [kv_dim, hidden_size],
              f"{layer_prefix}.self_attn.v_proj.weight": [kv_dim, hidden_size],
              f"{layer_prefix}.self_attn.o_proj.weight": [hidden_size, q_dim],
              f"{layer_prefix}.self_attn.q_norm.weight": [head_dim],
              f"{layer_prefix}.self_attn.k_norm.weight": [head_dim],
          }
      )
    else:
      # Linear Attention (GDN) Block
      mapping.update(
          {
              f"{layer_prefix}.linear_attn.in_proj_qkvz.weight": [qkvz_dim, hidden_size],
              f"{layer_prefix}.linear_attn.in_proj_ba.weight": [ba_dim, hidden_size],
              f"{layer_prefix}.linear_attn.conv1d.weight": [conv_dim, 1, linear_conv_kernel_dim],
              f"{layer_prefix}.linear_attn.A_log": [linear_num_value_heads],
              f"{layer_prefix}.linear_attn.dt_bias": [linear_num_value_heads],
              f"{layer_prefix}.linear_attn.norm.weight": [head_dim],
              f"{layer_prefix}.linear_attn.out_proj.weight": [hidden_size, linear_v_dim],
          }
      )

    # --- MLP Logic (MoE + Shared) ---
    mapping.update(
        {
            # Router
            f"{layer_prefix}.mlp.gate.weight": [num_experts, hidden_size],
            # Shared Experts (SwiGLU - Separate Weights)
            f"{layer_prefix}.mlp.shared_expert.gate_proj.weight": [shared_expert_intermediate_size, hidden_size],
            f"{layer_prefix}.mlp.shared_expert.up_proj.weight": [shared_expert_intermediate_size, hidden_size],
            f"{layer_prefix}.mlp.shared_expert.down_proj.weight": [hidden_size, shared_expert_intermediate_size],
            # Shared Expert Gate (learned scaling factor)
            f"{layer_prefix}.mlp.shared_expert_gate.weight": [1, hidden_size],
        }
    )

    # Routed Experts Loop
    # Note: HF typically stores experts as a ModuleList
    for e in range(num_experts):
      mapping.update(
          {
              f"{layer_prefix}.mlp.experts.{e}.gate_proj.weight": [moe_intermediate_size, hidden_size],
              f"{layer_prefix}.mlp.experts.{e}.up_proj.weight": [moe_intermediate_size, hidden_size],
              f"{layer_prefix}.mlp.experts.{e}.down_proj.weight": [hidden_size, moe_intermediate_size],
          }
      )


def QWEN3_5_HF_WEIGHTS_TO_SHAPE(config, *, hf_prefix: str = "model.language_model"):
  """Returns mapping between HuggingFace Qwen3.5 weights path and their shape."""

  if "text_config" in config:
    config = config["text_config"]

  # --- Extract Core Config Values ---
  hidden_size = config["hidden_size"]
  num_hidden_layers = config["num_hidden_layers"]
  vocab_size = config["vocab_size"]
  num_attention_heads = config["num_attention_heads"]
  num_key_value_heads = config["num_key_value_heads"]
  num_experts = config.get("num_experts", 0) or 0
  head_dim = config["head_dim"]
  linear_conv_kernel_dim = config["linear_conv_kernel_dim"]
  linear_key_head_dim = config["linear_key_head_dim"]
  linear_value_head_dim = config["linear_value_head_dim"]
  linear_num_key_heads = config["linear_num_key_heads"]
  linear_num_value_heads = config["linear_num_value_heads"]
  moe_intermediate_size = config.get("moe_intermediate_size", 0)
  shared_expert_intermediate_size = config.get("shared_expert_intermediate_size", 0)
  intermediate_size = config.get("intermediate_size", 0)
  cycle_interval = config["full_attention_interval"]

  # --- Calculated Values ---
  q_dim = num_attention_heads * head_dim
  kv_dim = num_key_value_heads * head_dim

  linear_k_dim = linear_num_key_heads * linear_key_head_dim
  linear_v_dim = linear_num_value_heads * linear_value_head_dim
  conv_dim = 2 * linear_k_dim + linear_v_dim

  # --- Initialize Mapping ---
  mapping = {
      f"{hf_prefix}.embed_tokens.weight": [vocab_size, hidden_size],
      f"{hf_prefix}.norm.weight": [hidden_size],
      "lm_head.weight": [vocab_size, hidden_size],
  }

  for layer_idx in range(num_hidden_layers):
    layer_prefix = f"{hf_prefix}.layers.{layer_idx}"

    # Standard Layer Norms
    mapping[f"{layer_prefix}.input_layernorm.weight"] = [hidden_size]
    mapping[f"{layer_prefix}.post_attention_layernorm.weight"] = [hidden_size]

    is_full_attention_layer = (layer_idx + 1) % cycle_interval == 0

    if is_full_attention_layer:
      # Full Attention Block
      mapping.update(
          {
              f"{layer_prefix}.self_attn.q_proj.weight": [2 * q_dim, hidden_size],
              f"{layer_prefix}.self_attn.k_proj.weight": [kv_dim, hidden_size],
              f"{layer_prefix}.self_attn.v_proj.weight": [kv_dim, hidden_size],
              f"{layer_prefix}.self_attn.o_proj.weight": [hidden_size, q_dim],
              f"{layer_prefix}.self_attn.q_norm.weight": [head_dim],
              f"{layer_prefix}.self_attn.k_norm.weight": [head_dim],
          }
      )
    else:
      # Linear Attention (GDN) Block - Updated with Unfused weights
      mapping.update(
          {
              f"{layer_prefix}.linear_attn.in_proj_qkv.weight": [conv_dim, hidden_size],
              f"{layer_prefix}.linear_attn.in_proj_z.weight": [linear_v_dim, hidden_size],
              f"{layer_prefix}.linear_attn.in_proj_b.weight": [linear_num_value_heads, hidden_size],
              f"{layer_prefix}.linear_attn.in_proj_a.weight": [linear_num_value_heads, hidden_size],
              f"{layer_prefix}.linear_attn.conv1d.weight": [conv_dim, 1, linear_conv_kernel_dim],
              f"{layer_prefix}.linear_attn.A_log": [linear_num_value_heads],
              f"{layer_prefix}.linear_attn.dt_bias": [linear_num_value_heads],
              f"{layer_prefix}.linear_attn.norm.weight": [linear_value_head_dim],
              f"{layer_prefix}.linear_attn.out_proj.weight": [hidden_size, linear_v_dim],
              # Composite keys (used by to_huggingface when one MaxText param splits into multiple HF params)
              (f"{layer_prefix}.linear_attn.in_proj_qkv.weight", f"{layer_prefix}.linear_attn.in_proj_z.weight"): (
                  [conv_dim, hidden_size],
                  [linear_v_dim, hidden_size],
              ),
              (f"{layer_prefix}.linear_attn.in_proj_b.weight", f"{layer_prefix}.linear_attn.in_proj_a.weight"): (
                  [linear_num_value_heads, hidden_size],
                  [linear_num_value_heads, hidden_size],
              ),
          }
      )

    if num_experts > 1:
      # --- MLP Logic (MoE + Shared) ---
      mapping.update(
          {
              # Router
              f"{layer_prefix}.mlp.gate.weight": [num_experts, hidden_size],
              # Shared Experts (SwiGLU - Separate Weights)
              f"{layer_prefix}.mlp.shared_expert.gate_proj.weight": [shared_expert_intermediate_size, hidden_size],
              f"{layer_prefix}.mlp.shared_expert.up_proj.weight": [shared_expert_intermediate_size, hidden_size],
              f"{layer_prefix}.mlp.shared_expert.down_proj.weight": [hidden_size, shared_expert_intermediate_size],
              # Shared Expert Gate (learned scaling factor)
              f"{layer_prefix}.mlp.shared_expert_gate.weight": [1, hidden_size],
          }
      )

      # --- Vectorized & Fused Routed Experts (No loop, no .weight suffix) ---
      mapping.update(
          {
              f"{layer_prefix}.mlp.experts.gate_up_proj": [num_experts, 2 * moe_intermediate_size, hidden_size],
              f"{layer_prefix}.mlp.experts.down_proj": [num_experts, hidden_size, moe_intermediate_size],
          }
      )
    else:
      mapping.update(
          {
              f"{layer_prefix}.mlp.gate_proj.weight": [intermediate_size, hidden_size],
              f"{layer_prefix}.mlp.up_proj.weight": [intermediate_size, hidden_size],
              f"{layer_prefix}.mlp.down_proj.weight": [hidden_size, intermediate_size],
          }
      )

  mtp_num_layers = config.get("mtp_num_hidden_layers", config.get("mtp_num_layers", 0)) or 0
  if mtp_num_layers > 0:
    mapping.update(
        {
            "mtp.pre_fc_norm_embedding.weight": [hidden_size],
            "mtp.pre_fc_norm_hidden.weight": [hidden_size],
            "mtp.fc.weight": [hidden_size, 2 * hidden_size],
            "mtp.norm.weight": [hidden_size],
        }
    )
    for mtp_idx in range(mtp_num_layers):
      mtp_prefix = f"mtp.layers.{mtp_idx}"
      mapping.update(
          {
              f"{mtp_prefix}.input_layernorm.weight": [hidden_size],
              f"{mtp_prefix}.post_attention_layernorm.weight": [hidden_size],
              f"{mtp_prefix}.self_attn.q_proj.weight": [2 * q_dim, hidden_size],
              f"{mtp_prefix}.self_attn.k_proj.weight": [kv_dim, hidden_size],
              f"{mtp_prefix}.self_attn.v_proj.weight": [kv_dim, hidden_size],
              f"{mtp_prefix}.self_attn.o_proj.weight": [hidden_size, q_dim],
              f"{mtp_prefix}.self_attn.q_norm.weight": [head_dim],
              f"{mtp_prefix}.self_attn.k_norm.weight": [head_dim],
          }
      )
      if num_experts > 1:
        mapping.update(
            {
                f"{mtp_prefix}.mlp.gate.weight": [num_experts, hidden_size],
                f"{mtp_prefix}.mlp.shared_expert.gate_proj.weight": [shared_expert_intermediate_size, hidden_size],
                f"{mtp_prefix}.mlp.shared_expert.up_proj.weight": [shared_expert_intermediate_size, hidden_size],
                f"{mtp_prefix}.mlp.shared_expert.down_proj.weight": [hidden_size, shared_expert_intermediate_size],
                f"{mtp_prefix}.mlp.shared_expert_gate.weight": [1, hidden_size],
            }
        )
        mapping.update(
            {
                f"{mtp_prefix}.mlp.experts.gate_up_proj": [num_experts, 2 * moe_intermediate_size, hidden_size],
                f"{mtp_prefix}.mlp.experts.down_proj": [num_experts, hidden_size, moe_intermediate_size],
            }
        )
      else:
        mapping.update(
            {
                f"{mtp_prefix}.mlp.gate_proj.weight": [intermediate_size, hidden_size],
                f"{mtp_prefix}.mlp.up_proj.weight": [intermediate_size, hidden_size],
                f"{mtp_prefix}.mlp.down_proj.weight": [hidden_size, intermediate_size],
            }
        )

  return mapping


def QWEN3_8_HF_WEIGHTS_TO_SHAPE(config):
  """Returns HF weight shapes for the text-only Qwen3.8 checkpoint."""
  return QWEN3_5_HF_WEIGHTS_TO_SHAPE(config, hf_prefix="model")


def GPT_OSS_HF_WEIGHTS_TO_SHAPE(config):
  """Returns mapping between HuggingFace GptOss weights path and their shape."""
  # --- Extract Core Config Values ---
  hidden_size = config["hidden_size"]
  num_hidden_layers = config["num_hidden_layers"]
  vocab_size = config["vocab_size"]
  num_attention_heads = config["num_attention_heads"]
  num_key_value_heads = config.get("num_key_value_heads", num_attention_heads)
  intermediate_size = config["intermediate_size"]
  num_local_experts = config["num_local_experts"]
  attention_bias = config.get("attention_bias", False)
  # Calculate head dimension if not explicitly provided
  head_dim = config.get("head_dim", hidden_size // num_attention_heads)

  # Calculate Attention dimensions
  q_dim = num_attention_heads * head_dim
  kv_dim = num_key_value_heads * head_dim

  # --- Initialize Mapping ---
  mapping = {
      "model.embed_tokens.weight": [vocab_size, hidden_size],
      "model.norm.weight": [hidden_size],
      "lm_head.weight": [vocab_size, hidden_size],
  }

  # --- Loop Over Layers ---
  for layer_idx in range(num_hidden_layers):
    layer_prefix = f"model.layers.{layer_idx}"

    # --- Standard Layer Components ---
    layer_mapping = {
        f"{layer_prefix}.input_layernorm.weight": [hidden_size],
        f"{layer_prefix}.post_attention_layernorm.weight": [hidden_size],
    }

    # --- Attention Weights (GptOssAttention) ---
    layer_mapping.update(
        {
            # Standard QKV projections (Linear: [out_features, in_features])
            f"{layer_prefix}.self_attn.q_proj.weight": [q_dim, hidden_size],
            f"{layer_prefix}.self_attn.k_proj.weight": [kv_dim, hidden_size],
            f"{layer_prefix}.self_attn.v_proj.weight": [kv_dim, hidden_size],
            f"{layer_prefix}.self_attn.o_proj.weight": [hidden_size, q_dim],
            # Attention sinks unique to this model
            f"{layer_prefix}.self_attn.sinks": [num_attention_heads],
        }
    )

    if attention_bias:
      layer_mapping.update(
          {
              f"{layer_prefix}.self_attn.q_proj.bias": [q_dim],
              f"{layer_prefix}.self_attn.k_proj.bias": [kv_dim],
              f"{layer_prefix}.self_attn.v_proj.bias": [kv_dim],
              f"{layer_prefix}.self_attn.o_proj.bias": [hidden_size],
          }
      )

    # --- MoE MLP Weights (GptOssMLP) ---
    # Router (GptOssTopKRouter)
    layer_mapping.update(
        {
            f"{layer_prefix}.mlp.router.weight": [num_local_experts, hidden_size],
            f"{layer_prefix}.mlp.router.bias": [num_local_experts],
        }
    )

    # Experts (GptOssExperts)
    layer_mapping.update(
        {
            # Fused gate and up projection: [num_experts, hidden, 2 * intermediate]
            f"{layer_prefix}.mlp.experts.gate_up_proj": [num_local_experts, hidden_size, 2 * intermediate_size],
            f"{layer_prefix}.mlp.experts.gate_up_proj_bias": [num_local_experts, 2 * intermediate_size],
            # Down projection: [num_experts, intermediate, hidden]
            f"{layer_prefix}.mlp.experts.down_proj": [num_local_experts, intermediate_size, hidden_size],
            f"{layer_prefix}.mlp.experts.down_proj_bias": [num_local_experts, hidden_size],
        }
    )

    mapping.update(layer_mapping)

  return mapping


def QWEN_HF_WEIGHTS_TO_SHAPE(config):
  """Returns mapping between HuggingFace Qwen weights path and the HuggingFace weights shape.

  Args:
      config (dict): HF configuration dictionary (from Qwen3TextConfig.to_dict())
          e.g., https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json

  Returns:
      dict: A mapping where:
          - Keys are HuggingFace model parameter paths
          - Values are parameter shape as a list

  To check expected mapping:
    from transformers import AutoModelForCausalLM
    model_name = "Qwen/Qwen3-0.6B"
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto")
    for name, val in model.named_parameters():
      print(name, val.shape)
  """
  hidden_size = config["hidden_size"]
  num_hidden_layers = config["num_hidden_layers"]
  num_attention_heads = config["num_attention_heads"]
  num_key_value_heads = config["num_key_value_heads"]
  head_dim = config.get(
      "head_dim", config["hidden_size"] // config["num_attention_heads"]
  )  # head_dim might not always be present
  attention_bias = config.get("attention_bias", False)

  mapping = {
      "model.embed_tokens.weight": [config["vocab_size"], hidden_size],
      "model.norm.weight": [hidden_size],
      "lm_head.weight": [config["vocab_size"], hidden_size],
  }

  # Determine if the model is MoE based on config keys
  num_experts = config.get("num_experts", config.get("num_local_experts", 0))

  for layer_idx in range(num_hidden_layers):
    layer_prefix = f"model.layers.{layer_idx}"
    layer_mapping = {
        f"{layer_prefix}.input_layernorm.weight": [hidden_size],
        f"{layer_prefix}.post_attention_layernorm.weight": [hidden_size],
        # Attention projections
        f"{layer_prefix}.self_attn.q_proj.weight": [num_attention_heads * head_dim, hidden_size],
        f"{layer_prefix}.self_attn.k_proj.weight": [num_key_value_heads * head_dim, hidden_size],
        f"{layer_prefix}.self_attn.v_proj.weight": [num_key_value_heads * head_dim, hidden_size],
        f"{layer_prefix}.self_attn.o_proj.weight": [hidden_size, num_attention_heads * head_dim],
        # QK Norm weights (applied per head to the head_dim dimension)
        f"{layer_prefix}.self_attn.q_norm.weight": [head_dim],
        f"{layer_prefix}.self_attn.k_norm.weight": [head_dim],
    }

    if attention_bias:
      layer_mapping.update(
          {
              f"{layer_prefix}.self_attn.q_proj.bias": [num_attention_heads * head_dim],
              f"{layer_prefix}.self_attn.k_proj.bias": [num_key_value_heads * head_dim],
              f"{layer_prefix}.self_attn.v_proj.bias": [num_key_value_heads * head_dim],
          }
      )

    if num_experts > 1:
      # MoE MLP layers
      moe_ffn_intermediate_size = config.get("moe_intermediate_size")
      if moe_ffn_intermediate_size is None:
        # moe_intermediate_size refers to the intermediate size of the routed expert
        # For Qwen MoE, moe_intermediate_size is distinct from intermediate_size (for dense layers)
        # Fall back to intermediate_size
        moe_ffn_intermediate_size = config.get("intermediate_size")
        if moe_ffn_intermediate_size is None:
          raise ValueError(
              "MoE model detected (num_experts > 1) but 'moe_intermediate_size' or 'intermediate_size' not found in config."
          )

      layer_mapping.update(
          {
              f"{layer_prefix}.mlp.gate.weight": [num_experts, hidden_size],
          }
      )
      for expert_j in range(num_experts):
        expert_prefix = f"{layer_prefix}.mlp.experts.{expert_j}"
        layer_mapping.update(
            {
                f"{expert_prefix}.gate_proj.weight": [moe_ffn_intermediate_size, hidden_size],
                f"{expert_prefix}.up_proj.weight": [moe_ffn_intermediate_size, hidden_size],
                f"{expert_prefix}.down_proj.weight": [hidden_size, moe_ffn_intermediate_size],
            }
        )
    else:
      # Dense MLP layers
      dense_ffn_intermediate_size = config.get("intermediate_size")
      if dense_ffn_intermediate_size is None:
        raise ValueError("'intermediate_size' not found in config for a dense MLP.")
      layer_mapping.update(
          {
              f"{layer_prefix}.mlp.gate_proj.weight": [dense_ffn_intermediate_size, hidden_size],
              f"{layer_prefix}.mlp.up_proj.weight": [dense_ffn_intermediate_size, hidden_size],
              f"{layer_prefix}.mlp.down_proj.weight": [hidden_size, dense_ffn_intermediate_size],
          }
      )
    mapping.update(layer_mapping)
  return mapping


def LLAMA31_HF_WEIGHTS_TO_SHAPE(config):
  """Returns mapping between HuggingFace weights path and weights shape.

  Args:
      config (dict): Model configuration dictionary, defined in `model_configs.py`

  Returns:
      dict: A mapping where:
          - Keys are HuggingFace model parameter paths
          - Values are parameter shape as a List
  """

  mapping = {
      "model.embed_tokens.weight": [config["vocab_size"], config["hidden_size"]],
      "model.norm.weight": [config["hidden_size"]],
      "lm_head.weight": [config["vocab_size"], config["hidden_size"]],
  }
  for layer_idx in range(config["num_hidden_layers"]):
    layer_mapping = {
        f"model.layers.{layer_idx}.input_layernorm.weight": [config["hidden_size"]],
        f"model.layers.{layer_idx}.mlp.down_proj.weight": [
            config["hidden_size"],
            config["intermediate_size"],
        ],
        f"model.layers.{layer_idx}.mlp.up_proj.weight": [
            config["intermediate_size"],
            config["hidden_size"],
        ],
        f"model.layers.{layer_idx}.mlp.gate_proj.weight": [
            config["intermediate_size"],
            config["hidden_size"],
        ],
        f"model.layers.{layer_idx}.post_attention_layernorm.weight": [config["hidden_size"]],
        f"model.layers.{layer_idx}.self_attn.k_proj.weight": [
            config["num_key_value_heads"] * config["head_dim"],
            config["hidden_size"],
        ],
        f"model.layers.{layer_idx}.self_attn.o_proj.weight": [
            config["hidden_size"],
            config["num_attention_heads"] * config["head_dim"],
        ],
        f"model.layers.{layer_idx}.self_attn.q_proj.weight": [
            config["num_attention_heads"] * config["head_dim"],
            config["hidden_size"],
        ],
        f"model.layers.{layer_idx}.self_attn.v_proj.weight": [
            config["num_key_value_heads"] * config["head_dim"],
            config["hidden_size"],
        ],
    }
    mapping = {**mapping, **layer_mapping}
  return mapping


def MIXTRAL_HF_WEIGHTS_TO_SHAPE(config):
  """
  Returns a mapping of Hugging Face parameter names to their tensor shapes.

  Args:
      config (dict): The model configuration dictionary.

  Returns:
      A dictionary mapping Hugging Face parameter paths to their tensor shapes.
  """
  shapes = {}

  # Embedding and LM Head
  shapes["model.embed_tokens.weight"] = [config["vocab_size"], config["hidden_size"]]
  shapes["lm_head.weight"] = [config["vocab_size"], config["hidden_size"]]

  # Final LayerNorm
  shapes["model.norm.weight"] = [config["hidden_size"]]

  # Calculated dimensions
  head_dim = config["hidden_size"] // config["num_attention_heads"]
  kv_dim = config["num_key_value_heads"] * head_dim

  # Decoder Layers
  for i in range(config["num_hidden_layers"]):
    # Attention Projections
    shapes[f"model.layers.{i}.self_attn.q_proj.weight"] = [
        config["hidden_size"],
        config["hidden_size"],
    ]
    shapes[f"model.layers.{i}.self_attn.k_proj.weight"] = [
        kv_dim,
        config["hidden_size"],
    ]
    shapes[f"model.layers.{i}.self_attn.v_proj.weight"] = [
        kv_dim,
        config["hidden_size"],
    ]
    shapes[f"model.layers.{i}.self_attn.o_proj.weight"] = [
        config["hidden_size"],
        config["hidden_size"],
    ]

    # LayerNorms
    shapes[f"model.layers.{i}.input_layernorm.weight"] = [config["hidden_size"]]
    shapes[f"model.layers.{i}.post_attention_layernorm.weight"] = [config["hidden_size"]]

    # MOE Gate
    shapes[f"model.layers.{i}.block_sparse_moe.gate.weight"] = [
        config["num_local_experts"],
        config["hidden_size"],
    ]

    # MOE Experts
    for j in range(config["num_local_experts"]):
      shapes[f"model.layers.{i}.block_sparse_moe.experts.{j}.w1.weight"] = [
          config["intermediate_size"],
          config["hidden_size"],
      ]
      shapes[f"model.layers.{i}.block_sparse_moe.experts.{j}.w2.weight"] = [
          config["hidden_size"],
          config["intermediate_size"],
      ]
      shapes[f"model.layers.{i}.block_sparse_moe.experts.{j}.w3.weight"] = [
          config["intermediate_size"],
          config["hidden_size"],
      ]

  return shapes


def QWEN3_VL_HF_WEIGHTS_TO_SHAPE(config):
  """Returns mapping between HuggingFace Qwen3-VL weights path and weights shape."""
  text_shapes = QWEN_HF_WEIGHTS_TO_SHAPE(config["text_config"])
  vl_shapes = {}
  for k, v in text_shapes.items():
    if k.startswith("model."):
      new_k = k.replace("model.", "model.language_model.")
      vl_shapes[new_k] = v
    else:
      vl_shapes[k] = v

  vision_config = config["vision_config"]
  v_depth = vision_config["depth"]
  v_hidden_size = vision_config["hidden_size"]
  v_intermediate_size = vision_config["intermediate_size"]
  v_out_hidden_size = vision_config["out_hidden_size"]

  vl_shapes["model.visual.patch_embed.proj.weight"] = [v_hidden_size, 3, 2, 16, 16]
  vl_shapes["model.visual.patch_embed.proj.bias"] = [v_hidden_size]
  vl_shapes["model.visual.pos_embed.weight"] = [vision_config["num_position_embeddings"], v_hidden_size]

  for i in range(v_depth):
    prefix = f"model.visual.blocks.{i}"
    vl_shapes[f"{prefix}.norm1.weight"] = [v_hidden_size]
    vl_shapes[f"{prefix}.norm1.bias"] = [v_hidden_size]
    vl_shapes[f"{prefix}.norm2.weight"] = [v_hidden_size]
    vl_shapes[f"{prefix}.norm2.bias"] = [v_hidden_size]
    vl_shapes[f"{prefix}.attn.qkv.weight"] = [3 * v_hidden_size, v_hidden_size]
    vl_shapes[f"{prefix}.attn.qkv.bias"] = [3 * v_hidden_size]
    vl_shapes[f"{prefix}.attn.proj.weight"] = [v_hidden_size, v_hidden_size]
    vl_shapes[f"{prefix}.attn.proj.bias"] = [v_hidden_size]
    vl_shapes[f"{prefix}.mlp.linear_fc1.weight"] = [v_intermediate_size, v_hidden_size]
    vl_shapes[f"{prefix}.mlp.linear_fc1.bias"] = [v_intermediate_size]
    vl_shapes[f"{prefix}.mlp.linear_fc2.weight"] = [v_hidden_size, v_intermediate_size]
    vl_shapes[f"{prefix}.mlp.linear_fc2.bias"] = [v_hidden_size]

  deepstack_indexes = vision_config.get("deepstack_visual_indexes", [5, 11, 17])
  for merger_idx, _ in enumerate(deepstack_indexes):
    prefix = f"model.visual.deepstack_merger_list.{merger_idx}"
    vl_shapes[f"{prefix}.norm.weight"] = [v_intermediate_size]
    vl_shapes[f"{prefix}.norm.bias"] = [v_intermediate_size]
    vl_shapes[f"{prefix}.linear_fc1.weight"] = [v_intermediate_size, v_intermediate_size]
    vl_shapes[f"{prefix}.linear_fc1.bias"] = [v_intermediate_size]
    vl_shapes[f"{prefix}.linear_fc2.weight"] = [v_out_hidden_size, v_intermediate_size]
    vl_shapes[f"{prefix}.linear_fc2.bias"] = [v_out_hidden_size]

  vl_shapes["model.visual.merger.norm.weight"] = [v_hidden_size]
  vl_shapes["model.visual.merger.norm.bias"] = [v_hidden_size]
  vl_shapes["model.visual.merger.linear_fc1.weight"] = [v_intermediate_size, v_intermediate_size]
  vl_shapes["model.visual.merger.linear_fc1.bias"] = [v_intermediate_size]
  vl_shapes["model.visual.merger.linear_fc2.weight"] = [v_out_hidden_size, v_intermediate_size]
  vl_shapes["model.visual.merger.linear_fc2.bias"] = [v_out_hidden_size]

  return vl_shapes


# {maxtext model name: {hf weight name: hf shape}}


def DEEPSEEKV4_HF_WEIGHTS_TO_SHAPE(config):
  """Returns the HuggingFace parameter shapes for DeepSeek V4."""
  hidden_size = config["hidden_size"]
  vocab_size = config["vocab_size"]
  num_hidden_layers = config["num_hidden_layers"]
  q_lora_rank = config.get("q_lora_rank", 1024)
  o_lora_rank = config.get("o_lora_rank", 1024) * config.get("o_groups", 8)
  num_attention_heads = config["num_attention_heads"]
  head_dim = config["head_dim"]
  moe_intermediate_size = config["moe_intermediate_size"]
  n_routed_experts = config["n_routed_experts"]
  hc_mult = config.get("hc_mult", config.get("mhc_expansion_rate", 4))
  hc_dim = (2 * hc_mult) + (hc_mult**2)
  num_hash_layers = config.get("num_hash_layers", config.get("first_num_hash_layers", 3))
  index_n_heads = config.get("index_n_heads", config.get("indexer_n_heads", 64))
  index_head_dim = config.get("index_head_dim", config.get("indexer_head_dim", 128))

  mapping = {
      "embed.weight": [vocab_size, hidden_size],
      "norm.weight": [hidden_size],
      "head.weight": [vocab_size, hidden_size],
      "hc_head_fn": [hc_mult, hidden_size * hc_mult],
      "hc_head_base": [hc_mult],
      "hc_head_scale": [1],
  }

  def _compressor_shapes(comp_prefix, comp_dim, norm_dim, r):
    return {
        f"{comp_prefix}.wgate.weight": [comp_dim, hidden_size],
        f"{comp_prefix}.wkv.weight": [comp_dim, hidden_size],
        f"{comp_prefix}.norm.weight": [norm_dim],
        f"{comp_prefix}.ape": [r, comp_dim],
    }

  def _layer_shapes(layer_prefix, is_hash, ratio):
    """Returns the HF shapes for one DeepSeek-V4 transformer layer under `layer_prefix`.

    Args:
      layer_prefix: HF key prefix, e.g. `layers.3` or `mtp.0`.
      is_hash: Whether the layer uses hash routing (emits `tid2eid` instead of a gate bias).
      ratio: Compression ratio; 0 means the layer has no compressor weights.
    """
    layer_mapping = {
        f"{layer_prefix}.attn_norm.weight": [hidden_size],
        f"{layer_prefix}.ffn_norm.weight": [hidden_size],
        f"{layer_prefix}.attn.wq_a.weight": [q_lora_rank, hidden_size],
        f"{layer_prefix}.attn.q_norm.weight": [q_lora_rank],
        f"{layer_prefix}.attn.wq_b.weight": [num_attention_heads * head_dim, q_lora_rank],
        f"{layer_prefix}.attn.wkv.weight": [
            config.get("num_key_value_heads", 1) * config.get("head_dim", 64),
            hidden_size,
        ],
        f"{layer_prefix}.attn.kv_norm.weight": [head_dim],
        f"{layer_prefix}.attn.attn_sink": [num_attention_heads],
        f"{layer_prefix}.attn.wo_a.weight": [
            o_lora_rank,
            (num_attention_heads * head_dim) // config.get("o_groups", 8),
        ],
        f"{layer_prefix}.attn.wo_b.weight": [hidden_size, o_lora_rank],
        f"{layer_prefix}.hc_attn_fn": [hc_dim, hidden_size * hc_mult],
        f"{layer_prefix}.hc_attn_base": [hc_dim],
        f"{layer_prefix}.hc_attn_scale": [3],
        f"{layer_prefix}.hc_ffn_fn": [hc_dim, hidden_size * hc_mult],
        f"{layer_prefix}.hc_ffn_base": [hc_dim],
        f"{layer_prefix}.hc_ffn_scale": [3],
        f"{layer_prefix}.ffn.gate.weight": [n_routed_experts, hidden_size],
        f"{layer_prefix}.ffn.gate.bias": [n_routed_experts],
    }
    if is_hash:
      layer_mapping[f"{layer_prefix}.ffn.gate.tid2eid"] = [vocab_size, config.get("num_experts_per_tok", 2)]

    if ratio > 0:
      comp_dim = 2 * head_dim if ratio == 4 else head_dim
      layer_mapping.update(_compressor_shapes(f"{layer_prefix}.attn.compressor", comp_dim, head_dim, ratio))
      if ratio == 4:
        layer_mapping.update(
            _compressor_shapes(f"{layer_prefix}.attn.indexer.compressor", 2 * index_head_dim, index_head_dim, ratio)
        )
        layer_mapping[f"{layer_prefix}.attn.indexer.weights_proj.weight"] = [index_n_heads, hidden_size]
        layer_mapping[f"{layer_prefix}.attn.indexer.wq_b.weight"] = [index_n_heads * index_head_dim, q_lora_rank]

    for exp_idx in range(n_routed_experts):
      layer_mapping[f"{layer_prefix}.ffn.experts.{exp_idx}.w1.weight"] = [moe_intermediate_size, hidden_size]
      layer_mapping[f"{layer_prefix}.ffn.experts.{exp_idx}.w2.weight"] = [hidden_size, moe_intermediate_size]
      layer_mapping[f"{layer_prefix}.ffn.experts.{exp_idx}.w3.weight"] = [moe_intermediate_size, hidden_size]

    layer_mapping[f"{layer_prefix}.ffn.shared_experts.w1.weight"] = [moe_intermediate_size, hidden_size]
    layer_mapping[f"{layer_prefix}.ffn.shared_experts.w3.weight"] = [moe_intermediate_size, hidden_size]
    layer_mapping[f"{layer_prefix}.ffn.shared_experts.w2.weight"] = [hidden_size, moe_intermediate_size]

    return layer_mapping

  compress_ratios = config["compress_ratios"]
  for layer_idx in range(num_hidden_layers):
    mapping.update(
        _layer_shapes(
            f"layers.{layer_idx}",
            is_hash=layer_idx < num_hash_layers,
            ratio=compress_ratios[layer_idx],
        )
    )

  # Multi-Token Prediction heads. Each MTP depth owns a full DeepSeek-V4 decoder layer,
  # built as DeepSeek4DecoderLayer(compress_ratio=0, is_hash_routing=False), so it has
  # neither compressor weights nor hash routing but does carry a MoE gate bias. On top of
  # that it has its own norms, a fused input projection and a hyper-connection head.
  mtp_num_layers = config.get(
      "num_nextn_predict_layers",
      config.get("num_mtp_layers", config.get("mtp_num_layers", 0)),
  )
  for mtp_idx in range(mtp_num_layers):
    mtp_prefix = f"mtp.{mtp_idx}"
    mapping.update(_layer_shapes(mtp_prefix, is_hash=False, ratio=0))
    mapping.update(
        {
            f"{mtp_prefix}.enorm.weight": [hidden_size],
            f"{mtp_prefix}.hnorm.weight": [hidden_size],
            f"{mtp_prefix}.norm.weight": [hidden_size],
            f"{mtp_prefix}.e_proj.weight": [hidden_size, hidden_size],
            f"{mtp_prefix}.h_proj.weight": [hidden_size, hidden_size],
            # MaxText fuses these two into a single [2 * emb, emb] kernel, so the export
            # splits one MaxText param into two HF params via this composite key.
            (f"{mtp_prefix}.e_proj.weight", f"{mtp_prefix}.h_proj.weight"): (
                [hidden_size, hidden_size],
                [hidden_size, hidden_size],
            ),
            f"{mtp_prefix}.hc_head_fn": [hc_mult, hidden_size * hc_mult],
            f"{mtp_prefix}.hc_head_base": [hc_mult],
            f"{mtp_prefix}.hc_head_scale": [1],
        }
    )

  return mapping


def _qwen3_8_flash_next_is_prime(n: int) -> bool:
  """Returns whether n is prime."""
  if n < 2:
    return False
  if n < 4:
    return True
  if n % 2 == 0 or n % 3 == 0:
    return False
  i = 5
  while i * i <= n:
    if n % i == 0 or n % (i + 2) == 0:
      return False
    i += 6
  return True


def _qwen3_8_flash_next_nth_prime_after(start: int, nth: int) -> int:
  """Returns the nth prime strictly greater than start."""
  candidate = start
  found = 0
  while found < nth:
    candidate += 1
    if _qwen3_8_flash_next_is_prime(candidate):
      found += 1
  return candidate


def QWEN3_8_FLASH_NEXT_HF_WEIGHTS_TO_SHAPE(config):
  """Generates a shape mapping for HuggingFace Qwen3.8-Flash-Next parameters."""
  # Accept a `PreTrainedConfig` (e.g. `HF_MODEL_CONFIGS[...]`) as well as its `to_dict()` output.
  if hasattr(config, "to_dict"):
    config = config.to_dict()
  tcfg = (
      config.get("text_config", config)
      if isinstance(config, dict) and isinstance(config.get("text_config"), dict)
      else config
  )
  if (
      isinstance(config, dict)
      and not config.get("language_model_only", False)
      and ("text_config" in config or "vision_config" in config)
  ):
    text_base = "model.language_model"
  else:
    text_base = "model"

  hidden_size = tcfg["hidden_size"]
  vocab_size = tcfg["vocab_size"]
  num_hidden_layers = tcfg["num_hidden_layers"]
  num_attention_heads = tcfg["num_attention_heads"]
  num_key_value_heads = tcfg["num_key_value_heads"]
  head_dim = tcfg["head_dim"]
  hc_count = tcfg.get("hc_count", 4)
  hc_lowrank = tcfg.get("hc_lowrank", 320)
  hc_dim = hc_count * hidden_size
  moe_intermediate_size = tcfg["moe_intermediate_size"]
  shared_expert_intermediate_size = tcfg["shared_expert_intermediate_size"]
  num_experts = tcfg["num_experts"]
  linear_num_key_heads = tcfg["linear_num_key_heads"]
  linear_num_value_heads = tcfg["linear_num_value_heads"]
  linear_key_head_dim = tcfg["linear_key_head_dim"]
  linear_value_head_dim = tcfg["linear_value_head_dim"]
  linear_conv_kernel_dim = tcfg.get("linear_conv_kernel_dim", 4)
  indexer_n_heads = tcfg.get("indexer_n_heads", 4)
  indexer_kv_heads = tcfg.get("indexer_kv_heads", 1)
  indexer_head_dim = tcfg.get("indexer_head_dim", 128)
  layer_types = tcfg.get("layer_types") or [
      "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_hidden_layers)
  ]

  q_dim = num_attention_heads * head_dim
  kv_dim = num_key_value_heads * head_dim
  gdn_k_dim = linear_num_key_heads * linear_key_head_dim
  gdn_v_dim = linear_num_value_heads * linear_value_head_dim
  conv_dim = 2 * gdn_k_dim + gdn_v_dim

  mapping = {
      f"{text_base}.embed_tokens.weight": [vocab_size, hidden_size],
      "lm_head.weight": [vocab_size, hidden_size],
      f"{text_base}.hyper_connection_mixer.hc_norm.weight": [hc_dim],
      f"{text_base}.hyper_connection_mixer.input_mix_weight_down.weight": [
          hc_lowrank,
          hc_dim,
      ],
      f"{text_base}.hyper_connection_mixer.input_mix_weight_up.weight": [
          hc_dim,
          hc_lowrank,
      ],
  }

  def _layer_shapes(prefix: str, is_qsa: bool) -> dict:
    layer_map = {
        f"{prefix}.mlp.gate.weight": [num_experts, hidden_size],
        f"{prefix}.mlp.experts.gate_up_proj": [
            num_experts,
            2 * moe_intermediate_size,
            hidden_size,
        ],
        f"{prefix}.mlp.experts.down_proj": [
            num_experts,
            hidden_size,
            moe_intermediate_size,
        ],
        f"{prefix}.mlp.shared_expert.gate_proj.weight": [
            shared_expert_intermediate_size,
            hidden_size,
        ],
        f"{prefix}.mlp.shared_expert.up_proj.weight": [
            shared_expert_intermediate_size,
            hidden_size,
        ],
        f"{prefix}.mlp.shared_expert.down_proj.weight": [
            hidden_size,
            shared_expert_intermediate_size,
        ],
        f"{prefix}.mlp.shared_expert_gate.weight": [1, hidden_size],
    }
    for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
      layer_map.update(
          {
              f"{prefix}.{hc}.hc_norm.weight": [hc_dim],
              f"{prefix}.{hc}.input_mix_weight_down.weight": [hc_lowrank, hc_dim],
              f"{prefix}.{hc}.input_mix_weight_up.weight": [hc_dim, hc_lowrank],
              f"{prefix}.{hc}.block_inject_weight.weight": [hc_count, hc_dim],
          }
      )
    if is_qsa:
      layer_map.update(
          {
              f"{prefix}.self_attn.q_proj.weight": [2 * q_dim, hidden_size],
              f"{prefix}.self_attn.k_proj.weight": [kv_dim, hidden_size],
              f"{prefix}.self_attn.v_proj.weight": [kv_dim, hidden_size],
              f"{prefix}.self_attn.o_proj.weight": [hidden_size, q_dim],
              f"{prefix}.self_attn.q_norm.weight": [head_dim],
              f"{prefix}.self_attn.k_norm.weight": [head_dim],
              f"{prefix}.self_attn.indexer.index_qk_proj.weight": [
                  (indexer_n_heads + indexer_kv_heads) * indexer_head_dim,
                  hidden_size,
              ],
              f"{prefix}.self_attn.indexer.q_layernorm.weight": [indexer_head_dim],
              f"{prefix}.self_attn.indexer.k_layernorm.weight": [indexer_head_dim],
          }
      )
    else:
      layer_map.update(
          {
              f"{prefix}.linear_attn.A_log": [linear_num_value_heads],
              f"{prefix}.linear_attn.dt_bias": [linear_num_value_heads],
              f"{prefix}.linear_attn.conv1d.weight": [
                  conv_dim,
                  1,
                  linear_conv_kernel_dim,
              ],
              f"{prefix}.linear_attn.in_proj_qkv.weight": [conv_dim, hidden_size],
              f"{prefix}.linear_attn.in_proj_z.weight": [gdn_v_dim, hidden_size],
              f"{prefix}.linear_attn.in_proj_b.weight": [
                  linear_num_value_heads,
                  hidden_size,
              ],
              f"{prefix}.linear_attn.in_proj_a.weight": [
                  linear_num_value_heads,
                  hidden_size,
              ],
              f"{prefix}.linear_attn.norm.weight": [linear_value_head_dim],
              f"{prefix}.linear_attn.out_proj.weight": [hidden_size, gdn_v_dim],
          }
      )
    return layer_map

  for layer_idx in range(num_hidden_layers):
    is_qsa = layer_types[layer_idx] == "full_attention"
    mapping.update(_layer_shapes(f"{text_base}.layers.{layer_idx}", is_qsa=is_qsa))

  ple_layer_ids = tcfg.get("ple_layer_ids", [2])
  if tcfg.get("use_ple_layer", bool(ple_layer_ids)):
    default_pid = (int(ple_layer_ids[0]) - 1) if ple_layer_ids else 1
    ple_layer_id = tcfg.get("ple_layer_id", default_pid)
    ple_pfx = f"{text_base}.layers.{ple_layer_id}.ple"
    ple_embed_dim = tcfg.get("ple_embed_dim", hidden_size)
    ple_conv_kernel_size = tcfg.get("ple_conv_kernel_size", 4)
    ngram_size = tcfg.get("ngram_size", 3)
    heads_per_ngram = tcfg.get("heads_per_ngram", 8)
    ngram_vocab_size_base = tcfg.get("ngram_vocab_size_base", 20000000)
    split_ngram_parts = max(1, int(tcfg.get("split_ngram_parts", 128)))
    divisible_by = tcfg.get("make_ngram_vocab_size_divisible_by", 128)

    ngram_heads = (ngram_size - 1) * heads_per_ngram
    head_dim_per_ngram = ple_embed_dim // ngram_heads
    total_vocab = sum(_qwen3_8_flash_next_nth_prime_after(ngram_vocab_size_base - 1, h + 1) for h in range(ngram_heads))
    padded_vocab_size = math.ceil(total_vocab / divisible_by) * divisible_by
    shard_rows = padded_vocab_size // split_ngram_parts

    mapping.update(
        {
            f"{ple_pfx}.conv1d.weight": [hc_dim, 1, ple_conv_kernel_size],
            f"{ple_pfx}.key_proj.weight": [hc_dim, ple_embed_dim],
            f"{ple_pfx}.value_proj.weight": [hidden_size, ple_embed_dim],
            f"{ple_pfx}.norm_key.weight": [hc_dim],
            f"{ple_pfx}.norm_query.weight": [hc_dim],
            f"{ple_pfx}.norm_conv.weight": [hc_dim],
            f"{ple_pfx}.ple_embedding.ngram_embedding.weight": [
                padded_vocab_size,
                head_dim_per_ngram,
            ],
        }
    )
    shard_keys = tuple(f"{ple_pfx}.ple_embedding.ngram_embedding.shard_{s}.weight" for s in range(split_ngram_parts))
    for sk in shard_keys:
      mapping[sk] = [shard_rows, head_dim_per_ngram]
    mapping[shard_keys] = tuple([shard_rows, head_dim_per_ngram] for _ in range(split_ngram_parts))

  mtp_num_layers = tcfg.get("mtp_num_hidden_layers", tcfg.get("mtp_num_layers", 1))
  if mtp_num_layers and mtp_num_layers > 0:
    mapping.update(
        {
            "mtp.pre_fc_norm_embedding.weight": [hidden_size],
            "mtp.pre_fc_norm_hidden.weight": [hc_dim],
            "mtp.fc_embedding.weight": [hidden_size, hidden_size],
            "mtp.fc_hidden.weight": [hidden_size, hidden_size],
            "mtp.hyper_connection_mixer.hc_norm.weight": [hc_dim],
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight": [
                hc_lowrank,
                hc_dim,
            ],
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight": [
                hc_dim,
                hc_lowrank,
            ],
        }
    )
    for mtp_idx in range(mtp_num_layers):
      mapping.update(_layer_shapes(f"mtp.layers.{mtp_idx}", is_qsa=True))

  return mapping


def HY4_HF_WEIGHTS_TO_SHAPE(config):
  """Returns the HuggingFace parameter shapes for Hy4-preview."""
  hidden_size = config["hidden_size"]
  vocab_size = config["vocab_size"]
  num_hidden_layers = config["num_hidden_layers"]
  intermediate_size = config["intermediate_size"]
  moe_intermediate_size = config["moe_intermediate_size"]
  n_routed_experts = config["n_routed_experts"]
  num_attention_heads = config["num_attention_heads"]
  q_lora_rank = config["q_lora_rank"]
  kv_lora_rank = config["kv_lora_rank"]
  qk_nope_head_dim = config["qk_nope_head_dim"]
  qk_rope_head_dim = config["qk_rope_head_dim"]
  v_head_dim = config["v_head_dim"]
  index_n_heads = config["index_n_heads"]
  index_head_dim = config["index_head_dim"]
  hc_mult = config.get("hc_mult", 4)
  first_num_dense_layers = config.get("first_num_dense_layers", 1)

  mapping = {
      "model.embed_tokens.weight": [vocab_size, hidden_size],
      "model.hc_head.hc_head_fn": [hc_mult, hc_mult * hidden_size],
      "model.hc_head.hc_head_base": [hc_mult],
      "model.hc_head.hc_head_scale": [1],
      "model.norm.weight": [hidden_size],
      "lm_head.weight": [vocab_size, hidden_size],
  }

  for i in range(num_hidden_layers):
    pfx = f"model.layers.{i}"
    is_full_idx = (i < first_num_dense_layers) or ((i - first_num_dense_layers) % 4 == 0)
    is_moe = i >= first_num_dense_layers
    mapping.update(
        {
            f"{pfx}.input_layernorm.weight": [hidden_size],
            f"{pfx}.post_attention_layernorm.weight": [hidden_size],
            f"{pfx}.hc_attn_layer.hc_pre.hc_fn": [2 * hc_mult, hc_mult * hidden_size],
            f"{pfx}.hc_attn_layer.hc_pre.hc_base": [2 * hc_mult],
            f"{pfx}.hc_attn_layer.hc_pre.hc_scale": [2],
            f"{pfx}.hc_mlp_layer.hc_pre.hc_fn": [2 * hc_mult, hc_mult * hidden_size],
            f"{pfx}.hc_mlp_layer.hc_pre.hc_base": [2 * hc_mult],
            f"{pfx}.hc_mlp_layer.hc_pre.hc_scale": [2],
            f"{pfx}.self_attn.q_a_proj.weight": [q_lora_rank, hidden_size],
            f"{pfx}.self_attn.q_a_layernorm.weight": [q_lora_rank],
            f"{pfx}.self_attn.q_b_proj.weight": [
                num_attention_heads * (qk_nope_head_dim + qk_rope_head_dim),
                q_lora_rank,
            ],
            f"{pfx}.self_attn.kv_a_proj_with_mqa.weight": [kv_lora_rank + qk_rope_head_dim, hidden_size],
            f"{pfx}.self_attn.kv_a_layernorm.weight": [kv_lora_rank],
            f"{pfx}.self_attn.kv_b_proj.weight": [num_attention_heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank],
            f"{pfx}.self_attn.linear_gate.weight": [num_attention_heads * v_head_dim, hidden_size],
            f"{pfx}.self_attn.o_proj.weight": [hidden_size, num_attention_heads * v_head_dim],
            f"{pfx}.self_attn.learnable_sink_param": [num_attention_heads],
        }
    )
    if is_full_idx:
      mapping.update(
          {
              f"{pfx}.self_attn.indexer.wq_b.weight": [index_n_heads * index_head_dim, q_lora_rank],
              f"{pfx}.self_attn.indexer.wk.weight": [index_head_dim, hidden_size],
              f"{pfx}.self_attn.indexer.k_norm.weight": [index_head_dim],
              f"{pfx}.self_attn.indexer.k_norm.bias": [index_head_dim],
              f"{pfx}.self_attn.indexer.weights_proj.weight": [index_n_heads, hidden_size],
          }
      )
    if not is_moe:
      mapping.update(
          {
              f"{pfx}.mlp.gate_proj.weight": [intermediate_size, hidden_size],
              f"{pfx}.mlp.up_proj.weight": [intermediate_size, hidden_size],
              f"{pfx}.mlp.down_proj.weight": [hidden_size, intermediate_size],
          }
      )
    else:
      mapping.update(
          {
              f"{pfx}.mlp.gate.weight": [n_routed_experts, hidden_size],
              f"{pfx}.mlp.gate.e_score_correction_bias": [n_routed_experts],
              f"{pfx}.mlp.experts.gate_up_proj": [n_routed_experts, 2 * moe_intermediate_size, hidden_size],
              f"{pfx}.mlp.experts.down_proj": [n_routed_experts, hidden_size, moe_intermediate_size],
              f"{pfx}.mlp.shared_experts.gate_proj.weight": [moe_intermediate_size, hidden_size],
              f"{pfx}.mlp.shared_experts.up_proj.weight": [moe_intermediate_size, hidden_size],
              f"{pfx}.mlp.shared_experts.down_proj.weight": [hidden_size, moe_intermediate_size],
          }
      )

  return mapping


# Local copies of the Kimi-K3 config helpers in `param_mapping.py` (kept in sync by
# `kimi_k3_config_test`): this module stays dependency-free (stdlib only, no `maxtext.*` imports).
def _kimi_k3_hf_text_config(config) -> dict:
  """Returns the Kimi-K3 language-model HF config as a plain dict.

  Accepts a dict or a `PretrainedConfig` (normalized with `.to_dict()`, which also turns
  nested configs into dicts). The released moonshotai/Kimi-K3 `config.json`
  (`KimiK3ForConditionalGeneration`) nests every language-model field under `text_config`,
  so that is unwrapped when present; `hf_model_configs.kimi_k3_dict` is the already-flat
  `text_config`. All Kimi-K3 mapping/hook/shape functions go through this helper.
  """
  if hasattr(config, "to_dict"):
    config = config.to_dict()
  if not isinstance(config, dict):
    raise TypeError(f"kimi-k3 expects the HF config as a dict or PretrainedConfig, got {type(config).__name__}")
  text_config = config.get("text_config")
  if text_config is not None:
    config = text_config.to_dict() if hasattr(text_config, "to_dict") else dict(text_config)
  return config


def _kimi_k3_hf_require(config: dict, key: str):
  """Returns `config[key]`, raising instead of falling back to a production default."""
  if config.get(key) is None:
    raise ValueError(f"kimi-k3 checkpoint conversion requires `{key}` in the HF (text) config")
  return config[key]


def _kimi_k3_hf_full_attn_layers(config) -> set[int]:
  """Returns the 0-indexed set of full-attention (MLA) layer indices.

  Two sources are accepted, with an explicit index base for each rather than sniffing:
    * `config["linear_attn_config"]["full_attn_layers"]` -- the Hugging Face field. It is
      1-indexed by definition (`KimiLinearConfig.is_kda_layer` tests `layer_idx + 1`) and
      is authoritative when present.
    * `config["full_attn_layers"]` at the top level -- the MaxText convention used by
      `kimi-k3.yml` and by test configs, 0-indexed.
  There is no default layout: a config with neither field (or without `num_hidden_layers`)
  raises, so a reduced config cannot silently pick up the production KDA/MLA split.
  """
  config = _kimi_k3_hf_text_config(config)
  if config.get("num_hidden_layers") is None:
    raise ValueError("kimi-k3 param mapping requires `num_hidden_layers` in the HF config")
  num_layers = int(config["num_hidden_layers"])
  linear_cfg = config.get("linear_attn_config") or {}
  if linear_cfg.get("full_attn_layers") is not None:
    full_attn_layers = {int(x) - 1 for x in linear_cfg["full_attn_layers"]}
  elif config.get("full_attn_layers") is not None:
    full_attn_layers = {int(x) for x in config["full_attn_layers"]}
  else:
    raise ValueError(
        "kimi-k3 param mapping requires `linear_attn_config.full_attn_layers` (HF, 1-indexed) "
        "or a top-level `full_attn_layers` (0-indexed)"
    )
  bad = sorted(i for i in full_attn_layers if not 0 <= i < num_layers)
  if bad:
    raise ValueError(f"kimi-k3 full_attn_layers resolved to out-of-range 0-indexed layers {bad} for {num_layers} layers")
  return full_attn_layers


def KIMI_K3_HF_WEIGHTS_TO_SHAPE(config):
  """Returns the HF weight name -> shape map for the released moonshotai/Kimi-K3 language model.

  Keys carry the `language_model.` prefix of the released `KimiK3ForConditionalGeneration`
  checkpoint, matching `param_mapping.KIMI_K3_MAXTEXT_TO_HF_PARAM_MAPPING`. Accepts the flat
  `text_config` dict, the nested released `config.json` dict, or a `PretrainedConfig`.
  """
  config = _kimi_k3_hf_text_config(config)

  def req(key):
    return int(_kimi_k3_hf_require(config, key))

  hidden = req("hidden_size")
  vocab = req("vocab_size")
  num_layers = req("num_hidden_layers")
  first_dense = req("first_k_dense_replace")
  full_attn_layers = _kimi_k3_hf_full_attn_layers(config)
  linear_cfg = config.get("linear_attn_config") or {}

  lm = "language_model.model"
  mapping = {
      f"{lm}.embed_tokens.weight": [vocab, hidden],
      f"{lm}.norm.weight": [hidden],
      "language_model.lm_head.weight": [vocab, hidden],
      f"{lm}.output_attn_res_norm.weight": [hidden],
      f"{lm}.output_attn_res_proj.weight": [1, hidden],
  }

  for i in range(num_layers):
    p = f"{lm}.layers.{i}"
    mapping.update(
        {
            f"{p}.input_layernorm.weight": [hidden],
            f"{p}.post_attention_layernorm.weight": [hidden],
            f"{p}.self_attention_res_norm.weight": [hidden],
            f"{p}.self_attention_res_proj.weight": [1, hidden],
            f"{p}.mlp_res_norm.weight": [hidden],
            f"{p}.mlp_res_proj.weight": [1, hidden],
        }
    )
    a = f"{p}.self_attn"
    if i in full_attn_layers:
      heads = req("num_attention_heads")
      q_lora, kv_lora = req("q_lora_rank"), req("kv_lora_rank")
      nope, rope, v_dim = req("qk_nope_head_dim"), req("qk_rope_head_dim"), req("v_head_dim")
      mapping.update(
          {
              f"{a}.q_a_proj.weight": [q_lora, hidden],
              f"{a}.q_a_layernorm.weight": [q_lora],
              f"{a}.q_b_proj.weight": [heads * (nope + rope), q_lora],
              f"{a}.kv_a_proj_with_mqa.weight": [kv_lora + rope, hidden],
              f"{a}.kv_a_layernorm.weight": [kv_lora],
              f"{a}.kv_b_proj.weight": [heads * (nope + v_dim), kv_lora],
              f"{a}.g_proj.weight": [heads * v_dim, hidden],
              f"{a}.o_proj.weight": [hidden, heads * v_dim],
          }
      )
    else:
      kda_heads = int(_kimi_k3_hf_require(linear_cfg, "num_heads"))
      head_dim = int(_kimi_k3_hf_require(linear_cfg, "head_dim"))
      conv = int(_kimi_k3_hf_require(linear_cfg, "short_conv_kernel_size"))
      proj = kda_heads * head_dim
      mapping.update(
          {
              f"{a}.q_proj.weight": [proj, hidden],
              f"{a}.k_proj.weight": [proj, hidden],
              f"{a}.v_proj.weight": [proj, hidden],
              f"{a}.q_conv1d.weight": [proj, 1, conv],
              f"{a}.k_conv1d.weight": [proj, 1, conv],
              f"{a}.v_conv1d.weight": [proj, 1, conv],
              # The release stores A_log as [head_dim]: num_heads log-decays then zero padding.
              f"{a}.A_log": [max(head_dim, kda_heads)],
              f"{a}.f_a_proj.weight": [head_dim, hidden],
              f"{a}.f_b_proj.weight": [proj, head_dim],
              f"{a}.dt_bias": [proj],
              f"{a}.b_proj.weight": [kda_heads, hidden],
              f"{a}.g_proj.weight": [proj, hidden],
              f"{a}.o_norm.weight": [head_dim],
              f"{a}.o_proj.weight": [hidden, proj],
          }
      )

    if i < first_dense:
      inter = req("intermediate_size")
      mapping.update(
          {
              f"{p}.mlp.gate_proj.weight": [inter, hidden],
              f"{p}.mlp.up_proj.weight": [inter, hidden],
              f"{p}.mlp.down_proj.weight": [hidden, inter],
          }
      )
    else:
      num_experts = req("num_experts")
      moe_inter = req("moe_intermediate_size")
      moe_hidden = req("routed_expert_hidden_size")
      shared_inter = moe_inter * req("num_shared_experts")
      m = f"{p}.block_sparse_moe"
      mapping.update(
          {
              f"{m}.gate.weight": [num_experts, hidden],
              f"{m}.gate.e_score_correction_bias": [num_experts],
              f"{m}.routed_expert_down_proj.weight": [moe_hidden, hidden],
              f"{m}.routed_expert_norm.weight": [moe_hidden],
              f"{m}.routed_expert_up_proj.weight": [hidden, moe_hidden],
              f"{m}.shared_experts.gate_proj.weight": [shared_inter, hidden],
              f"{m}.shared_experts.up_proj.weight": [shared_inter, hidden],
              f"{m}.shared_experts.down_proj.weight": [hidden, shared_inter],
          }
      )
      for e in range(num_experts):
        mapping[f"{m}.experts.{e}.w1.weight"] = [moe_inter, moe_hidden]
        mapping[f"{m}.experts.{e}.w3.weight"] = [moe_inter, moe_hidden]
        mapping[f"{m}.experts.{e}.w2.weight"] = [moe_hidden, moe_inter]

  return mapping


def DEEPSEEK_V41_HF_WEIGHTS_TO_SHAPE(config):
  """Generates a mapping of Hugging Face parameter paths to their expected shapes for DeepSeek-V4.1."""
  vocab_size = config["vocab_size"]
  hidden_size = config["hidden_size"]
  num_hidden_layers = config["num_hidden_layers"]
  num_attention_heads = config["num_attention_heads"]
  head_dim = config["head_dim"]
  q_lora_rank = config["q_lora_rank"]
  o_lora_rank = config["o_lora_rank"]
  o_groups = config["o_groups"]
  moe_intermediate_size = config["moe_intermediate_size"]
  n_routed_experts = config["n_routed_experts"]
  hc_mult = config["hc_mult"]
  hc_dim = (2 + hc_mult) * hc_mult
  compress_ratios = config["compress_ratios"]
  kv_source_layer_ids = set(config["kv_source_layer_ids"])
  index_source_layer_ids = set(config["index_source_layer_ids"])
  index_n_heads = config["index_n_heads"]
  index_head_dim = config["index_head_dim"]
  engram_layer_ids = list(config["engram_layer_ids"])
  engram_num_embeddings = list(config["engram_num_embeddings"])
  engram_max_ngram_size = config["engram_max_ngram_size"]
  engram_n_heads = config["engram_n_heads"]
  engram_head_dim = config["engram_head_dim"]
  n_hash_cols = (engram_max_ngram_size - 1) * engram_n_heads
  has_vision = "vision_config" in config and config["vision_config"] is not None

  mapping = {
      "embed.weight": [vocab_size, hidden_size],
      "norm.weight": [hidden_size],
      "head.weight": [vocab_size, hidden_size],
  }
  for layer_idx in range(num_hidden_layers):
    pfx = f"layers.{layer_idx}"
    mapping.update(
        {
            f"{pfx}.attn_norm.weight": [hidden_size],
            f"{pfx}.ffn_norm.weight": [hidden_size],
            f"{pfx}.hc_attn_fn": [hc_dim, hidden_size * hc_mult],
            f"{pfx}.hc_attn_base": [hc_dim],
            f"{pfx}.hc_attn_scale": [3],
            f"{pfx}.hc_ffn_fn": [hc_dim, hidden_size * hc_mult],
            f"{pfx}.hc_ffn_base": [hc_dim],
            f"{pfx}.hc_ffn_scale": [3],
            f"{pfx}.attn.wq_a.weight": [q_lora_rank, hidden_size],
            f"{pfx}.attn.q_norm.weight": [q_lora_rank],
            f"{pfx}.attn.wq_b.weight": [num_attention_heads * head_dim, q_lora_rank],
            f"{pfx}.attn.wkv.weight": [head_dim, hidden_size],
            f"{pfx}.attn.kv_norm.weight": [head_dim],
            f"{pfx}.attn.wo_a.weight": [o_groups * o_lora_rank, num_attention_heads * head_dim // o_groups],
            f"{pfx}.attn.wo_b.weight": [hidden_size, o_groups * o_lora_rank],
            f"{pfx}.attn.attn_sink": [num_attention_heads],
            f"{pfx}.ffn.gate.weight": [n_routed_experts, hidden_size],
            f"{pfx}.ffn.gate.bias": [n_routed_experts],
            f"{pfx}.ffn.shared_experts.w1.weight": [moe_intermediate_size, hidden_size],
            f"{pfx}.ffn.shared_experts.w2.weight": [hidden_size, moe_intermediate_size],
            f"{pfx}.ffn.shared_experts.w3.weight": [moe_intermediate_size, hidden_size],
        }
    )
    if has_vision:
      mapping[f"{pfx}.ffn.gate.bias_vl"] = [n_routed_experts]
    if layer_idx in kv_source_layer_ids:
      mapping[f"{pfx}.attn.compressor.wkv.weight"] = [head_dim, hidden_size]
      mapping[f"{pfx}.attn.compressor.norm.weight"] = [head_dim]
      if compress_ratios[layer_idx] > 1:
        mapping[f"{pfx}.attn.compressor.wgate.weight"] = [head_dim, hidden_size]
    if layer_idx in index_source_layer_ids:
      mapping[f"{pfx}.attn.indexer.wq_b.weight"] = [index_n_heads * index_head_dim, q_lora_rank]
      mapping[f"{pfx}.attn.indexer.weights_proj.weight"] = [index_n_heads, hidden_size]
      if layer_idx in kv_source_layer_ids:
        mapping[f"{pfx}.attn.indexer.wk.weight"] = [index_head_dim, head_dim]
        mapping[f"{pfx}.attn.indexer.k_norm.weight"] = [index_head_dim]
    for exp_idx in range(n_routed_experts):
      mapping[f"{pfx}.ffn.experts.{exp_idx}.w1.weight"] = [moe_intermediate_size, hidden_size]
      mapping[f"{pfx}.ffn.experts.{exp_idx}.w2.weight"] = [hidden_size, moe_intermediate_size]
      mapping[f"{pfx}.ffn.experts.{exp_idx}.w3.weight"] = [moe_intermediate_size, hidden_size]
    if layer_idx in engram_layer_ids:
      engram_pos = engram_layer_ids.index(layer_idx)
      mapping[f"{pfx}.engram.embed.weight"] = [engram_num_embeddings[engram_pos], engram_head_dim]
      mapping[f"{pfx}.engram.wkv.weight"] = [hidden_size * (hc_mult + 1), n_hash_cols * engram_head_dim]
      mapping[f"{pfx}.engram.q_weight"] = [hc_mult, hidden_size]
      mapping[f"{pfx}.engram.k_weight"] = [hc_mult, hidden_size]

  if has_vision:
    vcfg = config["vision_config"]
    vis_hidden = vcfg["hidden_size"]
    vis_inter = vcfg["intermediate_size"]
    vis_layers = vcfg["num_hidden_layers"]
    patch_size = vcfg["patch_size"]
    num_channels = vcfg["num_channels"]
    downsample_ratio = vcfg["downsample_ratio"]
    mapping.update(
        {
            "vision.patch_embed.proj.weight": [vis_hidden, num_channels * patch_size * patch_size],
            "vision.patch_embed.proj.bias": [vis_hidden],
            "vision.norm.weight": [vis_hidden],
            "aligner.w1.weight": [hidden_size, vis_hidden * downsample_ratio * downsample_ratio],
            "aligner.w1.bias": [hidden_size],
            "aligner.w2.weight": [hidden_size, hidden_size],
            "aligner.w2.bias": [hidden_size],
            "image_start": [hidden_size],
            "image_end": [hidden_size],
            "image_newline": [hidden_size],
        }
    )
    for blk_idx in range(vis_layers):
      vblk = f"vision.blocks.{blk_idx}"
      mapping.update(
          {
              f"{vblk}.norm1.weight": [vis_hidden],
              f"{vblk}.norm2.weight": [vis_hidden],
              f"{vblk}.attn.wqkv.weight": [3 * vis_hidden, vis_hidden],
              f"{vblk}.attn.wqkv.bias": [3 * vis_hidden],
              f"{vblk}.attn.wo.weight": [vis_hidden, vis_hidden],
              f"{vblk}.attn.wo.bias": [vis_hidden],
              f"{vblk}.mlp.w1.weight": [2 * vis_inter, vis_hidden],
              f"{vblk}.mlp.w2.weight": [vis_hidden, vis_inter],
          }
      )

  n_mtp_layers = int(config["num_nextn_predict_layers"]) if config.get("num_nextn_predict_layers") is not None else 0
  dspark_block_size = int(config["dspark_block_size"]) if config.get("dspark_block_size") is not None else 0
  if n_mtp_layers > 0 and dspark_block_size > 0:
    dspark_target_layer_ids = list(config["dspark_target_layer_ids"])
    dspark_markov_rank = int(config["dspark_markov_rank"]) if config.get("dspark_markov_rank") is not None else 256
    raw_dspark_experts = (
        int(config["dspark_n_routed_experts"]) if config.get("dspark_n_routed_experts") is not None else 0
    )
    dspark_experts = raw_dspark_experts if raw_dspark_experts > 0 else n_routed_experts
    for s in range(n_mtp_layers):
      pfx = f"mtp.{s}"
      if s == 0:
        mapping[f"{pfx}.main_proj.weight"] = [hidden_size, len(dspark_target_layer_ids) * hidden_size]
        mapping[f"{pfx}.main_norm.weight"] = [hidden_size]
      mapping.update(
          {
              f"{pfx}.attn_norm.weight": [hidden_size],
              f"{pfx}.ffn_norm.weight": [hidden_size],
              f"{pfx}.hc_attn_fn": [hc_dim, hidden_size * hc_mult],
              f"{pfx}.hc_attn_base": [hc_dim],
              f"{pfx}.hc_attn_scale": [3],
              f"{pfx}.hc_ffn_fn": [hc_dim, hidden_size * hc_mult],
              f"{pfx}.hc_ffn_base": [hc_dim],
              f"{pfx}.hc_ffn_scale": [3],
              f"{pfx}.attn.wq_a.weight": [q_lora_rank, hidden_size],
              f"{pfx}.attn.q_norm.weight": [q_lora_rank],
              f"{pfx}.attn.wq_b.weight": [num_attention_heads * head_dim, q_lora_rank],
              f"{pfx}.attn.wkv.weight": [head_dim, hidden_size],
              f"{pfx}.attn.kv_norm.weight": [head_dim],
              f"{pfx}.attn.wo_a.weight": [o_groups * o_lora_rank, num_attention_heads * head_dim // o_groups],
              f"{pfx}.attn.wo_b.weight": [hidden_size, o_groups * o_lora_rank],
              f"{pfx}.attn.attn_sink": [num_attention_heads],
              f"{pfx}.ffn.gate.weight": [dspark_experts, hidden_size],
              f"{pfx}.ffn.gate.bias": [dspark_experts],
              f"{pfx}.ffn.shared_experts.w1.weight": [moe_intermediate_size, hidden_size],
              f"{pfx}.ffn.shared_experts.w2.weight": [hidden_size, moe_intermediate_size],
              f"{pfx}.ffn.shared_experts.w3.weight": [moe_intermediate_size, hidden_size],
          }
      )
      if has_vision:
        mapping[f"{pfx}.ffn.gate.bias_vl"] = [dspark_experts]
      for e in range(dspark_experts):
        mapping[f"{pfx}.ffn.experts.{e}.w1.weight"] = [moe_intermediate_size, hidden_size]
        mapping[f"{pfx}.ffn.experts.{e}.w2.weight"] = [hidden_size, moe_intermediate_size]
        mapping[f"{pfx}.ffn.experts.{e}.w3.weight"] = [moe_intermediate_size, hidden_size]
      if s == n_mtp_layers - 1:
        mapping[f"{pfx}.norm.weight"] = [hidden_size]
        mapping[f"{pfx}.markov_head.embed.weight"] = [vocab_size, dspark_markov_rank]
        mapping[f"{pfx}.markov_head.head.weight"] = [vocab_size, dspark_markov_rank]
        mapping[f"{pfx}.confidence_head.proj.weight"] = [1, hidden_size + dspark_markov_rank]
  return mapping


def MUSE_SPARK_HF_WEIGHTS_TO_SHAPE(config):
  """Returns mapping between HuggingFace weights path and weights shape for meta-models/Muse-Spark-Open-816B-A42B."""
  if not isinstance(config, dict):
    config = config.to_dict()
  tcfg = config.get("text_config", config)
  if not isinstance(tcfg, dict):
    tcfg = tcfg.to_dict()
  hidden_size = tcfg["hidden_size"]
  intermediate_size = tcfg["intermediate_size"]
  moe_hidden_size = tcfg.get("moe_hidden_size", hidden_size)
  moe_intermediate_size = tcfg["moe_intermediate_size"]
  num_hidden_layers = tcfg["num_hidden_layers"]
  num_attention_heads = tcfg["num_attention_heads"]
  num_key_value_heads = tcfg["num_key_value_heads"]
  head_dim = tcfg.get("head_dim", hidden_size // num_attention_heads)
  num_local_experts = tcfg["num_local_experts"]
  vocab_size = tcfg["vocab_size"]
  mlp_layer_types = tcfg.get("mlp_layer_types", ["sparse"] * num_hidden_layers)

  mapping = {
      "model.language_model.embed_tokens.weight": [vocab_size, hidden_size],
      "model.language_model.norm.weight": [hidden_size],
      "lm_head.weight": [vocab_size, hidden_size],
  }

  for i in range(num_hidden_layers):
    pfx = f"model.language_model.layers.{i}"
    is_moe = i < len(mlp_layer_types) and mlp_layer_types[i] == "sparse"
    mapping.update(
        {
            f"{pfx}.input_layernorm.weight": [hidden_size],
            f"{pfx}.self_attn.q_proj.weight": [num_attention_heads * head_dim, hidden_size],
            f"{pfx}.self_attn.k_proj.weight": [num_key_value_heads * head_dim, hidden_size],
            f"{pfx}.self_attn.v_proj.weight": [num_key_value_heads * head_dim, hidden_size],
            f"{pfx}.self_attn.gate_proj.weight": [num_attention_heads * head_dim, hidden_size],
            f"{pfx}.self_attn.o_proj.weight": [hidden_size, num_attention_heads * head_dim],
            f"{pfx}.post_attention_residual_gate.gate": [hidden_size],
            f"{pfx}.pre_feedforward_layernorm.weight": [hidden_size],
            f"{pfx}.post_feedforward_layernorm.weight": [hidden_size],
            f"{pfx}.post_feedforward_residual_gate.gate": [hidden_size],
        }
    )
    if is_moe:
      mapping.update(
          {
              f"{pfx}.mlp.gate.weight": [num_local_experts, hidden_size],
              f"{pfx}.mlp.gate.e_score_correction_bias": [num_local_experts],
              f"{pfx}.mlp.pre_expert_proj.weight": [moe_hidden_size, hidden_size],
              f"{pfx}.mlp.pre_expert_norm.weight": [moe_hidden_size],
              f"{pfx}.mlp.experts.gate_up_proj": [num_local_experts, 2 * moe_intermediate_size, moe_hidden_size],
              f"{pfx}.mlp.experts.down_proj": [num_local_experts, moe_hidden_size, moe_intermediate_size],
              f"{pfx}.mlp.experts.post_expert_norm.weight": [moe_hidden_size],
              f"{pfx}.mlp.post_expert_proj.weight": [hidden_size, moe_hidden_size],
          }
      )
    else:
      mapping.update(
          {
              f"{pfx}.mlp.gate_proj.weight": [intermediate_size, hidden_size],
              f"{pfx}.mlp.up_proj.weight": [intermediate_size, hidden_size],
              f"{pfx}.mlp.down_proj.weight": [hidden_size, intermediate_size],
          }
      )
  return mapping


def FLINT_HF_WEIGHTS_TO_SHAPE(config):
  """Returns HuggingFace weight name -> expected tensor shape mapping for RecursiveSI/flint-v1.1."""
  hidden_size = config["hidden_size"]
  vocab_size = config["vocab_size"]
  num_layers = config["num_hidden_layers"]
  num_heads = config["num_attention_heads"]
  num_kv_heads = config["num_key_value_heads"]
  head_dim = config.get("head_dim", hidden_size // num_heads)
  intermediate_size = config["intermediate_size"]
  moe_intermediate_size = config["moe_intermediate_size"]
  shared_intermediate_size = config.get("shared_expert_intermediate_size", 2 * moe_intermediate_size)
  num_experts = config["num_experts"]
  mlp_only_layers = set(config.get("mlp_only_layers", [0, 1]))

  mapping = {
      "model.embed_tokens.weight": [vocab_size, hidden_size],
      "model.norm.weight": [hidden_size],
      "lm_head.weight": [vocab_size, hidden_size],
  }
  for layer_idx in range(num_layers):
    pfx = f"model.layers.{layer_idx}"
    mapping.update(
        {
            f"{pfx}.input_layernorm.weight": [hidden_size],
            f"{pfx}.post_attention_layernorm.weight": [hidden_size],
            f"{pfx}.self_attn.q_proj.weight": [num_heads * head_dim, hidden_size],
            f"{pfx}.self_attn.k_proj.weight": [num_kv_heads * head_dim, hidden_size],
            f"{pfx}.self_attn.v_proj.weight": [num_kv_heads * head_dim, hidden_size],
            f"{pfx}.self_attn.o_proj.weight": [hidden_size, num_heads * head_dim],
            f"{pfx}.self_attn.q_norm.weight": [head_dim],
            f"{pfx}.self_attn.k_norm.weight": [head_dim],
            f"{pfx}.self_attn.softmax_offset": [num_heads],
        }
    )
    if layer_idx in mlp_only_layers:
      mapping.update(
          {
              f"{pfx}.mlp.gate_proj.weight": [intermediate_size, hidden_size],
              f"{pfx}.mlp.up_proj.weight": [intermediate_size, hidden_size],
              f"{pfx}.mlp.down_proj.weight": [hidden_size, intermediate_size],
          }
      )
    else:
      mapping.update(
          {
              f"{pfx}.mlp.gate.weight": [num_experts, hidden_size],
              f"{pfx}.mlp.shared_expert.gate_proj.weight": [shared_intermediate_size, hidden_size],
              f"{pfx}.mlp.shared_expert.up_proj.weight": [shared_intermediate_size, hidden_size],
              f"{pfx}.mlp.shared_expert.down_proj.weight": [hidden_size, shared_intermediate_size],
          }
      )
      for exp_idx in range(num_experts):
        mapping[f"{pfx}.mlp.experts.{exp_idx}.gate_proj.weight"] = [moe_intermediate_size, hidden_size]
        mapping[f"{pfx}.mlp.experts.{exp_idx}.up_proj.weight"] = [moe_intermediate_size, hidden_size]
        mapping[f"{pfx}.mlp.experts.{exp_idx}.down_proj.weight"] = [hidden_size, moe_intermediate_size]
  return mapping


HF_SHAPE = {
    "gemma2-2b": GEMMA2_HF_WEIGHTS_TO_SHAPE,
    "gemma2-9b": GEMMA2_HF_WEIGHTS_TO_SHAPE,
    "gemma2-27b": GEMMA2_HF_WEIGHTS_TO_SHAPE,
    "gemma3-4b": GEMMA3_HF_WEIGHTS_TO_SHAPE,
    "gemma3-12b": GEMMA3_HF_WEIGHTS_TO_SHAPE,
    "gemma3-27b": GEMMA3_HF_WEIGHTS_TO_SHAPE,
    "gemma4-12b": GEMMA4_HF_WEIGHTS_TO_SHAPE,
    "gemma4-26b": GEMMA4_HF_WEIGHTS_TO_SHAPE,
    "gemma4-31b": GEMMA4_HF_WEIGHTS_TO_SHAPE,
    "gemma4-e2b": GEMMA4_SMALL_HF_WEIGHTS_TO_SHAPE,
    "gemma4-e4b": GEMMA4_SMALL_HF_WEIGHTS_TO_SHAPE,
    "qwen2.5-1.5b": QWEN_HF_WEIGHTS_TO_SHAPE,
    "qwen2.5-7b": QWEN_HF_WEIGHTS_TO_SHAPE,
    "qwen2.5-14b": QWEN_HF_WEIGHTS_TO_SHAPE,
    "qwen3-0.6b": QWEN_HF_WEIGHTS_TO_SHAPE,
    "qwen3-4b": QWEN_HF_WEIGHTS_TO_SHAPE,
    "qwen3-4b-thinking-2507": QWEN_HF_WEIGHTS_TO_SHAPE,
    "qwen3-8b": QWEN_HF_WEIGHTS_TO_SHAPE,
    "qwen3-14b": QWEN_HF_WEIGHTS_TO_SHAPE,
    "qwen3-32b": QWEN_HF_WEIGHTS_TO_SHAPE,
    "qwen3-vl-2b": QWEN3_VL_HF_WEIGHTS_TO_SHAPE,
    "qwen3-vl-4b": QWEN3_VL_HF_WEIGHTS_TO_SHAPE,
    "qwen3-vl-30b-a3b": QWEN3_VL_HF_WEIGHTS_TO_SHAPE,
    "llama3.1-8b": LLAMA31_HF_WEIGHTS_TO_SHAPE,
    "llama3.1-8b-Instruct": LLAMA31_HF_WEIGHTS_TO_SHAPE,
    "llama3.1-70b": LLAMA31_HF_WEIGHTS_TO_SHAPE,
    "llama3.1-405b": LLAMA31_HF_WEIGHTS_TO_SHAPE,
    "qwen3-30b-a3b": QWEN_HF_WEIGHTS_TO_SHAPE,
    "qwen3-30b-a3b-base": QWEN_HF_WEIGHTS_TO_SHAPE,
    "qwen3-235b-a22b": QWEN_HF_WEIGHTS_TO_SHAPE,
    "qwen3-480b-a35b": QWEN_HF_WEIGHTS_TO_SHAPE,
    "deepseek2-16b": DEEPSEEK_HF_WEIGHTS_TO_SHAPE,
    "deepseek3-671b": DEEPSEEK_HF_WEIGHTS_TO_SHAPE,
    "deepseek3.2-671b": DEEPSEEK_HF_WEIGHTS_TO_SHAPE,
    "deepseek4-284b": DEEPSEEKV4_HF_WEIGHTS_TO_SHAPE,
    "deepseek4-1600b": DEEPSEEKV4_HF_WEIGHTS_TO_SHAPE,
    "hy4-preview": HY4_HF_WEIGHTS_TO_SHAPE,
    "kimi-k3": KIMI_K3_HF_WEIGHTS_TO_SHAPE,
    "deepseek4.1-flash": DEEPSEEK_V41_HF_WEIGHTS_TO_SHAPE,
    "deepseek4.1-flash-mini": DEEPSEEK_V41_HF_WEIGHTS_TO_SHAPE,
    "glm5.1-744b": GLM5_1_HF_WEIGHTS_TO_SHAPE,
    "glm5.2-744b": GLM5_2_HF_WEIGHTS_TO_SHAPE,
    "gpt-oss-20b": GPT_OSS_HF_WEIGHTS_TO_SHAPE,
    "gpt-oss-120b": GPT_OSS_HF_WEIGHTS_TO_SHAPE,
    "mixtral-8x7b": MIXTRAL_HF_WEIGHTS_TO_SHAPE,
    "mixtral-8x22b": MIXTRAL_HF_WEIGHTS_TO_SHAPE,
    "qwen3.5-9b": QWEN3_5_HF_WEIGHTS_TO_SHAPE,
    "qwen3.5-35b-a3b": QWEN3_5_HF_WEIGHTS_TO_SHAPE,
    "qwen3.5-35b-a3b-fp8": QWEN3_5_HF_WEIGHTS_TO_SHAPE,
    "qwen3.5-35b-fp8": QWEN3_5_HF_WEIGHTS_TO_SHAPE,
    "qwen3.5-397b-a17b": QWEN3_5_HF_WEIGHTS_TO_SHAPE,
    "qwen3.5-397b-a17b-fp8": QWEN3_5_HF_WEIGHTS_TO_SHAPE,
    "qwen3.8-2.4t-a95b": QWEN3_8_HF_WEIGHTS_TO_SHAPE,
    "qwen3-next-80b-a3b": QWEN3_NEXT_HF_WEIGHTS_TO_SHAPE,
    "qwen3.8-flash-next": QWEN3_8_FLASH_NEXT_HF_WEIGHTS_TO_SHAPE,
    "qwen3.8-flash-next-mini": QWEN3_8_FLASH_NEXT_HF_WEIGHTS_TO_SHAPE,
    "qwen4-35b-a3b": QWEN3_8_FLASH_NEXT_HF_WEIGHTS_TO_SHAPE,
    "granite-3.0-1b-a400m": checkpoint_mappings_granitemoe.GRANITEMOE_HF_WEIGHTS_TO_SHAPE,
    "muse-spark-816b-a42b": MUSE_SPARK_HF_WEIGHTS_TO_SHAPE,
    "flint-40b": FLINT_HF_WEIGHTS_TO_SHAPE,
    "flint-v1.1": FLINT_HF_WEIGHTS_TO_SHAPE,
}
