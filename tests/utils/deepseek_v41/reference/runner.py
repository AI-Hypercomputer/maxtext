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

"""Clean-room plain-PyTorch checkpoint dequantizer and loader for DeepSeek-V4.1 reference tests."""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Any

from safetensors.torch import safe_open
import torch

from tests.utils.deepseek_v41.reference import multimodal
from tests.utils.deepseek_v41.reference import text as ref_text

_FP4_E2M1_TABLE = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def dequantize_into(out: torch.Tensor, raw: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
  """Dequantizes block-scaled FP8 (`32x32` or `1x32`) or packed FP4 (`int8`, `1x32`) into `out`."""
  if raw.dtype == torch.int8:
    u8 = raw.view(torch.uint8)
    lo = (u8 & 0x0F).to(torch.long)
    hi = ((u8 >> 4) & 0x0F).to(torch.long)
    codes = torch.stack([lo, hi], dim=-1).reshape(raw.shape[0], raw.shape[1] * 2)
    table = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=raw.device)
    vals = table[codes]
  else:
    vals = raw.float()

  sf = scale.float()
  if sf.shape[0] != vals.shape[0]:
    row_rep = vals.shape[0] // sf.shape[0]
    sf = sf.repeat_interleave(row_rep, dim=0)
  if sf.shape[1] != vals.shape[1]:
    col_rep = vals.shape[1] // sf.shape[1]
    sf = sf.repeat_interleave(col_rep, dim=1)
  out.copy_((vals * sf).to(out.dtype))
  return out


def _args_from_config_json(cfg: dict[str, Any], *, dtype: str, max_seq_len: int | None) -> ref_text.ModelArgs:
  """Maps a DeepSeek-V4.1 checkpoint `config.json` dict into `ref_text.ModelArgs`."""
  text_cfg = cfg.get("text_config", cfg)
  vision_cfg = cfg.get("vision_config") or {}
  valid_fields = {f.name for f in dataclasses.fields(ref_text.ModelArgs)}
  kwargs: dict[str, Any] = {}
  for k, v in text_cfg.items():
    if k in valid_fields:
      kwargs[k] = tuple(v) if isinstance(v, list) else v
  if vision_cfg:
    for src_k, dst_k in (
        ("n_layers", "vision_n_layers"),
        ("dim", "vision_dim"),
        ("n_heads", "vision_n_heads"),
        ("inter_dim", "vision_inter_dim"),
        ("patch_size", "vision_patch_size"),
        ("rope_theta", "vision_rope_theta"),
        ("downsample_ratio", "vision_downsample_ratio"),
        ("max_n_token", "vision_max_n_token"),
        ("min_pixels", "vision_min_pixels"),
        ("max_wh_ratio", "vision_max_wh_ratio"),
    ):
      if src_k in vision_cfg:
        kwargs[dst_k] = vision_cfg[src_k]
  kwargs["dtype"] = dtype
  kwargs["fp32_compute"] = dtype == "fp32"
  if max_seq_len is not None:
    kwargs["max_seq_len"] = max(int(max_seq_len), int(kwargs.get("max_seq_len", 0)))
  return ref_text.ModelArgs(**kwargs)


def _iter_safetensor_files(checkpoint_dir: str) -> list[str]:
  index_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
  if os.path.exists(index_path):
    with open(index_path, "r", encoding="utf-8") as f:
      weight_map = json.load(f)["weight_map"]
    return sorted({os.path.join(checkpoint_dir, fname) for fname in weight_map.values()})
  return sorted(
      os.path.join(checkpoint_dir, fname) for fname in os.listdir(checkpoint_dir) if fname.endswith(".safetensors")
  )


def load_reference_model(
    checkpoint_dir: str,
    *,
    dtype: str = "bf16",
    max_seq_len: int | None = None,
    tokenizer: Any = None,
) -> tuple[ref_text.Transformer, ref_text.ModelArgs]:
  """Loads a clean-room plain-PyTorch DeepSeek-V4.1 reference model from safetensors."""
  with open(os.path.join(checkpoint_dir, "config.json"), "r", encoding="utf-8") as f:
    cfg = json.load(f)
  args = _args_from_config_json(cfg, dtype=dtype, max_seq_len=max_seq_len)
  if args.vision_enabled:
    model: ref_text.Transformer = multimodal.build_multimodal_model(args, tokenizer=tokenizer)
  else:
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32 if dtype == "fp32" else torch.bfloat16)
    try:
      model = ref_text.Transformer(args, tokenizer=tokenizer).eval()
    finally:
      torch.set_default_dtype(prev)

  raw_tensors: dict[str, torch.Tensor] = {}
  for shard in _iter_safetensor_files(checkpoint_dir):
    with safe_open(shard, framework="pt", device="cpu") as f:
      for key in f.keys():
        raw_tensors[key] = f.get_tensor(key)

  state = model.state_dict()
  with torch.no_grad():
    for key, dst in state.items():
      if key not in raw_tensors:
        continue
      raw = raw_tensors[key]
      scale = raw_tensors.get(f"{key}_scale_inv")
      if scale is None and key.endswith(".weight"):
        scale = raw_tensors.get(f"{key[:-len('.weight')]}.scale")
      if scale is not None:
        deq = torch.empty(dst.shape, dtype=dst.dtype, device=dst.device)
        dequantize_into(deq, raw, scale)
        dst.copy_(deq)
      else:
        dst.copy_(raw.to(dst.dtype))
  return model.eval(), args
