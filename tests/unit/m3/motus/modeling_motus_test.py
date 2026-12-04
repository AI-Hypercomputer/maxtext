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

"""Unit and PyTorch numerical parity tests for Motus trimodal MoT in MaxText-M3."""

import math
import os
import types
import unittest

import pytest

pytest.importorskip("diffusers")  # MotusPipeline reuses WanPipeline (needs diffusers).

# pylint: disable=wrong-import-position
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.checkpoint_conversion.utils.param_mapping import DIFFUSERS_PARAM_MAPPING, MOTUS_HF_TO_MAXTEXT
from maxtext.checkpoint_conversion.utils.utils import validate_and_filter_param_map_keys
from maxtext.inference import sample
from maxtext.m3.configs import config as config_lib
from maxtext.m3.diffuser_pipelines import motus_pipeline
from maxtext.m3.models.motus import MotusMoTTransformer

try:
  import torch
  from torch import nn
  import torch.nn.functional as F
except ImportError:
  torch = None
  nn = None
  F = None
# pylint: enable=wrong-import-position

_MOTUS_YML = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "..",
    "..",
    "src",
    "maxtext",
    "m3",
    "models",
    "motus",
    "configs",
    "motus-8b.yml",
)

# Tiny 2-layer trimodal config for fast CPU unit & PyTorch parity tests.
_TINY_MOTUS_CONFIG = {
    "patch_size": (1, 2, 2),
    "in_channels": 4,
    "out_channels": 4,
    "wan_dim": 24,
    "wan_ffn_dim": 48,
    "wan_num_heads": 2,
    "num_layers": 2,
    "freq_dim": 16,
    "text_dim": 16,
    "qk_norm": True,
    "cross_attn_norm": True,
    "wan_eps": 1e-6,
    "action_expert_dim": 16,
    "action_expert_ffn_dim": 32,
    "state_dim": 6,
    "action_dim": 6,
    "action_chunk_size": 4,
    "num_registers": 2,
    "action_eps": 1e-6,
    "training_mode": "finetune",
    "und_expert_dim": 12,
    "und_expert_ffn_dim": 24,
    "vlm_input_dim": 16,
    "vlm_projector_type": "mlp3x_silu",
    "und_eps": 1e-5,
}


# ==============================================================================
# Standalone PyTorch Reference Mirroring motus-robotics/Motus Line-by-Line
# ==============================================================================


if torch is not None:

  def _pt_sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    pos = position.to(torch.float64)
    sinusoid = torch.outer(pos, torch.pow(10000.0, -torch.arange(half, dtype=torch.float64) / half))
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1).float()

  def _pt_1d_sincos_pos_embed(embed_dim: int, seq_len: int) -> torch.Tensor:
    omega = np.arange(embed_dim // 2, dtype=np.float64) / (embed_dim / 2.0)
    omega = 1.0 / (10000.0**omega)
    out = np.einsum("m,d->md", np.arange(seq_len, dtype=np.float64), omega)
    emb = np.concatenate([np.sin(out), np.cos(out)], axis=1)
    return torch.from_numpy(emb).float().unsqueeze(0)

  def _pt_rope_params(max_seq_len: int, dim: int, theta: float = 10000.0) -> torch.Tensor:
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta, torch.arange(0, dim, 2, dtype=torch.float64) / dim),
    )
    return torch.polar(torch.ones_like(freqs), freqs)

  def _pt_rope_apply(x: torch.Tensor, grid_sizes: tuple, freqs: torch.Tensor) -> torch.Tensor:
    b, t, n, cc = x.shape
    c = cc // 2
    c_f = c - 2 * (c // 3)
    c_h = c // 3
    c_w = c // 3
    fpart, hpart, wpart = freqs.split([c_f, c_h, c_w], dim=1)
    f_len, h_len, w_len = grid_sizes
    freq_grid = torch.cat(
        [
            fpart[:f_len].view(f_len, 1, 1, -1).expand(f_len, h_len, w_len, -1),
            hpart[:h_len].view(1, h_len, 1, -1).expand(f_len, h_len, w_len, -1),
            wpart[:w_len].view(1, 1, w_len, -1).expand(f_len, h_len, w_len, -1),
        ],
        dim=-1,
    ).reshape(f_len * h_len * w_len, 1, -1)
    x_c = torch.view_as_complex(x.to(torch.float64).reshape(b, t, n, -1, 2)).contiguous()
    y_c = x_c * freq_grid.unsqueeze(0)
    return torch.view_as_real(y_c).reshape(b, t, n, -1).float()

  class _PtWanRMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-6):
      super().__init__()
      self.eps = eps
      self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      x32 = x.float()
      return (x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)).type_as(x) * self.weight

  class _PtWanLayerNorm(nn.LayerNorm):

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = False):
      super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pylint: disable=arguments-renamed
      return super().forward(x.float()).type_as(x)

  def _pt_build_mlp(depth: int, in_features: int, out_features: int) -> nn.Sequential:
    mods = [nn.Linear(in_features, out_features)]
    for _ in range(1, depth):
      mods.append(nn.SiLU())
      mods.append(nn.Linear(out_features, out_features))
    return nn.Sequential(*mods)

  class _PtWanSelfAttention(nn.Module):

    def __init__(self, dim: int, num_heads: int, eps: float):
      super().__init__()
      self.num_heads = num_heads
      self.head_dim = dim // num_heads
      self.q = nn.Linear(dim, dim)
      self.k = nn.Linear(dim, dim)
      self.v = nn.Linear(dim, dim)
      self.o = nn.Linear(dim, dim)
      self.norm_q = _PtWanRMSNorm(dim, eps=eps)
      self.norm_k = _PtWanRMSNorm(dim, eps=eps)

  class _PtWanBlock(nn.Module):

    def __init__(self, dim: int, ffn_dim: int, num_heads: int, eps: float):
      super().__init__()
      self.norm1 = _PtWanLayerNorm(dim, eps=eps)
      self.self_attn = _PtWanSelfAttention(dim, num_heads, eps=eps)
      self.norm3 = _PtWanLayerNorm(dim, eps=eps, elementwise_affine=True)
      self.cross_attn = _PtWanSelfAttention(dim, num_heads, eps=eps)
      self.norm2 = _PtWanLayerNorm(dim, eps=eps)
      self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
      self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

  class _PtWanHead(nn.Module):

    def __init__(self, dim: int, out_dim: int, patch_size: tuple, eps: float):
      super().__init__()
      self.norm = _PtWanLayerNorm(dim, eps=eps)
      self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
      self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

  class _PtWanModel(nn.Module):

    def __init__(self, cfg: dict):
      super().__init__()
      dim = cfg["wan_dim"]
      self.dim = dim
      self.num_heads = cfg["wan_num_heads"]
      self.head_dim = dim // self.num_heads
      self.patch_size = tuple(cfg["patch_size"])
      self.out_dim = cfg["out_channels"]
      self.freq_dim = cfg["freq_dim"]
      self.patch_embedding = nn.Conv3d(cfg["in_channels"], dim, kernel_size=self.patch_size, stride=self.patch_size)
      self.text_embedding = nn.Sequential(
          nn.Linear(cfg["text_dim"], dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim)
      )
      self.time_embedding = nn.Sequential(nn.Linear(cfg["freq_dim"], dim), nn.SiLU(), nn.Linear(dim, dim))
      self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
      self.blocks = nn.ModuleList(
          [_PtWanBlock(dim, cfg["wan_ffn_dim"], cfg["wan_num_heads"], cfg["wan_eps"]) for _ in range(cfg["num_layers"])]
      )
      self.head = _PtWanHead(dim, cfg["out_channels"], self.patch_size, cfg["wan_eps"])
      d = self.head_dim
      self.freqs = torch.cat(
          [
              _pt_rope_params(128, d - 4 * (d // 6)),
              _pt_rope_params(128, 2 * (d // 6)),
              _pt_rope_params(128, 2 * (d // 6)),
          ],
          dim=1,
      )

  class _PtActionBlock(nn.Module):

    def __init__(self, cfg: dict):
      super().__init__()
      dim = cfg["action_expert_dim"]
      wan_dim = cfg["wan_dim"]
      n = cfg["wan_num_heads"]
      d = wan_dim // n
      self.norm1 = _PtWanLayerNorm(dim, eps=cfg["action_eps"])
      self.norm2 = _PtWanLayerNorm(dim, eps=cfg["action_eps"])
      self.wan_action_qkv = nn.Parameter(torch.randn(3, n, dim, d) / (dim * d) ** 0.5)
      self.wan_action_o = nn.Linear(wan_dim, dim, bias=False)
      self.wan_action_norm_q = _PtWanRMSNorm(wan_dim, eps=cfg["action_eps"])
      self.wan_action_norm_k = _PtWanRMSNorm(wan_dim, eps=cfg["action_eps"])
      self.ffn = nn.Sequential(
          nn.Linear(dim, cfg["action_expert_ffn_dim"]),
          nn.GELU(approximate="tanh"),
          nn.Linear(cfg["action_expert_ffn_dim"], dim),
      )
      self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

  class _PtActionExpert(nn.Module):

    def __init__(self, cfg: dict):
      super().__init__()
      dim = cfg["action_expert_dim"]
      self.training_mode = cfg["training_mode"]
      self.num_registers = cfg["num_registers"]
      self.freq_dim = cfg["freq_dim"]
      self.dim = dim
      chunk_for_exp = cfg["action_chunk_size"] if self.training_mode == "pretrain" else cfg["action_chunk_size"] + 1
      self.input_encoder = nn.Module()
      if self.training_mode != "pretrain":
        self.input_encoder.state_encoder = _pt_build_mlp(3, cfg["state_dim"], dim)
        max_len = chunk_for_exp + 1 + cfg["num_registers"]
      else:
        max_len = chunk_for_exp + cfg["num_registers"]
      self.input_encoder.action_encoder = _pt_build_mlp(3, cfg["action_dim"], dim)
      self.input_encoder.register_buffer("pos_embedding", _pt_1d_sincos_pos_embed(dim, max_len))
      self.time_embedding = nn.Sequential(nn.Linear(cfg["freq_dim"], dim), nn.SiLU(), nn.Linear(dim, dim))
      self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
      self.blocks = nn.ModuleList([_PtActionBlock(cfg) for _ in range(cfg["num_layers"])])
      if cfg["num_registers"] > 0:
        self.registers = nn.Parameter(torch.randn(1, cfg["num_registers"], dim) * 0.02)
      else:
        self.registers = None
      self.decoder = nn.Module()
      self.decoder.norm = _PtWanLayerNorm(dim, eps=cfg["action_eps"])
      self.decoder.action_head = _pt_build_mlp(1, dim, cfg["action_dim"])
      self.decoder.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

  class _PtUndBlock(nn.Module):

    def __init__(self, cfg: dict):
      super().__init__()
      dim = cfg["und_expert_dim"]
      wan_dim = cfg["wan_dim"]
      n = cfg["wan_num_heads"]
      d = wan_dim // n
      self.norm1 = _PtWanLayerNorm(dim, eps=cfg["und_eps"])
      self.norm2 = _PtWanLayerNorm(dim, eps=cfg["und_eps"])
      self.wan_und_qkv = nn.Parameter(torch.randn(3, n, dim, d) / (dim * d) ** 0.5)
      self.wan_und_o = nn.Linear(wan_dim, dim, bias=False)
      self.wan_und_norm_q = _PtWanRMSNorm(wan_dim, eps=cfg["und_eps"])
      self.wan_und_norm_k = _PtWanRMSNorm(wan_dim, eps=cfg["und_eps"])
      self.ffn = nn.Sequential(
          nn.Linear(dim, cfg["und_expert_ffn_dim"]),
          nn.GELU(approximate="tanh"),
          nn.Linear(cfg["und_expert_ffn_dim"], dim),
      )

  class _PtUndExpert(nn.Module):

    def __init__(self, cfg: dict):
      super().__init__()
      self.vlm_adapter = _pt_build_mlp(3, cfg["vlm_input_dim"], cfg["und_expert_dim"])
      self.blocks = nn.ModuleList([_PtUndBlock(cfg) for _ in range(cfg["num_layers"])])

  class _PtMotusReference(nn.Module):
    """PyTorch reference matching motus-robotics/Motus state_dict keys and forward math."""

    def __init__(self, cfg: dict):
      super().__init__()
      self.cfg = cfg
      self.video_model = nn.Module()
      self.video_model.wan_model = _PtWanModel(cfg)
      self.action_expert = _PtActionExpert(cfg)
      self.und_expert = _PtUndExpert(cfg)

    def forward(self, video_latent, t_video, action_latent, t_action, state_tokens, t5_context, und_features):
      wan = self.video_model.wan_model
      act = self.action_expert
      und = self.und_expert

      patched = wan.patch_embedding(video_latent)
      grid_sizes = tuple(patched.shape[2:])
      video_tokens = patched.flatten(2).transpose(1, 2)
      b, l_v, c_v = video_tokens.shape
      n, d = wan.num_heads, wan.head_dim

      # Time embeddings
      t_v_exp = t_video.unsqueeze(1).expand(b, l_v).flatten()
      v_emb = wan.time_embedding(_pt_sinusoidal_embedding_1d(wan.freq_dim, t_v_exp).unflatten(0, (b, l_v)))
      v_adaln = wan.time_projection(v_emb).unflatten(2, (6, c_v))

      processed_t5 = wan.text_embedding(t5_context)

      # Action tokens
      regs = act.registers.expand(b, -1, -1) if act.registers is not None else None
      if act.training_mode == "pretrain":
        a_tok = act.input_encoder.action_encoder(action_latent)
      else:
        a_tok = torch.cat(
            [act.input_encoder.state_encoder(state_tokens), act.input_encoder.action_encoder(action_latent)], dim=1
        )
      if regs is not None:
        a_tok = torch.cat([a_tok, regs], dim=1)
      a_tok = a_tok + act.input_encoder.pos_embedding[:, : a_tok.shape[1], :]
      l_a = a_tok.shape[1]

      t_a_exp = t_action.unsqueeze(1).expand(b, l_a).flatten()
      a_emb = act.time_embedding(_pt_sinusoidal_embedding_1d(act.freq_dim, t_a_exp).unflatten(0, (b, l_a)))
      a_adaln = act.time_projection(a_emb).unflatten(2, (6, act.dim))

      # Understanding tokens
      u_tok = und.vlm_adapter(und_features)
      l_u = u_tok.shape[1]

      for i in range(self.cfg["num_layers"]):
        wb, ab, ub = wan.blocks[i], act.blocks[i], und.blocks[i]
        v_mod = (wb.modulation.unsqueeze(0) + v_adaln).chunk(6, dim=2)
        a_mod = (ab.modulation.unsqueeze(0) + a_adaln).chunk(6, dim=2)

        nv = wb.norm1(video_tokens).float() * (1 + v_mod[1].squeeze(2)) + v_mod[0].squeeze(2)
        na = ab.norm1(a_tok).float() * (1 + a_mod[1].squeeze(2)) + a_mod[0].squeeze(2)
        nu = ub.norm1(u_tok)

        q_v = _pt_rope_apply(wb.self_attn.norm_q(wb.self_attn.q(nv)).view(b, l_v, n, d), grid_sizes, wan.freqs)
        k_v = _pt_rope_apply(wb.self_attn.norm_k(wb.self_attn.k(nv)).view(b, l_v, n, d), grid_sizes, wan.freqs)
        v_v = wb.self_attn.v(nv).view(b, l_v, n, d)

        a_qkv = torch.einsum("btd,knde->kbtne", na, ab.wan_action_qkv)
        q_a = ab.wan_action_norm_q(a_qkv[0].flatten(-2)).view(b, l_a, n, d)
        k_a = ab.wan_action_norm_k(a_qkv[1].flatten(-2)).view(b, l_a, n, d)
        v_a = a_qkv[2].view(b, l_a, n, d)

        u_qkv = torch.einsum("btd,knde->kbtne", nu, ub.wan_und_qkv)
        q_u = ub.wan_und_norm_q(u_qkv[0].flatten(-2)).view(b, l_u, n, d)
        k_u = ub.wan_und_norm_k(u_qkv[1].flatten(-2)).view(b, l_u, n, d)
        v_u = u_qkv[2].view(b, l_u, n, d)

        q_cat = torch.cat([q_v, q_a, q_u], dim=1).transpose(1, 2)
        k_cat = torch.cat([k_v, k_a, k_u], dim=1).transpose(1, 2)
        v_cat = torch.cat([v_v, v_a, v_u], dim=1).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q_cat, k_cat, v_cat).transpose(1, 2)

        v_out = wb.self_attn.o(attn[:, :l_v].flatten(2))
        a_out = ab.wan_action_o(attn[:, l_v : l_v + l_a].flatten(2))
        u_out = ub.wan_und_o(attn[:, l_v + l_a :].flatten(2))
        video_tokens = video_tokens + v_out * v_mod[2].squeeze(2)
        a_tok = a_tok + a_out * a_mod[2].squeeze(2)
        u_tok = u_tok + u_out

        # Cross-attention
        cq = wb.cross_attn.norm_q(wb.cross_attn.q(wb.norm3(video_tokens))).view(b, l_v, n, d).transpose(1, 2)
        ck = wb.cross_attn.norm_k(wb.cross_attn.k(processed_t5)).view(b, processed_t5.shape[1], n, d).transpose(1, 2)
        cv = wb.cross_attn.v(processed_t5).view(b, processed_t5.shape[1], n, d).transpose(1, 2)
        cout = F.scaled_dot_product_attention(cq, ck, cv).transpose(1, 2).flatten(2)
        video_tokens = video_tokens + wb.cross_attn.o(cout)

        # FFNs
        video_tokens = video_tokens + wb.ffn(
            wb.norm2(video_tokens).float() * (1 + v_mod[4].squeeze(2)) + v_mod[3].squeeze(2)
        ) * v_mod[5].squeeze(2)
        a_tok = a_tok + ab.ffn(ab.norm2(a_tok).float() * (1 + a_mod[4].squeeze(2)) + a_mod[3].squeeze(2)) * a_mod[
            5
        ].squeeze(2)
        u_tok = u_tok + ub.ffn(ub.norm2(u_tok))

      # Heads
      he0, he1 = (wan.head.modulation.unsqueeze(0) + v_emb.unsqueeze(2)).chunk(2, dim=2)
      v_head = wan.head.head(wan.head.norm(video_tokens) * (1 + he1.squeeze(2)) + he0.squeeze(2))
      f_p, h_p, w_p = grid_sizes
      p_t, p_h, p_w = wan.patch_size
      v_vel = v_head.view(b, f_p, h_p, w_p, p_t, p_h, p_w, wan.out_dim)
      v_vel = torch.einsum("bfhwpqrc->bcfphqwr", v_vel).reshape(b, wan.out_dim, f_p * p_t, h_p * p_h, w_p * p_w)

      ae0, ae1 = (act.decoder.modulation.unsqueeze(0) + a_emb.unsqueeze(2)).chunk(2, dim=2)
      a_full = act.decoder.action_head(act.decoder.norm(a_tok) * (1 + ae1.squeeze(2)) + ae0.squeeze(2))
      start = 0 if act.training_mode == "pretrain" else 1
      end = a_full.shape[1] - act.num_registers
      a_vel = a_full[:, start:end, :]
      return v_vel, a_vel


def _convert_pt_state_dict_to_nnx(pt_state_dict: dict, nnx_model: MotusMoTTransformer, cfg: dict):
  """Converts a PyTorch Motus state_dict into `nnx_model` via `MOTUS_HF_TO_MAXTEXT`."""
  _, state, _ = nnx.split(nnx_model, nnx.Param, ...)
  flat_target = {"-".join(str(k) for k in path): v[...].shape for path, v in nnx.to_flat_state(state)}
  raw_map = MOTUS_HF_TO_MAXTEXT.param_mapping("transformer", cfg, scan_layers=False)
  raw_hooks = MOTUS_HF_TO_MAXTEXT.hook_fns("transformer", cfg, scan_layers=False)
  valid_keys = validate_and_filter_param_map_keys(raw_map, flat_target.keys())

  converted_flat = {}
  for mt_key in valid_keys:
    hf_key = raw_map[mt_key]
    arr = pt_state_dict[hf_key].detach().cpu().numpy().astype(np.float32)
    hook = raw_hooks.get(mt_key)
    if hook is not None:
      arr = hook(arr, flat_target[mt_key])
    assert arr.shape == flat_target[mt_key], f"Shape mismatch for {mt_key}: {arr.shape} vs {flat_target[mt_key]}"
    converted_flat[tuple(int(p) if p.isdigit() else p for p in mt_key.split("-"))] = jnp.asarray(arr)

  flat_state = dict(nnx.to_flat_state(state))
  for path, val in converted_flat.items():
    flat_state[path][...] = val
  nnx.update(nnx_model, nnx.from_flat_state(flat_state))


# ==============================================================================
# Tests
# ==============================================================================


class MotusParityAndMappingTest(unittest.TestCase):

  def test_registry_and_param_dtypes(self):
    self.assertIs(DIFFUSERS_PARAM_MAPPING["motus"], MOTUS_HF_TO_MAXTEXT)
    self.assertEqual(
        MOTUS_HF_TO_MAXTEXT.param_dtype("transformer", "wan_model-time_embedding_0-kernel", jnp.bfloat16),
        np.dtype(np.float32),
    )
    self.assertEqual(
        MOTUS_HF_TO_MAXTEXT.param_dtype("transformer", "action_expert-blocks-0-modulation", jnp.bfloat16),
        np.dtype(np.float32),
    )
    self.assertEqual(
        MOTUS_HF_TO_MAXTEXT.param_dtype("transformer", "wan_model-blocks-0-ffn_0-kernel", jnp.bfloat16),
        np.dtype(jnp.bfloat16),
    )
    self.assertIsNone(MOTUS_HF_TO_MAXTEXT.param_dtype("vae", "decoder-conv_out-kernel", jnp.bfloat16))
    with self.assertRaises(ValueError):
      MOTUS_HF_TO_MAXTEXT.param_mapping("transformer", _TINY_MOTUS_CONFIG, scan_layers=True)

  def test_vae_mapping_delegation(self):
    vae_cfg = {
        "is_residual": True,
        "dim_mult": [1, 2, 4, 4],
        "num_res_blocks": 2,
        "temperal_downsample": [False, True, True],
    }
    mapping = MOTUS_HF_TO_MAXTEXT.param_mapping("vae", vae_cfg, scan_layers=False)
    self.assertIn("quant_conv-conv-kernel", mapping)

  @unittest.skipIf(torch is None, "PyTorch not installed")
  def test_torch_parity_trimodal_finetune(self):
    torch.manual_seed(42)
    cfg = dict(_TINY_MOTUS_CONFIG, training_mode="finetune", num_registers=2)
    pt_model = _PtMotusReference(cfg).eval()
    nnx_model = MotusMoTTransformer(**cfg, dtype=jnp.float32, weights_dtype=jnp.float32, rngs=nnx.Rngs(0))
    _convert_pt_state_dict_to_nnx(pt_model.state_dict(), nnx_model, cfg)

    rng = np.random.default_rng(7)
    b = 2
    video_latent = rng.standard_normal((b, cfg["in_channels"], 2, 4, 4)).astype(np.float32)
    t_video = np.array([250.0, 750.0], dtype=np.float32)
    action_latent = rng.standard_normal((b, cfg["action_chunk_size"], cfg["action_dim"])).astype(np.float32)
    t_action = np.array([100.0, 900.0], dtype=np.float32)  # distinct UniDiffuser dual timesteps
    state_tokens = rng.standard_normal((b, 1, cfg["state_dim"])).astype(np.float32)
    t5_context = rng.standard_normal((b, 5, cfg["text_dim"])).astype(np.float32)
    und_features = rng.standard_normal((b, 3, cfg["vlm_input_dim"])).astype(np.float32)

    with torch.no_grad():
      pt_v, pt_a = pt_model(
          torch.from_numpy(video_latent),
          torch.from_numpy(t_video),
          torch.from_numpy(action_latent),
          torch.from_numpy(t_action),
          torch.from_numpy(state_tokens),
          torch.from_numpy(t5_context),
          torch.from_numpy(und_features),
      )

    with jax.default_matmul_precision("float32"):
      jax_v, jax_a = nnx_model(
          video_latent=jnp.asarray(video_latent),
          video_timestep=jnp.asarray(t_video),
          action_latent=jnp.asarray(action_latent),
          action_timestep=jnp.asarray(t_action),
          state_tokens=jnp.asarray(state_tokens),
          t5_context=jnp.asarray(t5_context),
          und_features=jnp.asarray(und_features),
      )

    np.testing.assert_allclose(np.asarray(jax_v), pt_v.numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(jax_a), pt_a.numpy(), atol=1e-4, rtol=1e-4)

  @unittest.skipIf(torch is None, "PyTorch not installed")
  def test_torch_parity_pretrain_no_registers(self):
    torch.manual_seed(99)
    cfg = dict(_TINY_MOTUS_CONFIG, training_mode="pretrain", num_registers=0)
    pt_model = _PtMotusReference(cfg).eval()
    nnx_model = MotusMoTTransformer(**cfg, dtype=jnp.float32, weights_dtype=jnp.float32, rngs=nnx.Rngs(0))
    _convert_pt_state_dict_to_nnx(pt_model.state_dict(), nnx_model, cfg)

    rng = np.random.default_rng(13)
    b = 1
    video_latent = rng.standard_normal((b, cfg["in_channels"], 2, 4, 4)).astype(np.float32)
    t_video = np.array([500.0], dtype=np.float32)
    action_latent = rng.standard_normal((b, cfg["action_chunk_size"], cfg["action_dim"])).astype(np.float32)
    t_action = np.array([300.0], dtype=np.float32)
    t5_context = rng.standard_normal((b, 4, cfg["text_dim"])).astype(np.float32)
    und_features = rng.standard_normal((b, 2, cfg["vlm_input_dim"])).astype(np.float32)

    with torch.no_grad():
      pt_v, pt_a = pt_model(
          torch.from_numpy(video_latent),
          torch.from_numpy(t_video),
          torch.from_numpy(action_latent),
          torch.from_numpy(t_action),
          None,
          torch.from_numpy(t5_context),
          torch.from_numpy(und_features),
      )

    with jax.default_matmul_precision("float32"):
      jax_v, jax_a = nnx_model(
          video_latent=jnp.asarray(video_latent),
          video_timestep=jnp.asarray(t_video),
          action_latent=jnp.asarray(action_latent),
          action_timestep=jnp.asarray(t_action),
          state_tokens=None,
          t5_context=jnp.asarray(t5_context),
          und_features=jnp.asarray(und_features),
      )

    np.testing.assert_allclose(np.asarray(jax_v), pt_v.numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(jax_a), pt_a.numpy(), atol=1e-4, rtol=1e-4)


class MotusConfigAndPipelineTest(unittest.TestCase):

  def test_yaml_config_loads(self):
    cfg = config_lib.initialize(["x", _MOTUS_YML], unittest=True)
    self.assertEqual(cfg.pipeline.model_name, "motus")
    self.assertEqual(cfg.pipeline.pipeline_class, "maxtext.m3.diffuser_pipelines.motus_pipeline.MotusPipeline")
    self.assertEqual(list(cfg.pipeline.supported_types), ["JOINT", "WORLD_MODEL", "VLA"])
    self.assertEqual(len(cfg.autoencoder.latents_mean), 48)
    self.assertEqual(len(cfg.autoencoder.latents_std), 48)

  def test_sample_get_pipeline_class(self):
    motus_cls = "maxtext.m3.diffuser_pipelines.motus_pipeline.MotusPipeline"

    class _Cfg:

      def __init__(self, model_type, supported_types=("JOINT", "WORLD_MODEL", "VLA")):
        self.model_name = "motus"
        self.pipeline_class = motus_cls
        self.model_type = model_type
        self.supported_types = list(supported_types)

    for mode in ("JOINT", "WORLD_MODEL", "VLA"):
      self.assertIs(sample.get_pipeline_class(_Cfg(mode)), motus_pipeline.MotusPipeline)
    with self.assertRaises(NotImplementedError):
      sample.get_pipeline_class(_Cfg("T2V"))

  def test_align_video_size(self):
    pipe = object.__new__(motus_pipeline.MotusPipeline)
    pipe.vae_scale_factor_spatial = 16
    pipe.transformer = types.SimpleNamespace(patch_size=(1, 2, 2))
    self.assertEqual(pipe._align_video_size(384, 320), (384, 320))  # pylint: disable=protected-access
    self.assertEqual(pipe._align_video_size(720, 1280), (704, 1280))  # pylint: disable=protected-access

  def test_dual_timestep_schedules(self):
    tv, dtv, ta, dta = motus_pipeline.build_dual_timestep_schedule(4, mode="JOINT")
    np.testing.assert_allclose(tv, [1000.0, 750.0, 500.0, 250.0])
    np.testing.assert_allclose(ta, [1000.0, 750.0, 500.0, 250.0])
    np.testing.assert_allclose(dtv, [-0.25] * 4)
    np.testing.assert_allclose(dta, [-0.25] * 4)

    tv_w, dtv_w, ta_w, dta_w = motus_pipeline.build_dual_timestep_schedule(4, mode="WORLD_MODEL")
    np.testing.assert_allclose(tv_w, [1000.0, 750.0, 500.0, 250.0])
    np.testing.assert_allclose(dtv_w, [-0.25] * 4)
    np.testing.assert_allclose(ta_w, [0.0] * 4)
    np.testing.assert_allclose(dta_w, [0.0] * 4)

    tv_v, dtv_v, ta_v, dta_v = motus_pipeline.build_dual_timestep_schedule(4, mode="VLA")
    np.testing.assert_allclose(tv_v, [0.0] * 4)
    np.testing.assert_allclose(dtv_v, [0.0] * 4)
    np.testing.assert_allclose(ta_v, [1000.0, 750.0, 500.0, 250.0])
    np.testing.assert_allclose(dta_v, [-0.25] * 4)

    with self.assertRaises(ValueError):
      motus_pipeline.build_dual_timestep_schedule(4, mode="UNKNOWN")

  def test_pipeline_denoise_modes(self):
    cfg = dict(_TINY_MOTUS_CONFIG)
    model = MotusMoTTransformer(**cfg, dtype=jnp.float32, weights_dtype=jnp.float32, rngs=nnx.Rngs(0))
    pipe = object.__new__(motus_pipeline.MotusPipeline)
    pipe.transformer = model
    pipe.config = types.SimpleNamespace(
        pipeline=types.SimpleNamespace(model_type="JOINT"),
        trainer=types.SimpleNamespace(
            enable_profiler=False,
            skip_first_n_steps_for_profiler=1,
            profiler_steps=1,
        ),
    )

    v_init = jnp.ones((1, cfg["in_channels"], 2, 4, 4), dtype=jnp.float32)
    cond_frame = jnp.full((1, cfg["in_channels"], 1, 4, 4), 2.5, dtype=jnp.float32)
    a_init = jnp.ones((1, cfg["action_chunk_size"], cfg["action_dim"]), dtype=jnp.float32)
    state = jnp.zeros((1, 1, cfg["state_dim"]), dtype=jnp.float32)
    t5 = jnp.zeros((1, 4, cfg["text_dim"]), dtype=jnp.float32)
    und = jnp.zeros((1, 2, cfg["vlm_input_dim"]), dtype=jnp.float32)

    # JOINT: both video (frames >= 1) and action update; frame 0 stays teacher-forced.
    v_j, a_j = pipe.denoise(
        v_init,
        a_init,
        state_tokens=state,
        condition_frame_latent=cond_frame,
        t5_context=t5,
        und_features=und,
        num_inference_steps=2,
        mode="JOINT",
    )
    np.testing.assert_allclose(np.asarray(v_j[:, :, 0:1]), np.asarray(cond_frame))
    self.assertFalse(np.allclose(np.asarray(v_j[:, :, 1:]), np.asarray(v_init[:, :, 1:])))
    self.assertFalse(np.allclose(np.asarray(a_j), np.asarray(a_init)))

    # WORLD_MODEL: video updates, action stays fixed.
    v_w, a_w = pipe.denoise(
        v_init,
        a_init,
        state_tokens=state,
        condition_frame_latent=cond_frame,
        t5_context=t5,
        und_features=und,
        num_inference_steps=2,
        mode="WORLD_MODEL",
    )
    np.testing.assert_allclose(np.asarray(a_w), np.asarray(a_init))
    self.assertFalse(np.allclose(np.asarray(v_w[:, :, 1:]), np.asarray(v_init[:, :, 1:])))

    # VLA: action updates, video stays fixed.
    v_v, a_v = pipe.denoise(
        v_init,
        a_init,
        state_tokens=state,
        condition_frame_latent=cond_frame,
        t5_context=t5,
        und_features=und,
        num_inference_steps=2,
        mode="VLA",
    )
    np.testing.assert_allclose(np.asarray(v_v[:, :, 1:]), np.asarray(v_init[:, :, 1:]))
    self.assertFalse(np.allclose(np.asarray(a_v), np.asarray(a_init)))


if __name__ == "__main__":
  unittest.main()
