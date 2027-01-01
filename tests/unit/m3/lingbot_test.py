# Copyright 2023–2027 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Hermetic CPU fp32 parity, M3 conformance, and 4-device sharding tests for LingBot-World.

The embedded PyTorch reference (`_RefWanModelFast`, camera Plucker conditioning, and
`_RefFlowUniPCMultistepScheduler`) re-implements the forward math of Apache-2.0
`robbyant/lingbot-world` so every LingBot-specific layer can be verified hermetically in CI
without external checkpoints; real-weights TPU parity is validated separately against upstream
checkpoints. Shared Wan components (`AutoencoderKLWan`, `UMT5EncoderModel`) are tested in
`tests/unit/m3/wan/` and used directly here for end-to-end pipeline I/O.
"""

import dataclasses
import math
import os
import tempfile
from typing import Any, Sequence

import pytest

pytest.importorskip("diffusers")  # The Wan VAE and the pipelines need diffusers.
pytest.importorskip("torch")  # The parity references are PyTorch implementations.
pytest.importorskip("scipy")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

# PyTorch-reference parity suite runs on scheduled CI (and PRs touching it via `newly_added`);
# PR-time CI coverage lives in `tests/unit/m3/lingbot_smoke_test.py`.
pytestmark = pytest.mark.scheduled_only

# pylint: disable=wrong-import-position
from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.traverse_util import flatten_dict
from flax.traverse_util import unflatten_dict
import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation
from scipy.spatial.transform import Slerp
import tokenizers
import torch
from torch import nn
import torch.nn.functional as F
import transformers

from maxtext.checkpoint_conversion.utils import param_mapping
from maxtext.m3.configs import diffusers_config
from maxtext.m3.diffuser_pipelines import lingbot_pipeline
from maxtext.m3.diffuser_pipelines import wan_pipeline
from maxtext.m3.models.diffuser_schedulers.scheduling_flow_match_lingbot import FlowMatchLingBotScheduler
from maxtext.m3.models.lingbot import camera_lingbot
from maxtext.m3.models.lingbot import transformer_lingbot
from maxtext.m3.models.wan.autoencoder_kl_wan import AutoencoderKLWan
from maxtext.m3.models.wan.autoencoder_kl_wan import AutoencoderKLWanCache
from maxtext.m3.models.wan.text_encoder_wan import UMT5EncoderModel
from maxtext.m3.models.wan.utils_wan import WanSharding

# pylint: enable=wrong-import-position


# -----------------------------------------------------------------------------
# Numerical Comparison & Randomization Helpers (Zero-Weight Illusion Prevention)
# -----------------------------------------------------------------------------


def _max_abs_diff(actual: Any, expected: Any) -> float:
  a = np.asarray(actual, dtype=np.float64)
  b = np.asarray(expected, dtype=np.float64)
  if a.shape != b.shape:
    raise AssertionError(f"Shape mismatch: actual {a.shape} vs expected {b.shape}")
  return float(np.max(np.abs(a - b))) if a.size > 0 else 0.0


def _cosine_similarity(actual: Any, expected: Any) -> float:
  a = np.asarray(actual, dtype=np.float64).reshape(-1)
  b = np.asarray(expected, dtype=np.float64).reshape(-1)
  denom = np.linalg.norm(a) * np.linalg.norm(b)
  if denom == 0.0:
    raise AssertionError("Zero-norm tensor encountered in cosine similarity check.")
  return float(np.dot(a, b) / denom)


def _randomize_all_torch_params(module: nn.Module, seed: int = 0) -> None:
  """Initializes ALL parameters (including zero-init camera/FiLM/head layers) to non-zero values."""
  gen = torch.Generator(device="cpu")
  gen.manual_seed(seed)
  with torch.no_grad():
    for name, param in module.named_parameters():
      noise = torch.randn(param.shape, generator=gen, dtype=torch.float32)
      if any(key in name for key in ("norm", "gamma")):
        if "bias" in name:
          vals = 0.15 * noise
        else:
          vals = 1.0 + 0.25 * noise
      elif "modulation" in name:
        vals = 0.2 * noise
      elif "bias" in name:
        vals = 0.1 * noise
      elif "embedding" in name and param.ndim == 2:
        vals = 0.2 * noise
      else:
        fan_in = param.shape[1] if param.ndim >= 2 else param.shape[0]
        vals = (0.35 / math.sqrt(max(1, fan_in))) * noise
      # Guarantee strictly non-zero norms on every leaf.
      if float(vals.abs().max().item()) == 0.0:
        vals.fill_(0.05)
      param.copy_(vals.to(dtype=param.dtype))


def _load_state_into_nnx(model: nnx.Module, state: dict[str, Any]) -> nnx.Module:
  flat = {tuple(int(p) if p.isdigit() else p for p in path): jnp.asarray(v) for path, v in flatten_dict(state).items()}
  params = nnx.state(model, nnx.Param)
  nnx.replace_by_pure_dict(params, unflatten_dict(flat))
  nnx.update(model, params)
  return model


def _convert_dit_state_via_param_mapping(
    state_dict: dict[str, torch.Tensor],
    hf_config: dict[str, Any],
    *,
    scan_layers: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
  """Converts a PyTorch `WanModelFast` state_dict using `LINGBOT_HF_TO_MAXTEXT` in `param_mapping.py`."""
  mapping = param_mapping.LINGBOT_HF_TO_MAXTEXT.param_mapping("transformer", hf_config, scan_layers=scan_layers)
  hooks = param_mapping.LINGBOT_HF_TO_MAXTEXT.hook_fns("transformer", hf_config, scan_layers=scan_layers)
  flat_out: dict[tuple[str, ...], np.ndarray] = {}
  consumed: set[str] = set()
  for mt_key, hf_entry in mapping.items():
    hook = hooks.get(mt_key)
    if isinstance(hf_entry, list):
      slices = []
      for hk in hf_entry:
        consumed.add(hk)
        arr = state_dict[hk].detach().cpu().float().numpy()
        if hook is not None:
          arr = hook(arr, ())
        slices.append(np.array(arr, dtype=np.float32, copy=True))
      flat_out[tuple(mt_key.split("-"))] = np.stack(slices, axis=0)
    else:
      consumed.add(hf_entry)
      arr = state_dict[hf_entry].detach().cpu().float().numpy()
      if hook is not None:
        arr = hook(arr, ())
      flat_out[tuple(mt_key.split("-"))] = np.array(arr, dtype=np.float32, copy=True)
  extra = set(state_dict.keys()) - consumed
  if extra:
    raise AssertionError(f"Unmapped PyTorch DiT state_dict keys: {sorted(extra)}")
  init_cfg = {k: v for k, v in hf_config.items() if not k.startswith("_")}
  init_cfg["scan_layers"] = scan_layers
  return unflatten_dict(flat_out), init_cfg


def _save_hermetic_umt5_tokenizer(out_dir: str, vocab_size: int = 64) -> str:
  """Builds a hermetic local PreTrainedTokenizerFast compatible with AutoTokenizer.from_pretrained."""
  os.makedirs(out_dir, exist_ok=True)
  vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2}
  words = [
      "a",
      "camera",
      "moves",
      "forward",
      "through",
      "ancient",
      "temple",
      "courtyard",
      "sunlit",
      "stone",
      "pillars",
      "cinematic",
      "world",
      "model",
  ]
  for idx in range(3, vocab_size):
    w = words[idx - 3] if (idx - 3) < len(words) else f"tok_{idx}"
    vocab[w] = idx
  tok_backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="<unk>"))
  tok_backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
  tok_backend.post_processor = tokenizers.processors.TemplateProcessing(
      single="$A </s>",
      special_tokens=[("</s>", 1)],
  )
  fast_tok = transformers.PreTrainedTokenizerFast(
      tokenizer_object=tok_backend,
      pad_token="<pad>",
      eos_token="</s>",
      unk_token="<unk>",
      model_max_length=512,
  )
  fast_tok.save_pretrained(out_dir)
  return out_dir


# -----------------------------------------------------------------------------
# Self-Contained PyTorch Reference: Camera, Bicubic Resize & FlowUniPC Scheduler
# (Faithfully transcribed from Robbyant/lingbot-world `cam_utils.py`,
#  `fm_solvers_unipc.py`, and `image2video_fast.py`.)
# -----------------------------------------------------------------------------


def _ref_interpolate_camera_poses(
    src_indices: np.ndarray,
    src_rot_mat: np.ndarray,
    src_trans_vec: np.ndarray,
    tgt_indices: np.ndarray,
) -> np.ndarray:
  """Reference SciPy SLERP + linear translation camera pose interpolation."""
  src_indices = np.asarray(src_indices, dtype=np.float64)
  tgt_indices = np.asarray(tgt_indices, dtype=np.float64)
  src_rot_mat = np.asarray(src_rot_mat, dtype=np.float64)
  src_trans_vec = np.asarray(src_trans_vec, dtype=np.float64)
  if len(src_indices) == 1:
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = src_rot_mat[0].astype(np.float32)
    pose[:3, 3] = src_trans_vec[0].astype(np.float32)
    return np.repeat(pose[None], len(tgt_indices), axis=0)

  rots = Rotation.from_matrix(src_rot_mat)
  quats = rots.as_quat().copy()
  for i in range(1, len(quats)):
    if np.dot(quats[i], quats[i - 1]) < 0.0:
      quats[i] = -quats[i]
  slerp = Slerp(src_indices, Rotation.from_quat(quats))
  interp_rots = slerp(tgt_indices).as_matrix().astype(np.float32)
  lin_fn = interp1d(src_indices, src_trans_vec, axis=0, kind="linear", bounds_error=True)
  interp_trans = lin_fn(tgt_indices).astype(np.float32)

  c2ws = np.repeat(np.eye(4, dtype=np.float32)[None], len(tgt_indices), axis=0)
  c2ws[:, :3, :3] = interp_rots
  c2ws[:, :3, 3] = interp_trans
  return c2ws


def _ref_se3_inverse(poses: torch.Tensor) -> torch.Tensor:
  rot = poses[:, :3, :3]
  trans = poses[:, :3, 3:4]
  rot_inv = rot.transpose(-1, -2)
  trans_inv = -rot_inv @ trans
  out = torch.eye(4, dtype=poses.dtype, device=poses.device).unsqueeze(0).repeat(poses.shape[0], 1, 1)
  out[:, :3, :3] = rot_inv
  out[:, :3, 3:4] = trans_inv
  return out


def _ref_compute_relative_poses(
    c2ws_mat: torch.Tensor,
    framewise: bool = True,
    normalize_trans: bool = True,
) -> torch.Tensor:
  """Reference PyTorch relative SE(3) camera pose transform."""
  ref_w2c = _ref_se3_inverse(c2ws_mat[0:1])
  rel_c2ws = ref_w2c @ c2ws_mat
  rel_c2ws[0] = torch.eye(4, dtype=c2ws_mat.dtype, device=c2ws_mat.device)
  if framewise and rel_c2ws.shape[0] > 1:
    rel_fw = _ref_se3_inverse(rel_c2ws[:-1]) @ rel_c2ws[1:]
    rel_c2ws = torch.cat([rel_c2ws[0:1], rel_fw], dim=0)
  if normalize_trans:
    norms = torch.norm(rel_c2ws[:, :3, 3], dim=-1)
    max_norm = norms.max()
    if max_norm > 0:
      rel_c2ws[:, :3, 3] = rel_c2ws[:, :3, 3] / max_norm
  return rel_c2ws


def _ref_get_ks_transformed(
    ks: torch.Tensor,
    height_org: int,
    width_org: int,
    height_resize: int,
    width_resize: int,
    height_final: int,
    width_final: int,
) -> torch.Tensor:
  """Reference PyTorch intrinsics scaling and center-crop transform."""
  fx, fy, cx, cy = ks[:, 0], ks[:, 1], ks[:, 2], ks[:, 3]
  scale_x = float(width_resize) / float(width_org)
  scale_y = float(height_resize) / float(height_org)
  fx_resize = fx * scale_x
  fy_resize = fy * scale_y
  cx_final = cx * scale_x - (width_resize - width_final) / 2.0
  cy_final = cy * scale_y - (height_resize - height_final) / 2.0
  return torch.stack([fx_resize, fy_resize, cx_final, cy_final], dim=1).float()


def _ref_get_plucker_embeddings(
    c2ws_mat: torch.Tensor,
    ks: torch.Tensor,
    height: int,
    width: int,
    only_rays_d: bool = False,
) -> torch.Tensor:
  """Reference PyTorch Plucker ray embedding calculation."""
  n_frames = c2ws_mat.shape[0]
  ys = torch.arange(height, device=c2ws_mat.device, dtype=torch.float32) + 0.5
  xs = torch.arange(width, device=c2ws_mat.device, dtype=torch.float32) + 0.5
  j, i = torch.meshgrid(ys, xs, indexing="ij")
  fx, fy, cx, cy = ks[:, 0:1], ks[:, 1:2], ks[:, 2:3], ks[:, 3:4]
  i_flat = i.reshape(1, -1).expand(n_frames, -1)
  j_flat = j.reshape(1, -1).expand(n_frames, -1)
  dirs_x = (i_flat - cx) / fx
  dirs_y = (j_flat - cy) / fy
  dirs_z = torch.ones_like(dirs_x)
  dirs = torch.stack([dirs_x, dirs_y, dirs_z], dim=-1)
  dirs = dirs / torch.norm(dirs, dim=-1, keepdim=True)
  rays_d = torch.einsum("fpi,fji->fpj", dirs, c2ws_mat[:, :3, :3])
  rays_o = c2ws_mat[:, None, :3, 3].expand_as(rays_d)
  emb = rays_d if only_rays_d else torch.cat([rays_o, rays_d], dim=-1)
  return emb.reshape(n_frames, height, width, -1)


def _ref_pack_plucker_to_latent(
    plucker_emb: torch.Tensor,
    lat_h: int,
    lat_w: int,
    batch_size: int = 1,
) -> torch.Tensor:
  """Reference PyTorch Plucker spatial-to-channel folding onto latent grids."""
  lat_f, h, w, c = plucker_emb.shape
  c1 = h // lat_h
  c2 = w // lat_w
  packed = (
      plucker_emb.reshape(lat_f, lat_h, c1, lat_w, c2, c)
      .permute(5, 2, 4, 0, 1, 3)
      .reshape(1, c * c1 * c2, lat_f, lat_h, lat_w)
  )
  if batch_size > 1:
    packed = packed.expand(batch_size, -1, -1, -1, -1).contiguous()
  return packed


def _ref_prepare_camera_conditioning(
    poses: np.ndarray,
    intrinsics: np.ndarray,
    frame_num: int,
    lat_f: int,
    lat_h: int,
    lat_w: int,
    *,
    height_org: int = 480,
    width_org: int = 832,
    vae_stride_hw: tuple[int, int] = (8, 8),
    batch_size: int = 1,
    framewise: bool = True,
    normalize_trans: bool = True,
    wasd_action: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
  """Reference PyTorch end-to-end camera and WASD conditioning tensor builder."""
  poses_np = np.asarray(poses[:frame_num], dtype=np.float32)
  src_idx = np.linspace(0, frame_num - 1, frame_num)
  tgt_idx = np.linspace(0, frame_num - 1, lat_f)
  c2ws_interp = _ref_interpolate_camera_poses(src_idx, poses_np[:, :3, :3], poses_np[:, :3, 3], tgt_idx)
  c2ws_rel = _ref_compute_relative_poses(
      torch.from_numpy(c2ws_interp), framewise=framewise, normalize_trans=normalize_trans
  )
  h = lat_h * vae_stride_hw[0]
  w = lat_w * vae_stride_hw[1]
  ks_in = np.asarray(intrinsics, dtype=np.float32)
  if ks_in.ndim == 1:
    ks_in = ks_in[None, :]
  ks_rep = torch.from_numpy(ks_in[0:1]).repeat(lat_f, 1)
  ks_tf = _ref_get_ks_transformed(ks_rep, height_org, width_org, h, w, h, w)
  if wasd_action is None:
    plucker = _ref_get_plucker_embeddings(c2ws_rel, ks_tf, h, w, only_rays_d=False)
    packed = _ref_pack_plucker_to_latent(plucker, lat_h, lat_w, batch_size=batch_size)
  else:
    plucker_d = _ref_get_plucker_embeddings(c2ws_rel, ks_tf, h, w, only_rays_d=True)
    packed_d = _ref_pack_plucker_to_latent(plucker_d, lat_h, lat_w, batch_size=batch_size)
    act_np = np.asarray(wasd_action, dtype=np.float32)
    act_sub = act_np[:frame_num:4][:lat_f] if act_np.shape[0] > lat_f else act_np[:lat_f]
    act_t = torch.from_numpy(act_sub)[:, None, None, :].expand(lat_f, h, w, act_sub.shape[-1]).contiguous()
    packed_act = _ref_pack_plucker_to_latent(act_t, lat_h, lat_w, batch_size=batch_size)
    packed = torch.cat([packed_d, packed_act], dim=1)
  return c2ws_rel.numpy(), ks_tf.numpy(), packed


def _ref_bicubic_resize(image_chw: np.ndarray, size: tuple[int, int]) -> np.ndarray:
  t = torch.from_numpy(np.asarray(image_chw, dtype=np.float32))[None]
  out = F.interpolate(t, size=size, mode="bicubic", align_corners=False, antialias=False)
  return out[0].numpy()


class _RefFlowUniPCMultistepScheduler:
  """Exact PyTorch transcription of `wan/utils/fm_solvers_unipc.py` used by `WanI2VFast`."""

  def __init__(self, num_train_timesteps: int = 1000, shift: float = 1.0):
    self.num_train_timesteps = num_train_timesteps
    self.default_shift = shift
    alphas = np.linspace(1.0, 1.0 / num_train_timesteps, num_train_timesteps)[::-1].copy()
    sigmas = torch.from_numpy(1.0 - alphas).to(dtype=torch.float32)
    sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
    self.sigmas = sigmas
    self.timesteps = sigmas * num_train_timesteps
    self.sigma_min = float(self.sigmas[-1].item())
    self.sigma_max = float(self.sigmas[0].item())

  def set_timesteps(self, num_inference_steps: int, shift: float | None = None) -> None:
    if shift is None:
      shift = self.default_shift
    sigmas = np.linspace(self.sigma_max, self.sigma_min, num_inference_steps + 1).copy()[:-1]
    sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
    timesteps = sigmas * self.num_train_timesteps
    sigmas_f32 = np.concatenate([sigmas, [0.0]]).astype(np.float32)
    self.sigmas = torch.from_numpy(sigmas_f32)
    self.timesteps = torch.from_numpy(timesteps).to(dtype=torch.int64)

  def index_for_timestep(self, timestep: torch.Tensor | int, schedule_timesteps: torch.Tensor | None = None) -> int:
    if schedule_timesteps is None:
      schedule_timesteps = self.timesteps
    t_val = int(timestep.item()) if isinstance(timestep, torch.Tensor) else int(timestep)
    indices = (schedule_timesteps == t_val).nonzero()
    if len(indices) == 0:
      return int(torch.argmin((schedule_timesteps - t_val).abs()).item())
    pos = 1 if len(indices) > 1 else 0
    return int(indices[pos].item())

  def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor | int) -> torch.Tensor:
    sigmas = self.sigmas.to(device=original_samples.device, dtype=original_samples.dtype)
    step_idx = self.index_for_timestep(timestep, self.timesteps)
    sigma = sigmas[step_idx].reshape((1,) * original_samples.ndim)
    return (1.0 - sigma) * original_samples + sigma * noise


def _ref_convert_flow_pred_to_x0(
    flow_pred: torch.Tensor,
    xt: torch.Tensor,
    timestep: torch.Tensor | int,
    scheduler: _RefFlowUniPCMultistepScheduler,
) -> torch.Tensor:
  """Reference PyTorch float64 conversion from flow prediction to clean sample x0."""
  orig_dtype = flow_pred.dtype
  t_tensor = torch.as_tensor(timestep, dtype=torch.float64, device=flow_pred.device)
  fp64_pred = flow_pred.double()
  fp64_xt = xt.double()
  sigmas = scheduler.sigmas.double().to(flow_pred.device)
  timesteps = scheduler.timesteps.double().to(flow_pred.device)
  timestep_id = torch.argmin((timesteps - t_tensor).abs())
  sigma_t = sigmas[timestep_id].reshape((1,) * flow_pred.ndim)
  return (fp64_xt - sigma_t * fp64_pred).to(orig_dtype)


# -----------------------------------------------------------------------------
# Self-Contained PyTorch Reference: WanModelFast, T5Encoder & WanVAE_
# (Faithfully transcribed from `wan/modules/model_fast.py`, `t5.py`, `vae2_1.py`
#  with CPU float32 SDPA replacing CUDA flash_attn.)
# -----------------------------------------------------------------------------


def _ref_sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
  half = dim // 2
  position = position.type(torch.float64)
  sinusoid = torch.outer(
      position,
      torch.pow(10000.0, -torch.arange(half, dtype=torch.float64, device=position.device).div(half)),
  )
  x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
  return x.float()


def _ref_rope_params(max_seq_len: int, dim: int, theta: float = 10000.0) -> torch.Tensor:
  assert dim % 2 == 0
  freqs = torch.outer(
      torch.arange(max_seq_len, dtype=torch.float64),
      1.0 / torch.pow(theta, torch.arange(0, dim, 2, dtype=torch.float64).div(dim)),
  )
  return torch.polar(torch.ones_like(freqs), freqs)


def _ref_causal_rope_apply(
    x: torch.Tensor,
    grid_sizes: torch.Tensor,
    freqs: torch.Tensor,
    start_frame: int = 0,
) -> torch.Tensor:
  """Reference PyTorch 3D complex RoPE application with frame offset."""
  n, c = x.size(2), x.size(3) // 2
  freqs_split = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
  output = []
  for i, (f, h, w) in enumerate(grid_sizes.tolist()):
    seq_len = f * h * w
    x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2))
    freqs_i = torch.cat(
        [
            freqs_split[0][start_frame : start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs_split[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs_split[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(seq_len, 1, -1)
    x_rot = torch.view_as_real(x_i * freqs_i).flatten(2)
    output.append(torch.cat([x_rot, x[i, seq_len:].to(torch.float64)], dim=0))
  return torch.stack(output, dim=0).type_as(x)


def _ref_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
  """q, k, v: (B, L, N, D) -> (B, L_q, N, D) via exact fp32 scaled_dot_product_attention."""
  qh = q.transpose(1, 2).float()
  kh = k.transpose(1, 2).float()
  vh = v.transpose(1, 2).float()
  out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
  return out.transpose(1, 2).type_as(v)


class _RefWanRMSNorm(nn.Module):

  def __init__(self, dim: int, eps: float = 1e-5):
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(dim))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
    return normed.type_as(x) * self.weight


class _RefWanLayerNorm(nn.LayerNorm):

  def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = False):
    super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return super().forward(x.float()).type_as(x)


class _RefCausalWanSelfAttention(nn.Module):
  """Reference PyTorch causal self-attention with rolling-sink KV cache."""

  def __init__(
      self,
      dim: int,
      num_heads: int,
      local_attn_size: int = -1,
      sink_size: int = 0,
      qk_norm: bool = True,
      eps: float = 1e-6,
  ):
    super().__init__()
    self.dim = dim
    self.num_heads = num_heads
    self.head_dim = dim // num_heads
    self.local_attn_size = local_attn_size
    self.sink_size = sink_size
    self.q = nn.Linear(dim, dim)
    self.k = nn.Linear(dim, dim)
    self.v = nn.Linear(dim, dim)
    self.o = nn.Linear(dim, dim)
    self.norm_q = _RefWanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
    self.norm_k = _RefWanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

  def forward(
      self,
      x: torch.Tensor,
      grid_sizes: torch.Tensor,
      freqs: torch.Tensor,
      kv_cache: dict[str, torch.Tensor] | None = None,
      current_start: int = 0,
      max_attention_size: int = 1_000_000,
      frame_seqlen: int | None = None,
      attn_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Runs causal self-attention with optional rolling-sink KV-cache update."""
    b, s, n, d = x.shape[0], x.shape[1], self.num_heads, self.head_dim
    q = self.norm_q(self.q(x)).view(b, s, n, d)
    k = self.norm_k(self.k(x)).view(b, s, n, d)
    v = self.v(x).view(b, s, n, d)
    if frame_seqlen is None:
      frame_seqlen = int(math.prod(grid_sizes[0][1:].tolist()))
    start_frame = current_start // frame_seqlen
    roped_q = _ref_causal_rope_apply(q, grid_sizes, freqs, start_frame=start_frame).type_as(v)
    roped_k = _ref_causal_rope_apply(k, grid_sizes, freqs, start_frame=start_frame).type_as(v)

    if kv_cache is None:
      out = _ref_sdpa(roped_q, roped_k, v, attn_mask=attn_mask)
      return self.o(out.flatten(2))

    current_end = current_start + s
    sink_tokens = self.sink_size * frame_seqlen
    kv_cache_size = kv_cache["k"].shape[1]
    prev_global_end = int(kv_cache["global_end_index"].item())
    prev_local_end = int(kv_cache["local_end_index"].item())
    if self.local_attn_size == -1:
      local_end = current_end
      local_start = current_start
      kv_cache["k"][:, local_start:local_end] = roped_k
      kv_cache["v"][:, local_start:local_end] = v
    elif (current_end > prev_global_end) and (s + prev_local_end > kv_cache_size):
      num_evicted = s + prev_local_end - kv_cache_size
      num_rolled = prev_local_end - num_evicted - sink_tokens
      kv_cache["k"][:, sink_tokens : sink_tokens + num_rolled] = kv_cache["k"][
          :, sink_tokens + num_evicted : sink_tokens + num_evicted + num_rolled
      ].clone()
      kv_cache["v"][:, sink_tokens : sink_tokens + num_rolled] = kv_cache["v"][
          :, sink_tokens + num_evicted : sink_tokens + num_evicted + num_rolled
      ].clone()
      local_end = prev_local_end + current_end - prev_global_end - num_evicted
      local_start = local_end - s
      kv_cache["k"][:, local_start:local_end] = roped_k
      kv_cache["v"][:, local_start:local_end] = v
    else:
      local_end = prev_local_end + current_end - prev_global_end
      local_start = local_end - s
      kv_cache["k"][:, local_start:local_end] = roped_k
      kv_cache["v"][:, local_start:local_end] = v

    win_start = max(0, local_end - max_attention_size)
    out = _ref_sdpa(roped_q, kv_cache["k"][:, win_start:local_end], kv_cache["v"][:, win_start:local_end])
    kv_cache["global_end_index"].fill_(current_end)
    kv_cache["local_end_index"].fill_(local_end)
    return self.o(out.flatten(2))


class _RefWanCrossAttention(nn.Module):
  """Reference PyTorch cached text cross-attention."""

  def __init__(self, dim: int, num_heads: int, qk_norm: bool = True, eps: float = 1e-6):
    super().__init__()
    self.dim = dim
    self.num_heads = num_heads
    self.head_dim = dim // num_heads
    self.q = nn.Linear(dim, dim)
    self.k = nn.Linear(dim, dim)
    self.v = nn.Linear(dim, dim)
    self.o = nn.Linear(dim, dim)
    self.norm_q = _RefWanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
    self.norm_k = _RefWanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

  def forward(
      self,
      x: torch.Tensor,
      context: torch.Tensor,
      crossattn_cache: dict[str, Any] | None = None,
  ) -> torch.Tensor:
    """Runs text cross-attention, initializing the cached K/V on the first call."""
    b, n, d = x.size(0), self.num_heads, self.head_dim
    q = self.norm_q(self.q(x)).view(b, -1, n, d)
    if crossattn_cache is not None:
      if not bool(crossattn_cache["is_init"]):
        crossattn_cache["is_init"] = True
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)
        crossattn_cache["k"].copy_(k)
        crossattn_cache["v"].copy_(v)
      else:
        k = crossattn_cache["k"]
        v = crossattn_cache["v"]
    else:
      k = self.norm_k(self.k(context)).view(b, -1, n, d)
      v = self.v(context).view(b, -1, n, d)
    out = _ref_sdpa(q, k, v)
    return self.o(out.flatten(2))


class _RefCausalWanAttentionBlock(nn.Module):
  """Reference PyTorch causal DiT block with AdaLN modulation and camera FiLM."""

  def __init__(
      self,
      dim: int,
      ffn_dim: int,
      num_heads: int,
      local_attn_size: int = -1,
      sink_size: int = 0,
      qk_norm: bool = True,
      cross_attn_norm: bool = True,
      eps: float = 1e-6,
  ):
    super().__init__()
    self.norm1 = _RefWanLayerNorm(dim, eps=eps, elementwise_affine=False)
    self.self_attn = _RefCausalWanSelfAttention(
        dim=dim,
        num_heads=num_heads,
        local_attn_size=local_attn_size,
        sink_size=sink_size,
        qk_norm=qk_norm,
        eps=eps,
    )
    self.norm3 = _RefWanLayerNorm(dim, eps=eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
    self.cross_attn = _RefWanCrossAttention(dim=dim, num_heads=num_heads, qk_norm=qk_norm, eps=eps)
    self.norm2 = _RefWanLayerNorm(dim, eps=eps, elementwise_affine=False)
    self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
    self.modulation = nn.Parameter(torch.randn(1, 6, dim) / math.sqrt(dim))
    self.cam_injector_layer1 = nn.Linear(dim, dim)
    self.cam_injector_layer2 = nn.Linear(dim, dim)
    self.cam_scale_layer = nn.Linear(dim, dim)
    self.cam_shift_layer = nn.Linear(dim, dim)

  def forward(
      self,
      x: torch.Tensor,
      e: torch.Tensor,
      grid_sizes: torch.Tensor,
      freqs: torch.Tensor,
      context: torch.Tensor,
      c2ws_emb: torch.Tensor | None = None,
      kv_cache: dict[str, torch.Tensor] | None = None,
      crossattn_cache: dict[str, Any] | None = None,
      current_start: int = 0,
      max_attention_size: int = 1_000_000,
      frame_seqlen: int | None = None,
      attn_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Runs one causal DiT transformer block."""
    e_chunks = (self.modulation.float().unsqueeze(0) + e.float()).chunk(6, dim=2)
    sa_in = (self.norm1(x).float() * (1.0 + e_chunks[1].squeeze(2)) + e_chunks[0].squeeze(2)).type_as(x)
    y = self.self_attn(
        sa_in,
        grid_sizes=grid_sizes,
        freqs=freqs,
        kv_cache=kv_cache,
        current_start=current_start,
        max_attention_size=max_attention_size,
        frame_seqlen=frame_seqlen,
        attn_mask=attn_mask,
    )
    x = (x.float() + y.float() * e_chunks[2].squeeze(2)).type_as(x)
    if c2ws_emb is not None:
      cam_h = self.cam_injector_layer2(F.silu(self.cam_injector_layer1(c2ws_emb))) + c2ws_emb
      cam_scale = self.cam_scale_layer(cam_h)
      cam_shift = self.cam_shift_layer(cam_h)
      x = (1.0 + cam_scale) * x + cam_shift
    x = x + self.cross_attn(self.norm3(x), context, crossattn_cache=crossattn_cache)
    ffn_in = (self.norm2(x).float() * (1.0 + e_chunks[4].squeeze(2)) + e_chunks[3].squeeze(2)).type_as(x)
    y_ffn = self.ffn(ffn_in)
    x = (x.float() + y_ffn.float() * e_chunks[5].squeeze(2)).type_as(x)
    return x


class _RefCausalHead(nn.Module):
  """Reference PyTorch float32 modulated output projection head."""

  def __init__(self, dim: int, out_dim: int, patch_size: tuple[int, int, int], eps: float = 1e-6):
    super().__init__()
    self.norm = _RefWanLayerNorm(dim, eps=eps, elementwise_affine=False)
    self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
    self.modulation = nn.Parameter(torch.randn(1, 2, dim) / math.sqrt(dim))

  def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    e_chunks = (self.modulation.float().unsqueeze(0) + e.float().unsqueeze(2)).chunk(2, dim=2)
    h = self.norm(x.float()).float() * (1.0 + e_chunks[1].squeeze(2)) + e_chunks[0].squeeze(2)
    return F.linear(h, self.head.weight.float(), self.head.bias.float())


class _RefWanModelFast(nn.Module):
  """Exact PyTorch state_dict & forward twin of `WanModelFast` (`wan/modules/model_fast.py`)."""

  def __init__(
      self,
      model_type: str = "i2v",
      control_type: str = "cam",
      patch_size: tuple[int, int, int] = (1, 2, 2),
      text_len: int = 16,
      in_dim: int = 36,
      dim: int = 64,
      ffn_dim: int = 128,
      freq_dim: int = 32,
      text_dim: int = 32,
      out_dim: int = 16,
      num_heads: int = 4,
      num_layers: int = 3,
      local_attn_size: int = -1,
      sink_size: int = 0,
      qk_norm: bool = True,
      cross_attn_norm: bool = True,
      eps: float = 1e-6,
      rope_max_seq_len: int = 128,
  ):
    super().__init__()
    self.model_type = model_type
    self.control_type = control_type
    self.patch_size = tuple(patch_size)
    self.text_len = text_len
    self.in_dim = in_dim
    self.dim = dim
    self.ffn_dim = ffn_dim
    self.freq_dim = freq_dim
    self.text_dim = text_dim
    self.out_dim = out_dim
    self.num_heads = num_heads
    self.num_layers = num_layers
    self.local_attn_size = local_attn_size
    self.sink_size = sink_size
    self.eps = eps

    self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
    control_dim = 6 if control_type == "cam" else 7
    self.patch_embedding_wancamctrl = nn.Linear(control_dim * 64 * math.prod(patch_size), dim)
    self.c2ws_hidden_states_layer1 = nn.Linear(dim, dim)
    self.c2ws_hidden_states_layer2 = nn.Linear(dim, dim)
    self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
    self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
    self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
    self.blocks = nn.ModuleList(
        [
            _RefCausalWanAttentionBlock(
                dim=dim,
                ffn_dim=ffn_dim,
                num_heads=num_heads,
                local_attn_size=local_attn_size,
                sink_size=sink_size,
                qk_norm=qk_norm,
                cross_attn_norm=cross_attn_norm,
                eps=eps,
            )
            for _ in range(num_layers)
        ]
    )
    self.head = _RefCausalHead(dim, out_dim, patch_size, eps=eps)
    d = dim // num_heads
    self.freqs = torch.cat(
        [
            _ref_rope_params(rope_max_seq_len, d - 4 * (d // 6)),
            _ref_rope_params(rope_max_seq_len, 2 * (d // 6)),
            _ref_rope_params(rope_max_seq_len, 2 * (d // 6)),
        ],
        dim=1,
    )

  def init_caches(self, batch_size: int, kv_cache_size: int, dtype: torch.dtype = torch.float32):
    """Allocates zero-initialized per-layer self- and cross-attention caches."""
    head_dim = self.dim // self.num_heads
    kv_cache = [
        {
            "k": torch.zeros((batch_size, kv_cache_size, self.num_heads, head_dim), dtype=dtype),
            "v": torch.zeros((batch_size, kv_cache_size, self.num_heads, head_dim), dtype=dtype),
            "global_end_index": torch.zeros((1,), dtype=torch.long),
            "local_end_index": torch.zeros((1,), dtype=torch.long),
        }
        for _ in range(self.num_layers)
    ]
    cross_cache = [
        {
            "k": torch.zeros((batch_size, self.text_len, self.num_heads, head_dim), dtype=dtype),
            "v": torch.zeros((batch_size, self.text_len, self.num_heads, head_dim), dtype=dtype),
            "is_init": False,
        }
        for _ in range(self.num_layers)
    ]
    return kv_cache, cross_cache

  def hf_config_dict(self) -> dict[str, Any]:
    return {
        "_class_name": "WanModel",
        "_diffusers_version": "0.30.0",
        "model_type": self.model_type,
        "control_type": self.control_type,
        "patch_size": list(self.patch_size),
        "text_len": self.text_len,
        "in_dim": self.in_dim,
        "dim": self.dim,
        "ffn_dim": self.ffn_dim,
        "freq_dim": self.freq_dim,
        "text_dim": self.text_dim,
        "out_dim": self.out_dim,
        "num_heads": self.num_heads,
        "num_layers": self.num_layers,
        "local_attn_size": self.local_attn_size,
        "sink_size": self.sink_size,
        "eps": self.eps,
    }

  def forward(
      self,
      hidden_states: torch.Tensor,
      timestep: torch.Tensor,
      encoder_hidden_states: torch.Tensor,
      condition: torch.Tensor | None = None,
      c2ws_plucker_emb: torch.Tensor | None = None,
      *,
      kv_cache: list[dict[str, torch.Tensor]] | None = None,
      crossattn_cache: list[dict[str, Any]] | None = None,
      current_start: int = 0,
      max_attention_size: int = 1_000_000,
      attn_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Runs the reference PyTorch `WanModelFast` forward pass."""
    x_in = torch.cat([hidden_states, condition], dim=1) if condition is not None else hidden_states
    x = self.patch_embedding(x_in)
    b, _, f_p, h_p, w_p = x.shape
    grid_sizes = torch.tensor([[f_p, h_p, w_p]] * b, dtype=torch.long, device=x.device)
    frame_seqlen = h_p * w_p
    x = x.flatten(2).transpose(1, 2)
    seq_len = x.shape[1]

    t = timestep
    if t.ndim == 1:
      t = t[:, None].expand(b, seq_len)
    sin_emb = _ref_sinusoidal_embedding_1d(self.freq_dim, t.reshape(-1)).reshape(b, seq_len, self.freq_dim)
    e = F.linear(
        F.silu(F.linear(sin_emb.float(), self.time_embedding[0].weight.float(), self.time_embedding[0].bias.float())),
        self.time_embedding[2].weight.float(),
        self.time_embedding[2].bias.float(),
    )
    e0 = F.linear(F.silu(e), self.time_projection[1].weight.float(), self.time_projection[1].bias.float()).unflatten(
        2, (6, self.dim)
    )

    if encoder_hidden_states.shape[1] < self.text_len:
      pad = encoder_hidden_states.new_zeros(
          (b, self.text_len - encoder_hidden_states.shape[1], encoder_hidden_states.shape[2])
      )
      ctx_pad = torch.cat([encoder_hidden_states, pad], dim=1)
    else:
      ctx_pad = encoder_hidden_states[:, : self.text_len]
    context = self.text_embedding(ctx_pad)

    c2ws_emb = None
    if c2ws_plucker_emb is not None:
      c1, c2, c3 = self.patch_size
      bsz, cam_c, full_f, full_h, full_w = c2ws_plucker_emb.shape
      pf, ph, pw = full_f // c1, full_h // c2, full_w // c3
      folded = (
          c2ws_plucker_emb.reshape(bsz, cam_c, pf, c1, ph, c2, pw, c3)
          .permute(0, 2, 4, 6, 1, 3, 5, 7)
          .reshape(bsz, pf * ph * pw, cam_c * c1 * c2 * c3)
      )
      u0 = self.patch_embedding_wancamctrl(folded)
      c2ws_emb = u0 + self.c2ws_hidden_states_layer2(F.silu(self.c2ws_hidden_states_layer1(u0)))

    for idx, block in enumerate(self.blocks):
      x = block(
          x,
          e=e0,
          grid_sizes=grid_sizes,
          freqs=self.freqs,
          context=context,
          c2ws_emb=c2ws_emb,
          kv_cache=kv_cache[idx] if kv_cache is not None else None,
          crossattn_cache=crossattn_cache[idx] if crossattn_cache is not None else None,
          current_start=current_start,
          max_attention_size=max_attention_size,
          frame_seqlen=frame_seqlen,
          attn_mask=attn_mask,
      )

    x = self.head(x, e)
    p1, p2, p3 = self.patch_size
    x = x.view(b, f_p, h_p, w_p, p1, p2, p3, self.out_dim)
    x = torch.einsum("bfhwpqrc->bcfphqwr", x)
    return x.reshape(b, self.out_dim, f_p * p1, h_p * p2, w_p * p3).float()


@nnx.jit
def _jit_vae_encode(vae: AutoencoderKLWan, vid_bthwc: jax.Array) -> jax.Array:
  return vae.encode(vid_bthwc, AutoencoderKLWanCache(vae), return_dict=False)[0].mode()


@nnx.jit
def _jit_vae_decode(vae: AutoencoderKLWan, z_bthwc: jax.Array) -> jax.Array:
  return vae.decode(z_bthwc, AutoencoderKLWanCache(vae), return_dict=False)[0]


@nnx.jit
def _jit_t5_encode(t5: UMT5EncoderModel, ids: jax.Array, mask: jax.Array) -> jax.Array:
  return t5(ids, mask)


def _ref_lingbot_i2v_fast_generate(
    *,
    dit_low: _RefWanModelFast,
    dit_high: _RefWanModelFast | None,
    t5: UMT5EncoderModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    vae: AutoencoderKLWan,
    prompt: str,
    image_rgb: np.ndarray,
    poses: np.ndarray,
    intrinsics: np.ndarray,
    num_frames: int,
    height: int,
    width: int,
    chunk_size: int,
    shift: float,
    timesteps_index: Sequence[int],
    max_sequence_length: int,
    noise: np.ndarray,
    step_noises: np.ndarray,
    boundary_timestep: float = 947.0,
) -> np.ndarray:
  """PyTorch CPU fp32 reference for `WanI2VFast.generate` (`image2video_fast.py:434-684`), using Wan VAE/UMT5 I/O."""
  lat_h = height // int(vae.scale_factor_spatial)
  lat_w = width // int(vae.scale_factor_spatial)
  lat_f = (num_frames - 1) // int(vae.scale_factor_temporal) + 1
  lat_f = lat_f - (lat_f % chunk_size)
  real_f = (lat_f - 1) * int(vae.scale_factor_temporal) + 1

  img_arr = np.asarray(image_rgb, dtype=np.float32) / 255.0
  img_chw = (np.transpose(img_arr, (2, 0, 1)) - 0.5) / 0.5
  img_resized = _ref_bicubic_resize(img_chw, (height, width))

  vid_bthwc = np.zeros((1, real_f, height, width, 3), dtype=np.float32)
  vid_bthwc[0, 0] = np.transpose(img_resized, (1, 2, 0))
  with jax.default_matmul_precision("float32"):
    mu_bthwc = np.asarray(_jit_vae_encode(vae, jnp.asarray(vid_bthwc)), dtype=np.float32)
  mu_bcfhw = np.transpose(mu_bthwc, (0, 4, 1, 2, 3))
  z_dim = int(vae.z_dim)
  mean = np.asarray(vae.latents_mean[:z_dim], dtype=np.float32).reshape(1, z_dim, 1, 1, 1)
  std = np.asarray(vae.latents_std[:z_dim], dtype=np.float32).reshape(1, z_dim, 1, 1, 1)
  mu_norm = torch.from_numpy((mu_bcfhw - mean) / std)

  with torch.no_grad():
    msk = torch.zeros((1, int(vae.scale_factor_temporal), lat_f, lat_h, lat_w), dtype=torch.float32)
    msk[:, :, 0] = 1.0
    y_full = torch.cat([msk, mu_norm], dim=1)

    _, _, c2ws_packed = _ref_prepare_camera_conditioning(
        poses=poses,
        intrinsics=intrinsics,
        frame_num=real_f,
        lat_f=lat_f,
        lat_h=lat_h,
        lat_w=lat_w,
        height_org=480,
        width_org=832,
        batch_size=1,
    )

    clean_txt = wan_pipeline.prompt_clean(prompt)
    enc = tokenizer(
        [clean_txt],
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_tensors="np",
    )
    ids_np = np.asarray(enc.input_ids)
    mask_np = np.asarray(enc.attention_mask)
    seq_valid = int(mask_np[0].sum())
    with jax.default_matmul_precision("float32"):
      t5_out = np.asarray(_jit_t5_encode(t5, jnp.asarray(ids_np), jnp.asarray(mask_np)), dtype=np.float32)
    context_valid = torch.from_numpy(t5_out[:, :seq_valid, :].copy())

    sched = _RefFlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1.0)
    sched.set_timesteps(1000, shift=shift)
    step_ts = sched.timesteps[list(timesteps_index)]

    frame_seqlen = (lat_h // dit_low.patch_size[1]) * (lat_w // dit_low.patch_size[2])
    kv_size = frame_seqlen * (dit_low.local_attn_size if dit_low.local_attn_size > -1 else lat_f)
    kv_low, cross_low = dit_low.init_caches(batch_size=1, kv_cache_size=kv_size)
    kv_high, cross_high = (
        dit_high.init_caches(batch_size=1, kv_cache_size=kv_size) if dit_high is not None else (None, None)
    )

    num_chunks = lat_f // chunk_size
    pred_chunks = []
    noise_t = torch.from_numpy(np.asarray(noise, dtype=np.float32))
    step_noises_t = torch.from_numpy(np.asarray(step_noises, dtype=np.float32))

    for chunk_id in range(num_chunks):
      f0, f1 = chunk_id * chunk_size, (chunk_id + 1) * chunk_size
      cur_latent = noise_t[:, :, f0:f1].clone()
      cur_cond = y_full[:, :, f0:f1]
      cur_cam = c2ws_packed[:, :, f0:f1]
      cur_start = chunk_id * chunk_size * frame_seqlen

      for step_i, t_cur in enumerate(step_ts):
        t_float = float(t_cur.item())
        use_high = (dit_high is not None) and (t_float >= boundary_timestep)
        active_dit = dit_high if use_high else dit_low
        active_kv = kv_high if use_high else kv_low
        active_cross = cross_high if use_high else cross_low
        t_in = torch.tensor([t_float], dtype=torch.float32)
        flow_pred = active_dit(
            cur_latent,
            t_in,
            context_valid,
            condition=cur_cond,
            c2ws_plucker_emb=cur_cam,
            kv_cache=active_kv,
            crossattn_cache=active_cross,
            current_start=cur_start,
            max_attention_size=kv_size,
        )
        x0 = _ref_convert_flow_pred_to_x0(flow_pred, cur_latent, t_cur, sched)
        if step_i < len(step_ts) - 1:
          cur_latent = sched.add_noise(x0, step_noises_t[chunk_id, step_i], step_ts[step_i + 1])
      pred_chunks.append(x0)

      if chunk_id < num_chunks - 1:
        t_zero = torch.tensor([0.0], dtype=torch.float32)
        _ = dit_low(
            x0,
            t_zero,
            context_valid,
            condition=cur_cond,
            c2ws_plucker_emb=cur_cam,
            kv_cache=kv_low,
            crossattn_cache=cross_low,
            current_start=cur_start,
            max_attention_size=kv_size,
        )
        if dit_high is not None:
          _ = dit_high(
              x0,
              t_zero,
              context_valid,
              condition=cur_cond,
              c2ws_plucker_emb=cur_cam,
              kv_cache=kv_high,
              crossattn_cache=cross_high,
              current_start=cur_start,
              max_attention_size=kv_size,
          )

    pred_all = torch.cat(pred_chunks, dim=2).numpy()
  z_denorm = pred_all * std + mean
  z_bthwc = np.transpose(z_denorm, (0, 2, 3, 4, 1))
  with jax.default_matmul_precision("float32"):
    decoded = np.asarray(_jit_vae_decode(vae, jnp.asarray(z_bthwc)), dtype=np.float32)
  return np.clip(decoded, -1.0, 1.0)


# -----------------------------------------------------------------------------
# 3.a Camera Conditioning, Bicubic Resize & Scheduler Parity Tests (< 1e-5)
# -----------------------------------------------------------------------------


class CameraAndSchedulerParityTest(parameterized.TestCase):
  """Acceptance Criterion 3.a: Camera SLERP/poses/Plucker, bicubic resize, and scheduler (< 1e-5)."""

  def test_quaternion_rotation_roundtrip_and_antipodal_slerp(self):
    angles = np.array(
        [[0.0, 0.0, 0.0], [0.35, -0.7, 1.1], [-1.2, 0.9, -0.4], [2.4, -0.3, 1.8]],
        dtype=np.float64,
    )
    rot_mats = Rotation.from_euler("xyz", angles).as_matrix().astype(np.float32)
    quats = camera_lingbot.rotation_matrix_to_quaternion(rot_mats)
    self.assertEqual(quats.shape, (4, 4))
    recovered = camera_lingbot.quaternion_to_rotation_matrix(quats)
    self.assertLess(_max_abs_diff(recovered, rot_mats), 1e-5)

    # Force antipodal sign flips on alternating keyframes; SLERP must take shortest arc.
    quats_flipped = quats.copy()
    quats_flipped[1] = -quats_flipped[1]
    quats_flipped[3] = -quats_flipped[3]
    src_idx = np.array([0.0, 4.0, 8.0, 12.0], dtype=np.float32)
    tgt_idx = np.linspace(0.0, 12.0, 13, dtype=np.float32)
    slerped = camera_lingbot.slerp_quaternions(src_idx, quats_flipped, tgt_idx)
    slerped_mats = camera_lingbot.quaternion_to_rotation_matrix(slerped)

    quats_cont = Rotation.from_matrix(rot_mats).as_quat().copy()
    for i in range(1, len(quats_cont)):
      if np.dot(quats_cont[i], quats_cont[i - 1]) < 0.0:
        quats_cont[i] = -quats_cont[i]
    ref_mats = Slerp(src_idx, Rotation.from_quat(quats_cont))(tgt_idx).as_matrix().astype(np.float32)
    self.assertLess(_max_abs_diff(slerped_mats, ref_mats), 1e-5)

  def test_interpolate_camera_poses_matches_scipy_slerp(self):
    rng = np.random.default_rng(11)
    n_src, n_tgt = 25, 7
    euler = np.cumsum(rng.normal(0.0, 0.25, size=(n_src, 3)), axis=0)
    src_rots = Rotation.from_euler("zyx", euler).as_matrix().astype(np.float32)
    src_trans = np.cumsum(rng.normal(0.0, 0.4, size=(n_src, 3)), axis=0).astype(np.float32)
    src_idx = np.linspace(0.0, float(n_src - 1), n_src)
    tgt_idx = np.linspace(0.0, float(n_src - 1), n_tgt)

    actual = camera_lingbot.interpolate_camera_poses(src_idx, src_rots, src_trans, tgt_idx)
    expected = _ref_interpolate_camera_poses(src_idx, src_rots, src_trans, tgt_idx)
    self.assertEqual(actual.shape, (n_tgt, 4, 4))
    self.assertLess(_max_abs_diff(actual, expected), 1e-5)

    # Single-keyframe edge case.
    single_actual = camera_lingbot.interpolate_camera_poses(src_idx[:1], src_rots[:1], src_trans[:1], np.zeros(3))
    single_expected = _ref_interpolate_camera_poses(src_idx[:1], src_rots[:1], src_trans[:1], np.zeros(3))
    self.assertLess(_max_abs_diff(single_actual, single_expected), 1e-5)

  @parameterized.named_parameters(
      ("framewise_norm", True, True),
      ("framewise_unnorm", True, False),
      ("global_norm", False, True),
  )
  def test_se3_inverse_and_relative_poses_match_torch_ref(self, framewise: bool, normalize_trans: bool):
    rng = np.random.default_rng(23)
    rots = Rotation.from_euler("xyz", rng.uniform(-0.8, 0.8, size=(6, 3))).as_matrix().astype(np.float32)
    trans = rng.normal(0.0, 2.0, size=(6, 3)).astype(np.float32)
    c2ws = np.repeat(np.eye(4, dtype=np.float32)[None], 6, axis=0)
    c2ws[:, :3, :3] = rots
    c2ws[:, :3, 3] = trans

    inv_actual = camera_lingbot.se3_inverse(c2ws)
    inv_expected = _ref_se3_inverse(torch.from_numpy(c2ws)).numpy()
    self.assertLess(_max_abs_diff(inv_actual, inv_expected), 1e-5)

    rel_actual = camera_lingbot.compute_relative_poses(c2ws, framewise=framewise, normalize_trans=normalize_trans)
    rel_expected = _ref_compute_relative_poses(
        torch.from_numpy(c2ws), framewise=framewise, normalize_trans=normalize_trans
    ).numpy()
    self.assertLess(_max_abs_diff(rel_actual, rel_expected), 1e-5)
    self.assertLess(_max_abs_diff(rel_actual[0], np.eye(4, dtype=np.float32)), 1e-6)

    # Static zero-motion camera must not divide by zero.
    static_c2ws = np.repeat(c2ws[0:1], 4, axis=0)
    static_rel = camera_lingbot.compute_relative_poses(static_c2ws, framewise=True, normalize_trans=True)
    self.assertTrue(np.all(np.isfinite(static_rel)))
    self.assertLess(_max_abs_diff(static_rel[:, :3, 3], np.zeros((4, 3), dtype=np.float32)), 1e-6)

  def test_create_meshgrid_shapes_ij_ordering_and_plucker_consistency(self):
    i_flat, j_flat = camera_lingbot.create_meshgrid(n_frames=3, height=6, width=8)
    self.assertEqual(i_flat.shape, (3, 48))
    self.assertEqual(j_flat.shape, (3, 48))
    self.assertEqual(i_flat.dtype, jnp.float32)
    self.assertEqual(j_flat.dtype, jnp.float32)
    np.testing.assert_allclose(np.asarray(i_flat[0, :8]), np.arange(8, dtype=np.float32) + 0.5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(j_flat[0, :8]), np.full((8,), 0.5, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(np.asarray(j_flat[0, ::8]), np.arange(6, dtype=np.float32) + 0.5, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(i_flat[0]), np.asarray(i_flat[2]))
    np.testing.assert_array_equal(np.asarray(j_flat[0]), np.asarray(j_flat[2]))

    ks = np.array([[500.0, 480.0, 4.0, 3.0]], dtype=np.float32)
    c2w = np.eye(4, dtype=np.float32)[None, :, :]
    rays_d = np.asarray(camera_lingbot.get_plucker_embeddings(c2w, ks, height=6, width=8, only_rays_d=True))
    dx = (np.asarray(i_flat[0]) - 4.0) / 500.0
    dy = (np.asarray(j_flat[0]) - 3.0) / 480.0
    dz = np.ones_like(dx)
    expected_d = np.stack([dx, dy, dz], axis=-1)
    expected_d = (expected_d / np.linalg.norm(expected_d, axis=-1, keepdims=True)).reshape(1, 6, 8, 3)
    self.assertLess(_max_abs_diff(rays_d, expected_d), 1e-6)

  def test_plucker_rays_and_latent_packing_cam_and_act_match_torch_ref(self):
    rng = np.random.default_rng(37)
    frame_num, lat_f, lat_h, lat_w = 13, 4, 6, 8
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], frame_num, axis=0)
    poses[:, :3, :3] = (
        Rotation.from_euler("xyz", rng.uniform(-0.5, 0.5, size=(frame_num, 3))).as_matrix().astype(np.float32)
    )
    poses[:, :3, 3] = np.cumsum(rng.uniform(-0.3, 0.5, size=(frame_num, 3)), axis=0).astype(np.float32)
    intrinsics = np.array([[512.5, 508.0, 416.0, 240.0]], dtype=np.float32)

    # Check cropped intrinsics transform explicitly.
    ks_crop_actual = camera_lingbot.get_ks_transformed(np.repeat(intrinsics, lat_f, axis=0), 480, 832, 60, 104, 48, 64)
    ks_crop_expected = _ref_get_ks_transformed(
        torch.from_numpy(np.repeat(intrinsics, lat_f, axis=0)), 480, 832, 60, 104, 48, 64
    ).numpy()
    self.assertLess(_max_abs_diff(ks_crop_actual, ks_crop_expected), 1e-5)

    # Full `cam` trajectory (6 channels -> 384 packed channels).
    traj_cam = camera_lingbot.prepare_camera_conditioning(
        poses=poses,
        intrinsics=intrinsics,
        frame_num=frame_num,
        lat_f=lat_f,
        lat_h=lat_h,
        lat_w=lat_w,
        height_org=480,
        width_org=832,
        batch_size=2,
    )
    ref_c2ws, ref_ks, ref_packed = _ref_prepare_camera_conditioning(
        poses=poses,
        intrinsics=intrinsics,
        frame_num=frame_num,
        lat_f=lat_f,
        lat_h=lat_h,
        lat_w=lat_w,
        height_org=480,
        width_org=832,
        batch_size=2,
    )
    self.assertEqual(traj_cam.plucker_packed.shape, (2, 384, lat_f, lat_h, lat_w))
    self.assertLess(_max_abs_diff(traj_cam.c2ws_infer, ref_c2ws), 1e-5)
    self.assertLess(_max_abs_diff(traj_cam.ks_transformed, ref_ks), 1e-5)
    self.assertLess(_max_abs_diff(traj_cam.plucker_packed, ref_packed.numpy()), 1e-5)

    # Verify apt2 raw rays_o (NO cross product): first 3 channels of unpacked Plucker equal translation!
    raw_plucker = np.asarray(camera_lingbot.get_plucker_embeddings(traj_cam.c2ws_infer, traj_cam.ks_transformed, 48, 64))
    expected_rays_o = np.broadcast_to(traj_cam.c2ws_infer[:, None, None, :3, 3], (lat_f, 48, 64, 3))
    self.assertLess(_max_abs_diff(raw_plucker[..., :3], expected_rays_o), 1e-6)

    # `act` trajectory (rays_d 3ch + WASD 4ch = 7ch -> 448 packed channels).
    wasd = rng.integers(0, 2, size=(frame_num, 4)).astype(np.float32)
    traj_act = camera_lingbot.prepare_camera_conditioning(
        poses=poses,
        intrinsics=intrinsics,
        frame_num=frame_num,
        lat_f=lat_f,
        lat_h=lat_h,
        lat_w=lat_w,
        wasd_action=wasd,
        batch_size=1,
    )
    _, _, ref_packed_act = _ref_prepare_camera_conditioning(
        poses=poses,
        intrinsics=intrinsics,
        frame_num=frame_num,
        lat_f=lat_f,
        lat_h=lat_h,
        lat_w=lat_w,
        wasd_action=wasd,
        batch_size=1,
    )
    self.assertEqual(traj_act.plucker_packed.shape, (1, 448, lat_f, lat_h, lat_w))
    self.assertLess(_max_abs_diff(traj_act.plucker_packed, ref_packed_act.numpy()), 1e-5)

  @parameterized.named_parameters(
      ("downsample_nondivisible", (37, 53), (24, 40)),
      ("upsample_nondivisible", (19, 29), (32, 48)),
      ("aspect_change", (48, 64), (32, 80)),
  )
  def test_bicubic_resize_matches_torch_interpolate_without_antialias(
      self, src_hw: tuple[int, int], dst_hw: tuple[int, int]
  ):
    rng = np.random.default_rng(41)
    yy, xx = np.meshgrid(
        np.linspace(-3.0, 3.0, src_hw[0], dtype=np.float32),
        np.linspace(-3.0, 3.0, src_hw[1], dtype=np.float32),
        indexing="ij",
    )
    checker = (-1.0) ** (np.arange(src_hw[0])[:, None] + np.arange(src_hw[1])[None, :])
    high_freq = np.stack(
        [np.sin(5.0 * xx) * np.cos(4.0 * yy), checker, rng.uniform(-1.0, 1.0, size=src_hw)], axis=0
    ).astype(np.float32)

    actual = np.asarray(camera_lingbot.resize_bicubic_torch_compat(high_freq, dst_hw), dtype=np.float32)
    expected = _ref_bicubic_resize(high_freq, dst_hw)
    self.assertEqual(actual.shape, (3, dst_hw[0], dst_hw[1]))
    self.assertLess(_max_abs_diff(actual, expected), 1e-5)

    # Negative control: JAX's default `jax.image.resize(..., method="bicubic")` uses Keys a=-0.5 != PyTorch a=-0.75.
    jax_default_bicubic = np.asarray(
        jax.image.resize(jnp.asarray(high_freq), (3, dst_hw[0], dst_hw[1]), method="bicubic")
    )
    self.assertGreater(_max_abs_diff(jax_default_bicubic, expected), 1e-3)

  def test_flow_match_lingbot_scheduler_exact_quantized_argmin_sigmas(self):
    sched = FlowMatchLingBotScheduler()
    sched.set_timesteps(num_train_timesteps=1000, shift=10.0, timesteps_index=(0, 179, 358, 679))

    ref_sched = _RefFlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1.0)
    ref_sched.set_timesteps(1000, shift=10.0)
    ref_step_ts = ref_sched.timesteps[[0, 179, 358, 679]].numpy()

    np.testing.assert_array_equal(
        np.asarray(sched.timesteps, dtype=np.int64), np.array([999, 978, 947, 825], dtype=np.int64)
    )
    np.testing.assert_array_equal(np.asarray(sched.timesteps, dtype=np.int64), ref_step_ts)

    expected_argmin_sigmas = [0.99989992, 0.97897100, 0.94790888, 0.82585257]
    for t_val, exp_sigma in zip([999, 978, 947, 825], expected_argmin_sigmas):
      got_sigma = float(np.asarray(sched.sigma_for_timestep(t_val)))
      self.assertLess(abs(got_sigma - exp_sigma), 1e-6)

    rng = np.random.default_rng(53)
    xt = rng.standard_normal((2, 16, 3, 4, 6), dtype=np.float32)
    flow_pred = rng.standard_normal((2, 16, 3, 4, 6), dtype=np.float32)
    eps = rng.standard_normal((2, 16, 3, 4, 6), dtype=np.float32)

    for step_i, t_val in enumerate([999, 978, 947, 825]):
      x0_actual = np.asarray(sched.convert_flow_pred_to_x0(jnp.asarray(flow_pred), jnp.asarray(xt), t_val))
      x0_expected = _ref_convert_flow_pred_to_x0(
          torch.from_numpy(flow_pred), torch.from_numpy(xt), t_val, ref_sched
      ).numpy()
      self.assertLess(_max_abs_diff(x0_actual, x0_expected), 1e-5)

      if step_i < 3:
        next_t = [999, 978, 947, 825][step_i + 1]
        noisy_actual = np.asarray(sched.add_noise(jnp.asarray(x0_actual), jnp.asarray(eps), next_t))
        noisy_expected = ref_sched.add_noise(torch.from_numpy(x0_expected), torch.from_numpy(eps), next_t).numpy()
        self.assertLess(_max_abs_diff(noisy_actual, noisy_expected), 1e-5)


# -----------------------------------------------------------------------------
# 3.b Single-Block & Multi-Layer Forward Pass Parity + PerturbSpec Controls
# -----------------------------------------------------------------------------


def _build_converted_lingbot_pair(
    *,
    num_layers: int = 3,
    control_type: str = "cam",
    local_attn_size: int = -1,
    sink_size: int = 0,
    scan_layers: bool = True,
    seed: int = 101,
) -> tuple[_RefWanModelFast, transformer_lingbot.LingBotModel, dict[str, Any]]:
  """Constructs weight-matched PyTorch and Flax NNX `LingBotModel` instances."""
  ref_model = _RefWanModelFast(
      model_type="i2v",
      control_type=control_type,
      patch_size=(1, 2, 2),
      text_len=16,
      in_dim=36,
      dim=64,
      ffn_dim=128,
      freq_dim=32,
      text_dim=32,
      out_dim=16,
      num_heads=4,
      num_layers=num_layers,
      local_attn_size=local_attn_size,
      sink_size=sink_size,
      rope_max_seq_len=128,
  ).eval()
  _randomize_all_torch_params(ref_model, seed=seed)
  state, init_cfg = _convert_dit_state_via_param_mapping(
      ref_model.state_dict(), ref_model.hf_config_dict(), scan_layers=scan_layers
  )

  nnx_kwargs = dict(init_cfg)
  nnx_kwargs.pop("scan_layers", None)
  jax_model = transformer_lingbot.LingBotModel(
      **nnx_kwargs,
      scan_layers=scan_layers,
      dtype=jnp.float32,
      weights_dtype=jnp.float32,
      precision=jax.lax.Precision.HIGHEST,
      attention="dot_product",
      rngs=nnx.Rngs(0),
  )
  _load_state_into_nnx(jax_model, state)
  return ref_model, jax_model, state


class LingBotForwardParityTest(parameterized.TestCase):
  """Acceptance Criterion 3.b: Single-block & multi-layer forward parity (< 1e-4, cos > 0.99999) + PerturbSpec."""

  @parameterized.named_parameters(
      ("single_block_cam", 1, "cam"),
      ("multilayer_cam", 3, "cam"),
      ("multilayer_act", 2, "act"),
  )
  def test_single_and_multilayer_forward_parity_cam_and_act(self, num_layers: int, control_type: str):
    ref_model, jax_model, _ = _build_converted_lingbot_pair(
        num_layers=num_layers, control_type=control_type, scan_layers=True, seed=100 + num_layers
    )
    rng = np.random.default_rng(200 + num_layers)
    b, f_lat, lat_h, lat_w = 2, 3, 4, 6
    cam_ch = 384 if control_type == "cam" else 448
    x_np = rng.standard_normal((b, 16, f_lat, lat_h, lat_w), dtype=np.float32)
    cond_np = rng.standard_normal((b, 20, f_lat, lat_h, lat_w), dtype=np.float32)
    cam_np = rng.standard_normal((b, cam_ch, f_lat, lat_h, lat_w), dtype=np.float32)
    txt_np = rng.standard_normal((b, 9, 32), dtype=np.float32)
    t_np = np.array([999.0, 825.0], dtype=np.float32)

    with torch.no_grad():
      expected = ref_model(
          torch.from_numpy(x_np),
          torch.from_numpy(t_np),
          torch.from_numpy(txt_np),
          condition=torch.from_numpy(cond_np),
          c2ws_plucker_emb=torch.from_numpy(cam_np),
      ).numpy()

    @nnx.jit
    def _fwd(m, x_in, t_in, txt_in, cond_in, cam_in):
      return m(x_in, t_in, txt_in, condition=cond_in, c2ws_plucker_emb=cam_in)

    with jax.default_matmul_precision("float32"):
      actual = np.asarray(
          _fwd(
              jax_model,
              jnp.asarray(x_np),
              jnp.asarray(t_np),
              jnp.asarray(txt_np),
              jnp.asarray(cond_np),
              jnp.asarray(cam_np),
          )
      )

    self.assertLess(_max_abs_diff(actual, expected), 1e-4)
    self.assertGreater(_cosine_similarity(actual, expected), 0.99999)

  def test_forward_parity_without_camera_and_2d_timesteps(self):
    ref_model, jax_model, _ = _build_converted_lingbot_pair(num_layers=2, control_type="cam", scan_layers=True, seed=303)
    rng = np.random.default_rng(304)
    b, f_lat, lat_h, lat_w = 2, 2, 4, 4
    l_tok = f_lat * (lat_h // 2) * (lat_w // 2)
    x_np = rng.standard_normal((b, 36, f_lat, lat_h, lat_w), dtype=np.float32)
    txt_np = rng.standard_normal((b, 16, 32), dtype=np.float32)
    t_2d = rng.uniform(0.0, 1000.0, size=(b, l_tok)).astype(np.float32)

    with torch.no_grad():
      expected = ref_model(
          torch.from_numpy(x_np),
          torch.from_numpy(t_2d),
          torch.from_numpy(txt_np),
          condition=None,
          c2ws_plucker_emb=None,
      ).numpy()

    @nnx.jit
    def _fwd_no_cam(m, x_in, t_in, txt_in):
      return m(x_in, t_in, txt_in, condition=None, c2ws_plucker_emb=None)

    with jax.default_matmul_precision("float32"):
      actual = np.asarray(_fwd_no_cam(jax_model, jnp.asarray(x_np), jnp.asarray(t_2d), jnp.asarray(txt_np)))

    self.assertLess(_max_abs_diff(actual, expected), 1e-4)
    self.assertGreater(_cosine_similarity(actual, expected), 0.99999)

  def test_perturb_spec_negative_controls_catch_every_branch(self):
    """PerturbSpec negative controls: perturbing any zero-init-prone branch MUST break parity (> 1e-2)."""

    @dataclasses.dataclass(frozen=True)
    class PerturbSpec:
      name: str
      mutate_fn: Any

    ref_model, jax_model, base_state = _build_converted_lingbot_pair(
        num_layers=2, control_type="cam", scan_layers=True, seed=409
    )
    rng = np.random.default_rng(410)
    x_np = rng.standard_normal((1, 16, 2, 4, 4), dtype=np.float32)
    cond_np = rng.standard_normal((1, 20, 2, 4, 4), dtype=np.float32)
    cam_np = rng.standard_normal((1, 384, 2, 4, 4), dtype=np.float32)
    txt_np = rng.standard_normal((1, 7, 32), dtype=np.float32)
    t_np = np.array([947.0], dtype=np.float32)

    with torch.no_grad():
      expected = ref_model(
          torch.from_numpy(x_np),
          torch.from_numpy(t_np),
          torch.from_numpy(txt_np),
          condition=torch.from_numpy(cond_np),
          c2ws_plucker_emb=torch.from_numpy(cam_np),
      ).numpy()

    flat_base = {"-".join(map(str, p)): np.array(v, copy=True) for p, v in flatten_dict(base_state).items()}
    x_j, t_j, txt_j, cond_j, cam_j = (
        jnp.asarray(x_np),
        jnp.asarray(t_np),
        jnp.asarray(txt_np),
        jnp.asarray(cond_np),
        jnp.asarray(cam_np),
    )

    @nnx.jit
    def _fwd_cam(m, x_in, t_in, txt_in, cond_in, cam_in):
      return m(x_in, t_in, txt_in, condition=cond_in, c2ws_plucker_emb=cam_in)

    @nnx.jit
    def _fwd_nocam(m, x_in, t_in, txt_in, cond_in):
      return m(x_in, t_in, txt_in, condition=cond_in, c2ws_plucker_emb=None)

    def _run_with_mutated_key(target_key: str, delta: float) -> np.ndarray:
      mutated_flat = {tuple(k.split("-")): (v + delta if k == target_key else v) for k, v in flat_base.items()}
      self.assertIn(target_key, flat_base)
      _load_state_into_nnx(jax_model, unflatten_dict(mutated_flat))
      with jax.default_matmul_precision("float32"):
        out = np.asarray(_fwd_cam(jax_model, x_j, t_j, txt_j, cond_j, cam_j))
      _load_state_into_nnx(jax_model, base_state)
      return out

    specs = [
        PerturbSpec("c2ws_hidden_states_layer2", lambda: _run_with_mutated_key("c2ws_hidden_states_layer2-bias", 1.5)),
        PerturbSpec("cam_injector_layer2", lambda: _run_with_mutated_key("blocks-cam_injector_layer2-bias", 1.5)),
        PerturbSpec("cam_scale_layer", lambda: _run_with_mutated_key("blocks-cam_scale_layer-bias", 1.5)),
        PerturbSpec("cam_shift_layer", lambda: _run_with_mutated_key("blocks-cam_shift_layer-bias", 1.5)),
        PerturbSpec("block_modulation", lambda: _run_with_mutated_key("blocks-modulation", 1.5)),
        PerturbSpec("norm3_bias", lambda: _run_with_mutated_key("blocks-norm3-layer_norm-bias", 1.5)),
        PerturbSpec("head_modulation", lambda: _run_with_mutated_key("head-modulation", 1.5)),
        PerturbSpec(
            "camera_input_dropped",
            lambda: np.asarray(_fwd_nocam(jax_model, x_j, t_j, txt_j, cond_j)),
        ),
    ]
    for spec in specs:
      perturbed = spec.mutate_fn()
      self.assertGreater(_max_abs_diff(perturbed, expected), 1e-2, f"PerturbSpec {spec.name} failed to affect output")


# -----------------------------------------------------------------------------
# 3.c `scan_layers=True` vs `scan_layers=False` & M3 Conformance (< 1e-5)
# -----------------------------------------------------------------------------


class LingBotScanAndConformanceTest(absltest.TestCase):
  """Acceptance Criterion 3.c: scan_layers=True vs False (< 1e-5) + M3 conformance checks."""

  def test_scan_vs_unscanned_converted_forward_and_kv_cache_parity(self):
    _, model_scan, _ = _build_converted_lingbot_pair(num_layers=3, scan_layers=True, seed=501)
    _, model_unscan, _ = _build_converted_lingbot_pair(num_layers=3, scan_layers=False, seed=501)

    rng = np.random.default_rng(502)
    x_np = rng.standard_normal((1, 16, 4, 4, 4), dtype=np.float32)
    cond_np = rng.standard_normal((1, 20, 4, 4, 4), dtype=np.float32)
    cam_np = rng.standard_normal((1, 384, 4, 4, 4), dtype=np.float32)
    txt_np = rng.standard_normal((1, 10, 32), dtype=np.float32)
    t_np = np.array([978.0], dtype=np.float32)

    @nnx.jit
    def _fwd(m, x_in, t_in, txt_in, cond_in, cam_in):
      return m(x_in, t_in, txt_in, condition=cond_in, c2ws_plucker_emb=cam_in)

    @nnx.jit
    def _fwd_cached(m, x_in, t_in, txt_in, cond_in, cam_in, kv_in, cx_in, start_i32):
      return m(
          x_in,
          t_in,
          txt_in,
          condition=cond_in,
          c2ws_plucker_emb=cam_in,
          kv_cache=kv_in,
          crossattn_cache=cx_in,
          current_start=start_i32,
      )

    with jax.default_matmul_precision("float32"):
      out_scan = np.asarray(
          _fwd(
              model_scan,
              jnp.asarray(x_np),
              jnp.asarray(t_np),
              jnp.asarray(txt_np),
              jnp.asarray(cond_np),
              jnp.asarray(cam_np),
          )
      )
      out_unscan = np.asarray(
          _fwd(
              model_unscan,
              jnp.asarray(x_np),
              jnp.asarray(t_np),
              jnp.asarray(txt_np),
              jnp.asarray(cond_np),
              jnp.asarray(cam_np),
          )
      )
    self.assertLess(_max_abs_diff(out_scan, out_unscan), 1e-5)

    # Multi-chunk KV-cached rollout parity between scanned and unscanned models.
    kv_scan = transformer_lingbot.LingBotKVCache.init(3, 1, 16, 4, 16, dtype=jnp.float32)
    cx_scan = transformer_lingbot.LingBotCrossAttnCache.init(3, 1, 16, 4, 16, dtype=jnp.float32)
    kv_unscan = transformer_lingbot.LingBotKVCache.init(3, 1, 16, 4, 16, dtype=jnp.float32)
    cx_unscan = transformer_lingbot.LingBotCrossAttnCache.init(3, 1, 16, 4, 16, dtype=jnp.float32)

    with jax.default_matmul_precision("float32"):
      for chunk_id in range(2):
        f0, f1 = chunk_id * 2, (chunk_id + 1) * 2
        cur_start = jnp.asarray(chunk_id * 8, dtype=jnp.int32)
        c_scan, kv_scan, cx_scan = _fwd_cached(
            model_scan,
            jnp.asarray(x_np[:, :, f0:f1]),
            jnp.asarray(t_np),
            jnp.asarray(txt_np),
            jnp.asarray(cond_np[:, :, f0:f1]),
            jnp.asarray(cam_np[:, :, f0:f1]),
            kv_scan,
            cx_scan,
            cur_start,
        )
        c_unscan, kv_unscan, cx_unscan = _fwd_cached(
            model_unscan,
            jnp.asarray(x_np[:, :, f0:f1]),
            jnp.asarray(t_np),
            jnp.asarray(txt_np),
            jnp.asarray(cond_np[:, :, f0:f1]),
            jnp.asarray(cam_np[:, :, f0:f1]),
            kv_unscan,
            cx_unscan,
            cur_start,
        )
        self.assertLess(_max_abs_diff(c_scan, c_unscan), 1e-5)
        self.assertLess(_max_abs_diff(kv_scan.k, kv_unscan.k), 1e-5)
        self.assertLess(_max_abs_diff(kv_scan.v, kv_unscan.v), 1e-5)

  def test_m3_conformance_rngs_and_state_purity(self):
    with self.assertRaises((ValueError, TypeError)):
      transformer_lingbot.LingBotModel(  # pytype: disable=wrong-arg-types
          dim=64, ffn_dim=128, num_heads=4, num_layers=2, rngs=None
      )

    _, model, _ = _build_converted_lingbot_pair(num_layers=2, scan_layers=True, seed=521)
    before_non_param = flatten_dict(nnx.state(model, nnx.Not(nnx.Param)).to_pure_dict())

    rng = np.random.default_rng(522)
    x = jnp.asarray(rng.standard_normal((1, 16, 2, 4, 4), dtype=np.float32))
    cond = jnp.asarray(rng.standard_normal((1, 20, 2, 4, 4), dtype=np.float32))
    cam = jnp.asarray(rng.standard_normal((1, 384, 2, 4, 4), dtype=np.float32))
    txt = jnp.asarray(rng.standard_normal((1, 6, 32), dtype=np.float32))
    t = jnp.array([947.0], dtype=np.float32)

    @nnx.jit
    def _fwd(m):
      return m(x, t, txt, condition=cond, c2ws_plucker_emb=cam)

    _ = _fwd(model)
    after_non_param = flatten_dict(nnx.state(model, nnx.Not(nnx.Param)).to_pure_dict())
    self.assertEqual(set(before_non_param.keys()), set(after_non_param.keys()))
    for path, val in before_non_param.items():
      if isinstance(val, (np.ndarray, jax.Array)):
        np.testing.assert_array_equal(np.asarray(val), np.asarray(after_non_param[path]))


# -----------------------------------------------------------------------------
# 3.d Chunked Causal KV-Cache Rollout (Unbounded + Rolling Sink Eviction) (< 1e-5)
# -----------------------------------------------------------------------------


def _build_rolling_sink_mask(
    num_chunks: int,
    chunk_frames: int,
    frame_seqlen: int,
    local_attn_frames: int,
    sink_frames: int,
) -> torch.Tensor:
  """Constructs exact (L_total, L_total) boolean causal/rolling-sink mask for teacher-forced verification."""
  total_frames = num_chunks * chunk_frames
  total_tokens = total_frames * frame_seqlen
  mask = torch.zeros((total_tokens, total_tokens), dtype=torch.bool)
  active_frames: list[int] = []
  for c in range(num_chunks):
    new_frames = list(range(c * chunk_frames, (c + 1) * chunk_frames))
    if local_attn_frames == -1 or (len(active_frames) + len(new_frames) <= local_attn_frames):
      active_frames = active_frames + new_frames
    else:
      num_evicted = len(active_frames) + len(new_frames) - local_attn_frames
      active_frames = active_frames[:sink_frames] + active_frames[sink_frames + num_evicted :] + new_frames
    q0 = c * chunk_frames * frame_seqlen
    q1 = (c + 1) * chunk_frames * frame_seqlen
    for kf in active_frames:
      k0, k1 = kf * frame_seqlen, (kf + 1) * frame_seqlen
      mask[q0:q1, k0:k1] = True
  return mask


class LingBotKVCacheRolloutParityTest(absltest.TestCase):
  """Acceptance Criterion 3.d: Unbounded & rolling-sink KV-cache rollout vs teacher-forced & PyTorch (< 1e-5)."""

  def test_unbounded_kv_rollout_matches_teacher_forced_and_torch(self):
    ref_model, jax_model, _ = _build_converted_lingbot_pair(
        num_layers=3, local_attn_size=-1, sink_size=0, scan_layers=True, seed=601
    )
    rng = np.random.default_rng(602)
    num_chunks, chunk_size, lat_h, lat_w = 3, 2, 4, 4
    total_f = num_chunks * chunk_size
    frame_seqlen = (lat_h // 2) * (lat_w // 2)
    kv_size = total_f * frame_seqlen

    x_full = rng.standard_normal((1, 16, total_f, lat_h, lat_w), dtype=np.float32)
    cond_full = rng.standard_normal((1, 20, total_f, lat_h, lat_w), dtype=np.float32)
    cam_full = rng.standard_normal((1, 384, total_f, lat_h, lat_w), dtype=np.float32)
    txt = rng.standard_normal((1, 9, 32), dtype=np.float32)
    t_arr = np.array([947.0], dtype=np.float32)

    # 1) Teacher-forced full-sequence block-causal forward pass.
    tf_mask = _build_rolling_sink_mask(num_chunks, chunk_size, frame_seqlen, local_attn_frames=-1, sink_frames=0)
    with torch.no_grad():
      tf_expected = ref_model(
          torch.from_numpy(x_full),
          torch.from_numpy(t_arr),
          torch.from_numpy(txt),
          condition=torch.from_numpy(cond_full),
          c2ws_plucker_emb=torch.from_numpy(cam_full),
          attn_mask=tf_mask,
      ).numpy()

    # 2) PyTorch KV-cache chunked rollout.
    ref_kv, ref_cross = ref_model.init_caches(batch_size=1, kv_cache_size=kv_size)
    torch_chunks = []
    with torch.no_grad():
      for c in range(num_chunks):
        f0, f1 = c * chunk_size, (c + 1) * chunk_size
        out_c = ref_model(
            torch.from_numpy(x_full[:, :, f0:f1]),
            torch.from_numpy(t_arr),
            torch.from_numpy(txt),
            condition=torch.from_numpy(cond_full[:, :, f0:f1]),
            c2ws_plucker_emb=torch.from_numpy(cam_full[:, :, f0:f1]),
            kv_cache=ref_kv,
            crossattn_cache=ref_cross,
            current_start=c * chunk_size * frame_seqlen,
            max_attention_size=kv_size,
        ).numpy()
        torch_chunks.append(out_c)
    torch_rollout = np.concatenate(torch_chunks, axis=2)
    self.assertLess(_max_abs_diff(torch_rollout, tf_expected), 1e-5)

    # 3) JAX static-shape JIT KV-cache rollout (verify <= 2 compiles across chunks; <= 1 after crossattn init).
    graphdef, params, non_params = nnx.split(jax_model, nnx.Param, ...)

    @jax.jit
    def jit_step(p, np_state, x_c, t_c, txt_c, cond_c, cam_c, kv, cx, cur_start):
      m = nnx.merge(graphdef, p, np_state)
      return m(
          x_c,
          t_c,
          txt_c,
          condition=cond_c,
          c2ws_plucker_emb=cam_c,
          kv_cache=kv,
          crossattn_cache=cx,
          current_start=cur_start,
          max_attention_size=kv_size,
      )

    jax_kv = transformer_lingbot.LingBotKVCache.init(3, 1, kv_size, 4, 16, dtype=jnp.float32)
    jax_cx = transformer_lingbot.LingBotCrossAttnCache.init(3, 1, 16, 4, 16, dtype=jnp.float32)
    jax_chunks = []
    with jax.default_matmul_precision("float32"):
      for c in range(num_chunks):
        f0, f1 = c * chunk_size, (c + 1) * chunk_size
        out_c, jax_kv, jax_cx = jit_step(
            params,
            non_params,
            jnp.asarray(x_full[:, :, f0:f1]),
            jnp.asarray(t_arr),
            jnp.asarray(txt),
            jnp.asarray(cond_full[:, :, f0:f1]),
            jnp.asarray(cam_full[:, :, f0:f1]),
            jax_kv,
            jax_cx,
            jnp.asarray(c * chunk_size * frame_seqlen, dtype=jnp.int32),
        )
        jax_chunks.append(np.asarray(out_c))
        if c == 1:
          compiles_after_c1 = jit_step._cache_size()  # pylint: disable=protected-access
        elif c == 2:
          self.assertEqual(jit_step._cache_size(), compiles_after_c1)  # pylint: disable=protected-access

    jax_rollout = np.concatenate(jax_chunks, axis=2)
    self.assertLess(_max_abs_diff(jax_rollout, tf_expected), 1e-5)
    self.assertLess(_max_abs_diff(jax_rollout, torch_rollout), 1e-5)

  def test_rolling_sink_kv_eviction_jit_matches_teacher_forced_and_torch(self):
    local_attn_size, sink_size, chunk_size, num_chunks = 5, 2, 2, 4
    lat_h, lat_w = 4, 4
    frame_seqlen = (lat_h // 2) * (lat_w // 2)
    total_f = num_chunks * chunk_size
    kv_size = local_attn_size * frame_seqlen
    sink_tokens = sink_size * frame_seqlen

    ref_model, jax_model, _ = _build_converted_lingbot_pair(
        num_layers=2, local_attn_size=local_attn_size, sink_size=sink_size, scan_layers=True, seed=611
    )
    rng = np.random.default_rng(612)
    x_full = rng.standard_normal((1, 16, total_f, lat_h, lat_w), dtype=np.float32)
    cond_full = rng.standard_normal((1, 20, total_f, lat_h, lat_w), dtype=np.float32)
    cam_full = rng.standard_normal((1, 384, total_f, lat_h, lat_w), dtype=np.float32)
    txt = rng.standard_normal((1, 7, 32), dtype=np.float32)
    t_arr = np.array([825.0], dtype=np.float32)

    tf_mask = _build_rolling_sink_mask(
        num_chunks, chunk_size, frame_seqlen, local_attn_frames=local_attn_size, sink_frames=sink_size
    )
    with torch.no_grad():
      tf_expected = ref_model(
          torch.from_numpy(x_full),
          torch.from_numpy(t_arr),
          torch.from_numpy(txt),
          condition=torch.from_numpy(cond_full),
          c2ws_plucker_emb=torch.from_numpy(cam_full),
          attn_mask=tf_mask,
      ).numpy()

    ref_kv, ref_cross = ref_model.init_caches(batch_size=1, kv_cache_size=kv_size)
    torch_chunks = []
    with torch.no_grad():
      for c in range(num_chunks):
        f0, f1 = c * chunk_size, (c + 1) * chunk_size
        out_c = ref_model(
            torch.from_numpy(x_full[:, :, f0:f1]),
            torch.from_numpy(t_arr),
            torch.from_numpy(txt),
            condition=torch.from_numpy(cond_full[:, :, f0:f1]),
            c2ws_plucker_emb=torch.from_numpy(cam_full[:, :, f0:f1]),
            kv_cache=ref_kv,
            crossattn_cache=ref_cross,
            current_start=c * chunk_size * frame_seqlen,
            max_attention_size=kv_size,
        ).numpy()
        torch_chunks.append(out_c)
    torch_rollout = np.concatenate(torch_chunks, axis=2)
    self.assertLess(_max_abs_diff(torch_rollout, tf_expected), 1e-5)

    graphdef, params, non_params = nnx.split(jax_model, nnx.Param, ...)

    @jax.jit
    def jit_step(p, np_state, x_c, t_c, txt_c, cond_c, cam_c, kv, cx, cur_start):
      m = nnx.merge(graphdef, p, np_state)
      return m(
          x_c,
          t_c,
          txt_c,
          condition=cond_c,
          c2ws_plucker_emb=cam_c,
          kv_cache=kv,
          crossattn_cache=cx,
          current_start=cur_start,
          max_attention_size=kv_size,
      )

    jax_kv = transformer_lingbot.LingBotKVCache.init(2, 1, kv_size, 4, 16, dtype=jnp.float32)
    jax_cx = transformer_lingbot.LingBotCrossAttnCache.init(2, 1, 16, 4, 16, dtype=jnp.float32)
    jax_chunks = []
    sink_k_ref = None
    sink_v_ref = None
    kv_before_last = None

    with jax.default_matmul_precision("float32"):
      for c in range(num_chunks):
        if c == num_chunks - 1:
          kv_before_last = jax_kv
        f0, f1 = c * chunk_size, (c + 1) * chunk_size
        out_c, jax_kv, jax_cx = jit_step(
            params,
            non_params,
            jnp.asarray(x_full[:, :, f0:f1]),
            jnp.asarray(t_arr),
            jnp.asarray(txt),
            jnp.asarray(cond_full[:, :, f0:f1]),
            jnp.asarray(cam_full[:, :, f0:f1]),
            jax_kv,
            jax_cx,
            jnp.asarray(c * chunk_size * frame_seqlen, dtype=jnp.int32),
        )
        jax_chunks.append(np.asarray(out_c))
        if c == 0:
          sink_k_ref = np.array(jax_kv.k[:, :, :sink_tokens], copy=True)
          sink_v_ref = np.array(jax_kv.v[:, :, :sink_tokens], copy=True)
        else:
          # Sink tokens must remain bit-for-bit identical across all rolling evictions!
          self.assertEqual(_max_abs_diff(jax_kv.k[:, :, :sink_tokens], sink_k_ref), 0.0)
          self.assertEqual(_max_abs_diff(jax_kv.v[:, :, :sink_tokens], sink_v_ref), 0.0)

      # Negative control: wrong non-monotonic RoPE `current_start=0` on chunk 3 must diverge!
      wrong_rope_out, _, _ = jit_step(
          params,
          non_params,
          jnp.asarray(x_full[:, :, 6:8]),
          jnp.asarray(t_arr),
          jnp.asarray(txt),
          jnp.asarray(cond_full[:, :, 6:8]),
          jnp.asarray(cam_full[:, :, 6:8]),
          kv_before_last,
          jax_cx,
          jnp.asarray(0, dtype=jnp.int32),
      )
      self.assertGreater(_max_abs_diff(wrong_rope_out, jax_chunks[-1]), 1e-3)

    jax_rollout = np.concatenate(jax_chunks, axis=2)
    self.assertEqual(int(jax_kv.local_end_index), kv_size)
    self.assertEqual(int(jax_kv.global_end_index), total_f * frame_seqlen)
    self.assertLess(_max_abs_diff(jax_rollout, tf_expected), 1e-5)
    self.assertLess(_max_abs_diff(jax_rollout, torch_rollout), 1e-5)

  def test_multistep_chunk_overwrite_and_t0_clean_commit_matches_torch(self):
    local_attn_size, sink_size, chunk_size, num_chunks = 3, 1, 2, 2
    lat_h, lat_w = 4, 4
    frame_seqlen = (lat_h // 2) * (lat_w // 2)
    kv_size = local_attn_size * frame_seqlen

    ref_model, jax_model, _ = _build_converted_lingbot_pair(
        num_layers=2, local_attn_size=local_attn_size, sink_size=sink_size, scan_layers=True, seed=621
    )
    rng = np.random.default_rng(622)
    cond = rng.standard_normal((1, 20, 4, lat_h, lat_w), dtype=np.float32)
    cam = rng.standard_normal((1, 384, 4, lat_h, lat_w), dtype=np.float32)
    txt = rng.standard_normal((1, 6, 32), dtype=np.float32)
    step_inputs = rng.standard_normal((num_chunks, 4, 1, 16, chunk_size, lat_h, lat_w), dtype=np.float32)
    clean_x0 = rng.standard_normal((num_chunks, 1, 16, chunk_size, lat_h, lat_w), dtype=np.float32)
    step_ts = [999.0, 978.0, 947.0, 825.0]

    ref_kv, ref_cx = ref_model.init_caches(batch_size=1, kv_cache_size=kv_size)
    jax_kv = transformer_lingbot.LingBotKVCache.init(2, 1, kv_size, 4, 16, dtype=jnp.float32)
    jax_cx = transformer_lingbot.LingBotCrossAttnCache.init(2, 1, 16, 4, 16, dtype=jnp.float32)

    @nnx.jit
    def _rollout_step(m, x_in, t_in, txt_in, cond_in, cam_in, kv_in, cx_in, start_i32):
      return m(
          x_in,
          t_in,
          txt_in,
          condition=cond_in,
          c2ws_plucker_emb=cam_in,
          kv_cache=kv_in,
          crossattn_cache=cx_in,
          current_start=start_i32,
          max_attention_size=kv_size,
      )

    clean_c1_step0_out = None
    committed_k_c0 = None
    kv_without_t0_commit = None
    txt_j = jnp.asarray(txt)
    with torch.no_grad(), jax.default_matmul_precision("float32"):
      for c in range(num_chunks):
        f0, f1 = c * chunk_size, (c + 1) * chunk_size
        cur_start = c * chunk_size * frame_seqlen
        cur_start_j = jnp.asarray(cur_start, dtype=jnp.int32)
        cond_c_j = jnp.asarray(cond[:, :, f0:f1])
        cam_c_j = jnp.asarray(cam[:, :, f0:f1])
        for s_idx, t_val in enumerate(step_ts):
          x_step = step_inputs[c, s_idx]
          exp_out = ref_model(
              torch.from_numpy(x_step),
              torch.tensor([t_val], dtype=torch.float32),
              torch.from_numpy(txt),
              condition=torch.from_numpy(cond[:, :, f0:f1]),
              c2ws_plucker_emb=torch.from_numpy(cam[:, :, f0:f1]),
              kv_cache=ref_kv,
              crossattn_cache=ref_cx,
              current_start=cur_start,
              max_attention_size=kv_size,
          ).numpy()
          act_out, jax_kv, jax_cx = _rollout_step(
              jax_model,
              jnp.asarray(x_step),
              jnp.array([t_val], dtype=jnp.float32),
              txt_j,
              cond_c_j,
              cam_c_j,
              jax_kv,
              jax_cx,
              cur_start_j,
          )
          self.assertLess(_max_abs_diff(act_out, exp_out), 1e-5)
          if c == 1 and s_idx == 0:
            clean_c1_step0_out = np.asarray(act_out).copy()

        if c == 0:
          kv_without_t0_commit = jax_kv

        # Mandatory t=0 clean KV commit at same `current_start`.
        _ = ref_model(
            torch.from_numpy(clean_x0[c]),
            torch.tensor([0.0], dtype=torch.float32),
            torch.from_numpy(txt),
            condition=torch.from_numpy(cond[:, :, f0:f1]),
            c2ws_plucker_emb=torch.from_numpy(cam[:, :, f0:f1]),
            kv_cache=ref_kv,
            crossattn_cache=ref_cx,
            current_start=cur_start,
            max_attention_size=kv_size,
        )
        _, jax_kv, jax_cx = _rollout_step(
            jax_model,
            jnp.asarray(clean_x0[c]),
            jnp.array([0.0], dtype=jnp.float32),
            txt_j,
            cond_c_j,
            cam_c_j,
            jax_kv,
            jax_cx,
            cur_start_j,
        )
        if c == 0:
          committed_k_c0 = np.asarray(jax_kv.k)[:, :, : chunk_size * frame_seqlen].copy()

      # Negative control: skipping t=0 commit on chunk 0 alters both chunk-0 KV cache and chunk-1 step-0 prediction!
      stale_out, _, _ = _rollout_step(
          jax_model,
          jnp.asarray(step_inputs[1, 0]),
          jnp.array([999.0], dtype=jnp.float32),
          txt_j,
          jnp.asarray(cond[:, :, 2:4]),
          jnp.asarray(cam[:, :, 2:4]),
          kv_without_t0_commit,
          jax_cx,
          jnp.asarray(chunk_size * frame_seqlen, dtype=jnp.int32),
      )
      uncommitted_k_c0 = np.asarray(kv_without_t0_commit.k)[:, :, : chunk_size * frame_seqlen]
      self.assertGreater(_max_abs_diff(uncommitted_k_c0, committed_k_c0), 1e-2)
      self.assertGreater(_max_abs_diff(stale_out, clean_c1_step0_out), 1e-3)

  def test_causal_self_attention_sink_size_validation(self):
    attn_global = transformer_lingbot.CausalWanSelfAttention(
        dim=32, num_heads=4, local_attn_size=-1, sink_size=0, rngs=nnx.Rngs(0)
    )
    self.assertEqual((attn_global.local_attn_size, attn_global.sink_size), (-1, 0))

    attn_local = transformer_lingbot.CausalWanSelfAttention(
        dim=32, num_heads=4, local_attn_size=6, sink_size=1, rngs=nnx.Rngs(0)
    )
    self.assertEqual((attn_local.local_attn_size, attn_local.sink_size), (6, 1))

    for bad_local, bad_sink in ((6, 6), (6, 8), (6, -1), (-1, -1), (0, 0)):
      with self.subTest(local_attn_size=bad_local, sink_size=bad_sink):
        with self.assertRaises(ValueError):
          transformer_lingbot.CausalWanSelfAttention(
              dim=32,
              num_heads=4,
              local_attn_size=bad_local,
              sink_size=bad_sink,
              rngs=nnx.Rngs(0),
          )


# -----------------------------------------------------------------------------
# 3.e End-to-End Pipeline Parity + Dual-Expert + 4-Device CPU Sharding
# -----------------------------------------------------------------------------


class LingBotEndToEndPipelineAndShardingTest(absltest.TestCase):
  """Acceptance Criterion 3.e: End-to-end pipeline parity (< 1e-4, cos > 0.99999) + 4-device sharding (< 1e-5)."""

  def _create_mini_ecosystem(self, root_dir: str, dual_expert: bool = False):
    """Creates tiny matched DiT, UMT5, tokenizer, and VAE checkpoint artifacts for pipeline parity."""
    dit_low = _RefWanModelFast(
        model_type="i2v",
        control_type="cam",
        patch_size=(1, 2, 2),
        text_len=16,
        in_dim=36,
        dim=64,
        ffn_dim=128,
        freq_dim=32,
        text_dim=32,
        out_dim=16,
        num_heads=4,
        num_layers=2,
        local_attn_size=-1,
        sink_size=0,
        rope_max_seq_len=128,
    ).eval()
    _randomize_all_torch_params(dit_low, seed=801)
    low_state, low_cfg = _convert_dit_state_via_param_mapping(
        dit_low.state_dict(), dit_low.hf_config_dict(), scan_layers=True
    )

    dit_high = None
    restored: dict[str, Any] = {}
    if dual_expert:
      dit_high = _RefWanModelFast(
          model_type="i2v",
          control_type="cam",
          patch_size=(1, 2, 2),
          text_len=16,
          in_dim=36,
          dim=64,
          ffn_dim=128,
          freq_dim=32,
          text_dim=32,
          out_dim=16,
          num_heads=4,
          num_layers=2,
          local_attn_size=-1,
          sink_size=0,
          rope_max_seq_len=128,
      ).eval()
      _randomize_all_torch_params(dit_high, seed=899)
      high_state, high_cfg = _convert_dit_state_via_param_mapping(
          dit_high.state_dict(), dit_high.hf_config_dict(), scan_layers=True
      )
      restored["transformer_state"] = high_state
      restored["transformer_config"] = high_cfg
      restored["transformer_2_state"] = low_state
      restored["transformer_2_config"] = low_cfg
    else:
      restored["transformer_state"] = low_state
      restored["transformer_config"] = low_cfg

    vae_cfg = {
        "base_dim": 16,
        "z_dim": 16,
        "dim_mult": [1, 2, 4, 4],
        "num_res_blocks": 2,
        "attn_scales": [],
        "temperal_downsample": [False, True, True],
        "dropout": 0.0,
    }
    jax_vae = AutoencoderKLWan(**vae_cfg, dtype=jnp.float32, weights_dtype=jnp.float32, rngs=nnx.Rngs(802))
    restored["vae_state"] = nnx.state(jax_vae, nnx.Param).to_pure_dict()
    restored["vae_config"] = vae_cfg

    t5_cfg = {
        "vocab_size": 64,
        "d_model": 32,
        "d_kv": 8,
        "d_ff": 48,
        "num_layers": 2,
        "num_heads": 4,
        "relative_attention_num_buckets": 16,
        "relative_attention_max_distance": 128,
        "layer_norm_epsilon": 1e-6,
        "dense_act_fn": "gelu_new",
        "is_gated_act": True,
    }
    jax_t5 = UMT5EncoderModel(**t5_cfg, precision=jax.lax.Precision.HIGHEST, rngs=nnx.Rngs(803))
    restored["text_encoder_state"] = nnx.state(jax_t5, nnx.Param).to_pure_dict()
    restored["text_encoder_config"] = t5_cfg

    tok_dir = _save_hermetic_umt5_tokenizer(os.path.join(root_dir, "google", "umt5-xxl"), vocab_size=64)
    tokenizer = transformers.AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    return restored, tok_dir, dit_low, dit_high, jax_t5, tokenizer, jax_vae

  def test_end_to_end_orbax_pipeline_matches_torch_wan_i2v_fast(self):
    with tempfile.TemporaryDirectory() as root_dir:
      restored, tok_dir, dit_low, _, jax_t5, tokenizer, jax_vae = self._create_mini_ecosystem(root_dir, dual_expert=False)

      cfg = diffusers_config.DiffusionConfig.model_validate(
          {
              "pipeline": {"model_name": "lingbot-world-fast"},
              "transformer": {
                  "weights_dtype": "float32",
                  "activations_dtype": "float32",
                  "precision": "HIGHEST",
                  "attention": "dot_product",
                  "scan_layers": True,
              },
              "autoencoder": {
                  "vae_dtype": "float32",
                  "vae_weights_dtype": "float32",
              },
              "text_encoder": {
                  "text_encoder_dtype": "float32",
                  "tokenizer_path": tok_dir,
              },
              "device": {
                  "mesh_axes": ["data", "fsdp", "context", "tensor"],
                  "ici_data_parallelism": 1,
                  "ici_fsdp_parallelism": 1,
                  "ici_context_parallelism": 1,
                  "ici_tensor_parallelism": 1,
              },
          }
      )

      rng = np.random.default_rng(810)
      img_uint8 = rng.integers(0, 256, size=(28, 44, 3), dtype=np.uint8)

      num_frames, height, width, chunk_size = 13, 32, 48, 2
      lat_f, lat_h, lat_w = 4, 4, 6
      poses = np.repeat(np.eye(4, dtype=np.float32)[None], num_frames, axis=0)
      poses[:, :3, :3] = (
          Rotation.from_euler("xyz", rng.uniform(-0.3, 0.3, size=(num_frames, 3))).as_matrix().astype(np.float32)
      )
      poses[:, :3, 3] = np.cumsum(rng.uniform(-0.2, 0.4, size=(num_frames, 3)), axis=0).astype(np.float32)
      intrinsics = np.array([[500.0, 500.0, 416.0, 240.0]], dtype=np.float32)

      noise = rng.standard_normal((1, 16, lat_f, lat_h, lat_w), dtype=np.float32)
      step_noises = rng.standard_normal((lat_f // chunk_size, 3, 1, 16, chunk_size, lat_h, lat_w), dtype=np.float32)
      prompt = "a camera moves forward through sunlit stone temple pillars"

      expected_video = _ref_lingbot_i2v_fast_generate(
          dit_low=dit_low,
          dit_high=None,
          t5=jax_t5,
          tokenizer=tokenizer,
          vae=jax_vae,
          prompt=prompt,
          image_rgb=img_uint8,
          poses=poses,
          intrinsics=intrinsics,
          num_frames=num_frames,
          height=height,
          width=width,
          chunk_size=chunk_size,
          shift=10.0,
          timesteps_index=(0, 179, 358, 679),
          max_sequence_length=16,
          noise=noise,
          step_noises=step_noises,
      )

      with jax.default_matmul_precision("float32"):
        pipe = lingbot_pipeline.LingBotPipeline.from_checkpoint(cfg, restored_checkpoint=restored)
        actual_video = np.asarray(
            pipe(
                prompt=prompt,
                image=img_uint8,
                poses=poses,
                intrinsics=intrinsics,
                num_frames=num_frames,
                height=height,
                width=width,
                chunk_size=chunk_size,
                shift=10.0,
                timesteps_index=(0, 179, 358, 679),
                max_sequence_length=16,
                noise=noise,
                step_noises=step_noises,
                output_type="np",
            )
        )

      self.assertEqual(actual_video.shape, (1, 13, height, width, 3))
      self.assertLess(_max_abs_diff(actual_video, expected_video), 1e-4)
      self.assertGreater(_cosine_similarity(actual_video, expected_video), 0.99999)

  def test_dual_expert_base_cam_boundary_routing_matches_torch(self):
    with tempfile.TemporaryDirectory() as root_dir:
      restored, tok_dir, dit_low, dit_high, jax_t5, tokenizer, jax_vae = self._create_mini_ecosystem(
          root_dir, dual_expert=True
      )

      cfg = diffusers_config.DiffusionConfig.model_validate(
          {
              "pipeline": {
                  "model_name": "lingbot-world-base-cam",
                  "boundary_timestep": 947.0,
              },
              "transformer": {
                  "weights_dtype": "float32",
                  "activations_dtype": "float32",
                  "precision": "HIGHEST",
                  "attention": "dot_product",
                  "scan_layers": True,
              },
              "autoencoder": {
                  "vae_dtype": "float32",
                  "vae_weights_dtype": "float32",
              },
              "text_encoder": {
                  "text_encoder_dtype": "float32",
                  "tokenizer_path": tok_dir,
              },
              "device": {
                  "mesh_axes": ["data", "fsdp", "context", "tensor"],
                  "ici_data_parallelism": 1,
                  "ici_fsdp_parallelism": 1,
                  "ici_context_parallelism": 1,
                  "ici_tensor_parallelism": 1,
              },
          }
      )

      rng = np.random.default_rng(820)
      img_uint8 = rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
      num_frames, height, width, chunk_size = 13, 32, 48, 2
      lat_f, lat_h, lat_w = 4, 4, 6
      poses = np.repeat(np.eye(4, dtype=np.float32)[None], num_frames, axis=0)
      t_ramp = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)[:, None]
      poses[:, :3, 3] = t_ramp * np.array([0.5, -0.2, 0.8], np.float32)
      intrinsics = np.array([[500.0, 500.0, 416.0, 240.0]], dtype=np.float32)
      noise = rng.standard_normal((1, 16, lat_f, lat_h, lat_w), dtype=np.float32)
      step_noises = rng.standard_normal((2, 3, 1, 16, chunk_size, lat_h, lat_w), dtype=np.float32)
      prompt = "a camera moves through temple courtyard"

      expected_dual = _ref_lingbot_i2v_fast_generate(
          dit_low=dit_low,
          dit_high=dit_high,
          t5=jax_t5,
          tokenizer=tokenizer,
          vae=jax_vae,
          prompt=prompt,
          image_rgb=img_uint8,
          poses=poses,
          intrinsics=intrinsics,
          num_frames=num_frames,
          height=height,
          width=width,
          chunk_size=chunk_size,
          shift=10.0,
          timesteps_index=(0, 179, 358, 679),
          max_sequence_length=16,
          noise=noise,
          step_noises=step_noises,
          boundary_timestep=947.0,
      )
      expected_single_low = _ref_lingbot_i2v_fast_generate(
          dit_low=dit_low,
          dit_high=None,
          t5=jax_t5,
          tokenizer=tokenizer,
          vae=jax_vae,
          prompt=prompt,
          image_rgb=img_uint8,
          poses=poses,
          intrinsics=intrinsics,
          num_frames=num_frames,
          height=height,
          width=width,
          chunk_size=chunk_size,
          shift=10.0,
          timesteps_index=(0, 179, 358, 679),
          max_sequence_length=16,
          noise=noise,
          step_noises=step_noises,
          boundary_timestep=947.0,
      )
      self.assertGreater(_max_abs_diff(expected_dual, expected_single_low), 1e-2)

      with jax.default_matmul_precision("float32"):
        pipe = lingbot_pipeline.LingBotPipeline.from_checkpoint(cfg, restored_checkpoint=restored)
        self.assertIsNotNone(getattr(pipe, "transformer_2", None))
        actual_dual = np.asarray(
            pipe(
                prompt=prompt,
                image=img_uint8,
                poses=poses,
                intrinsics=intrinsics,
                num_frames=num_frames,
                height=height,
                width=width,
                chunk_size=chunk_size,
                shift=10.0,
                timesteps_index=(0, 179, 358, 679),
                max_sequence_length=16,
                noise=noise,
                step_noises=step_noises,
                output_type="np",
            )
        )

      self.assertLess(_max_abs_diff(actual_dual, expected_dual), 1e-4)
      self.assertGreater(_cosine_similarity(actual_dual, expected_dual), 0.99999)

  def test_four_device_cpu_mesh_sharding_and_single_device_parity(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Requires >= 4 JAX devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")

    _, _, state = _build_converted_lingbot_pair(num_layers=2, scan_layers=True, seed=901)
    axes = ("data", "fsdp", "context", "tensor")
    # Production rules from `lingbot-world-fast.yml` (kept in sync by `test_default_sharding_rules_match_lingbot_yml`).
    rules = lingbot_pipeline._DEFAULT_LINGBOT_LOGICAL_AXIS_RULES  # pylint: disable=protected-access
    mesh_1 = jax.sharding.Mesh(np.array(devices[:1]).reshape((1, 1, 1, 1)), axes)
    mesh_4 = jax.sharding.Mesh(np.array(devices[:4]).reshape((1, 2, 1, 2)), axes)
    shard_1 = WanSharding(rules=rules, mesh_axes=axes)
    shard_4 = WanSharding(rules=rules, mesh_axes=axes)

    model_kwargs = {
        "model_type": "i2v",
        "control_type": "cam",
        "patch_size": (1, 2, 2),
        "text_len": 16,
        "in_dim": 36,
        "dim": 64,
        "ffn_dim": 128,
        "freq_dim": 32,
        "text_dim": 32,
        "out_dim": 16,
        "num_heads": 4,
        "num_layers": 2,
        "rope_max_seq_len": 128,
        "scan_layers": True,
        "dtype": jnp.float32,
        "weights_dtype": jnp.float32,
        "precision": jax.lax.Precision.HIGHEST,
        "attention": "dot_product",
    }

    with jax.set_mesh(mesh_1):
      m1 = transformer_lingbot.LingBotModel(**model_kwargs, sharding=shard_1, mesh=mesh_1, rngs=nnx.Rngs(0))
      _load_state_into_nnx(m1, state)

    # Align with WanPipeline / LingBotPipeline._load_dit_expert: abstract eval_shape + state_shardings +
    # put_params_into_state.
    with jax.set_mesh(mesh_4):
      abstract_m4 = nnx.eval_shape(
          lambda: transformer_lingbot.LingBotModel(**model_kwargs, sharding=shard_4, mesh=mesh_4, rngs=nnx.Rngs(0))
      )
      graphdef, param_state, rest_state = nnx.split(abstract_m4, nnx.Param, ...)
      if jax.tree.leaves(rest_state):

        @jax.jit
        def _init_rest():
          _, _, non_params = nnx.split(
              transformer_lingbot.LingBotModel(**model_kwargs, sharding=shard_4, mesh=mesh_4, rngs=nnx.Rngs(0)),
              nnx.Param,
              ...,
          )
          return non_params

        rest_state = _init_rest()
      logical_shardings = dict(nnx.to_flat_state(wan_pipeline.state_shardings(param_state, mesh_4)))
      flat_state = dict(nnx.to_flat_state(param_state))
      flat_state = wan_pipeline.put_params_into_state(
          flat_state,
          state,
          logical_shardings,
          mesh_4,
          restored_checkpoint=True,
          subfolder="transformer",
      )
      m4 = nnx.merge(graphdef, nnx.from_flat_state(flat_state), rest_state)

    sharded_2d_count = 0
    for path, arr in flatten_dict(nnx.state(m4, nnx.Param).to_pure_dict()).items():
      self.assertIsInstance(arr.sharding, jax.sharding.NamedSharding, f"Missing NamedSharding on {path}")
      if arr.ndim >= 2 and any(
          tag in "-".join(map(str, path))
          for tag in (
              "self_attn-q-kernel",
              "ffn-act_fn-proj-kernel",
              "cam_injector_layer1-kernel",
              "cam_scale_layer-kernel",
          )
      ):
        sharded_2d_count += 1
        self.assertLess(
            arr.addressable_shards[0].data.size,
            arr.size,
            f"Expected multi-device sharded tensor on 2x2 mesh for {path}, got replicated shape {arr.shape}",
        )
    self.assertGreaterEqual(sharded_2d_count, 4)

    rng = np.random.default_rng(902)
    x_np = rng.standard_normal((1, 16, 2, 4, 4), dtype=np.float32)
    cond_np = rng.standard_normal((1, 20, 2, 4, 4), dtype=np.float32)
    cam_np = rng.standard_normal((1, 384, 2, 4, 4), dtype=np.float32)
    txt_np = rng.standard_normal((1, 8, 32), dtype=np.float32)
    t_np = np.array([999.0], dtype=np.float32)

    def _fwd_cached(m, x_in, t_in, txt_in, cond_in, cam_in, kv_in, cx_in):
      return m(
          x_in,
          t_in,
          txt_in,
          condition=cond_in,
          c2ws_plucker_emb=cam_in,
          kv_cache=kv_in,
          crossattn_cache=cx_in,
          current_start=jnp.int32(0),
      )

    rep_1 = jax.sharding.NamedSharding(mesh_1, jax.sharding.PartitionSpec())
    rep_4 = jax.sharding.NamedSharding(mesh_4, jax.sharding.PartitionSpec())

    with jax.set_mesh(mesh_1), jax.default_matmul_precision("float32"):
      x1, t1, txt1, cond1, cam1 = (jax.device_put(jnp.asarray(a), rep_1) for a in (x_np, t_np, txt_np, cond_np, cam_np))
      kv1 = transformer_lingbot.LingBotKVCache.init(2, 1, 8, 4, 16, dtype=jnp.float32, sharding=shard_1)
      cx1 = transformer_lingbot.LingBotCrossAttnCache.init(2, 1, 16, 4, 16, dtype=jnp.float32, sharding=shard_1)
      out1, kv1_next, _ = nnx.jit(_fwd_cached)(m1, x1, t1, txt1, cond1, cam1, kv1, cx1)

    with jax.set_mesh(mesh_4), jax.default_matmul_precision("float32"):
      x4, t4, txt4, cond4, cam4 = (jax.device_put(jnp.asarray(a), rep_4) for a in (x_np, t_np, txt_np, cond_np, cam_np))
      kv4 = transformer_lingbot.LingBotKVCache.init(2, 1, 8, 4, 16, dtype=jnp.float32, sharding=shard_4)
      cx4 = transformer_lingbot.LingBotCrossAttnCache.init(2, 1, 16, 4, 16, dtype=jnp.float32, sharding=shard_4)
      out4, kv4_next, _ = nnx.jit(_fwd_cached)(m4, x4, t4, txt4, cond4, cam4, kv4, cx4)

    self.assertLess(_max_abs_diff(out4, out1), 1e-5)
    self.assertLess(_max_abs_diff(kv4_next.k, kv1_next.k), 1e-5)
    self.assertLess(_max_abs_diff(kv4_next.v, kv1_next.v), 1e-5)


if __name__ == "__main__":
  absltest.main()
