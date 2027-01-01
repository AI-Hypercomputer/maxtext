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

"""Pure NumPy/JAX camera pose SLERP, Plucker ray conditioning, and bicubic resize for LingBot-World."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass(frozen=True)
class CameraTrajectory:
  """Prepared camera conditioning tensors at latent resolution."""

  c2ws_infer: np.ndarray
  ks_transformed: np.ndarray
  plucker_packed: jax.Array


def rotation_matrix_to_quaternion(rot: np.ndarray | jax.Array) -> np.ndarray:
  """Converts `(..., 3, 3)` rotation matrices to `(..., 4)` unit quaternions `[x, y, z, w]` (Shepperd's method)."""
  r = np.asarray(rot, dtype=np.float64)
  if r.shape[-2:] != (3, 3):
    raise ValueError(f"Expected (..., 3, 3) rotation matrices, got {r.shape}")
  lead_shape = r.shape[:-2]
  r_flat = r.reshape(-1, 3, 3)

  r00, r01, r02 = r_flat[:, 0, 0], r_flat[:, 0, 1], r_flat[:, 0, 2]
  r10, r11, r12 = r_flat[:, 1, 0], r_flat[:, 1, 1], r_flat[:, 1, 2]
  r20, r21, r22 = r_flat[:, 2, 0], r_flat[:, 2, 1], r_flat[:, 2, 2]

  diag_4 = np.stack(
      [
          1.0 + r00 - r11 - r22,
          1.0 - r00 + r11 - r22,
          1.0 - r00 - r11 + r22,
          1.0 + r00 + r11 + r22,
      ],
      axis=-1,
  )
  branch = np.argmax(diag_4, axis=-1)
  max_val = np.take_along_axis(diag_4, branch[:, None], axis=-1)[:, 0]
  s = 2.0 * np.sqrt(np.maximum(max_val, 1e-30))

  q0 = np.stack([0.25 * s, (r01 + r10) / s, (r02 + r20) / s, (r21 - r12) / s], axis=-1)
  q1 = np.stack([(r01 + r10) / s, 0.25 * s, (r12 + r21) / s, (r02 - r20) / s], axis=-1)
  q2 = np.stack([(r02 + r20) / s, (r12 + r21) / s, 0.25 * s, (r10 - r01) / s], axis=-1)
  q3 = np.stack([(r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s, 0.25 * s], axis=-1)

  all_q = np.stack([q0, q1, q2, q3], axis=1)
  chosen = all_q[np.arange(r_flat.shape[0]), branch]
  norms = np.linalg.norm(chosen, axis=-1, keepdims=True)
  chosen = chosen / np.maximum(norms, 1e-30)
  return chosen.reshape(*lead_shape, 4).astype(np.float32)


def quaternion_to_rotation_matrix(quat: np.ndarray | jax.Array) -> np.ndarray:
  """Converts `(..., 4)` unit quaternions `[x, y, z, w]` to `(..., 3, 3)` `float32` rotation matrices."""
  q = np.asarray(quat, dtype=np.float64)
  if q.shape[-1] != 4:
    raise ValueError(f"Expected (..., 4) quaternions, got {q.shape}")
  norms = np.linalg.norm(q, axis=-1, keepdims=True)
  q = q / np.maximum(norms, 1e-30)
  x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

  xx, yy, zz = x * x, y * y, z * z
  xy, xz, yz = x * y, x * z, y * z
  xw, yw, zw = x * w, y * w, z * w

  row0 = np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - zw), 2.0 * (xz + yw)], axis=-1)
  row1 = np.stack([2.0 * (xy + zw), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - xw)], axis=-1)
  row2 = np.stack([2.0 * (xz - yw), 2.0 * (yz + xw), 1.0 - 2.0 * (xx + yy)], axis=-1)
  mat = np.stack([row0, row1, row2], axis=-2)
  return mat.astype(np.float32)


def slerp_quaternions(
    src_indices: np.ndarray,
    quats: np.ndarray,
    tgt_indices: np.ndarray,
) -> np.ndarray:
  """Piecewise spherical linear interpolation with sequential hemisphere sign continuity."""
  src_t = np.asarray(src_indices, dtype=np.float64).reshape(-1)
  tgt_t = np.asarray(tgt_indices, dtype=np.float64).reshape(-1)
  q = np.asarray(quats, dtype=np.float64).copy()
  if q.ndim != 2 or q.shape[1] != 4:
    raise ValueError(f"Expected (N, 4) source quaternions, got {q.shape}")
  if src_t.shape[0] != q.shape[0]:
    raise ValueError(f"Length mismatch: src_indices ({src_t.shape[0]}) vs quats ({q.shape[0]})")

  norms = np.linalg.norm(q, axis=-1, keepdims=True)
  q = q / np.maximum(norms, 1e-30)

  if q.shape[0] == 1:
    return np.repeat(q, tgt_t.shape[0], axis=0).astype(np.float32)

  # Enforce shortest-arc hemisphere continuity across consecutive keyframes.
  for i in range(1, q.shape[0]):
    if np.dot(q[i], q[i - 1]) < 0.0:
      q[i] = -q[i]

  tgt_clamped = np.clip(tgt_t, src_t[0], src_t[-1])
  right = np.searchsorted(src_t, tgt_clamped, side="right")
  right = np.clip(right, 1, src_t.shape[0] - 1)
  left = right - 1

  t0 = src_t[left]
  t1 = src_t[right]
  denom = np.where(np.abs(t1 - t0) > 1e-12, t1 - t0, 1.0)
  u = np.where(np.abs(t1 - t0) > 1e-12, (tgt_clamped - t0) / denom, 0.0)[:, None]

  qa = q[left]
  qb = q[right]
  dot = np.sum(qa * qb, axis=-1, keepdims=True)
  qb = np.where(dot < 0.0, -qb, qb)
  dot = np.clip(np.abs(dot), -1.0, 1.0)

  theta = np.arccos(dot)
  sin_theta = np.sin(theta)
  use_slerp = sin_theta > 1e-6
  safe_sin = np.where(use_slerp, sin_theta, 1.0)
  w0 = np.where(use_slerp, np.sin((1.0 - u) * theta) / safe_sin, 1.0 - u)
  w1 = np.where(use_slerp, np.sin(u * theta) / safe_sin, u)

  out = w0 * qa + w1 * qb
  out = out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-30)
  return out.astype(np.float32)


def interpolate_camera_poses(
    src_indices: np.ndarray,
    src_rot_mat: np.ndarray,
    src_trans_vec: np.ndarray,
    tgt_indices: np.ndarray,
) -> np.ndarray:
  """Interpolates `(N_src, 3, 3)` rotations via SLERP and `(N_src, 3)` translations via LERP -> `(N_tgt, 4, 4)`."""
  src_t = np.asarray(src_indices, dtype=np.float64).reshape(-1)
  tgt_t = np.asarray(tgt_indices, dtype=np.float64).reshape(-1)
  rots = np.asarray(src_rot_mat, dtype=np.float64)
  trans = np.asarray(src_trans_vec, dtype=np.float64)

  if rots.shape[0] == 1:
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = rots[0]
    c2w[:3, 3] = trans[0]
    return np.repeat(c2w[None, :, :], tgt_t.shape[0], axis=0).astype(np.float32)

  quats = rotation_matrix_to_quaternion(rots)
  interp_quats = slerp_quaternions(src_t, quats, tgt_t)
  interp_rots = quaternion_to_rotation_matrix(interp_quats)

  interp_trans = np.stack([np.interp(tgt_t, src_t, trans[:, c]) for c in range(3)], axis=-1).astype(np.float32)
  out = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], tgt_t.shape[0], axis=0)
  out[:, :3, :3] = interp_rots
  out[:, :3, 3] = interp_trans
  return out


def _se3_inverse_f64(poses: np.ndarray) -> np.ndarray:
  """Analytic SE(3) rigid inverse in `float64` for `(..., 4, 4)` camera-to-world matrices."""
  p = np.asarray(poses, dtype=np.float64)
  if p.shape[-2:] != (4, 4):
    raise ValueError(f"Expected (..., 4, 4) SE(3) matrices, got {p.shape}")
  rot = p[..., :3, :3]
  trans = p[..., :3, 3:4]
  rot_inv = np.swapaxes(rot, -1, -2)
  trans_inv = -np.matmul(rot_inv, trans)
  out = np.broadcast_to(np.eye(4, dtype=np.float64), p.shape).copy()
  out[..., :3, :3] = rot_inv
  out[..., :3, 3:4] = trans_inv
  return out


def se3_inverse(poses: np.ndarray | jax.Array) -> np.ndarray:
  """Analytic SE(3) inverse for `(..., 4, 4)` rigid transforms: `[R^T, -R^T @ t; 0, 0, 0, 1]`."""
  return _se3_inverse_f64(np.asarray(poses)).astype(np.float32)


def compute_relative_poses(
    c2ws_mat: np.ndarray | jax.Array,
    framewise: bool = True,
    normalize_trans: bool = True,
) -> np.ndarray:
  """Rebases poses to frame 0, optionally converts to frame-to-frame deltas, and normalizes translations."""
  c2ws = np.asarray(c2ws_mat, dtype=np.float64)
  if c2ws.ndim < 3 or c2ws.shape[-2:] != (4, 4):
    raise ValueError(f"Expected (..., T, 4, 4) camera poses, got {c2ws.shape}")

  ref_w2c = _se3_inverse_f64(c2ws[..., 0:1, :, :])
  rel_c2ws = np.matmul(ref_w2c, c2ws)
  rel_c2ws[..., 0, :, :] = np.eye(4, dtype=np.float64)

  if framewise and rel_c2ws.shape[-3] > 1:
    rel_fw = np.matmul(_se3_inverse_f64(rel_c2ws[..., :-1, :, :]), rel_c2ws[..., 1:, :, :])
    rel_c2ws = np.concatenate([rel_c2ws[..., 0:1, :, :], rel_fw], axis=-3)

  rel_c2ws[..., 3, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

  if normalize_trans:
    norms = np.linalg.norm(rel_c2ws[..., :3, 3], axis=-1, keepdims=True)
    max_norm = np.max(norms, axis=-2, keepdims=True)
    safe_max = np.where(max_norm > 1e-8, max_norm, 1.0)
    rel_c2ws[..., :3, 3] = np.where(max_norm > 1e-8, rel_c2ws[..., :3, 3] / safe_max, 0.0)

  return rel_c2ws.astype(np.float32)


def create_meshgrid(
    n_frames: int,
    height: int,
    width: int,
    bias: float = 0.5,
    dtype: Any = jnp.float32,
) -> tuple[jax.Array, jax.Array]:
  """Creates `(n_frames, height * width)` pixel-center coordinate grids `(i, j)` (`(x, y)`)."""
  xs = jnp.arange(width, dtype=dtype) + bias
  ys = jnp.arange(height, dtype=dtype) + bias
  j_grid, i_grid = jnp.meshgrid(ys, xs, indexing="ij")
  i_flat = jnp.broadcast_to(i_grid.reshape(1, height * width), (n_frames, height * width))
  j_flat = jnp.broadcast_to(j_grid.reshape(1, height * width), (n_frames, height * width))
  return i_flat, j_flat


def get_ks_transformed(
    ks: np.ndarray | jax.Array,
    height_org: int,
    width_org: int,
    height_resize: int,
    width_resize: int,
    height_final: int,
    width_final: int,
) -> np.ndarray:
  """Transforms `[fx, fy, cx, cy]` intrinsics from `(height_org, width_org)` to `(height_final, width_final)`."""
  ks_arr = np.asarray(ks, dtype=np.float64)
  if ks_arr.shape[-1] != 4:
    raise ValueError(f"Expected (..., 4) intrinsics [fx, fy, cx, cy], got {ks_arr.shape}")
  fx, fy, cx, cy = ks_arr[..., 0], ks_arr[..., 1], ks_arr[..., 2], ks_arr[..., 3]
  scale_x = float(width_resize) / float(width_org)
  scale_y = float(height_resize) / float(height_org)
  fx_resize = fx * scale_x
  fy_resize = fy * scale_y
  cx_final = cx * scale_x - (float(width_resize) - float(width_final)) / 2.0
  cy_final = cy * scale_y - (float(height_resize) - float(height_final)) / 2.0
  return np.stack([fx_resize, fy_resize, cx_final, cy_final], axis=-1).astype(np.float32)


def get_plucker_embeddings(
    c2ws_mat: np.ndarray | jax.Array,
    ks: np.ndarray | jax.Array,
    height: int,
    width: int,
    only_rays_d: bool = False,
) -> jax.Array:
  """Computes apt2-style `[rays_o, rays_d]` `(..., H, W, 6)` or `rays_d` `(..., H, W, 3)` in `float32`."""
  c2ws = jnp.asarray(c2ws_mat, dtype=jnp.float32)
  ks_jnp = jnp.asarray(ks, dtype=jnp.float32)
  lead_shape = c2ws.shape[:-2]

  grid_i, grid_j = create_meshgrid(1, height, width, dtype=jnp.float32)
  i_flat = grid_i.reshape(-1)
  j_flat = grid_j.reshape(-1)

  fx = ks_jnp[..., 0:1]
  fy = ks_jnp[..., 1:2]
  cx = ks_jnp[..., 2:3]
  cy = ks_jnp[..., 3:4]

  dirs_x = (i_flat - cx) / fx
  dirs_y = (j_flat - cy) / fy
  dirs_z = jnp.ones_like(dirs_x)
  dirs = jnp.stack([dirs_x, dirs_y, dirs_z], axis=-1)
  dirs = dirs / jnp.maximum(jnp.linalg.norm(dirs, axis=-1, keepdims=True), 1e-12)

  rays_d = jnp.einsum("...pi,...ji->...pj", dirs, c2ws[..., :3, :3], precision=jax.lax.Precision.HIGHEST)
  if only_rays_d:
    return rays_d.reshape(*lead_shape, height, width, 3)

  rays_o = jnp.broadcast_to(c2ws[..., None, :3, 3], rays_d.shape)
  emb = jnp.concatenate([rays_o, rays_d], axis=-1)
  return emb.reshape(*lead_shape, height, width, 6)


def pack_plucker_to_latent(
    plucker_emb: np.ndarray | jax.Array,
    lat_h: int,
    lat_w: int,
    batch_size: int = 1,
) -> jax.Array:
  """Folds `(lat_f, h, w, C)` by `(c1, c2)` in `(C, c1, c2)` channel order -> `(B, C*c1*c2, lat_f, lat_h, lat_w)`."""
  emb = jnp.asarray(plucker_emb, dtype=jnp.float32)
  if emb.ndim == 4:
    lat_f, h, w, c = emb.shape
    c1 = h // lat_h
    c2 = w // lat_w
    packed = emb.reshape(lat_f, lat_h, c1, lat_w, c2, c).transpose(5, 2, 4, 0, 1, 3)
    packed = packed.reshape(1, c * c1 * c2, lat_f, lat_h, lat_w)
    if batch_size > 1:
      packed = jnp.repeat(packed, batch_size, axis=0)
    return packed
  if emb.ndim == 5:
    bsz, lat_f, h, w, c = emb.shape
    c1 = h // lat_h
    c2 = w // lat_w
    packed = emb.reshape(bsz, lat_f, lat_h, c1, lat_w, c2, c).transpose(0, 6, 3, 5, 1, 2, 4)
    return packed.reshape(bsz, c * c1 * c2, lat_f, lat_h, lat_w)
  raise ValueError(f"Expected 4D or 5D plucker_emb, got {emb.shape}")


def prepare_camera_conditioning(
    poses: np.ndarray,
    intrinsics: np.ndarray,
    frame_num: int,
    lat_f: int,
    lat_h: int,
    lat_w: int,
    *,
    height_org: int | None = 480,
    width_org: int | None = 832,
    vae_stride_hw: tuple[int, int] = (8, 8),
    batch_size: int = 1,
    framewise: bool = True,
    normalize_trans: bool = True,
    wasd_action: np.ndarray | None = None,
    dtype: Any = jnp.float32,
) -> CameraTrajectory:
  """End-to-end camera/action trajectory conditioning matching `WanI2VFast.generate`."""
  poses_np = np.asarray(poses, dtype=np.float32)[:frame_num]
  n_src = poses_np.shape[0]
  if n_src == 0:
    raise ValueError("poses must contain at least 1 frame.")
  src_idx = np.linspace(0.0, float(max(n_src - 1, 0)), n_src)
  tgt_idx = np.linspace(0.0, float(max(n_src - 1, 0)), lat_f)

  c2ws_interp = interpolate_camera_poses(src_idx, poses_np[:, :3, :3], poses_np[:, :3, 3], tgt_idx)
  c2ws_rel = compute_relative_poses(c2ws_interp, framewise=framewise, normalize_trans=normalize_trans)

  h = lat_h * vae_stride_hw[0]
  w = lat_w * vae_stride_hw[1]
  h_org = h if height_org is None else height_org
  w_org = w if width_org is None else width_org

  ks_in = np.asarray(intrinsics, dtype=np.float32)
  if ks_in.ndim == 1:
    ks_in = ks_in[None, :]
  ks_rep = np.repeat(ks_in[0:1], lat_f, axis=0)
  ks_tf = get_ks_transformed(ks_rep, h_org, w_org, h, w, h, w)

  if wasd_action is None:
    plucker = get_plucker_embeddings(c2ws_rel, ks_tf, h, w, only_rays_d=False)
    packed = pack_plucker_to_latent(plucker, lat_h, lat_w, batch_size=batch_size)
  else:
    plucker_d = get_plucker_embeddings(c2ws_rel, ks_tf, h, w, only_rays_d=True)
    packed_d = pack_plucker_to_latent(plucker_d, lat_h, lat_w, batch_size=batch_size)
    act_np = np.asarray(wasd_action, dtype=np.float32)
    if act_np.ndim != 2 or act_np.shape[0] == 0:
      raise ValueError(f"wasd_action must be a non-empty 2D (num_frames, action_dim) array, got shape {act_np.shape}.")
    act_sub = act_np[:frame_num:4][:lat_f] if act_np.shape[0] > lat_f else act_np[:lat_f]
    if act_sub.shape[0] < lat_f:
      pad_rows = np.repeat(act_sub[-1:], lat_f - act_sub.shape[0], axis=0)
      act_sub = np.concatenate([act_sub, pad_rows], axis=0)
    act_grid = jnp.broadcast_to(
        jnp.asarray(act_sub, dtype=jnp.float32)[:, None, None, :],
        (lat_f, h, w, act_sub.shape[-1]),
    )
    packed_act = pack_plucker_to_latent(act_grid, lat_h, lat_w, batch_size=batch_size)
    packed = jnp.concatenate([packed_d, packed_act], axis=1)

  return CameraTrajectory(
      c2ws_infer=c2ws_rel,
      ks_transformed=ks_tf,
      plucker_packed=packed.astype(dtype),
  )


def _bicubic_1d_axis(arr: np.ndarray, out_size: int, axis: int) -> np.ndarray:
  """Applies 1D 4-tap Catmull-Rom (`a = -0.75`, `align_corners=False`, `antialias=False`) in `float32`."""
  in_size = arr.shape[axis]
  if out_size <= 0:
    raise ValueError(f"out_size must be positive, got {out_size}")
  scale = np.float32(in_size) / np.float32(out_size)
  dst = np.arange(out_size, dtype=np.float32)
  real_idx = scale * (dst + np.float32(0.5)) - np.float32(0.5)
  i0 = np.floor(real_idx).astype(np.int64)
  t = (real_idx - i0.astype(np.float32)).astype(np.float32)

  # Catmull-Rom cubic convolution weights (a = -0.75) in float32 matching PyTorch ATen.
  a = np.float32(-0.75)
  t2 = t * t
  t3 = t2 * t
  w0 = a * t3 - np.float32(2.0) * a * t2 + a * t
  w1 = (a + np.float32(2.0)) * t3 - (a + np.float32(3.0)) * t2 + np.float32(1.0)
  w2 = -(a + np.float32(2.0)) * t3 + (np.float32(2.0) * a + np.float32(3.0)) * t2 - a * t
  w3 = -a * t3 + a * t2

  idx0 = np.clip(i0 - 1, 0, in_size - 1)
  idx1 = np.clip(i0, 0, in_size - 1)
  idx2 = np.clip(i0 + 1, 0, in_size - 1)
  idx3 = np.clip(i0 + 2, 0, in_size - 1)

  bcast = [1] * arr.ndim
  bcast[axis] = out_size
  s0 = np.take(arr, idx0, axis=axis) * w0.reshape(bcast)
  s1 = np.take(arr, idx1, axis=axis) * w1.reshape(bcast)
  s2 = np.take(arr, idx2, axis=axis) * w2.reshape(bcast)
  s3 = np.take(arr, idx3, axis=axis) * w3.reshape(bcast)
  return (s0 + s1 + s2 + s3).astype(np.float32)


def resize_bicubic_torch_compat(image_chw: np.ndarray | jax.Array, size: tuple[int, int]) -> np.ndarray:
  """Exact separable Catmull-Rom (`a = -0.75`, `align_corners=False`) `float32` bicubic resize matching PyTorch."""
  img = np.asarray(image_chw, dtype=np.float32)
  if img.ndim not in (3, 4):
    raise ValueError(f"Expected (C, H, W) or (B, C, H, W) image tensor, got {img.shape}")
  out_h, out_w = int(size[0]), int(size[1])
  # Match PyTorch horizontal-then-vertical separable float32 evaluation order.
  tmp = _bicubic_1d_axis(img, out_w, axis=-1)
  out = _bicubic_1d_axis(tmp, out_h, axis=-2)
  return out.astype(np.float32)
