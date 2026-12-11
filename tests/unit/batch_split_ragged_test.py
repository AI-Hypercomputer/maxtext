# Copyright 2023-2026 Google LLC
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

"""Multi-device CPU unit tests for `maxtext.layers.batch_split_ragged` primitives."""

import os
from unittest import mock

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.configs import pyconfig
from maxtext.layers import batch_split_ragged
from maxtext.layers import moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import maxtext_utils
import numpy as np
from tests.utils.cpu_ragged_all_to_all import register_cpu_ragged_all_to_all
from tests.utils.test_helpers import get_test_config_path


def _nan_empty(shape, dtype=jnp.float32, **kwargs):
  """Stand-in for `jax.lax.empty` filling uninitialized buffers with NaN."""
  del kwargs
  return jnp.full(shape, jnp.nan, dtype=dtype)


def _dim_axes(entry) -> tuple[str, ...]:
  if entry is None or entry == P.UNCONSTRAINED:
    return ()
  if isinstance(entry, str):
    return (entry,)
  return tuple(ax for ax in entry if ax is not None and ax != P.UNCONSTRAINED)


def _mesh_coords_for_axes(mesh, axes: tuple[str, ...]) -> list[tuple[int, ...]]:
  """Returns per-device coordinates on `axes` in device order."""
  del axes
  return list(np.ndindex(*mesh.devices.shape))


def _dense_identity_reference(
    x: np.ndarray,
    w: np.ndarray,
    sel: np.ndarray,
    mask: np.ndarray | None,
    *,
    num_experts: int,
    ep_size: int,
    tok_axes: tuple[str, ...],
    ep_axis: str | tuple[str, ...],
    mesh,
    input_pspec: P,
    rbf: float,
    buffer_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Analytical reference for `dispatch -> (y = x * w) -> combine` with optional drops.

  Returns `(out_ref, all_shards_group_sizes_ref, global_group_sizes_ref)` where
  group sizes have shape `(T, EP, EP)` and `(T, EP, E)` matching `RaggedA2AMeta`.
  """
  b_global, s_global, emb = x.shape
  k = sel.shape[-1]
  local_experts = num_experts // ep_size

  # Determine per-device token slices from `input_pspec[:2]`.
  batch_axes = _dim_axes(input_pspec[0])
  seq_axes = _dim_axes(input_pspec[1])
  batch_shards = int(np.prod([mesh.shape[a] for a in batch_axes])) if batch_axes else 1
  seq_shards = int(np.prod([mesh.shape[a] for a in seq_axes])) if seq_axes else 1
  b_loc = b_global // batch_shards
  s_loc = s_global // seq_shards

  ep_axes = _dim_axes(ep_axis) if ep_size > 1 else ()
  non_ep_tok_axes = tuple(ax for ax in tok_axes if ax not in ep_axes)
  axis_to_idx = {name: i for i, name in enumerate(mesh.axis_names)}

  # Group mesh coordinates by their non-EP token axes (each group forms one EP slice).
  ep_group_sizes = int(np.prod([mesh.shape[a] for a in ep_axes])) if ep_axes else 1
  if ep_size > 1:
    assert ep_group_sizes == ep_size

  out_ref = np.zeros((b_global, s_global, emb), dtype=np.float32)

  # Map each tok_axis tuple -> list of flat indices in [T].
  tok_shape = tuple(mesh.shape[a] for a in tok_axes)
  num_t = int(np.prod(tok_shape)) if tok_shape else 1
  ash_ref = np.zeros((num_t, ep_size, ep_size), dtype=np.int32)
  ggs_ref = np.zeros((num_t, ep_size, num_experts), dtype=np.int32)

  def _coord_slices(coord):
    b_idx = 0
    for ax in batch_axes:
      b_idx = b_idx * mesh.shape[ax] + coord[axis_to_idx[ax]]
    s_idx = 0
    for ax in seq_axes:
      s_idx = s_idx * mesh.shape[ax] + coord[axis_to_idx[ax]]
    t_idx = 0
    for ax in tok_axes:
      t_idx = t_idx * mesh.shape[ax] + coord[axis_to_idx[ax]]
    return (
        slice(b_idx * b_loc, (b_idx + 1) * b_loc),
        slice(s_idx * s_loc, (s_idx + 1) * s_loc),
        t_idx,
    )

  non_ep_shape = tuple(mesh.shape[a] for a in non_ep_tok_axes)
  ep_shape = tuple(mesh.shape[a] for a in ep_axes)

  for non_ep_coord in np.ndindex(*non_ep_shape) if non_ep_shape else [()]:
    # Collect per-EP-shard local tokens, counts, and kept masks.
    shard_records = []
    gs_ep = np.zeros((ep_size, num_experts), dtype=np.int32)
    ash_ep = np.zeros((ep_size, ep_size), dtype=np.int32)
    for ep_flat_idx, ep_coord in enumerate(np.ndindex(*ep_shape) if ep_shape else [()]):
      full_coord = [0] * len(mesh.axis_names)
      for a, v in zip(non_ep_tok_axes, non_ep_coord):
        full_coord[axis_to_idx[a]] = v
      for a, v in zip(ep_axes, ep_coord):
        full_coord[axis_to_idx[a]] = v
      b_sl, s_sl, t_idx = _coord_slices(tuple(full_coord))

      x_loc = x[b_sl, s_sl].astype(np.float32).reshape(b_loc * s_loc, emb)
      w_loc = w[b_sl, s_sl].astype(np.float32).reshape(b_loc * s_loc, k)
      sel_loc = sel[b_sl, s_sl].reshape(b_loc * s_loc, k)
      valid_loc = (sel_loc >= 0) & (sel_loc < num_experts)
      if mask is not None:
        mask_loc = mask[b_sl, s_sl].astype(bool).reshape(b_loc * s_loc, 1)
        valid_loc = valid_loc & mask_loc

      flat_sel = sel_loc.reshape(-1)
      flat_valid = valid_loc.reshape(-1)
      key = np.where(flat_valid, flat_sel, num_experts)
      sort_idx = np.argsort(key, kind="stable")
      gs = np.bincount(key, minlength=num_experts + 1)[:num_experts].astype(np.int32)
      gs_ep[ep_flat_idx] = gs
      ash_ep[ep_flat_idx] = gs.reshape(ep_size, local_experts).sum(-1)
      shard_records.append((b_sl, s_sl, t_idx, x_loc, w_loc, flat_valid, sort_idx))

    if rbf > 0.0:
      cumsum = np.cumsum(ash_ep, axis=0)
      clamped = np.minimum(cumsum, buffer_size)
      padded = np.concatenate([np.zeros((1, ep_size), dtype=np.int32), clamped], axis=0)
      kept_ep = np.diff(padded, axis=0)
    else:
      kept_ep = ash_ep

    for ep_flat_idx, (b_sl, s_sl, t_idx, x_loc, w_loc, flat_valid, sort_idx) in enumerate(shard_records):
      ash_ref[t_idx] = ash_ep
      ggs_ref[t_idx] = gs_ep
      out_loc = np.zeros((b_loc * s_loc, emb), dtype=np.float32)
      # In sorted order, shard `ep_flat_idx` sends `ash_ep[ep_flat_idx, dst]` slots per destination shard `dst`,
      # starting at offset `in_off[dst]`, and only the first `kept_ep[ep_flat_idx, dst]` slots survive truncation.
      in_off = 0
      for dst in range(ep_size):
        total_dst = int(ash_ep[ep_flat_idx, dst])
        kept_dst = int(kept_ep[ep_flat_idx, dst])
        for pos in range(in_off, in_off + kept_dst):
          orig_flat_slot = int(sort_idx[pos])
          tok_idx = orig_flat_slot // k
          k_idx = orig_flat_slot % k
          if flat_valid[orig_flat_slot]:
            out_loc[tok_idx] += x_loc[tok_idx] * w_loc[tok_idx, k_idx]
        in_off += total_dst
      out_ref[b_sl, s_sl] = out_loc.reshape((b_loc, s_loc, emb))

  return out_ref, ash_ref, ggs_ref


class BatchSplitRaggedTest(parameterized.TestCase):
  """Tests `batch_split_ragged` primitives on simulated multi-device CPU meshes."""

  _MOE_CACHE: dict[tuple, tuple] = {}

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    register_cpu_ragged_all_to_all()

  def _build_moe(
      self,
      *,
      ep: int = 2,
      fsdp: int = 2,
      tp: int = 1,
      dp: int = 1,
      num_experts: int = 8,
      topk: int = 2,
      emb_dim: int = 16,
      per_device_batch_size: float = 2.0,
      seq_len: int = 4,
      dtype: str = "float32",
      float32_gate_logits: bool = True,
      shard_mode: str = "explicit",
      check_vma: bool = False,
      ragged_buffer_factor: float = -1.0,
      use_ragged_sort: bool = False,
      dispatch_fwd_method: str = "",
      dispatch_bwd_method: str = "",
      combine_fwd_method: str = "",
      combine_bwd_method: str = "",
  ):
    """Builds and caches a small `RoutedMoE` and matching mesh/config for CPU tests."""
    base_devices = ep * fsdp * tp * dp
    n_dev = jax.device_count()
    if n_dev < base_devices or n_dev % base_devices != 0:
      self.skipTest(f"Requires a multiple of {base_devices} CPU devices, got {n_dev}.")
    # Scale FSDP across extra devices (e.g. 8-device runners) while keeping `dp=1` so `check_vma=True` stays valid.
    fsdp = fsdp * (n_dev // base_devices)
    key = (
        ep,
        fsdp,
        tp,
        dp,
        num_experts,
        topk,
        emb_dim,
        per_device_batch_size,
        seq_len,
        dtype,
        float32_gate_logits,
        shard_mode,
        check_vma,
        ragged_buffer_factor,
        use_ragged_sort,
        dispatch_fwd_method,
        dispatch_bwd_method,
        combine_fwd_method,
        combine_bwd_method,
    )
    if key not in self._MOE_CACHE:
      cfg = pyconfig.initialize(
          [None, get_test_config_path()],
          run_name="batch_split_ragged_test",
          enable_checkpointing=False,
          model_name="deepseek3-tiny",
          override_model_config=True,
          base_emb_dim=emb_dim,
          base_mlp_dim=emb_dim * 2,
          base_moe_mlp_dim=emb_dim,
          num_experts=num_experts,
          num_experts_per_tok=topk,
          n_routing_groups=2,
          topk_routing_group=1,
          per_device_batch_size=per_device_batch_size,
          max_target_length=seq_len,
          ici_data_parallelism=dp,
          ici_fsdp_parallelism=fsdp,
          ici_expert_parallelism=ep,
          ici_tensor_parallelism=tp,
          sparse_matmul=True,
          use_ring_of_experts=False,
          use_ragged_sort=use_ragged_sort,
          ragged_buffer_factor=float(ragged_buffer_factor),
          dtype=dtype,
          weight_dtype="float32",
          matmul_precision="highest",
          float32_gate_logits=float32_gate_logits,
          shard_mode=shard_mode,
          check_vma=check_vma,
          moe_quantize_dispatch_fwd_method=dispatch_fwd_method,
          moe_quantize_dispatch_bwd_method=dispatch_bwd_method,
          moe_quantize_combine_fwd_method=combine_fwd_method,
          moe_quantize_combine_bwd_method=combine_bwd_method,
          skip_jax_distributed_system=True,
      )
      mesh = maxtext_utils.get_mesh_from_config(cfg)
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        m = nnx.eval_shape(
            lambda: moe.RoutedMoE(
                config=cfg,
                num_experts=cfg.num_experts,
                num_experts_per_tok=cfg.num_experts_per_tok,
                mesh=mesh,
                kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
                kernel_axes=("embed_moe", None),
                intermediate_dim=cfg.moe_mlp_dim,
                dtype=cfg.dtype,
                weight_dtype=cfg.weight_dtype,
                rngs=nnx.Rngs(params=0),
            )
        )
      self._MOE_CACHE[key] = (cfg, mesh, m)
    return self._MOE_CACHE[key]

  def _make_inputs(
      self,
      cfg,
      mesh,
      m,
      *,
      seed: int = 0,
      has_dens: bool = False,
      has_mask: bool = False,
      forced_sel: np.ndarray | None = None,
      spread_rows: bool = False,
      w_dtype: jnp.dtype | None = None,
      mask_np: np.ndarray | None = None,
  ):
    """Generates deterministic sharded `(x, route_in, specs)` test inputs."""
    rng = np.random.default_rng(seed)
    b = cfg.global_batch_size_to_train_on
    s = cfg.max_target_length
    emb = cfg.base_emb_dim
    k = cfg.num_experts_per_tok
    e = cfg.num_experts
    x_dtype = jnp.dtype(cfg.dtype)
    if w_dtype is None:
      w_dtype = jnp.float32 if cfg.float32_gate_logits else x_dtype

    x_np = rng.normal(size=(b, s, emb)).astype(np.float32)
    if spread_rows:
      scales = np.exp(rng.normal(scale=1.5, size=(b, s, 1))).astype(np.float32)
      x_np = x_np * scales
    w_np = rng.uniform(0.1, 1.5, size=(b, s, k)).astype(np.float32)
    if forced_sel is not None:
      sel_np = forced_sel.astype(np.int32)
    else:
      # Unique experts per token without replacement.
      sel_np = (
          np.stack([rng.choice(e, size=k, replace=False) for _ in range(b * s)], axis=0).reshape(b, s, k).astype(np.int32)
      )
    dens_np = rng.uniform(0.0, 1.0, size=(b, e)).astype(np.float32) if has_dens else None
    if has_mask and mask_np is None:
      mask_np = rng.uniform(size=(b, s)) > 0.25
      # Guarantee at least one True and one False token.
      mask_np[0, 0] = True
      mask_np[-1, -1] = False

    x = jnp.asarray(x_np, dtype=x_dtype)
    w = jnp.asarray(w_np, dtype=w_dtype)
    sel = jnp.asarray(sel_np, dtype=jnp.int32)
    dens = None if dens_np is None else jnp.asarray(dens_np, dtype=x_dtype)
    mask = None if mask_np is None else jnp.asarray(mask_np, dtype=jnp.bool_)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      specs = batch_split_ragged.ragged_specs(m, x, has_dens=has_dens, has_mask=has_mask)
      if cfg.shard_mode.value == "explicit":
        x = jax.device_put(x, NamedSharding(mesh, specs.input_pspec))
        w = jax.device_put(w, NamedSharding(mesh, specs.gate_pspec))
        sel = jax.device_put(sel, NamedSharding(mesh, specs.gate_pspec))
        if dens is not None:
          dens = jax.device_put(dens, NamedSharding(mesh, specs.dens_pspec))
        if mask is not None:
          mask = jax.device_put(mask, NamedSharding(mesh, specs.mask_pspec))
    return x, (w, sel, dens, mask), specs

  def test_no_module_level_moe_import(self):
    """`batch_split_ragged` must not hold a module-level import of `moe`."""
    self.assertNotIn("moe", batch_split_ragged.__dict__)

  @parameterized.named_parameters(
      ("ep2_explicit", 2, 2, "explicit", False, False),
      ("ep4_explicit", 4, 1, "explicit", False, True),
      ("ep2_auto", 2, 2, "auto", False, True),
      ("ep4_check_vma", 4, 1, "auto", True, False),
  )
  def test_identity_experts_dropless_parity(self, ep, fsdp, shard_mode, check_vma, has_dens):
    """`dispatch -> (y = x * w) -> combine` matches dense `sum_k w_k * x` for `rbf=-1`."""
    cfg, mesh, m = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        shard_mode=shard_mode,
        check_vma=check_vma,
        ragged_buffer_factor=-1.0,
    )
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=11, has_dens=has_dens)
    w, sel, dens, _ = route_in

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def roundtrip(x_in, r_in):
        x_recv, x_scale, route_ag = batch_split_ragged.dispatch(m, x_in, r_in)
        w_recv, dens_ag, sel_ag, mask_ag, meta = route_ag
        # Mask valid rows before weighting so NaN-filled empty tails never poison 0 * NaN.
        valid_counts = jnp.sum(meta.all_shards_group_sizes, axis=1)  # [T, EP]
        total_valid = jnp.sum(valid_counts, axis=-1, keepdims=True)  # [T, 1]
        valid_recv = jnp.arange(x_recv.shape[1])[None, :] < total_valid
        x_safe = jnp.where(valid_recv[..., None], x_recv, jnp.zeros((), x_recv.dtype))
        y_recv = (x_safe.astype(jnp.float32) * w_recv[..., None]).astype(x_recv.dtype)
        out = batch_split_ragged.combine(m, y_recv, x_in, route_ag)
        return out, x_scale, dens_ag, sel_ag, mask_ag, meta

      with mock.patch("jax.lax.empty", side_effect=_nan_empty):
        out, x_scale, dens_ag, sel_ag, mask_ag, meta = jax.jit(roundtrip)(x, route_in)

    self.assertIsNone(x_scale)
    self.assertIsNone(mask_ag)
    np.testing.assert_array_equal(np.asarray(sel_ag), np.asarray(sel))
    if has_dens:
      np.testing.assert_array_equal(np.asarray(dens_ag), np.asarray(dens))
    else:
      self.assertIsNone(dens_ag)

    out_ref, ash_ref, ggs_ref = _dense_identity_reference(
        np.asarray(x),
        np.asarray(w),
        np.asarray(sel),
        None,
        num_experts=cfg.num_experts,
        ep_size=ep,
        tok_axes=specs.tok_axes,
        ep_axis=specs.ep_axis,
        mesh=mesh,
        input_pspec=specs.input_pspec,
        rbf=-1.0,
        buffer_size=specs.buffer_size,
    )
    np.testing.assert_array_equal(np.asarray(meta.all_shards_group_sizes), ash_ref)
    np.testing.assert_array_equal(np.asarray(meta.global_group_sizes), ggs_ref)
    np.testing.assert_allclose(np.asarray(out), out_ref, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      ("ep2_rbf_0_5", 2, 2, 0.5, "explicit", False),
      ("ep4_rbf_0_5_check_vma", 4, 1, 0.5, "auto", True),
      ("ep4_rbf_1_0", 4, 1, 1.0, "explicit", False),
  )
  def test_identity_experts_forced_drops_contribute_zero(self, ep, fsdp, rbf, shard_mode, check_vma):
    """With `rbf > 0` and overflowing skew to shard 0, dropped slots contribute 0 without NaNs."""
    cfg, mesh, m = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        shard_mode=shard_mode,
        check_vma=check_vma,
        ragged_buffer_factor=rbf,
    )
    b = cfg.global_batch_size_to_train_on
    s = cfg.max_target_length
    k = cfg.num_experts_per_tok
    # Route all tokens to experts (0, 1) on shard 0 so shard 0 overflows `buffer_size`.
    forced_sel = np.broadcast_to(np.arange(k, dtype=np.int32)[None, None, :], (b, s, k)).copy()
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=23, forced_sel=forced_sel)
    w, sel, _, _ = route_in

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def roundtrip(x_in, r_in):
        x_recv, _, route_ag = batch_split_ragged.dispatch(m, x_in, r_in)
        w_recv, _, _, _, meta = route_ag
        # No explicit mask here: `rbf > 0` must zero-init `x_recv` and `w_recv` directly.
        y_recv = (x_recv.astype(jnp.float32) * w_recv[..., None]).astype(x_recv.dtype)
        out = batch_split_ragged.combine(m, y_recv, x_in, route_ag)
        return out, meta

      with mock.patch("jax.lax.empty", side_effect=_nan_empty):
        out, meta = jax.jit(roundtrip)(x, route_in)

    out_np = np.asarray(out)
    self.assertTrue(np.all(np.isfinite(out_np)))
    out_ref, ash_ref, ggs_ref = _dense_identity_reference(
        np.asarray(x),
        np.asarray(w),
        np.asarray(sel),
        None,
        num_experts=cfg.num_experts,
        ep_size=ep,
        tok_axes=specs.tok_axes,
        ep_axis=specs.ep_axis,
        mesh=mesh,
        input_pspec=specs.input_pspec,
        rbf=rbf,
        buffer_size=specs.buffer_size,
    )
    np.testing.assert_array_equal(np.asarray(meta.all_shards_group_sizes), ash_ref)
    np.testing.assert_array_equal(np.asarray(meta.global_group_sizes), ggs_ref)
    # Confirm overflow actually happened and dropped tokens became exact zeros.
    self.assertGreater(int(ash_ref[0, :, 0].sum()), specs.buffer_size)
    self.assertGreater(int(np.sum(np.all(out_np == 0.0, axis=-1))), 0)
    np.testing.assert_allclose(out_np, out_ref, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      ("ep2_dropless", 2, 2, -1.0, False, False),
      ("ep4_forced_drops_masked_dens", 4, 1, 0.5, True, True),
  )
  def test_dot_product_transpose_dispatch_and_combine(self, ep, fsdp, rbf, has_dens, has_mask):
    """`<dispatch(x, r), g> == <(x, r), dispatch_bwd(g)>` and `<combine(y), g> == <y, combine_bwd(g)>`."""
    cfg, mesh, m = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        shard_mode="explicit",
        ragged_buffer_factor=rbf,
    )
    b = cfg.global_batch_size_to_train_on
    s = cfg.max_target_length
    k = cfg.num_experts_per_tok
    forced_sel = None
    if rbf > 0:
      forced_sel = np.broadcast_to(np.arange(k, dtype=np.int32)[None, None, :], (b, s, k)).copy()
      forced_sel[0, 0, 0] = -1  # Include explicit -1 slot alongside token_mask.
    x, route_in, specs = self._make_inputs(
        cfg,
        mesh,
        m,
        seed=31,
        has_dens=has_dens,
        has_mask=has_mask,
        forced_sel=forced_sel,
    )
    w, _, dens, _ = route_in

    rng = np.random.default_rng(99)
    t_size = int(np.prod([mesh.shape[a] for a in specs.tok_axes]))
    g_x_recv = jnp.asarray(rng.normal(size=(t_size, specs.buffer_size, cfg.base_emb_dim)), dtype=jnp.float32)
    g_w_recv = jnp.asarray(rng.normal(size=(t_size, specs.buffer_size)), dtype=jnp.float32)
    y_recv = jnp.asarray(rng.normal(size=(t_size, specs.buffer_size, cfg.base_emb_dim)), dtype=jnp.float32)
    g_out = jnp.asarray(rng.normal(size=(b, s, cfg.base_emb_dim)), dtype=jnp.float32)
    g_dens = jnp.asarray(rng.normal(size=(b, cfg.num_experts)), dtype=jnp.float32) if has_dens else None

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      g_x_recv = jax.device_put(g_x_recv, NamedSharding(mesh, specs.x_recv_pspec))
      g_w_recv = jax.device_put(g_w_recv, NamedSharding(mesh, specs.w_recv_pspec))
      y_recv = jax.device_put(y_recv, NamedSharding(mesh, specs.y_recv_pspec))
      g_out = jax.device_put(g_out, NamedSharding(mesh, specs.output_pspec))
      if g_dens is not None:
        g_dens = jax.device_put(g_dens, NamedSharding(mesh, specs.dens_pspec))

      def run_checks(x_in, r_in, g_xr, g_wr, g_d, y_r, g_o):  # pylint: disable=too-many-positional-arguments
        x_recv, _, route_ag = batch_split_ragged.dispatch(m, x_in, r_in)
        w_recv, dens_ag, _, _, _ = route_ag
        g_r_ag_diff = (g_wr, g_d) if has_dens else (g_wr,)
        g_x, g_r_in_diff = batch_split_ragged.dispatch_bwd(m, x_in, r_in, g_xr, g_r_ag_diff, route_ag)

        c_out = batch_split_ragged.combine(m, y_r, x_in, route_ag)
        g_y_recv = batch_split_ragged.combine_bwd(m, g_o, x_in, route_ag)
        return x_recv, w_recv, dens_ag, g_x, g_r_in_diff, c_out, g_y_recv

      x_recv, w_recv, dens_ag, g_x, g_r_in_diff, c_out, g_y_recv = jax.jit(run_checks)(
          x, route_in, g_x_recv, g_w_recv, g_dens, y_recv, g_out
      )

    lhs_disp = float(jnp.sum(x_recv * g_x_recv) + jnp.sum(w_recv * g_w_recv))
    rhs_disp = float(jnp.sum(x * g_x) + jnp.sum(w * g_r_in_diff[0]))
    if has_dens:
      lhs_disp += float(jnp.sum(dens_ag * g_dens))
      rhs_disp += float(jnp.sum(dens * g_r_in_diff[1]))
    self.assertAlmostEqual(lhs_disp, rhs_disp, delta=max(abs(lhs_disp), 1.0) * 1e-4)

    lhs_comb = float(jnp.sum(c_out * g_out))
    rhs_comb = float(jnp.sum(y_recv * g_y_recv))
    self.assertAlmostEqual(lhs_comb, rhs_comb, delta=max(abs(lhs_comb), 1.0) * 1e-4)

  @parameterized.named_parameters(
      ("f32_unquantized", "float32", True, "", ""),
      ("bf16_weights_unquantized", "bfloat16", False, "", ""),
      ("bf16_fp8_rowwise_dispatch", "bfloat16", False, "rowwise", "rowwise"),
  )
  def test_dispatch_bwd_matches_jax_vjp(self, dtype, f32_gate, disp_fwd_m, disp_bwd_m):
    """Explicit `dispatch_bwd` matches `jax.vjp(dispatch)` (and `eval_shape` probe succeeds)."""
    cfg, mesh, m = self._build_moe(
        ep=4,
        fsdp=1,
        dtype=dtype,
        float32_gate_logits=f32_gate,
        shard_mode="explicit",
        ragged_buffer_factor=0.75,
        dispatch_fwd_method=disp_fwd_m,
        dispatch_bwd_method=disp_bwd_m,
    )
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=41, has_dens=True, has_mask=True, spread_rows=True)
    w, sel, dens, mask = route_in
    rng = np.random.default_rng(42)
    t_size = int(np.prod([mesh.shape[a] for a in specs.tok_axes]))
    g_x_recv = jax.device_put(
        jnp.asarray(rng.normal(size=(t_size, specs.buffer_size, cfg.base_emb_dim)), dtype=x.dtype),
        NamedSharding(mesh, specs.x_recv_pspec),
    )
    g_w_recv = jax.device_put(
        jnp.asarray(rng.normal(size=(t_size, specs.buffer_size)), dtype=jnp.float32),
        NamedSharding(mesh, specs.w_recv_pspec),
    )
    g_dens = jax.device_put(
        jnp.asarray(rng.normal(size=dens.shape), dtype=dens.dtype),
        NamedSharding(mesh, specs.dens_pspec),
    )

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def _run(x_in, w_in, d_in, g_xr, g_wr, g_d):  # pylint: disable=too-many-positional-arguments
        r_in = (w_in, sel, d_in, mask)

        def _disp_diff(x_, w_, d_):
          xv, _, rag = batch_split_ragged.dispatch(m, x_, (w_, sel, d_, mask))
          return xv, rag[0], rag[1]

        (_, _, _), vjp_fn = jax.vjp(_disp_diff, x_in, w_in, d_in)
        g_x_vjp, g_w_vjp, g_d_vjp = vjp_fn((g_xr, g_wr, g_d))

        _, _, rag_full = batch_split_ragged.dispatch(m, x_in, r_in)
        g_x_exp, (g_w_exp, g_d_exp) = batch_split_ragged.dispatch_bwd(m, x_in, r_in, g_xr, (g_wr, g_d), rag_full)
        return (g_x_exp, g_w_exp, g_d_exp), (g_x_vjp, g_w_vjp, g_d_vjp)

      # Probe under `eval_shape` (as `_probe_replicated_reduction_axes` does).
      abs_out = jax.eval_shape(_run, x, w, dens, g_x_recv, g_w_recv, g_dens)
      self.assertEqual(abs_out[0][0].dtype, abs_out[1][0].dtype)
      self.assertEqual(abs_out[0][1].dtype, abs_out[1][1].dtype)

      (g_x_exp, g_w_exp, g_d_exp), (g_x_vjp, g_w_vjp, g_d_vjp) = jax.jit(_run)(x, w, dens, g_x_recv, g_w_recv, g_dens)

    self.assertEqual(g_x_exp.dtype, x.dtype)
    self.assertEqual(g_w_exp.dtype, w.dtype)
    self.assertEqual(g_d_exp.dtype, dens.dtype)
    np.testing.assert_allclose(np.asarray(g_x_exp, np.float32), np.asarray(g_x_vjp, np.float32), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(g_w_exp, np.float32), np.asarray(g_w_vjp, np.float32), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(g_d_exp, np.float32), np.asarray(g_d_vjp, np.float32), rtol=0.0, atol=0.0)

  def test_dispatch_bwd_fixed_eval_shape_vjp_probe(self):
    """`jax.eval_shape` of `jax.vjp(dispatch)` with `fixed,16.0`/`fixed,1024.0` matches explicit `dispatch_bwd`."""
    cfg, mesh, m = self._build_moe(
        ep=4,
        fsdp=1,
        dtype="bfloat16",
        float32_gate_logits=False,
        shard_mode="explicit",
        ragged_buffer_factor=1.5,
        dispatch_fwd_method="fixed,16.0",
        dispatch_bwd_method="fixed,1024.0",
    )
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=45, has_dens=True, has_mask=True)
    w, sel, dens, mask = route_in
    t_size = int(np.prod([mesh.shape[a] for a in specs.tok_axes]))
    g_x_recv = jax.ShapeDtypeStruct((t_size, specs.buffer_size, cfg.base_emb_dim), x.dtype)
    g_w_recv = jax.ShapeDtypeStruct((t_size, specs.buffer_size), jnp.float32)
    g_dens = jax.ShapeDtypeStruct(dens.shape, dens.dtype)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def _probe(x_in, w_in, d_in, g_xr, g_wr, g_d):  # pylint: disable=too-many-positional-arguments
        def _disp_diff(x_, w_, d_):
          xv, _, rag = batch_split_ragged.dispatch(m, x_, (w_, sel, d_, mask))
          return xv, rag[0], rag[1]

        _, vjp_fn = jax.vjp(_disp_diff, x_in, w_in, d_in)
        g_x_vjp, g_w_vjp, g_d_vjp = vjp_fn((g_xr, g_wr, g_d))

        _, _, rag_full = batch_split_ragged.dispatch(m, x_in, (w_in, sel, d_in, mask))
        g_x_exp, (g_w_exp, g_d_exp) = batch_split_ragged.dispatch_bwd(
            m, x_in, (w_in, sel, d_in, mask), g_xr, (g_wr, g_d), rag_full
        )
        return (g_x_exp, g_w_exp, g_d_exp), (g_x_vjp, g_w_vjp, g_d_vjp)

      exp_abs, vjp_abs = jax.eval_shape(_probe, x, w, dens, g_x_recv, g_w_recv, g_dens)

    for got, want in zip(exp_abs, vjp_abs, strict=True):
      self.assertEqual(got.shape, want.shape)
      self.assertEqual(got.dtype, want.dtype)
      self.assertEqual(got.sharding, want.sharding)

  @parameterized.named_parameters(
      ("minus_one_only", False, True),
      ("token_mask_only", True, False),
      ("both_mask_and_minus_one", True, True),
  )
  def test_token_mask_and_minus_one_excluded_from_group_sizes(self, use_token_mask, use_minus_one):
    """Masked tokens and `-1` slots are excluded from group sizes and contribute 0."""
    cfg, mesh, m = self._build_moe(ep=4, fsdp=1, shard_mode="explicit", ragged_buffer_factor=-1.0)
    b = cfg.global_batch_size_to_train_on
    s = cfg.max_target_length
    k = cfg.num_experts_per_tok
    e = cfg.num_experts
    rng = np.random.default_rng(55)
    sel_np = (
        np.stack([rng.choice(e, size=k, replace=False) for _ in range(b * s)], axis=0).reshape(b, s, k).astype(np.int32)
    )
    if use_minus_one:
      # Mix single-slot -1 and full-token -1.
      sel_np[0, 1, 0] = -1
      sel_np[-1, 0, :] = -1
    mask_np = None
    if use_token_mask:
      mask_np = np.ones((b, s), dtype=bool)
      mask_np[1, 2] = False
      mask_np[-2, -1] = False

    x, route_in, specs = self._make_inputs(
        cfg, mesh, m, seed=56, has_mask=use_token_mask, forced_sel=sel_np, mask_np=mask_np
    )
    w, sel, _, mask = route_in

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def run(x_in, r_in):
        x_recv, _, route_ag = batch_split_ragged.dispatch(m, x_in, r_in)
        w_recv, _, _, _, meta = route_ag
        y_recv = x_recv * w_recv[..., None]
        out = batch_split_ragged.combine(m, y_recv, x_in, route_ag)
        g_x, (g_w,) = batch_split_ragged.dispatch_bwd(
            m, x_in, r_in, jnp.ones_like(x_recv), (jnp.ones_like(w_recv),), route_ag
        )
        return out, meta, g_x, g_w

      out, meta, g_x, g_w = jax.jit(run)(x, route_in)

    out_ref, ash_ref, ggs_ref = _dense_identity_reference(
        np.asarray(x),
        np.asarray(w),
        np.asarray(sel),
        None if mask is None else np.asarray(mask),
        num_experts=e,
        ep_size=4,
        tok_axes=specs.tok_axes,
        ep_axis=specs.ep_axis,
        mesh=mesh,
        input_pspec=specs.input_pspec,
        rbf=-1.0,
        buffer_size=specs.buffer_size,
    )
    valid_slots = (sel_np >= 0) & (sel_np < e)
    if mask_np is not None:
      valid_slots = valid_slots & mask_np[..., None]

    # Sum of group sizes per EP slice equals total valid slots in that EP slice.
    for t_idx in range(ggs_ref.shape[0]):
      self.assertEqual(int(ggs_ref[t_idx].sum()), int(ash_ref[t_idx].sum()))
    self.assertEqual(int(np.sum(ggs_ref)) // 4, int(np.sum(valid_slots)))
    np.testing.assert_array_equal(np.asarray(meta.all_shards_group_sizes), ash_ref)
    np.testing.assert_array_equal(np.asarray(meta.global_group_sizes), ggs_ref)
    np.testing.assert_allclose(np.asarray(out), out_ref, rtol=1e-5, atol=1e-5)

    # Invalid slots receive exact zero gradient in dispatch_bwd.
    g_w_np = np.asarray(g_w)
    np.testing.assert_array_equal(g_w_np[~valid_slots], 0.0)
    fully_invalid_tokens = ~np.any(valid_slots, axis=-1)
    np.testing.assert_array_equal(np.asarray(g_x)[fully_invalid_tokens], 0.0)

  def _assert_sharding_matches(self, arr: jax.Array, mesh, expected_pspec: P, shard_mode: str, label: str):
    """Verifies `arr.sharding` matches `expected_pspec` under explicit or auto shard mode."""
    expected = NamedSharding(mesh, expected_pspec)
    self.assertTrue(
        arr.sharding.is_equivalent_to(expected, arr.ndim),
        f"{label}: {arr.sharding} not equivalent to {expected} for ndim={arr.ndim}",
    )
    if shard_mode == "explicit":
      self.assertEqual(arr.sharding, expected, label)
    else:
      # Auto-mode GSPMD strips trailing replicated (`None`) axes from `PartitionSpec`.
      padded_spec = tuple(arr.sharding.spec) + (None,) * (arr.ndim - len(arr.sharding.spec))
      self.assertEqual(padded_spec, tuple(expected_pspec), label)

  @parameterized.named_parameters(
      ("ep2_rowwise", 2, "rowwise"),
      ("ep4_rowwise", 4, "rowwise"),
      ("ep2_fixed", 2, "fixed"),
      ("ep4_fixed", 4, "fixed"),
  )
  def test_fp8_wire_close_to_bf16(self, ep, mode):
    """FP8 `'rowwise'` and `'fixed'` wires across all 4 legs track unquantized BF16 in fwd and bwd."""
    fsdp = 4 // ep
    if mode == "rowwise":
      fwd_method = bwd_method = "rowwise"
      spread_rows = True
    else:
      fwd_method = "fixed,16.0"
      bwd_method = "fixed,1024.0"
      spread_rows = False
    cfg_ref, mesh, m_ref = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        emb_dim=64,
        dtype="bfloat16",
        float32_gate_logits=False,
        shard_mode="explicit",
        ragged_buffer_factor=-1.0,
    )
    cfg_q, _, m_q = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        emb_dim=64,
        dtype="bfloat16",
        float32_gate_logits=False,
        shard_mode="explicit",
        ragged_buffer_factor=-1.0,
        dispatch_fwd_method=fwd_method,
        dispatch_bwd_method=bwd_method,
        combine_fwd_method=fwd_method,
        combine_bwd_method=bwd_method,
    )
    x, route_in, specs = self._make_inputs(cfg_ref, mesh, m_ref, seed=71, spread_rows=spread_rows)
    rng = np.random.default_rng(72)
    g_out = jax.device_put(
        jnp.asarray(rng.normal(size=x.shape), dtype=jnp.bfloat16),
        NamedSharding(mesh, specs.output_pspec),
    )

    def _run(m_obj, cfg_obj):
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_obj.logical_axis_rules):

        def fn(x_in, r_in, g_o):
          x_recv, _, route_ag = batch_split_ragged.dispatch(m_obj, x_in, r_in)
          w_recv = route_ag[0]
          y_recv = (x_recv.astype(jnp.float32) * w_recv[..., None]).astype(x_recv.dtype)
          out = batch_split_ragged.combine(m_obj, y_recv, x_in, route_ag)
          g_y_recv = batch_split_ragged.combine_bwd(m_obj, g_o, x_in, route_ag)
          # Differentiate y_recv = x_recv * w_recv w.r.t. x_recv and w_recv.
          g_x_recv = (g_y_recv.astype(jnp.float32) * w_recv[..., None]).astype(x_recv.dtype)
          g_w_recv = jnp.sum(g_y_recv.astype(jnp.float32) * x_recv.astype(jnp.float32), axis=-1)
          g_x, (g_w,) = batch_split_ragged.dispatch_bwd(m_obj, x_in, r_in, g_x_recv, (g_w_recv,), route_ag)
          return out, g_y_recv, g_x, g_w

        return jax.jit(fn)(x, route_in, g_out)

    out_ref, gy_ref, gx_ref, gw_ref = _run(m_ref, cfg_ref)
    out_q, gy_q, gx_q, gw_q = _run(m_q, cfg_q)

    def _rel_err(got, want):
      g32 = np.asarray(got, np.float32)
      w32 = np.asarray(want, np.float32)
      return float(np.linalg.norm(g32 - w32) / max(np.linalg.norm(w32), 1e-30))

    for name, got, want, tol in [
        ("out", out_q, out_ref, 0.06),
        ("combine_bwd", gy_q, gy_ref, 0.09),
        ("dispatch_bwd_x", gx_q, gx_ref, 0.09),
        ("dispatch_bwd_w", gw_q, gw_ref, 0.18),
    ]:
      err = _rel_err(got, want)
      self.assertGreater(err, 0.0, f"{mode} {name} unexpectedly identical to unquantized")
      self.assertLess(err, tol, f"{mode} {name} FP8 wire rel err too large: {err}")

  @parameterized.named_parameters(
      ("ep2_fsdp2_explicit", 2, 2, 1, "explicit", False),
      ("ep2_fsdp2_auto", 2, 2, 1, "auto", False),
      ("ep2_fsdp2_check_vma", 2, 2, 1, "auto", True),
      ("ep4_fsdp1_explicit", 4, 1, 1, "explicit", False),
      ("ep4_fsdp1_auto", 4, 1, 1, "auto", False),
      ("ep4_fsdp1_check_vma", 4, 1, 1, "auto", True),
      ("ep2_fsdp1_tp2_explicit", 2, 1, 2, "explicit", False),
  )
  def test_output_shardings_match_ragged_specs(self, ep, fsdp, tp, shard_mode, check_vma):
    """All primitive outputs match `ragged_specs` across EP=2/4, explicit/auto, check_vma, and TP."""
    cfg, mesh, m = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        tp=tp,
        shard_mode=shard_mode,
        check_vma=check_vma,
        ragged_buffer_factor=1.5,
    )
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=81, has_dens=True, has_mask=True)
    b = cfg.global_batch_size_to_train_on
    s = cfg.max_target_length
    emb = cfg.base_emb_dim
    t_size = int(np.prod([mesh.shape[a] for a in specs.tok_axes]))
    y_recv_in = jnp.zeros((t_size, specs.buffer_size, emb // tp), dtype=x.dtype)
    g_out_in = jnp.zeros((b, s, emb // tp), dtype=x.dtype)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      if shard_mode == "explicit":
        y_recv_in = jax.device_put(y_recv_in, NamedSharding(mesh, specs.y_recv_pspec))
        g_out_in = jax.device_put(g_out_in, NamedSharding(mesh, specs.output_pspec))

      def run_all(x_in, r_in, y_in, g_o):
        x_recv, _, route_ag = batch_split_ragged.dispatch(m, x_in, r_in)
        w_recv, dens_ag, sel_ag, mask_ag, meta = route_ag
        c_out = batch_split_ragged.combine(m, y_in, x_in, route_ag)
        g_y_recv = batch_split_ragged.combine_bwd(m, g_o, x_in, route_ag)
        g_x, (g_w, g_d) = batch_split_ragged.dispatch_bwd(
            m, x_in, r_in, jnp.zeros_like(x_recv), (jnp.zeros_like(w_recv), jnp.zeros_like(dens_ag)), route_ag
        )
        return x_recv, w_recv, dens_ag, sel_ag, mask_ag, meta, c_out, g_y_recv, g_x, g_w, g_d

      x_recv, w_recv, dens_ag, sel_ag, mask_ag, meta, c_out, g_y_recv, g_x, g_w, g_d = jax.jit(run_all)(
          x, route_in, y_recv_in, g_out_in
      )

    if tp > 1:
      self.assertEqual(specs.output_pspec[2], "tensor")
      self.assertEqual(specs.y_recv_pspec[2], "tensor")
    self._assert_sharding_matches(x_recv, mesh, specs.x_recv_pspec, shard_mode, "x_recv")
    self._assert_sharding_matches(w_recv, mesh, specs.w_recv_pspec, shard_mode, "w_recv")
    self._assert_sharding_matches(dens_ag, mesh, specs.dens_pspec, shard_mode, "dens")
    self._assert_sharding_matches(sel_ag, mesh, specs.gate_pspec, shard_mode, "sel")
    self._assert_sharding_matches(mask_ag, mesh, specs.mask_pspec, shard_mode, "mask")
    self._assert_sharding_matches(
        meta.sort_indices, mesh, specs.meta_pspecs.sort_indices, shard_mode, "meta.sort_indices"
    )
    self._assert_sharding_matches(
        meta.all_shards_group_sizes,
        mesh,
        specs.meta_pspecs.all_shards_group_sizes,
        shard_mode,
        "meta.all_shards_group_sizes",
    )
    self._assert_sharding_matches(
        meta.global_group_sizes,
        mesh,
        specs.meta_pspecs.global_group_sizes,
        shard_mode,
        "meta.global_group_sizes",
    )
    self._assert_sharding_matches(c_out, mesh, specs.output_pspec, shard_mode, "combine_out")
    self._assert_sharding_matches(g_y_recv, mesh, specs.y_recv_pspec, shard_mode, "combine_bwd")
    self._assert_sharding_matches(g_x, mesh, specs.input_pspec, shard_mode, "dispatch_bwd_x")
    self._assert_sharding_matches(g_w, mesh, specs.gate_pspec, shard_mode, "dispatch_bwd_w")
    self._assert_sharding_matches(g_d, mesh, specs.dens_pspec, shard_mode, "dispatch_bwd_dens")

  def test_ragged_specs_rejects_batch_not_sharded_by_ep(self):
    """When batch=1 so EP is absent from `tok_axes`, `ragged_specs` raises `NotImplementedError`."""
    cfg, mesh, m = self._build_moe(ep=2, fsdp=2, shard_mode="explicit")
    x_decode = jax.ShapeDtypeStruct((1, cfg.max_target_length, cfg.base_emb_dim), jnp.float32)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      with self.assertRaisesRegex(NotImplementedError, "EP axes"):
        batch_split_ragged.ragged_specs(m, x_decode, has_dens=False, has_mask=False)

  @parameterized.parameters(-1.0, 0.5, 2.0)
  def test_ep1_fallback_parity(self, rbf_override):
    """When `num_ep == 1`, primitives stay dropless (`buffer_size == N * K`) and match dense reference."""
    cfg, mesh, m = self._build_moe(ep=1, fsdp=4, shard_mode="explicit", ragged_buffer_factor=-1.0)
    patch_ctx = (
        mock.patch.object(m, "get_ragged_buffer_factor", return_value=rbf_override)
        if rbf_override > 0.0
        else mock.patch.object(m, "get_ragged_buffer_factor", return_value=-1.0)
    )
    with patch_ctx:
      x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=91, has_dens=True, has_mask=True)
      w, sel, dens, mask = route_in
      self.assertEqual(specs.num_ep, 1)
      expected_n_slots = (
          (cfg.global_batch_size_to_train_on // jax.device_count()) * cfg.max_target_length * cfg.num_experts_per_tok
      )
      self.assertEqual(specs.buffer_size, expected_n_slots)

      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

        def roundtrip(x_in, r_in):
          x_recv, _, route_ag = batch_split_ragged.dispatch(m, x_in, r_in)
          w_recv, _, _, _, _ = route_ag
          y_recv = x_recv * w_recv[..., None]
          out = batch_split_ragged.combine(m, y_recv, x_in, route_ag)
          g_y_recv = batch_split_ragged.combine_bwd(m, jnp.ones_like(out), x_in, route_ag)
          g_x, (g_w, _) = batch_split_ragged.dispatch_bwd(
              m, x_in, r_in, jnp.ones_like(x_recv), (jnp.ones_like(w_recv), jnp.ones_like(dens)), route_ag
          )
          return out, g_y_recv, g_x, g_w

        out, g_y_recv, g_x, g_w = jax.jit(roundtrip)(x, route_in)

    out_ref, _, _ = _dense_identity_reference(
        np.asarray(x),
        np.asarray(w),
        np.asarray(sel),
        np.asarray(mask),
        num_experts=cfg.num_experts,
        ep_size=1,
        tok_axes=specs.tok_axes,
        ep_axis=specs.ep_axis,
        mesh=mesh,
        input_pspec=specs.input_pspec,
        rbf=-1.0,
        buffer_size=specs.buffer_size,
    )
    np.testing.assert_allclose(np.asarray(out), out_ref, rtol=1e-5, atol=1e-5)
    self.assertEqual(g_y_recv.sharding, NamedSharding(mesh, specs.y_recv_pspec))
    self.assertEqual(g_x.sharding, NamedSharding(mesh, specs.input_pspec))
    self.assertEqual(g_w.sharding, NamedSharding(mesh, specs.gate_pspec))


if __name__ == "__main__":
  absltest.main()
