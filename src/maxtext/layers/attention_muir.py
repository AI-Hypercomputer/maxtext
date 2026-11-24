# Copyright 2026 Google LLC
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

"""Muir linear attention token mixer layer (Flax NNX).

Implements the Muir token mixer from "Muir: Linear Attention with
Sensitivity-Allocated Gating and Matched-Filter Readout"
(https://arxiv.org/abs/2611.08376):

- Fused head-partitioned QKV input projection followed by a causal depthwise
  1D short convolution (default 4 taps) and SiLU activation.
- Sensitivity-allocated low-rank gate bottleneck projecting to
  ``R_tot = 2 * rank_fb + 3 * rank_gwq`` lanes (default ``64`` for ``(f, b)``
  and ``128`` for ``(g, w, q)``), with zero-initialized dynamic query-gain
  projection so ``gamma_dyn = 2 * sigmoid(z_q) == 1.0`` at step 0.
- Multi-timescale 4-band retention initialization ``(a_log, c_f)`` and
  matched-filter readout gain ``gamma_t = gamma_stat * gamma_dyn``.
- Chunkwise recurrence via ``muir_chunkwise`` (VMEM-fused Pallas TPU kernel
  ``"pl_chunkwise"`` on TPU, pure-JAX boundary-pivoted solver
  ``"jax_chunkwise"``, or sequential oracle ``"jax_sequential"``) wrapped in
  ``jax.shard_map`` over ``(batch, head)`` mesh axes, with VMEM-fused per-head
  ``RMSNorm(o) * SiLU(z_g)`` epilogue and output projection ``out_proj``.
"""

import functools
import math
from typing import Literal

from flax import nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from maxtext.common.common_types import Array
from maxtext.common.common_types import Config
from maxtext.common.common_types import DType
from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.common.common_types import ShardMode
from maxtext.kernels.muir import dispatch
from maxtext.kernels.muir import jax_sequential
from maxtext.kernels.muir import pl_chunkwise
from maxtext.layers.initializers import NdInitializer
from maxtext.layers.linears import DenseGeneral
from maxtext.layers.quantizations import AqtQuantization as Quant
from maxtext.utils.sharding import create_sharding
from maxtext.utils.sharding import get_logical_axis_rules
from maxtext.utils.sharding import logical_to_mesh_axes
from maxtext.utils.sharding import remove_incompatible_mesh_axes_from_partition_spec

_INIT_STD = 0.02
_A_BANDS: tuple[tuple[float, float], ...] = (
    (1.0, 2.0),
    (2.0, 4.0),
    (4.0, 8.0),
    (8.0, 16.0),
)
_DT_BANDS: tuple[tuple[float, float], ...] = (
    (0.001, 0.004),
    (0.004, 0.015),
    (0.015, 0.05),
    (0.05, 0.15),
)


def _normal_nd_init(stddev: float) -> NdInitializer:
  """Returns a fixed-stddev normal initializer compatible with DenseGeneral."""

  def init_fn(key, shape, dtype, in_axis, out_axis):
    del in_axis, out_axis
    return (jax.random.normal(key, shape, dtype=jnp.float32) * stddev).astype(dtype)

  return init_fn


def _zeros_nd_init() -> NdInitializer:
  """Returns an exact-zero initializer compatible with DenseGeneral."""

  def init_fn(key, shape, dtype, in_axis, out_axis):
    del key, in_axis, out_axis
    return jnp.zeros(shape, dtype=dtype)

  return init_fn


def _init_multiscale_retention(rng_a: Array, rng_dt: Array, num_heads: int, head_dim: int) -> tuple[Array, Array]:
  """Initializes 4-band multi-timescale retention parameters ``(a_log, c_f)``."""
  a_list = []
  dt_list = []
  for h in range(num_heads):
    band_idx = min(int((h / max(num_heads, 1)) * 4), 3)
    a_min, a_max = _A_BANDS[band_idx]
    dt_min, dt_max = _DT_BANDS[band_idx]
    a_h = jax.random.uniform(
        jax.random.fold_in(rng_a, h),
        (1,),
        minval=a_min,
        maxval=a_max,
        dtype=jnp.float32,
    )
    u_dt = jax.random.uniform(jax.random.fold_in(rng_dt, h), (head_dim,), dtype=jnp.float32)
    dt_h = jnp.exp(u_dt * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
    a_list.append(jnp.log(a_h))
    dt_list.append(dt_h)
  a_log = jnp.concatenate(a_list, axis=0)
  dt_clipped = jnp.clip(jnp.stack(dt_list, axis=0), min=1e-4)
  # Invert softplus so softplus(c_f) == dt_init at step 0.
  c_f = dt_clipped + jnp.log(-jnp.expm1(-dt_clipped))
  return a_log, c_f


class MuirAttention(nnx.Module):
  """Flax NNX Muir linear attention mixer with TP/FSDP sharding support."""

  def __init__(
      self,
      config: Config | None = None,
      *,
      emb_dim: int = 2048,
      num_heads: int = 16,
      head_dim: int = 128,
      num_layers: int = 24,
      chunk_size: int = 256,
      conv_kernel_size: int = 4,
      rank_fb: int = 64,
      rank_gwq: int = 128,
      rms_norm_eps: float = 1e-5,
      backend: Literal["auto", "pl_chunkwise", "jax_chunkwise", "jax_sequential"] = "auto",
      rematerialize_in_kernel: bool = False,
      dtype: DType = jnp.bfloat16,
      weight_dtype: DType = jnp.float32,
      shard_mode: ShardMode = ShardMode.AUTO,
      matmul_precision: str = "default",
      parameter_memory_host_offload: bool = False,
      mesh: Mesh | None = None,
      quant: Quant | None = None,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.quant = quant
    if config is not None:
      self.emb_dim = config.emb_dim
      self.num_heads = (
          getattr(config, "muir_num_heads", 0) or config.num_query_heads
      )
      self.head_dim = getattr(config, "muir_head_dim", 0) or config.head_dim
      self.num_layers = config.num_decoder_layers
      self.chunk_size = config.muir_chunk_size
      self.conv_kernel_size = config.muir_conv_kernel_size
      self.rank_fb = config.muir_rank_fb
      self.rank_gwq = config.muir_rank_gwq
      self.rms_norm_eps = config.normalization_layer_epsilon
      self.backend = config.muir_backend
      self.rematerialize_in_kernel = config.muir_rematerialize_in_kernel
      self.dtype = config.dtype
      self.weight_dtype = config.weight_dtype
      self.shard_mode = config.shard_mode
      self.matmul_precision = config.matmul_precision
      self.parameter_memory_host_offload = config.parameter_memory_host_offload
    else:
      self.emb_dim = emb_dim
      self.num_heads = num_heads
      self.head_dim = head_dim
      self.num_layers = num_layers
      self.chunk_size = chunk_size
      self.conv_kernel_size = conv_kernel_size
      self.rank_fb = rank_fb
      self.rank_gwq = rank_gwq
      self.rms_norm_eps = rms_norm_eps
      self.backend = backend
      self.rematerialize_in_kernel = rematerialize_in_kernel
      self.dtype = dtype
      self.weight_dtype = weight_dtype
      self.shard_mode = shard_mode
      self.matmul_precision = matmul_precision
      self.parameter_memory_host_offload = parameter_memory_host_offload

    self.r_total = 2 * self.rank_fb + 3 * self.rank_gwq
    in_init = _normal_nd_init(_INIT_STD)
    out_std = _INIT_STD / math.sqrt(2.0 * max(self.num_layers, 1))
    out_init = _normal_nd_init(out_std)

    # Fused QKV projection partitioned along heads so each TP shard owns its
    # local [q_h, k_h, v_h] channels prior to depthwise ShortConv.
    self.in_proj_qkv = DenseGeneral(
        in_features_shape=self.emb_dim,
        out_features_shape=(self.num_heads, 3, self.head_dim),
        axis=-1,
        kernel_init=in_init,
        kernel_axes=("embed_attn", "heads", None, None),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        quant=self.quant,
        shard_mode=self.shard_mode,
        matmul_precision=self.matmul_precision,
        parameter_memory_host_offload=self.parameter_memory_host_offload,
        mesh=self.mesh,
        rngs=rngs,
    )

    conv_val = (
        jax.random.normal(
            rngs.params(),
            (self.conv_kernel_size, self.num_heads, 3, self.head_dim),
            dtype=jnp.float32,
        )
        * _INIT_STD
    )
    self.w_conv = nnx.Param(conv_val, sharding=(None, "heads", None, None))

    # Sensitivity-allocated low-rank gate bottleneck: shared down-projection
    # into R_tot = 2*rank_fb + 3*rank_gwq lanes, followed by head-partitioned
    # up-projections for (f, b) at rank_fb and (g, w, q) at rank_gwq.
    self.gate_down = DenseGeneral(
        in_features_shape=self.emb_dim,
        out_features_shape=self.r_total,
        axis=-1,
        kernel_init=in_init,
        kernel_axes=("embed_attn", None),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        quant=self.quant,
        shard_mode=self.shard_mode,
        matmul_precision=self.matmul_precision,
        parameter_memory_host_offload=self.parameter_memory_host_offload,
        mesh=self.mesh,
        rngs=rngs,
    )

    def _make_gate_up(in_rank: int, init_fn: NdInitializer) -> DenseGeneral:
      return DenseGeneral(
          in_features_shape=in_rank,
          out_features_shape=(self.num_heads, self.head_dim),
          axis=-1,
          kernel_init=init_fn,
          kernel_axes=(None, "heads", None),
          dtype=self.dtype,
          weight_dtype=self.weight_dtype,
          quant=self.quant,
          shard_mode=self.shard_mode,
          matmul_precision=self.matmul_precision,
          parameter_memory_host_offload=self.parameter_memory_host_offload,
          mesh=self.mesh,
          rngs=rngs,
      )

    self.gate_up_f = _make_gate_up(self.rank_fb, in_init)
    self.gate_up_b = _make_gate_up(self.rank_fb, in_init)
    self.gate_up_g = _make_gate_up(self.rank_gwq, in_init)
    self.gate_up_w = _make_gate_up(self.rank_gwq, in_init)
    # Zero-initialized so z_q == 0 and gamma_dyn = 2 * sigmoid(z_q) == 1.0.
    self.gate_up_q = _make_gate_up(self.rank_gwq, _zeros_nd_init())

    zeros_hd = jnp.zeros((self.num_heads, self.head_dim), dtype=jnp.float32)
    self.c_b = nnx.Param(zeros_hd, sharding=("heads", None))
    self.c_g = nnx.Param(zeros_hd, sharding=("heads", None))
    self.c_w = nnx.Param(zeros_hd, sharding=("heads", None))
    self.c_q = nnx.Param(zeros_hd, sharding=("heads", None))

    a_log_val, c_f_val = _init_multiscale_retention(rngs.params(), rngs.params(), self.num_heads, self.head_dim)
    self.a_log = nnx.Param(a_log_val, sharding=("heads",))
    self.c_f = nnx.Param(c_f_val, sharding=("heads", None))
    self.gamma_stat = nnx.Param(
        jnp.ones((self.num_heads, self.head_dim), dtype=jnp.float32),
        sharding=("heads", None),
    )
    self.w_rms = nnx.Param(
        jnp.ones((self.num_heads, self.head_dim), dtype=jnp.float32),
        sharding=("heads", None),
    )

    self.out_proj = DenseGeneral(
        in_features_shape=(self.num_heads, self.head_dim),
        out_features_shape=self.emb_dim,
        axis=(-2, -1),
        kernel_init=out_init,
        kernel_axes=("heads", None, "embed_attn"),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        quant=self.quant,
        shard_mode=self.shard_mode,
        matmul_precision=self.matmul_precision,
        parameter_memory_host_offload=self.parameter_memory_host_offload,
        mesh=self.mesh,
        rngs=rngs,
    )

  def _is_tpu_target(self) -> bool:
    if self.mesh is not None and self.mesh.devices.size > 0:
      return self.mesh.devices.flat[0].platform == "tpu"
    return jax.default_backend() == "tpu"

  def _target_device_kind(self) -> str:
    if self.mesh is not None and self.mesh.devices.size > 0:
      return getattr(self.mesh.devices.flat[0], "device_kind", "")
    return getattr(jax.devices()[0], "device_kind", "")

  def _resolve_impl(self, seq_len: int, model_mode: str) -> dispatch.Implementation | None:
    if seq_len == 1 and model_mode == MODEL_MODE_AUTOREGRESSIVE:
      return "jax_sequential"
    if self.backend == "auto":
      return "pl_chunkwise" if self._is_tpu_target() else "jax_chunkwise"
    return self.backend

  def _run_recurrence(
      self,
      q_hat: Array,
      k_norm: Array,
      k_hat: Array,
      v_hat: Array,
      log_alpha: Array,
      z_g: Array,
      *,
      init_state: Array | None,
      output_final_state: bool,
      impl: dispatch.Implementation | None,
      interpret: bool | None,
  ) -> tuple[Array, Array | None]:
    """Runs Muir recurrence, partitioned across (batch, heads) when mesh is present."""
    w_rms = self.w_rms.get_value()
    resolved_impl = impl if impl is not None else ("pl_chunkwise" if self._is_tpu_target() else "jax_chunkwise")
    resolved_interpret = interpret
    if resolved_interpret is None and resolved_impl == "pl_chunkwise":
      resolved_interpret = not self._is_tpu_target()
    target_kind = self._target_device_kind()

    def core(qh, kn, kh, vh, la, zg, rms_s, s0):
      if resolved_impl == "pl_chunkwise":
        mb = None
        if (
            not resolved_interpret
            and qh.dtype == jnp.bfloat16
            and target_kind
            in (
                "TPU v5",
                "TPU v5p",
                "TPU v6e",
                "TPU v6 lite",
                "TPU7x",
            )
            and (qh.shape[0] * qh.shape[1]) % 2 == 0
        ):
          mb = 2
        return pl_chunkwise.muir_pl_chunkwise(
            qh,
            kn,
            kh,
            vh,
            la,
            init_state=s0,
            output_final_state=output_final_state,
            chunk_size=self.chunk_size,
            mini_batch=mb,
            interpret=resolved_interpret,
            rematerialize=self.rematerialize_in_kernel,
            rms_scale=rms_s,
            rms_eps=self.rms_norm_eps,
            out_gate=zg,
            head_major=True,
        )
      return dispatch.muir_chunkwise(
          qh,
          kn,
          kh,
          vh,
          la,
          init_state=s0,
          output_final_state=output_final_state,
          chunk_size=self.chunk_size,
          rms_scale=rms_s,
          rms_eps=self.rms_norm_eps,
          out_gate=zg,
          head_major=True,
          implementation=resolved_impl,
          interpret=resolved_interpret,
          rematerialize=self.rematerialize_in_kernel,
      )

    if self.mesh is None:
      return core(q_hat, k_norm, k_hat, v_hat, log_alpha, z_g, w_rms, init_state)

    rules = get_logical_axis_rules()
    raw_spec = logical_to_mesh_axes(
        ("activation_batch", "activation_heads", None, None),
        mesh=self.mesh,
        rules=rules,
    )
    act_spec = remove_incompatible_mesh_axes_from_partition_spec(
        raw_spec, q_hat.shape, self.mesh, dims=(0, 1), allow_remove_axes=True
    )
    batch_ax, head_ax = act_spec[0], act_spec[1]
    rms_spec = jax.sharding.PartitionSpec(head_ax, None)
    state_spec = jax.sharding.PartitionSpec(batch_ax, head_ax, None, None)

    operands = (q_hat, k_norm, k_hat, v_hat, log_alpha, z_g, w_rms, init_state)
    in_specs = (
        act_spec,
        act_spec,
        act_spec,
        act_spec,
        act_spec,
        act_spec,
        rms_spec,
        state_spec,
    )
    present = [x is not None for x in operands]
    out_specs = (act_spec, state_spec if output_final_state else None)

    if self.shard_mode == ShardMode.EXPLICIT:
      operands = tuple(
          jax.sharding.reshard(x, jax.sharding.NamedSharding(self.mesh, s)) if x is not None else None
          for x, s in zip(operands, in_specs)
      )

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=tuple(s for s, p in zip(in_specs, present) if p),
        out_specs=out_specs,
        check_vma=False,
    )
    def sharded_core(*args):
      it = iter(args)
      full = [next(it) if p else None for p in present]
      return core(*full)

    return sharded_core(*(x for x in operands if x is not None))

  def __call__(
      self,
      inputs: Array,
      decoder_segment_ids: Array | None = None,
      model_mode: str = MODEL_MODE_TRAIN,
      conv_state: Array | None = None,
      recurrent_state: Array | None = None,
      output_final_state: bool = False,
      out_sharding: NamedSharding | None = None,
      interpret: bool | None = None,
      kv_cache: tuple[Array, Array] | None = None,
      attention_metadata: object = None,
  ) -> tuple[Array, tuple[Array, Array] | None]:
    """Applies the Muir linear attention token mixer.

    Args:
      inputs: Input hidden states ``[batch, seq_len, emb_dim]``.
      decoder_segment_ids: Optional ``[batch, seq_len]`` segment IDs (``0`` =
        padding). Zero-ID positions are masked out so trailing padding leaves
        the recurrent state invariant.
      model_mode: Operational mode (``'train'``, ``'prefill'``, or
        ``'autoregressive'``).
      conv_state: Optional causal conv history ``[batch, conv_kernel_size - 1,
        num_heads, 3, head_dim]``.
      recurrent_state: Optional initial recurrent state ``[batch, num_heads,
        head_dim, head_dim]`` in ``float32``.
      output_final_state: Whether to return ``(next_conv_state, next_state)``.
      out_sharding: Optional explicit output sharding for ``out_proj``.
      interpret: Optional Pallas interpret override for CPU unit tests.
      kv_cache: Optional ``(conv_state, recurrent_state)`` tuple forwarded by
        hybrid decoder stacks (``MuirHDecoderLayer``).
      attention_metadata: Unused per-layer attention metadata forwarded by
        hybrid decoder stacks.

    Returns:
      Pair ``(output, next_cache)`` where ``output`` has shape
      ``[batch, seq_len, emb_dim]`` and ``next_cache`` is
      ``(next_conv_state, next_recurrent_state)`` when ``output_final_state``
      is ``True``, else ``None``.
    """
    del attention_metadata
    if isinstance(kv_cache, tuple) and len(kv_cache) == 2:
      conv_state, recurrent_state = kv_cache
      output_final_state = True
    batch, seq_len, _ = inputs.shape
    dt = self.dtype

    qkv_head_sharding = None
    gate_low_sharding = None
    gate_up_sharding = None
    if self.mesh is not None:
      qkv_head_sharding = create_sharding(
          self.mesh,
          ("activation_batch", None, "activation_heads", None, None),
      )
      gate_low_sharding = create_sharding(self.mesh, ("activation_batch", None, None))
      gate_up_sharding = create_sharding(self.mesh, ("activation_batch", None, "activation_heads", None))

    # =========================================================================
    # Fused QKV Projection and Causal Depthwise Short Convolution
    # =========================================================================
    u = self.in_proj_qkv(inputs, out_sharding=qkv_head_sharding)
    u = checkpoint_name(u, "qkv_proj")
    valid_mask = None
    if decoder_segment_ids is not None:
      valid_mask = decoder_segment_ids != 0
      u = jnp.where(valid_mask[:, :, None, None, None], u, jnp.zeros((), dtype=u.dtype))

    k_conv = self.conv_kernel_size
    if conv_state is not None:
      u_pad = jnp.concatenate([conv_state.astype(u.dtype), u], axis=1)
      seg_pad = None
    else:
      u_pad = jnp.pad(u, ((0, 0), (k_conv - 1, 0), (0, 0), (0, 0), (0, 0)))
      seg_pad = jnp.pad(decoder_segment_ids, ((0, 0), (k_conv - 1, 0))) if decoder_segment_ids is not None else None

    w_c = self.w_conv.get_value().astype(jnp.float32)
    u_f32 = u_pad.astype(jnp.float32)
    u_conv = jnp.zeros_like(u, dtype=jnp.float32)
    for tap in range(k_conv):
      u_tap = u_f32[:, tap : seq_len + tap]
      if seg_pad is not None and valid_mask is not None:
        same_seg = (seg_pad[:, tap : seq_len + tap] == decoder_segment_ids) & valid_mask
        u_tap = jnp.where(same_seg[:, :, None, None, None], u_tap, 0.0)
      u_conv = u_conv + u_tap * w_c[tap][None, None, ...]
    if valid_mask is not None:
      u_conv = jnp.where(valid_mask[:, :, None, None, None], u_conv, 0.0)
    qkv_act = jax.nn.silu(u_conv).astype(dt)
    # [B, T, H, 3, D] -> [3, B, H, T, D]
    q, k, v = jnp.transpose(qkv_act, (3, 0, 2, 1, 4))

    next_conv_state = None
    if output_final_state:
      next_conv_state = u_pad[:, seq_len : seq_len + k_conv - 1]
      if seg_pad is not None and decoder_segment_ids is not None:
        last_seg = decoder_segment_ids[:, -1:]
        tail_segs = seg_pad[:, seq_len : seq_len + k_conv - 1]
        keep_tail = (last_seg == 0) | (tail_segs == last_seg)
        next_conv_state = jnp.where(
            keep_tail[:, :, None, None, None],
            next_conv_state,
            jnp.zeros((), dtype=next_conv_state.dtype),
        )

    # =========================================================================
    # Sensitivity-Allocated Low-Rank Gate Projections
    # =========================================================================
    h = self.gate_down(inputs, out_sharding=gate_low_sharding)
    r_fb = self.rank_fb
    r_gwq = self.rank_gwq
    c0 = 0
    c1 = r_fb
    c2 = 2 * r_fb
    c3 = c2 + r_gwq
    c4 = c3 + r_gwq

    z_f = jnp.transpose(
        self.gate_up_f(h[..., c0:c1], out_sharding=gate_up_sharding),
        (0, 2, 1, 3),
    )
    z_b = jnp.transpose(
        self.gate_up_b(h[..., c1:c2], out_sharding=gate_up_sharding) + self.c_b.get_value().astype(dt)[None, None, :, :],
        (0, 2, 1, 3),
    )
    z_g = jnp.transpose(
        self.gate_up_g(h[..., c2:c3], out_sharding=gate_up_sharding) + self.c_g.get_value().astype(dt)[None, None, :, :],
        (0, 2, 1, 3),
    )
    z_w = jnp.transpose(
        self.gate_up_w(h[..., c3:c4], out_sharding=gate_up_sharding) + self.c_w.get_value().astype(dt)[None, None, :, :],
        (0, 2, 1, 3),
    )
    z_q = jnp.transpose(
        self.gate_up_q(h[..., c4:], out_sharding=gate_up_sharding) + self.c_q.get_value().astype(dt)[None, None, :, :],
        (0, 2, 1, 3),
    )

    b_gate = 2.0 * jax.nn.sigmoid(z_b.astype(jnp.float32))
    w_gate = jax.nn.sigmoid(z_w.astype(jnp.float32))
    gamma_dyn = 2.0 * jax.nn.sigmoid(z_q.astype(jnp.float32))

    # =========================================================================
    # Float32 Q/K L2 Normalization and Matched-Filter Gate Folding
    # =========================================================================
    q_norm = jax_sequential.l2_normalize(q)
    k_norm_f32 = jax_sequential.l2_normalize(k)
    gamma = self.gamma_stat.get_value().astype(jnp.float32)[None, :, None, :] * gamma_dyn

    q_hat = (gamma * q_norm).astype(dt)
    k_norm = k_norm_f32.astype(dt)
    k_hat = (b_gate * k_norm_f32).astype(dt)
    v_hat = (v.astype(jnp.float32) * w_gate).astype(dt)

    c_f = self.c_f.get_value().astype(jnp.float32)[None, :, None, :]
    a_rate = jnp.exp(self.a_log.get_value().astype(jnp.float32))[None, :, None, None]
    log_alpha = -a_rate * jax.nn.softplus(z_f.astype(jnp.float32) + c_f)

    if valid_mask is not None and decoder_segment_ids is not None:
      hm_mask = valid_mask[:, None, :, None]
      k_norm = jnp.where(hm_mask, k_norm, jnp.zeros((), dtype=dt))
      k_hat = jnp.where(hm_mask, k_hat, jnp.zeros((), dtype=dt))
      v_hat = jnp.where(hm_mask, v_hat, jnp.zeros((), dtype=dt))
      log_alpha = jnp.where(hm_mask, log_alpha, jnp.zeros((), dtype=jnp.float32))
      last_valid_seg = jax.lax.associative_scan(lambda a, b: jnp.where(b != 0, b, a), decoder_segment_ids, axis=1)
      prev_valid_seg = last_valid_seg[:, :-1]
      is_new_seg = jnp.concatenate(
          [
              jnp.zeros((batch, 1), dtype=jnp.bool_),
              valid_mask[:, 1:] & (prev_valid_seg != 0) & (decoder_segment_ids[:, 1:] != prev_valid_seg),
          ],
          axis=1,
      )
      log_alpha = jnp.where(
          is_new_seg[:, None, :, None],
          jnp.full((), -150.0, dtype=jnp.float32),
          log_alpha,
      )

    # =========================================================================
    # Chunkwise / Pallas Recurrence and Output Projection
    # =========================================================================
    impl = self._resolve_impl(seq_len, model_mode)
    out_gated, s_final = self._run_recurrence(
        q_hat,
        k_norm,
        k_hat,
        v_hat,
        log_alpha,
        z_g,
        init_state=recurrent_state,
        output_final_state=output_final_state,
        impl=impl,
        interpret=interpret,
    )
    out_gated = checkpoint_name(out_gated, "context")

    # [B, H, T, D] -> [B, T, H, D] -> [B, T, emb_dim]
    out_tokens = jnp.transpose(out_gated, (0, 2, 1, 3)).reshape(batch, seq_len, self.num_heads, self.head_dim)
    output = self.out_proj(out_tokens, out_sharding=out_sharding)
    output = checkpoint_name(output, "out_proj")

    if output_final_state:
      assert next_conv_state is not None and s_final is not None
      return output, (next_conv_state, s_final)
    return output, None
