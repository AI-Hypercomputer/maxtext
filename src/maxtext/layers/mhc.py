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

"""DeepSeek Manifold-Constrained Hyper Connections (mHC) Layer."""

import functools
import itertools
import math
from typing import Callable, Literal

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from maxtext.common.common_types import Array, Config, ShardMode
from maxtext.common.common_types import HyperConnectionType, is_fp8_dtype
from maxtext.kernels.mhc import api as mhc_kernel
from maxtext.layers.initializers import default_bias_init, default_scalar_init, nd_dense_init
from maxtext.layers.normalizations import RMSNorm
from maxtext.utils import sharding


@functools.lru_cache(maxsize=None)
def _permutation_indices(k: int) -> tuple[tuple[int, ...], ...]:
  return tuple(itertools.permutations(range(k)))


def get_permutation_matrices(k: int) -> Array:
  """Generates all permutation matrices of size `k` (`(k!, k, k)` float32)."""
  return jnp.eye(k, dtype=jnp.float32)[jnp.array(_permutation_indices(k), dtype=jnp.int32)]


def tokamax_mhc_impl() -> Literal["mosaic_tpu", "xla"]:
  """Returns the Tokamax backend implementation for the active JAX backend."""
  if (backend := jax.default_backend()) == "tpu":
    return "mosaic_tpu"
  if backend == "cpu":
    return "xla"
  raise NotImplementedError(f"Tokamax mHC requires TPU (or CPU for tests), got backend={backend!r}.")


def run_tokamax_sharded(fn, operands, in_ranks, out_ranks, mesh: Mesh | None, shard_mode: ShardMode, ref: Array):
  """Runs `fn(*operands)`, wrapping in token-wise `jax.shard_map` on multi-device or explicit meshes."""
  if mesh is None or (mesh.size <= 1 and shard_mode != ShardMode.EXPLICIT):
    return fn(*operands), None
  if shard_mode == ShardMode.EXPLICIT:
    raw = jax.typeof(ref).sharding.spec
    orig = P(*raw, *(None,) * (ref.ndim - len(raw)))
    b_ax, s_ax = orig[0], None
  else:
    ps = sharding.logical_to_mesh_axes(
        ("activation_batch", "activation_length"), mesh=mesh, rules=sharding.get_logical_axis_rules()
    )
    ps = sharding.remove_incompatible_mesh_axes_from_partition_spec(
        ps, ref.shape[:2], mesh, dims=(0, 1), allow_remove_axes=True
    )
    b_ax, s_ax, orig = ps[0], ps[1], None
  spec = {4: P(b_ax, s_ax, None, None), 3: P(b_ax, s_ax, None)}
  ins = tuple(spec.get(r, P()) for r in in_ranks)
  outs = tuple(spec.get(r, P()) for r in out_ranks) if isinstance(out_ranks, tuple) else spec.get(out_ranks, P())
  if shard_mode == ShardMode.EXPLICIT:
    operands = tuple(
        jax.tree_util.tree_map(
            lambda a, sp=sp: jax.sharding.reshard(a, NamedSharding(mesh, P(*sp, *(None,) * (a.ndim - len(sp))))), x
        )
        for x, sp in zip(operands, ins)
    )
  return jax.shard_map(fn, mesh=mesh, in_specs=ins, out_specs=outs, check_vma=False)(*operands), orig


def get_functions(expansion_rate: int):
  """Creates functions to broadcast a single feature stream into multiple

  parallel paths (expand) and aggregate them back (reduce).
  """

  def expand(x: Array):
    # (batch, length, dim) -> (batch, length, streams, dim)
    return jnp.repeat(jnp.expand_dims(x, axis=2), expansion_rate, axis=2).astype(x.dtype)

  def reduce(x: Array):
    # (batch, length, streams, dim) -> (batch, length, dim)
    return jnp.sum(x, axis=2, dtype=x.dtype)

  return expand, reduce


def sinkhorn(t, iters=20):
  """Computes the Sinkhorn normalization of a matrix (rows and columns sum to 1)."""
  # Use float32 precision for numerical stability during normalization
  initial_dtype = t.dtype
  t = t.astype(jnp.float32)
  eps = 1e-6

  t = jax.nn.softmax(t, axis=-1) + eps
  t = t / (jnp.sum(t, axis=-2, keepdims=True) + eps)

  for _ in range(iters - 1):
    t = t / (jnp.sum(t, axis=-1, keepdims=True) + eps)
    t = t / (jnp.sum(t, axis=-2, keepdims=True) + eps)

  return t.astype(initial_dtype)


class _SplitAxesRMSNorm(nnx.Module):
  """RMS normalization across the mHC rate and embedding axes."""

  def __init__(self, rate: int, dim: int, dtype, weight_dtype, epsilon: float, rngs: nnx.Rngs):
    self.dtype = dtype
    self.epsilon = epsilon
    weight_dtype = dtype if is_fp8_dtype(weight_dtype) else weight_dtype
    self.scale = nnx.Param(
        jax.nn.initializers.ones(rngs.params(), (rate, dim), weight_dtype),
        out_sharding=(None, "activation_embed"),
    )

  def __call__(self, x: Array) -> Array:
    x = jnp.asarray(x, jnp.float32)
    mean2 = jnp.mean(jax.lax.square(x), axis=(-2, -1), keepdims=True)
    y = jnp.asarray(x * jax.lax.rsqrt(mean2 + self.epsilon), self.dtype)
    scale = jnp.asarray(self.scale[...], self.dtype)
    return y * scale


class ManifoldConstrainedHyperConnections(nnx.Module):
  """Implements Manifold-Constrained Hyper-Connections (mHC).

  Reference: https://arxiv.org/pdf/2512.24880

  Args:
      config: Configuration object containing hyperparameters.
      dim: The feature dimensionality.
      mesh: The hardware mesh for sharding.
      rngs: Random number generation in NNX.
  """

  def __init__(
      self,
      config: Config,
      dim: int,
      mesh: Mesh,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.sinkhorn_iterations = config.sinkhorn_iterations
    self.k = config.mhc_expansion_rate
    self.dim = dim
    self.rngs = rngs
    self.mesh = mesh
    self.dtype = self.config.dtype
    self.weight_dtype = self.config.weight_dtype
    self.matmul_precision = jax.lax.Precision(self.config.matmul_precision)

    if getattr(self.config, "use_mhc_pallas_kernel", False) and not self.config.enable_mhc_lite:
      raise ValueError("use_mhc_pallas_kernel=True requires enable_mhc_lite=True.")
    if self.config.use_tokamax_mhc and (not self.config.enable_mhc_lite or self.config.use_mhc_pallas_kernel):
      raise ValueError("use_tokamax_mhc=True requires enable_mhc_lite=True and use_mhc_pallas_kernel=False.")

    if self.config.mhc_split_axis_contraction:
      self.mhc_norm = _SplitAxesRMSNorm(
          rate=self.k,
          dim=self.dim,
          dtype=self.config.dtype,
          weight_dtype=self.weight_dtype,
          epsilon=self.config.normalization_layer_epsilon,
          rngs=self.rngs,
      )
    else:
      self.mhc_norm = RMSNorm(
          num_features=self.k * self.dim,
          dtype=self.config.dtype,
          weight_dtype=self.weight_dtype,
          kernel_axes=("norm",),
          epsilon=self.config.normalization_layer_epsilon,
          rngs=self.rngs,
      )

    # Scalars
    self.res_alpha_scale = nnx.Param(
        default_scalar_init(self.rngs.params(), (1,), self.weight_dtype),
        out_sharding=(None,),
    )
    self.pre_alpha_scale = nnx.Param(
        default_scalar_init(self.rngs.params(), (1,), self.weight_dtype),
        out_sharding=(None,),
    )
    self.post_alpha_scale = nnx.Param(
        default_scalar_init(self.rngs.params(), (1,), self.weight_dtype),
        out_sharding=(None,),
    )

    if self.config.enable_mhc_lite:
      num_perms = math.factorial(self.k)
      res_out_dim = num_perms
      res_beta_shape = (num_perms,)
      res_beta_sharding = (None,)
    else:
      res_out_dim = self.k * self.k
      res_beta_shape = (self.k, self.k)
      res_beta_sharding = (None, None)

    scale_init = nd_dense_init(1.0, "fan_in", "normal")
    if self.config.mhc_split_axis_contraction:
      in_axis = (0, 1)
      out_axis = 2
      weight_sharding_axis_name = (None, "activation_embed", None)
      res_alpha_shape = (self.k, self.dim, res_out_dim)
      alpha_shape = (self.k, self.dim, self.k)
    else:
      in_axis = 0
      out_axis = 1
      weight_sharding_axis_name = ("activation_embed", None)
      res_alpha_shape = (self.k * self.dim, res_out_dim)
      alpha_shape = (self.k * self.dim, self.k)
    self.res_alpha = nnx.Param(
        scale_init(
            self.rngs.params(),
            res_alpha_shape,
            self.weight_dtype,
            in_axis=in_axis,
            out_axis=out_axis,
        ),
        out_sharding=weight_sharding_axis_name,
    )
    self.pre_alpha = nnx.Param(
        scale_init(
            self.rngs.params(),
            alpha_shape,
            self.weight_dtype,
            in_axis=in_axis,
            out_axis=out_axis,
        ),
        out_sharding=weight_sharding_axis_name,
    )
    self.post_alpha = nnx.Param(
        scale_init(
            self.rngs.params(),
            alpha_shape,
            self.weight_dtype,
            in_axis=in_axis,
            out_axis=out_axis,
        ),
        out_sharding=weight_sharding_axis_name,
    )

    # Biases
    self.res_beta = nnx.Param(
        default_bias_init(self.rngs.params(), res_beta_shape, self.weight_dtype),
        out_sharding=res_beta_sharding,
    )
    self.pre_beta = nnx.Param(
        default_bias_init(self.rngs.params(), (self.k,), self.weight_dtype),
        out_sharding=(None,),
    )
    self.post_beta = nnx.Param(
        default_bias_init(self.rngs.params(), (self.k,), self.weight_dtype),
        out_sharding=(None,),
    )

  def _get_mhc_weights(self):
    """Collects layer parameters into a structured weights PyTree."""
    return mhc_kernel.MhcWeights(
        norm_scale=jnp.asarray(self.mhc_norm.scale[...], self.dtype),
        pre_alpha=jnp.asarray(self.pre_alpha[...], self.dtype),
        pre_bias=jnp.asarray(self.pre_beta[...], self.dtype),
        pre_scale=jnp.asarray(self.pre_alpha_scale[...], self.dtype),
        post_alpha=jnp.asarray(self.post_alpha[...], self.dtype),
        post_bias=jnp.asarray(self.post_beta[...], self.dtype),
        post_scale=jnp.asarray(self.post_alpha_scale[...], self.dtype),
        res_alpha=jnp.asarray(self.res_alpha[...], self.dtype),
        res_bias=jnp.asarray(self.res_beta[...], self.dtype),
        res_scale=jnp.asarray(self.res_alpha_scale[...], self.dtype),
    )

  def res_mapping(self, h_res: Array):
    """Helper function for residual mapping after matmul."""
    # In MaxText, we match weight precision to activations before Matmul
    res_beta = jnp.asarray(self.res_beta[...], self.dtype)
    res_alpha_scale = jnp.asarray(self.res_alpha_scale[...], self.dtype)

    if self.config.enable_mhc_lite:
      intermediate = res_alpha_scale * h_res + res_beta[None, None, :]
      # Use float32 for numerical stability during softmax
      weights = jax.nn.softmax(intermediate.astype(jnp.float32), axis=-1).astype(self.dtype)
      # Sum the permutation matrices with the weights
      permutation_matrices = get_permutation_matrices(self.k).astype(self.dtype)
      output = jnp.einsum(
          "bsn,nkm -> bskm",
          weights,
          permutation_matrices,
          precision=self.matmul_precision,
      )
      return output
    else:
      b, s, _ = h_res.shape
      h_res = jnp.reshape(h_res, (b, s, self.k, self.k))
      intermediate = res_alpha_scale * h_res + res_beta[None, None, :, :]
      output = sinkhorn(intermediate, self.sinkhorn_iterations)
      return output

  def mapping(self, h: Array, alpha_scale: Array, beta: Array, scale: float, eps: float = 0.0):
    """Helper function for both pre and post mappings after matmul."""
    # In MaxText, we match weight precision to activations before Matmul
    beta = jnp.asarray(beta, self.dtype)
    alpha_scale = jnp.asarray(alpha_scale, self.dtype)
    intermediate = alpha_scale * h + beta[None, None, :]
    output = scale * jax.nn.sigmoid(intermediate) + eps
    return output

  @staticmethod
  def _apply_branch(branch_fn: Callable, mhc_type: HyperConnectionType, layer_input: Array, **kwargs):
    """Calls the wrapped branch according to `mhc_type`, returning `(layer_out, metadata)`."""
    metadata = {}
    if mhc_type == HyperConnectionType.ATTENTION:
      layer_out, *_ = branch_fn(inputs_q=layer_input, inputs_kv=layer_input, **kwargs)
    elif mhc_type == HyperConnectionType.MLP_DENSE:
      layer_out = branch_fn(inputs=layer_input, **kwargs)
    elif mhc_type == HyperConnectionType.MLP_MOE:
      layer_out, load_balance_loss, moe_bias_updates = branch_fn(inputs=layer_input, **kwargs)
      metadata["load_balance_loss"] = load_balance_loss
      metadata["moe_bias_updates"] = moe_bias_updates
    else:
      raise ValueError(f"Unsupported type: {mhc_type}")
    return layer_out, metadata

  def _te_call(self, norm_fn: Callable, branch_fn: Callable, x: Array, mhc_type: HyperConnectionType, **kwargs):
    """Sinkhorn mHC with Transformer Engine's fused Triton kernels."""
    from transformer_engine.jax import mhc as te_mhc  # pylint: disable=import-outside-toplevel # pytype: disable=import-error

    k, d = self.k, self.dim
    w = self._get_mhc_weights()
    # MaxText flattens the streams as (k, d) while TE expects (d, k), with x of shape (..., d, k).
    projection = jnp.concatenate([w.pre_alpha, w.post_alpha, w.res_alpha], axis=-1)  # (k*d, N)
    phi = projection.reshape(k, d, -1).transpose(2, 1, 0).reshape(-1, d * k)
    norm_weight = w.norm_scale.reshape(k, d).T.reshape(d * k)
    alpha = jnp.concatenate([w.pre_scale, w.post_scale, w.res_scale])
    beta = jnp.concatenate([w.pre_bias, w.post_bias, w.res_bias.reshape(-1)])

    out, metadata = te_mhc.mhc(
        jnp.swapaxes(x, -1, -2),
        phi,
        alpha,
        beta,
        lambda layer_input: self._apply_branch(branch_fn, mhc_type, norm_fn(layer_input), **kwargs),
        norm_weight,
        has_aux=True,
        use_tf32=self.matmul_precision != jax.lax.Precision.HIGHEST,
        norm_eps=self.config.normalization_layer_epsilon,
        pre_eps=1e-6,
        sinkhorn_iters=self.sinkhorn_iterations,
    )
    return jnp.swapaxes(out, -1, -2), metadata

  def __call__(
      self,
      norm_fn: Callable,
      branch_fn: Callable,
      x: Array,
      mhc_type: HyperConnectionType,
      **kwargs,
  ) -> Array:
    """Applying manifold-constrained hyper connection based on callable function.

    Args:
        norm_fn: The pre-normalization function to be applied.
        branch_fn: The function to be wrapped by the hyper-connection.
        x: Input tensor of shape `(batch..., dim)`.
        mhc_type: The variant of the connection to apply.
        **kwargs: Additional context passed to the branch function.

    Returns:
        The processed tensor, maintaining the shape of `x`.
    """
    if getattr(self.config, "te_mhc", False):
      return self._te_call(norm_fn, branch_fn, x, mhc_type, **kwargs)

    # x shape: [batch, seq, expansion_rate, emb]
    b, s, k, d = x.shape

    h_post = None
    h_res = None
    context = None
    use_kernel = self.config.enable_mhc_lite and getattr(self.config, "use_mhc_pallas_kernel", False)
    use_tokamax = self.config.enable_mhc_lite and self.config.use_tokamax_mhc
    if use_kernel:
      fwd_block_size = getattr(self.config, "mhc_pallas_kernel_fwd_block_size", 256)
      bwd_block_size = getattr(self.config, "mhc_pallas_kernel_bwd_block_size", 128)
      bwd_feature_block_size = getattr(self.config, "mhc_pallas_kernel_bwd_feature_block_size", 1024)
      kernel_config = mhc_kernel.MhcKernelConfig(
          block_size=fwd_block_size,
          bwd_block_size=bwd_block_size,
          bwd_feature_block_size=bwd_feature_block_size,
          rms_epsilon=self.config.normalization_layer_epsilon,
      )
      weights = self._get_mhc_weights()
      layer_input, context = mhc_kernel.pre(
          x,
          weights,
          jnp.asarray(get_permutation_matrices(self.k), self.dtype),
          config=kernel_config,
      )
    elif use_tokamax:
      # pylint: disable-next=import-outside-toplevel,g-import-not-at-top
      from tokamax.ops.experimental import tpu as tokamax_exp

      impl = tokamax_mhc_impl()
      tk_cfg = tokamax_exp.MhcLiteKernelConfig(rms_epsilon=self.config.normalization_layer_epsilon)
      w = self._get_mhc_weights()
      tk_w = tokamax_exp.MhcLiteWeights(
          norm_scale=w.norm_scale,
          w_pre=w.pre_alpha,
          b_pre=w.pre_bias,
          alpha_pre=w.pre_scale,
          w_post=w.post_alpha,
          b_post=w.post_bias,
          alpha_post=w.post_scale,
          w_res=w.res_alpha,
          b_res=w.res_bias,
          alpha_res=w.res_scale,
      )

      def _tk_pre(x_l, w_l, perm_l):
        lay, ctx = tokamax_exp.mhc_lite_pre(x_l, w_l, perm_l, config=tk_cfg, implementation=impl)
        return lay, jax.tree_util.tree_map(lambda a: a.reshape(x_l.shape[0], x_l.shape[1], -1), ctx)

      (layer_input, context), orig = run_tokamax_sharded(
          _tk_pre, (x, tk_w, get_permutation_matrices(self.k)), (4, 0, 0), (3, 3), self.mesh, self.config.shard_mode, x
      )
      if orig is not None:
        layer_input = jax.sharding.reshard(layer_input, NamedSharding(self.mesh, P(orig[0], orig[1], orig[3])))
    else:
      with jax.named_scope("mhc_norm"):
        if self.config.mhc_split_axis_contraction:
          norm_x = self.mhc_norm(x)
        else:
          # 1. Flatten the tensor, and RMS normalization
          norm_x = self.mhc_norm(jnp.reshape(x, (b, s, k * d)))

      # Fused Projections
      pre_alpha = jnp.asarray(self.pre_alpha[...], self.dtype)
      post_alpha = jnp.asarray(self.post_alpha[...], self.dtype)
      res_alpha = jnp.asarray(self.res_alpha[...], self.dtype)

      alpha_concat = jnp.concatenate([pre_alpha, post_alpha, res_alpha], axis=-1)

      # MatMul on normalized input
      if self.config.mhc_split_axis_contraction:
        # Keeping the TP-sharded embed axis separate avoids gathering it before contraction.
        h_concat = jnp.einsum("bskd,kdn -> bsn", norm_x, alpha_concat, precision=self.matmul_precision)
      else:
        h_concat = jnp.einsum("bsm,mn -> bsn", norm_x, alpha_concat, precision=self.matmul_precision)
      h_pre = h_concat[..., : self.k]
      h_post = h_concat[..., self.k : 2 * self.k]
      h_res = h_concat[..., 2 * self.k :]

      # 2. Pre mapping
      pre_mapping = self.mapping(
          h_pre,
          self.pre_alpha_scale[...],
          self.pre_beta[...],
          1.0,
          eps=1e-6,
      )
      # bskd, bsk -> bsd (fused contracted GEMM)
      layer_input = jnp.einsum(
          "bsk,bskd->bsd",
          pre_mapping,
          x,
          precision=self.matmul_precision,
      )

    # 3. Pre-norm
    layer_input = norm_fn(layer_input)

    # 4. Attention or MLP
    layer_out, metadata = self._apply_branch(branch_fn, mhc_type, layer_input, **kwargs)

    if use_kernel:
      fwd_block_size = getattr(self.config, "mhc_pallas_kernel_fwd_block_size", 256)
      bwd_block_size = getattr(self.config, "mhc_pallas_kernel_bwd_block_size", 128)
      bwd_feature_block_size = getattr(self.config, "mhc_pallas_kernel_bwd_feature_block_size", 1024)
      kernel_config = mhc_kernel.MhcKernelConfig(
          block_size=fwd_block_size,
          bwd_block_size=bwd_block_size,
          bwd_feature_block_size=bwd_feature_block_size,
      )
      output = mhc_kernel.post(
          layer_out,
          context,
          config=kernel_config,
      )
      return output, metadata
    if use_tokamax:
      # pylint: disable-next=import-outside-toplevel,g-import-not-at-top
      from tokamax.ops.experimental import tpu as tokamax_exp

      out, _ = run_tokamax_sharded(
          tokamax_exp.mhc_lite_post, (layer_out, context), (3, 3), 4, self.mesh, self.config.shard_mode, layer_out
      )
      if orig is not None:
        out = jax.sharding.reshard(out, NamedSharding(self.mesh, orig))
      return out, metadata

    # 5. Post mapping
    post_mapping = self.mapping(
        h_post,
        self.post_alpha_scale[...],
        self.post_beta[...],
        2.0,
    )
    # Moving away from einsum seems to allow XLA to perform better fusions
    # bsd,bsk -> bskd
    post_out = jnp.expand_dims(layer_out, axis=2) * jnp.expand_dims(post_mapping, axis=3)

    # 6. Residual mapping, res_out shape as [batch, seq, expansion_rate, emb]
    res_mapping = self.res_mapping(h_res)

    # bskm,bskd -> bsmd (fused contracted GEMM)
    res_out = jnp.einsum(
        "bskm,bskd->bsmd",
        res_mapping,
        x,
        precision=self.matmul_precision,
    )
    return res_out + post_out, metadata


class DeepSeek4HyperHead(nnx.Module):
  """Final HC-stream collapse; used by DeepSeek V4 before the shared RMSNorm."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.rngs = rngs
    self.dtype = config.dtype
    self.weight_dtype = config.weight_dtype
    self.mhc_expansion_rate = config.mhc_expansion_rate
    self.emb_dim = config.emb_dim
    self.eps = 1e-6

    # Weight matrices
    weight_init = nd_dense_init(1.0, "fan_in", "normal")
    self.hc_fn = nnx.Param(
        weight_init(
            rngs.params(),
            (self.mhc_expansion_rate * self.emb_dim, self.mhc_expansion_rate),
            self.weight_dtype,
            in_axis=0,
            out_axis=1,
        ),
        out_sharding=("activation_embed", None),
    )
    self.hc_base = nnx.Param(
        default_bias_init(rngs.params(), (self.mhc_expansion_rate,), self.weight_dtype),
        out_sharding=(None,),
    )
    self.hc_scale = nnx.Param(
        default_scalar_init(rngs.params(), (1,), self.weight_dtype),
        out_sharding=(None,),
    )

  def __call__(self, x: Array) -> Array:
    # x shape: [batch, length, k, d]
    b, s, k, d = x.shape
    assert k == self.mhc_expansion_rate
    assert d == self.emb_dim

    flat = jnp.reshape(x, (b, s, k * d))
    flat_f32 = flat.astype(jnp.float32)
    variance = jnp.mean(jnp.square(flat_f32), axis=-1, keepdims=True)
    flat_norm = flat_f32 * jax.lax.rsqrt(variance + self.eps)

    hc_fn = jnp.asarray(self.hc_fn[...], jnp.float32)
    hc_base = jnp.asarray(self.hc_base[...], jnp.float32)
    hc_scale = jnp.asarray(self.hc_scale[...], jnp.float32)

    mixes = jnp.einsum("bsm,mk->bsk", flat_norm, hc_fn, precision=jax.lax.Precision(self.config.matmul_precision))
    pre = jax.nn.sigmoid(mixes * hc_scale[None, None, :] + hc_base[None, None, :]) + self.eps

    x_f32 = x.astype(jnp.float32)
    out = jnp.sum(pre[:, :, :, None] * x_f32, axis=2)
    return out.astype(self.dtype)
