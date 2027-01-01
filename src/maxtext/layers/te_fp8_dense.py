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

"""Current-scaling FP8 dense whose kernel is quantized and all-gathered once, shared by any number of calls.

TransformerEngine's `dense` quantizes its FSDP-sharded kernel inside every call, and XLA all-gathers each
call's FP8 copy and reduce-scatters each call's weight gradient. Batch-split runs every attention and
shared-expert dense once per microbatch, so all three happen twice per layer. This module splits the
kernel side out of the dense:

  pk = prefetch_fp8_kernel(kernel, mesh, kernel_spec, partial_axes)  # global-amax quantize + all-gather
  y0 = prefetched_fp8_dense(x0, pk, mesh, x_spec, ...)               # FP8 GEMMs on the gathered kernel
  y1 = prefetched_fp8_dense(x1, pk, mesh, x_spec, ...)

Each dense returns its local (per-device) weight-gradient partial, stacked on a leading axis sharded
over `partial_axes`, as the cotangent of `pk.wgrad_carrier`. Autodiff sums the calls' partials and the
backward of `prefetch_fp8_kernel` reduces the sum once (one reduce-scatter per sharded kernel dimension).

The kernel is quantized exactly like TransformerEngine's current scaling (`AmaxScope.FSDP`): one amax over
the whole kernel, scale `fp8_max / amax` (1 when amax is 0 or not finite), saturating cast. Activations and
gradients are quantized by the injected `Fp8DenseOps` (TransformerEngine's FFI in `te_fp8_dense_ops`).
The dense runs inside `jax.shard_map` over the whole mesh, so every mesh axis of size > 1 must shard the
dense input's token dimensions (no tensor parallelism of the dense itself).
"""

import dataclasses
import math
from typing import Any, Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

# Name of the jitted call `prefetch_fp8_kernel` traces (a `jit` equation with `params["name"]` equal to this), whose
# outputs flatten to `(data, scale_inv, wgrad_carrier)`. Callers that replay traced programs (batch-split) use it to
# share one prefetch's weight-gradient reduction between several dense calls.
PREFETCH_CALL_NAME = "te_fp8_kernel_prefetch"


class PrefetchedFp8Kernel(NamedTuple):
  """Output of `prefetch_fp8_kernel`, consumed by `prefetched_fp8_dense`.

  Attributes:
    data: FP8 kernel, replicated over every mesh axis the kernel was sharded on.
    scale_inv: float32[1] inverse scale (`amax / fp8_max`).
    wgrad_carrier: zeros of shape `[R, *kernel.shape]` in the kernel dtype, with `R` sharded over
      `partial_axes`. Its cotangent carries the summed per-device weight-gradient partials.
  """

  data: jax.Array
  scale_inv: jax.Array
  wgrad_carrier: jax.Array


@dataclasses.dataclass(frozen=True)
class Fp8DenseOps:
  """Per-device FP8 operations of `prefetched_fp8_dense` (`te_fp8_dense_ops` for TransformerEngine).

  Attributes:
    quantize_x: `(x, flatten_axis) -> (lhs, lhs_trans)`: the forward input as the forward and wgrad GEMM LHS.
    quantize_grad: `(grad, flatten_axis) -> (lhs, rhs)`: the output gradient as the dgrad LHS and wgrad RHS.
    kernel_tensor: `(data, scale_inv, dq_dtype, flatten_axis) -> (rhs, rhs_trans)`: the prefetched kernel
      as the forward RHS and the dgrad RHS.
    gemm: `(lhs, rhs, contracting_dims) -> out`.
  """

  quantize_x: Callable[[jax.Array, int], tuple[Any, Any]]
  quantize_grad: Callable[[jax.Array, int], tuple[Any, Any]]
  kernel_tensor: Callable[[jax.Array, jax.Array, Any, int], tuple[Any, Any]]
  gemm: Callable[[Any, Any, tuple[Sequence[int], Sequence[int]]], jax.Array]


def _spec_axes(entry) -> tuple[str, ...]:
  if entry is None:
    return ()
  return tuple(entry) if isinstance(entry, (tuple, list)) else (entry,)


def _padded_spec(spec, ndim: int) -> tuple:
  spec = tuple(spec) if spec is not None else ()
  if len(spec) > ndim:
    raise ValueError(f"PartitionSpec {spec} has more entries than the array rank {ndim}.")
  return spec + (None,) * (ndim - len(spec))


def current_scale_from_amax(amax: jax.Array, q_dtype) -> jax.Array:
  """TransformerEngine's current-scaling scale (`compute_scale_from_amax` with margin 0)."""
  fp8_max = jnp.asarray(jnp.finfo(q_dtype).max, jnp.float32)
  amax = amax.astype(jnp.float32)
  scale = fp8_max / amax
  ok = jnp.logical_and(amax > 0.0, jnp.isfinite(amax))
  return jnp.where(ok, scale, jnp.ones_like(scale))


def quantize_with_scale(x: jax.Array, scale: jax.Array, q_dtype) -> jax.Array:
  """Saturating `x * scale` cast to `q_dtype`, computed in float32 like TransformerEngine."""
  fp8_max = jnp.asarray(jnp.finfo(q_dtype).max, jnp.float32)
  return jnp.clip(x.astype(jnp.float32) * scale, -fp8_max, fp8_max).astype(q_dtype)


def token_partial_axes(mesh, x_spec, num_contracting: int) -> tuple[str, ...]:
  """Mesh axes (in mesh order) sharding the token (non-contracting) dimensions of a dense input.

  Use the same tuple as `partial_axes` for `prefetch_fp8_kernel` and every `prefetched_fp8_dense` sharing it.
  """
  spec = tuple(x_spec)
  used = {a for entry in spec[: len(spec) - num_contracting] for a in _spec_axes(entry)}
  return tuple(a for a in mesh.axis_names if a in used)


def _check_partial_axes(mesh, partial_axes: tuple[str, ...]):
  missing = [a for a in mesh.axis_names if mesh.shape[a] > 1 and a not in partial_axes]
  if missing:
    raise ValueError(
        f"prefetched FP8 dense needs every mesh axis of size > 1 to shard the token dimensions; {missing} do not "
        f"(partial_axes={partial_axes})."
    )


def _partial_spec(partial_axes: tuple[str, ...], kernel_ndim: int) -> P:
  lead = None if not partial_axes else (partial_axes[0] if len(partial_axes) == 1 else partial_axes)
  return P(lead, *(None,) * kernel_ndim)


def prefetch_fp8_kernel(
    kernel: jax.Array,
    mesh,
    kernel_spec,
    partial_axes: Sequence[str],
    *,
    q_dtype=jnp.float8_e4m3fn,
) -> PrefetchedFp8Kernel:
  """Quantizes each shard of `kernel` with one global current-scaling amax, then all-gathers the FP8 shards.

  Args:
    kernel: The (FSDP-sharded) kernel in its compute dtype.
    mesh: The mesh `kernel_spec` refers to.
    kernel_spec: PartitionSpec of `kernel`. Every axis in it must also be in `partial_axes`.
    partial_axes: Mesh axes of the token dimensions of the dense inputs (`token_partial_axes`).
    q_dtype: FP8 dtype.

  Returns:
    A `PrefetchedFp8Kernel`. Its backward sums the carrier cotangent over `partial_axes`, reduce-scattering
    it back to `kernel_spec`.
  """
  partial_axes = tuple(partial_axes)
  _check_partial_axes(mesh, partial_axes)
  spec = _padded_spec(kernel_spec, kernel.ndim)
  gather_dims = [(d, _spec_axes(entry)) for d, entry in enumerate(spec) if _spec_axes(entry)]
  kernel_axes = tuple(a for _, axes in gather_dims for a in axes)
  not_partial = [a for a in kernel_axes if a not in partial_axes and mesh.shape[a] > 1]
  if not_partial:
    raise ValueError(f"kernel axes {not_partial} must also shard the dense inputs' tokens (partial_axes).")
  scatter_axes = set(kernel_axes)
  extra_axes = tuple(a for a in partial_axes if a not in scatter_axes)
  r_size = math.prod(mesh.shape[a] for a in partial_axes)
  kshape, kdtype = kernel.shape, kernel.dtype
  pspec = _partial_spec(partial_axes, kernel.ndim)

  def _axis_arg(axes):
    return axes if len(axes) > 1 else axes[0]

  def _quantize_gather(w):
    amax = jnp.max(jnp.abs(w)).astype(jnp.float32).reshape((1,))
    if kernel_axes:
      amax = jax.lax.pmax(amax, _axis_arg(kernel_axes))
    scale = current_scale_from_amax(amax, q_dtype)
    q = quantize_with_scale(w, scale, q_dtype)
    for d, axes in gather_dims:
      q = jax.lax.all_gather(q, _axis_arg(axes), axis=d, tiled=True)
    return q, 1.0 / scale

  def _fwd_impl(w):
    data, scale_inv = jax.shard_map(
        _quantize_gather, mesh=mesh, in_specs=P(*spec), out_specs=(P(), P()), check_vma=False
    )(w)
    carrier = jax.lax.with_sharding_constraint(jnp.zeros((r_size, *kshape), kdtype), NamedSharding(mesh, pspec))
    return PrefetchedFp8Kernel(data, scale_inv, carrier)

  def _reduce(p):
    g = p[0]
    for d, axes in gather_dims:
      g = jax.lax.psum_scatter(g, _axis_arg(axes), scatter_dimension=d, tiled=True)
    if extra_axes:
      g = jax.lax.psum(g, _axis_arg(extra_axes))
    return g.astype(kdtype)

  @jax.custom_vjp
  def _prefetch(w):
    return _fwd_impl(w)

  def _prefetch_fwd(w):
    return _fwd_impl(w), None

  def _prefetch_bwd(_, ct):
    carrier_ct = ct.wgrad_carrier
    d_kernel = jax.shard_map(_reduce, mesh=mesh, in_specs=pspec, out_specs=P(*spec), check_vma=False)(
        carrier_ct.astype(kdtype)
    )
    return (d_kernel,)

  _prefetch.defvjp(_prefetch_fwd, _prefetch_bwd)

  # A named call, so the call stays recognizable in traced programs (see `PREFETCH_CALL_NAME`).
  def te_fp8_kernel_prefetch(w):
    return _prefetch(w)

  return jax.jit(te_fp8_kernel_prefetch)(kernel)


def prefetched_fp8_dense(
    x: jax.Array,
    pk: PrefetchedFp8Kernel,
    mesh,
    x_spec,
    *,
    num_contracting: int,
    ops: Fp8DenseOps,
    partial_axes: Sequence[str] | None = None,
) -> jax.Array:
  """`x @ kernel` (`x`'s last `num_contracting` dims with the kernel's first) on a prefetched FP8 kernel.

  Args:
    x: Dense input; its last `num_contracting` dimensions are contracted.
    pk: `prefetch_fp8_kernel` output; may be shared by several calls (their weight gradients are summed
      before the single reduction).
    mesh: The mesh.
    x_spec: PartitionSpec of `x`; the contracted dimensions must be unsharded.
    num_contracting: Number of contracted dimensions.
    ops: Per-device FP8 operations.
    partial_axes: Defaults to `token_partial_axes(mesh, x_spec, num_contracting)`; must match the
      `partial_axes` of `pk`.

  Returns:
    The dense output, sharded like `x`'s token dimensions.
  """
  spec = _padded_spec(x_spec, x.ndim)
  if any(_spec_axes(e) for e in spec[x.ndim - num_contracting :]):
    raise ValueError(f"prefetched FP8 dense needs unsharded contracted dimensions, got x_spec={spec}.")
  partial_axes = tuple(partial_axes) if partial_axes is not None else token_partial_axes(mesh, spec, num_contracting)
  _check_partial_axes(mesh, partial_axes)
  r_size = math.prod(mesh.shape[a] for a in partial_axes)
  k_ndim = pk.data.ndim
  if pk.wgrad_carrier.shape != (r_size, *pk.data.shape):
    raise ValueError(
        f"wgrad_carrier shape {pk.wgrad_carrier.shape} does not match partial_axes={partial_axes} "
        f"(expected {(r_size, *pk.data.shape)})."
    )
  n_out = k_ndim - num_contracting
  x_contract = tuple(range(x.ndim - num_contracting, x.ndim))
  k_contract = tuple(range(num_contracting))
  x_flatten = x.ndim - num_contracting
  k_flatten = num_contracting
  grad_flatten = -n_out
  y_spec = P(*spec[: x.ndim - num_contracting], *(None,) * n_out)
  carrier_dtype = pk.wgrad_carrier.dtype
  data = jax.lax.stop_gradient(pk.data)
  scale_inv = jax.lax.stop_gradient(pk.scale_inv)

  @jax.custom_vjp
  def _local_dense(x_l, carrier_l, data_l, scale_inv_l):
    del carrier_l
    lhs, _ = ops.quantize_x(x_l, x_flatten)
    rhs, _ = ops.kernel_tensor(data_l, scale_inv_l, x_l.dtype, k_flatten)
    return ops.gemm(lhs, rhs, (x_contract, k_contract))

  def _local_fwd(x_l, carrier_l, data_l, scale_inv_l):
    lhs, lhs_trans = ops.quantize_x(x_l, x_flatten)
    rhs, rhs_trans = ops.kernel_tensor(data_l, scale_inv_l, x_l.dtype, k_flatten)
    del carrier_l
    y_l = ops.gemm(lhs, rhs, (x_contract, k_contract))
    return y_l, (lhs_trans, rhs_trans)

  def _local_bwd(res, g_l):
    lhs_trans, rhs_trans = res
    g_lhs, g_rhs = ops.quantize_grad(g_l, grad_flatten)
    g_contract = tuple(range(g_l.ndim - n_out, g_l.ndim))
    k_noncontract = tuple(range(num_contracting, k_ndim))
    dgrad = ops.gemm(g_lhs, rhs_trans, (g_contract, k_noncontract))
    token_dims = tuple(range(x.ndim - num_contracting))
    wgrad = ops.gemm(lhs_trans, g_rhs, (token_dims, token_dims))
    return dgrad, wgrad[None].astype(carrier_dtype), None, None

  _local_dense.defvjp(_local_fwd, _local_bwd)
  return jax.shard_map(
      _local_dense,
      mesh=mesh,
      in_specs=(P(*spec), _partial_spec(partial_axes, k_ndim), P(), P()),
      out_specs=y_spec,
      check_vma=False,
  )(x, pk.wgrad_carrier, data, scale_inv)


def te_fp8_dense_ops(quantizer_set) -> Fp8DenseOps:
  """`Fp8DenseOps` built from TransformerEngine's FFI quantize and GEMM (current scaling only).

  Inside the per-device region, activations and gradients use `AmaxScope.LOCAL`, which equals
  TransformerEngine's `AmaxScope.TPSP` whenever the sequence dimension is not sharded over tensor-sequence axes.
  """
  # pylint: disable=import-outside-toplevel
  import transformer_engine.jax.cpp_extensions as tex  # pytype: disable=import-error
  from transformer_engine.jax.cpp_extensions.amax import AmaxScope  # pytype: disable=import-error
  from transformer_engine.jax.quantize import ScaledTensorFactory, ScalingMode, TensorUsage  # pytype: disable=import-error

  # pylint: enable=import-outside-toplevel
  kq = quantizer_set.kernel
  if kq is None or kq.scaling_mode != ScalingMode.CURRENT_TENSOR_SCALING:
    raise ValueError("te_fp8_dense_ops supports only TransformerEngine current scaling (te_fp8_currentscaling).")

  def quantize_x(x, flatten_axis):
    casted = tex.quantize(x, quantizer=quantizer_set.x, flatten_axis=flatten_axis, amax_scope=AmaxScope.LOCAL)
    return casted.get_tensor(usage=TensorUsage.LHS), casted.get_tensor(usage=TensorUsage.LHS_TRANS)

  def quantize_grad(g, flatten_axis):
    casted, _ = tex.quantize_dbias(
        g, is_dbias=False, quantizer=quantizer_set.dgrad, flatten_axis=flatten_axis, amax_scope=AmaxScope.LOCAL
    )
    return casted.get_tensor(usage=TensorUsage.LHS), casted.get_tensor(usage=TensorUsage.RHS)

  def kernel_tensor(data, scale_inv, dq_dtype, flatten_axis):
    # Mirrors the ScaledTensor that TransformerEngine's current-scaling kernel quantize returns: rowwise
    # data plus, for a 2x layout, its transpose as colwise data sharing the same scale.
    colwise = None
    if kq.q_layout.is_rowwise_colwise:
      colwise = jnp.transpose(data, (*range(flatten_axis, data.ndim), *range(flatten_axis)))
    amax = scale_inv * jnp.asarray(jnp.finfo(kq.q_dtype).max, jnp.float32)
    casted = ScaledTensorFactory.create(
        data=data,
        scale_inv=scale_inv,
        colwise_data=colwise,
        colwise_scale_inv=scale_inv if colwise is not None else None,
        amax=amax,
        scaling_mode=kq.scaling_mode,
        dq_dtype=dq_dtype,
        data_layout=kq.get_data_layout(),
        q_layout=kq.q_layout,
        flatten_axis=flatten_axis,
    )
    return casted.get_tensor(usage=TensorUsage.RHS), casted.get_tensor(usage=TensorUsage.RHS_TRANS)

  def gemm(lhs, rhs, contracting_dims):
    return tex.gemm(lhs, rhs, contracting_dims=contracting_dims)

  return Fp8DenseOps(quantize_x=quantize_x, quantize_grad=quantize_grad, kernel_tensor=kernel_tensor, gemm=gemm)


def _divides(shape, spec, mesh) -> bool:
  for dim, entry in zip(shape, _padded_spec(spec, len(shape))):
    if dim % math.prod(mesh.shape[a] for a in _spec_axes(entry)) != 0:
      return False
  return True


def maybe_te_fp8_prefetched_dense(
    x: jax.Array,
    kernel: jax.Array,
    contracting_dims,
    kernel_logical_axes: Sequence[str | None],
    quantizer_set,
    token_logical_axes: Sequence[str] = ("activation_batch", "activation_length"),
) -> jax.Array | None:
  """TransformerEngine `dense` via `prefetch_fp8_kernel` + `prefetched_fp8_dense`, or None when unsupported.

  Supported: current scaling, an active auto-sharded mesh, `NN` contraction (`x`'s last dims with the kernel's
  first), and every mesh axis of size > 1 sharding the tokens. Shardings come from the logical axis rules.
  """
  from maxtext.utils import sharding as maxtext_sharding  # pylint: disable=import-outside-toplevel

  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or any(t == jax.sharding.AxisType.Explicit for t in getattr(mesh, "axis_types", ())):
    return None
  x_contract, k_contract = (tuple(d) for d in contracting_dims)
  n = len(x_contract)
  if n == 0 or x_contract != tuple(range(x.ndim - n, x.ndim)) or k_contract != tuple(range(n)):
    return None
  if len(kernel_logical_axes) != kernel.ndim:
    return None
  rules = maxtext_sharding.get_logical_axis_rules()
  if not rules:
    return None
  kernel_spec = maxtext_sharding.logical_to_mesh_axes(tuple(kernel_logical_axes), mesh, rules=rules)
  n_tok = x.ndim - n
  tok_names = tuple(token_logical_axes[:n_tok]) + (None,) * max(0, n_tok - len(token_logical_axes))
  x_spec = maxtext_sharding.logical_to_mesh_axes(tok_names + (None,) * n, mesh, rules=rules)
  if kernel_spec is None or x_spec is None:
    return None
  if not _divides(kernel.shape, kernel_spec, mesh) or not _divides(x.shape, x_spec, mesh):
    return None
  partial_axes = token_partial_axes(mesh, _padded_spec(x_spec, x.ndim), n)
  if any(mesh.shape[a] > 1 and a not in partial_axes for a in mesh.axis_names):
    return None
  kernel_axes = {a for e in _padded_spec(kernel_spec, kernel.ndim) for a in _spec_axes(e)}
  if not kernel_axes <= set(partial_axes):
    return None
  try:
    ops = te_fp8_dense_ops(quantizer_set)
  except (ImportError, ValueError):
    return None
  pk = prefetch_fp8_kernel(kernel, mesh, kernel_spec, partial_axes)
  return prefetched_fp8_dense(x, pk, mesh, x_spec, num_contracting=n, ops=ops, partial_axes=partial_axes)
