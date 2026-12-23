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

"""GPU test: the prefetched FP8 dense with TransformerEngine ops matches `transformer_engine.jax.dense.dense`.

Needs TransformerEngine and at least one GPU; uses every local GPU as an `fsdp` mesh axis.
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

from maxtext.layers import te_fp8_dense


def _min_gpu_compute_capability() -> tuple[int, int] | None:
  """Returns the minimum local GPU `(major, minor)` compute capability, or None."""
  ccs = []
  for dev in jax.local_devices():
    if dev.platform != "gpu":
      return None
    raw = getattr(dev, "compute_capability", None)
    if raw is None:
      return None
    parts = str(raw).split(".")
    ccs.append((int(parts[0]), int(parts[1]) if len(parts) > 1 else 0))
  return min(ccs) if ccs else None


def _has_te_fp8_gpu() -> bool:
  """Returns True when TransformerEngine is importable on SM >= 9.0 GPUs (FP8 cuBLASLt)."""
  try:
    import transformer_engine.jax as te_jax  # pylint: disable=import-outside-toplevel
  except ImportError:
    return False
  cc = _min_gpu_compute_capability()
  if cc is not None:
    return cc >= (9, 0)
  if not any(d.platform == "gpu" for d in jax.local_devices()):
    return False
  get_cc = getattr(te_jax, "get_device_compute_capability", None)
  if callable(get_cc):
    try:
      return int(get_cc(0)) >= 90
    except Exception:  # pylint: disable=broad-exception-caught
      return False
  return False


@pytest.mark.gpu_only
@unittest.skipUnless(_has_te_fp8_gpu(), "needs TransformerEngine and an SM >= 9.0 GPU (FP8 support)")
class TePrefetchedFp8DenseGpuTest(unittest.TestCase):

  CASES = (
      # (name, x shape, kernel shape, num_contracting, kernel spec)
      ("2d", (4, 256, 512), (512, 256), 1, P("fsdp", None)),
      ("3d_out", (4, 256, 512), (512, 4, 64), 1, P("fsdp", None, None)),
      ("3d_contract", (4, 256, 4, 64), (4, 64, 512), 2, P(None, None, "fsdp")),
  )

  def test_matches_te_dense(self):
    # pylint: disable=import-outside-toplevel
    from transformer_engine.jax.dense import dense
    from transformer_engine.jax.quantize import QuantizerFactory, ScalingMode
    from transformer_engine.jax.sharding import MeshResource, global_shard_guard

    # pylint: enable=import-outside-toplevel
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("fsdp",), axis_types=(jax.sharding.AxisType.Auto,))
    for name, xshape, kshape, nc, kspec in self.CASES:
      with self.subTest(name):
        x_spec = P("fsdp", *(None,) * (len(xshape) - 1))
        x = jax.random.normal(jax.random.key(0), xshape, jnp.bfloat16)
        k = (0.05 * jax.random.normal(jax.random.key(1), kshape, jnp.float32)).astype(jnp.bfloat16)
        n_tok = len(xshape) - nc
        cot = jax.random.normal(jax.random.key(2), xshape[:n_tok] + kshape[nc:], jnp.bfloat16)
        x_contract = tuple(range(len(xshape) - nc, len(xshape)))
        k_contract = tuple(range(nc))
        with jax.set_mesh(mesh), global_shard_guard(MeshResource(fsdp_resource="fsdp")):
          x = jax.device_put(x, NamedSharding(mesh, x_spec))
          k = jax.device_put(k, NamedSharding(mesh, kspec))
          # Float8CurrentScaling's defaults: E4M3 forward, E5M2 backward, rowwise + colwise kernel.
          qs = QuantizerFactory.create_set(
              scaling_mode=ScalingMode.CURRENT_TENSOR_SCALING,
              fwd_dtype=jnp.float8_e4m3fn,
              bwd_dtype=jnp.float8_e5m2,
              is_2x2x=True,
          )
          ops = te_fp8_dense.te_fp8_dense_ops(qs)
          partial = te_fp8_dense.token_partial_axes(mesh, x_spec, nc)

          def ref_loss(x, k, qs=qs, x_contract=x_contract, k_contract=k_contract, cot=cot):
            y = dense(x, k, contracting_dims=(x_contract, k_contract), quantizer_set=qs)
            return jnp.sum((y * cot).astype(jnp.float32)), y

          def new_loss(x, k, ops=ops, kspec=kspec, x_spec=x_spec, partial=partial, nc=nc, cot=cot):
            pk = te_fp8_dense.prefetch_fp8_kernel(k, mesh, kspec, partial)
            y = te_fp8_dense.prefetched_fp8_dense(x, pk, mesh, x_spec, num_contracting=nc, ops=ops)
            return jnp.sum((y * cot).astype(jnp.float32)), y

          def grad(f):
            return jax.jit(jax.value_and_grad(f, argnums=(0, 1), has_aux=True))

          (_, y_ref), (dx_ref, dk_ref) = grad(ref_loss)(x, k)
          (_, y_new), (dx_new, dk_new) = grad(new_loss)(x, k)

        def as_f32(a):
          return np.asarray(a.astype(jnp.float32))

        # Same FP8 operands and the same GEMMs: forward and dgrad are bit-identical.
        np.testing.assert_array_equal(as_f32(y_new), as_f32(y_ref))
        np.testing.assert_array_equal(as_f32(dx_new), as_f32(dx_ref))
        # wgrad: bit-identical on one device. Across devices the bf16 partial sums are added in a different
        # order (per-device partials, then one reduce-scatter), so compare with a relative L2 bound: elementwise
        # differences are a few bf16 ULPs of the summands, largest relative to the result near cancellations.
        if n == 1:
          np.testing.assert_array_equal(as_f32(dk_new), as_f32(dk_ref))
        else:
          a, b = as_f32(dk_new), as_f32(dk_ref)
          self.assertLess(float(np.linalg.norm(a - b) / np.linalg.norm(b)), 5e-3)


if __name__ == "__main__":
  unittest.main()
