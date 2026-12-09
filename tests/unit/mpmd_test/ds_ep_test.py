# Copyright 2026 Google LLC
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

"""CPU check of the FSDP x EP x PP MPMD pipeline against a monolithic reference.

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \
        python3 -m pytest tests/unit/mpmd_test/ds_ep_test.py -q

(XLA_FLAGS="--xla_force_host_platform_device_count=8 --xla_cpu_experimental_ynn_fusion_type=" runs the
classes that need 8 devices too, and the checks XLA:CPU's YNNPACK fusions break: testing.needs_ynn_off.)

The reference is `jax.grad` of ONE shard_map on ONE stage's mesh that runs
every layer for every microbatch, taking the fp32 storage weights and doing
the bf16 cast + all-gather inside -- so its reduce-scatter comes from AD's
transpose of `all_gather`, not from `ds_ep._scatter_leaf`, and its gradient
accumulation across microbatches is AD's, not the pipeline's donated buffers.
Kernels (megablox, ragged sort, tokamax splash) run in interpret / fallback
mode, but they are the same kernels on both sides.

Besides the classes on MaxText's kernels: the configuration / schedule /
plan checks, the pure-JAX `ragged_dot` experts, tokamax splash against the
reference attention, and `PipelineXlaKernels` -- the whole pipeline against
the reference with `gmm_impl='ragged_dot'` and the argsort dispatch (XLA's
ops, no MaxText kernel).  Of one chunk's programs against each other: the
stash and composed programs (StashAndCompose) and the zero-bubble
schedules' split backward, I and W, against the backward it is cut from
(SplitBackward), bit for bit.  The tests of ten seconds or more, and
`PipelineVsReference` and `StashAndCompose` (the pipeline on MaxText's
kernels), are marked scheduled_only (of `PipelineXlaKernels` the fp32 check
against the reference and the layer-split and cost checks run on every PR);
`TraceNames`, which takes seconds on MaxText's megablox kernels, is not
marked scheduled_only and runs on every PR.  Those of several minutes each
skip unless MAXTEXT_MPMD_SLOW_TESTS=1, run by hand (testing.slow).  Each
class asks for the devices it needs: two pipeline stages take 4 CPU devices,
as in MaxText's CPU CI (testing.stage_axes: FSDP 1 x EP 2 a stage, FSDP 2 x
EP 2 on 8); the few classes that need 8 say why.
"""
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from maxtext.experimental.mpmd.jax.deepseek import attention
from maxtext.experimental.mpmd.jax.deepseek.config import DeepSeekConfig
from maxtext.experimental.mpmd.jax import testing

TILE = (128,) * 9
ROOT = testing.import_root()  # the children's working directory

try:  # tiny()'s attention kernel, as in the benchmark
  import tokamax  # noqa: F401

  HAVE_TOKAMAX = True
except Exception:  # pragma: no cover
  HAVE_TOKAMAX = False


def setUpModule():
  testing.require_cpu()


def _rel(a, b):
  a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
  return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


@unittest.skipUnless(HAVE_TOKAMAX, "needs tokamax")
class TokamaxSplashAttention(unittest.TestCase):
  """deepseek.attention's 'tokamax_splash' kernel (the pipeline's and the
  MaxText baseline's; interpret mode off TPU) against reference_attention:
  the output and all three input gradients, with MLA's unequal qk / v head
  dims, over several blocks, with and without segment ids."""

  def test_matches_reference_attention(self):
    """Compile-bound: interpreted, each case's kernel is a program of a couple of hundred XLA kernels.  So the eight
    cases, and the reference once for both sa_use_base2_exp (it reads no config), are one jitted program: one
    compile, about 4.5 s on a CPU, where the eager VJPs (every op its own compile) took 7."""
    b, t, n, dqk, dv = 2, 256, 2, 192, 128

    @jax.jit
    def make_inputs():
      ks = jax.random.split(jax.random.key(0), 4)
      segs = jnp.concatenate([jnp.zeros((b, 100), jnp.int32), jnp.ones((b, t - 100), jnp.int32)], axis=1)
      q = jax.random.normal(ks[0], (b, t, n, dqk)) * 0.3
      k = jax.random.normal(ks[1], (b, t, n, dqk)) * 0.3
      v = jax.random.normal(ks[2], (b, t, n, dv))
      ct = jax.random.normal(ks[3], (b, t, n, dv))
      return segs, {dt: tuple(x.astype(dt) for x in (q, k, v, ct)) for dt in ("float32", "bfloat16")}

    def vjp(f, q, k, v, ct):
      y, pullback = jax.vjp(f, q, k, v)
      return y, pullback(ct)

    @jax.jit
    def cases(inputs, segs):
      kernel, expected = {}, {}
      for dt, x in inputs.items():
        for seg in (None, segs):
          expected[dt, seg is not None] = vjp(lambda q, k, v, seg=seg: attention.reference_attention(q, k, v, seg), *x)
          for base2 in (False, True):
            cfg = DeepSeekConfig(
                attention_kernel="tokamax_splash",
                sa_block_q=128,
                sa_block_kv=128,
                sa_block_kv_compute=128,
                sa_use_base2_exp=base2,
            )
            kernel[base2, dt, seg is not None] = vjp(
                lambda q, k, v, seg=seg, cfg=cfg: attention.attention_op(q, k, v, seg, cfg), *x
            )
      return kernel, expected

    segs, inputs = make_inputs()  # bit for bit the eager inputs
    kernel, expected = cases(inputs, segs)
    for base2 in (False, True):
      with self.subTest(sa_use_base2_exp=base2):
        for dt, tol in (("float32", 1e-5), ("bfloat16", 2e-2)):
          for seg in (False, True):
            (ya, va), (yb, vb) = kernel[base2, dt, seg], expected[dt, seg]
            with self.subTest(dtype=dt, segment_ids=seg):
              self.assertEqual(ya.dtype, yb.dtype)
              self.assertLess(_rel(ya, yb), tol)
              for name, a, c in zip("qkv", va, vb):
                self.assertLess(_rel(a, c), tol, f"d{name}")

  def test_base2_exp_reaches_the_kernel(self):
    """DeepSeekConfig.sa_use_base2_exp is tokamax's SplashConfig.use_base2_exp, on by default as MaxText's (the
    kernels scale a bf16 query by log2(e) rounded to bf16, see config.py); off, the exact softmax."""
    tsk = attention.tokamax_splash_module("splash_attention_kernel")
    seen, real = [], tsk.SplashConfig

    def spy(**kw):
      seen.append(kw["use_base2_exp"])
      return real(**kw)

    q, v = jnp.zeros((1, 128, 1, 192), jnp.float32), jnp.zeros((1, 128, 1, 128), jnp.float32)
    blocks = dict(attention_kernel="tokamax_splash", sa_block_q=128, sa_block_kv=128, sa_block_kv_compute=128)
    with mock.patch.object(tsk, "SplashConfig", spy):
      for cfg in (DeepSeekConfig(**blocks, sa_use_base2_exp=False), DeepSeekConfig(**blocks)):
        attention.tokamax_splash_attention(q, q, v, None, cfg)
    self.assertEqual(seen, [False, True])


if __name__ == "__main__":
  unittest.main()
