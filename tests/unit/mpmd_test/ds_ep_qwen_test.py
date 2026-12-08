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

"""CPU checks of the MPMD pipeline's Qwen3.5-family layers (Qwen3.8-2.4T-A95B, Qwen3.5-397B-A17B).

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 \
        python3 -m pytest tests/unit/mpmd_test/ds_ep_qwen_test.py -q

`ds_ep` builds the Qwen3.5 family's layers when `StageConfig.model` is a
`maxtext.experimental.mpmd.jax.qwen35.config.Qwen35Config`
(MaxText's `decoder_block: qwen3_5`: three Gated DeltaNet layers then one gated full-attention layer, every layer
MoE with a sigmoid-gated shared expert).  What `ds_ep_test` holds for DeepSeek-V3, this file holds for them:

  * the chunk trees, specs and layer kinds, the refusals, the `--model` flags and MaxText's FLOPs -- nothing
    compiled;
  * one chunk's programs against `maxtext.experimental.mpmd.jax.qwen35.model.decoder_layer`, and the MoE half against
    `maxtext.experimental.mpmd.jax.qwen35.moe.sparse_moe_block` (the port, MaxText's numerics), forward and backward;
  * the whole pipeline against `ds_ep_test.reference` (the monolith) and against
    `maxtext.experimental.mpmd.jax.qwen35.train`'s loss
    (the port), in fp32 on XLA's ops -- `ragged_dot` experts, the argsort dispatch -- at rounding-level bounds;
    the repeat scope bit for bit against the step scope;
  * batch split (QwenBatchSplit): the GDN or attention mixer in the phase where DeepSeek's attention runs, against
    the unsplit monolith (top-k) and the halved one (random routing), under breadth and interleaved 1F1B's F&B
    pairs;
  * a chunk's backward cut into the zero-bubble schedules' I and W against the backward it is cut from, bit for bit
    (QwenSplitBackward, ds_ep_test.check_split), and zbh1 / zbh2 against 1F1B, bit for bit (QwenZeroBubble,
    ds_ep_test.check_zero_bubble);
  * StagePrograms.init's Qwen rules (and the port's copy of them, `qwen35.init`), the gathered compute copies' dtypes
    (fp32 where MaxText reads a stored value in fp32), and the CLI;
  * the benchmark's kernels in bf16 -- megablox, the ragged sort, tokamax splash -- against the monolith and the
    port, batch split too, at bounds calibrated from the port's own bf16 floor (QwenMaxTextKernels), and the ragged
    sort's dx against MaxText's direct gather, bit for bit, what the refusals let through at ep 1
    (QwenDispatchVsMaxText).

The port shares its Gated DeltaNet, gated attention and norms with ds_ep's layer, as
`maxtext.experimental.mpmd.jax.deepseek` shares
MLA with DeepSeek's, so a bug in those would cancel here: `qwen35_model_test` (against a float64 recurrence) and
`qwen35_maxtext_parity_test` (against MaxText's qwen3_5) hold them.  Against the port every token takes all
experts (top-k = E), for the reason ds_ep_parity's docstring gives: top-k with k < E flips on last-bit
differences.  The MoE half alone (QwenMoeVsPort) is where top-k < E is checked, at router logits with no ties.
"""
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from maxtext.experimental.mpmd.jax import ds_ep
from maxtext.experimental.mpmd.jax import testing


def setUpModule():
  testing.require_cpu()


class QwenDispatchVsMaxText(unittest.TestCase):
  """What `_check_qwen`'s moe_use_direct_token_gather refusal rests on, on MaxText's own kernels in bf16: the
  ragged sort's backward sums dx over a token's k copies as MaxText's direct gather does, and the argsort dispatch
  here (repeat + sort, MaxText's without the flag) does not -- so the flag is refused with use_ragged_sort off only,
  and at ep 1 the ragged sort is MaxText's moe_use_direct_token_gather=true."""

  def test_ragged_sort_is_the_direct_gather(self):
    """ring_ragged_sort at ep 1 in a one-device shard_map, as moe_experts calls it, against MaxText's direct gather
    (sort_activations.route, which its argsort dispatch runs under moe_use_direct_token_gather): the same rows, and
    dx bit for bit -- both sum a token's k copies in fp32 and round once.  moe_experts' argsort dispatch (at ep 1:
    the ids not rolled) gives the same rows, but its dx, summed in bf16, differs (42,942 of 131,072 elements, by up
    to 0.0625, on jax 0.11.1).  Top-4 of 8: at top-2 the two agree, as two bf16 terms add exactly in fp32 and
    either sum rounds that once."""
    from maxtext.kernels import sort_activations
    from maxtext.kernels.ragged import ragged_sort
    from maxtext.experimental.mpmd.jax.deepseek import moe as ds_moe

    T, D, E, K = 512, 256, 8, 4
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((T, D)), jnp.bfloat16)
    idx = jnp.asarray(np.stack([rng.permutation(E)[:K] for _ in range(T)]), jnp.int32)
    g = jnp.asarray(rng.standard_normal((T * K, D)), jnp.bfloat16)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ds_ep.FE)
    ragged = jax.shard_map(
        lambda x, i: ragged_sort.ring_ragged_sort(x, i, E, K, ds_ep.EP_AXIS, 1)[0],
        mesh=mesh,
        in_specs=(P(), P()),
        out_specs=P(),
        check_vma=False,
    )
    dispatch = {
        "ragged sort": lambda x: ragged(x, idx),
        "direct gather": lambda x: sort_activations.route(x, idx, False),
        "argsort": lambda x: ds_moe._sort_activations(jnp.repeat(x, K, axis=0), jnp.argsort(idx.reshape(-1))),
    }
    y, dx = {}, {}
    for name, f in dispatch.items():
      out, vjp = jax.vjp(jax.jit(f), x)
      d = vjp(g)[0]
      self.assertEqual((out.dtype, d.dtype), (jnp.bfloat16, jnp.bfloat16), name)
      y[name], dx[name] = np.asarray(out, np.float32), np.asarray(d, np.float32)
    for name in ("ragged sort", "argsort"):
      np.testing.assert_array_equal(y[name], y["direct gather"], err_msg=f"{name}: the rows")
    np.testing.assert_array_equal(dx["ragged sort"], dx["direct gather"], err_msg="ragged sort: dx")
    differ = int(np.sum(dx["argsort"] != dx["direct gather"]))
    print(
        f"the argsort dispatch's dx against the direct gather's: {differ} of {dx['argsort'].size} elements differ, "
        f"by up to {np.abs(dx['argsort'] - dx['direct gather']).max():.3g}"
    )
    self.assertGreater(differ, dx["argsort"].size // 10)
