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

"""The gated full-attention layer (`attention.gated_attention`) on context-parallel rows.

Under context parallelism a device's rows are chunk r of their sequences, rank r of a CP group (`cp_group`; the rows
of the group's ranks are chunks of the same sequences, row for row: ds_ep_pipeline.cp_rows).  Every op of the layer
is per token -- the projections, the norms, the rotary embedding (of the tokens' positions in their sequences, which
the caller passes: chunk r's, r L + 0 .. L - 1), the gate, the out projection -- but the kernel, where a token attends
every token of its sequence before it.  Two ways to bring a sequence to its kernel (`SCHEMES`, StageConfig.cp_attn):

  ulysses    the roped query, key and value through ONE exchange (cp_group.exchange_heads, scope QKV_SCOPE): rank r
             holds H / cp query heads and the Hkv / cp kv heads they read of its group's whole sequences, and runs the
             kernel on them -- q_len = kv_len = seq, the sequences' one segment (all-one segment ids of length seq),
             a config of the rank's head counts (`rank_config`: the jax splash kernel builds its mask from it) -- and
             the inverse exchange of its output (scope OUT_SCOPE) hands every rank its own chunk's every head back.
  kv_gather  the keys and values of the ranks before this one in front of its own (cp_group.gather_kv: cp - 1
             shifts, scope KV_SCOPE), the row's queries against them at offset (cp - 1) L: one static causal mask on
             every rank, the keys' segment ids taking out the slots no earlier rank fills.  Every head stays home;
             the kernel's work is uneven (rank cp - 1 attends its whole sequence, rank 0 its own chunk, behind one
             mask) and the bytes are few (the kv only, Hkv of H heads).

Either is the whole sequence's attention at every token, in the kernel's own roundings (cp_test.CPGatedAttention).
Like `gdn_cp`, these run inside a shard_map in which 'expert' is Manual -- a stage program's (ds_ep.qwen_mixer_part)
or a test's -- reading the CP group from `group` (anything with cp > 1, ep and cp_collectives: a ds_ep.StageConfig),
and naming their collectives' profiler scopes, a batch-split half's tag beneath (`tag`).  `exchange_qkv`,
`ulysses_kernel`, `exchange_out`, `gather_kv` and `kv_gather_kernel` are the schemes' segments, for a caller that runs
other work between them; `gated_attention` runs them in a row between `attention.attention_pre` and
`attention.attention_post`.  Both schemes take num_kv_heads a multiple of cp (`unsupported`).
"""

from __future__ import annotations

import jax.numpy as jnp

from maxtext.experimental.mpmd.jax import cp_group
from maxtext.experimental.mpmd.jax.qwen35 import _ops
from maxtext.experimental.mpmd.jax.qwen35 import attention

QKV_SCOPE = "cp_ulysses_qkv"
OUT_SCOPE = "cp_ulysses_out"
KV_SCOPE = "cp_kv_gather"
SCHEMES = ("ulysses", "kv_gather")


def unsupported(config, cp):
  """Why this layer does not run `config`'s gated attention at context parallelism `cp`, either scheme, or None."""
  why = []
  if config.num_kv_heads % cp:
    why.append(
        f"num_kv_heads={config.num_kv_heads} is not a multiple of cp={cp}: Ulysses' exchange hands each rank of a CP "
        "group Hkv / cp kv heads, with the query heads that read them"
    )
  if config.attention_kernel == "cudnn":
    why.append(
        "attention_kernel 'cudnn': cuDNN's fused attention takes no query offset or key segment ids (kv_gather's), "
        "and context parallelism's gated attention is built for the TPU and CPU kernels"
    )
  return "; ".join(why) or None


def rank_config(config, cp):
  """`config` with a rank's head counts under ulysses, H / cp query heads and Hkv / cp kv heads: the kernel's config
  (the jax splash kernel builds its MultiHeadMask from num_query_heads)."""
  return config.replace(num_query_heads=config.num_query_heads // cp, num_kv_heads=config.num_kv_heads // cp)


def exchange_qkv(q, k, v, group, *, tag=None):
  """ulysses' exchange: the rows' roped query [R, L, H, D] and key and value [R, L, Hkv, D] -> this rank's heads of
  the group's whole sequences, [R, cp L, H / cp, D] and [R, cp L, Hkv / cp, D] (cp_group.exchange_heads, QKV_SCOPE)."""
  return tuple(cp_group.exchange_heads([q, k, v], group, name=QKV_SCOPE, tag=tag))


def ulysses_kernel(q, k, v, config, group):
  """ulysses' kernel: a rank's heads over the whole sequences, causal, the sequences' one segment, in the rank's
  head counts (`rank_config`) -> [R, cp L, H / cp, D]."""
  return _ops.attention(q, k, v, jnp.ones(q.shape[:2], jnp.int32), rank_config(config, group.cp))


def exchange_out(o, group, *, tag=None):
  """ulysses' inverse exchange: the kernel's output, a rank's heads of the whole sequences [R, cp L, H / cp, D] ->
  every head of the rows' own chunk [R, L, H, D] (cp_group.unexchange, OUT_SCOPE)."""
  return cp_group.unexchange(o, group, 2, 1, name=OUT_SCOPE, tag=tag)


def gather_kv(k, v, group, *, tag=None):
  """kv_gather's exchange: the rows' roped key and value [R, L, Hkv, D] -> (keys, values [R, cp L, Hkv, D], their
  segment ids [R, cp L], the queries' offset (cp - 1) L): the earlier ranks' chunks in front of the rows' own, zeros
  where no rank is (cp_group.gather_kv on [k | v], one payload a shift, KV_SCOPE)."""
  hkv = k.shape[2]
  kv, kv_segment_ids, offset = cp_group.gather_kv(jnp.concatenate([k, v], axis=2), group, name=KV_SCOPE, tag=tag)
  return kv[:, :, :hkv], kv[:, :, hkv:], kv_segment_ids, offset


def kv_gather_kernel(q, k, v, kv_segment_ids, offset, config):
  """kv_gather's kernel: the rows' queries [R, L, H, D] against `gather_kv`'s keys and values at its offset, the
  queries one segment (attention_op's, with key ids and no query ids) -> [R, L, H, D]."""
  return _ops.attention(q, k, v, None, config, kv_segment_ids, offset)


def gated_attention(params, x, positions, config, group, *, scheme="ulysses", tag=None):
  """`attention.gated_attention` on this device's context-parallel rows x [R, L, E], their tokens at `positions`
  [R, L] of their sequences -> [R, L, E]: `attention.attention_pre`, the `scheme`'s exchange(s) and kernel,
  `attention.attention_post`.  Across a CP group the rows' outputs are the whole sequences' (cp_test.CPGatedAttention).
  """
  if scheme not in SCHEMES:
    raise ValueError(f"context parallelism's gated attention: scheme must be one of {SCHEMES}, got {scheme!r}")
  why = unsupported(config, group.cp)
  if why:
    raise ValueError(f"context parallelism (cp={group.cp}) and the gated attention: {why}")
  q, k, v, gate = attention.attention_pre(params, x, positions, config)
  if scheme == "ulysses":
    out = exchange_out(ulysses_kernel(*exchange_qkv(q, k, v, group, tag=tag), config, group), group, tag=tag)
  else:
    out = kv_gather_kernel(q, *gather_kv(k, v, group, tag=tag), config)
  return attention.attention_post(params, out, gate, config)
