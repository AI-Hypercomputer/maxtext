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

"""The Gated DeltaNet layer (`gdn.gated_delta_net`) on context-parallel rows.

Under context parallelism a device's rows are chunk r of their sequences, rank r of a CP group (`cp_group`; the rows
of the group's ranks are chunks of the same sequences, row for row: ds_ep_pipeline.cp_rows).  The layer reaches back
along the sequence twice -- its causal conv reads the K - 1 tokens before each token, and its delta rule carries a
recurrent state through the whole sequence -- so a rank takes both from the ranks before it:

  halo    rank r gets the last K - 1 pre-conv [q | k | v] tokens of rank r - 1 (cp_group.shift by 1; rank 0 gets
          zeros, the whole sequence's pad) and convolves [halo | row] (`gdn.causal_depthwise_conv`'s halo)
  fold    the row's delta-rule chunks composed into the one affine map of the state they apply, S_out = A S_in + B
  chain   h_in, the state entering the row: zero on rank 0; hop k (cp_group.hop) carries A h + B from rank k - 1 to
          rank k, k = 1 .. cp - 1
  replay  the delta rule's state scan over the row from h_in, in place of zero (`gdn.gdn_replay`)

A chunk's transition is affine in the state.  The rule's step (`gdn.gdn_replay`), with k_dec = k exp(g_last - g_cum)
(key heads repeated to the value heads) and v_new = u - w S, is

  S' = exp(g_last) S + k_dec^T v_new = (exp(g_last) I - k_dec^T w) S + k_dec^T u = A_i S + B_i:

A_i [Dk, Dk] a value head, on the LEFT of the state [Dk, Dv]; B_i [Dk, Dv].

Adapted from MaxText's kernels/attention/gdn_cp.py (as of 2026-11-24).  `compose` is its compose.  `fold`'s 'scan'
form is its compose_local's unpacked path, bit for bit (cp_test.CPGatedDeltaNet), with two changes: the key heads are
repeated inside the scan's body, a chunk at a time, not before it (no [N, B, H, C, Dk] copy), and one jax.checkpoint
wraps the whole scan, (I, 0) made inside it, as well as the body's: the backward keeps nothing of the fold but its
inputs (the replay's anyway) and recomputes it, where compose_local's body checkpoint alone keeps the N running (A, B)
carries -- 256 MiB a Qwen3.8 row (16 chunks of 64, 128 value heads of 128 x 128) a layer.  Its 'tree' form, the
default (config.gdn_cp_fold), takes the same maps in another association: every chunk's map at once, then adjacent
pairs composed level by level, inside the same one checkpoint -- the 16 dependent steps of a Qwen3.8 row become 4
levels of batched matmuls (within 1e-6 of the scan's in fp32, cp_test.CPGatedDeltaNet).  The halo is its
halo_exchange_for_conv within a CP group.  The chain stands in for its incoming_state, a Hillis-Steele prefix of the
(A, B) pairs over the whole context axis (log2 cp rounds of a pair, 16 MiB a Qwen3.8 row) and a psum for the final
state: here cp - 1 rounds of one 8 MiB state on one pair a group, and no final state (every sequence starts from
zero, and training wants none at its end).

The training path's rule only (`unsupported`): no packed documents (segment ids), and gdn_scan_impl 'scan' (the
Triton kernels start from zero).  These run inside a shard_map in which 'expert' is Manual -- a stage
program's (ds_ep.qwen_mixer_part) or a test's -- reading the CP group from `group`, anything with cp > 1, ep and
cp_collectives (a ds_ep.StageConfig), and naming their collectives' profiler scopes HALO_SCOPE and STATE_SCOPE, with a
batch-split half's tag beneath (`tag`).  `gdn_pre`, `chain` and `gdn_post` are the layer's segments, for a caller that
runs other work between them; `gated_delta_net` runs them in a row.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from maxtext.experimental.mpmd.jax import cp_group
from maxtext.experimental.mpmd.jax.qwen35 import gdn

HALO_SCOPE = "cp_gdn_halo"
STATE_SCOPE = "cp_gdn_state"
_HI = lax.Precision.HIGHEST


def unsupported(config, packed=False):
  """Why this layer does not run `config`'s Gated DeltaNet (with packed documents where `packed`), or None."""
  why = []
  if config.gdn_scan_impl != "scan":
    why.append(
        f"gdn_scan_impl={config.gdn_scan_impl!r}: its Triton kernels start the recurrent state from zero, a "
        "context-parallel row from the state its sequence's earlier rows leave (gdn_scan_impl 'scan' does)"
    )
  if packed:
    why.append("packed documents (segment ids): their masks restart the state and the conv at each document")
  return "; ".join(why) or None


def compose(left, right):
  """The affine map `left`, then `right` (MaxText's gdn_cp.compose): S -> A_r (A_l S + B_l) + B_r, i.e.
  (A_r A_l, A_r B_l + B_r).  A [..., Dk, Dk], B [..., Dk, Dv], fp32, at HIGHEST."""
  A_l, B_l = left
  A_r, B_r = right
  return jnp.matmul(A_r, A_l, precision=_HI), jnp.matmul(A_r, B_l, precision=_HI) + B_r


def chunk_maps(w, u, k, g, rep):
  """Delta-rule chunks' affine state maps (A_i, B_i): A_i = exp(g_last) I - k_dec^T w_i [..., H, Dk, Dk], B_i =
  k_dec^T u_i [..., H, Dk, Dv], fp32 at HIGHEST, from `gdn.gdn_factors`' w, u [..., H, C, D], k [..., Hk, C, Dk] and
  g_cum [..., H, C] of one chunk or of a stack of them (any leading axes)."""
  if rep > 1:  # value head j <- key head j // rep, as the rule's step repeats them
    k = jnp.repeat(k, rep, axis=-3)
  eye = jnp.eye(k.shape[-1], dtype=jnp.float32)
  g_last = g[..., -1]
  decay = jnp.exp(g_last)[..., None, None]
  k_g = k.astype(jnp.float32) * jnp.exp(g_last[..., None] - g)[..., None]
  k_g_t = k_g.swapaxes(-1, -2)
  A = decay * eye - jnp.matmul(k_g_t, w.astype(jnp.float32), precision=_HI)
  B = jnp.matmul(k_g_t, u.astype(jnp.float32), precision=_HI)
  return A, B


def compose_tree(A, B):
  """The maps (A[i], B[i]), i = 0 .. N - 1 along the leading axis, composed in order, map 0 first, into one (A, B):
  adjacent pairs (2j, 2j + 1) composed at once, level by level (log2 N levels; an odd last map passes up a level
  as it is), so that the N - 1 compositions run as batched matmuls, not one after another."""
  while A.shape[0] > 1:
    n = A.shape[0]
    m = n - n % 2
    pairs = lambda t: t[:m].reshape((m // 2, 2) + t.shape[1:])  # noqa: E731
    a, b = pairs(A), pairs(B)
    A2, B2 = compose((a[:, 0], b[:, 0]), (a[:, 1], b[:, 1]))
    if n % 2:
      A2, B2 = jnp.concatenate([A2, A[m:]]), jnp.concatenate([B2, B[m:]])
    A, B = A2, B2
  return A[0], B[0]


def fold(xs, meta, form="tree"):
  """The chunks of `gdn.gdn_factors`' (xs, meta) composed in order, chunk 0 first, into the one affine map of the
  state they apply: S_out = A S_in + B -> A [B, H, Dk, Dk], B [B, H, Dk, Dv], fp32.  Chunk i's map is A_i =
  exp(g_last) I - k_dec^T w_i, B_i = k_dec^T u_i (the module docstring, `chunk_maps`).  One jax.checkpoint wraps the
  whole fold, so that its backward keeps nothing of it but its inputs.  `form` (config.GDN_CP_FOLDS):
    'tree'  every chunk's map at once, then `compose_tree`: the N - 1 compositions in log2 N levels of batched
            matmuls.  Its backward recomputes the levels and holds them: about twice the N chunk maps.
    'scan'  a lax.scan from (I, 0), one chunk's map and composition a step, the body checkpointed too: MaxText's
            compose_local, bit for bit; its backward holds the N carries."""
  if meta.packed:
    raise ValueError("fold: packed documents' masks restart the state inside a row; the fold has none")
  w, u, _, k, g = xs[:5]  # [N, B, H, C, Dk], [N, B, H, C, Dv], q_c, [N, B, Hk, C, Dk], [N, B, H, C]
  rep = meta.rep

  def tree(w, u, k, g):
    return compose_tree(*chunk_maps(w, u, k, g, rep))

  def scan(w, u, k, g):
    dk = k.shape[-1]
    eye = jnp.eye(dk, dtype=jnp.float32)

    @jax.checkpoint
    def body(carry, chunk):
      return compose(carry, chunk_maps(*chunk, rep)), None

    lead = w.shape[1:3]  # (B, H)
    init = (jnp.broadcast_to(eye, lead + (dk, dk)), jnp.zeros(lead + (dk, u.shape[-1]), jnp.float32))
    return lax.scan(body, init, (w, u, k, g))[0]

  forms = {"tree": tree, "scan": scan}
  if form not in forms:
    raise ValueError(f"fold: form must be one of {tuple(forms)}, got {form!r}")
  return jax.checkpoint(forms[form])(w, u, k, g)


def chain(A, B, group, *, tag=None):
  """h_in [R, H, Dk, Dv], fp32: the state entering this device's rows, from the folds (A, B) of the ranks before it in
  its CP group -- zero on rank 0, A_{k-1} h_{k-1} + B_{k-1} on rank k -- in cp - 1 hops: hop k sends rank k - 1's
  A h + B (hop 1: B, from rank 0's zero) to rank k (cp_group.hop, scope STATE_SCOPE), which keeps it.  Every rank
  computes each hop's A h + B (SPMD); rank k - 1's is the one sent."""
  r = cp_group.rank(group)
  h = jnp.zeros_like(B)
  for k in range(1, group.cp):
    out = B if k == 1 else jnp.matmul(A, h, precision=_HI) + B
    h = jnp.where(r == k, cp_group.hop(out, group, k, name=STATE_SCOPE, tag=tag), h)
  return h


def gdn_pre(params, x, config, group, *, segment_ids=None, tag=None):
  """The layer up to its state exchange, on this device's rows x [R, L, E]: the projections, the conv with the halo
  from the rank before (cp_group.shift, scope HALO_SCOPE), the gates, the delta rule's factors and their fold ->
  ((A, B), carry): the rows' affine state map, for `chain`, and what `gdn_post` replays."""
  why = unsupported(config, packed=segment_ids is not None)
  if why:
    raise ValueError(f"context parallelism (cp={group.cp}) and the Gated DeltaNet: {why}")
  halo, k = None, config.gdn_conv_kernel_dim
  if k > 1:
    if x.shape[1] < k - 1:
      raise ValueError(
          f"rows of {x.shape[1]} tokens: a row's conv reads the K - 1 = {k - 1} tokens before its first, which the "
          f"rank before it holds only in a row of {k - 1} or more (cp={group.cp})"
      )
    halo = lambda tail: cp_group.shift(tail, group, 1, name=HALO_SCOPE, tag=tag)  # noqa: E731
  query, key, value, g, beta, z = gdn.gdn_inputs(params, x, None, config, halo=halo)
  xs, meta = gdn.gdn_factors(
      query,
      key,
      value,
      g,
      beta,
      config.gdn_chunk_size,
      config.use_qk_norm_in_gdn,
      config.dtype,
      chunk_inverse=config.gdn_chunk_inverse,
  )
  return fold(xs, meta, config.gdn_cp_fold), (xs, meta, z)


def gdn_post(params, carry, h_in, config):
  """The layer from its state exchange on: the delta rule's state scan over the rows from h_in (`chain`'s), then the
  gated norm and out_proj -> [R, L, E].  `carry`: `gdn_pre`'s."""
  xs, meta, z = carry
  return gdn.gdn_output(params, gdn.gdn_replay(xs, meta, h_in), z, config)


def gated_delta_net(params, x, config, group, *, segment_ids=None, tag=None):
  """`gdn.gated_delta_net` on this device's context-parallel rows x [R, L, E] -> [R, L, E]: `gdn_pre`, `chain`,
  `gdn_post`.  Across a CP group the rows' outputs are the whole sequences' (cp_test.CPGatedDeltaNet)."""
  (A, B), carry = gdn_pre(params, x, config, group, segment_ids=segment_ids, tag=tag)
  return gdn_post(params, carry, chain(A, B, group, tag=tag), config)
