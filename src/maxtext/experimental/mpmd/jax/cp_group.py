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

"""Collectives over a context-parallel group: the cp devices of an 'expert' ring that hold the chunks of the same
sequences (StageConfig.cp).

A stage's rows shard over ('fsdp', 'expert') (ds_ep_pipeline.cp_rows): device e of an 'expert' ring of ep devices is
rank e % cp of the group e // cp of that ring -- cp consecutive devices -- and every one of its rows is chunk e % cp of
a sequence whose other chunks sit on the group's other ranks, row for row.  The functions here move data between the
ranks of a group, every group of every 'fsdp' row at once, and nothing between groups:

  shift(x, scfg, j)       rank q sends to rank q + j, no wrap: the ranks with no rank j before them get zeros
  rotate(x, scfg, j)      rank q sends to rank (q + j) % cp
  hop(x, scfg, k)         rank k - 1 sends to rank k, and no other rank sends: every rank but k gets zeros
  exchange(x, scfg, s, c) rank r gets block r of axis s from every rank of its group, in rank order along axis c
                          (an all-to-all within the group); unexchange(y, scfg, s, c) is its inverse
  exchange_heads(ts, scfg) the exchange of several [b, L, H_i, D] tensors at once, packed per rank (Ulysses'):
                          rank r gets heads [r H_i / cp, (r + 1) H_i / cp) of each over the group's whole sequences
  gather_kv(kv, scfg)     the blocks of the ranks before this one, by cp - 1 shifts, with this rank's last (the slot
                          layout of DeepSeek-V3's ds_ep.cp_kv_context), the keys' segment ids and the queries' offset

They are pure functions of this device's block, called inside a shard_map over a mesh with an 'expert' axis of
scfg.ep devices in which that axis is Manual -- a stage program's (ds_ep.ChunkPrograms: every axis Manual, in either
shard mode) or a test's.  They read scfg.cp, scfg.ep and scfg.cp_collectives, and import nothing of ds_ep.  At cp 1
they trace nothing: shift(x, scfg, 0), rotate, exchange and unexchange return x itself, exchange_heads its tensors,
gather_kv x with no segment ids of its own and offset 0.

Every call names its profiler scope (`name`; a batch-split half's tag, mb0 / mb1, beneath it as `tag`), entered as
ds_ep's EP collectives enter theirs, so that a trace tells a group's collectives from the others over 'expert'.

scfg.cp_collectives picks how they run (`resolve`):
  'ppermute'  collective-permutes over 'expert' (lax.ppermute): one pair list, in 'expert' positions, serves every
              group of every 'fsdp' row; an exchange is cp - 1 of them, each moving a 1 / cp block
  'xla'       lax.all_to_all (exchange) and lax.all_gather (shift and rotate gather the group's blocks and take the
              one they want) over 'expert', with a replica group a CP group (axis_index_groups) where cp < ep and none
              where cp == ep.  jax 0.12.0.1's shard_map takes the groups, forward and transpose (cp_test.CPGroup
              checks both against 'ppermute', bit for bit, with cp < ep and cp == ep)
  'auto'      'ppermute', the faster of the two in the stage programs as measured on TPU7x at Qwen3.8's widths under
              --cp 4 --batch-split: 'xla' 1.4-1.6% longer steps under Ulysses attention, 0.4% under kv_gather
hop is a collective-permute under each of them: one pair a group, where an all-gather would move the whole group's.
exchange_heads is one exchange, gather_kv cp - 1 shifts, under either.
"""

from __future__ import annotations

import contextlib

import jax
import jax.numpy as jnp
from jax import lax

EP_AXIS = "expert"
CP_COLLECTIVES = ("auto", "ppermute", "xla")


def resolve(cp_collectives: str) -> str:
  """The implementation a StageConfig.cp_collectives value runs: 'auto' is 'ppermute' (a function of the flag alone,
  so every process, and an ahead-of-time compile, resolves it alike)."""
  if cp_collectives not in CP_COLLECTIVES:
    raise ValueError(f"cp_collectives must be one of {CP_COLLECTIVES}, got {cp_collectives!r}")
  return "ppermute" if cp_collectives == "auto" else cp_collectives


def rank(scfg):
  """This device's rank in its CP group, which is also the chunk of their sequences its rows hold: its index on the
  'expert' axis mod cp; the Python 0 at cp 1, so that nothing is traced there."""
  return lax.axis_index(EP_AXIS) % scfg.cp if scfg.cp > 1 else 0


def groups(cp: int, ep: int):
  """The CP groups of an 'expert' ring of ep devices, in 'expert' positions: [[0 .. cp - 1], [cp .. 2 cp - 1], ...]
  -- a collective's axis_index_groups (each 'fsdp' row's ring is grouped alike)."""
  return [list(range(g * cp, (g + 1) * cp)) for g in range(ep // cp)]


def shift_pairs(cp: int, ep: int, j: int):
  """lax.ppermute's (source, destination) pairs of `shift` by j: rank q -> q + j in every group, the pairs that stay
  inside the group (none wrap)."""
  return [(g * cp + q, g * cp + q + j) for g in range(ep // cp) for q in range(cp) if 0 <= q + j < cp]


def rotate_pairs(cp: int, ep: int, j: int):
  """lax.ppermute's (source, destination) pairs of `rotate` by j: rank q -> (q + j) % cp in every group."""
  return [(g * cp + q, g * cp + (q + j) % cp) for g in range(ep // cp) for q in range(cp)]


def hop_pairs(cp: int, ep: int, k: int):
  """lax.ppermute's (source, destination) pairs of `hop` k: rank k - 1 -> rank k in every group, one pair a group."""
  return [(g * cp + k - 1, g * cp + k) for g in range(ep // cp)]


def _replica_groups(scfg):
  return None if scfg.cp == scfg.ep else groups(scfg.cp, scfg.ep)


@contextlib.contextmanager
def _scope(scfg, name, tag):
  """Checks that the 'expert' axis in scope has scfg.ep devices -- every pair list and replica group is drawn for
  that ring -- and enters `name`, then `tag` beneath it."""
  if not name or not isinstance(name, str):
    raise ValueError(f"a CP group's collective names its profiler scope: name must be a non-empty str, got {name!r}")
  size = lax.axis_size(EP_AXIS)
  if size != scfg.ep:
    raise ValueError(
        f"the 'expert' axis in scope has {size} devices, the stage config ep={scfg.ep}: the CP groups (cp={scfg.cp}) "
        "are drawn for a ring of ep devices"
    )
  with jax.named_scope(name), jax.named_scope(tag) if tag else contextlib.nullcontext():
    yield


def _gathered(x, scfg):
  """The group's blocks of x, [cp, *x.shape] in rank order (lax.all_gather, a replica group a CP group)."""
  return lax.all_gather(x, EP_AXIS, axis_index_groups=_replica_groups(scfg))


def shift(x, scfg, j: int, *, name: str, tag: str | None = None):
  """Rank q's x to rank q + j of its group, no wrap: a rank with no rank j before it in the group (r < j; for a
  negative j, r >= cp + j) gets zeros.  |j| >= cp: zeros everywhere (every rank's source is outside the group), at cp
  1 too; j = 0: x itself.  Under 'ppermute' one collective-permute (lax.ppermute leaves its non-destinations zero);
  under 'xla' the group's blocks gathered and rank r - j's taken, zeros where there is none."""
  if j == 0:
    return x
  cp = scfg.cp
  if abs(j) >= cp:
    return jnp.zeros_like(x)
  with _scope(scfg, name, tag):
    if resolve(scfg.cp_collectives) == "ppermute":
      return lax.ppermute(x, EP_AXIS, shift_pairs(cp, scfg.ep, j))
    r = rank(scfg)
    got = lax.dynamic_index_in_dim(_gathered(x, scfg), (r - j) % cp, 0, keepdims=False)
    return jnp.where(r >= j if j > 0 else r < cp + j, got, jnp.zeros_like(got))


def rotate(x, scfg, j: int, *, name: str, tag: str | None = None):
  """Rank q's x to rank (q + j) % cp of its group.  j a multiple of cp (and cp 1): x itself.  Under 'ppermute' one
  collective-permute; under 'xla' the group's blocks gathered and rank (r - j) % cp's taken."""
  cp = scfg.cp
  if cp == 1 or j % cp == 0:
    return x
  with _scope(scfg, name, tag):
    if resolve(scfg.cp_collectives) == "ppermute":
      return lax.ppermute(x, EP_AXIS, rotate_pairs(cp, scfg.ep, j % cp))
    return lax.dynamic_index_in_dim(_gathered(x, scfg), (rank(scfg) - j) % cp, 0, keepdims=False)


def hop(x, scfg, k: int, *, name: str, tag: str | None = None):
  """Rank k - 1's x to rank k of its group, 1 <= k < cp, and nothing else: every rank but k gets zeros.  The Gated
  DeltaNet's state chain takes one hop a rank (qwen35.gdn_cp.chain: the state leaving rank k - 1 enters rank k).  One
  collective-permute, one pair a group, under either cp_collectives."""
  cp = scfg.cp
  if not 1 <= k < cp:
    raise ValueError(f"hop {k}: want 1 <= k < cp={cp}, rank k - 1 to rank k of a CP group")
  with _scope(scfg, name, tag):
    return lax.ppermute(x, EP_AXIS, hop_pairs(cp, scfg.ep, k))


def _axes(x, split_axis, concat_axis):
  s, c = (a % x.ndim for a in (split_axis, concat_axis))
  if s == c:
    raise ValueError(f"exchange: split_axis and concat_axis are one axis ({split_axis}, {concat_axis})")
  return s, c


def exchange(x, scfg, split_axis: int, concat_axis: int, *, name: str, tag: str | None = None):
  """An all-to-all within each CP group: axis `split_axis` of x cut into cp blocks, rank r ends with block r of every
  rank of its group, concatenated in rank order along `concat_axis` -> x's shape with split_axis cp times shorter
  and concat_axis cp times longer.  (E.g. split the heads, concatenate the sequence: [b, L, H, D] -> [b, cp L,
  H / cp, D], rank r holding heads r H / cp ... of the group's whole sequence.)  Under 'ppermute' cp - 1
  collective-permutes, rotation j sending each rank's block for rank r + j; under 'xla' one lax.all_to_all.  Both
  move data only, so their transposes are the inverse exchange (`unexchange`), bit for bit."""
  cp = scfg.cp
  if cp == 1:
    return x
  s, c = _axes(x, split_axis, concat_axis)
  if x.shape[s] % cp:
    raise ValueError(f"exchange: axis {split_axis} of {x.shape} does not cut into cp={cp} blocks")
  with _scope(scfg, name, tag):
    if resolve(scfg.cp_collectives) == "xla":
      return lax.all_to_all(x, EP_AXIS, s, c, axis_index_groups=_replica_groups(scfg), tiled=True)
    r = rank(scfg)
    n, m = x.shape[s] // cp, x.shape[c]
    shape = list(x.shape)
    shape[s], shape[c] = n, m * cp
    out = lax.dynamic_update_slice_in_dim(jnp.zeros(shape, x.dtype), lax.dynamic_slice_in_dim(x, r * n, n, s), r * m, c)
    for j in range(1, cp):
      send = lax.dynamic_slice_in_dim(x, ((r + j) % cp) * n, n, s)  # the block rank r + j takes
      got = lax.ppermute(send, EP_AXIS, rotate_pairs(cp, scfg.ep, j))  # rank r - j's block r
      out = lax.dynamic_update_slice_in_dim(out, got, ((r + cp - j) % cp) * m, c)
    return out


def unexchange(y, scfg, split_axis: int, concat_axis: int, *, name: str, tag: str | None = None):
  """exchange's inverse, given exchange's own axes: unexchange(exchange(x, scfg, s, c), scfg, s, c) is x -- the
  exchange with the two axes swapped."""
  return exchange(y, scfg, concat_axis, split_axis, name=name, tag=tag)


def exchange_heads(tensors, scfg, *, name: str, tag: str | None = None):
  """Ulysses' exchange of several tensors as one: `tensors` [b, L, H_i, D] -- this rank's rows of its group's
  sequences, H_i heads each, one D and one dtype (an attention layer's query, key and value) -- packed rank by rank,
  [b, L, cp, H_0 / cp + H_1 / cp + ..., D] (every tensor's block for rank r side by side), through ONE `exchange`
  (split the heads, concatenate the sequence), and unpacked -> [[b, cp L, H_i / cp, D], ...]: rank r holds heads
  [r H_i / cp, (r + 1) H_i / cp) of each tensor over its group's whole sequences, chunk by chunk in rank order.  So a
  query head and the key / value heads of its group (GQA: query head h reads kv head h // (H_0 / H_1)) land on one
  rank, given every H_i a multiple of cp.  Adapted from MaxText's kernels/attention/ulysses_attention.py
  (ulysses_all_to_all_qkv, on [b, L, H, D] rather than [b, H, L, D]).  The output's inverse is
  `unexchange(o, scfg, 2, 1)`.  At cp 1 the tensors themselves."""
  tensors = list(tensors)
  cp = scfg.cp
  if cp == 1:
    return tensors
  b, L, _, D = tensors[0].shape
  for t in tensors:
    if t.ndim != 4 or t.shape[:2] != (b, L) or t.shape[3] != D or t.dtype != tensors[0].dtype or t.shape[2] % cp:
      raise ValueError(
          f"exchange_heads: want [b, L, H_i, D] tensors of one b, L, D and dtype, every H_i a multiple of cp={cp}; "
          f"got {[(tuple(x.shape), str(x.dtype)) for x in tensors]}"
      )
  ns = [t.shape[2] // cp for t in tensors]
  packed = jnp.concatenate([t.reshape(b, L, cp, n, D) for t, n in zip(tensors, ns)], axis=3)
  got = exchange(packed.reshape(b, L, cp * sum(ns), D), scfg, 2, 1, name=name, tag=tag)
  out, o = [], 0
  for n in ns:
    out.append(lax.slice_in_dim(got, o, o + n, axis=2))
    o += n
  return out


def gather_kv(kv, scfg, *, name: str, tag: str | None = None):
  """A row's keys and values with those of the ranks before it in its group -- the earlier chunks of its sequences --
  in the slot layout of DeepSeek-V3's ds_ep.cp_kv_context: kv [b, L, ...] -> (slots [b, cp L, ...], kv_segment_ids
  [b, cp L] int32, offset).  Slot i < cp - 1 holds rank r - (cp - 1 - i)'s kv (`shift` by cp - 1 - i: cp - 1 shifts,
  the farthest first), zeros where that rank does not exist (i < cp - 1 - r), and the last slot this rank's own: so
  with the queries at offset (cp - 1) L along the slots, one static causal mask holds on every rank -- its own chunk
  causal, every earlier one wholly visible -- and the keys' segment ids, 1 on a slot that holds a chunk and 0 on one
  that holds zeros, take out the rest (against queries of segment 1: the rows are whole sequences' chunks, no packed
  documents).  At cp 1: (kv, None, 0), the row alone."""
  cp = scfg.cp
  if cp == 1:
    return kv, None, 0
  b, L = kv.shape[:2]
  r = rank(scfg)
  slots, segs = [], []
  for i in range(cp - 1):
    j = cp - 1 - i  # slot i: rank r - j's chunk, which rank r - j's shift by j sends (none before rank j)
    slots.append(shift(kv, scfg, j, name=name, tag=tag))
    segs.append(jnp.broadcast_to((r >= j).astype(jnp.int32), (b, L)))
  slots.append(kv)
  segs.append(jnp.ones((b, L), jnp.int32))
  return jnp.concatenate(slots, axis=1), jnp.concatenate(segs, axis=1), (cp - 1) * L
