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

"""Online hot-expert replication planner for the ragged all-to-all MoE path.

Each expert-parallel (EP) device owns L = E / EP "home" experts and R extra
replica slots, so the physical slot space has EP * (L + R) slots. Each step,
after routing, a plan is computed identically on every device from the
all-gathered per-source expert counts using unrolled rounds of vectorized
hottest-to-coldest device matching:

  * the hottest local experts on overloaded devices get at most one replica
    each on light devices, with at most one replica per (home, receiver) pair
    and at most `max_send` replicas sent from any home device;
  * whole source shards' tokens for a replicated expert are rerouted to the
    replica (starting with the receiver's own local shard), so tokens are never
    split inside a source shard and no extra sort is needed.

Each logical expert gets at most one replica per step (`sent[h, loc]`), so a
single expert hotter than roughly 2x a device's mean load cannot be fully
balanced across more than two devices (home + one replica).

Tokens are remapped logical expert -> physical slot before the dispatch sort.
Every (token, k) maps to exactly one physical slot, so it is computed exactly
once with identical weights. Replica weights are moved by `moe_replica_weights`.
"""

from flax import struct
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


@struct.dataclass
class ReplicaPlan:
  """PyTree container for one layer's online hot-expert replication plan.

  Array fields are traced PyTree children; `num_slots` and `num_replicas` are static Python ints.

  Invariants guaranteed by `compute_plan_iter` and relied on by
  `moe_replica_weights.extend_with_replicas`:
    1. At most one replica per `(home, receiver)` device pair.
    2. Distinct valid home devices (`rep_home[r] >= 0`) across each receiver `r`'s `R` slots.
    3. Valid send entries for home `h` are compacted at the front of `send_slots[h, :k]`
       (`k = sum(send_peer_index[h] >= 0) <= max_send`), ordered by ascending receiver ID so
       `send_peer_index[h, valid_receivers] == [0, ..., k - 1]` and `0 <= send_slots[h, :k] < L`.
  """

  route_table: jax.Array  # [EP, E] int32: (source shard, logical expert) -> physical slot
  rep_home: jax.Array  # [EP, R] int32: home device of each replica slot, -1 if empty
  rep_slot: jax.Array  # [EP, R] int32: home-local slot of each replica, 0 if empty
  send_slots: jax.Array  # [EP, C] int32: local slots each device sends (ordered by receiver)
  send_peer_index: jax.Array  # [EP, EP] int32: index into sender's send buffer for receiver, -1 if none
  num_slots: int = struct.field(pytree_node=False)  # L + R (static python int)
  num_replicas: int = struct.field(pytree_node=False)  # R (static python int)


def identity_route_table(num_ep, num_experts, num_replicas):
  """Returns `[EP, E]` route table mapping every `(src, expert)` to its home slot."""
  local = num_experts // num_ep
  e = jnp.arange(num_experts, dtype=jnp.int32)
  phys = (e // local) * (local + num_replicas) + e % local
  return jnp.broadcast_to(phys[None, :], (num_ep, num_experts))


def _pallas_vmem_lut(row, flat_logical, num_experts):
  """Looks up `[tk]` expert IDs in a `[E]` table resident in TPU VMEM via 128-lane vector gather."""
  tk = flat_logical.shape[0]
  if tk == 0:
    return jnp.empty((0,), dtype=jnp.int32)
  k_chunks = (num_experts + 127) // 128
  e_pad = k_chunks * 128
  row_p = jnp.pad(row, (0, e_pad - row.shape[0])) if row.shape[0] < e_pad else row
  # Repeat each 128-lane chunk across 8 sublanes so VMEM loads match native (8, 128) TPU tiles.
  tbl_tiled = jnp.repeat(row_p.reshape(k_chunks, 1, 128), 8, axis=1).reshape(k_chunks * 8, 128)
  block_rows = min(64, max(8, ((tk + 1023) // 1024) * 8))
  block_tk = block_rows * 128
  pad_tk = (-tk) % block_tk
  fl_p = jnp.pad(flat_logical, (0, pad_tk)) if pad_tk else flat_logical
  fl_2d = fl_p.reshape(-1, 128)
  n_blocks = fl_2d.shape[0] // block_rows

  def kernel(tbl_ref, idx_ref, out_ref):
    idx = idx_ref[...]
    lane = idx & 127
    chunk = idx >> 7
    tbl_all = tbl_ref[...]
    acc = None
    for k in range(k_chunks):
      row_k = tbl_all[8 * k : 8 * (k + 1), :]
      row_b = jnp.tile(row_k, (block_rows // 8, 1)) if block_rows > 8 else row_k
      vals = jnp.take_along_axis(row_b, lane, axis=-1, mode="promise_in_bounds", wrap_negative_indices=False)
      acc = vals if k == 0 else jnp.where(chunk == k, vals, acc)
    out_ref[...] = acc

  fl_mat = getattr(jax.typeof(fl_2d), "manual_axis_type", None)
  tbl_mat = getattr(jax.typeof(tbl_tiled), "manual_axis_type", None)
  if fl_mat is not None or tbl_mat is not None:
    varying = (fl_mat.varying if fl_mat is not None else frozenset()) | (
        tbl_mat.varying if tbl_mat is not None else frozenset()
    )
    out_mat = jax.sharding.ManualAxisType(varying=varying)
  else:
    out_mat = None

  out_2d = pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct(fl_2d.shape, jnp.int32, manual_axis_type=out_mat),
      grid=(n_blocks,),
      in_specs=[
          pl.BlockSpec((k_chunks * 8, 128), lambda _: (0, 0)),
          pl.BlockSpec((block_rows, 128), lambda i: (i, 0)),
      ],
      out_specs=pl.BlockSpec((block_rows, 128), lambda i: (i, 0)),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
  )(tbl_tiled, fl_2d)
  return out_2d.reshape(-1)[:tk]


def map_logical_to_physical(plan, expert_shard_id, flat_logical, num_experts, valid_mask=None):
  """Maps `[T*k]` logical experts to physical slots via TPU VMEM LUT (or direct lookup off-TPU)."""
  num_ep = plan.route_table.shape[0]
  local = num_experts // num_ep
  if plan.num_replicas == 0 or num_ep == 1:
    return ((flat_logical // local) * plan.num_slots + (flat_logical % local)).astype(jnp.int32)
  row = plan.route_table[expert_shard_id]
  # Clamp/mask indices before VMEM gather so padded/masked slots stay in-bounds under promise_in_bounds.
  safe_logical = jnp.clip(flat_logical, 0, num_experts - 1).astype(jnp.int32)
  if valid_mask is not None:
    safe_logical = jnp.where(valid_mask, safe_logical, 0)
  phys = jax.lax.platform_dependent(
      row,
      safe_logical,
      tpu=lambda r, idx: _pallas_vmem_lut(r, idx, num_experts),
      default=lambda r, idx: r[idx],
  )
  if valid_mask is not None:
    home_phys = ((flat_logical // local) * plan.num_slots + (flat_logical % local)).astype(jnp.int32)
    phys = jnp.where(valid_mask, phys, home_phys)
  return phys


def _finalize_plan(rep_e, rep_mask, num_ep, num_experts, r_slots, max_send):
  """Builds the physical route table and per-device send metadata from `(rep_e, rep_mask)`."""
  local = num_experts // num_ep
  route = identity_route_table(num_ep, num_experts, r_slots)
  rr, ss = jnp.meshgrid(jnp.arange(num_ep), jnp.arange(r_slots), indexing="ij")
  phys_rep = (rr * (local + r_slots) + local + ss).astype(jnp.int32)
  valid = rep_e >= 0
  e_safe = jnp.where(valid, rep_e, 0)
  for_src = rep_mask & valid[:, :, None]
  src_idx = jnp.broadcast_to(jnp.arange(num_ep)[None, None, :], for_src.shape)
  e_idx = jnp.broadcast_to(e_safe[:, :, None], for_src.shape)
  vals = jnp.broadcast_to(phys_rep[:, :, None], for_src.shape)
  # Use `.max` rather than `.set` so empty replica slots (`valid=False`, `e_safe=0`) cannot clobber expert 0.
  reroute_mask = jnp.zeros((num_ep, num_experts), bool).at[src_idx, e_idx].max(for_src)
  reroute_phys = jnp.zeros((num_ep, num_experts), jnp.int32).at[src_idx, e_idx].max(jnp.where(for_src, vals, 0))
  route = jnp.where(reroute_mask, reroute_phys, route)
  rep_home = jnp.where(valid, e_safe // local, -1).astype(jnp.int32)
  rep_slot = jnp.where(valid, e_safe % local, 0).astype(jnp.int32)
  # Send side: for each home h, the replicas it serves, ordered by receiver.
  # send_peer_index[h, r] = position of r's row in h's send buffer.
  sends = jnp.zeros((num_ep, num_ep), bool)
  slot_of = jnp.zeros((num_ep, num_ep), jnp.int32)
  hh = jnp.where(valid, rep_home, 0)
  sends = sends.at[hh, rr].max(valid)
  slot_of = slot_of.at[hh, rr].max(jnp.where(valid, rep_slot, 0))
  pos = jnp.cumsum(sends.astype(jnp.int32), axis=1) - 1
  send_peer_index = jnp.where(sends, pos, -1).astype(jnp.int32)
  send_slots = jnp.zeros((num_ep, max_send), jnp.int32)
  hidx = jnp.broadcast_to(jnp.arange(num_ep)[:, None], (num_ep, num_ep))
  send_slots = send_slots.at[hidx, jnp.clip(pos, 0, max_send - 1)].max(jnp.where(sends, slot_of, 0))
  return ReplicaPlan(route, rep_home, rep_slot, send_slots, send_peer_index, local + r_slots, r_slots)


def compute_plan_iter(counts_src, num_ep, num_replicas, max_send, enabled=True, rounds=None, shift=True):
  """Loop-free replication plan: unrolled rounds of hottest-to-coldest device matching.

  Each round re-ranks devices by their current (post-replication) load and pairs the i-th hottest with
  the ((i + j) mod H)-th coldest (H = EP // 2, j = round). The home sends its hottest not-yet-replicated
  local expert; whole source shards (receiver's own shard first, then cyclic EP order, never the home's
  own shard) move up to half the load gap. A pair is skipped if it was already used, the receiver has no
  free slot, or the home already sent `max_send` replicas. Every op is vectorized over the H pairs of a round.
  """
  _, num_experts = counts_src.shape
  if num_ep < 2 or num_experts % num_ep != 0:
    raise ValueError(f"Expected num_ep >= 2 dividing num_experts ({num_experts}), got num_ep={num_ep}.")
  if num_replicas < 1 or max_send < 1:
    raise ValueError(f"Expected num_replicas >= 1 and max_send >= 1; got {num_replicas=}, {max_send=}.")
  local = num_experts // num_ep
  r_slots = num_replicas
  half = num_ep // 2
  rounds = 2 * r_slots if rounds is None else rounds
  counts_src = counts_src.astype(jnp.float32)
  c = jnp.sum(counts_src, axis=0)
  c_loc = c.reshape(num_ep, local)
  dev_load = jnp.sum(c_loc, axis=1)
  src_ids = jnp.arange(num_ep, dtype=jnp.int32)
  pair_ids = jnp.arange(half, dtype=jnp.int32)
  rep_e = jnp.full((num_ep, r_slots), -1, jnp.int32)
  rep_mask = jnp.zeros((num_ep, r_slots, num_ep), bool)
  free = jnp.full((num_ep,), r_slots, jnp.int32)
  send_cnt = jnp.zeros((num_ep,), jnp.int32)
  pair_used = jnp.zeros((num_ep, num_ep), bool)
  sent = jnp.zeros((num_ep, local), bool)
  for j in range(rounds):
    by_load = jnp.argsort(-dev_load).astype(jnp.int32)
    h = by_load[:half]
    cold = by_load[::-1][:half]
    r = cold[(pair_ids + (j if shift else 0)) % half]
    loc = jnp.argmax(jnp.where(sent[h], -jnp.inf, c_loc[h]), axis=1).astype(jnp.int32)
    e = h * local + loc
    target = (dev_load[h] - dev_load[r]) / 2.0
    is_home = src_ids[None, :] == h[:, None]
    key = jnp.where(is_home, num_ep, (src_ids[None, :] - r[:, None]) % num_ep)
    contrib = counts_src[:, e].T  # [H, EP(src)]
    before = key[:, None, :] <= key[:, :, None]
    cum = jnp.sum(jnp.where(before, contrib[:, None, :], 0.0), axis=2)
    take = (cum <= target[:, None]) & ~is_home
    moved = jnp.sum(jnp.where(take, contrib, 0.0), axis=1)
    ok = (moved > 0) & enabled & (free[r] > 0) & (send_cnt[h] < max_send) & ~pair_used[h, r] & ~sent[h, loc]
    take = take & ok[:, None]
    moved = jnp.where(ok, moved, 0.0)
    slot = jnp.clip(r_slots - free[r], 0, r_slots - 1)
    dev_load = dev_load.at[h].add(-moved).at[r].add(moved)
    rep_e = rep_e.at[r, slot].set(jnp.where(ok, e, rep_e[r, slot]))
    rep_mask = rep_mask.at[r, slot].set(jnp.where(ok[:, None], take, rep_mask[r, slot]))
    free = free.at[r].add(-ok.astype(jnp.int32))
    send_cnt = send_cnt.at[h].add(ok.astype(jnp.int32))
    # Conservative starvation guard (safe heuristic): if every positive non-home source shard
    # of (h, loc) exceeds half the current global max-to-min device load gap (or (h, loc) has
    # zero non-home tokens), no receiver can accept even a single shard in this or any later
    # round (since max(dev_load) is non-increasing and min(dev_load) is non-decreasing across
    # rounds). Mark such experts skipped so h can replicate cooler splittable experts, without
    # wrongly skipping experts that only failed due to a warm partner, full receiver, or key-prefix order.
    max_possible_gap = (jnp.max(dev_load) - jnp.min(dev_load)) / 2.0
    unmovable = enabled & jnp.all((contrib <= 0) | is_home | (contrib > max_possible_gap), axis=1)
    pair_used = pair_used.at[h, r].set(pair_used[h, r] | ok)
    sent = sent.at[h, loc].set(sent[h, loc] | ok | unmovable)
  return _finalize_plan(rep_e, rep_mask, num_ep, num_experts, r_slots, max_send)
