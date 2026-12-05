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

"""CPU tests for the online hot-expert replication planner."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.layers import moe_replica_planner as mrp

NUM_EP = 8
NUM_EXPERTS = 64
LOCAL = NUM_EXPERTS // NUM_EP
NUM_REPLICAS = 2
MAX_SEND = 2


def _greedy_reference_plan(counts_src, num_ep, num_replicas, max_send):
  """Reference serial greedy planner over top-`EP*R` hot experts used as a quality oracle."""
  _, num_experts = counts_src.shape
  local = num_experts // num_ep
  counts_src = counts_src.astype(jnp.float32)
  c = jnp.sum(counts_src, axis=0)
  dev_load = jnp.sum(c.reshape(num_ep, local), axis=1)
  num_cand = min(num_ep * num_replicas, num_experts)
  _, cand = jax.lax.top_k(c, num_cand)
  cand = cand.astype(jnp.int32)
  src_ids = jnp.arange(num_ep, dtype=jnp.int32)

  def body(i, state):
    dev_load, free, send_cnt, pair_used, rep_e, rep_mask = state
    e = cand[i]
    h = e // local
    blocked = (free <= 0) | (src_ids == h) | pair_used[h]
    r = jnp.argmin(jnp.where(blocked, jnp.inf, dev_load)).astype(jnp.int32)
    ok = (~blocked[r]) & (send_cnt[h] < max_send)
    target = (dev_load[h] - dev_load[r]) / 2.0
    key = jnp.where(src_ids == h, num_ep, (src_ids - r) % num_ep)
    order = jnp.argsort(key)
    contrib = counts_src[order, e]
    cum = jnp.cumsum(contrib)
    take_sorted = (cum <= target) & (jnp.arange(num_ep) < num_ep - 1)
    moved = jnp.sum(jnp.where(take_sorted, contrib, 0.0))
    ok = ok & (moved > 0)
    take = jnp.zeros((num_ep,), bool).at[order].set(take_sorted) & ok
    slot = jnp.minimum((num_replicas - free[r]).astype(jnp.int32), num_replicas - 1)
    dev_load = dev_load.at[h].add(jnp.where(ok, -moved, 0.0)).at[r].add(jnp.where(ok, moved, 0.0))
    free = free.at[r].add(jnp.where(ok, -1, 0))
    send_cnt = send_cnt.at[h].add(jnp.where(ok, 1, 0))
    pair_used = pair_used.at[h, r].set(pair_used[h, r] | ok)
    rep_e = rep_e.at[r, slot].set(jnp.where(ok, e, rep_e[r, slot]))
    rep_mask = rep_mask.at[r, slot].set(jnp.where(ok, take, rep_mask[r, slot]))
    return dev_load, free, send_cnt, pair_used, rep_e, rep_mask

  init = (
      dev_load,
      jnp.full((num_ep,), num_replicas, jnp.int32),
      jnp.zeros((num_ep,), jnp.int32),
      jnp.zeros((num_ep, num_ep), bool),
      jnp.full((num_ep, num_replicas), -1, jnp.int32),
      jnp.zeros((num_ep, num_replicas, num_ep), bool),
  )
  _, _, _, _, rep_e, rep_mask = jax.lax.fori_loop(0, num_cand, body, init)
  return mrp._finalize_plan(rep_e, rep_mask, num_ep, num_experts, num_replicas, max_send)  # pylint: disable=protected-access


def _skewed_counts(seed=0):
  """[EP(src), E] token counts with hot experts concentrated on two devices."""
  rng = np.random.default_rng(seed)
  counts = rng.integers(10, 20, size=(NUM_EP, NUM_EXPERTS)).astype(np.int32)
  counts[:, 0:3] += 400
  counts[:, LOCAL : LOCAL + 2] += 250
  return jnp.asarray(counts)


def _device_loads(counts, route_table, num_slots):
  """Per-device token load when each (source, logical expert) is sent to route_table[source, expert]."""
  dev = np.asarray(route_table) // num_slots
  loads = np.zeros(counts.shape[0])
  np.add.at(loads, dev.ravel(), np.asarray(counts).ravel())
  return loads


class ReplicaPlannerTest(parameterized.TestCase):

  def test_identity_route_table(self):
    table = np.asarray(mrp.identity_route_table(NUM_EP, NUM_EXPERTS, NUM_REPLICAS))
    self.assertEqual(table.shape, (NUM_EP, NUM_EXPERTS))
    e = np.arange(NUM_EXPERTS)
    expected = (e // LOCAL) * (LOCAL + NUM_REPLICAS) + e % LOCAL
    for src in range(NUM_EP):
      np.testing.assert_array_equal(table[src], expected)
    self.assertTrue(np.all(table % (LOCAL + NUM_REPLICAS) < LOCAL))

  def test_plan_is_valid(self):
    counts = _skewed_counts()
    plan = mrp.compute_plan_iter(counts, NUM_EP, NUM_REPLICAS, MAX_SEND)
    num_slots = LOCAL + NUM_REPLICAS
    self.assertEqual(plan.num_slots, num_slots)
    self.assertEqual(plan.num_replicas, NUM_REPLICAS)
    route = np.asarray(plan.route_table)
    rep_home = np.asarray(plan.rep_home)
    rep_slot = np.asarray(plan.rep_slot)
    self.assertEqual(route.shape, (NUM_EP, NUM_EXPERTS))
    self.assertEqual(rep_home.shape, (NUM_EP, NUM_REPLICAS))
    for src in range(NUM_EP):
      for e in range(NUM_EXPERTS):
        phys = int(route[src, e])
        dev, slot = divmod(phys, num_slots)
        if slot < LOCAL:
          self.assertEqual(phys, (e // LOCAL) * num_slots + e % LOCAL)
        else:
          r = slot - LOCAL
          self.assertEqual(int(rep_home[dev, r]), e // LOCAL)
          self.assertEqual(int(rep_slot[dev, r]), e % LOCAL)
          self.assertNotEqual(dev, e // LOCAL)
          self.assertNotEqual(src, e // LOCAL)
    valid = rep_home >= 0
    sends = np.bincount(rep_home[valid], minlength=NUM_EP)
    self.assertTrue(np.all(sends <= MAX_SEND))
    self.assertGreater(valid.sum(), 0)
    # Verify send_peer_index and send_slots agree with (rep_home, rep_slot).
    spi = np.asarray(plan.send_peer_index)
    send_slots = np.asarray(plan.send_slots)
    for r in range(NUM_EP):
      for s in range(NUM_REPLICAS):
        h = int(rep_home[r, s])
        if h >= 0:
          pos = int(spi[h, r])
          self.assertGreaterEqual(pos, 0)
          self.assertLess(pos, MAX_SEND)
          self.assertEqual(int(send_slots[h, pos]), int(rep_slot[r, s]))

  @parameterized.parameters(0, 1, 2, 3)
  def test_plan_reduces_max_load_vs_greedy_oracle(self, seed):
    counts = _skewed_counts(seed=seed)
    num_slots = LOCAL + NUM_REPLICAS
    identity = mrp.identity_route_table(NUM_EP, NUM_EXPERTS, NUM_REPLICAS)
    before = _device_loads(counts, identity, num_slots)
    rounds_plan = mrp.compute_plan_iter(counts, NUM_EP, NUM_REPLICAS, MAX_SEND)
    greedy_plan = _greedy_reference_plan(counts, NUM_EP, NUM_REPLICAS, MAX_SEND)
    after_rounds = _device_loads(counts, rounds_plan.route_table, num_slots)
    after_greedy = _device_loads(counts, greedy_plan.route_table, num_slots)
    self.assertEqual(after_rounds.sum(), before.sum())
    self.assertLess(after_rounds.max(), 0.75 * before.max())
    # Rounds matches or beats greedy within 5% across skewed profiles.
    self.assertLessEqual(after_rounds.max(), 1.05 * after_greedy.max())

  def test_disabled_plan_is_identity(self):
    counts = _skewed_counts()
    plan = mrp.compute_plan_iter(counts, NUM_EP, NUM_REPLICAS, MAX_SEND, enabled=False)
    np.testing.assert_array_equal(
        np.asarray(plan.route_table), np.asarray(mrp.identity_route_table(NUM_EP, NUM_EXPERTS, NUM_REPLICAS))
    )
    self.assertTrue(np.all(np.asarray(plan.rep_home) == -1))
    self.assertTrue(np.all(np.asarray(plan.send_peer_index) == -1))

  def test_expert_zero_not_clobbered_by_empty_slots(self):
    """Regression test: when expert 0 is replicated and later replica slots stay empty (-1), route[:, 0] stays valid."""
    counts = jnp.ones((NUM_EP, NUM_EXPERTS), dtype=jnp.int32).at[:, 0].set(1000)
    plan = mrp.compute_plan_iter(counts, NUM_EP, NUM_REPLICAS, MAX_SEND)
    route_e0 = np.asarray(plan.route_table)[:, 0]
    # Home shard 0 keeps its own shard of expert 0; at least one non-home shard is rerouted off device 0.
    self.assertEqual(int(route_e0[0]), 0)
    self.assertTrue(np.any(route_e0[1:] >= LOCAL + NUM_REPLICAS))
    loads_before = _device_loads(
        counts, mrp.identity_route_table(NUM_EP, NUM_EXPERTS, NUM_REPLICAS), LOCAL + NUM_REPLICAS
    )
    loads_after = _device_loads(counts, plan.route_table, plan.num_slots)
    self.assertEqual(loads_after.sum(), loads_before.sum())
    self.assertLess(loads_after[0], 0.65 * loads_before[0])

  def test_receiver_own_source_shard_preferred_first(self):
    """When a hot expert is replicated to receiver r, r's own local shard (0 hops) reroutes first."""
    # Device 0 load = 600 (8 * 75 on expert 0); devices 1..6 load = 480; device 7 load = 400 (coldest).
    # Half-gap target = (600 - 400) / 2 = 100, which fits exactly one 75-token source shard -> must pick src == 7.
    counts = np.zeros((NUM_EP, NUM_EXPERTS), dtype=np.int32)
    counts[:, 0] = 75
    counts[:, LOCAL] = 60
    counts[:, 2 * LOCAL] = 60
    counts[:, 3 * LOCAL] = 60
    counts[:, 4 * LOCAL] = 60
    counts[:, 5 * LOCAL] = 60
    counts[:, 6 * LOCAL] = 60
    counts[:, 7 * LOCAL] = 50
    plan = mrp.compute_plan_iter(jnp.asarray(counts), NUM_EP, 1, 1, rounds=1, shift=False)
    route_e0 = np.asarray(plan.route_table)[:, 0]
    expected_rep_slot = 7 * (LOCAL + 1) + LOCAL
    self.assertEqual(int(route_e0[7]), expected_rep_slot)
    np.testing.assert_array_equal(route_e0[:7], np.zeros(7, dtype=np.int32))

  def test_more_replica_slots_than_experts_supported(self):
    counts = jnp.asarray([[500, 10, 10, 10], [500, 10, 10, 10], [500, 10, 10, 10], [500, 10, 10, 10]], jnp.int32)
    plan = mrp.compute_plan_iter(counts, num_ep=4, num_replicas=3, max_send=2)
    self.assertEqual(plan.num_slots, 1 + 3)
    loads = _device_loads(counts, plan.route_table, plan.num_slots)
    self.assertEqual(loads.sum(), float(counts.sum()))
    self.assertLess(loads.max(), 2000.0)

  def test_invalid_arguments_raise(self):
    counts = _skewed_counts()
    with self.assertRaisesRegex(ValueError, "num_ep >= 2"):
      mrp.compute_plan_iter(counts[:1], 1, NUM_REPLICAS, MAX_SEND)
    with self.assertRaisesRegex(ValueError, "dividing num_experts"):
      mrp.compute_plan_iter(counts[:, :63], NUM_EP, NUM_REPLICAS, MAX_SEND)
    with self.assertRaisesRegex(ValueError, "num_replicas >= 1"):
      mrp.compute_plan_iter(counts, NUM_EP, 0, MAX_SEND)
    with self.assertRaisesRegex(ValueError, "max_send >= 1"):
      mrp.compute_plan_iter(counts, NUM_EP, NUM_REPLICAS, 0)

  def test_plan_satisfies_weight_move_invariants(self):
    cases = [
        (_skewed_counts(seed=0), NUM_EP, NUM_REPLICAS, MAX_SEND),
        (_skewed_counts(seed=3), NUM_EP, NUM_REPLICAS, 2),
        (
            jnp.asarray([[500, 10, 10, 10], [500, 10, 10, 10], [500, 10, 10, 10], [500, 10, 10, 10]], jnp.int32),
            4,
            3,
            2,
        ),
    ]
    for counts, ep, r_slots, max_send in cases:
      local = counts.shape[1] // ep
      plan = mrp.compute_plan_iter(counts, ep, r_slots, max_send)
      rep_home = np.asarray(plan.rep_home)
      rep_slot = np.asarray(plan.rep_slot)
      send_slots = np.asarray(plan.send_slots)
      spi = np.asarray(plan.send_peer_index)
      pairs = set()
      for r in range(ep):
        valid_homes = [int(h) for h in rep_home[r] if h >= 0]
        # Invariant 2: distinct valid home devices per receiver's R slots.
        self.assertEqual(len(valid_homes), len(set(valid_homes)))
        for s, h in enumerate(rep_home[r]):
          if h >= 0:
            # Invariant 1: at most one replica per (home, receiver) pair.
            self.assertNotIn((int(h), r), pairs)
            pairs.add((int(h), r))
            idx = int(spi[int(h), r])
            self.assertTrue(0 <= idx < max_send)
            self.assertEqual(int(send_slots[int(h), idx]), int(rep_slot[r, s]))
      for h in range(ep):
        valid_rcvs = [r for r in range(ep) if spi[h, r] >= 0]
        k = len(valid_rcvs)
        self.assertLessEqual(k, max_send)
        # Invariant 3: valid sends compacted at front [0..k-1] in ascending receiver order, within [0, local).
        self.assertEqual([int(spi[h, r]) for r in valid_rcvs], list(range(k)))
        if k > 0:
          self.assertTrue(np.all((send_slots[h, :k] >= 0) & (send_slots[h, :k] < local)))
        self.assertTrue(np.all(send_slots[h, k:] == 0))

  def test_replica_plan_pytree_jit_and_cond(self):
    """ReplicaPlan flattens/unflattens as a PyTree and crosses jax.jit and jax.lax.cond cleanly."""
    counts = _skewed_counts(seed=5)
    eager = mrp.compute_plan_iter(counts, NUM_EP, NUM_REPLICAS, MAX_SEND)
    leaves, treedef = jax.tree_util.tree_flatten(eager)
    self.assertLen(leaves, 5)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    self.assertEqual(restored.num_slots, eager.num_slots)
    self.assertEqual(restored.num_replicas, eager.num_replicas)
    for a, b in zip(leaves, jax.tree_util.tree_leaves(restored)):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    @jax.jit
    def plan_under_cond(c, take_active):
      return jax.lax.cond(
          take_active,
          lambda x: mrp.compute_plan_iter(x, NUM_EP, NUM_REPLICAS, MAX_SEND, enabled=True),
          lambda x: mrp.compute_plan_iter(x, NUM_EP, NUM_REPLICAS, MAX_SEND, enabled=False),
          c,
      )

    active_plan = plan_under_cond(counts, jnp.asarray(True))
    disabled_plan = plan_under_cond(counts, jnp.asarray(False))
    np.testing.assert_array_equal(np.asarray(active_plan.route_table), np.asarray(eager.route_table))
    np.testing.assert_array_equal(
        np.asarray(disabled_plan.route_table),
        np.asarray(mrp.identity_route_table(NUM_EP, NUM_EXPERTS, NUM_REPLICAS)),
    )

  def test_unmovable_hottest_expert_does_not_starve_second_hottest(self):
    """An unsplittable hottest expert on device 0 does not block device 0's next-hottest splittable expert."""
    # Case 1: local expert 0 has all tokens on home shard 0 (is_home), while local expert 1 has remote shards.
    counts_home = np.zeros((NUM_EP, NUM_EXPERTS), dtype=np.int32)
    counts_home[0, 0] = 800
    counts_home[1:, 1] = 85  # 7 * 85 = 595 remote tokens on expert 1 (also owned by device 0)
    plan_home = mrp.compute_plan_iter(jnp.asarray(counts_home), NUM_EP, NUM_REPLICAS, MAX_SEND)
    self.assertTrue(np.any(np.asarray(plan_home.route_table)[1:, 1] != 1))
    loads_before = _device_loads(
        counts_home, mrp.identity_route_table(NUM_EP, NUM_EXPERTS, NUM_REPLICAS), LOCAL + NUM_REPLICAS
    )
    loads_after = _device_loads(counts_home, plan_home.route_table, plan_home.num_slots)
    self.assertEqual(loads_after.sum(), loads_before.sum())
    self.assertLess(loads_after[0], loads_before[0] - 200.0)

    # Case 2: local expert 0 has 1 giant remote shard > half the global max-to-min gap, while expert 1 is splittable.
    counts_big = np.zeros((NUM_EP, NUM_EXPERTS), dtype=np.int32)
    counts_big[1, 0] = 900
    counts_big[1:, 1] = 70  # 7 * 70 = 490 -> dev 0 load = 1390, max_possible_gap = 695 < 900
    plan_big = mrp.compute_plan_iter(jnp.asarray(counts_big), NUM_EP, NUM_REPLICAS, MAX_SEND)
    self.assertTrue(np.any(np.asarray(plan_big.route_table)[1:, 1] != 1))
    loads_big_after = _device_loads(counts_big, plan_big.route_table, plan_big.num_slots)
    self.assertLess(loads_big_after[0], 1390.0 - 200.0)

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("ep4_e32_r1_tk17_masked", 4, 32, 1, 1, 17, True),
      ("ep8_e64_r2_tk1000_masked", 8, 64, 2, 2, 1000, True),
      ("ep16_e256_r2_maxsend4", 16, 256, 2, 4, 8192, False),
      ("ep32_e512_r4_tk32768", 32, 512, 4, 4, 32768, False),
  )
  def test_map_logical_to_physical_matches_route_table_bitwise(
      self, num_ep, num_experts, num_replicas, max_send, tk, use_mask
  ):
    """Proves bitwise equality vs `[EP, E]` LUT gather across skewed/masked edge cases."""
    rng = np.random.default_rng(num_ep * 100 + num_experts + num_replicas + tk)
    counts = rng.integers(0, 12, size=(num_ep, num_experts), dtype=np.int32)
    local = num_experts // num_ep
    counts[:, :local] += 200
    counts[:, local : 2 * local] += 120
    plan = mrp.compute_plan_iter(jnp.asarray(counts), num_ep, num_replicas, max_send)

    flat_logical = jnp.asarray(rng.integers(0, num_experts, size=(tk,), dtype=np.int32))
    valid_mask = None
    if use_mask:
      valid_mask = jnp.asarray(rng.random(tk) > 0.2)
      # Inject out-of-range logical IDs on masked slots to verify safe clamping/masking.
      raw = np.asarray(flat_logical).copy()
      masked_idx = np.flatnonzero(~np.asarray(valid_mask))
      if masked_idx.size > 0:
        raw[masked_idx[::2]] = -1
        raw[masked_idx[1::2]] = num_experts + 5
      flat_logical = jnp.asarray(raw, dtype=jnp.int32)

    fn = jax.jit(lambda p, sid, fl, vm: mrp.map_logical_to_physical(p, sid, fl, num_experts, valid_mask=vm))
    for shard_id in range(num_ep):
      got = fn(plan, jnp.int32(shard_id), flat_logical, valid_mask)
      safe = jnp.clip(flat_logical, 0, num_experts - 1)
      ref = plan.route_table[shard_id][safe]
      if valid_mask is not None:
        home = (flat_logical // local) * plan.num_slots + (flat_logical % local)
        ref = jnp.where(valid_mask, ref, home)
      np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


if __name__ == "__main__":
  absltest.main()
