# Copyright 2023-2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit and deterministic replay tests for Decoupled DiLoCo outer checkpointing."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.trainers.diloco.utils import merging
from maxtext.trainers.diloco.utils.minimum_ready_policy import (
    MinimumReadyPolicy,
    QuorumConfig,
)
from maxtext.trainers.diloco.utils.outer_checkpointing import (
    OuterCheckpointState,
    OuterCheckpointer,
)
from maxtext.trainers.diloco.utils.policy import SyncerPolicyState
from maxtext.trainers.diloco.utils.streaming_policy import (
    StreamingConfig,
    StreamingLearnerPolicy,
    should_sync_fragment,
)
from maxtext.trainers.diloco.utils.timestamps import (
    CompositeTimestamp,
    VectorTimestamp,
)
from maxtext.trainers.diloco.utils.weighted_metrics import (
    TokenCounters,
    WeightStrategy,
)

pytestmark = [pytest.mark.tpu_only]


def _assert_no_jax_arrays(obj: Any, *, path: str = "root") -> None:
  """Recursively verifies that `obj` contains zero JAX arrays or tracers."""
  cls_module = getattr(type(obj), "__module__", "")
  if cls_module == "jax" or cls_module.startswith("jax.") or cls_module.startswith("jaxlib"):
    raise AssertionError(f"Found unexpected JAX object at {path}: {type(obj).__name__} ({cls_module})")
  if isinstance(obj, Mapping):
    for key, value in obj.items():
      _assert_no_jax_arrays(key, path=f"{path}[key={key!r}]")
      _assert_no_jax_arrays(value, path=f"{path}[{key!r}]")
  elif isinstance(obj, (list, tuple, set, frozenset)):
    for idx, item in enumerate(obj):
      _assert_no_jax_arrays(item, path=f"{path}[{idx}]")
  elif hasattr(obj, "__dict__"):
    for attr_name, attr_val in vars(obj).items():
      _assert_no_jax_arrays(attr_val, path=f"{path}.{attr_name}")


def _assert_pytree_bit_exact(testcase: absltest.TestCase, actual: Any, expected: Any) -> None:
  """Asserts two PyTrees have identical structure, dtypes, shapes, and bit-exact values."""
  actual_leaves, actual_treedef = jax.tree_util.tree_flatten(actual)
  expected_leaves, expected_treedef = jax.tree_util.tree_flatten(expected)
  testcase.assertEqual(actual_treedef, expected_treedef)
  for a_leaf, e_leaf in zip(actual_leaves, expected_leaves):
    a_np = np.asarray(a_leaf)
    e_np = np.asarray(e_leaf)
    testcase.assertEqual(a_np.dtype, e_np.dtype)
    testcase.assertEqual(a_np.shape, e_np.shape)
    testcase.assertTrue(np.array_equal(a_np, e_np), msg=f"Leaf mismatch:\nactual={a_np}\nexpected={e_np}")


def _nesterov_outer_step(
    outer_params: dict[str, jax.Array],
    outer_trace: dict[str, jax.Array],
    merged_params: dict[str, jax.Array],
    *,
    outer_lr: float = 0.7,
    momentum: float = 0.9,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
  """Applies a deterministic Nesterov outer SGD step to `(outer_params, outer_trace)`."""

  def _update_leaf(
      param: jax.Array,
      trace: jax.Array,
      merged: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    grad = param - merged
    new_trace = jnp.asarray(momentum, dtype=trace.dtype) * trace + grad.astype(trace.dtype)
    nesterov_grad = grad + jnp.asarray(momentum, dtype=param.dtype) * new_trace.astype(param.dtype)
    new_param = param - jnp.asarray(outer_lr, dtype=param.dtype) * nesterov_grad
    return new_param, new_trace

  new_params: dict[str, jax.Array] = {}
  new_trace: dict[str, jax.Array] = {}
  for key in outer_params:
    new_params[key], new_trace[key] = _update_leaf(outer_params[key], outer_trace[key], merged_params[key])
  return new_params, new_trace


class OuterCheckpointerTest(absltest.TestCase):

  def _make_sample_state(self, syncer_step: int, *, include_counters: bool = True) -> OuterCheckpointState:
    """Builds a deterministic `OuterCheckpointState` fixture at `syncer_step`."""
    outer_params = {
        "frag_0": {
            "w": jnp.array([[1.25, -2.5], [0.125, 3.75]], dtype=jnp.float32),
            "b": jnp.array([0.5, -0.25], dtype=jnp.bfloat16),
        },
        "frag_1": {
            "w": jnp.array([[4.0, -1.0], [2.5, 0.75]], dtype=jnp.float32),
            "step_tag": jnp.array(syncer_step, dtype=jnp.int32),
        },
    }
    outer_trace = {
        "frag_0": {
            "w": jnp.array([[0.05, -0.15], [0.25, -0.35]], dtype=jnp.float32),
            "b": jnp.array([0.1, 0.2], dtype=jnp.float32),
        },
        "frag_1": {
            "w": jnp.array([[-0.5, 0.25], [0.75, -0.125]], dtype=jnp.float32),
            "step_tag": jnp.array(0, dtype=jnp.int32),
        },
    }
    syncer_ts = CompositeTimestamp(
        vector_timestamp=VectorTimestamp.from_parts([4, 8, 6], syncer_step=syncer_step),
        token_counters=(1024, 2048, 1536),
    )
    policy_state = SyncerPolicyState(
        timestamp=syncer_ts,
        learner_timestamps={
            0: CompositeTimestamp(VectorTimestamp.from_parts([4, 0, 0], syncer_step=syncer_step), (1024, 0, 0)),
            1: CompositeTimestamp(VectorTimestamp.from_parts([0, 8, 0], syncer_step=syncer_step), (0, 2048, 0)),
            2: CompositeTimestamp(VectorTimestamp.from_parts([0, 0, 6], syncer_step=syncer_step - 1), (0, 0, 1536)),
        },
        active_learner_ids={0, 1, 2},
        metadata={"ready_learner_ids": [0, 1], "round_label": f"step_{syncer_step}"},
    )
    token_counters = None
    if include_counters:
      token_counters = TokenCounters(num_learners=3, num_fragments=2)
      token_counters.record_step(0, tokens=512, steps=2, fragment_idx=0)
      token_counters.record_step(1, tokens=1024, steps=4, fragment_idx=1)
      token_counters.record_step(2, tokens=256, steps=1)
    return OuterCheckpointState(
        outer_params=outer_params,
        outer_trace=outer_trace,
        policy_state=policy_state,
        token_counters=token_counters,
    )

  def test_empty_directory_restore_returns_none(self):
    ckpt_dir = self.create_tempdir().full_path
    with OuterCheckpointer(ckpt_dir) as ckpt:
      self.assertIsNone(ckpt.latest_step())
      self.assertEqual(ckpt.all_steps(), ())
      self.assertIsNone(ckpt.restore())
      with self.assertRaises(FileNotFoundError):
        ckpt.restore(step=0)

  def test_save_and_restore_bit_exact_with_and_without_abstract(self):
    ckpt_dir = self.create_tempdir().full_path
    state = self._make_sample_state(syncer_step=2, include_counters=True)

    with OuterCheckpointer(ckpt_dir) as ckpt:
      saved = ckpt.save(2, state)
      self.assertTrue(saved)
      ckpt.wait_until_finished()
      self.assertEqual(ckpt.latest_step(), 2)
      self.assertEqual(ckpt.all_steps(), (2,))

    abstract_params = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), state.outer_params)
    abstract_trace = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), state.outer_trace)

    with OuterCheckpointer(ckpt_dir) as reopened:
      restored_abs = reopened.restore(
          abstract_outer_params=abstract_params,
          abstract_outer_trace=abstract_trace,
      )
      self.assertIsNotNone(restored_abs)
      assert restored_abs is not None
      _assert_pytree_bit_exact(self, restored_abs.outer_params, state.outer_params)
      _assert_pytree_bit_exact(self, restored_abs.outer_trace, state.outer_trace)
      self.assertEqual(restored_abs.policy_state, state.policy_state)
      self.assertIsNotNone(restored_abs.token_counters)
      assert restored_abs.token_counters is not None
      assert state.token_counters is not None
      self.assertEqual(restored_abs.token_counters.to_dict(), state.token_counters.to_dict())
      _assert_no_jax_arrays(restored_abs.policy_state, path="restored.policy_state")
      _assert_no_jax_arrays(restored_abs.token_counters, path="restored.token_counters")

      restored_no_abs = reopened.restore(step=2)
      self.assertIsNotNone(restored_no_abs)
      assert restored_no_abs is not None
      _assert_pytree_bit_exact(self, restored_no_abs.outer_params, state.outer_params)
      _assert_pytree_bit_exact(self, restored_no_abs.outer_trace, state.outer_trace)
      self.assertEqual(restored_no_abs.policy_state, state.policy_state)

  def test_save_and_restore_without_token_counters(self):
    ckpt_dir = self.create_tempdir().full_path
    state = self._make_sample_state(syncer_step=0, include_counters=False)

    with OuterCheckpointer(ckpt_dir) as ckpt:
      self.assertTrue(ckpt.save(0, state))
      ckpt.wait_until_finished()
      restored = ckpt.restore()
      self.assertIsNotNone(restored)
      assert restored is not None
      self.assertIsNone(restored.token_counters)
      self.assertEqual(restored.policy_state, state.policy_state)
      _assert_no_jax_arrays(restored.policy_state, path="restored.policy_state")

  def test_syncer_watermark_strict_mono_across_restart(self):
    ckpt_dir = self.create_tempdir().full_path
    s = 5
    state_s = self._make_sample_state(syncer_step=s, include_counters=True)

    ckpt_before = OuterCheckpointer(ckpt_dir)
    self.assertTrue(ckpt_before.save(s, state_s))
    ckpt_before.wait_until_finished()
    ckpt_before.close()

    # Reopen on the same directory to simulate a process restart.
    with OuterCheckpointer(ckpt_dir) as ckpt_after:
      self.assertEqual(ckpt_after.latest_step(), s)
      restored = ckpt_after.restore(step=s)
      self.assertIsNotNone(restored)
      assert restored is not None
      self.assertEqual(restored.policy_state.timestamp.vector_timestamp.syncer_step, s)

      # Stale steps (<= s) must be rejected, even when force=True.
      with self.assertRaisesRegex(ValueError, "strictly exceed"):
        ckpt_after.save(s, restored, force=False)
      with self.assertRaisesRegex(ValueError, "strictly exceed"):
        ckpt_after.save(s, restored, force=True)

      stale_state = self._make_sample_state(syncer_step=s - 1, include_counters=True)
      with self.assertRaisesRegex(ValueError, "strictly exceed"):
        ckpt_after.save(s - 1, stale_state, force=True)

      # Mismatched step vs policy_state.timestamp.syncer_step must be rejected.
      with self.assertRaisesRegex(ValueError, "must equal policy_state syncer_step"):
        ckpt_after.save(s + 1, restored)

      # Advancing syncer step strictly increases watermark: s < s + 1.
      next_ts = restored.policy_state.timestamp.advance_syncer_step(1)
      self.assertLess(s, next_ts.syncer_step)
      self.assertEqual(next_ts.syncer_step, s + 1)

      next_policy_state = SyncerPolicyState(
          timestamp=next_ts,
          learner_timestamps=dict(restored.policy_state.learner_timestamps),
          active_learner_ids=set(restored.policy_state.active_learner_ids),
          metadata=dict(restored.policy_state.metadata),
      )
      next_state = OuterCheckpointState(
          outer_params=restored.outer_params,
          outer_trace=restored.outer_trace,
          policy_state=next_policy_state,
          token_counters=restored.token_counters,
      )
      self.assertTrue(ckpt_after.save(s + 1, next_state))
      ckpt_after.wait_until_finished()
      self.assertEqual(ckpt_after.latest_step(), s + 1)
      self.assertEqual(ckpt_after.all_steps(), (s, s + 1))

      restored_next = ckpt_after.restore()
      self.assertIsNotNone(restored_next)
      assert restored_next is not None
      self.assertEqual(restored_next.policy_state.timestamp.syncer_step, s + 1)
      _assert_pytree_bit_exact(self, restored_next.outer_params, next_state.outer_params)
      _assert_pytree_bit_exact(self, restored_next.outer_trace, next_state.outer_trace)


@dataclass(frozen=True)
class _TapeRoundEvent:
  """Deterministic event describing one Decoupled DiLoCo outer sync round."""

  round_idx: int
  fragment_idx: int
  extract_step: int
  merge_mode: str  # "lerp" or "decoupled_lerp"
  alpha: float
  fail_learner_id: int | None
  ready_learners: tuple[int, ...]
  tokens_per_learner: Mapping[int, int]
  inner_steps_per_learner: Mapping[int, int]


class DeterministicTapeReplayTest(absltest.TestCase):
  """End-to-end deterministic tape replay exercising P1-P5 together."""

  def _build_tape(self) -> list[_TapeRoundEvent]:
    return [
        _TapeRoundEvent(
            round_idx=0,
            fragment_idx=0,
            extract_step=4,
            merge_mode="lerp",
            alpha=0.2,
            fail_learner_id=None,
            ready_learners=(0, 1, 2, 3),
            tokens_per_learner={0: 1024, 1: 2048, 2: 1536, 3: 512},
            inner_steps_per_learner={0: 2, 1: 4, 2: 3, 3: 2},
        ),
        _TapeRoundEvent(
            round_idx=1,
            fragment_idx=1,
            extract_step=6,
            merge_mode="decoupled_lerp",
            alpha=0.25,
            fail_learner_id=2,  # Learner 2 fails mid-run; 3 alive learners still meet min_ready=3.
            ready_learners=(0, 1, 2, 3),
            tokens_per_learner={0: 1280, 1: 768, 3: 2560},
            inner_steps_per_learner={0: 2, 1: 2, 3: 4},
        ),
        _TapeRoundEvent(
            round_idx=2,
            fragment_idx=0,
            extract_step=8,
            merge_mode="decoupled_lerp",
            alpha=0.15,
            fail_learner_id=None,
            ready_learners=(0, 1, 3),
            tokens_per_learner={0: 2048, 1: 1024, 3: 1536},
            inner_steps_per_learner={0: 4, 1: 2, 3: 3},
        ),
        _TapeRoundEvent(
            round_idx=3,
            fragment_idx=1,
            extract_step=10,
            merge_mode="lerp",
            alpha=0.3,
            fail_learner_id=None,
            ready_learners=(0, 1, 3),
            tokens_per_learner={0: 512, 1: 3072, 3: 1024},
            inner_steps_per_learner={0: 1, 1: 4, 3: 2},
        ),
    ]

  def _init_outer_tensors(self) -> tuple[dict[str, dict[str, jax.Array]], dict[str, dict[str, jax.Array]]]:
    """Creates initial outer parameter and zero momentum trace fragment tensors."""
    outer_params = {
        "frag_0": {
            "w": jnp.array([[1.0, -0.5, 0.25], [0.75, 1.5, -1.25]], dtype=jnp.float32),
            "b": jnp.array([0.1, -0.2, 0.3], dtype=jnp.float32),
        },
        "frag_1": {
            "w": jnp.array([[-0.8, 1.2, 0.4], [0.6, -1.1, 0.9]], dtype=jnp.float32),
            "b": jnp.array([-0.05, 0.15, -0.25], dtype=jnp.float32),
        },
    }
    outer_trace = jax.tree.map(jnp.zeros_like, outer_params)
    return outer_params, outer_trace

  def _deterministic_learner_delta(
      self,
      round_idx: int,
      learner_id: int,
      frag_params: dict[str, jax.Array],
  ) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed=1000 * round_idx + 17 * learner_id + 3)
    return {
        key: jnp.asarray(rng.normal(loc=0.0, scale=0.05, size=val.shape), dtype=val.dtype)
        for key, val in frag_params.items()
    }

  def _run_tape(
      self,
      tape: list[_TapeRoundEvent],
      *,
      checkpoint_after_round: int | None = None,
      ckpt_dir: str | None = None,
  ) -> tuple[OuterCheckpointState, dict[int, dict[str, jax.Array]]]:
    """Replays `tape` deterministically with optional checkpoint save and restart."""
    num_learners = 4
    num_fragments = 2
    quorum_policy = MinimumReadyPolicy(QuorumConfig(num_learners=num_learners, min_ready=3))
    streaming_cfg = StreamingConfig(sync_cycle_length=4, num_overlap_steps=2, num_fragments=num_fragments)

    # Verify underflow-safe fragment sync predicate on early uint32 steps.
    self.assertFalse(should_sync_fragment(np.uint32(1), np.uint32(2), np.uint32(4)))

    outer_params, outer_trace = self._init_outer_tensors()
    policy_state = SyncerPolicyState.initial(num_learners=num_learners)
    token_counters = TokenCounters(num_learners=num_learners, num_fragments=num_fragments)

    # Each learner maintains its own StreamingLearnerPolicy, inner params, and inner optimizer state.
    learner_policies = {
        lid: StreamingLearnerPolicy(streaming_cfg, learner_id=lid, token_counters=token_counters)
        for lid in range(num_learners)
    }
    learner_params = {lid: jax.tree.map(lambda x: x.copy(), outer_params) for lid in range(num_learners)}
    learner_opt_states = {
        lid: {"opt_m": jnp.full((2, 3), float(lid + 1), dtype=jnp.float32)} for lid in range(num_learners)
    }
    learner_timestamps = {lid: CompositeTimestamp.initial(num_learners) for lid in range(num_learners)}

    for event in tape:
      frag_key = f"frag_{event.fragment_idx}"

      if event.fail_learner_id is not None:
        quorum_policy.mark_learner_failed(policy_state, event.fail_learner_id)
        self.assertTrue(quorum_policy.can_reach_quorum(policy_state.active_learner_ids))

      # Alive learners accumulate inner steps/tokens and trigger streaming extraction.
      for lid in sorted(policy_state.active_learner_ids):
        lp = learner_policies[lid]
        self.assertTrue(
            should_sync_fragment(
                np.uint32(event.extract_step),
                np.uint32(lp.fragment_delay(event.fragment_idx)),
                np.uint32(streaming_cfg.sync_cycle_length),
            )
        )
        self.assertTrue(lp.should_sync(event.extract_step, event.fragment_idx))
        lp.record_step_tokens(
            tokens=event.tokens_per_learner[lid],
            steps=event.inner_steps_per_learner[lid],
            fragment_idx=event.fragment_idx,
        )
        learner_timestamps[lid] = lp.on_sync_start(
            event.extract_step, learner_timestamps[lid], fragment_idx=event.fragment_idx
        )
        # Apply deterministic local inner update to this learner's fragment.
        delta = self._deterministic_learner_delta(event.round_idx, lid, learner_params[lid][frag_key])
        learner_params[lid][frag_key] = jax.tree.map(lambda p, d: p + d, learner_params[lid][frag_key], delta)

      # Quorum selection filters out any failed learner while maintaining liveness.
      selected = quorum_policy.select_ready_learners(policy_state, event.ready_learners)
      self.assertGreaterEqual(len(selected), quorum_policy.config.min_ready)
      self.assertEqual(selected, sorted(policy_state.active_learner_ids & set(event.ready_learners)))

      # Compute FRAGMENT_EFFECTIVE_TOKENS weights for participating learners.
      weights = token_counters.compute_weight_list(
          selected,
          strategy=WeightStrategy.FRAGMENT_EFFECTIVE_TOKENS,
          fragment_idx=event.fragment_idx,
      )
      self.assertTrue(all(w > 0.0 for w in weights))
      self.assertGreater(sum(weights), 0.0)

      selected_frag_params = [learner_params[lid][frag_key] for lid in selected]
      if event.merge_mode == "lerp":
        merged_frag = merging.lerp(selected_frag_params, weights)
      else:
        merged_frag = merging.decoupled_lerp(selected_frag_params, weights)

      # Apply outer Nesterov step on the synchronized fragment.
      new_frag_params, new_frag_trace = _nesterov_outer_step(outer_params[frag_key], outer_trace[frag_key], merged_frag)
      outer_params = dict(outer_params)
      outer_trace = dict(outer_trace)
      outer_params[frag_key] = new_frag_params
      outer_trace[frag_key] = new_frag_trace

      # Advance syncer watermark strictly and broadcast to all active learners.
      prev_syncer_step = policy_state.timestamp.syncer_step
      policy_state.timestamp = policy_state.timestamp.advance_syncer_step(1)
      self.assertLess(prev_syncer_step, policy_state.timestamp.syncer_step)
      quorum_policy.record_broadcast(policy_state, policy_state.active_learner_ids)
      self.assertEqual(quorum_policy.get_unacked_learner_ids(policy_state), [])

      # Learners apply the synced fragment at apply_step and keep inner_opt_state untouched.
      target_apply_step = event.extract_step + streaming_cfg.num_overlap_steps
      for lid in selected:
        lp = learner_policies[lid]
        self.assertTrue(lp.should_apply(target_apply_step, event.fragment_idx))
        prev_opt_state = learner_opt_states[lid]
        blended_frag, returned_opt_state = merging.interpolate_to_learner(
            learner_params[lid][frag_key],
            prev_opt_state,
            outer_params[frag_key],
            alpha=event.alpha,
        )
        self.assertIs(returned_opt_state, prev_opt_state)
        learner_params[lid][frag_key] = blended_frag
        learner_timestamps[lid] = lp.on_sync_complete(
            target_apply_step, policy_state.timestamp, fragment_idx=event.fragment_idx
        )
        quorum_policy.record_learner_ack(policy_state, lid, learner_timestamps[lid])

      # Mid-run checkpoint save -> simulated process restart -> restore!
      if checkpoint_after_round is not None and event.round_idx == checkpoint_after_round:
        assert ckpt_dir is not None
        save_step = policy_state.timestamp.syncer_step
        snapshot = OuterCheckpointState(
            outer_params=outer_params,
            outer_trace=outer_trace,
            policy_state=policy_state,
            token_counters=token_counters,
        )
        with OuterCheckpointer(ckpt_dir) as ckpt_save:
          self.assertTrue(ckpt_save.save(save_step, snapshot))
          ckpt_save.wait_until_finished()

        abstract_params = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), outer_params)
        abstract_trace = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), outer_trace)

        # Discard live outer state and restore from disk in a new OuterCheckpointer instance.
        with OuterCheckpointer(ckpt_dir) as ckpt_restore:
          restored = ckpt_restore.restore(
              abstract_outer_params=abstract_params,
              abstract_outer_trace=abstract_trace,
          )
          self.assertIsNotNone(restored)
          assert restored is not None
          _assert_no_jax_arrays(restored.policy_state, path="restarted.policy_state")
          _assert_no_jax_arrays(restored.token_counters, path="restarted.token_counters")
          outer_params = restored.outer_params
          outer_trace = restored.outer_trace
          policy_state = restored.policy_state
          assert restored.token_counters is not None
          token_counters = restored.token_counters

        # Re-bind learner policies to the restored TokenCounters (as happens after restart).
        learner_policies = {
            lid: StreamingLearnerPolicy(streaming_cfg, learner_id=lid, token_counters=token_counters)
            for lid in range(num_learners)
        }

    final_state = OuterCheckpointState(
        outer_params=outer_params,
        outer_trace=outer_trace,
        policy_state=policy_state,
        token_counters=token_counters,
    )
    return final_state, learner_opt_states

  def test_uninterrupted_vs_checkpoint_restarted_tape_bit_exact(self):
    tape = self._build_tape()
    ckpt_dir = self.create_tempdir().full_path

    uninterrupted_state, uninterrupted_opt_states = self._run_tape(tape, checkpoint_after_round=None)
    restarted_state, restarted_opt_states = self._run_tape(tape, checkpoint_after_round=1, ckpt_dir=ckpt_dir)

    _assert_pytree_bit_exact(self, restarted_state.outer_params, uninterrupted_state.outer_params)
    _assert_pytree_bit_exact(self, restarted_state.outer_trace, uninterrupted_state.outer_trace)
    self.assertEqual(restarted_state.policy_state, uninterrupted_state.policy_state)
    self.assertIsNotNone(restarted_state.token_counters)
    self.assertIsNotNone(uninterrupted_state.token_counters)
    assert restarted_state.token_counters is not None
    assert uninterrupted_state.token_counters is not None
    self.assertEqual(restarted_state.token_counters.to_dict(), uninterrupted_state.token_counters.to_dict())
    _assert_pytree_bit_exact(self, restarted_opt_states, uninterrupted_opt_states)
    _assert_no_jax_arrays(restarted_state.policy_state, path="final.policy_state")
    _assert_no_jax_arrays(restarted_state.token_counters, path="final.token_counters")


if __name__ == "__main__":
  absltest.main()
