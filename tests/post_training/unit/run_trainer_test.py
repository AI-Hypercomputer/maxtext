# Copyright 2023–2027 Google LLC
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

"""CPU unit tests for `run_trainer` payload and routed-experts helpers."""

import dataclasses
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from maxtext.experimental.maxtext_engine.rl import run_trainer
import numpy as np
import pytest
from tunix.rl.common import datatypes
from tunix.rl.common import packing

pytestmark = [pytest.mark.post_training]


def _make_base_payload(
    *,
    rows: int = 2,
    budget: int = 16,
    num_layers: int = 4,
    top_k: int = 4,
    mode: datatypes.RoutedExpertsWireEncoding | None = "int16",
    raw_dtype: type[np.signedinteger] | None = None,
) -> datatypes.RLTrainerPayload:
  """Builds a minimal RL trainer payload with optional encoded `routed_experts`."""
  if mode is None:
    routed_experts = None
  else:
    routed_experts = packing.alloc_batched_routed_experts(rows, budget, (num_layers, top_k), mode)
    if mode == "int16" and raw_dtype is not None:
      routed_experts = routed_experts.astype(raw_dtype)
  return datatypes.RLTrainerPayload(
      prompt_ids=np.ones((rows, 4), dtype=np.int32),
      prompt_mask=np.ones((rows, 4), dtype=np.int32),
      completion_ids=np.ones((rows, budget), dtype=np.int32),
      completion_mask=np.ones((rows, budget), dtype=np.float32),
      advantages=np.ones((rows, budget), dtype=np.float32),
      segment_ids=np.ones((rows, budget), dtype=np.int32),
      segment_positions=np.broadcast_to(np.arange(budget, dtype=np.int32), (rows, budget)).copy(),
      old_per_token_logps=np.zeros((rows, budget), dtype=np.float32),
      routed_experts=routed_experts,
  )


class RunTrainerPayloadTest(parameterized.TestCase):

  @parameterized.named_parameters(
      {
          "testcase_name": "int16",
          "mode": "int16",
          "raw_dtype": None,
          "top_k": 4,
          "num_experts": 16,
          "expected_dtype": np.int16,
          "expected_shape": (2, 16, 4, 4),
      },
      {
          "testcase_name": "int32",
          "mode": "int16",
          "raw_dtype": np.int32,
          "top_k": 4,
          "num_experts": 16,
          "expected_dtype": np.int32,
          "expected_shape": (2, 16, 4, 4),
      },
      {
          "testcase_name": "uint8",
          "mode": "uint8",
          "raw_dtype": None,
          "top_k": 4,
          "num_experts": 16,
          "expected_dtype": np.uint8,
          "expected_shape": (2, 16, 4, 4),
      },
      {
          "testcase_name": "uint10",
          "mode": "uint10",
          "raw_dtype": None,
          "top_k": 4,
          "num_experts": 512,
          "expected_dtype": np.uint8,
          "expected_shape": (2, 16, 4, 1, 5),
      },
      {
          "testcase_name": "uint10_tail_packed",
          "mode": "uint10",
          "raw_dtype": None,
          "top_k": 10,
          "num_experts": 512,
          "expected_dtype": np.uint8,
          "expected_shape": (2, 16, 4, 1, 13),
      },
  )
  def test_realistic_payload_preserves_wire_encoding(
      self,
      mode: datatypes.RoutedExpertsWireEncoding,
      raw_dtype: type[np.signedinteger] | None,
      top_k: int,
      num_experts: int,
      expected_dtype: type[np.signedinteger] | type[np.unsignedinteger],
      expected_shape: tuple[int, ...],
  ):
    base = _make_base_payload(top_k=top_k, mode=mode, raw_dtype=raw_dtype)
    result = run_trainer.realistic_payload(
        base,
        num_experts=num_experts,
        ep=8,
        pad_fraction=0.25,
        seed=7,
        pool_size=256,
    )
    routed = result.routed_experts
    self.assertIsNotNone(routed)
    assert routed is not None
    self.assertEqual(routed.dtype, np.dtype(expected_dtype))
    self.assertEqual(routed.shape, expected_shape)
    self.assertEqual(packing.routed_experts_encoding(routed, batched=True), mode)

    decoded = packing.decode_routed_experts(routed, batched=True)
    self.assertEqual(decoded.shape, (2, 16, 4, top_k))
    self.assertEqual(decoded.dtype, np.dtype(np.int16))
    self.assertGreaterEqual(int(decoded[:, :12].min()), 0)
    self.assertLess(int(decoded[:, :12].max()), num_experts)
    np.testing.assert_array_equal(decoded[:, 12:], datatypes.UNSET_ROUTED_EXPERT)

  def test_realistic_payload_uint10_preserves_expert_ids_above_uint8(self):
    base = _make_base_payload(mode="uint10")
    result = run_trainer.realistic_payload(
        base,
        num_experts=512,
        ep=8,
        pad_fraction=0.25,
        seed=7,
        pool_size=256,
    )
    routed = result.routed_experts
    self.assertIsNotNone(routed)
    assert routed is not None
    decoded = packing.decode_routed_experts(routed, batched=True)
    self.assertGreaterEqual(int(decoded[:, :12].max()), 256)

  @parameterized.named_parameters(
      {"testcase_name": "uint8", "mode": "uint8", "num_experts": 16, "top_k": 4},
      {"testcase_name": "uint10", "mode": "uint10", "num_experts": 512, "top_k": 4},
      {"testcase_name": "uint10_tail_packed", "mode": "uint10", "num_experts": 512, "top_k": 10},
  )
  def test_payload_shard_load_ratio_matches_decoded_int16(
      self,
      mode: datatypes.RoutedExpertsWireEncoding,
      num_experts: int,
      top_k: int,
  ):
    base = _make_base_payload(top_k=top_k, mode=mode)
    encoded_payload = run_trainer.realistic_payload(
        base,
        num_experts=num_experts,
        ep=8,
        pad_fraction=0.25,
        seed=11,
        pool_size=256,
    )
    routed = encoded_payload.routed_experts
    self.assertIsNotNone(routed)
    assert routed is not None
    decoded_payload = dataclasses.replace(
        encoded_payload,
        routed_experts=packing.decode_routed_experts(routed, batched=True),
    )

    best, pad = run_trainer.payload_shard_load_ratio(
        encoded_payload,
        num_experts=num_experts,
        ep=8,
        ep_rows=2,
        context=2,
        chunks=2,
    )
    best_int16, pad_int16 = run_trainer.payload_shard_load_ratio(
        decoded_payload,
        num_experts=num_experts,
        ep=8,
        ep_rows=2,
        context=2,
        chunks=2,
    )

    self.assertEqual(best.shape, (4,))
    self.assertGreaterEqual(float(best.min()), 1.0)
    np.testing.assert_allclose(best, best_int16)
    self.assertAlmostEqual(pad, 0.25)
    self.assertAlmostEqual(pad, pad_int16)

  @parameterized.named_parameters(
      {"testcase_name": "int16", "mode": "int16"},
      {"testcase_name": "uint8", "mode": "uint8"},
      {"testcase_name": "uint10", "mode": "uint10"},
  )
  def test_routed_experts_logical_layers_for_routing_targets(
      self,
      mode: datatypes.RoutedExpertsWireEncoding,
  ):
    base = _make_base_payload(mode=mode)
    routed = base.routed_experts
    self.assertIsNotNone(routed)
    assert routed is not None
    n_layers = int(packing.routed_experts_logical_shape(np.asarray(routed), batched=True)[2])
    self.assertEqual(n_layers, 4)
    self.assertEqual(
        run_trainer.parse_routing_targets("2.5, 1.5, 1.2, 1.0", n_layers),
        (2.5, 1.5, 1.2, 1.0),
    )

  def test_realistic_payload_pad_rows_fraction_sets_full_pad_rows_unset(self):
    base = _make_base_payload(rows=4, budget=16, num_layers=4, top_k=10, mode="uint10")
    result = run_trainer.realistic_payload(
        base,
        num_experts=512,
        ep=8,
        pad_fraction=0.25,
        pad_rows_fraction=0.25,
        seed=13,
        pool_size=256,
    )
    routed = result.routed_experts
    self.assertIsNotNone(routed)
    assert routed is not None
    self.assertEqual(routed.dtype, np.dtype(np.uint8))
    self.assertEqual(routed.shape, (4, 16, 4, 1, 13))

    decoded = packing.decode_routed_experts(routed, batched=True)
    self.assertEqual(decoded.shape, (4, 16, 4, 10))
    self.assertGreaterEqual(int(decoded[:3, :12].min()), 0)
    self.assertLess(int(decoded[:3, :12].max()), 512)
    np.testing.assert_array_equal(decoded[:3, 12:], datatypes.UNSET_ROUTED_EXPERT)
    np.testing.assert_array_equal(decoded[3:], datatypes.UNSET_ROUTED_EXPERT)
    np.testing.assert_array_equal(np.asarray(result.segment_ids)[3:], 0)

  def test_realistic_payload_without_routed_experts_preserves_none(self):
    base = _make_base_payload(mode=None)
    result = run_trainer.realistic_payload(
        base,
        num_experts=16,
        ep=8,
        pad_fraction=0.25,
        seed=3,
        pool_size=64,
    )
    self.assertIsNone(result.routed_experts)

  def test_routing_pool_ep_one_returns_valid_experts(self):
    with mock.patch.object(run_trainer, "_pool_ratio", side_effect=AssertionError("should not bisect when ep <= 1")):
      pool = run_trainer.routing_pool(
          target=2.5,
          num_experts=16,
          ep=1,
          top_k=4,
          pool_size=64,
          rng=np.random.default_rng(5),
          hot_shard=0,
      )
    expected = run_trainer.routing_pool(
        target=1.0,
        num_experts=16,
        ep=1,
        top_k=4,
        pool_size=64,
        rng=np.random.default_rng(5),
        hot_shard=0,
    )
    np.testing.assert_array_equal(pool, expected)
    self.assertEqual(pool.shape, (64, 4))
    self.assertGreaterEqual(int(pool.min()), 0)
    self.assertLess(int(pool.max()), 16)
    base = _make_base_payload(num_layers=4, top_k=4, mode="int16")
    result = run_trainer.realistic_payload(
        base,
        num_experts=16,
        ep=1,
        pad_fraction=0.25,
        seed=5,
        pool_size=64,
    )
    self.assertIsNotNone(result.routed_experts)
    decoded = packing.decode_routed_experts(np.asarray(result.routed_experts), batched=True)
    self.assertEqual(decoded.shape, (2, 16, 4, 4))
    self.assertGreaterEqual(int(decoded[:, :12].min()), 0)
    self.assertLess(int(decoded[:, :12].max()), 16)
    np.testing.assert_array_equal(decoded[:, 12:], datatypes.UNSET_ROUTED_EXPERT)

  def test_payload_shard_load_ratio_context_one_with_default_chunks(self):
    base = _make_base_payload(rows=2, budget=16, num_layers=4, top_k=4, mode="int16")
    payload = run_trainer.realistic_payload(
        base,
        num_experts=16,
        ep=1,
        pad_fraction=0.25,
        seed=9,
        pool_size=64,
    )
    best, pad = run_trainer.payload_shard_load_ratio(
        payload,
        num_experts=16,
        ep=1,
        context=1,
    )
    self.assertEqual(best.shape, (4,))
    # Active tokens fill chunks 0..2 completely (ratio 1.0); chunk 3 is all padding.
    np.testing.assert_allclose(best, 1.0)
    self.assertAlmostEqual(pad, 0.25)


if __name__ == "__main__":
  absltest.main()
