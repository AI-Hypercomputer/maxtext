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

"""Tests for typed bidirectional conversion steps and rule types."""

import unittest

from absl.testing import absltest
import numpy as np

from maxtext.weights import ops
from maxtext.weights import rules


class BuildersAndMetadataTest(unittest.TestCase):

  def test_query_scale_exact_float32_constants(self):
    # Literal float32 values of sqrt(head_dim) and 1/sqrt(head_dim), widened to Python floats.
    expected = {
        64: (8.0, 0.125),
        96: (9.797959327697754, 0.10206207633018494),
        112: (10.58300495147705, 0.09449111670255661),
        128: (11.313708305358887, 0.0883883461356163),
        192: (13.856406211853027, 0.07216878235340118),
    }
    for head_dim, (expected_fwd, expected_rev) in expected.items():
      step = rules.QueryScale(head_dim)
      self.assertEqual(step.to_hf, ({"scale": {"factor": expected_fwd}},))
      self.assertEqual(step.to_maxtext, ({"scale": {"factor": expected_rev}},))

  def test_structural_builders_and_rope_permute_non_power_of_4(self):
    rng = np.random.default_rng(19)
    # head_dim=6 is not a power of 4 so wrong RoPE permutation cannot self-cancel.
    x = rng.standard_normal((4, 2, 6)).astype(np.float32)
    rope = rules.RopePermute(x.shape, head_dim=6, axis=-1)
    y = ops.execute(rope.to_hf, np, (x,))[0]
    expected_hf = np.concatenate((x[..., ::2], x[..., 1::2]), axis=-1)
    np.testing.assert_array_equal(y, expected_hf)
    back = ops.execute(rope.to_maxtext, np, (y,))[0]
    np.testing.assert_array_equal(back, x)

    # Transpose, PermuteConv, Reshape, Add round-trips.
    t = rules.Transpose((2, 0, 1))
    np.testing.assert_array_equal(ops.execute(t.to_maxtext, np, ops.execute(t.to_hf, np, (x,)))[0], x)
    c = rules.PermuteConv((2, 1, 0))
    np.testing.assert_array_equal(ops.execute(c.to_maxtext, np, ops.execute(c.to_hf, np, (x,)))[0], x)
    r = rules.Reshape((4, 2, 6), (8, 6))
    np.testing.assert_array_equal(ops.execute(r.to_maxtext, np, ops.execute(r.to_hf, np, (x,)))[0], x)
    a = rules.Add(-1.0)
    self.assertEqual(a.to_hf, ({"add": {"value": -1.0}},))
    self.assertEqual(a.to_maxtext, ({"add": {"value": 1.0}},))

  def test_rule_normalization_tower_and_optional(self):
    wr = rules.WeightRenaming("a", "b", tower="vision", optional=True)
    self.assertEqual(wr.tower, "vision")
    self.assertTrue(wr.optional)

    wc = rules.WeightConverter("a", "b", [rules.Transpose((1, 0))], tower="mtp", optional=True)
    self.assertEqual(wc.maxtext, ("a",))
    self.assertEqual(wc.hf, ("b",))
    self.assertEqual(wc.tower, "mtp")
    self.assertTrue(wc.optional)


if __name__ == "__main__":
  absltest.main()
