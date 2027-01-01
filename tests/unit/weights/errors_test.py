# Copyright 2023–2027 Google LLC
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

"""Tests for structured weight conversion PlanError formatting and attributes."""

import typing
import unittest

from maxtext.weights import errors


class PlanErrorTest(unittest.TestCase):

  def test_subclasses_value_error_and_stores_immutable_problems(self):
    source = ["missing: params-decoder-layers_0-w", "dtype mismatch: params-embed"]
    err = errors.PlanError("weight_spec_mismatch", source)
    source.append("mutated_after_init")

    self.assertIsInstance(err, ValueError)
    self.assertEqual(err.kind, "weight_spec_mismatch")
    self.assertIsInstance(err.problems, tuple)
    self.assertEqual(len(err.problems), 2)
    self.assertEqual(
        err.problems,
        ("missing: params-decoder-layers_0-w", "dtype mismatch: params-embed"),
    )

  def test_empty_problems_formats_kind_only(self):
    err = errors.PlanError("weight_spec_mismatch")
    self.assertEqual(err.problems, ())
    self.assertEqual(str(err), "weight_spec_mismatch")

  def test_forty_problems_shows_all_entries_without_truncation(self):
    problems = [f"weight_{i:02d}: shape mismatch" for i in range(40)]
    err = errors.PlanError("weight_spec_mismatch", problems)
    rendered = str(err)
    bullet_lines = [line for line in rendered.splitlines() if line.startswith("  - ")]

    self.assertEqual(len(err.problems), 40)
    self.assertEqual(len(bullet_lines), 40)
    self.assertIn("40 total", rendered)
    self.assertIn("weight_00: shape mismatch", rendered)
    self.assertIn("weight_39: shape mismatch", rendered)
    self.assertNotIn("... and", rendered)

  def test_over_forty_problems_truncates_with_omitted_and_total_counts(self):
    problems = [f"weight_{i:02d}: dtype mismatch" for i in range(50)]
    err = errors.PlanError("weight_spec_mismatch", problems)
    rendered = str(err)
    bullet_lines = [line for line in rendered.splitlines() if line.startswith("  - ")]

    self.assertEqual(len(err.problems), 50)
    self.assertEqual(len(bullet_lines), 40)
    self.assertIn("weight_00: dtype mismatch", rendered)
    self.assertIn("weight_39: dtype mismatch", rendered)
    self.assertNotIn("weight_40: dtype mismatch", rendered)
    self.assertIn("... and 10 more (50 total)", rendered)

  def test_m3_error_kinds_declared_and_constructible(self):
    expected_kinds: tuple[errors.PlanErrorKind, ...] = (
        "invalid_rule",
        "unmapped_source",
        "unmapped_target",
        "unfired_rule",
        "shape_mismatch",
        "dtype_mismatch",
        "sharding_indivisible",
        "quant_block_indivisible",
        "output_size_exceeded",
        "weight_spec_mismatch",
    )
    self.assertEqual(set(typing.get_args(errors.PlanErrorKind)), set(expected_kinds))
    for kind in expected_kinds:
      err = errors.PlanError(kind, [f"detail for {kind}"])
      self.assertEqual(err.kind, kind)
      self.assertIn(kind, str(err))
      self.assertIn(f"detail for {kind}", str(err))


if __name__ == "__main__":
  unittest.main()
