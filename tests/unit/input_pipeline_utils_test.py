# Copyright 2023–2025 Google LLC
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

"""Unit tests for input_pipeline_utils."""

import dataclasses
import types
import unittest
from unittest import mock
from types import SimpleNamespace

import numpy as np

from maxtext.input_pipeline.input_pipeline_utils import (
    BlockDiffusionCorruption,
    compute_file_sharding,
    PadOrTrimToMaxLength,
    SFTPromptMasking,
)
from maxtext.multimodal import utils as mm_utils

import pytest

from maxtext.input_pipeline import input_pipeline_utils
from maxtext.input_pipeline.input_pipeline_utils import (
    MegatronSplitInputsTargets,
    megatron_min_segment_length,
)


class BlockDiffusionPaddingTest(unittest.TestCase):
  """Checks that tokenizer padding never becomes diffusion supervision."""

  def test_corruption_dataclass_serializes_configuration(self):
    transform = BlockDiffusionCorruption(
        block_size=4,
        mask_id=99,
        min_noise=0.05,
        logit_alignment="shifted",
        canvas_policy="seed_and_mask",
        axis=0,
    )
    other = BlockDiffusionCorruption(block_size=8, mask_id=100)

    self.assertEqual(
        tuple(field.name for field in dataclasses.fields(transform)),
        (
            "block_size",
            "mask_id",
            "min_noise",
            "logit_alignment",
            "canvas_policy",
            "axis",
            "completion_only",
        ),
    )
    self.assertNotEqual(dataclasses.asdict(transform), dataclasses.asdict(other))
    self.assertIn("block_size=4", repr(transform))

  def test_nonzero_token_pad_id_keeps_metadata_padding_zero(self):
    clean = PadOrTrimToMaxLength(
        max_length=6,
        pad_id=7,
        config=SimpleNamespace(training_objective="block_diffusion"),
    ).map(
        {
            "inputs": np.asarray([11, 12, 13], dtype=np.int32),
            "targets": np.asarray([11, 12, 13], dtype=np.int32),
        }
    )
    corrupted = BlockDiffusionCorruption(block_size=4, mask_id=99, min_noise=1.0, axis=0).random_map(
        clean, np.random.default_rng(0)
    )

    padding = np.arange(6) >= 3
    np.testing.assert_array_equal(clean["inputs"][padding], 7)
    np.testing.assert_array_equal(clean["inputs_segmentation"][padding], 0)
    np.testing.assert_array_equal(clean["targets_segmentation"][padding], 0)
    np.testing.assert_array_equal(clean["inputs_position"][padding], 0)
    np.testing.assert_array_equal(clean["targets_position"][padding], 0)
    np.testing.assert_array_equal(corrupted["corruption_mask"][padding], 0)
    np.testing.assert_array_equal(corrupted["targets_loss_mask"][padding], 0)
    np.testing.assert_array_equal(corrupted["inputs"][padding], 7)

  def test_pad_valued_source_token_remains_valid(self):
    clean = PadOrTrimToMaxLength(
        max_length=4,
        pad_id=7,
        config=SimpleNamespace(training_objective="block_diffusion"),
    ).map(
        {
            "inputs": np.asarray([11, 7], dtype=np.int32),
            "targets": np.asarray([11, 7], dtype=np.int32),
        }
    )

    np.testing.assert_array_equal(clean["inputs"], [11, 7, 7, 7])
    np.testing.assert_array_equal(clean["inputs_segmentation"], [1, 1, 0, 0])
    np.testing.assert_array_equal(clean["targets_segmentation"], [1, 1, 0, 0])

  def test_causal_padding_preserves_legacy_metadata_pad_value(self):
    clean = PadOrTrimToMaxLength(
        max_length=4,
        pad_id=7,
        config=SimpleNamespace(training_objective="causal_lm"),
    ).map(
        {
            "inputs": np.asarray([11, 7], dtype=np.int32),
            "targets": np.asarray([11, 7], dtype=np.int32),
        }
    )

    np.testing.assert_array_equal(clean["inputs_segmentation"], [1, 0, 7, 7])
    np.testing.assert_array_equal(clean["targets_segmentation"], [1, 0, 7, 7])
    np.testing.assert_array_equal(clean["inputs_position"], [0, 1, 7, 7])
    np.testing.assert_array_equal(clean["targets_position"], [0, 1, 7, 7])

  def test_corruption_rejects_mismatched_batch_shapes(self):
    with self.assertRaisesRegex(ValueError, "must have identical shapes"):
      BlockDiffusionCorruption(block_size=4, mask_id=99).random_map(
          {
              "inputs": np.asarray([11, 12], dtype=np.int32),
              "targets": np.asarray([11, 12, 13], dtype=np.int32),
              "targets_segmentation": np.ones(2, dtype=np.int32),
          },
          np.random.default_rng(0),
      )


class BlockDiffusionSFTInputTest(unittest.TestCase):
  """Checks completion roles remain separate from corruption and validity."""

  def _prepared_batch(self):
    """Builds a block-aligned conversation with two completion spans."""
    clean = SFTPromptMasking(
        text_column_name="messages",
        completion_only=True,
        max_target_length=8,
        unk_id=0,
        training_objective="block_diffusion",
    ).map(
        {
            "messages": [[11, 12], [21, 22], [31], [41]],
            "is_prompt": [True, False, True, False],
        }
    )
    return PadOrTrimToMaxLength(
        max_length=8,
        pad_id=7,
        config=SimpleNamespace(training_objective="block_diffusion"),
    ).map(clean)

  def test_role_mask_preserves_clean_targets_and_padding(self):
    batch = self._prepared_batch()

    np.testing.assert_array_equal(batch["inputs"], batch["targets"])
    np.testing.assert_array_equal(batch["completion_mask"], [0, 0, 1, 1, 0, 1, 0, 0])
    np.testing.assert_array_equal(batch["targets_segmentation"], [1, 1, 1, 1, 1, 1, 0, 0])
    self.assertNotIn("completion_mask_segmentation", batch)
    self.assertNotIn("completion_mask_position", batch)

  def test_prompt_masking_rejects_unsupported_objective(self):
    with self.assertRaisesRegex(ValueError, "Unsupported training objective"):
      SFTPromptMasking(
          text_column_name="messages",
          completion_only=True,
          max_target_length=8,
          training_objective="unsupported",
      )

  def test_completion_only_corruption_never_supervises_prompt(self):
    batch = self._prepared_batch()
    output = BlockDiffusionCorruption(
        block_size=4,
        mask_id=99,
        min_noise=1.0,
        completion_only=True,
        axis=0,
    ).random_map(batch, np.random.default_rng(0))

    completion = batch["completion_mask"] != 0
    self.assertFalse(output["corruption_mask"][~completion].any())
    self.assertFalse(output["targets_loss_mask"][~completion].any())
    np.testing.assert_array_equal(output["targets"], batch["targets"])

  def test_completion_only_corruption_requires_role_mask(self):
    batch = self._prepared_batch()
    del batch["completion_mask"]

    with self.assertRaisesRegex(ValueError, "explicit completion_mask"):
      BlockDiffusionCorruption(
          block_size=4,
          mask_id=99,
          completion_only=True,
          axis=0,
      ).random_map(batch, np.random.default_rng(0))

  def test_completion_only_corruption_rejects_none_role_mask(self):
    batch = self._prepared_batch()
    batch["completion_mask"] = None

    with self.assertRaisesRegex(ValueError, "non-None completion_mask"):
      BlockDiffusionCorruption(
          block_size=4,
          mask_id=99,
          completion_only=True,
          axis=0,
      ).random_map(batch, np.random.default_rng(0))

  def test_completion_only_corruption_rejects_mismatched_role_mask_shape(self):
    batch = self._prepared_batch()
    batch["completion_mask"] = batch["completion_mask"][:-1]

    with self.assertRaisesRegex(ValueError, "completion_mask must match inputs shape"):
      BlockDiffusionCorruption(
          block_size=4,
          mask_id=99,
          completion_only=True,
          axis=0,
      ).random_map(batch, np.random.default_rng(0))

  def test_completion_only_corruption_rejects_role_mask_on_padding(self):
    batch = self._prepared_batch()
    batch["completion_mask"][6] = 1

    with self.assertRaisesRegex(ValueError, "subset of valid target positions"):
      BlockDiffusionCorruption(
          block_size=4,
          mask_id=99,
          completion_only=True,
          axis=0,
      ).random_map(batch, np.random.default_rng(0))

  def test_completion_only_corruption_rejects_future_prompt_in_block(self):
    batch = self._prepared_batch()
    batch["completion_mask"] = np.asarray([0, 0, 1, 1, 1, 0, 0, 0], dtype=np.int32)

    with self.assertRaisesRegex(ValueError, "prompt token after a completion token"):
      BlockDiffusionCorruption(
          block_size=4,
          mask_id=99,
          completion_only=True,
          axis=0,
      ).random_map(batch, np.random.default_rng(0))

  def test_full_token_corruption_treats_none_role_mask_as_absent(self):
    batch = self._prepared_batch()
    batch["completion_mask"] = None

    output = BlockDiffusionCorruption(
        block_size=4,
        mask_id=99,
        min_noise=1.0,
        axis=0,
    ).random_map(batch, np.random.default_rng(0))

    self.assertTrue(output["corruption_mask"][:6].all())
    self.assertFalse(output["corruption_mask"][6:].any())

  def test_causal_sft_contract_is_unchanged(self):
    batch = SFTPromptMasking(
        text_column_name="messages",
        completion_only=True,
        max_target_length=4,
        unk_id=0,
    ).map({"messages": [[11, 12], [21, 22]], "is_prompt": [True, False]})

    np.testing.assert_array_equal(batch["inputs"], [11, 12, 21, 22])
    np.testing.assert_array_equal(batch["targets"], [0, 0, 21, 22])
    self.assertNotIn("completion_mask", batch)


class ComputeFileShardingNormalCaseTest(unittest.TestCase):
  """file_count >= host_count: disjoint file subsets, no row sharding."""

  def test_even_split(self):
    # 8 files, 4 hosts → interleaved assignment, 2 files each
    file_slice, files_per_host, _ = compute_file_sharding(8, host_index=0, host_count=4)
    self.assertEqual(list(range(8)[file_slice]), [0, 4])
    self.assertEqual(files_per_host, 2)

    file_slice, files_per_host, _ = compute_file_sharding(8, host_index=1, host_count=4)
    self.assertEqual(list(range(8)[file_slice]), [1, 5])
    self.assertEqual(files_per_host, 2)

    file_slice, files_per_host, _ = compute_file_sharding(8, host_index=2, host_count=4)
    self.assertEqual(list(range(8)[file_slice]), [2, 6])
    self.assertEqual(files_per_host, 2)

    file_slice, files_per_host, _ = compute_file_sharding(8, host_index=3, host_count=4)
    self.assertEqual(list(range(8)[file_slice]), [3, 7])
    self.assertEqual(files_per_host, 2)

  def test_uneven_split(self):
    # 5 files, 4 hosts → host 0 gets an extra file
    file_slice, _, _ = compute_file_sharding(5, host_index=0, host_count=4)
    self.assertEqual(list(range(5)[file_slice]), [0, 4])

    file_slice, _, _ = compute_file_sharding(5, host_index=1, host_count=4)
    self.assertEqual(list(range(5)[file_slice]), [1])

    file_slice, _, _ = compute_file_sharding(5, host_index=2, host_count=4)
    self.assertEqual(list(range(5)[file_slice]), [2])

    file_slice, _, _ = compute_file_sharding(5, host_index=3, host_count=4)
    self.assertEqual(list(range(5)[file_slice]), [3])

  def test_single_host_gets_all_files(self):
    file_slice, files_per_host, _ = compute_file_sharding(8, host_index=0, host_count=1)
    self.assertEqual(list(range(8)[file_slice]), [0, 1, 2, 3, 4, 5, 6, 7])
    self.assertEqual(files_per_host, 8)

  def test_no_row_shard_in_normal_case(self):
    for host_index in range(4):
      _, _, row_shard = compute_file_sharding(8, host_index, host_count=4)
      self.assertIsNone(row_shard)


class ComputeFileShardingUndersizedCaseTest(unittest.TestCase):
  """file_count < host_count: multiple hosts share a file, split by row."""

  def test_single_file_four_hosts(self):
    # All 4 hosts read the same file, each gets a quarter of the rows
    _, _, row_shard = compute_file_sharding(1, host_index=0, host_count=4)
    self.assertEqual(row_shard, (0, 4))  # row index 0 of 4

    _, _, row_shard = compute_file_sharding(1, host_index=1, host_count=4)
    self.assertEqual(row_shard, (1, 4))  # row index 1 of 4

    _, _, row_shard = compute_file_sharding(1, host_index=2, host_count=4)
    self.assertEqual(row_shard, (2, 4))  # row index 2 of 4

    _, _, row_shard = compute_file_sharding(1, host_index=3, host_count=4)
    self.assertEqual(row_shard, (3, 4))  # row index 3 of 4

  def test_three_files_eight_hosts(self):
    # 8 hosts round-robin across 3 files:
    # hosts 0,3,6 → file 0 (3 readers); hosts 1,4,7 → file 1 (3 readers); hosts 2,5 → file 2 (2 readers)
    expected = {
        # host_index: (file_indices, row_shard)
        0: ([0], (0, 3)),
        1: ([1], (0, 3)),
        2: ([2], (0, 2)),
        3: ([0], (1, 3)),
        4: ([1], (1, 3)),
        5: ([2], (1, 2)),
        6: ([0], (2, 3)),
        7: ([1], (2, 3)),
    }
    for host_index, (exp_files, exp_row_shard) in expected.items():
      file_slice, _, row_shard = compute_file_sharding(3, host_index, host_count=8)
      self.assertEqual(list(range(3)[file_slice]), exp_files, f"host {host_index} file assignment")
      self.assertEqual(row_shard, exp_row_shard, f"host {host_index} row shard")

  def test_no_row_shard_when_only_one_reader(self):
    # 2 files, 3 hosts: file 1 has only one reader (host 1) → no row split needed
    _, _, row_shard = compute_file_sharding(2, host_index=1, host_count=3)
    self.assertIsNone(row_shard)


class GenerateDocSegmentIdsTest(unittest.TestCase):
  """Direct tests for mmap EOD-aware segmentation."""

  def test_reset_attention_mask_keeps_eod_in_previous_segment(self):
    transform = input_pipeline_utils.GenerateDocSegmentIds(eod_id=99, reset_attention_mask=True)
    result = transform.map({"inputs": np.array([10, 99, 20, 21, 99, 30], dtype=np.int32)})

    np.testing.assert_array_equal(result["inputs_segmentation"], np.array([1, 1, 2, 2, 2, 3], dtype=np.int32))
    np.testing.assert_array_equal(result["inputs_position"], np.array([0, 1, 0, 1, 2, 0], dtype=np.int32))

  def test_no_attention_reset_can_mask_eod_loss(self):
    transform = input_pipeline_utils.GenerateDocSegmentIds(
        eod_id=99,
        reset_attention_mask=False,
        eod_mask_loss=True,
    )
    result = transform.map({"targets": np.array([10, 99, 20, 99], dtype=np.int32)})

    np.testing.assert_array_equal(result["targets_segmentation"], np.array([1, 0, 1, 0], dtype=np.int32))
    np.testing.assert_array_equal(result["targets_position"], np.array([0, 1, 2, 3], dtype=np.int32))

  def test_short_eod_segments_are_merged(self):
    transform = input_pipeline_utils.GenerateDocSegmentIds(
        eod_id=99,
        reset_attention_mask=True,
        min_segment_length=3,
    )
    result = transform.map({"inputs": np.array([10, 99, 20, 99, 30, 31, 32], dtype=np.int32)})

    np.testing.assert_array_equal(result["inputs_segmentation"], np.array([1, 1, 1, 1, 2, 2, 2], dtype=np.int32))
    np.testing.assert_array_equal(result["inputs_position"], np.array([0, 1, 2, 3, 0, 1, 2], dtype=np.int32))

  def test_empty_columns_get_empty_annotations(self):
    transform = input_pipeline_utils.GenerateDocSegmentIds(eod_id=99)
    result = transform.map({"inputs": np.array([], dtype=np.int32)})

    self.assertEqual(result["inputs_segmentation"].shape, (0,))
    self.assertEqual(result["inputs_position"].shape, (0,))


class MegatronSplitInputsTargetsTest(unittest.TestCase):
  """Direct tests for mmap_npy L+1 sample splitting."""

  def test_split_preserves_final_real_target_and_positions(self):
    transform = input_pipeline_utils.MegatronSplitInputsTargets(eod_id=99)
    result = transform.map({"text": np.array([10, 99, 20, 21, 99, 30], dtype=np.int32)})

    np.testing.assert_array_equal(result["inputs"], np.array([10, 99, 20, 21, 99], dtype=np.int32))
    np.testing.assert_array_equal(result["targets"], np.array([99, 20, 21, 99, 30], dtype=np.int32))
    np.testing.assert_array_equal(result["inputs_segmentation"], np.array([1, 1, 2, 2, 2], dtype=np.int32))
    np.testing.assert_array_equal(result["targets_segmentation"], np.ones(5, dtype=np.int32))
    np.testing.assert_array_equal(result["inputs_position"], np.array([0, 1, 0, 1, 2], dtype=np.int32))
    np.testing.assert_array_equal(result["targets_position"], result["inputs_position"])

  def test_eod_mask_loss_masks_by_input_token(self):
    transform = input_pipeline_utils.MegatronSplitInputsTargets(eod_id=99, eod_mask_loss=True)
    result = transform.map({"text": np.array([10, 99, 20, 99, 30], dtype=np.int32)})

    np.testing.assert_array_equal(result["targets_segmentation"], np.array([1, 0, 1, 0], dtype=np.int32))

  def test_no_attnmask_dataset_id_disables_reset_for_that_sample(self):
    transform = input_pipeline_utils.MegatronSplitInputsTargets(
        eod_id=99,
        reset_attention_mask=True,
        no_attnmask_dataset_ids={7},
    )
    result = transform.map({"text": np.array([10, 99, 20, 30], dtype=np.int32), "dataset_id": np.int32(7)})

    np.testing.assert_array_equal(result["inputs_segmentation"], np.ones(3, dtype=np.int32))
    np.testing.assert_array_equal(result["inputs_position"], np.array([0, 1, 2], dtype=np.int32))

  def test_short_segments_are_merged_after_split(self):
    transform = input_pipeline_utils.MegatronSplitInputsTargets(
        eod_id=99,
        reset_attention_mask=True,
        min_segment_length=3,
    )
    result = transform.map({"text": np.array([10, 99, 20, 99, 30, 31, 32, 40], dtype=np.int32)})

    np.testing.assert_array_equal(result["inputs_segmentation"], np.array([1, 1, 1, 1, 2, 2, 2], dtype=np.int32))
    np.testing.assert_array_equal(result["inputs_position"], np.array([0, 1, 2, 3, 0, 1, 2], dtype=np.int32))


def _cfg(reset_attention_mask: bool, divisor: int, max_target_length: int = 4096):
  return SimpleNamespace(
      reset_attention_mask=reset_attention_mask,
      packing_max_segments_per_sample=divisor,
      max_target_length=max_target_length,
  )


class TestMegatronMinSegmentLength:
  """``megatron_min_segment_length`` returns ``max_target_length // divisor`` only when merging is active."""

  def test_default_divisor_matches_prior_hardcoded_25(self):
    # Prior behavior used a hardcoded 25; the default config value preserves that.
    cfg = _cfg(reset_attention_mask=True, divisor=25, max_target_length=4096)
    assert megatron_min_segment_length(cfg) == 4096 // 25

  @pytest.mark.parametrize(
      "divisor,max_target_length,expected",
      [
          (50, 4096, 4096 // 50),
          (10, 8192, 8192 // 10),
          (1, 4096, 4096),
          (100, 4097, 4097 // 100),  # integer division (truncates)
      ],
  )
  def test_custom_divisor(self, divisor, max_target_length, expected):
    cfg = _cfg(reset_attention_mask=True, divisor=divisor, max_target_length=max_target_length)
    assert megatron_min_segment_length(cfg) == expected

  @pytest.mark.parametrize("divisor", [0, -1, -25])
  def test_non_positive_divisor_disables_merging(self, divisor):
    cfg = _cfg(reset_attention_mask=True, divisor=divisor)
    assert megatron_min_segment_length(cfg) == 0

  @pytest.mark.parametrize("divisor", [0, 25, 50])
  def test_reset_attention_mask_false_returns_zero(self, divisor):
    # reset_attention_mask=False short-circuits regardless of divisor.
    cfg = _cfg(reset_attention_mask=False, divisor=divisor)
    assert megatron_min_segment_length(cfg) == 0


class MegatronSplitDatasetIdTest(unittest.TestCase):

  def _element(self, with_id=True):
    el = {"text": np.arange(9, dtype=np.int32)}  # seq_len = 8 after split
    if with_id:
      el["dataset_id"] = np.int32(3)
    return el

  def test_emits_per_token_dataset_id_when_enabled(self):
    t = MegatronSplitInputsTargets(eod_id=0, emit_dataset_id=True)
    result = t.map(self._element())
    self.assertIn("dataset_id", result)
    self.assertEqual(result["dataset_id"].shape, (8,))
    self.assertTrue(np.all(result["dataset_id"] == 3))
    self.assertEqual(result["dataset_id"].dtype, np.int32)

  def test_omits_dataset_id_when_disabled(self):
    t = MegatronSplitInputsTargets(eod_id=0, emit_dataset_id=False)
    self.assertNotIn("dataset_id", t.map(self._element()))

  def test_omits_when_element_has_no_dataset_id(self):
    t = MegatronSplitInputsTargets(eod_id=0, emit_dataset_id=True)
    self.assertNotIn("dataset_id", t.map(self._element(with_id=False)))


class PadOrTrimToMaxLengthMultimodalTest(unittest.TestCase):
  """Unit tests for PadOrTrimToMaxLength image padding behaviors."""

  def test_qwen_vision_padding_bypass_and_validation(self):
    dummy_output = mm_utils.PreprocessorOutput(pixel_values=np.zeros((1, 3, 224, 224)), num_images=1)

    # Registered Qwen vision models bypass image padding
    for vb in ["qwen3_vl", "qwen3_omni", "qwen3_5"]:
      transform = PadOrTrimToMaxLength(
          max_length=128, pad_id=0, config=SimpleNamespace(vision_encoder_block=vb, use_multimodal=True)
      )
      self.assertIs(transform._pad_image_and_mask(dummy_output), dummy_output)  # pylint: disable=protected-access

    # Unregistered Qwen model raises ValueError when use_multimodal=True
    unreg_transform = PadOrTrimToMaxLength(
        max_length=128,
        pad_id=0,
        config=SimpleNamespace(vision_encoder_block="unregistered", model_name="qwen3-future", use_multimodal=True),
    )
    with self.assertRaisesRegex(ValueError, "registered in `PadOrTrimToMaxLength`"):
      unreg_transform._pad_image_and_mask(dummy_output)  # pylint: disable=protected-access

    # Text-only Qwen model (use_multimodal=False) bypasses error and returns preprocessed_image
    text_transform = PadOrTrimToMaxLength(
        max_length=128,
        pad_id=0,
        config=SimpleNamespace(vision_encoder_block=None, model_name="qwen3-0.6b", use_multimodal=False),
    )
    self.assertIs(text_transform._pad_image_and_mask(dummy_output), dummy_output)  # pylint: disable=protected-access

    # None pixel_values raises ValueError
    with self.assertRaisesRegex(ValueError, "must have pixel_values"):
      unreg_transform._pad_image_and_mask(mm_utils.PreprocessorOutput(pixel_values=None))  # pylint: disable=protected-access


class FixPadTokenIfNeededTest(unittest.TestCase):
  """Tests for fix_pad_token_if_needed and SFT completion EOS loss masking."""

  def test_remaps_ds4_pad_token_via_get_vocab(self):
    vocab = {"<｜begin▁of▁sentence｜>": 0, "<｜end▁of▁sentence｜>": 1, "<｜▁pad▁｜>": 2}

    class _DummyTokenizer:
      """Dummy tokenizer with get_vocab."""

      def __init__(self):
        self._pad_token = "<｜end▁of▁sentence｜>"
        self.pad_token_id = 1
        self.eos_token_id = 1

      @property
      def pad_token(self):
        return self._pad_token

      @pad_token.setter
      def pad_token(self, value):
        self._pad_token = value
        self.pad_token_id = vocab[value]

      def get_vocab(self):
        return vocab

    tok = _DummyTokenizer()
    self.assertTrue(input_pipeline_utils.fix_pad_token_if_needed(tok))
    self.assertEqual(tok.pad_token, "<｜▁pad▁｜>")
    self.assertEqual(tok.pad_token_id, 2)
    self.assertEqual(tok.eos_token_id, 1)

  def test_remaps_ds4_pad_token_via_convert_tokens_to_ids(self):
    vocab = {"<｜begin▁of▁sentence｜>": 0, "<｜end▁of▁sentence｜>": 1, "<｜▁pad▁｜>": 2}

    class _DummyTokenizerNoGetVocab:
      """Dummy tokenizer with convert_tokens_to_ids only."""

      def __init__(self):
        self._pad_token = "<｜end▁of▁sentence｜>"
        self.pad_token_id = 1
        self.eos_token_id = 1

      @property
      def pad_token(self):
        return self._pad_token

      @pad_token.setter
      def pad_token(self, value):
        self._pad_token = value
        self.pad_token_id = vocab[value]

      def convert_tokens_to_ids(self, token):
        return vocab.get(token)

    tok = _DummyTokenizerNoGetVocab()
    self.assertTrue(input_pipeline_utils.fix_pad_token_if_needed(tok))
    self.assertEqual(tok.pad_token, "<｜▁pad▁｜>")
    self.assertEqual(tok.pad_token_id, 2)

  def test_tokenizer_without_ds4_pad_token_is_unchanged(self):
    tok_pad_equals_eos = types.SimpleNamespace(
        pad_token="<eos>",
        pad_token_id=1,
        eos_token="<eos>",
        eos_token_id=1,
        get_vocab=lambda: {"<bos>": 0, "<eos>": 1, "hello": 2},
    )
    self.assertFalse(input_pipeline_utils.fix_pad_token_if_needed(tok_pad_equals_eos))
    self.assertEqual(tok_pad_equals_eos.pad_token, "<eos>")
    self.assertEqual(tok_pad_equals_eos.pad_token_id, 1)

    tok_standard = types.SimpleNamespace(
        pad_token="<pad>",
        pad_token_id=0,
        eos_token="<eos>",
        eos_token_id=1,
        get_vocab=lambda: {"<pad>": 0, "<eos>": 1, "<｜▁pad▁｜>": 2},
    )
    self.assertFalse(input_pipeline_utils.fix_pad_token_if_needed(tok_standard))
    self.assertEqual(tok_standard.pad_token, "<pad>")
    self.assertEqual(tok_standard.pad_token_id, 0)

    tok_unk_fallback = types.SimpleNamespace(
        pad_token="<eos>",
        pad_token_id=1,
        eos_token="<eos>",
        eos_token_id=1,
        unk_token_id=0,
        convert_tokens_to_ids=lambda _tok: 0,
    )
    self.assertFalse(input_pipeline_utils.fix_pad_token_if_needed(tok_unk_fallback))
    self.assertEqual(tok_unk_fallback.pad_token, "<eos>")
    self.assertEqual(tok_unk_fallback.pad_token_id, 1)

  def test_completion_eos_is_weighted_only_when_pad_differs_from_eos(self):
    # Prompt [BOS=0, 10, 11], completion [20, 21, EOS=1].
    example = {"text": [[0, 10, 11], [20, 21, 1]], "is_prompt": [True, False]}
    weighted_eos = {}
    for pad_id in (1, 2):
      masked = input_pipeline_utils.SFTPromptMasking(
          text_column_name="text", completion_only=True, max_target_length=8, unk_id=pad_id
      ).map(dict(example))
      masked["targets_segmentation"] = np.ones_like(masked["targets"])
      shifted = input_pipeline_utils.ShiftData(ignored_ids=[pad_id, 0], axis=0).map(masked)
      weighted_eos[pad_id] = int(((shifted["targets"] == 1) & (shifted["targets_segmentation"] != 0)).sum())
    # pad_id == eos_id drops the completion EOS from the loss; the remapped pad id keeps it.
    self.assertEqual(weighted_eos, {1: 0, 2: 1})


class GetDataloadingShardTest(unittest.TestCase):
  """Tests for input_pipeline_utils.get_dataloading_shard."""

  def _shard(self, process_index, process_indices, replicas=1, replica=0, **kwargs):
    config = SimpleNamespace(num_data_replicas_per_process=replicas, data_replica_index=replica)
    with mock.patch.object(input_pipeline_utils.jax, "process_index", return_value=process_index):
      return input_pipeline_utils.get_dataloading_shard(config, process_indices, **kwargs)

  def test_one_replica_matches_host_position(self):
    self.assertEqual(self._shard(5, [1, 3, 5, 7]), (2, 4))

  def test_replicas_split_the_host_shard(self):
    shards = {self._shard(p, [0, 1], replicas=2, replica=r) for p in (0, 1) for r in (0, 1)}
    self.assertEqual(shards, {(0, 4), (1, 4), (2, 4), (3, 4)})

  def test_multiple_shards_per_host(self):
    self.assertEqual(self._shard(1, [0, 1], replicas=2, replica=1, shard_offset=1, shards_per_host=3), (7, 12))

  def test_config_without_replica_fields_loads_one_replica(self):
    with mock.patch.object(input_pipeline_utils.jax, "process_index", return_value=3):
      self.assertEqual(input_pipeline_utils.get_dataloading_shard(SimpleNamespace(), [1, 3]), (1, 2))

  def test_rejects_replica_index_out_of_range(self):
    for replicas, replica in ((2, 2), (2, -1), (0, 0)):
      with self.subTest(replicas=replicas, replica=replica), self.assertRaisesRegex(ValueError, "data_replica_index"):
        self._shard(0, [0], replicas=replicas, replica=replica)

  def test_all_replicas_batch_size(self):
    config = SimpleNamespace(num_data_replicas_per_process=4, data_replica_index=1)
    self.assertEqual(input_pipeline_utils.get_all_replicas_batch_size(config, 6), 24)
    self.assertEqual(input_pipeline_utils.get_all_replicas_batch_size(SimpleNamespace(), 6), 6)

  def test_loading_host_shard_is_the_data_shard_without_the_replica_split(self):
    with mock.patch.object(input_pipeline_utils.jax, "process_index", return_value=5):
      self.assertEqual(input_pipeline_utils.get_loading_host_shard([1, 3, 5, 7]), (2, 4))
      self.assertEqual(input_pipeline_utils.get_loading_host_shard([5], shard_offset=2, shards_per_host=3), (2, 3))
    for replicas in (1, 2):
      for replica in range(replicas):
        with self.subTest(replicas=replicas, replica=replica):
          with mock.patch.object(input_pipeline_utils.jax, "process_index", return_value=3):
            host_shard, host_count = input_pipeline_utils.get_loading_host_shard([1, 3], 1, 2)
          self.assertEqual(
              self._shard(3, [1, 3], replicas=replicas, replica=replica, shard_offset=1, shards_per_host=2),
              (host_shard * replicas + replica, host_count * replicas),
          )


class ShiftContiguityTest(unittest.TestCase):
  """Tests that shift_left, shift_right, and ShiftData return C-contiguous arrays."""

  def test_shift_left_c_contiguous_and_values(self):
    x = np.arange(2 * 5, dtype=np.int32).reshape(2, 5)
    out = input_pipeline_utils.shift_left(x, pad_id=99, axis=1)
    self.assertTrue(out.flags.c_contiguous)
    self.assertEqual(out.dtype, np.int32)
    np.testing.assert_array_equal(out, [[1, 2, 3, 4, 99], [6, 7, 8, 9, 99]])

    out_neg_axis = input_pipeline_utils.shift_left(x, pad_id=99, axis=-1)
    self.assertTrue(out_neg_axis.flags.c_contiguous)
    np.testing.assert_array_equal(out_neg_axis, out)

    out_axis0 = input_pipeline_utils.shift_left(x, pad_id=0, axis=0)
    self.assertTrue(out_axis0.flags.c_contiguous)
    np.testing.assert_array_equal(out_axis0, [[5, 6, 7, 8, 9], [0, 0, 0, 0, 0]])

    # Fortran-ordered and non-contiguous strided inputs must still yield C-contiguous outputs.
    x_fortran = np.asfortranarray(x)
    out_f = input_pipeline_utils.shift_left(x_fortran, pad_id=7, axis=1)
    self.assertTrue(out_f.flags.c_contiguous)
    np.testing.assert_array_equal(out_f, [[1, 2, 3, 4, 7], [6, 7, 8, 9, 7]])

    x_strided = np.arange(2 * 10, dtype=np.int32).reshape(2, 10)[:, ::2]
    self.assertFalse(x_strided.flags.c_contiguous)
    out_strided = input_pipeline_utils.shift_left(x_strided, pad_id=7, axis=1)
    self.assertTrue(out_strided.flags.c_contiguous)
    np.testing.assert_array_equal(out_strided, [[2, 4, 6, 8, 7], [12, 14, 16, 18, 7]])

    # Edge cases: length-1 and empty axes.
    out_len1 = input_pipeline_utils.shift_left(np.array([[42]], dtype=np.int32), pad_id=0, axis=1)
    self.assertTrue(out_len1.flags.c_contiguous)
    np.testing.assert_array_equal(out_len1, [[0]])

    out_empty = input_pipeline_utils.shift_left(np.empty((2, 0), dtype=np.int32), pad_id=0, axis=1)
    self.assertTrue(out_empty.flags.c_contiguous)
    self.assertEqual(out_empty.shape, (2, 0))

  def test_shift_right_c_contiguous_and_values(self):
    x = np.arange(1, 2 * 5 + 1, dtype=np.int32).reshape(2, 5)
    out = input_pipeline_utils.shift_right(x, axis=1)
    self.assertTrue(out.flags.c_contiguous)
    self.assertEqual(out.dtype, np.int32)
    np.testing.assert_array_equal(out, [[0, 1, 2, 3, 4], [0, 6, 7, 8, 9]])

    x_fortran = np.asfortranarray(x)
    out_f = input_pipeline_utils.shift_right(x_fortran, axis=-1)
    self.assertTrue(out_f.flags.c_contiguous)
    np.testing.assert_array_equal(out_f, out)

    x_strided = np.arange(1, 2 * 10 + 1, dtype=np.int32).reshape(2, 10)[:, ::2]
    self.assertFalse(x_strided.flags.c_contiguous)
    out_strided = input_pipeline_utils.shift_right(x_strided, axis=1)
    self.assertTrue(out_strided.flags.c_contiguous)
    np.testing.assert_array_equal(out_strided, [[0, 1, 3, 5, 7], [0, 11, 13, 15, 17]])

    out_len1 = input_pipeline_utils.shift_right(np.array([[42]], dtype=np.int32), axis=1)
    self.assertTrue(out_len1.flags.c_contiguous)
    np.testing.assert_array_equal(out_len1, [[0]])

    out_empty = input_pipeline_utils.shift_right(np.empty((2, 0), dtype=np.int32), axis=1)
    self.assertTrue(out_empty.flags.c_contiguous)
    self.assertEqual(out_empty.shape, (2, 0))

  def test_shift_returns_base_ndarray_for_subclass_input(self):
    class _ArraySubclass(np.ndarray):
      pass

    x = np.arange(8, dtype=np.int32).reshape(2, 4).view(_ArraySubclass)
    out_left = input_pipeline_utils.shift_left(x, pad_id=0, axis=1)
    out_right = input_pipeline_utils.shift_right(x, axis=1)
    self.assertIs(type(out_left), np.ndarray)
    self.assertIs(type(out_right), np.ndarray)
    self.assertTrue(out_left.flags.c_contiguous)
    self.assertTrue(out_right.flags.c_contiguous)

  def test_shift_data_all_outputs_eligible_for_grain_shm(self):
    import sys  # pylint: disable=import-outside-toplevel
    import grain.python  # pylint: disable=import-outside-toplevel

    shm_cls = grain.python.SharedMemoryArray
    shared_memory_array = sys.modules[shm_cls.__module__]

    tokens = np.arange(1, 8 * 64 + 1, dtype=np.int32).reshape(8, 64)
    ones = np.ones((8, 64), dtype=np.int32)
    pos = np.broadcast_to(np.arange(64, dtype=np.int32), (8, 64)).copy()
    batch = {
        "inputs": tokens.copy(),
        "inputs_position": pos.copy(),
        "inputs_segmentation": ones.copy(),
        "targets": tokens.copy(),
        "targets_position": pos.copy(),
        "targets_segmentation": ones.copy(),
    }
    shifted = input_pipeline_utils.ShiftData(ignored_ids=[0], axis=1).map(batch)
    for key, arr in shifted.items():
      self.assertTrue(arr.flags.c_contiguous, f"{key} is not C-contiguous")

    # 1D pre-batch path (axis=0, used by ElasticIterator pipelines) must also be C-contiguous.
    one_d_batch = {
        "inputs": np.arange(1, 65, dtype=np.int32),
        "inputs_position": np.arange(64, dtype=np.int32),
        "inputs_segmentation": np.ones(64, dtype=np.int32),
        "targets": np.arange(1, 65, dtype=np.int32),
        "targets_position": np.arange(64, dtype=np.int32),
        "targets_segmentation": np.ones(64, dtype=np.int32),
    }
    shifted_1d = input_pipeline_utils.ShiftData(ignored_ids=[0], axis=0).map(one_d_batch)
    for key, arr in shifted_1d.items():
      self.assertTrue(arr.flags.c_contiguous, f"1D {key} is not C-contiguous")

    shm_batch = shared_memory_array.copy_to_shm(shifted, min_size=1)
    try:
      for key, val in shm_batch.items():
        self.assertIsInstance(
            val,
            shared_memory_array.SharedMemoryArrayMetadata,
            f"{key} bypassed SharedMemoryArray (got {type(val).__name__})",
        )
    finally:
      shared_memory_array.unlink_shm(shm_batch)

  def test_shift_data_mp_prefetch_uses_shm_and_closes_without_pipe_deadlock(self):
    import os  # pylint: disable=import-outside-toplevel
    import subprocess  # pylint: disable=import-outside-toplevel
    import sys  # pylint: disable=import-outside-toplevel
    import tempfile  # pylint: disable=import-outside-toplevel
    import textwrap  # pylint: disable=import-outside-toplevel

    # Run in a clean child interpreter so pytest-xdist execnet workers cannot interfere with
    # Grain's multiprocessing spawn context, and so resource_tracker exit warnings are captured.
    child_code = textwrap.dedent(
        """
        import gc
        import importlib
        import sys
        import time
        from absl import flags
        import grain
        import grain.python
        import numpy as np

        input_pipeline_utils = importlib.import_module(sys.argv[1])


        def _make_large_batch(_idx):
          # Each field is (8, 4096) int32 = 128 KB (> 64 KB Linux anonymous pipe capacity).
          tokens = np.arange(1, 8 * 4096 + 1, dtype=np.int32).reshape(8, 4096)
          ones = np.ones((8, 4096), dtype=np.int32)
          pos = np.broadcast_to(np.arange(4096, dtype=np.int32), (8, 4096)).copy()
          return {
              "inputs": tokens.copy(),
              "inputs_position": pos.copy(),
              "inputs_segmentation": ones.copy(),
              "targets": tokens.copy(),
              "targets_position": pos.copy(),
              "targets_segmentation": ones.copy(),
          }


        def main():
          if not flags.FLAGS.is_parsed():
            flags.FLAGS([sys.argv[0]])

          ds = grain.MapDataset.range(100).map(_make_large_batch)
          ds = ds.map(input_pipeline_utils.ShiftData(ignored_ids=[0], axis=1))
          opts = grain.MultiprocessingOptions(num_workers=1, per_worker_buffer_size=4)
          it = iter(ds.to_iter_dataset().mp_prefetch(opts))
          try:
            batch = next(it)
            for key, val in batch.items():
              assert isinstance(
                  val, grain.python.SharedMemoryArray
              ), f"{key} bypassed /dev/shm after mp_prefetch (got {type(val).__name__})"
            del batch

            shard_it = getattr(it, "_iterators_in_use")[0]
            pp = shard_it._parent
            deadline = time.monotonic() + 5.0
            buffered = None
            try:
              while time.monotonic() < deadline:
                buffered = pp._buffer.qsize()
                if buffered >= 4:
                  break
                time.sleep(0.05)
            except NotImplementedError:
              time.sleep(0.5)
            if buffered is not None:
              assert buffered > 0, "Expected prefetch buffer to contain queued batches before close()"
            worker = pp._prefetch_process

            t0 = time.monotonic()
            it.close()
            elapsed = time.monotonic() - t0
            assert elapsed < 10.0, f"mp_prefetch close() stalled for {elapsed:.2f}s"
            assert worker.exitcode == 0, f"Worker exited with {worker.exitcode}"
          finally:
            it.close()
          gc.collect()
          del_pool = getattr(grain.python.SharedMemoryArray, "_del_thread_pool", None)
          if del_pool is not None:
            del_pool.apply_async(lambda: None).get(timeout=5.0)


        if __name__ == "__main__":
          main()
        """
    )
    env = os.environ.copy()
    pythonpath_entries = [p for p in sys.path if p]
    if env.get("PYTHONPATH"):
      pythonpath_entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(pythonpath_entries))

    with tempfile.TemporaryDirectory() as tmpdir:
      script_path = os.path.join(tmpdir, "run_mp_prefetch_check.py")
      with open(script_path, "w", encoding="utf-8") as f:
        f.write(child_code)
      proc = subprocess.run(
          [sys.executable, script_path, input_pipeline_utils.__name__],
          capture_output=True,
          text=True,
          timeout=45,
          check=False,
          env=env,
      )
    self.assertEqual(
        proc.returncode,
        0,
        f"mp_prefetch child failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
    )
    self.assertNotIn("leaked shared_memory", proc.stderr)


if __name__ == "__main__":
  unittest.main()
