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

"""Tests for Hugging Face data processing."""

import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import os.path
from unittest.mock import MagicMock

import datasets
import grain.python as grain
import jax
from jax.sharding import Mesh
from jax.experimental import mesh_utils

from maxtext.configs import pyconfig
from maxtext.input_pipeline import hf_data_processing
from maxtext.input_pipeline import input_pipeline_interface
from maxtext.input_pipeline import input_pipeline_utils
from maxtext.common.gcloud_stub import is_decoupled
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT
from tests.utils.test_helpers import get_test_config_path, get_test_base_output_directory


class _PadEqualsEosTokenizer:
  """Hugging Face tokenizer stand-in with DeepSeek's pad == eos == 1 and `<｜▁pad▁｜>` at id 2."""

  _VOCAB = {"<｜begin▁of▁sentence｜>": 0, "<｜end▁of▁sentence｜>": 1, "<｜▁pad▁｜>": 2}

  def __init__(self):
    self.chat_template = None
    self.bos_token_id = 0
    self.eos_token_id = 1
    self.unk_token_id = None
    self.pad_token = "<｜end▁of▁sentence｜>"

  @property
  def pad_token_id(self):
    return self._VOCAB[self.pad_token]

  def get_vocab(self):
    return dict(self._VOCAB)


class HfDataProcessingTest(unittest.TestCase):

  @classmethod
  def setUpClass(cls):
    """Initializes the HF dataset config and mesh once per test class."""
    # Built once per class: the train iterator below is cached on the class, so per-test rebuilds were overhead.
    super().setUpClass()
    decoupled = is_decoupled()
    # Note: this test uses gs://max-experiments/ (not gs://runner-maxtext-logs)
    base_output_directory = get_test_base_output_directory(cloud_path="gs://max-experiments/")
    cls.config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        per_device_batch_size=1,
        run_name="test",
        mesh_axes=["data"],
        logical_axis_rules=[["batch", "data"]],
        data_sharding=["data"],
        base_output_directory=base_output_directory,
        dataset_type="hf",
        hf_path="parquet",
        hf_data_dir="",
        hf_train_files=(
            os.path.join(
                "tests",
                "assets",
                "local_datasets",
                "c4_en_dataset_minimal",
                "hf",
                "c4",
                "c4-train-00000-of-01637.parquet",
            )
            if decoupled
            else "gs://maxtext-dataset/hf/c4/c4-train-00000-of-01637.parquet"
        ),
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "qwen3-tokenizer"),
        enable_checkpointing=False,
        # Without this the test inherits max_target_length=2048; the tests only check shapes and determinism.
        # grain_worker_count keeps the base.yml default (1): HFDataSource is stateful, so only a worker
        # subprocess (which gets a fresh copy of it) lets reset() rewind for test_for_loop_repeatable.
        max_target_length=128,
    )
    cls.mesh_shape_1d = (len(jax.devices()),)
    cls.mesh = Mesh(mesh_utils.create_device_mesh(cls.mesh_shape_1d), cls.config.mesh_axes)
    cls.process_indices = input_pipeline_interface.get_process_loading_real_data(
        cls.config.data_sharding,
        cls.config.global_batch_size_to_load,
        cls.config.global_batch_size_to_train_on,
        cls.config.max_target_length,
        cls.mesh,
    )

  @property
  def train_iter(self):
    # pylint: disable=protected-access
    if not hasattr(self.__class__, "_cached_train_iter"):
      self.__class__._cached_train_iter = hf_data_processing.make_hf_train_iterator(
          self.config, self.mesh, self.process_indices
      )
    return self.__class__._cached_train_iter

  def test_train_ds(self):
    expected_shape = [jax.device_count(), self.config.max_target_length]
    # For training we pack multiple short examples in one example.
    # *_position and *_segmentation indicate the boundaries.
    batch = next(self.train_iter)
    self.assertEqual(
        {k: list(v.shape) for k, v in batch.items()},
        {
            "inputs": expected_shape,
            "inputs_position": expected_shape,
            "inputs_segmentation": expected_shape,
            "targets": expected_shape,
            "targets_position": expected_shape,
            "targets_segmentation": expected_shape,
        },
    )

  def test_batch_determinism(self):
    batch1 = next(self.train_iter)
    train_iter = hf_data_processing.make_hf_train_iterator(self.config, self.mesh, self.process_indices)
    batch2 = next(train_iter)
    self.assertTrue((batch1["inputs"] == batch2["inputs"]).all())
    self.assertTrue((batch1["targets"] == batch2["targets"]).all())
    self.assertTrue((batch1["inputs_segmentation"] == batch2["inputs_segmentation"]).all())
    self.assertTrue((batch1["targets_segmentation"] == batch2["targets_segmentation"]).all())
    self.assertTrue((batch1["inputs_position"] == batch2["inputs_position"]).all())
    self.assertTrue((batch1["targets_position"] == batch2["targets_position"]).all())

  def test_for_loop_repeatable(self):
    def get_first_batch(iterator):
      batch = None
      for batch in iterator:
        break
      return batch

    train_batch1 = get_first_batch(self.train_iter)
    train_batch2 = get_first_batch(self.train_iter)
    self.assertTrue((train_batch1["inputs"] == train_batch2["inputs"]).all())  # pytype: disable=unsupported-operands
    self.assertTrue((train_batch1["targets"] == train_batch2["targets"]).all())  # pytype: disable=unsupported-operands

  def test_add_default_prompt_if_missing(self):
    config = MagicMock(default_prompt="")

    # When prompt column is missing, default_prompt is added
    ds = datasets.Dataset.from_dict({"image": [b"img"], "captions": ["a cat"]})
    ds = hf_data_processing.add_default_prompt_if_missing(ds, ["prompt", "captions"], config)
    self.assertEqual(ds[0]["prompt"], "")

    # When prompt column already exists, existing prompt is preserved
    ds_with_prompt = datasets.Dataset.from_dict({"prompt": ["Custom prompt"], "captions": ["a cat"]})
    ds_with_prompt = hf_data_processing.add_default_prompt_if_missing(ds_with_prompt, ["prompt", "captions"], config)
    self.assertEqual(ds_with_prompt[0]["prompt"], "Custom prompt")

    # When streaming IterableDataset is used, default_prompt is added
    iterable_ds = ds.to_iterable_dataset()
    iterable_ds = hf_data_processing.add_default_prompt_if_missing(iterable_ds, ["prompt", "captions"], config)
    first_item = next(iter(iterable_ds))
    self.assertEqual(first_item["prompt"], "")


class TrainingObjectiveTransformTest(unittest.TestCase):
  """Tests the pre-training objective boundary in the HF pipeline."""

  def _block_diffusion_config(self, *, completion_only=False):
    return SimpleNamespace(
        elastic_enabled=False,
        training_objective="block_diffusion",
        causal_block_size=4,
        block_diffusion_mask_id=99,
        block_diffusion_min_noise=0.05,
        block_diffusion_canvas_policy="seed_and_mask",
        block_diffusion_logit_alignment="shifted",
        sft_train_on_completion_only=completion_only,
    )

  def _pipeline_operations(self, config, *, shift):
    """Builds the lightweight non-packing pipeline and returns its operations."""
    dataset = mock.MagicMock()
    dataset.select_columns.return_value = dataset
    tokenizer = SimpleNamespace(pad_token_id=0, unk_token_id=1, bos_token_id=2)
    data_source = [object()]
    dataloader = object()
    iterator = object()
    mesh = SimpleNamespace(size=1)

    with (
        mock.patch.object(hf_data_processing.transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer),
        mock.patch.object(hf_data_processing.input_pipeline_utils, "HFDataSource", return_value=data_source),
        mock.patch.object(hf_data_processing.grain, "DataLoader", return_value=dataloader) as data_loader,
        mock.patch.object(
            hf_data_processing.multihost_dataloading,
            "MultiHostDataLoadIterator",
            return_value=iterator,
        ),
    ):
      result = hf_data_processing.preprocessing_pipeline(
          dataloading_host_index=0,
          dataloading_host_count=1,
          global_mesh=mesh,
          dataset=dataset,
          config=config,
          data_column_names=("text",),
          tokenize=False,
          tokenizer_path="unused",
          hf_access_token=None,
          global_batch_size=1,
          max_target_length=8,
          shuffle=False,
          data_shuffle_seed=0,
          packing=False,
          shift=shift,
          use_dpo=False,
          use_sft=False,
      )

    self.assertIs(result, iterator)
    return data_loader.call_args.kwargs["operations"]

  def test_sft_forwards_model_name_to_apply_chat_template(self):
    dataset = mock.MagicMock()
    dataset.select_columns.return_value = dataset
    dataset.map.return_value = dataset
    dataset.features.keys.return_value = ["messages"]
    tokenizer = SimpleNamespace(pad_token_id=0, unk_token_id=1, bos_token_id=2, chat_template=None)
    config = SimpleNamespace(elastic_enabled=False, training_objective="causal_lm", model_name="deepseek4-1600b")

    with (
        mock.patch.object(hf_data_processing.transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer),
        mock.patch.object(hf_data_processing.data_processing_utils, "validate_and_configure_sft_columns"),
        mock.patch.object(
            hf_data_processing.instruction_data_processing,
            "convert_to_conversational_format",
            return_value=(dataset, ["messages"]),
        ),
        mock.patch.object(hf_data_processing.input_pipeline_utils, "is_conversational", return_value=True),
        mock.patch.object(hf_data_processing.input_pipeline_utils, "HFDataSource", return_value=[object()]),
        mock.patch.object(hf_data_processing.grain, "DataLoader", return_value=object()),
        mock.patch.object(hf_data_processing.multihost_dataloading, "MultiHostDataLoadIterator", return_value=object()),
    ):
      hf_data_processing.preprocessing_pipeline(
          dataloading_host_index=0,
          dataloading_host_count=1,
          global_mesh=SimpleNamespace(size=1),
          dataset=dataset,
          config=config,
          data_column_names=("messages",),
          tokenize=False,
          tokenizer_path="unused",
          hf_access_token=None,
          global_batch_size=1,
          max_target_length=8,
          shuffle=False,
          data_shuffle_seed=0,
          packing=False,
          use_dpo=False,
          use_sft=True,
      )

    chat_template_calls = [
        c for c in dataset.map.call_args_list if c.args and c.args[0] is input_pipeline_utils.apply_chat_template
    ]
    self.assertEqual(len(chat_template_calls), 1)
    self.assertEqual(chat_template_calls[0].kwargs["fn_kwargs"]["model_name"], "deepseek4-1600b")
    self.assertEqual(chat_template_calls[0].kwargs["fn_kwargs"]["label_mode"], "generation_blocks")

  def test_sft_forwards_label_mode_and_warns_when_pad_equals_eos(self):
    dataset = mock.MagicMock()
    dataset.select_columns.return_value = dataset
    dataset.map.return_value = dataset
    dataset.features.keys.return_value = ["messages"]
    # GPT-2 style: pad_token_id is None and unk_token_id == eos_token_id == 50256.
    tokenizer = SimpleNamespace(pad_token_id=None, unk_token_id=50256, bos_token_id=50256, eos_token_id=50256)
    config = SimpleNamespace(elastic_enabled=False, training_objective="causal_lm", sft_label_mode="prefix")

    with (
        mock.patch.object(hf_data_processing.transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer),
        mock.patch.object(hf_data_processing.data_processing_utils, "validate_and_configure_sft_columns"),
        mock.patch.object(
            hf_data_processing.instruction_data_processing,
            "convert_to_conversational_format",
            return_value=(dataset, ["messages"]),
        ),
        mock.patch.object(hf_data_processing.input_pipeline_utils, "is_conversational", return_value=True),
        mock.patch.object(hf_data_processing.input_pipeline_utils, "HFDataSource", return_value=[object()]),
        mock.patch.object(hf_data_processing.grain, "DataLoader", return_value=object()),
        mock.patch.object(hf_data_processing.multihost_dataloading, "MultiHostDataLoadIterator", return_value=object()),
        mock.patch.object(hf_data_processing.max_logging, "warning") as warn_mock,
    ):
      hf_data_processing.preprocessing_pipeline(
          dataloading_host_index=0,
          dataloading_host_count=1,
          global_mesh=SimpleNamespace(size=1),
          dataset=dataset,
          config=config,
          data_column_names=("messages",),
          tokenize=False,
          tokenizer_path="unused",
          hf_access_token=None,
          global_batch_size=1,
          max_target_length=8,
          shuffle=False,
          data_shuffle_seed=0,
          packing=False,
          use_dpo=False,
          use_sft=True,
      )

    chat_template_calls = [
        c for c in dataset.map.call_args_list if c.args and c.args[0] is input_pipeline_utils.apply_chat_template
    ]
    self.assertEqual(chat_template_calls[0].kwargs["fn_kwargs"]["label_mode"], "prefix")
    warn_mock.assert_called_once()

  def test_default_objective_keeps_next_token_shift(self):
    transform = hf_data_processing._get_training_objective_transform(  # pylint: disable=protected-access
        SimpleNamespace(),
        shift=True,
        use_dpo=False,
        use_sft=False,
        packing=False,
        pad_id=0,
        bos_token_id=1,
    )

    self.assertIsInstance(transform, input_pipeline_utils.ShiftData)
    self.assertEqual(transform.ignored_ids, [0, 1])

  def test_shift_data_omits_bos_when_none_or_equal_to_eos(self):
    for eos_token_id, bos_token_id in ((None, None), (100257, 100257)):
      transform = hf_data_processing._get_training_objective_transform(  # pylint: disable=protected-access
          SimpleNamespace(),
          shift=True,
          use_dpo=False,
          use_sft=True,
          packing=True,
          pad_id=0,
          bos_token_id=bos_token_id,
          eos_token_id=eos_token_id,
      )
      self.assertIsInstance(transform, input_pipeline_utils.ShiftData)
      self.assertEqual(transform.ignored_ids, [0])

  def test_bos_equals_eos_does_not_mask_eos_target(self):
    dataset = mock.MagicMock()
    dataset.select_columns.return_value = dataset
    tokenizer = SimpleNamespace(pad_token_id=0, unk_token_id=0, bos_token_id=100257, eos_token_id=100257)
    mesh = SimpleNamespace(size=1)

    with (
        mock.patch.object(hf_data_processing.transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer),
        mock.patch.object(hf_data_processing.input_pipeline_utils, "HFDataSource", return_value=[object()]),
        mock.patch.object(hf_data_processing.grain, "DataLoader", return_value=object()) as data_loader,
        mock.patch.object(
            hf_data_processing.multihost_dataloading,
            "MultiHostDataLoadIterator",
            return_value=object(),
        ),
    ):
      hf_data_processing.preprocessing_pipeline(
          dataloading_host_index=0,
          dataloading_host_count=1,
          global_mesh=mesh,
          dataset=dataset,
          config=SimpleNamespace(elastic_enabled=False, training_objective="causal_lm"),
          data_column_names=("text",),
          tokenize=False,
          tokenizer_path="unused",
          hf_access_token=None,
          global_batch_size=1,
          max_target_length=8,
          shuffle=False,
          data_shuffle_seed=0,
          packing=False,
          shift=True,
          use_dpo=False,
          use_sft=False,
      )

    operations = data_loader.call_args.kwargs["operations"]
    shift_op = next(op for op in operations if isinstance(op, input_pipeline_utils.ShiftData))
    self.assertEqual(shift_op.ignored_ids, [0])
    self.assertNotIn(100257, shift_op.ignored_ids)

  def test_causal_objective_without_shift_has_no_transform(self):
    transform = hf_data_processing._get_training_objective_transform(  # pylint: disable=protected-access
        SimpleNamespace(training_objective="causal_lm"),
        shift=False,
        use_dpo=False,
        use_sft=False,
        packing=False,
        pad_id=0,
        bos_token_id=1,
    )

    self.assertIsNone(transform)

  def test_unknown_objective_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "Unsupported training objective"):
      hf_data_processing._get_training_objective_transform(  # pylint: disable=protected-access
          SimpleNamespace(training_objective="unknown"),
          shift=False,
          use_dpo=False,
          use_sft=False,
          packing=False,
          pad_id=0,
          bos_token_id=1,
      )

  def test_block_diffusion_replaces_next_token_shift(self):
    transform = hf_data_processing._get_training_objective_transform(  # pylint: disable=protected-access
        self._block_diffusion_config(),
        shift=True,
        use_dpo=False,
        use_sft=False,
        packing=False,
        pad_id=0,
        bos_token_id=1,
    )

    self.assertIsInstance(transform, input_pipeline_utils.BlockDiffusionCorruption)
    self.assertEqual(transform.block_size, 4)
    self.assertEqual(transform.mask_id, 99)
    self.assertEqual(transform.min_noise, 0.05)
    self.assertEqual(transform.logit_alignment, "shifted")
    self.assertEqual(transform.canvas_policy, "seed_and_mask")
    self.assertFalse(transform.completion_only)

  def test_preprocessing_pipeline_installs_block_diffusion_transform(self):
    operations = self._pipeline_operations(self._block_diffusion_config(), shift=True)

    self.assertTrue(any(isinstance(operation, input_pipeline_utils.PadOrTrimToMaxLength) for operation in operations))
    self.assertIsInstance(operations[-1], input_pipeline_utils.BlockDiffusionCorruption)

  def test_preprocessing_pipeline_omits_disabled_causal_shift(self):
    operations = self._pipeline_operations(
        SimpleNamespace(elastic_enabled=False, training_objective="causal_lm"),
        shift=False,
    )

    self.assertTrue(any(isinstance(operation, input_pipeline_utils.PadOrTrimToMaxLength) for operation in operations))
    self.assertFalse(
        any(
            isinstance(operation, (input_pipeline_utils.BlockDiffusionCorruption, input_pipeline_utils.ShiftData))
            for operation in operations
        )
    )

  def test_block_diffusion_sft_uses_configured_completion_scope(self):
    for completion_only in (False, True):
      with self.subTest(completion_only=completion_only):
        transform = hf_data_processing._get_training_objective_transform(  # pylint: disable=protected-access
            self._block_diffusion_config(completion_only=completion_only),
            shift=True,
            use_dpo=False,
            use_sft=True,
            packing=False,
            pad_id=0,
            bos_token_id=1,
        )

        self.assertIsInstance(transform, input_pipeline_utils.BlockDiffusionCorruption)
        self.assertEqual(transform.completion_only, completion_only)

  def test_block_diffusion_rejects_packing_and_dpo(self):
    base_args = {
        "shift": True,
        "use_dpo": False,
        "use_sft": False,
        "packing": False,
        "pad_id": 0,
        "bos_token_id": 1,
    }
    cases = (
        ({"packing": True}, "packing=False"),
        ({"use_dpo": True}, "not compatible with DPO"),
    )
    for overrides, expected_message in cases:
      with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, expected_message):
        hf_data_processing._get_training_objective_transform(  # pylint: disable=protected-access
            self._block_diffusion_config(),
            **(base_args | overrides),
        )

  def test_sft_masks_prompts_with_remapped_pad_id(self):
    dataset = mock.MagicMock()
    dataset.select_columns.return_value = dataset
    dataset.map.return_value = dataset
    dataset.features.keys.return_value = ["messages"]
    tokenizer = _PadEqualsEosTokenizer()

    with (
        mock.patch.object(hf_data_processing.transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer),
        mock.patch.object(hf_data_processing.data_processing_utils, "validate_and_configure_sft_columns"),
        mock.patch.object(
            hf_data_processing.instruction_data_processing,
            "convert_to_conversational_format",
            return_value=(dataset, ["messages"]),
        ),
        mock.patch.object(hf_data_processing.input_pipeline_utils, "is_conversational", return_value=True),
        mock.patch.object(hf_data_processing.input_pipeline_utils, "HFDataSource", return_value=[object()]),
        mock.patch.object(hf_data_processing.grain, "DataLoader", return_value=object()) as data_loader,
        mock.patch.object(hf_data_processing.multihost_dataloading, "MultiHostDataLoadIterator", return_value=object()),
    ):
      hf_data_processing.preprocessing_pipeline(
          dataloading_host_index=0,
          dataloading_host_count=1,
          global_mesh=SimpleNamespace(size=1),
          dataset=dataset,
          config=SimpleNamespace(elastic_enabled=False, training_objective="causal_lm"),
          data_column_names=("messages",),
          tokenize=False,
          tokenizer_path="unused",
          hf_access_token=None,
          global_batch_size=1,
          max_target_length=8,
          shuffle=False,
          data_shuffle_seed=0,
          packing=False,
          use_dpo=False,
          use_sft=True,
      )

    operations = data_loader.call_args.kwargs["operations"]
    masking = [op for op in operations if isinstance(op, input_pipeline_utils.SFTPromptMasking)]
    self.assertEqual(len(masking), 1)
    self.assertEqual(masking[0].unk_id, 2)
    pad_ops = [op for op in operations if isinstance(op, input_pipeline_utils.PadOrTrimToMaxLength)]
    self.assertEqual(len(pad_ops), 1)
    self.assertEqual(pad_ops[0].pad_id, 2)


class HfTunixGradientAccumulationBatchSizeTest(unittest.TestCase):
  """Regression tests for HF vision SFT and text pipelines with elastic_enabled and Tunix GA."""

  @staticmethod
  def _vision_sft_batch_size(config, *, global_batch_size, is_eval, devices_per_host=4, process_count=1):
    """Runs vision_sft_preprocessing_pipeline with lightweight mocks and returns (batch_size, prefetch_buffer_size)."""
    dataset = mock.MagicMock()
    dataset.features = ["prompt", "completion", "image"]
    dataset.select_columns.return_value = dataset
    dataset.map.return_value = dataset
    tokenizer = SimpleNamespace(pad_token_id=0, unk_token_id=1, bos_token_id=2)

    with (
        mock.patch.object(hf_data_processing.transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer),
        mock.patch.object(hf_data_processing.mm_processor, "reformatted_prompt_needs_bos", return_value=False),
        mock.patch.object(hf_data_processing.input_pipeline_utils, "HFDataSource", return_value=[object()]),
        mock.patch.object(hf_data_processing.grain, "DataLoader", return_value=object()) as data_loader,
        mock.patch.object(hf_data_processing.multihost_dataloading, "MultiHostDataLoadIterator", return_value=object()),
        mock.patch.object(hf_data_processing.jax, "process_count", return_value=process_count),
        mock.patch.object(hf_data_processing.elastic_utils, "get_devices_per_host", return_value=devices_per_host),
    ):
      hf_data_processing.vision_sft_preprocessing_pipeline(
          dataset=dataset,
          config=config,
          dataloading_host_index=0,
          dataloading_host_count=1,
          global_mesh=SimpleNamespace(size=devices_per_host),
          text_columns=["prompt", "completion"],
          image_column="image",
          global_batch_size=global_batch_size,
          is_eval=is_eval,
      )

    operations = data_loader.call_args.kwargs["operations"]
    batch_op = next(op for op in operations if isinstance(op, grain.Batch))
    read_options = data_loader.call_args.kwargs["read_options"]
    return batch_op.batch_size, read_options.prefetch_buffer_size

  @staticmethod
  def _text_pipeline_batch_size(
      config,
      *,
      global_batch_size,
      use_tunix_ga,
      num_microbatches,
      is_eval=False,
      devices_per_host=4,
      process_count=1,
      mesh_size=4,
  ):
    """Runs preprocessing_pipeline with lightweight mocks and returns the configured grain.Batch size."""
    dataset = mock.MagicMock()
    dataset.select_columns.return_value = dataset
    tokenizer = SimpleNamespace(pad_token_id=0, unk_token_id=1, bos_token_id=2)

    with (
        mock.patch.object(hf_data_processing.transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer),
        mock.patch.object(hf_data_processing.input_pipeline_utils, "HFDataSource", return_value=[object()]),
        mock.patch.object(hf_data_processing.grain, "DataLoader", return_value=object()) as data_loader,
        mock.patch.object(hf_data_processing.multihost_dataloading, "MultiHostDataLoadIterator", return_value=object()),
        mock.patch.object(hf_data_processing.jax, "process_count", return_value=process_count),
        mock.patch.object(hf_data_processing.elastic_utils, "get_devices_per_host", return_value=devices_per_host),
    ):
      hf_data_processing.preprocessing_pipeline(
          dataloading_host_index=0,
          dataloading_host_count=1,
          global_mesh=SimpleNamespace(size=mesh_size),
          dataset=dataset,
          config=config,
          data_column_names=("text",),
          tokenize=False,
          tokenizer_path="unused",
          hf_access_token=None,
          global_batch_size=global_batch_size,
          max_target_length=8,
          shuffle=False,
          data_shuffle_seed=0,
          packing=False,
          use_dpo=False,
          use_sft=False,
          use_tunix_gradient_accumulation=use_tunix_ga,
          num_microbatches=num_microbatches,
          is_eval=is_eval,
      )

    operations = data_loader.call_args.kwargs["operations"]
    batch_op = next(op for op in operations if isinstance(op, grain.Batch))
    return batch_op.batch_size

  def test_vision_sft_non_elastic_divides_train_only(self):
    """Non-elastic vision SFT divides only train batches by gradient_accumulation_steps."""
    cfg = SimpleNamespace(
        elastic_enabled=False,
        use_tunix_gradient_accumulation=True,
        gradient_accumulation_steps=2,
        enable_data_shuffling=False,
        num_epoch=1,
        default_prompt="",
        image_placeholder="<image>",
        model_name="default",
        tokenizer_path="unused",
        hf_access_token=None,
        max_target_length=8,
        max_num_images_per_example=1,
        use_mrope=False,
        grain_worker_count=0,
    )
    self.assertEqual(self._vision_sft_batch_size(cfg, global_batch_size=8, is_eval=False), (4, 16))
    self.assertEqual(self._vision_sft_batch_size(cfg, global_batch_size=8, is_eval=True), (8, 32))

  def test_vision_sft_elastic_does_not_double_divide(self):
    """Elastic vision SFT uses elastic_utils.get_local_batch_size directly without dividing by GA."""
    cfg = SimpleNamespace(
        elastic_enabled=True,
        per_device_batch_size=1,
        eval_per_device_batch_size=3,
        use_tunix_gradient_accumulation=True,
        gradient_accumulation_steps=2,
        enable_data_shuffling=False,
        num_epoch=1,
        default_prompt="",
        image_placeholder="<image>",
        model_name="default",
        tokenizer_path="unused",
        hf_access_token=None,
        max_target_length=8,
        max_num_images_per_example=1,
        use_mrope=False,
        grain_worker_count=0,
    )
    self.assertEqual(self._vision_sft_batch_size(cfg, global_batch_size=8, is_eval=False), (4, 16))
    self.assertEqual(self._vision_sft_batch_size(cfg, global_batch_size=12, is_eval=True), (12, 48))

  def test_vision_sft_rejects_non_divisible_global_batch_size(self):
    """Non-elastic vision SFT rejects global_batch_size not divisible by gradient_accumulation_steps."""
    cfg = SimpleNamespace(
        elastic_enabled=False,
        use_tunix_gradient_accumulation=True,
        gradient_accumulation_steps=4,
        enable_data_shuffling=False,
        num_epoch=1,
        default_prompt="",
        image_placeholder="<image>",
        model_name="default",
        tokenizer_path="unused",
        hf_access_token=None,
        max_target_length=8,
        max_num_images_per_example=1,
        use_mrope=False,
        grain_worker_count=0,
    )
    with self.assertRaisesRegex(ValueError, "must be divisible"):
      self._vision_sft_batch_size(cfg, global_batch_size=6, is_eval=False)

  def test_preprocessing_pipeline_elastic_and_non_elastic_tunix_ga(self):
    """Text preprocessing_pipeline avoids elastic double-division and validates non-elastic division."""
    elastic_cfg = SimpleNamespace(
        elastic_enabled=True,
        per_device_batch_size=1,
        eval_per_device_batch_size=3,
        training_objective="causal_lm",
    )
    self.assertEqual(
        self._text_pipeline_batch_size(
            elastic_cfg,
            global_batch_size=8,
            use_tunix_ga=True,
            num_microbatches=2,
            is_eval=False,
        ),
        4,
    )
    self.assertEqual(
        self._text_pipeline_batch_size(
            elastic_cfg,
            global_batch_size=12,
            use_tunix_ga=False,
            num_microbatches=2,
            is_eval=True,
        ),
        12,
    )

    non_elastic_cfg = SimpleNamespace(elastic_enabled=False, training_objective="causal_lm")
    self.assertEqual(
        self._text_pipeline_batch_size(
            non_elastic_cfg,
            global_batch_size=8,
            use_tunix_ga=True,
            num_microbatches=2,
            mesh_size=4,
        ),
        4,
    )
    self.assertEqual(
        self._text_pipeline_batch_size(
            non_elastic_cfg,
            global_batch_size=8,
            use_tunix_ga=True,
            num_microbatches=2,
            is_eval=True,
            mesh_size=4,
        ),
        8,
    )
    with self.assertRaisesRegex(ValueError, "must be divisible"):
      self._text_pipeline_batch_size(
          non_elastic_cfg,
          global_batch_size=6,
          use_tunix_ga=True,
          num_microbatches=4,
          mesh_size=1,
      )
    with self.assertRaisesRegex(AssertionError, "Per-microbatch global batch size"):
      self._text_pipeline_batch_size(
          non_elastic_cfg,
          global_batch_size=12,
          use_tunix_ga=True,
          num_microbatches=2,
          mesh_size=4,
      )

  def test_make_hf_eval_iterator_forwards_is_eval_true(self):
    """make_hf_eval_iterator passes is_eval=True and leaves use_tunix_gradient_accumulation disabled."""
    cfg = SimpleNamespace(
        use_sft=False,
        use_multimodal=False,
        hf_path="json",
        hf_name=None,
        hf_data_dir=None,
        hf_eval_files="eval.json",
        hf_eval_split="validation",
        hf_access_token=None,
        eval_data_columns=("text",),
        tokenize_eval_data=False,
        tokenizer_path="unused",
        global_batch_size_to_load_eval=4,
        max_target_length=8,
        data_shuffle_seed=0,
        add_bos=False,
        add_eos=False,
        packing=False,
        generate_padding_batch_eval=False,
        use_dpo=False,
        gradient_accumulation_steps=2,
        sft_train_on_completion_only=True,
        chat_template_path="",
        max_segments_per_seq=None,
        chat_template=None,
        formatting_func_path=None,
        formatting_func_kwargs=None,
        grain_worker_count=0,
    )
    with (
        mock.patch.object(datasets, "load_dataset", return_value=object()),
        mock.patch.object(hf_data_processing.input_pipeline_utils, "get_dataloading_shard", return_value=(0, 1)),
        mock.patch.object(hf_data_processing, "preprocessing_pipeline", return_value=object()) as mock_pipe,
    ):
      hf_data_processing.make_hf_eval_iterator(cfg, SimpleNamespace(size=1), [0])

    self.assertTrue(mock_pipe.call_args.kwargs["is_eval"])
    self.assertNotIn("use_tunix_gradient_accumulation", mock_pipe.call_args.kwargs)


if __name__ == "__main__":
  unittest.main()
