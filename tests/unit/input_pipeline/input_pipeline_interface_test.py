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

"""Tests that create_data_iterator counts ArrayRecord shards on every process before splitting them."""

from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from maxtext.input_pipeline import input_pipeline_interface

_TRAIN_INSTRUCTIONS = {"train*": ("train-instruction",)}
_EVAL_INSTRUCTIONS = {"eval*": ("eval-instruction",)}
_TRAIN_LOADERS = [1, 3]
_EVAL_LOADERS = [2]


def _config(**overrides):
  """Returns the config fields create_data_iterator reads, for a multi-host ArrayRecord job."""
  values = {
      "dataset_type": "grain",
      "grain_file_type": "arrayrecord",
      "colocated_python_data_input": False,
      "grain_train_files": "train*",
      "grain_train_mixture_config_path": "mixture.json",
      "grain_train_file_manifest_path": "train_manifest.json",
      "grain_eval_files": "eval*",
      "grain_eval_file_manifest_path": "eval_manifest.json",
      "grain_write_file_manifest": True,
      "hf_access_token": "token",
      "grain_data_source_max_workers": 16,
      "grain_reader_options": "footer_prefetch_bytes:4M",
      "eval_interval": 10,
      "data_sharding": ("data",),
      "global_batch_size_to_load": 8,
      "global_batch_size_to_train_on": 8,
      "global_batch_size_to_load_eval": 8,
      "global_batch_size_to_eval_on": 8,
      "max_target_length": 4,
      "expansion_factor_real_data": -1,
  }
  values.update(overrides)
  return SimpleNamespace(**values)


class CreateDataIteratorShardCountingTest(parameterized.TestCase):

  def _create(self, config, process_index, process_count=4):
    """Runs create_data_iterator as `process_index` of `process_count`; returns the outputs and the mocks."""
    mocks = {}
    with (
        mock.patch.object(input_pipeline_interface.jax, "process_index", return_value=process_index),
        mock.patch.object(input_pipeline_interface.jax, "process_count", return_value=process_count),
        mock.patch.object(
            input_pipeline_interface,
            "get_process_loading_real_data",
            side_effect=[list(_TRAIN_LOADERS), list(_EVAL_LOADERS)],
        ),
        mock.patch.object(
            input_pipeline_interface.arrayrecord_utils,
            "resolve_arrayrecord_file_instructions",
            side_effect=[_TRAIN_INSTRUCTIONS, _EVAL_INSTRUCTIONS],
        ) as mocks["resolve"],
        mock.patch.object(input_pipeline_interface, "make_grain_train_iterator", return_value="train") as mocks["train"],
        mock.patch.object(input_pipeline_interface, "make_grain_eval_iterator", return_value="eval") as mocks["eval"],
        mock.patch.object(input_pipeline_interface, "PlaceHolderDataIterator", return_value="placeholder"),
    ):
      outputs = input_pipeline_interface.create_data_iterator(config, mesh="mesh")
    return outputs, mocks

  def test_resolves_train_then_eval_on_every_process(self):
    config = _config()
    outputs, mocks = self._create(config, process_index=0)

    self.assertEqual(outputs, ("placeholder", "placeholder"))
    self.assertEqual(
        mocks["resolve"].call_args_list,
        [
            mock.call(
                "train*",
                _TRAIN_LOADERS,
                mixture_config_path="mixture.json",
                hf_access_token="token",
                max_workers=16,
                manifest_path="train_manifest.json",
                write_manifest=True,
                reader_options={"footer_prefetch_bytes": "4M"},
            ),
            mock.call(
                "eval*",
                _EVAL_LOADERS,
                hf_access_token="token",
                max_workers=16,
                manifest_path="eval_manifest.json",
                write_manifest=True,
                reader_options={"footer_prefetch_bytes": "4M"},
            ),
        ],
    )
    mocks["train"].assert_not_called()
    mocks["eval"].assert_not_called()

  def test_loading_process_receives_file_instructions(self):
    config = _config()
    outputs, mocks = self._create(config, process_index=1)

    self.assertEqual(outputs, ("train", "placeholder"))
    mocks["train"].assert_called_once_with(config, "mesh", _TRAIN_LOADERS, file_instructions=_TRAIN_INSTRUCTIONS)

  def test_eval_loading_process_receives_eval_file_instructions(self):
    config = _config()
    outputs, mocks = self._create(config, process_index=2)

    self.assertEqual(outputs, ("placeholder", "eval"))
    mocks["eval"].assert_called_once_with(config, "mesh", _EVAL_LOADERS, file_instructions=_EVAL_INSTRUCTIONS)

  def test_both_collectives_finish_before_any_iterator_is_built(self):
    # A loading process whose train iterator fails must not leave the others waiting in the eval collective.
    config = _config()
    with (
        mock.patch.object(input_pipeline_interface.jax, "process_index", return_value=1),
        mock.patch.object(input_pipeline_interface.jax, "process_count", return_value=4),
        mock.patch.object(
            input_pipeline_interface,
            "get_process_loading_real_data",
            side_effect=[list(_TRAIN_LOADERS), list(_EVAL_LOADERS)],
        ),
        mock.patch.object(
            input_pipeline_interface.arrayrecord_utils,
            "resolve_arrayrecord_file_instructions",
            side_effect=[_TRAIN_INSTRUCTIONS, _EVAL_INSTRUCTIONS],
        ) as resolve,
        mock.patch.object(input_pipeline_interface, "make_grain_train_iterator", side_effect=RuntimeError("bad")),
        mock.patch.object(input_pipeline_interface, "PlaceHolderDataIterator", return_value="placeholder"),
    ):
      with self.assertRaisesRegex(RuntimeError, "bad"):
        input_pipeline_interface.create_data_iterator(config, mesh="mesh")
    self.assertEqual(resolve.call_count, 2)

  @parameterized.named_parameters(
      ("single_process", {}, 1),
      ("parquet", {"grain_file_type": "parquet"}, 4),
      ("colocated", {"colocated_python_data_input": True}, 4),
  )
  def test_skips_resolution(self, overrides, process_count):
    config = _config(**overrides)
    outputs, mocks = self._create(config, process_index=1, process_count=process_count)

    mocks["resolve"].assert_not_called()
    self.assertEqual(outputs[0], "train")
    mocks["train"].assert_called_once_with(config, "mesh", _TRAIN_LOADERS)


if __name__ == "__main__":
  absltest.main()
