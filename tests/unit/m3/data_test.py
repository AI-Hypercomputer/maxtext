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

"""Tests that `TrainingConfig.data` selects and configures the MaxText data loaders for m3."""

import importlib.util
import os
import pathlib
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import numpy as np

from maxtext.configs import pyconfig
from maxtext.input_pipeline import input_pipeline_interface
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.configs.pyconfig_bridge import from_pyconfig, to_pyconfig
from maxtext.m3.configs.training_config import DataPipelineConfig, TrainingConfig
from maxtext.m3.core import data as m3_data
from maxtext.m3.core.sharding import mesh_from_config
from maxtext.utils.globals import HF_IDS, MAXTEXT_ASSETS_ROOT
from tests.utils import m3_test_utils

_REPO = pathlib.Path(__file__).resolve().parents[3]
_BASE_YML = str(_REPO / "src" / "maxtext" / "configs" / "base.yml")
# A few C4 documents, checked in as ArrayRecord, as a TFDS directory and as HuggingFace Parquet.
_C4 = _REPO / "tests" / "assets" / "local_datasets" / "c4_en_dataset_minimal"
_ARRAYRECORD_TRAIN = str(_C4 / "c4" / "en" / "3.0.1" / "c4-train.array_record*")
_ARRAYRECORD_EVAL = str(_C4 / "c4" / "en" / "3.0.1" / "c4-validation.array_record*")
_PARQUET_TRAIN = str(_C4 / "hf" / "c4" / "c4-train-00000-of-01637.parquet")
_TOKENIZER = os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "qwen3-tokenizer")
_SP_TOKENIZER = os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.llama2")

_GRAIN = {"dataset_type": "grain", "grain_train_files": _ARRAYRECORD_TRAIN}
_HF = {"dataset_type": "hf", "hf_path": "parquet", "hf_train_files": _PARQUET_TRAIN}
_BACKENDS = {
    "grain_arrayrecord": _GRAIN,
    "grain_parquet": {"dataset_type": "grain", "grain_file_type": "parquet", "grain_train_files": _PARQUET_TRAIN},
    "grain_tfrecord": {
        "dataset_type": "grain",
        "grain_file_type": "tfrecord",
        "dataset_path": str(_C4),
        "dataset_name": "c4/en:3.0.1",
    },
    "tfds": {"dataset_type": "tfds", "dataset_path": str(_C4), "dataset_name": "c4/en:3.1.0"},
    "hf": _HF,
}


class CreateDataIteratorsTest(parameterized.TestCase):

  def _legacy_config(self, *overrides: str):
    return pyconfig.initialize(
        [
            "",
            _BASE_YML,
            f"base_output_directory={self.create_tempdir().full_path}",
            "run_name=m3_data_test",
            "skip_jax_distributed_system=true",
            "model_name=qwen3-0.6b",
            *overrides,
        ]
    )

  def _configs(
      self, model_name: str = "qwen3-0.6b", eval_interval: int | None = None, moe: MoEConfig | None = None, **data
  ):
    """A tiny model and a `TrainingConfig` whose `data` is `data`, defaulting to the checked-in Qwen3 tokenizer."""
    train_cfg = TrainingConfig(
        run_name="m3_data_test",
        base_output_directory=self.create_tempdir().full_path,
        per_device_batch_size=1,
        max_target_length=64,
        eval_interval=eval_interval,
        moe=moe or MoEConfig(),
        # No worker processes: keeps the tests fast and the loaders in this process.
        data=DataPipelineConfig(**{"tokenizer_path": _TOKENIZER, "grain_worker_count": 0, **data}),
    )
    return m3_test_utils.tiny_model_config(model_name), train_cfg

  def _iterators(self, **kwargs):
    model_cfg, train_cfg = self._configs(**kwargs)
    mesh = mesh_from_config(to_pyconfig(model_cfg, train_cfg.model_copy(update={"moe": MoEConfig()})))
    iterators = m3_data.create_data_iterators(model_cfg, train_cfg, mesh)
    for iterator in iterators:
      if hasattr(iterator, "close"):
        self.addCleanup(iterator.close)
    return *iterators, mesh

  @parameterized.named_parameters((name, data) for name, data in _BACKENDS.items())
  def test_reads_the_dataset_the_config_selects(self, data):
    # TensorFlow is optional, and only the deprecated TFDS loader needs it.
    if data["dataset_type"] == "tfds" and not (
        importlib.util.find_spec("tensorflow") and importlib.util.find_spec("tensorflow_datasets")
    ):
      self.skipTest("The TFDS loader needs tensorflow and tensorflow-datasets.")
    train_iterator, eval_iterator, _ = self._iterators(**data)
    self.assertIsNone(eval_iterator)
    batch = next(train_iterator)
    self.assertEqual(batch["inputs"].shape, (len(jax.devices()), 64))
    real = np.asarray(batch["targets_segmentation"]) != 0
    # Real C4 text: mostly unpadded, and many distinct tokens.
    self.assertGreater(real.mean(), 0.5)
    self.assertGreater(len(np.unique(np.asarray(batch["targets"])[real])), 20)

  def test_synthetic_is_the_default(self):
    train_iterator, eval_iterator, _ = self._iterators()
    self.assertIsNone(eval_iterator)
    self.assertEqual(next(train_iterator)["inputs"].shape, (len(jax.devices()), 64))

  def test_matches_the_loader_train_py_builds_from_the_same_settings(self):
    train_iterator, _, mesh = self._iterators(**_GRAIN)
    legacy_config = self._legacy_config(
        "per_device_batch_size=1",
        "max_target_length=64",
        "dataset_type=grain",
        f"grain_train_files={_ARRAYRECORD_TRAIN}",
        "grain_worker_count=0",
        f"tokenizer_path={_TOKENIZER}",
    )
    legacy_iterator, _ = input_pipeline_interface.create_data_iterator(legacy_config, mesh)
    self.addCleanup(legacy_iterator.close)
    for _ in range(3):
      batch, legacy_batch = next(train_iterator), next(legacy_iterator)
      self.assertEqual(set(batch), set(legacy_batch))
      for key, value in legacy_batch.items():
        np.testing.assert_array_equal(batch[key], value, err_msg=key)

  def test_eval_interval_adds_the_eval_iterator(self):
    _, eval_iterator, _ = self._iterators(eval_interval=2, grain_eval_files=_ARRAYRECORD_EVAL, **_GRAIN)
    self.assertEqual(next(eval_iterator)["inputs"].shape, (len(jax.devices()), 64))

  def test_infers_tokenizer_type_across_model_families(self):
    # Llama3's `to_pyconfig_dict()` does not set `tokenizer_type`; inferring huggingface lets HF tokenizers load.
    llama_iter, _, _ = self._iterators(model_name="llama3.1-8b", **_GRAIN)
    self.assertEqual(next(llama_iter)["inputs"].shape, (len(jax.devices()), 64))
    # Qwen3 sets `tokenizer_type=huggingface`; inferring sentencepiece lets SentencePiece files load.
    sp_iter, _, _ = self._iterators(tokenizer_path=_SP_TOKENIZER, **_GRAIN)
    self.assertEqual(next(sp_iter)["inputs"].shape, (len(jax.devices()), 64))

  def test_empty_tokenizer_path_falls_back_to_hf_ids_and_infers_type(self):
    model_cfg, train_cfg = self._configs(model_name="llama3.1-8b", tokenizer_path="")
    mesh = mesh_from_config(to_pyconfig(model_cfg, train_cfg))
    with mock.patch.object(input_pipeline_interface, "create_data_iterator", return_value=(None, None)) as mock_create:
      m3_data.create_data_iterators(model_cfg, train_cfg, mesh)
    passed_cfg = mock_create.call_args.args[0]
    self.assertEqual(passed_cfg.tokenizer_path, HF_IDS["llama3.1-8b"])
    self.assertEqual(passed_cfg.tokenizer_type, "huggingface")

  def test_non_default_moe_config_is_accepted(self):
    train_iterator, _, _ = self._iterators(moe=MoEConfig(capacity_factor=1.5), **_GRAIN)
    self.assertEqual(next(train_iterator)["inputs"].shape, (len(jax.devices()), 64))

  def test_new_dataset_fields_translate_to_pyconfig_and_back(self):
    # `hf_eval_split` is checked on its own: `MaxTextConfig` sets it to "train" whenever `hf_eval_files` is set.
    data = {**_HF, "hf_data_dir": "dir", "hf_eval_files": "eval.parquet", "grain_file_type": "parquet"}
    data |= {"eval_dataset_name": "c4/en:3.0.1", "train_split": "tr", "eval_split": "ev"}
    config = to_pyconfig(*self._configs(**data))
    # `base.yml` command lines that set them translate instead of being rejected as unsupported.
    legacy = self._legacy_config("use_m3_model=true", *(f"{field}={value}" for field, value in data.items()))
    translated = from_pyconfig(legacy)[1].data
    for field, value in data.items():
      self.assertEqual(getattr(config, field), value, field)
      self.assertEqual(getattr(translated, field), value, field)
    self.assertEqual(to_pyconfig(*self._configs(**_HF, hf_eval_split="validation")).hf_eval_split, "validation")


if __name__ == "__main__":
  absltest.main()
