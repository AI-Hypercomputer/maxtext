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

"""Tests that `TrainingConfig.data` selects and configures the MaxText data loaders for m3."""

import dataclasses
import importlib.util
import os
import pathlib
import subprocess
import sys
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np

from maxtext.configs import pyconfig
from maxtext.input_pipeline import input_pipeline_interface
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.configs.pyconfig_bridge import from_pyconfig, to_pyconfig
from maxtext.m3.configs.training_config import DataPipelineConfig, TrainingConfig
from maxtext.m3.core import data as m3_data
from maxtext.m3.core.data import Batch
from maxtext.m3.core.sharding import create_mesh, mesh_from_config, project_spec_to_mesh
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


def _sample_batch(
    batch_size: int = 4,
    seq_len: int = 8,
    *,
    mrope: bool = False,
    extras: dict[str, jax.Array] | None = None,
) -> Batch:
  """Builds a deterministic concrete `Batch` for unit tests."""
  inputs = jnp.arange(batch_size * seq_len, dtype=jnp.int32).reshape(batch_size, seq_len)
  targets = inputs + 1
  if mrope:
    base = jnp.arange(seq_len, dtype=jnp.int32)
    positions = jnp.broadcast_to(base[None, :, None], (batch_size, seq_len, 3))
  else:
    positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch_size, seq_len))
  segment_ids = jnp.ones((batch_size, seq_len), dtype=jnp.int32)
  weights = jnp.ones((batch_size, seq_len), dtype=jnp.float32)
  return Batch(
      inputs=inputs,
      targets=targets,
      positions=positions,
      segment_ids=segment_ids,
      weights=weights,
      extras=extras,
  )


class BatchTest(parameterized.TestCase):
  """Tests for `Batch` PyTree registration, immutability, sharding, and AOT."""

  def test_pytree_roundtrip_and_immutability(self):
    extras = {"images": jnp.zeros((4, 3, 2, 2), dtype=jnp.float32)}
    for batch, expected_leaf_count in ((_sample_batch(), 5), (_sample_batch(extras=extras), 6)):
      leaves, treedef = jax.tree_util.tree_flatten(batch)
      self.assertLen(leaves, expected_leaf_count)
      restored = jax.tree_util.tree_unflatten(treedef, leaves)
      self.assertIsInstance(restored, Batch)
      self.assertEqual(jax.tree_util.tree_structure(restored), treedef)
      np.testing.assert_array_equal(restored.inputs, batch.inputs)
      np.testing.assert_array_equal(restored.weights, batch.weights)
      if batch.extras is None:
        self.assertIsNone(restored.extras)
      else:
        assert restored.extras is not None
        np.testing.assert_array_equal(restored.extras["images"], extras["images"])

    batch = _sample_batch()
    self.assertIsNone(batch.extras)
    with self.assertRaises(dataclasses.FrozenInstanceError):
      batch.inputs = batch.targets  # type: ignore[misc]

  def test_jit_and_tree_map_with_and_without_extras(self):
    trace_count = 0

    @jax.jit
    def add_one(batch: Batch) -> Batch:
      nonlocal trace_count
      trace_count += 1
      return jax.tree.map(lambda x: x + 1, batch)

    b_none_1 = _sample_batch()
    b_none_2 = _sample_batch()
    out_none = add_one(b_none_1)
    _ = add_one(b_none_2)
    self.assertEqual(trace_count, 1)
    self.assertIsNone(out_none.extras)
    np.testing.assert_array_equal(out_none.inputs, b_none_1.inputs + 1)
    np.testing.assert_array_equal(out_none.weights, b_none_1.weights + 1.0)

    extras = {"images": jnp.full((4, 2), 3.0, dtype=jnp.float32)}
    b_mm = _sample_batch(extras=extras)
    out_mm = add_one(b_mm)
    self.assertEqual(trace_count, 2)
    assert out_mm.extras is not None
    np.testing.assert_array_equal(out_mm.extras["images"], extras["images"] + 1.0)

    # Default `extras=None` and explicit `extras=None` share one treedef.
    self.assertEqual(jax.tree_util.tree_structure(b_none_1), jax.tree_util.tree_structure(_sample_batch(extras=None)))

  @parameterized.parameters(False, True)
  def test_2d_and_3d_mrope_positions(self, mrope: bool):
    batch = _sample_batch(mrope=mrope)
    expected_shape = (4, 8, 3) if mrope else (4, 8)
    out = jax.jit(lambda b: b)(batch)
    self.assertEqual(out.positions.shape, expected_shape)
    self.assertEqual(out.positions.dtype, jnp.int32)

  @parameterized.parameters(False, True)
  def test_four_device_auto_and_explicit_named_sharding(self, explicit: bool):
    if jax.device_count() < 4:
      self.skipTest(f"needs at least 4 devices, found {jax.device_count()}")
    mesh = create_mesh(ici={"fsdp": 2, "context": 2}, devices=jax.devices()[:4], explicit=explicit)
    token_spec = project_spec_to_mesh(P("fsdp", "context"), mesh)
    token_shd = NamedSharding(mesh, token_spec)
    pos_3d_shd = NamedSharding(mesh, project_spec_to_mesh(P("fsdp", "context", None), mesh))
    img_shd = NamedSharding(mesh, project_spec_to_mesh(P("fsdp", None, None, None), mesh))

    raw = _sample_batch(mrope=True, extras={"images": jnp.zeros((4, 3, 2, 2), dtype=jnp.float32)})
    sharding_tree = Batch(
        inputs=token_shd,
        targets=token_shd,
        positions=pos_3d_shd,
        segment_ids=token_shd,
        weights=token_shd,
        extras={"images": img_shd},
    )
    sharded = jax.device_put(raw, sharding_tree)
    with jax.set_mesh(mesh):
      out = jax.jit(lambda b: jax.tree.map(lambda x: x + 0, b))(sharded)

    for field in ("inputs", "targets", "segment_ids", "weights"):
      arr = getattr(out, field)
      self.assertTrue(arr.sharding.is_equivalent_to(token_shd, arr.ndim), (field, arr.sharding, token_shd))
    self.assertTrue(out.positions.sharding.is_equivalent_to(pos_3d_shd, out.positions.ndim))
    assert out.extras is not None
    self.assertTrue(out.extras["images"].sharding.is_equivalent_to(img_shd, out.extras["images"].ndim))

  def test_shape_dtype_struct_and_eval_shape(self):
    i32 = jax.ShapeDtypeStruct((4, 8), jnp.int32)
    f32 = jax.ShapeDtypeStruct((4, 8), jnp.float32)
    abstract = Batch(inputs=i32, targets=i32, positions=i32, segment_ids=i32, weights=f32)

    out_aval = jax.eval_shape(lambda b: jnp.sum(b.weights), abstract)
    self.assertEqual(out_aval.shape, ())
    self.assertEqual(out_aval.dtype, jnp.float32)

    lowered = jax.jit(lambda b: b.inputs + b.targets).lower(abstract)
    self.assertEqual(lowered.out_info.shape, (4, 8))
    self.assertEqual(lowered.out_info.dtype, jnp.int32)

  def test_no_heavy_pipeline_imports(self):
    probe = (
        "import sys; import maxtext.m3.core.data; "
        "bad = [m for m in ('tensorflow', 'grain', 'maxtext.input_pipeline') if m in sys.modules]; "
        "assert not bad, f'unexpected imports: {bad}'"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(result.returncode, 0, msg=result.stderr)


if __name__ == "__main__":
  absltest.main()
