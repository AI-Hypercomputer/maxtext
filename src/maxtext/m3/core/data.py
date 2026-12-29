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

"""Shared decoder-only `Batch` contract and MaxText data-loader iterators for m3.

m3 has no input pipeline of its own: `create_data_iterators` builds the loader (Grain, TFDS, HuggingFace or synthetic)
that `train.py` builds from the same settings in `base.yml`. `Batch` stays free of top-level `tensorflow`, `grain`, and
`input_pipeline` imports so `M3Trainer`, offline CPU AOT compilation, and `m3.train.loop` can share it directly.
"""

from collections.abc import Iterator
import dataclasses
import os
from typing import Any

import jax
from jax.sharding import Mesh

from maxtext.configs import pyconfig
from maxtext.configs.types import TokenizerType, resolve_tokenizer_path
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.configs.pyconfig_bridge import to_pyconfig
from maxtext.m3.configs.training_config import TrainingConfig
from maxtext.m3.models.model_config import ModelConfig
from maxtext.utils.globals import HF_IDS


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Batch:
  """Decoder-only batch PyTree shared across training, eval, and AOT compilation.

  Use `extras=None` (rather than `{}`) when no auxiliary arrays are present so
  compiled JAX treedefs stay consistent across callers.

  Attributes:
    inputs: `int32[batch, seq_len]` input token IDs for next-token prediction.
    targets: `int32[batch, seq_len]` next-token target IDs.
    positions: `int32[batch, seq_len]` (or `int32[batch, seq_len, 3]` for M-RoPE)
      per-document token positions restarting at 0 for each packed document.
    segment_ids: `int32[batch, seq_len]` packed document IDs (`0` = padding,
      `1+` = document ID).
    weights: `float32[batch, seq_len]` per-token loss weights (`0.0` = ignore,
      `1.0` = include).
    extras: Optional mapping of auxiliary arrays (for example `images`,
      `image_masks`, `image_grid_thw`, `video_grid_thw`), or `None` when absent.
  """

  inputs: jax.Array
  targets: jax.Array
  positions: jax.Array
  segment_ids: jax.Array
  weights: jax.Array
  extras: dict[str, jax.Array] | None = None


def _infer_tokenizer_type(tokenizer_path: str) -> TokenizerType:
  """Infers the tokenizer backend for `tokenizer_path` (tiktoken, sentencepiece, or huggingface)."""
  resolved = resolve_tokenizer_path(tokenizer_path)
  if "tiktoken" in resolved:
    return TokenizerType.TIKTOKEN
  if resolved.startswith("gs://") or os.path.isfile(resolved) or resolved.endswith(".model"):
    return TokenizerType.SENTENCEPIECE
  return TokenizerType.HUGGINGFACE


def create_data_iterators(
    model_cfg: ModelConfig, train_cfg: TrainingConfig, mesh: Mesh
) -> tuple[Iterator[dict[str, Any]], Iterator[dict[str, Any]] | None]:
  """Train and eval iterators of the MaxText data loader `train_cfg.data` selects.

  They yield the loader's own batches (`inputs`, `targets`, `inputs_position`, `inputs_segmentation`, ...), laid out
  over `mesh`. The eval iterator is None unless `train_cfg.eval_interval` is set.

  Grain reads absl flags: parse them (`absl.app.run`, or `flags.FLAGS(sys.argv[:1])`) before using `dataset_type=grain`.
  """
  # `to_pyconfig` rejects non-default `TrainingConfig.moe`, which the data loaders do not read.
  py_cfg = to_pyconfig(model_cfg, train_cfg.model_copy(update={"moe": MoEConfig()}))
  if not py_cfg.tokenizer_path and (hf_id := HF_IDS.get(model_cfg.model_name)):
    py_cfg.tokenizer_path = hf_id
  if py_cfg.tokenizer_path:
    py_cfg.tokenizer_type = _infer_tokenizer_type(py_cfg.tokenizer_path)
  # `HyperParameters`, unlike the `MaxTextConfig` it wraps, is hashable: the synthetic loader passes it to `jax.jit`.
  config = pyconfig.HyperParameters(py_cfg)
  # Imported here so that importing this module does not load the data loaders and their dependencies.
  from maxtext.input_pipeline import input_pipeline_interface  # pylint: disable=import-outside-toplevel

  return input_pipeline_interface.create_data_iterator(config, mesh)
