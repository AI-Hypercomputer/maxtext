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

"""Shared decoder-only `Batch` contract, adapter, and MaxText data-loader iterators for m3.

m3 has no input pipeline of its own: `create_data_iterators` builds the loader (Grain, TFDS, HuggingFace or synthetic)
that `train.py` builds from the same settings in `base.yml`. `Batch` and `adapt_batch_iterator` stay free of top-level
`tensorflow`, `grain`, and `input_pipeline` imports so `M3Trainer`, offline CPU AOT compilation, and `m3.train.loop`
can share them directly.
"""

from collections.abc import Iterator, Mapping
import dataclasses
import os
from typing import Any, Generic, TypeVar

import jax
import jax.numpy as jnp
from jax.sharding import Mesh

from maxtext.configs import pyconfig
from maxtext.configs.types import TokenizerType, resolve_tokenizer_path
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.configs.pyconfig_bridge import to_pyconfig
from maxtext.m3.configs.training_config import TrainingConfig
from maxtext.m3.models.model_config import ModelConfig
from maxtext.utils.globals import HF_IDS

# Multimodal auxiliary keys copied into `Batch.extras` when present (and non-None).
EXTRA_BATCH_KEYS: tuple[str, ...] = ("images", "image_masks", "image_grid_thw", "video_grid_thw")
# Batch keys explicitly rejected by `train.py`'s CausalLM bridge when present and non-None.
_UNSUPPORTED_BATCH_KEYS: tuple[str, ...] = ("audios", "image_grids", "image_position_ids", "forced_routed_experts")

_T = TypeVar("_T")
_IterT = TypeVar("_IterT", bound=Iterator[Mapping[str, jax.Array]])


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


def _extract_extras(raw: Mapping[str, _T]) -> dict[str, _T] | None:
  unsupported = [key for key in _UNSUPPORTED_BATCH_KEYS if key in raw and raw[key] is not None]
  if unsupported:
    keys = ", ".join(unsupported)
    raise NotImplementedError(f"Unsupported m3 Batch key(s): {keys}.")
  extras = {key: raw[key] for key in EXTRA_BATCH_KEYS if key in raw and raw[key] is not None}
  return extras or None


def adapt_batch(raw: Mapping[str, jax.Array]) -> Batch:
  """Converts one MaxText batch dict into a `Batch` without copying token arrays.

  Reuses `inputs`, `targets`, `inputs_position` (as `positions`), and
  `inputs_segmentation` (as `segment_ids`) directly, drops unused
  `targets_position` (tolerating batches that already omit it), and computes
  `weights = (targets_segmentation != 0).astype(jnp.float32)` intersected with
  `targets_loss_mask != 0` when present. Stays on-device for `jax.Array` inputs
  with no host-device syncs and preserves explicit `NamedSharding`.

  Note: `inputs_segmentation` is forwarded zero-copy as `segment_ids` while
  `weights` comes from `targets_segmentation != 0`. When `packing=False`, Grain
  and HF loaders fill both `inputs_segmentation` (`segment_ids`) and
  `inputs_position` (`positions`) padding with `pad_token_id` (not `0`) while
  `targets_segmentation` remains `0`, so loss masking should use `weights`, and
  attention/router consumers see `pad_token_id` rather than `0` unless
  normalized.

  Only keys in `EXTRA_BATCH_KEYS` are placed into `extras` (`None` when none are
  present). Unsupported CausalLM keys (`audios`, `image_grids`,
  `image_position_ids`, `forced_routed_experts`) raise `NotImplementedError`
  when non-`None` and are ignored when `None`; other unlisted keys are dropped.
  """
  mask = raw["targets_segmentation"] != 0
  if "targets_loss_mask" in raw and raw["targets_loss_mask"] is not None:
    mask = mask & (raw["targets_loss_mask"] != 0)
  return Batch(
      inputs=raw["inputs"],
      targets=raw["targets"],
      positions=raw["inputs_position"],
      segment_ids=raw["inputs_segmentation"],
      weights=mask.astype(jnp.float32),
      extras=_extract_extras(raw),
  )


def adapt_shaped_batch(raw_shaped: Mapping[str, jax.ShapeDtypeStruct]) -> Batch:
  """Adapts a `ShapeDtypeStruct` dict (e.g. from `get_shaped_batch`) into an abstract `Batch`.

  Raises `NotImplementedError` when any unsupported CausalLM key (`audios`,
  `image_grids`, `image_position_ids`, `forced_routed_experts`) is non-`None`.
  """
  seg = raw_shaped["targets_segmentation"]
  return Batch(
      inputs=raw_shaped["inputs"],  # type: ignore[arg-type]
      targets=raw_shaped["targets"],  # type: ignore[arg-type]
      positions=raw_shaped["inputs_position"],  # type: ignore[arg-type]
      segment_ids=raw_shaped["inputs_segmentation"],  # type: ignore[arg-type]
      weights=jax.ShapeDtypeStruct(seg.shape, jnp.float32, sharding=seg.sharding),  # type: ignore[arg-type]
      extras=_extract_extras(raw_shaped),  # type: ignore[arg-type]
  )


def make_abstract_batch(
    batch_size: int,
    seq_len: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    mrope: bool = False,
    extras: Mapping[str, jax.ShapeDtypeStruct] | None = None,
) -> Batch:
  """Constructs an abstract `Batch` of `jax.ShapeDtypeStruct` leaves for YAML-free AOT compilation."""
  token_shape = (batch_size, seq_len)
  position_shape = (batch_size, seq_len, 3) if mrope else token_shape
  i32 = jax.ShapeDtypeStruct(token_shape, jnp.int32, sharding=sharding)
  return Batch(
      inputs=i32,  # type: ignore[arg-type]
      targets=i32,  # type: ignore[arg-type]
      positions=jax.ShapeDtypeStruct(position_shape, jnp.int32, sharding=sharding),  # type: ignore[arg-type]
      segment_ids=i32,  # type: ignore[arg-type]
      weights=jax.ShapeDtypeStruct(token_shape, jnp.float32, sharding=sharding),  # type: ignore[arg-type]
      extras=dict(extras) if extras else None,  # type: ignore[arg-type]
  )


class AdaptedBatchIterator(Iterator[Batch], Generic[_IterT]):
  """Zero-copy wrapper adapting a single MaxText batch iterator to yield `Batch`.

  Keeps the original iterator untouched for `.unwrap()` (including Grain
  checkpointing via `grain_utility` and `PlaceHolderDataIterator`, whose
  `__iter__` returns an inner `MultiHostDataLoadIterator`). Does not call
  `iter()` during `__init__` or `next()`, so calling `next()` after restoring a
  checkpoint does not trigger `MultiHostDataLoadIterator.__iter__`'s reset.
  """

  def __init__(self, iterator: _IterT) -> None:
    if not isinstance(iterator, Iterator):
      raise TypeError(
          f"adapt_batch_iterator expects a single iterator, got {type(iterator).__name__}. "
          "For iterator lists (expansion_factor_real_data < 1) or DataLoader, call adapt_batch() per batch."
      )
    self._source: _IterT = iterator
    self._active: Iterator[Mapping[str, jax.Array]] = iterator

  def __iter__(self) -> "AdaptedBatchIterator[_IterT]":
    # Delegate to the underlying iterator so `MultiHostDataLoadIterator.__iter__`
    # resets on `for`-loop entry while skipping a duplicate reset right after `reset()`.
    self._active = iter(self._source)
    return self

  def __next__(self) -> Batch:
    return adapt_batch(next(self._active))

  def unwrap(self) -> _IterT:
    """Returns the exact original iterator untouched for checkpointing."""
    return self._source

  def reset(self) -> None:
    """Forwards `reset()` to the underlying iterator (for example eval loops)."""
    self._source.reset()  # type: ignore[attr-defined]
    self._active = self._source

  def close(self) -> None:
    """Closes the underlying iterator and any wrapped `data_iterator` / `data_generator`."""
    pending: list[Any] = [self._active, self._source]
    seen: set[int] = set()
    while pending:
      obj = pending.pop()
      if obj is None or id(obj) in seen:
        continue
      seen.add(id(obj))
      close_fn = getattr(obj, "close", None)
      if callable(close_fn):
        close_fn()
      for attr in ("data_iterator", "data_generator"):
        nested = getattr(obj, attr, None)
        if nested is not None and id(nested) not in seen:
          pending.append(nested)


def adapt_batch_iterator(iterator: _IterT) -> AdaptedBatchIterator[_IterT]:
  """Wraps a single MaxText batch iterator to yield `Batch` without copying token arrays."""
  return AdaptedBatchIterator(iterator)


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
