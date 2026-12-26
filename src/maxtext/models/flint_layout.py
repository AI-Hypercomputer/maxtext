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

"""Recursive Flint layer layout (pure Python, no JAX/Flax imports).

Shared by the model (`maxtext.models.flint`), FLOP accounting (`maxtext.utils.maxtext_utils`), and
checkpoint conversion (`checkpoint_conversion.utils.param_mapping`, `to_huggingface`), so the
scanned parameter layout cannot drift apart and standalone callers avoid circular or Flax deps.
"""

from typing import Protocol


class _FlintLayoutConfig(Protocol):
  """Minimal config protocol read by Flint layout helpers."""

  first_num_dense_layers: int
  inhomogeneous_layer_cycle_interval: int
  num_decoder_layers: int
  num_experts: int


def is_full_attention_layer(layer_idx: int, config: _FlintLayoutConfig) -> bool:
  """Returns True when `layer_idx` uses global NoPE attention instead of sliding-window RoPE attention.

  Matches `FlintConfig`:
    Full attention on the first `first_num_dense_layers` layers (`i < 2`), every `cycle`-th
    layer after the dense prefix (`(i - first_num_dense_layers) % cycle == cycle - 1`, i.e.
    `i % 4 == 1`), and the final layer (`i == num_decoder_layers - 1`).
  """
  cycle = config.inhomogeneous_layer_cycle_interval
  if layer_idx < config.first_num_dense_layers or layer_idx == config.num_decoder_layers - 1:
    return True
  if cycle <= 0:
    return True
  return (layer_idx - config.first_num_dense_layers) % cycle == cycle - 1


def is_moe_layer(layer_idx: int, config: _FlintLayoutConfig) -> bool:
  """Returns True when `layer_idx` uses the sparse MoE + shared expert block."""
  return config.num_experts > 1 and layer_idx >= config.first_num_dense_layers


def scan_layout(config: _FlintLayoutConfig) -> tuple[int, int, int]:
  """Static `scan_layers=True` layout: `(num_prefix_layers, num_scanned_blocks, remainder_start)`.

  Layers `[0, num_prefix_layers)` are unrolled (`first_num_dense_layers`, i.e. Layers 0..1).
  The following `num_scanned_blocks` cycles of `inhomogeneous_layer_cycle_interval` (4) layers are
  homogeneous MoE cycles `[SWA+RoPE, SWA+RoPE, SWA+RoPE, Full+NoPE]` and are scanned as
  `FlintScannableBlock`s. Any trailing layers `[remainder_start, num_decoder_layers)` (e.g.
  Layers 46..48 in the 49-layer model) are unrolled so the final layer stays Full+NoPE.
  """
  cycle = config.inhomogeneous_layer_cycle_interval
  num_layers = config.num_decoder_layers
  if config.num_experts <= 1 or cycle <= 0:
    return num_layers, 0, num_layers
  num_prefix = min(num_layers, config.first_num_dense_layers)
  num_blocks = (num_layers - num_prefix) // cycle
  return num_prefix, num_blocks, num_prefix + num_blocks * cycle
