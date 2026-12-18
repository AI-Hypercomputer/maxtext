# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pallas TPU attention kernels for diffusion transformers (Wan video DiT training).

- `fixed_max_flash_attention`: self attention over long video-token sequences with a fixed row max and a fused
  single-pass backward.
- `short_kv_cross_attention`: unmasked cross attention to a short (<= 2048) text-token sequence.
"""
