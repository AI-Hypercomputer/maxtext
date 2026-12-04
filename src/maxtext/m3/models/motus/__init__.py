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

"""Motus trimodal Mixture-of-Transformers (MoT) model family in pure Flax NNX.

Port of `motus-robotics/Motus` (`models/motus.py`, `models/action_expert.py`,
`models/und_expert.py`, `bak/wan/modules/model.py`):
- Video Expert: Wan2.2-5B DiT backbone (3D patchify, 3D RoPE, AdaLN-Zero, T5 cross-attention)
- Action Expert: DiT-style robot state/action expert with registers, AdaLN-Zero, and MoT projections
- Understanding Expert: VLM feature adapter + MoT projections into the shared Wan attention head space
"""

from .modeling_motus import (
    ActionDecoder,
    ActionEncoder,
    ActionExpert,
    ActionExpertBlock,
    MotusMoTTransformer,
    StateActionEncoder,
    UndExpert,
    UndExpertBlock,
    WanVideoExpert,
    WanVideoExpertBlock,
)

__all__ = [
    "ActionDecoder",
    "ActionEncoder",
    "ActionExpert",
    "ActionExpertBlock",
    "MotusMoTTransformer",
    "StateActionEncoder",
    "UndExpert",
    "UndExpertBlock",
    "WanVideoExpert",
    "WanVideoExpertBlock",
]
