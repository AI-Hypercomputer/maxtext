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

"""Post-construction transforms applied from training setup, never from models.

Modules:
  * `pipeline.py` — pipeline parallelism over the `stage` mesh axis (GPipe and
    circular schedules, ported from legacy `layers/pipeline.py`) +
    `maybe_apply_pipeline`.
  * `scan.py` — layer stacking via `jax.lax.scan` + `maybe_apply_scan`, and its
    inverse `unscan` for drivers that run layers one by one (vLLM serving).
  * `remat.py` — path-transparent remat policies, `maybe_apply_remat`, and `check_tags`.
  * `fsdp_prefetch.py` — double-buffered FSDP weight prefetch & deferred reduce-scatter for `ScannedLayers`.
  * `quantization.py` — `maybe_quantize`: qwix int4 / int8 / fp4 / fp8 and OCP MX
    (`jax_mxfp8` / `jax_mxfp4` via `jax.nn.scaled_dot_general`) by interception, over
    the projection layers of the decoder stack.
  * `named_scopes.py` — `jax.named_scope` per submodule, so profiles and HLO
    dumps read `decoder/layers/3/mlp/wi_0`.
  * `offload.py` — `to_memory`, `HostOffloadedOptimizer`, and
    `maybe_offload_parameters` for pinned-host optimizer/parameter offloading.
  * `transforms.py` — `apply_model_transforms` applying the canonical
    post-construction transform sequence.

Composition order is fixed (`maxtext.m3.infra.transforms.apply_model_transforms`
for model transforms; `maxtext.m3.train.setup.setup_model_only` for training
setup):
`construct -> pipeline -> scan -> remat -> fsdp_prefetch -> quantize -> named scopes -> host offload -> optimizer`.

None of these wrap the model in another module, and quantization leaves the
variable tree untouched (asserted). Model files contain only zero-cost
annotations (`checkpoint_name` tags and sharding specs); they must never
import from this package.
"""
