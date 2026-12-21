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

"""Canonical post-construction model transform composition for m3."""

from collections.abc import Callable
from typing import Any

from flax import nnx
from jax.sharding import Mesh

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.m3.core.sharding import Sharding, ambient_mesh_is_explicit, sharding_from_config
from maxtext.m3.infra import fsdp_prefetch as m3_fsdp_prefetch
from maxtext.m3.infra import offload as m3_offload
from maxtext.m3.infra import pipeline as m3_pipeline
from maxtext.m3.infra import quantization
from maxtext.m3.infra import remat as m3_remat
from maxtext.m3.infra import scan as m3_scan
from maxtext.m3.infra.named_scopes import add_named_scopes


def apply_model_transforms(
    model: nnx.Module,
    config: Any,
    mesh: Mesh,
    *,
    sharding: Sharding | None = None,
    model_mode: str = MODEL_MODE_TRAIN,
    quant_inputs: tuple[Any, ...] | None = None,
    quantize_fn: Callable[[nnx.Module, Any], nnx.Module] | None = None,
    named_scopes: bool = True,
) -> nnx.Module:
  """Applies pipeline, scan, remat, fsdp_prefetch, quantization, named scopes, and offload in canonical order."""
  sharding = getattr(model, "sharding", None) or sharding
  model = m3_pipeline.maybe_apply_pipeline(model, config, mesh, sharding=sharding)
  model = m3_scan.maybe_apply_scan(model, config)
  model = m3_remat.maybe_apply_remat(model, config, model_mode=model_mode)
  if model_mode == MODEL_MODE_TRAIN:
    m3_remat.check_model_tags(model, config, mesh=mesh, sharding=sharding or sharding_from_config(config))
  model = m3_fsdp_prefetch.maybe_apply_fsdp_prefetch(model, config, mesh=mesh, model_mode=model_mode)
  if config.quantization and ambient_mesh_is_explicit():
    raise ValueError(
        "quantization is not supported with shard_mode='explicit' yet: qwix drops out_sharding on quantized matmuls. "
        "Use shard_mode='auto'."
    )
  if quantize_fn is not None:
    model = quantize_fn(model, config)
  else:
    ex_inputs = quant_inputs if quant_inputs is not None else quantization.example_inputs(config)
    model = quantization.maybe_quantize(model, config, *ex_inputs)
  if named_scopes:
    model = add_named_scopes(model)
  return m3_offload.maybe_offload_parameters(model, config) if model_mode == MODEL_MODE_TRAIN else model
