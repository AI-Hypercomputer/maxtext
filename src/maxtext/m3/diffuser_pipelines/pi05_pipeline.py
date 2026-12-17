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

"""Inference pipeline for Pi0.5 (PI05) flow-matching Vision-Language-Action model."""

from typing import Optional

from flax import nnx
from flax.traverse_util import flatten_dict, unflatten_dict
import jax
import jax.numpy as jnp

from maxtext.m3.diffuser_pipelines.pipeline_utils import (
    DiffusionPipeline,
    _restored_component,
    _to_int_path,
    merge_component_config,
)
from maxtext.m3.models.pi05 import PI05ForConditionalGeneration

Array = jax.Array


class Pi05Pipeline(DiffusionPipeline):
  """Flow-matching inference pipeline for Pi0.5 (`PI05ForConditionalGeneration`)."""

  _transformer_keys = ["transformer"]

  def __init__(
      self,
      config,
      transformer: Optional[PI05ForConditionalGeneration] = None,
      mesh: Optional[jax.sharding.Mesh] = None,
  ):
    self.config = config
    self.transformer = transformer
    self.mesh = mesh

  @classmethod
  def _load_and_init(
      cls,
      config,
      restored_checkpoint=None,
      load_vae=True,
      load_text_encoder=True,
      load_transformer=True,
      load_scheduler=True,
  ):
    del load_vae, load_text_encoder, load_scheduler
    transformer = None
    if load_transformer:
      if config.transformer.scan_layers:
        raise ValueError("PI05ForConditionalGeneration does not support transformer.scan_layers=True.")
      weights_dtype = jnp.dtype(config.transformer.weights_dtype)
      activations_dtype = jnp.dtype(config.transformer.activations_dtype)
      if restored_checkpoint is not None:
        state, ckpt_config = _restored_component(restored_checkpoint, "transformer", PI05ForConditionalGeneration)
        model_config = merge_component_config(PI05ForConditionalGeneration, dict(config.transformer), ckpt_config)
        model_config["dtype"] = activations_dtype
        model_config["param_dtype"] = weights_dtype
        transformer = nnx.eval_shape(lambda: PI05ForConditionalGeneration(**model_config, rngs=nnx.Rngs(0)))
        flat = {_to_int_path(path): jnp.asarray(v) for path, v in flatten_dict(state).items()}
        params = nnx.state(transformer, nnx.Param)
        nnx.replace_by_pure_dict(params, unflatten_dict(flat))
        nnx.update(transformer, params)
      else:
        model_config = merge_component_config(PI05ForConditionalGeneration, dict(config.transformer), {})
        model_config["dtype"] = activations_dtype
        model_config["param_dtype"] = weights_dtype
        transformer = PI05ForConditionalGeneration(
            **model_config,
            rngs=nnx.Rngs(int(config.trainer.seed)),
        )
    pipeline = cls(config=config, transformer=transformer)
    return (pipeline, transformer)

  def sample_actions(
      self,
      input_ids: Array,
      pixel_values: Array,
      pixel_attention_mask: Array,
      attention_mask: Optional[Array] = None,
      noise: Optional[Array] = None,
      num_inference_steps: Optional[int] = None,
      rng_key: Optional[jax.Array] = None,
  ) -> Array:
    """Runs VLM prefix encoding once, then Euler flow-matching denoising over action chunks."""
    if self.transformer is None:
      raise ValueError("Pi05Pipeline has no loaded transformer model.")
    batch_size = input_ids.shape[0]
    steps = int(num_inference_steps or self.config.scheduler.num_inference_steps)
    if noise is None:
      key = rng_key if rng_key is not None else jax.random.key(int(self.config.trainer.seed))
      noise = jax.random.normal(
          key,
          shape=(batch_size, self.transformer.chunk_size, self.transformer.max_action_dim),
          dtype=pixel_values.dtype,
      )
    return self.transformer.sample_actions(
        input_ids=input_ids,
        pixel_values=pixel_values,
        noise=noise,
        pixel_attention_mask=pixel_attention_mask,
        attention_mask=attention_mask,
        num_steps=steps,
    )

  def __call__(
      self,
      input_ids: Array,
      pixel_values: Array,
      pixel_attention_mask: Array,
      attention_mask: Optional[Array] = None,
      noise: Optional[Array] = None,
      num_inference_steps: Optional[int] = None,
      rng_key: Optional[jax.Array] = None,
  ) -> Array:
    """Alias for `sample_actions`."""
    return self.sample_actions(
        input_ids=input_ids,
        pixel_values=pixel_values,
        pixel_attention_mask=pixel_attention_mask,
        attention_mask=attention_mask,
        noise=noise,
        num_inference_steps=num_inference_steps,
        rng_key=rng_key,
    )
