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

"""Tunix-specific model creation and adapter wrapping utilities."""

from flax import nnx
from jax.sharding import Mesh
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.integration.tunix.tunix_adapter import TunixMaxTextAdapter
from maxtext.utils import max_logging
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from orbax import checkpoint as ocp

__all__ = [
    "create_models_and_meshes",
    "from_pretrained",
]


def create_models_and_meshes(trainer_config, sampler_config, trainer_devices, sampler_devices, tokenizer_pad_id=None):
  """Create reference and actor models and their respective meshes.

  This API is particularly useful for Reinforcement Learning (RL) where we need 2 models (wrapped in TunixMaxTextAdapter
  so that they are compatible with default Tunix APIs) and meshes for reference, actor and rollout (which can be disjoint
  in case of disaggregated RL training).

  `tokenizer_pad_id`: optional pad token id. When provided, plumbs through to
  TunixMaxTextAdapter so it can synthesize segment_ids that mask pad positions
  from attention (otherwise trainer attends to pad tokens, corrupting log-probs).
  """
  max_logging.log("Creating reference model and also meshes for reference and rollout")
  reference_model, reference_mesh = from_pretrained(
      trainer_config,
      devices=trainer_devices,
      wrap_with_tunix_adapter=True,
      tokenizer_pad_id=tokenizer_pad_id,
  )
  devices_array = maxtext_utils.create_device_mesh(sampler_config, sampler_devices)
  rollout_mesh = Mesh(devices_array, sampler_config.mesh_axes)

  if trainer_config.load_checkpoint_only_once:
    max_logging.log("Creating policy model by copying reference model instead of restoring from checkpoint again.")
    with reference_mesh:
      actor_base_model = nnx.clone(reference_model.base)
      actor_model = TunixMaxTextAdapter.from_config(actor_base_model, trainer_config, tokenizer_pad_id)
    actor_mesh = reference_mesh
  else:
    max_logging.log("Creating policy model with same config as reference model on trainer mesh")
    actor_model, actor_mesh = from_pretrained(
        trainer_config,
        devices=trainer_devices,
        wrap_with_tunix_adapter=True,
        tokenizer_pad_id=tokenizer_pad_id,
    )

  return reference_model, reference_mesh, actor_model, actor_mesh, rollout_mesh


# pylint: disable=too-many-positional-arguments
def from_pretrained(
    config,
    mesh=None,
    devices=None,
    model_mode=MODEL_MODE_TRAIN,
    rng_key=None,
    wrap_with_tunix_adapter=True,
    tokenizer_pad_id=None,
    *,
    quant_mode_str: str = "train",
    multiprocessing_options: ocp.options.MultiprocessingOptions | None = None,
):
  """Creates a NNX model with sharded parameters, optionally wrapping it in `TunixMaxTextAdapter`."""
  result = model_creation_utils.from_pretrained(
      config,
      mesh=mesh,
      devices=devices,
      model_mode=model_mode,
      rng_key=rng_key,
      wrap_with_tunix_adapter=False,
      quant_mode_str=quant_mode_str,
      multiprocessing_options=multiprocessing_options,
  )
  if not wrap_with_tunix_adapter:
    return result
  if not mesh:
    model, derived_mesh = result
    with derived_mesh:
      return TunixMaxTextAdapter.from_config(model, config, tokenizer_pad_id), derived_mesh
  with mesh:
    return TunixMaxTextAdapter.from_config(result, config, tokenizer_pad_id)
