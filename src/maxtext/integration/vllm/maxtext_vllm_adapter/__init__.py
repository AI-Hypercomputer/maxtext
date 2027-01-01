# Copyright 2023–2025 Google LLC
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

"""MaxText vLLM adapter package."""

import os
from tpu_inference.logger import init_logger
from tpu_inference.models.common.model_loader import register_model
from maxtext.integration.vllm.hybrid_cache_utils import tpu_inference_supports_jax_hybrid_models
from .adapter import MaxTextForCausalLM
from .mtp import MaxTextMTPForCausalLM
from .multimodal import get_multimodal_handler


logger = init_logger(__name__)
_USE_MULTIMODAL_ENV = "MAXTEXT_USE_MULTIMODAL"
_TRUE_ENV_VALUES = frozenset({"1", "true", "yes", "on", "t", "y"})
_FALSE_ENV_VALUES = frozenset({"0", "false", "no", "off", "f", "n"})


def _resolve_use_multimodal(config) -> bool:
  """Resolves whether multimodal registration is enabled and persists it for spawned workers.

  Ray deployments that forward ``MAXTEXT_MODEL_NAME`` (for example via ``VLLM_RAY_EXTRA_ENV_VARS_TO_COPY``
  or ``VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY``) must also forward ``MAXTEXT_USE_MULTIMODAL``; when the
  variable is unset and ``config`` is ``None``, registration defaults to enabled.
  """
  if config is not None:
    use_multimodal = bool(config.use_multimodal)
    os.environ[_USE_MULTIMODAL_ENV] = "1" if use_multimodal else "0"
    return use_multimodal
  raw = os.environ.get(_USE_MULTIMODAL_ENV)
  if raw is None:
    return True
  normalized = raw.strip().lower()
  if normalized in _TRUE_ENV_VALUES:
    return True
  if normalized in _FALSE_ENV_VALUES:
    return False
  raise ValueError(f"Invalid {_USE_MULTIMODAL_ENV}={raw!r}; expected a boolean string (e.g. '1' or '0').")


def register(config=None):
  """Register MaxTextForCausalLM model with tpu_inference and vllm.

  Note, this function is invoked directly by the vLLM engine during startup. As such,
  it leverages vLLM logging to report its status.
  """
  logger.info("Registering MaxTextForCausalLM model with tpu_inference and vllm.")
  model_name = os.environ.get("MAXTEXT_MODEL_NAME")
  if config is not None:
    model_name = config.model_name
    os.environ["MAXTEXT_MODEL_NAME"] = model_name

  use_multimodal = _resolve_use_multimodal(config)
  multimodal_handler = get_multimodal_handler(model_name) if use_multimodal else None
  MaxTextForCausalLM.supports_multimodal = multimodal_handler is not None
  if multimodal_handler is not None:
    logger.info("Setting supports_multimodal = True for %s", model_name)

  register_model("MaxTextForCausalLM", MaxTextForCausalLM)
  register_model("MaxTextMTPForCausalLM", MaxTextMTPForCausalLM)

  # Dynamically apply runtime compatibility patches when registering the adapter
  # pylint: disable=import-outside-toplevel
  from .adapter import patch_kv_cache_manager, patch_pallas_tpu_reciprocal, patch_vllm_hybrid_model_config

  patch_vllm_hybrid_model_config()
  if tpu_inference_supports_jax_hybrid_models():
    logger.info("Using tpu-inference native JAX hybrid KV cache hooks; skipping KVCacheManager monkey-patch.")
  else:
    patch_kv_cache_manager()
  patch_pallas_tpu_reciprocal()

  if multimodal_handler is not None:
    multimodal_handler.register_processor(MaxTextForCausalLM)
  elif "_processor_factory" in MaxTextForCausalLM.__dict__:
    delattr(MaxTextForCausalLM, "_processor_factory")

  logger.info("Successfully registered MaxTextForCausalLM model.")
