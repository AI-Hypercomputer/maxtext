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

"""Unit tests for NNX dispatch in maxengine (no jetstream / checkpoint needed)."""

import sys
import types
import unittest
from unittest import mock

import jax
from jax.sharding import Mesh
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.configs import pyconfig

pytest.importorskip("jetstream", reason="jetstream not installed")
from maxtext.inference.maxengine import maxengine
from tests.utils.test_helpers import get_test_config_path


class SetEngineVarsNNXTest(unittest.TestCase):
  """set_engine_vars_from_base_engine must work on the NNX path."""

  def _nnx_config(self, **kwargs):
    """Tiny pure-NNX config from base.yml with the given overrides."""
    init_kwargs = {
        "base_emb_dim": 32,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 2,
        "base_num_decoder_layers": 2,
        "max_prefill_predict_length": 4,
        "max_target_length": 8,
        "per_device_batch_size": 1,
        "enable_checkpointing": False,
    } | kwargs
    return pyconfig.initialize([sys.argv[0], get_test_config_path()], **init_kwargs)

  def test_set_engine_vars_from_base_engine_nnx(self):
    """NNX dispatches to get_kv_cache_annotations_nnx; the Linen model.init() path AttributeErrors.

    state_mesh_annotations / abstract_params are merely copied from the base engine,
    so they're stubbed here — that lets the test exercise the kv-cache-annotations
    dispatch without loading a checkpoint.
    """
    cfg = self._nnx_config()
    engine = maxengine.MaxEngine(cfg, jax.devices())
    engine.state_mesh_annotations = None
    engine.abstract_params = None

    maxengine.set_engine_vars_from_base_engine(engine, engine, jax.random.PRNGKey(0))

    self.assertIsNotNone(engine.kv_cache_annotations)
    self.assertIsNotNone(engine.kv_cache_shardings)
    self.assertGreater(len(jax.tree_util.tree_leaves(engine.kv_cache_annotations)), 0)


class PrefillImagePatchesTest(unittest.TestCase):
  """Image patches and their positions reach the model with a batch dimension."""

  def test_prefill_passes_patches_and_positions_to_the_model(self):
    class StopAtModel(Exception):
      pass

    run_model = mock.Mock(side_effect=StopAtModel)
    engine = types.SimpleNamespace(
        config=types.SimpleNamespace(use_multimodal=True, logical_axis_rules=()),
        use_chunked_prefill=False,
        _mesh=Mesh(np.array(jax.devices()[:1]), ("data",)),
        _nnx_init_cache_dict=lambda mode: {},
        _nnx_run_model=run_model,
    )

    with self.assertRaises(StopAtModel):
      maxengine.MaxEngine._prefill_jit.__wrapped__(  # pylint: disable=protected-access
          engine,
          params=None,
          padded_tokens=jnp.zeros((8,), dtype=jnp.int32),
          images=jnp.ones((2, 4, 12)),
          image_position_ids=jnp.zeros((2, 4, 2), dtype=jnp.int32),
          true_length=3,
          rng=jax.random.PRNGKey(0),
      )

    model_kwargs = run_model.call_args.kwargs
    self.assertEqual(model_kwargs["encoder_images"].shape, (1, 2, 4, 12))
    self.assertEqual(model_kwargs["encoder_image_position_ids"].shape, (1, 2, 4, 2))


if __name__ == "__main__":
  unittest.main()
