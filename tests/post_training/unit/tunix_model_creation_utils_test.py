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

"""Unit tests for `tunix_model_creation_utils` and `tunix_adapter.apply_tunix_adapter`."""

from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax
from maxtext.integration.tunix import tunix_adapter
from maxtext.integration.tunix import tunix_model_creation_utils
import numpy as np


class _DummyBaseModel(nnx.Module):

  def __init__(self, *, rngs: nnx.Rngs):
    self.config = SimpleNamespace(model_name="_stub_model")
    self.weight = nnx.Param(jax.random.normal(rngs.params(), (4, 4)))


class TunixModelCreationUtilsTest(absltest.TestCase):
  """Tests for Tunix-specific model creation and wrapping helpers."""

  def test_apply_tunix_adapter_config_flags_and_pad_id(self):
    base_model = _DummyBaseModel(rngs=nnx.Rngs(0))
    cfg_default = SimpleNamespace(vllm_additional_config={})
    cfg_noop = SimpleNamespace(vllm_additional_config={"maxtext_config": {"model_name": "qwen3-0.6b"}})
    with mock.patch.dict(tunix_adapter.HF_MODEL_CONFIGS, {"_stub_model": SimpleNamespace(to_dict=lambda: {})}):
      wrapped_default = tunix_model_creation_utils.apply_tunix_adapter(base_model, cfg_default, pad_id=11)
      wrapped_noop = tunix_adapter.apply_tunix_adapter(base_model, cfg_noop, pad_id=None)

    self.assertIsInstance(wrapped_default, tunix_adapter.TunixMaxTextAdapter)
    self.assertIs(wrapped_default.base, base_model)
    self.assertFalse(wrapped_default.use_no_op_mappings)
    self.assertEqual(wrapped_default._pad_id, 11)  # pylint: disable=protected-access
    self.assertIsNone(wrapped_default.config)

    self.assertIsInstance(wrapped_noop, tunix_adapter.TunixMaxTextAdapter)
    self.assertTrue(wrapped_noop.use_no_op_mappings)
    self.assertIsNone(wrapped_noop._pad_id)  # pylint: disable=protected-access
    self.assertIsNone(wrapped_noop.config)

  def test_from_pretrained_wraps_tunix_adapter_for_derived_and_explicit_mesh(self):
    raw_model = mock.MagicMock(name="raw_model")
    wrapped_model = mock.MagicMock(name="wrapped_model")
    derived_mesh = mock.MagicMock(name="derived_mesh")
    explicit_mesh = mock.MagicMock(name="explicit_mesh")
    cfg = SimpleNamespace(vllm_additional_config={})
    context_states = []

    def _fake_apply(model, config, pad_id):
      context_states.append((model, config, pad_id))
      return wrapped_model

    with (
        mock.patch.object(
            tunix_model_creation_utils.model_creation_utils,
            "from_pretrained",
            return_value=(raw_model, derived_mesh),
        ) as mock_base_fp,
        mock.patch.object(tunix_model_creation_utils, "apply_tunix_adapter", side_effect=_fake_apply),
    ):
      out_model, out_mesh = tunix_model_creation_utils.from_pretrained(cfg, tokenizer_pad_id=5)

    self.assertIs(out_model, wrapped_model)
    self.assertIs(out_mesh, derived_mesh)
    derived_mesh.__enter__.assert_called_once()
    derived_mesh.__exit__.assert_called_once()
    self.assertEqual(context_states, [(raw_model, cfg, 5)])
    self.assertFalse(mock_base_fp.call_args.kwargs["wrap_with_tunix_adapter"])

    context_states.clear()
    with (
        mock.patch.object(
            tunix_model_creation_utils.model_creation_utils,
            "from_pretrained",
            return_value=raw_model,
        ) as mock_base_fp,
        mock.patch.object(tunix_model_creation_utils, "apply_tunix_adapter", side_effect=_fake_apply),
    ):
      out_model = tunix_model_creation_utils.from_pretrained(cfg, mesh=explicit_mesh, tokenizer_pad_id=9)

    self.assertIs(out_model, wrapped_model)
    explicit_mesh.__enter__.assert_called_once()
    explicit_mesh.__exit__.assert_called_once()
    self.assertEqual(context_states, [(raw_model, cfg, 9)])
    self.assertFalse(mock_base_fp.call_args.kwargs["wrap_with_tunix_adapter"])

  def test_from_pretrained_passthrough_when_wrap_disabled(self):
    raw_result = (mock.MagicMock(name="raw_model"), mock.MagicMock(name="mesh"))
    cfg = SimpleNamespace(vllm_additional_config={})
    with (
        mock.patch.object(
            tunix_model_creation_utils.model_creation_utils,
            "from_pretrained",
            return_value=raw_result,
        ),
        mock.patch.object(tunix_model_creation_utils, "apply_tunix_adapter") as mock_apply,
    ):
      result = tunix_model_creation_utils.from_pretrained(cfg, wrap_with_tunix_adapter=False)

    self.assertEqual(result, raw_result)
    mock_apply.assert_not_called()

  def test_create_models_and_meshes_single_and_double_load(self):
    ref_base = mock.MagicMock(name="ref_base")
    ref_wrapped = mock.MagicMock(name="ref_wrapped", base=ref_base)
    ref_mesh = mock.MagicMock(name="ref_mesh")
    actor_base = mock.MagicMock(name="actor_base")
    actor_wrapped = mock.MagicMock(name="actor_wrapped")
    actor_mesh = mock.MagicMock(name="actor_mesh")
    rollout_mesh = mock.MagicMock(name="rollout_mesh")

    trainer_cfg_once = SimpleNamespace(load_checkpoint_only_once=True, vllm_additional_config={})
    sampler_cfg = SimpleNamespace(mesh_axes=("data",))
    with (
        mock.patch.object(tunix_model_creation_utils, "from_pretrained", return_value=(ref_wrapped, ref_mesh)) as mock_fp,
        mock.patch.object(tunix_model_creation_utils.maxtext_utils, "create_device_mesh", return_value=np.array([])),
        mock.patch.object(tunix_model_creation_utils, "Mesh", return_value=rollout_mesh),
        mock.patch.object(tunix_model_creation_utils.nnx, "clone", return_value=actor_base) as mock_clone,
        mock.patch.object(tunix_model_creation_utils, "apply_tunix_adapter", return_value=actor_wrapped) as mock_apply,
    ):
      res = tunix_model_creation_utils.create_models_and_meshes(
          trainer_cfg_once, sampler_cfg, ["t0"], ["s0"], tokenizer_pad_id=3
      )

    self.assertEqual(res, (ref_wrapped, ref_mesh, actor_wrapped, ref_mesh, rollout_mesh))
    mock_fp.assert_called_once_with(trainer_cfg_once, devices=["t0"], wrap_with_tunix_adapter=True, tokenizer_pad_id=3)
    mock_clone.assert_called_once_with(ref_base)
    mock_apply.assert_called_once_with(actor_base, trainer_cfg_once, 3)

    trainer_cfg_twice = SimpleNamespace(load_checkpoint_only_once=False, vllm_additional_config={})
    with (
        mock.patch.object(
            tunix_model_creation_utils,
            "from_pretrained",
            side_effect=[(ref_wrapped, ref_mesh), (actor_wrapped, actor_mesh)],
        ) as mock_fp,
        mock.patch.object(tunix_model_creation_utils.maxtext_utils, "create_device_mesh", return_value=np.array([])),
        mock.patch.object(tunix_model_creation_utils, "Mesh", return_value=rollout_mesh),
    ):
      res = tunix_model_creation_utils.create_models_and_meshes(
          trainer_cfg_twice, sampler_cfg, ["t0"], ["s0"], tokenizer_pad_id=4
      )

    self.assertEqual(res, (ref_wrapped, ref_mesh, actor_wrapped, actor_mesh, rollout_mesh))
    self.assertEqual(mock_fp.call_count, 2)


if __name__ == "__main__":
  absltest.main()
