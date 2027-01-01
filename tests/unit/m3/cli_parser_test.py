# Copyright 2023–2027 Google LLC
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

"""Unit tests for the m3 CLI parser."""

import os
import sys
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from maxtext.configs import types as config_types
from maxtext.m3.configs import cli_parser
from maxtext.m3.configs.cli_parser import parse_args
from maxtext.m3.configs.training_config import TrainingConfig, TransformConfig
from maxtext.m3.models.model_config import ModelConfig
from maxtext.m3.models.registry import MODEL_GARDEN_REGISTRY

_MODEL = "--model_name=stub-model"


class _StubModelConfig(ModelConfig):
  """Minimal registered preset, so the parser is tested independently of the real model families."""

  model_type: str = "stub"
  model_name: str = "stub-model"
  vocab_size: int = 256
  hidden_size: int = 64
  num_hidden_layers: int = 2
  mrope_section: tuple[int, int, int] = (8, 12, 12)


class _OptionalSubconfigTrainingConfig(TrainingConfig):
  """`TrainingConfig` with an optional sub-config, a shape no real field has yet."""

  extra_transforms: TransformConfig | None = None


class CliParserTest(parameterized.TestCase):
  """Tests `parse_args` flag parsing, scoping, type handling, and error messages."""

  def setUp(self):
    super().setUp()
    self.enter_context(mock.patch.dict(MODEL_GARDEN_REGISTRY, {"stub-model": _StubModelConfig}, clear=True))

  def test_flag_forms_and_hyphen_normalization(self):
    model_cfg, train_cfg = parse_args(
        [
            "--model-name",
            "stub-model",
            "--steps",
            "42",
            "--max-target-length=8192",
            "--eval_interval",
            "none",
            "--data.grain_worker_count",
            "-1",  # A negative value after a space is a value, not a flag.
            "--base_output_directory=",
        ]
    )
    self.assertEqual(model_cfg, _StubModelConfig())
    self.assertEqual((train_cfg.steps, train_cfg.max_target_length), (42, 8192))
    self.assertIsNone(train_cfg.eval_interval)
    self.assertEqual(train_cfg.data.grain_worker_count, -1)
    self.assertEqual(train_cfg.base_output_directory, "")

    with mock.patch.object(sys, "argv", ["prog.py", _MODEL, "--steps=5"]):
      self.assertEqual(parse_args()[1].steps, 5)  # Reads `sys.argv[1:]` when `argv=None`.

  def test_tokenizer_path_defaults_to_hf_id(self):
    self.assertEqual(parse_args([_MODEL])[1].data.tokenizer_path, "")  # No `HF_IDS` entry: left unset.
    with mock.patch.dict(cli_parser.HF_IDS, {"stub-model": "org/stub-model"}):
      self.assertEqual(parse_args([_MODEL])[1].data.tokenizer_path, "org/stub-model")
      for flag in ("--data.tokenizer_path=/tmp/tok", '--data={"tokenizer_path": "/tmp/tok"}'):
        with self.subTest(flag=flag):
          self.assertEqual(parse_args([_MODEL, flag])[1].data.tokenizer_path, "/tmp/tok")  # Explicit value wins.

  def test_none_only_applies_to_optional_fields(self):
    _, train_cfg = parse_args([_MODEL, "--metrics.metrics_file=none", "--data.hf_access_token=none"])
    self.assertEqual(train_cfg.metrics.metrics_file, "none")  # `str` keeps "none" literally.
    self.assertIsNone(train_cfg.data.hf_access_token)  # `SecretStr | None` maps it to None.

  def test_hf_access_token_env_fallback_and_cli_warning(self):
    with mock.patch.dict(os.environ, {"HF_TOKEN": "env-token"}):
      with mock.patch.object(cli_parser.max_logging, "warning") as warning:
        self.assertEqual(parse_args([_MODEL])[1].data.hf_access_token.get_secret_value(), "env-token")
        warning.assert_not_called()
        # A CLI token wins over `HF_TOKEN`, with a warning that it is visible in `ps` and shell history.
        for flag in ("--data.hf_access_token=cli-token", '--data={"hf_access_token": "cli-token"}'):
          with self.subTest(flag=flag):
            warning.reset_mock()
            self.assertEqual(parse_args([_MODEL, flag])[1].data.hf_access_token.get_secret_value(), "cli-token")
            warning.assert_called_once()
            self.assertIn("HF_TOKEN", warning.call_args.args[0])
    with mock.patch.dict(os.environ, clear=True):
      self.assertIsNone(parse_args([_MODEL])[1].data.hf_access_token)

  def test_invalid_json_error_omits_raw_value(self):
    with self.assertRaisesRegex(ValueError, "Invalid JSON value for `--data`") as ctx:
      parse_args([_MODEL, '--data={"hf_access_token": "secret-token"'])
    self.assertNotIn("secret-token", str(ctx.exception))

  def test_nested_fields_and_json_values(self):
    model_cfg, train_cfg = parse_args(
        [
            _MODEL,
            "--model.num_hidden_layers=2",
            "--model.mrope_section=[24, 20, 20]",
            "--transforms.scan_layers=false",
            "--transforms.quantization=",
            '--transforms.remat_save_names=["attn", "mlp"]',
            "--transforms.named_scopes",
            "--mesh.ici.tensor=2",
            "--optimizer.learning_rate=1e-3",
            "--checkpoint.max_num_checkpoints_to_keep=none",
        ]
    )
    self.assertEqual((model_cfg.num_hidden_layers, model_cfg.mrope_section), (2, (24, 20, 20)))
    transforms = train_cfg.transforms
    self.assertFalse(transforms.scan_layers)
    self.assertEqual(transforms.quantization, config_types.QuantizationType.NONE)
    self.assertEqual(transforms.remat_save_names, ("attn", "mlp"))
    self.assertTrue(transforms.named_scopes)
    self.assertEqual((train_cfg.mesh.ici.fsdp, train_cfg.mesh.ici.tensor), (-1, 2))
    self.assertEqual(train_cfg.optimizer.learning_rate, 1e-3)
    self.assertIsNone(train_cfg.checkpoint.max_num_checkpoints_to_keep)

  def test_optional_subconfig_takes_dotted_flags_json_and_none(self):
    with mock.patch.object(cli_parser, "TrainingConfig", _OptionalSubconfigTrainingConfig):
      _, dotted = parse_args([_MODEL, "--extra_transforms.scan_layers=false"])
      _, json_obj = parse_args([_MODEL, '--extra_transforms={"named_scopes": false}'])
      _, unset = parse_args([_MODEL, "--extra_transforms=none"])
      # The last flag wins, also across `none` and dotted flags.
      _, none_then_dotted = parse_args([_MODEL, "--extra_transforms=none", "--extra_transforms.scan_layers=false"])
      _, dotted_then_none = parse_args([_MODEL, "--extra_transforms.scan_layers=false", "--extra_transforms=none"])
    self.assertFalse(dotted.extra_transforms.scan_layers)
    self.assertFalse(json_obj.extra_transforms.named_scopes)
    self.assertIsNone(unset.extra_transforms)
    self.assertFalse(none_then_dotted.extra_transforms.scan_layers)
    self.assertIsNone(dotted_then_none.extra_transforms)

  def test_json_objects_merge_with_dotted_flags(self):
    model_cfg, train_cfg = parse_args(
        [
            _MODEL,
            '--model={"num_hidden_layers": 2}',
            "--mesh.ici.fsdp=4",
            '--mesh={"ici": {"tensor": 2}, "dcn": {"data": 2}}',
            '--transforms={"scan_layers": false}',
            "--transforms.named_scopes=false",
        ]
    )
    self.assertEqual(model_cfg.num_hidden_layers, 2)
    self.assertEqual((train_cfg.mesh.ici.fsdp, train_cfg.mesh.ici.tensor, train_cfg.mesh.dcn.data), (4, 2, 2))
    self.assertEqual((train_cfg.transforms.scan_layers, train_cfg.transforms.named_scopes), (False, False))

  @parameterized.named_parameters(
      ("missing_model_name", ["--steps=10"], "`--model_name` exactly once"),
      ("repeated_model_name", [_MODEL, "--model_name=other-model"], "`--model_name` exactly once"),
      ("bare_model_name", ["--model_name"], "requires a non-empty value"),
      ("empty_model_name", ["--model_name="], "requires a non-empty value"),
      ("unknown_model_name", ["--model_name=no-such-model"], "Unknown m3 model 'no-such-model'"),
      ("model_name_under_model", [_MODEL, "--model.model_name=foo"], "not `--model.model_name`"),
      ("positional_token", ["train.py", _MODEL], "Expected `--flag`"),
      ("empty_flag_name", ["--=foo"], "Empty flag name"),
      ("missing_value", [_MODEL, "--steps"], "requires a value"),
      ("hint_model_field", [_MODEL, "--compute_dtype=float32"], "--model.compute_dtype"),
      ("hint_partial_path", [_MODEL, "--ici.tensor=2"], "--mesh.ici.tensor"),
      ("unknown_root", [_MODEL, "--bogus.field=1"], "Unrecognized CLI flag"),
      ("unknown_subconfig_field", [_MODEL, "--transforms.bogus=1"], "Unknown field 'bogus' on `transforms`"),
      ("path_through_scalar", [_MODEL, "--steps.x=1"], "`steps` is not a sub-config"),
      ("invalid_json", [_MODEL, "--mesh.ici={bad}"], "Invalid JSON value"),
      ("subconfig_not_json", [_MODEL, "--transforms=bad"], "expects a JSON object"),
      (
          "cross_config_validation",
          [_MODEL, "--per_device_batch_size=1", "--max_target_length=10", "--num_vocab_tiling=4"],
          "num_vocab_tiling",
      ),
  )
  def test_errors(self, argv, message):
    with self.assertRaisesRegex(ValueError, message):  # `pydantic.ValidationError` is a `ValueError`.
      parse_args(argv)


if __name__ == "__main__":
  absltest.main()
