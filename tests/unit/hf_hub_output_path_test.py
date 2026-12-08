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

"""Tests that `to_huggingface` uploads to the Hub repo named by an `hf://<org>/<repo>` output path."""

import unittest
from unittest import mock

import numpy as np
from parameterized import parameterized
from transformers import LlamaConfig

from maxtext.checkpoint_conversion.utils import utils


class HfHubOutputPathTest(unittest.TestCase):
  """`save_model_files` must create and upload to exactly `<org>/<repo>`."""

  @parameterized.expand(
      [
          ("org_starts_with_f", "facebook-research/tiny-llama"),
          ("org_starts_with_h", "hf-internal-testing/tiny-llama"),
          ("org_starts_with_fh", "fhai/model"),
          ("plain_org", "my-user/my-model"),
      ]
  )
  def test_save_model_files_uses_full_repo_id(self, _, repo_id):
    config = LlamaConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, vocab_size=16)
    weights = {"model.embed_tokens.weight": np.ones((16, 8), dtype=np.float32)}
    created, uploaded = [], []
    fake_api = mock.MagicMock()
    fake_api.create_repo.side_effect = lambda repo_id, **_: created.append(repo_id)
    fake_api.upload_file.side_effect = lambda path_in_repo, repo_id, **_: uploaded.append((path_in_repo, repo_id))

    with (
        mock.patch.object(utils, "HfApi", return_value=fake_api),
        mock.patch.object(utils, "repo_exists", return_value=False),
    ):
      utils.save_model_files(weights, config, tokenizer=None, processor=None, output_dir=f"hf://{repo_id}")

    self.assertEqual(created, [repo_id])
    self.assertEqual(
        sorted(uploaded),
        [(utils.SAFE_TENSORS_CONFIG_FILE, repo_id), (utils.SAFE_TENSORS_WEIGHTS_FILE, repo_id)],
    )

  def test_sharded_index_upload_uses_full_repo_id(self):
    repo_id = "hf-org/sharded"
    uploaded = []
    fake_api = mock.MagicMock()
    fake_api.upload_file.side_effect = lambda path_in_repo, repo_id, **_: uploaded.append((path_in_repo, repo_id))
    shards, index = utils.shard_checkpoint(
        {"a": np.ones((4,), dtype=np.float32), "b": np.ones((4,), dtype=np.float32)}, max_shard_size=16
    )
    self.assertIsNotNone(index)

    with mock.patch.object(utils, "HfApi", return_value=fake_api):
      utils.save_weight_files(shards, index, "/nonexistent-local-dir", f"hf://{repo_id}")

    self.assertEqual({r for _, r in uploaded}, {repo_id})
    self.assertIn(utils.SAFE_TENSORS_INDEX_FILE, {p for p, _ in uploaded})


if __name__ == "__main__":
  unittest.main()
