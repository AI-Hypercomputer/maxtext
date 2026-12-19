# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for excluding unused embedding tables in untied vocab tiling."""

from types import SimpleNamespace
import unittest

from maxtext.utils import vocabulary_tiling


class VocabTilingUntiedSkipTest(unittest.TestCase):

  def test_untied_model_with_logits_dense_excludes_embeddings(self):
    model = SimpleNamespace(
        decoder=SimpleNamespace(logits_dense=object(), token_embedder=object()),
        config=SimpleNamespace(logits_via_embedding=False, tie_word_embeddings=False),
    )
    cfg = SimpleNamespace(logits_via_embedding=False)
    keys = vocabulary_tiling._resolve_output_head_path_keys(model, cfg, None)
    self.assertNotIn("token_embedder", keys)
    self.assertNotIn("shared_embedding", keys)
    self.assertIn("logits_dense", keys)
    self.assertIn("decoder_norm", keys)

  def test_untied_model_with_lm_head_excludes_embeddings(self):
    model = SimpleNamespace(
        lm_head=object(),
        token_embedder=object(),
        config=SimpleNamespace(logits_via_embedding=False, tie_word_embeddings=False),
    )
    cfg = SimpleNamespace(logits_via_embedding=False)
    keys = vocabulary_tiling._resolve_output_head_path_keys(model, cfg, None)
    self.assertNotIn("token_embedder", keys)
    self.assertIn("lm_head", keys)

  def test_tied_model_keeps_embeddings(self):
    model = SimpleNamespace(
        decoder=SimpleNamespace(logits_dense=object()),
        config=SimpleNamespace(logits_via_embedding=False, tie_word_embeddings=True),
    )
    cfg = SimpleNamespace(logits_via_embedding=False)
    keys = vocabulary_tiling._resolve_output_head_path_keys(model, cfg, None)
    self.assertIn("token_embedder", keys)
    self.assertIn("shared_embedding", keys)

    cfg_tied = SimpleNamespace(logits_via_embedding=True)
    model_untied = SimpleNamespace(
        lm_head=object(),
        config=SimpleNamespace(logits_via_embedding=False, tie_word_embeddings=False),
    )
    keys2 = vocabulary_tiling._resolve_output_head_path_keys(model_untied, cfg_tied, None)
    self.assertIn("token_embedder", keys2)

  def test_model_without_explicit_head_falls_back_to_default_keys(self):
    model = SimpleNamespace(
        decoder=SimpleNamespace(token_embedder=object()),
        config=SimpleNamespace(logits_via_embedding=False, tie_word_embeddings=False),
    )
    cfg = SimpleNamespace(logits_via_embedding=False)
    keys = vocabulary_tiling._resolve_output_head_path_keys(model, cfg, None)
    self.assertEqual(keys, vocabulary_tiling._OUTPUT_HEAD_PATH_KEYS)

  def test_explicit_head_path_keys_override(self):
    model = SimpleNamespace(lm_head=object())
    cfg = SimpleNamespace(logits_via_embedding=True)
    keys = vocabulary_tiling._resolve_output_head_path_keys(model, cfg, ("custom_head",))
    self.assertEqual(keys, ("custom_head",))


if __name__ == "__main__":
  unittest.main()
