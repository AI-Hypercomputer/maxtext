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

"""Regression test: checkpoint export must not write garbage for non-contiguous arrays.

safetensors' numpy backend (0.8.0) writes a non-contiguous array's raw buffer and ignores strides, so a transposed
view is saved with the right shape but the wrong values and no warning.
"""

import os
import tempfile
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from safetensors.numpy import load as safetensors_load

from maxtext.checkpoint_conversion.utils import utils as conversion_utils

_SHARD = "model-00001-of-00001.safetensors"


def _transposed_view():
  view = np.arange(32 * 18, dtype=np.float32).reshape(32, 18).T
  assert not view.flags["C_CONTIGUOUS"]
  return view


class SaveWeightFilesContiguityTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("gcs_sharded", "gs://bucket/out", True),
      ("gcs_single_file", "gs://bucket/out", False),
      ("local_sharded", None, True),
  )
  def test_non_contiguous_arrays_round_trip(self, gcs_dir, sharded):
    weights = {"w": _transposed_view()}
    self.assertFalse(weights["w"].flags["C_CONTIGUOUS"])
    expected = np.ascontiguousarray(weights["w"])
    saved = {}

    def fake_upload(local_file, gs_bucket_path, remove_local_file_after_upload=False):
      del remove_local_file_after_upload
      with open(local_file, "rb") as f:
        saved[os.path.basename(gs_bucket_path)] = f.read()

    with tempfile.TemporaryDirectory() as local_dir:
      output_dir = gcs_dir or local_dir
      if sharded:
        shards = {_SHARD: weights}
        index = {"metadata": {"total_size": expected.nbytes}, "weight_map": {"w": _SHARD}}
      else:
        shards, index = weights, None
      with mock.patch.object(conversion_utils, "upload_file_to_gcs", side_effect=fake_upload):
        conversion_utils.save_weight_files(shards, index, local_dir, output_dir)

      file_name = _SHARD if sharded else conversion_utils.SAFE_TENSORS_WEIGHTS_FILE
      if gcs_dir:
        data = saved[file_name]
      else:
        with open(os.path.join(local_dir, file_name), "rb") as f:
          data = f.read()

    np.testing.assert_array_equal(safetensors_load(data)["w"], expected)


if __name__ == "__main__":
  absltest.main()
