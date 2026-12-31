# pylint: disable=not-callable,missing-function-docstring,unused-variable,redefined-outer-name
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""<Model> <component> against the HF reference: catches <one-line description of the difference>.

Template for a catching test (drop-in for tests/unit/, MaxText conventions). Fill in the places marked TODO.
Pick the cheapest test that isolates the difference:
  * small always-on difference (activation, cast): the component alone, at a tolerance just above the float32
    noise floor measured with the fix (e.g. noise 2e-6 -> rtol = atol = 1e-5);
  * dtype cast: assert the dtype of the intermediate, then compare values at atol = 1e-6;
  * input path the existing tests never run (several frames, packed rows, ...): exercise it at the existing
    tolerance;
  * index / position rule: exact integer comparison (np.testing.assert_array_equal) against the HF function;
  * weight mapping: several layers through the conversion hooks, every parameter randomised (including
    parameters initialised to 0 or 1), and assert that every MaxText parameter received a value.
The test must fail on the pinned commit and pass with the fix; keep both pytest logs.
"""

import os
import unittest

import numpy as np
import torch
import jax.numpy as jnp
from flax import nnx

from maxtext.configs import pyconfig
from maxtext.utils.globals import MAXTEXT_REPO_ROOT

# TODO: import the MaxText module, the HF module and config, and the repository's weight-copy helpers.


def _config():
  return pyconfig.initialize(
      ["", os.path.join(MAXTEXT_REPO_ROOT, "src", "maxtext", "configs", "base.yml")],
      model_name="TODO",
      matmul_precision="highest",
      dropout_rate=0.0,
      dtype="float32",
      dtype_mm="float32",
      weight_dtype="float32",
      float32_logits=True,
      skip_jax_distributed_system=True,
  )


class CatchingTest(unittest.TestCase):  # TODO: rename

  def test_component_matches_reference(self):  # TODO: rename after what it checks
    cfg = _config()
    torch.manual_seed(0)
    hf = None  # TODO: build the HF module (eval mode, float32)
    with torch.no_grad():
      for p in hf.parameters():
        p.copy_(torch.randn_like(p) * (p.shape[-1] ** -0.5 if p.ndim > 1 else 0.5))
    mt = None  # TODO: build the MaxText module with nnx.Rngs(0), then copy weights with the repo's helpers
    x = np.random.default_rng(0).standard_normal((1, 64, 128)).astype(np.float32)  # TODO: real input shape/path
    with torch.no_grad():
      ref = hf(torch.from_numpy(x)).numpy()
    got = np.asarray(mt(jnp.asarray(x)))
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5, err_msg="TODO: what differs")
    del nnx  # keep the import used in the template


if __name__ == "__main__":
  unittest.main()
