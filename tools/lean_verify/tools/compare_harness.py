# pylint: disable=missing-function-docstring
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

"""Side-by-side numeric comparison of a reference (HF, PyTorch) layer and its translation (MaxText, JAX).

Runs both on the same weights and inputs, once as shipped and once per variant (a variant neutralises one
difference on one side). For each (input, variant) it reports the max and mean absolute difference, the
reference magnitude, and the fraction of the existing unit test's tolerance that the difference uses
(> 1.0 means the existing test would fail).

The model-specific part lives in an adapter module that defines:
  mt_config()                       -> MaxText config (float32, matmul_precision="highest")
  build_hf(cfg), build_mt(cfg)      -> the two modules
  copy_weights(hf, mt)              -> randomise every reference parameter, copy through the repo's own path
  make_inputs(cfg, seed)            -> {input_name: numpy array}
  run_hf(hf, x), run_mt(mt, x)      -> numpy outputs
  VARIANTS                          -> {name: callable(hf) -> context manager}; include "shipped"

Usage (from the MaxText repository root, CPU is enough):
  PYTHONPATH=src:. JAX_PLATFORMS=cpu python path/to/compare_harness.py --adapter path/to/adapter.py \\
      [--rtol 1e-2 --atol 2e-2] [--out NUMERIC_raw.json]
"""

import argparse
import importlib.util
import json

import numpy as np


def stats(got, ref, rtol, atol):
  diff = np.abs(got - ref)
  tol = atol + rtol * np.abs(ref)  # numpy.testing.assert_allclose passes iff diff <= tol everywhere
  return {
      "max_abs": float(diff.max()),
      "mean_abs": float(diff.mean()),
      "ref_abs_max": float(np.abs(ref).max()),
      "frac_of_tolerance": float((diff / tol).max()),
      "existing_test_would_fail": bool((diff > tol).any()),
  }


def load_adapter(path):
  spec = importlib.util.spec_from_file_location("adapter", path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def compare(ad, rtol, atol, seed):
  import torch  # pylint: disable=import-outside-toplevel

  torch.manual_seed(seed)
  cfg = ad.mt_config()
  hf, mt = ad.build_hf(cfg), ad.build_mt(cfg)
  ad.copy_weights(hf, mt)
  report = {"tolerance": {"rtol": rtol, "atol": atol}, "results": {}}
  for input_name, x in ad.make_inputs(cfg, seed).items():
    for variant, ctx in ad.VARIANTS.items():
      with ctx(hf):
        report["results"][f"{input_name} | {variant}"] = stats(ad.run_mt(mt, x), ad.run_hf(hf, x), rtol, atol)
  return report


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--adapter", required=True)
  ap.add_argument("--rtol", type=float, default=1e-2, help="rtol of the existing unit test")
  ap.add_argument("--atol", type=float, default=2e-2, help="atol of the existing unit test")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", default=None)
  a = ap.parse_args()
  text = json.dumps(compare(load_adapter(a.adapter), a.rtol, a.atol, a.seed), indent=1)
  print(text)
  if a.out:
    with open(a.out, "w", encoding="utf-8") as f:
      f.write(text + "\n")


if __name__ == "__main__":
  main()
