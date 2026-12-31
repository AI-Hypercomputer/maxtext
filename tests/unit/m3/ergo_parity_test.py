# Copyright 2026 Google LLC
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

"""Torch-free core numerical parity, negative-control, and config tests for Ergo m3."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import os
import pathlib
import sys
from typing import Any

_REPO_ROOT = pathlib.Path(os.path.abspath(__file__)).parents[3]
if __name__ == "__main__" and str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
  sys.path.insert(0, str(_SRC_ROOT))

from absl.testing import absltest  # pylint: disable=wrong-import-position
from maxtext.m3.models import ergo as m3_ergo  # pylint: disable=wrong-import-position
from tests.unit.m3 import ergo_provenance_test as prov  # pylint: disable=wrong-import-position


def _make_ergo_cfg(hf_dict: Mapping[str, Any], dtype_str: str) -> m3_ergo.ErgoConfig:
  return m3_ergo.ErgoConfig.from_config(
      hf_dict,
      dtype=dtype_str,
      weight_dtype=dtype_str,
      sparse_matmul=False,
      use_tokamax_gmm=False,
      use_gmm_v2=False,
      scan_layers=True,
  )


@dataclasses.dataclass(frozen=True)
class _M3DisabledConfig:
  use_m3_model: bool = False


class ErgoParityTest(absltest.TestCase):
  """Verifies Ergo m3 config invariants, primitives, attention, and parity."""

  def test_ergo_config_sentinels_and_validation(self):
    full = m3_ergo.ErgoConfig()
    self.assertEqual((full.vocab_size, full.hidden_size, full.num_hidden_layers), (262144, 8192, 64))
    self.assertEqual((full.num_attention_heads, full.num_key_value_heads, full.head_dim), (64, 8, 128))
    self.assertEqual((full.num_experts, full.num_experts_per_tok, full.sliding_window), (256, 8, 512))
    self.assertEqual((full.global_attention_every_n_layers, full.rms_norm_eps, full.rope_theta), (4, 1e-12, 1000000.0))

    mini = _make_ergo_cfg(prov.MINI_HF_CONFIG, "bfloat16")
    self.assertEqual((mini.hidden_size, mini.num_hidden_layers, mini.shared_intermediate_size), (256, 12, 256))
    self.assertEqual((mini.sliding_window, mini.dtype, mini.weight_dtype), (16, "bfloat16", "bfloat16"))
    self.assertEqual([mini.is_dense_layer(i) for i in range(12)], [i == 0 for i in range(12)])
    self.assertEqual([mini.is_sliding_layer(i) for i in range(12)], [i not in (3, 7, 11) for i in range(12)])

    direct = m3_ergo.ErgoConfig(dtype="bf16", weight_dtype="fp16")
    self.assertEqual((direct.dtype, direct.weight_dtype), ("bfloat16", "float16"))
    self.assertEqual(m3_ergo.ErgoConfig.from_config(direct, dtype="f16").dtype, "float16")
    comp = m3_ergo.ErgoConfig.from_hf_config_json({**prov.COMPONENT_HF_CONFIG, "dtype": "bf16", "weight_dtype": "fp64"})
    self.assertEqual((comp.dtype, comp.weight_dtype), ("bfloat16", "float64"))
    overridden = m3_ergo.ErgoConfig.from_config(prov.COMPONENT_HF_CONFIG, dtype="bf16", weight_dtype="f16")
    self.assertEqual((overridden.dtype, overridden.weight_dtype), ("bfloat16", "float16"))
    comp_f32 = m3_ergo.ErgoConfig.from_config({**prov.COMPONENT_HF_CONFIG, "torch_dtype": "fp32"})
    self.assertEqual((comp_f32.dtype, comp_f32.weight_dtype), ("float32", "float32"))
    self.assertEqual(
        m3_ergo.ErgoConfig.from_maxtext_config(prov.COMPONENT_HF_CONFIG, remat_policy="FULL").remat_policy,
        "full",
    )
    with self.assertRaisesRegex(ValueError, "Ergo requires use_m3_model=True"):
      m3_ergo.ErgoConfig.from_config(_M3DisabledConfig())
    with self.assertRaisesRegex(ValueError, "Ergo requires use_m3_model=True"):
      m3_ergo.ErgoConfig.from_config({**prov.COMPONENT_HF_CONFIG, "use_m3_model": False})
    with self.assertRaisesRegex(ValueError, "Unsupported dtype"):
      m3_ergo.ErgoConfig(dtype="not_a_dtype")

    base_sentinel_cfg = {**prov.MINI_HF_CONFIG, "sliding_window_size": 0, "inhomogeneous_layer_cycle_interval": 1}
    for k in ("sliding_window", "local_attention_window", "global_attention_every_n_layers"):
      base_sentinel_cfg.pop(k, None)
    resolved = m3_ergo.ErgoConfig.from_config(base_sentinel_cfg)
    self.assertEqual((resolved.sliding_window, resolved.global_attention_every_n_layers), (512, 4))

    clean_base = {
        k: v
        for k, v in prov.MINI_HF_CONFIG.items()
        if k
        not in (
            "local_attention_window",
            "sliding_window",
            "sliding_window_size",
            "global_attention_every_n_layers",
            "inhomogeneous_layer_cycle_interval",
        )
    }
    no_head_dim_base = {k: v for k, v in clean_base.items() if k != "head_dim"}
    with self.assertRaisesRegex(ValueError, "hidden_size"):
      m3_ergo.ErgoConfig.from_config({**no_head_dim_base, "hidden_size": 250})
    for bad_override, err_regex in (
        ({"sliding_window": 0}, "sliding_window"),
        ({"local_attention_window": -1}, "sliding_window"),
        ({"sliding_window_size": -2}, "sliding_window"),
        ({"global_attention_every_n_layers": 0}, "global_attention_every_n_layers"),
        ({"inhomogeneous_layer_cycle_interval": -2}, "global_attention_every_n_layers"),
        ({"num_hidden_layers": 6}, "num_hidden_layers"),
        ({"num_dense_blocks": 2}, "num_dense_blocks"),
        ({"remat_policy": "bad_policy"}, "remat_policy"),
        ({"rms_norm_eps": 0.0}, "rms_norm_eps"),
        ({"head_dim": 15}, "head_dim"),
        ({"dtype": "unknown_dt"}, "Unsupported dtype"),
        ({"hidden_size": 250, "head_dim": 0}, "hidden_size"),
    ):
      with self.assertRaisesRegex(ValueError, err_regex, msg=f"Expected ValueError for {bad_override}"):
        m3_ergo.ErgoConfig.from_config({**clean_base, **bad_override})


if __name__ == "__main__":
  absltest.main()
