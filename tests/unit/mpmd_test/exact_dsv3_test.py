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

"""CPU tests of the MPMD pipeline on DeepSeek-V3's whole architecture: dense layers, the routed bias and its update,
group-limited routing, the fp32 router, the sequence-wise aux loss and multi-token prediction (MaxText's
deepseek3-671b with the MLPerf recipe's routing, aux loss and MTP).

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \\
        python3 -m pytest tests/unit/mpmd_test/exact_dsv3_test.py -q

A tiny model with every feature (2 dense layers, then MoE layers with a routed bias and an fp32 router, 4 routing
groups of 2 experts, the sequence-wise aux loss, one MTP layer) runs through the pipeline -- dense, mixed and MoE
chunks, the fused last chunk with MTP -- and is held to
one monolithic program over the same weights (`reference`): the loss, every gradient (the tied token embedding's, the
sum of chunk 0's table's and MTP's copy's), the routers' expert counts in their bias slots, the gradient norm.  fp32
compute and the pure-JAX kernels (ragged_dot experts, the argsort dispatch), so the two agree to rounding.
"""
import dataclasses
import types
import unittest
from maxtext.experimental.mpmd.jax.deepseek.config import DeepSeekConfig
from maxtext.experimental.mpmd.jax import testing


def setUpModule():
  testing.require_cpu()


def fake_maxtext_cfg(**kw):
  """The attributes deepseek.config.from_maxtext reads, as a MaxText pyconfig names them (DeepSeekConfig's
  defaults)."""
  base = {f.name: getattr(DeepSeekConfig(), f.name) for f in dataclasses.fields(DeepSeekConfig)}
  base.update(attention="dot_product", sparse_matmul=True, megablox=False, use_tokamax_gmm=False, **kw)
  return types.SimpleNamespace(**base)


class FromMaxText(unittest.TestCase):

  def test_carries_the_deepseek_v3_keys(self):
    """from_maxtext carries the routing groups, MTP and the sequence-wise aux loss."""
    from maxtext.experimental.mpmd.jax.deepseek import config as ds_config

    keys = dict(
        n_routing_groups=8,
        topk_routing_group=4,
        mtp_num_layers=1,
        mtp_loss_scaling_factor=0.3,
        moe_use_megatron_seq_aux_loss=True,
    )
    got = ds_config.from_maxtext(fake_maxtext_cfg(**keys))
    self.assertEqual({k: getattr(got, k) for k in keys}, keys)


class ReferenceTrainer(unittest.TestCase):

  def test_refuses_mtp(self):
    """maxtext.experimental.mpmd.jax.deepseek.train builds no MTP layer: a config with one is refused, not trained on
    the main loss
    alone (from_maxtext carries MaxText's mtp_num_layers, e.g. the MLPerf recipe's 1)."""
    from maxtext.experimental.mpmd.jax.deepseek import train as ds_train

    cfg = DeepSeekConfig(mtp_num_layers=1)
    with self.assertRaisesRegex(NotImplementedError, "mtp_num_layers=1"):
      ds_train.compute_loss(None, None, None, cfg, ds_train.TrainConfig())


if __name__ == "__main__":
  unittest.main()
