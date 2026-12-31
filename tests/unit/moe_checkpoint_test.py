# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for optional TransformerEngine MoE arguments."""

# These tests directly exercise the private checkpoint compatibility helper.
# pylint: disable=protected-access

import contextlib
import io
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import pytest
from maxtext.configs import pyconfig
from maxtext.layers import initializers
from maxtext.layers import moe
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path


def test_te_moe_checkpoint_kwargs_for_supported_signature():
  def te_moe(
      *,
      wi_0_checkpoint_name=None,
      wi_1_checkpoint_name=None,
      wo_checkpoint_name=None,
      dispatch_checkpoint_name=None,
      combine_checkpoint_name=None,
  ):
    del wi_0_checkpoint_name, wi_1_checkpoint_name, wo_checkpoint_name
    del dispatch_checkpoint_name, combine_checkpoint_name

  assert moe._get_te_moe_checkpoint_kwargs(te_moe) == {
      "wi_0_checkpoint_name": "moe_mlpwi_0",
      "wi_1_checkpoint_name": "moe_mlpwi_1",
      "wo_checkpoint_name": "moe_mlpwo",
      "dispatch_checkpoint_name": "te_moe_dispatch_remat_location",
  }


def test_te_moe_checkpoint_kwargs_for_previous_signature():
  def te_moe(*, wi_0_checkpoint_name=None, wi_1_checkpoint_name=None, wo_checkpoint_name=None):
    del wi_0_checkpoint_name, wi_1_checkpoint_name, wo_checkpoint_name

  assert moe._get_te_moe_checkpoint_kwargs(te_moe) == {
      "wi_0_checkpoint_name": "moe_mlpwi_0",
      "wi_1_checkpoint_name": "moe_mlpwi_1",
      "wo_checkpoint_name": "moe_mlpwo",
  }


def test_te_moe_checkpoint_kwargs_for_partial_signature():
  def older_te_moe(*, wi_0_checkpoint_name=None, wi_1_checkpoint_name=None):
    del wi_0_checkpoint_name, wi_1_checkpoint_name

  assert moe._get_te_moe_checkpoint_kwargs(older_te_moe) == {
      "wi_0_checkpoint_name": "moe_mlpwi_0",
      "wi_1_checkpoint_name": "moe_mlpwi_1",
  }


def test_te_moe_checkpoint_kwargs_for_ep_only_signature():
  def te_moe(*, dispatch_checkpoint_name=None):
    del dispatch_checkpoint_name

  assert moe._get_te_moe_checkpoint_kwargs(te_moe) == {
      "dispatch_checkpoint_name": "te_moe_dispatch_remat_location",
  }


def test_te_moe_checkpoint_kwargs_for_legacy_signature():
  def te_moe():
    pass

  assert moe._get_te_moe_checkpoint_kwargs(te_moe) == {}


def test_te_moe_cudnn_gmm_fusion_default_is_omitted():
  assert not moe._get_te_moe_cudnn_gmm_fusion_kwargs(False)


def test_te_moe_cudnn_gmm_fusion_can_be_disabled():
  assert moe._get_te_moe_cudnn_gmm_fusion_kwargs(True) == {"use_cudnn_fusion": False}


def test_te_moe_weight_layout_is_standard_when_supported():
  def te_moe(*, cudnn_native_weight_layout=None):
    del cudnn_native_weight_layout

  assert moe._get_te_moe_weight_layout_kwargs(te_moe) == {"cudnn_native_weight_layout": False}


def test_te_moe_weight_layout_is_omitted_for_older_signature():
  def te_moe():
    pass

  assert not moe._get_te_moe_weight_layout_kwargs(te_moe)


@pytest.mark.parametrize("wrapped", [True, False])
def test_moe_routed_output_checkpoint_wrapped_and_routed_only(wrapped: bool):
  def make_cfg(location: str):
    return pyconfig.initialize(
        [None, get_test_config_path()],
        run_name=f"moe_ckpt_{int(wrapped)}_{location}",
        remat_policy="custom",
        moe_routed_output=location,
        enable_checkpointing=False,
        dtype="float32",
        weight_dtype="float32",
        matmul_precision="highest",
        max_target_length=4,
        max_prefill_predict_length=1,
        per_device_batch_size=1,
        num_experts=4,
        num_experts_per_tok=2,
        shared_experts=1 if wrapped else 0,
        base_emb_dim=32,
        base_mlp_dim=32,
        base_moe_mlp_dim=32,
        sparse_matmul=True,
        megablox=False,
        capacity_factor=-1,
        skip_jax_distributed_system=True,
    )

  cfg_dev = make_cfg("device")
  cfg_rem = make_cfg("remat")
  mesh = Mesh(maxtext_utils.create_device_mesh(cfg_dev), cfg_dev.mesh_axes)
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_dev.logical_axis_rules):
    if wrapped:
      block = moe.RoutedAndSharedMoE(
          config=cfg_dev,
          mesh=mesh,
          kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", None),
          dtype=cfg_dev.dtype,
          weight_dtype=cfg_dev.weight_dtype,
          rngs=nnx.Rngs(params=0),
      )
    else:
      block = moe.RoutedMoE(
          config=cfg_dev,
          num_experts=cfg_dev.num_experts,
          num_experts_per_tok=cfg_dev.num_experts_per_tok,
          mesh=mesh,
          kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          dtype=cfg_dev.dtype,
          weight_dtype=cfg_dev.weight_dtype,
          rngs=nnx.Rngs(params=0),
      )
    graphdef, params, rest = nnx.split(block, nnx.Param, ...)
    inputs = jax.random.normal(
        jax.random.PRNGKey(1), (int(cfg_dev.per_device_batch_size) * jax.device_count(), 4, cfg_dev.emb_dim), jnp.float32
    )

    def make_loss(cfg):
      save_names, offload_names = maxtext_utils.get_save_and_offload_names(cfg)
      policy = jax.checkpoint_policies.save_and_offload_only_these_names(
          names_which_can_be_saved=save_names,
          names_which_can_be_offloaded=offload_names,
          offload_src="device",
          offload_dst="pinned_host",
      )
      return jax.checkpoint(lambda p, x: jnp.sum(jnp.square(nnx.merge(graphdef, p, rest)(x)[0])), policy=policy)

    loss_dev = make_loss(cfg_dev)
    loss_rem = make_loss(cfg_rem)
    fwd_jaxpr = jax.make_jaxpr(lambda p, x: nnx.merge(graphdef, p, rest)(x)[0])(params, inputs).jaxpr

    def _count_tag(jpr):
      hits = sum(1 for e in jpr.eqns if e.primitive.name == "name" and e.params.get("name") == "moe_routed_output")
      for e in jpr.eqns:
        for v in e.params.values():
          sub = getattr(v, "jaxpr", v)
          if hasattr(sub, "eqns"):
            hits += _count_tag(sub)
      return hits

    assert _count_tag(fwd_jaxpr) == 1

    def _saved_lines(loss_fn):
      buf = io.StringIO()
      with contextlib.redirect_stdout(buf):
        jax.ad_checkpoint.print_saved_residuals(loss_fn, params, inputs)
      return [ln for ln in buf.getvalue().splitlines() if "named 'moe_routed_output'" in ln]

    saved_dev = _saved_lines(loss_dev)
    saved_rem = _saved_lines(loss_rem)
    assert len(saved_dev) == 1
    shape_str = ",".join(str(d) for d in inputs.shape)
    assert f"float32[{shape_str}]" in saved_dev[0] or f"f32[{shape_str}]" in saved_dev[0]
    (tag,) = [
        eqn for eqn in fwd_jaxpr.eqns if eqn.primitive.name == "name" and eqn.params.get("name") == "moe_routed_output"
    ]
    assert tag.outvars[0] is fwd_jaxpr.outvars[0]
    assert not saved_rem

    val_d, grads_d = jax.jit(jax.value_and_grad(loss_dev, argnums=(0, 1)))(params, inputs)
    val_r, grads_r = jax.jit(jax.value_and_grad(loss_rem, argnums=(0, 1)))(params, inputs)
    np.testing.assert_allclose(np.asarray(val_d), np.asarray(val_r), rtol=1e-5, atol=1e-5)
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5), grads_d, grads_r
    )
