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

"""Tests for the batch-split schedule's unquantized Megablox GMMs (deepseek_batchsplit, batch_split_use_megablox).

Megablox is a TPU kernel; these replace it with stand-ins, so they run on CPU.
"""

import functools
import unittest
from unittest import mock

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np

from maxtext.configs import pyconfig
from maxtext.layers import moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.models import deepseek_batchsplit
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path

# The routed experts' GMM tile sizes, each given its own value so that two entries swapped in a tiling show.
TILE_NAMES = tuple(
    f"{weight}_tile_{kernel}_{dim}"
    for weight in ("wi", "wo")
    for kernel in ("fwd", "dlhs", "drhs")
    for dim in ("batch_seq", "embed_dim", "mlp_dim")
)
TILES = {name: 8 * (index + 1) for index, name in enumerate(TILE_NAMES)}
EMB_DIM, MLP_DIM = 32, 16  # unequal, so a GMM's rows say which weight it multiplies by


def _config(**overrides):
  """deepseek3-tiny at EMB_DIM / MLP_DIM, in float32, with the TILES and routed experts on Megablox."""
  return pyconfig.initialize(
      [None, get_test_config_path()],
      run_name="deepseek_batchsplit_test",
      enable_checkpointing=False,
      model_name="deepseek3-tiny",
      override_model_config=True,
      base_emb_dim=EMB_DIM,
      base_mlp_dim=MLP_DIM,
      base_moe_mlp_dim=MLP_DIM,
      dtype="float32",
      weight_dtype="float32",
      megablox=True,
      sparse_matmul=True,
      per_device_batch_size=1,
      max_target_length=8,
      **TILES,
      **overrides,
  )


def _weight_of(lhs):
  """The routed-expert weight a GMM of `lhs` multiplies by: wi_0 / wi_1 take the embeddings, wo the MLP activations."""
  return {EMB_DIM: "wi", MLP_DIM: "wo"}[lhs.shape[-1]]


def _routed_moe_tilings(cfg):
  """{"wi" | "wo": the tilings RoutedMoE hands Megablox for that weight's GMMs}, from tracing its forward pass."""
  mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
  tilings = {}

  def recording_gmm(lhs, rhs, group_sizes, preferred_element_type, tiling, **unused):
    del group_sizes, unused
    tilings.setdefault(_weight_of(lhs), set()).add(tuple(tiling))
    return jnp.zeros((lhs.shape[0], rhs.shape[-1]), preferred_element_type)

  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    layer = nnx.eval_shape(
        lambda: moe.RoutedMoE(
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed", "mlp"),
            intermediate_dim=cfg.moe_mlp_dim,
            dtype=cfg.dtype,
            weight_dtype=cfg.weight_dtype,
            rngs=nnx.Rngs(0),
        )
    )
    graphdef, state = nnx.split(layer)
    inputs = jax.ShapeDtypeStruct((jax.device_count(), cfg.max_target_length, cfg.emb_dim), cfg.dtype)
    with mock.patch.object(moe.mblx, "gmm", side_effect=recording_gmm):
      jax.eval_shape(lambda state, inputs: nnx.merge(graphdef, state)(inputs), state, inputs)
  return tilings


def _megablox_stand_in(calls):
  """megablox.gmm for CPU: jax.lax.ragged_dot, recording each call's (rows, tiling) by weight in `calls`.

  Like the kernel, it leaves the rows in no group unwritten (NaN here), in its output and in its lhs gradient.
  """

  def gmm(lhs, rhs, *, group_sizes, preferred_element_type, tiling, **unused):
    del unused
    calls.setdefault(_weight_of(lhs), set()).add((lhs.shape[0], tuple(tiling)))
    in_a_group = (jnp.arange(lhs.shape[0]) < jnp.sum(group_sizes))[:, None]
    ragged_dot = functools.partial(
        jax.lax.ragged_dot, group_sizes=group_sizes, preferred_element_type=preferred_element_type
    )

    @jax.custom_vjp
    def kernel(lhs, rhs):
      return jnp.where(in_a_group, ragged_dot(lhs, rhs), jnp.nan)

    def kernel_fwd(lhs, rhs):
      return kernel(lhs, rhs), (lhs, rhs)

    def kernel_bwd(operands, grad):
      lhs_grad, rhs_grad = jax.vjp(ragged_dot, *operands)[1](grad)
      return jnp.where(in_a_group, lhs_grad, jnp.nan), rhs_grad

    kernel.defvjp(kernel_fwd, kernel_bwd)
    return kernel(lhs, rhs)

  return gmm


class MegabloxTilingTest(unittest.TestCase):

  def test_tiles_each_weight_as_routed_moe_does(self):
    """megablox_tiling gives a routed-expert weight's GMM the 9 tile sizes RoutedMoE gives Megablox for it, in its
    order: forward (m, k, n), dlhs (m, n, k), drhs (m, k, n), with m the routed rows, k the contracting dimension
    (embed for wi, mlp for wo) and n the output one. Each of the 18 sizes is read once."""
    cfg = _config()
    tilings = {weight: deepseek_batchsplit.megablox_tiling(cfg, weight) for weight in ("wi", "wo")}
    self.assertEqual(_routed_moe_tilings(cfg), {weight: {tiling} for weight, tiling in tilings.items()})
    self.assertCountEqual(tilings["wi"] + tilings["wo"], TILES.values())


class PaddedRowsTest(unittest.TestCase):

  def test_pads_to_a_multiple_of_every_m_tile(self):
    """Megablox needs the rows to divide into the m tiles of its forward, dlhs and drhs kernels (tiling entries 0, 3
    and 6): they are padded up to the least common multiple of the three, which the other entries do not change."""
    padded_rows = deepseek_batchsplit._padded_rows  # pylint: disable=protected-access
    tiling = (128, 7, 11, 256, 13, 17, 384, 19, 23)  # m tiles 128, 256 and 384: a multiple of 768
    for rows, padded in ((0, 0), (1, 768), (767, 768), (768, 768), (769, 1536)):
      self.assertEqual(padded_rows(rows, tiling), padded, rows)
    other_k_and_n = (128, 512, 1024, 256, 2048, 4096, 384, 8192, 1)
    for rows in range(0, 2000, 37):
      self.assertEqual(padded_rows(rows, other_k_and_n), padded_rows(rows, tiling), rows)
    # A tiling from the config: the TILES' wo m tiles are 80, 104 and 128, whose least common multiple is 8320.
    self.assertEqual(padded_rows(10, deepseek_batchsplit.megablox_tiling(_config(), "wo")), 8320)


class UnquantizedMegabloxTest(unittest.TestCase):

  def test_runs_each_weight_on_its_tiling_and_zeroes_what_megablox_leaves(self):
    """With batch_split_use_megablox compute_gating's GMMs (wi_0, wi_1) take wi's tiling and compute_linear's (wo)
    wo's, their rows padded to the tiling's m tiles. Megablox leaves the rows in no group unwritten: the GMMs zero
    them in their output and lhs gradient, so values and gradients are those of the ragged_dot path."""
    batch_split = {"use_batch_split_schedule": True, "batch_split_factor": 2}
    megablox_cfg = _config(batch_split_use_megablox=True, **batch_split)
    ragged_dot_cfg = _config(**batch_split)
    rows, experts = 10, 3
    group_sizes = jnp.array([3, 0, 4], jnp.int32)  # 7 of the 10 rows routed, none to expert 1
    keys = jax.random.split(jax.random.key(0), 6)
    operands = (
        jax.random.normal(keys[0], (rows, EMB_DIM)),
        jax.random.normal(keys[1], (experts, EMB_DIM, MLP_DIM)),
        jax.random.normal(keys[2], (experts, EMB_DIM, MLP_DIM)),
        jax.random.normal(keys[3], (experts, MLP_DIM, EMB_DIM)),
    )
    routing_weights = jax.random.uniform(keys[4], (rows,))
    cotangent = jax.random.normal(keys[5], (rows, EMB_DIM))

    def routed_experts(cfg, inputs, w0, w1, wo):
      layer_w0, layer_w1 = deepseek_batchsplit.compute_gating(inputs, w0, w1, group_sizes, dtype=jnp.float32, config=cfg)
      return deepseek_batchsplit.compute_linear(
          layer_w0, layer_w1, wo, group_sizes, routing_weights, dtype=jnp.float32, config=cfg
      )

    calls = {}
    with mock.patch.object(deepseek_batchsplit.megablox, "gmm", side_effect=_megablox_stand_in(calls)):
      out, vjp = jax.vjp(functools.partial(routed_experts, megablox_cfg), *operands)
      grads = vjp(cotangent)
    padded_rows = deepseek_batchsplit._padded_rows  # pylint: disable=protected-access
    want = {}
    for weight in ("wi", "wo"):
      tiling = deepseek_batchsplit.megablox_tiling(megablox_cfg, weight)
      want[weight] = {(padded_rows(rows, tiling), tiling)}
    self.assertEqual(calls, want)
    want_out, want_vjp = jax.vjp(functools.partial(routed_experts, ragged_dot_cfg), *operands)

    def assert_close(mine, theirs, name):
      # The two paths sum in different orders, about 2e-7 of each tensor's scale apart in float32 (more on some jax
      # versions): an absolute tolerance on the scale of the tensor, not of each element.
      np.testing.assert_allclose(mine, theirs, rtol=1e-5, atol=1e-6 * float(np.abs(theirs).max()), err_msg=name)

    assert_close(out, want_out, "out")
    self.assertFalse(np.any(out[7:]))
    for name, grad, want_grad in zip(("inputs", "w0", "w1", "wo"), grads, want_vjp(cotangent)):
      assert_close(grad, want_grad, name)


if __name__ == "__main__":
  unittest.main()
