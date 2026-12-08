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

"""Tests for the MPMD pipeline's loss (train_step.py) under --shard_mode=explicit, on CPU devices.

Under sharding in types every array's type carries its sharding: the loss's operands must agree on it, and the cotangent
the cross-entropy's custom VJP returns must have the logits' type. These run the loss on its own, without a model.
"""

# pylint: disable=protected-access

import unittest
from unittest import mock

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np

from maxtext.experimental.mpmd.partir import mesh_utils
from maxtext.experimental.mpmd.partir import models
from maxtext.experimental.mpmd.partir import train_step as ts

# [batch, length, vocab] logits and [batch, length] targets.
LOGITS = np.random.default_rng(0).standard_normal((8, 4, 16)).astype(np.float32)
TARGETS = np.random.default_rng(1).integers(0, 16, size=(8, 4), dtype=np.int32)


def cpu_devices(count):
  """The first `count` CPU devices, or a skip when there are fewer."""
  devices = jax.devices("cpu")
  if len(devices) < count:
    raise unittest.SkipTest(f"needs {count} CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count={count})")
  return devices[:count]


def stage_mesh(*, explicit=True, batch_split=False):
  """A stage mesh of fsdp=2 x expert=2 CPU devices (the 4 MaxText's CPU tests run with), its axes Explicit unless
  `explicit` is False; with `batch_split`, data=1 x fsdp=2 x expert=2."""
  return mesh_utils.create_stage_meshes(cpu_devices(4), 1, 2, 2, batch_split=batch_split, explicit=explicit).meshes["m0"]


def cross_entropy(logits, targets, mask):
  """The mean log-softmax cross-entropy over the tokens `mask` keeps, and its gradient w.r.t. the logits, in float64."""
  shifted = np.asarray(logits, np.float64) - np.max(logits, axis=-1, keepdims=True)
  log_z = np.log(np.sum(np.exp(shifted), axis=-1))
  token_loss = log_z - np.take_along_axis(shifted, targets[..., None], axis=-1)[..., 0]
  weights = mask / np.sum(mask)
  one_hot = np.eye(logits.shape[-1])[targets]
  return np.sum(token_loss * weights), (np.exp(shifted - log_z[..., None]) - one_hot) * weights[..., None]


class SparseCrossEntropyTest(unittest.TestCase):

  def test_logits_gradient_typed_like_the_logits_under_explicit_sharding(self):
    """With Explicit axes the custom VJP's cotangent must have the logits' type, and the one-hot it subtracts follows
    the targets'. Logits split over fsdp in the batch and targets over expert in the length: the gradient comes back
    typed and laid out as the logits, with log-softmax's values."""
    mesh = stage_mesh()
    logits = jax.device_put(LOGITS, NamedSharding(mesh, P("fsdp", None, None)))
    targets = jax.device_put(TARGETS, NamedSharding(mesh, P(None, "expert")))
    with jax.set_mesh(mesh):
      loss, grad = jax.jit(jax.value_and_grad(lambda x, t: jnp.mean(ts._sparse_cross_entropy_with_logits(x, t))))(
          logits, targets
      )
    self.assertEqual(jax.typeof(grad), jax.typeof(logits))
    self.assertEqual(grad.sharding, logits.sharding)
    want_loss, want_grad = cross_entropy(LOGITS, TARGETS, np.ones(TARGETS.shape))
    np.testing.assert_allclose(loss, want_loss, rtol=1e-6)
    np.testing.assert_allclose(grad, want_grad, rtol=1e-5, atol=1e-8)


class LikeBatchOfTest(unittest.TestCase):

  def test_takes_the_logits_batch_and_length_sharding_under_explicit_sharding(self):
    """Targets or segment ids ([batch, length]) are resharded to the logits' batch and length shardings, whatever their
    own: on the batch-split stage mesh a layout that names its size-1 data axis and one that drops it are different
    types, either way round; on an fsdp x expert mesh, so are a batch over expert and one over fsdp, split again in
    the length over expert."""
    for batch_split, logits_spec, spec in (
        (True, P(("data", "fsdp", "expert"), None, None), P(("fsdp", "expert"), None)),
        (True, P(("fsdp", "expert"), None, None), P(("data", "fsdp", "expert"), None)),
        (False, P("fsdp", "expert", None), P("expert", None)),
    ):
      with self.subTest(batch_split=batch_split, logits=logits_spec, x=spec):
        mesh = stage_mesh(batch_split=batch_split)
        logits = jax.device_put(LOGITS, NamedSharding(mesh, logits_spec))
        x = jax.device_put(TARGETS, NamedSharding(mesh, spec))
        with jax.set_mesh(mesh):
          like_logits = jax.jit(ts._like_batch_of)(x, logits)
        self.assertEqual(jax.typeof(like_logits).sharding.spec, P(*logits_spec[:2]))
        self.assertEqual(like_logits.sharding, NamedSharding(mesh, P(*logits_spec[:2])))
        np.testing.assert_array_equal(like_logits, TARGETS)

  def test_the_array_itself_without_explicit_axes(self):
    """On an Auto mesh, whose types carry no sharding, and with no mesh at all, it hands back the array it is given."""
    mesh = stage_mesh(explicit=False)
    for name, x, logits in (
        (
            "auto",
            jax.device_put(TARGETS, NamedSharding(mesh, P(None, "expert"))),
            jax.device_put(LOGITS, NamedSharding(mesh, P("fsdp", None, None))),
        ),
        ("no mesh", TARGETS, LOGITS),
    ):
      with self.subTest(name):
        self.assert_handed_back(x, logits)

  def assert_handed_back(self, x, logits):
    """Traces _like_batch_of(x, logits): it must return `x` itself, adding nothing to the program."""
    handed_back = []

    def like_batch_of(x, logits):
      result = ts._like_batch_of(x, logits)
      handed_back.append(result is x)
      return result

    jaxpr = jax.make_jaxpr(like_batch_of)(x, logits)
    self.assertEqual((handed_back, jaxpr.jaxpr.eqns), ([True], []))


class ComputeLossTest(unittest.TestCase):

  def test_loss_head_lays_targets_and_segments_out_as_the_logits_under_explicit_sharding(self):
    """compute_loss's loss head reshards the targets and segment ids to the logits' layout (_like_batch_of) before it
    gathers the target logits and masks the padding: here logits that name the batch-split stage mesh's size-1 data
    axis, and a batch that drops it, as the stage's batch is laid out. The loss and its gradient are the unsharded
    ones, padding left out. models.forward is replaced by a stand-in that returns the logits it is given as the
    parameters, so that the gradient is the logits'."""
    mesh = stage_mesh(batch_split=True)
    params = {"logits": jax.device_put(LOGITS, NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None)))}
    segmentation = np.ones(TARGETS.shape, np.int32)
    segmentation[:, -1] = 0  # padding
    batch = jax.device_put(
        {"targets": TARGETS, "targets_segmentation": segmentation},
        NamedSharding(mesh, P(("fsdp", "expert"), None)),
    )
    graphdef = object()

    def forward(given_graphdef, given_params, given_batch, **unused_kwargs):
      self.assertIs(given_graphdef, graphdef)
      self.assertEqual(set(given_batch), {"targets", "targets_segmentation"})
      return given_params["logits"]

    def loss_fn(p, b):
      return ts.compute_loss(graphdef, p, b, vocab_size=LOGITS.shape[-1], wrap=models.UNWRAPPED)

    with mock.patch.object(models, "forward", forward), jax.set_mesh(mesh):
      loss, grads = jax.jit(jax.value_and_grad(loss_fn))(params, batch)
    self.assertEqual(jax.typeof(grads["logits"]), jax.typeof(params["logits"]))
    want_loss, want_grad = cross_entropy(LOGITS, TARGETS, segmentation)
    np.testing.assert_allclose(loss, want_loss, rtol=1e-6)
    np.testing.assert_allclose(grads["logits"], want_grad, rtol=1e-5, atol=1e-8)
    self.assertEqual(np.count_nonzero(np.asarray(grads["logits"])[:, -1]), 0)  # the padding has no gradient


if __name__ == "__main__":
  unittest.main()
