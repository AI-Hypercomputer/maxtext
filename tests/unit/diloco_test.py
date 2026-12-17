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

"""Unit tests for SPMD DiLoCo scheduling."""

from types import SimpleNamespace

from absl.testing import absltest
from absl.testing import parameterized
import chex
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import optax

from maxtext.trainers.diloco import diloco

# Shared replica and layer counts across DiLoCo unit test suites.
_NUM_REPLICAS = 2
_NUM_LAYERS = 2
_NUM_FRAGMENTS = 3


def _make_diloco_mesh(*, num_replicas: int = _NUM_REPLICAS) -> Mesh:
  """Returns a `(diloco,)` mesh sized for available CPU/TPU devices."""
  devices = jax.devices()
  if len(devices) < num_replicas:
    raise absltest.SkipTest(f"Test requires >= {num_replicas} devices, got {len(devices)}.")
  return Mesh(np.array(devices[:num_replicas]), ("diloco",))


def _make_streaming_config(
    *,
    num_fragments: int = _NUM_FRAGMENTS,
    sync_period: int = _NUM_FRAGMENTS,
    delay_v: int = 2,
    alpha: float = 0.0,
) -> SimpleNamespace:
  """Builds a minimal streaming DiLoCo config namespace for schedule tests."""
  return SimpleNamespace(
      enable_streaming_diloco=True,
      num_diloco_replicas=_NUM_REPLICAS,
      num_decoder_layers=_NUM_LAYERS,
      num_diloco_fragments=num_fragments,
      diloco_sync_period=sync_period,
      diloco_outer_lr=0.5,
      diloco_outer_momentum=0.0,
      num_communication_overlapping_steps=delay_v,
      communication_overlapping_alpha=alpha,
      use_sequential_layers=True,
      param_scan_axis=0,
      diloco_bucketize_non_scanned=False,
  )


def _make_initial_state(mesh: Mesh, step_dtype=jnp.uint32) -> diloco.DiLoCoTrainState:
  """Builds a 2-replica DiLoCoTrainState using a uint32 step counter like Flax NNX."""
  replicated = NamedSharding(mesh, P())
  diloco_sharding = NamedSharding(mesh, P("diloco"))
  params = {
      "decoder": {
          "layers": jnp.zeros((_NUM_LAYERS, 4), dtype=jnp.float32),
      },
      "token_embedder": jnp.zeros((4,), dtype=jnp.float32),
  }
  outer_params = jax.device_put(params, replicated)
  inner_model = jax.tree.map(
      lambda x: jax.device_put(jnp.stack([x] * _NUM_REPLICAS), diloco_sharding),
      params,
  )
  inner_step = jax.device_put(jnp.zeros((_NUM_REPLICAS,), dtype=step_dtype), diloco_sharding)
  outer_optimizer = optax.sgd(0.5, momentum=0.0, nesterov=True)
  outer_opt_state = jax.device_put(outer_optimizer.init(outer_params), replicated)
  return diloco.DiLoCoTrainState(
      inner_state=nnx.State({"model": jax.tree.map(nnx.Param, inner_model), "optimizer": {"step": inner_step}}),
      params=outer_params,
      outer_opt_state=outer_opt_state,
      step=jax.device_put(jnp.array(0, dtype=step_dtype), replicated),
  )


def _toy_inner_step(state, batch, prng_key):
  """Adds each replica's scalar batch value to every parameter and increments `step`."""
  del prng_key  # Unused.
  new_model = jax.tree.map(lambda p: p + batch, state["model"])
  new_step = state["optimizer"]["step"] + jnp.asarray(1, dtype=state["optimizer"]["step"].dtype)
  return nnx.State({"model": new_model, "optimizer": {"step": new_step}}), batch


class DiLoCoScheduleTest(parameterized.TestCase):
  """Regression tests for uint32 delayed-apply underflow and sync-period validation."""

  def test_streaming_delayed_apply_does_not_underflow_uint32_step(self):
    """Flax NNX stores optimizer.step as uint32; delay_v > new_step must not underflow and apply early.

    With `num_diloco_fragments=3`, `diloco_sync_period=3`, and `delay_v=2`, step 1 computes
    `uint32(1) - 2 == 4294967295`. Without comparing `new_step > delay_v` first, `4294967295 > 0`
    and `4294967295 % 1 == 0` trigger `do_apply` on step 1 and overwrite fragment 0 with stale
    initial `state.params`.
    """
    mesh = _make_diloco_mesh()
    config = _make_streaming_config(num_fragments=3, sync_period=3, delay_v=2, alpha=0.0)
    state = _make_initial_state(mesh, step_dtype=jnp.uint32)
    batch = jax.device_put(jnp.array([1.0, 3.0], dtype=jnp.float32), NamedSharding(mesh, P("diloco")))

    train_step = jax.jit(diloco.build_diloco_train_step(config, _toy_inner_step, mesh=mesh))

    # Step 1: Fragment 1 syncs to outer state (mean inner = 2.0, outer lr 0.5 -> 1.0).
    # Neither replica has any fragment overwritten yet (delay_v=2).
    state, _ = train_step(state, batch, None)
    self.assertEqual(int(state.step), 1)
    chex.assert_trees_all_close(
        jax.device_get(nnx.State(state.inner_state["model"]).to_pure_dict()),
        {
            "decoder": {
                "layers": np.stack([np.full((_NUM_LAYERS, 4), 1.0), np.full((_NUM_LAYERS, 4), 3.0)]),
            },
            "token_embedder": np.stack([np.full((4,), 1.0), np.full((4,), 3.0)]),
        },
    )
    chex.assert_trees_all_close(
        jax.device_get(state.params),
        {
            "decoder": {"layers": np.stack([np.full((4,), 1.0), np.zeros((4,))])},
            "token_embedder": np.zeros((4,)),
        },
    )

    # Step 2: Fragment 2 syncs (mean = 4.0 -> outer 2.0); new_step == delay_v, so no delayed apply.
    state, _ = train_step(state, batch, None)
    self.assertEqual(int(state.step), 2)
    chex.assert_trees_all_close(
        jax.device_get(nnx.State(state.inner_state["model"]).to_pure_dict()),
        {
            "decoder": {
                "layers": np.stack([np.full((_NUM_LAYERS, 4), 2.0), np.full((_NUM_LAYERS, 4), 6.0)]),
            },
            "token_embedder": np.stack([np.full((4,), 2.0), np.full((4,), 6.0)]),
        },
    )
    chex.assert_trees_all_close(
        jax.device_get(state.params),
        {
            "decoder": {"layers": np.stack([np.full((4,), 1.0), np.full((4,), 2.0)])},
            "token_embedder": np.zeros((4,)),
        },
    )

    # Step 3: Fragment 0 syncs (mean = 6.0 -> outer 3.0); fragment 1 (synced at step 1 -> 1.0) applies.
    state, _ = train_step(state, batch, None)
    self.assertEqual(int(state.step), 3)
    chex.assert_trees_all_close(
        jax.device_get(nnx.State(state.inner_state["model"]).to_pure_dict()),
        {
            "decoder": {
                "layers": np.stack(
                    [
                        np.stack([np.full((4,), 1.0), np.full((4,), 3.0)]),
                        np.stack([np.full((4,), 1.0), np.full((4,), 9.0)]),
                    ]
                ),
            },
            "token_embedder": np.stack([np.full((4,), 3.0), np.full((4,), 9.0)]),
        },
    )
    chex.assert_trees_all_close(
        jax.device_get(state.params),
        {
            "decoder": {"layers": np.stack([np.full((4,), 1.0), np.full((4,), 2.0)])},
            "token_embedder": np.full((4,), 3.0),
        },
    )

    # Step 4: Fragment 1 syncs again; fragment 2 (synced at step 2 -> outer 2.0) applies.
    state, _ = train_step(state, batch, None)
    self.assertEqual(int(state.step), 4)
    chex.assert_trees_all_close(
        jax.device_get(nnx.State(state.inner_state["model"]).to_pure_dict()),
        {
            "decoder": {
                "layers": np.stack(
                    [
                        np.stack([np.full((4,), 2.0), np.full((4,), 2.0)]),
                        np.stack([np.full((4,), 4.0), np.full((4,), 2.0)]),
                    ]
                ),
            },
            "token_embedder": np.stack([np.full((4,), 4.0), np.full((4,), 12.0)]),
        },
    )

    # Step 5: Fragment 2 syncs again; fragment 0 (synced at step 3 -> outer 3.0) applies.
    state, _ = train_step(state, batch, None)
    self.assertEqual(int(state.step), 5)
    chex.assert_trees_all_close(
        jax.device_get(nnx.State(state.inner_state["model"]).to_pure_dict()),
        {
            "decoder": {
                "layers": np.stack(
                    [
                        np.stack([np.full((4,), 3.0), np.full((4,), 3.0)]),
                        np.stack([np.full((4,), 7.0), np.full((4,), 5.0)]),
                    ]
                ),
            },
            "token_embedder": np.stack([np.full((4,), 3.0), np.full((4,), 3.0)]),
        },
    )

  def test_vanilla_diloco_skips_sync_when_step_stays_zero(self):
    """Vanilla DiLoCo must not trigger an outer sync when the inner step leaves step at 0."""
    mesh = _make_diloco_mesh()
    config = SimpleNamespace(
        enable_streaming_diloco=False,
        num_diloco_replicas=_NUM_REPLICAS,
        diloco_sync_period=4,
        diloco_outer_lr=0.5,
        diloco_outer_momentum=0.0,
    )
    state = _make_initial_state(mesh, step_dtype=jnp.uint32)
    batch = jax.device_put(jnp.array([1.0, 3.0], dtype=jnp.float32), NamedSharding(mesh, P("diloco")))

    def _zero_step_inner(inner_state, inner_batch, prng_key):
      del prng_key  # Unused.
      new_model = jax.tree.map(lambda p: p + inner_batch, inner_state["model"])
      return nnx.State({"model": new_model, "optimizer": {"step": inner_state["optimizer"]["step"]}}), inner_batch

    train_step = jax.jit(diloco.build_diloco_train_step(config, _zero_step_inner, mesh=mesh))
    next_state, _ = train_step(state, batch, None)
    self.assertEqual(int(next_state.step), 0)
    chex.assert_trees_all_equal(jax.device_get(next_state.params), jax.device_get(state.params))

  def test_builders_validate_sync_period_and_delay_directly(self):
    bad_vanilla = SimpleNamespace(
        enable_streaming_diloco=False,
        num_diloco_replicas=_NUM_REPLICAS,
        diloco_sync_period=0,
        diloco_outer_lr=0.5,
        diloco_outer_momentum=0.0,
    )
    with self.assertRaisesRegex(ValueError, "diloco_sync_period must be positive"):
      diloco.build_diloco_train_step(bad_vanilla, _toy_inner_step)

    bad_streaming_period = _make_streaming_config(num_fragments=3, sync_period=0, delay_v=0)
    with self.assertRaisesRegex(ValueError, "diloco_sync_period must be positive"):
      diloco.build_diloco_train_step(bad_streaming_period, _toy_inner_step)

    bad_delay = _make_streaming_config(num_fragments=3, sync_period=3, delay_v=3)
    with self.assertRaisesRegex(ValueError, "num_communication_overlapping_steps"):
      diloco.build_diloco_train_step(bad_delay, _toy_inner_step)


if __name__ == "__main__":
  absltest.main()
