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

"""Unit tests for SPMD DiLoCo scheduling, state handling, and checkpointing."""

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

from maxtext.common.train_state_nnx import TrainStateNNX
from maxtext.configs.pyconfig import initialize_pydantic
from maxtext.trainers.diloco import diloco
from maxtext.trainers.diloco.utils import spmd_diloco_checkpointing
from maxtext.trainers.diloco.utils import spmd_diloco_sync
from maxtext.utils import diloco_sharding
from tests.utils.test_helpers import get_test_config_path

# Shared replica and layer counts across DiLoCo unit test suites.
_NUM_REPLICAS = 2
_NUM_LAYERS = 2
_NUM_FRAGMENTS = 3


class _TinyLinearModel(nnx.Module):
  """Minimal pure-NNX linear model shared across DiLoCo unit tests."""

  def __init__(self, *, rngs: nnx.Rngs):
    self.dense = nnx.Linear(
        2,
        1,
        kernel_init=nnx.initializers.ones_init(),
        bias_init=nnx.initializers.zeros_init(),
        rngs=rngs,
    )

  def __call__(self, x):
    return self.dense(x)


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
  replica_sharding = NamedSharding(mesh, P("diloco"))
  params = {
      "decoder": {
          "layers": jnp.zeros((_NUM_LAYERS, 4), dtype=jnp.float32),
      },
      "token_embedder": jnp.zeros((4,), dtype=jnp.float32),
  }
  outer_params = jax.device_put(params, replicated)
  inner_model = jax.tree.map(
      lambda x: jax.device_put(jnp.stack([x] * _NUM_REPLICAS), replica_sharding),
      params,
  )
  inner_step = jax.device_put(jnp.zeros((_NUM_REPLICAS,), dtype=step_dtype), replica_sharding)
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


def _make_state_config(*, streaming: bool = False) -> SimpleNamespace:
  """Builds a minimal config namespace for vanilla or streaming DiLoCo state tests."""
  return SimpleNamespace(
      enable_diloco=True,
      enable_streaming_diloco=streaming,
      num_diloco_replicas=_NUM_REPLICAS,
      num_decoder_layers=_NUM_LAYERS,
      num_diloco_fragments=2 if streaming else None,
      diloco_sync_period=2,
      diloco_outer_lr=0.5,
      diloco_outer_momentum=0.9,
      num_communication_overlapping_steps=0,
      communication_overlapping_alpha=0.0,
      use_sequential_layers=True,
      param_scan_axis=0,
      diloco_bucketize_non_scanned=False,
  )


def _make_train_state_nnx() -> TrainStateNNX:
  """Constructs a fresh TrainStateNNX with Flax NNX's default uint32 OptState step."""
  model = _TinyLinearModel(rngs=nnx.Rngs(params=jax.random.key(0)))
  optimizer = nnx.Optimizer(model, optax.sgd(0.1), wrt=nnx.Param)
  return TrainStateNNX(model, optimizer)


def _make_inner_step(graphdef):
  """Returns an NNX inner train step matching MaxText's graphdef + pure-state signature."""

  def inner_step(state, batch, prng_key):
    del prng_key  # Unused.
    train_state = nnx.merge(graphdef, state)
    inputs, labels = batch

    def loss_fn(model):
      return jnp.mean(jnp.square(model(inputs) - labels))

    loss, grads = nnx.value_and_grad(loss_fn)(train_state.model)
    train_state.optimizer.update(train_state.model, grads)
    _, new_state = nnx.split(train_state)
    return new_state, loss

  return inner_step


class SpmdDilocoStateTest(parameterized.TestCase):
  """Tests that DiLoCoTrainState.step stays a bare uint32 array across init, AOT, and steps."""

  @parameterized.named_parameters(
      ("vanilla", False),
      ("streaming", True),
  )
  def test_setup_diloco_initial_state_avoids_step1_recompilation(self, streaming):
    """Step 0 and step 1 must share one PyTreeDef so jax.jit compiles the DiLoCo step once."""
    mesh = _make_diloco_mesh()
    config = _make_state_config(streaming=streaming)
    replicated = NamedSharding(mesh, P())

    with jax.set_mesh(mesh):
      train_state = _make_train_state_nnx()
      graphdef, pure_state = nnx.split(train_state)
      pure_state = jax.tree.map(lambda x: jax.device_put(x, replicated), pure_state)
      state_mesh_shardings = jax.tree.map(lambda _: replicated, pure_state)

      diloco_state = spmd_diloco_sync.setup_diloco_initial_state(
          state=pure_state,
          config=config,
          mesh=mesh,
          state_mesh_shardings=state_mesh_shardings,
      )
      self.assertNotIsInstance(diloco_state.step, nnx.Variable)
      self.assertIsInstance(diloco_state.step, jax.Array)
      self.assertEqual(diloco_state.step.dtype, jnp.uint32)
      self.assertEqual(diloco_state.step.sharding, replicated)

      _, outer_params_sharding, _ = nnx.split(state_mesh_shardings.model, nnx.Param, ...)
      outer_params_sharding = outer_params_sharding.to_pure_dict()
      diloco_shardings = diloco.DiLoCoTrainState(
          inner_state=diloco_sharding.add_diloco_to_sharding(state_mesh_shardings),
          params=outer_params_sharding,
          outer_opt_state=(optax.TraceState(trace=outer_params_sharding), optax.EmptyState()),
          step=replicated,
      )

      raw_step = diloco.build_diloco_train_step(config, _make_inner_step(graphdef), mesh=mesh)
      trace_count = 0

      def counted_step(state, batch, prng_key):
        nonlocal trace_count
        trace_count += 1
        return raw_step(state, batch, prng_key)

      batch_sharding = NamedSharding(mesh, P("diloco"))
      p_train_step = jax.jit(
          counted_step,
          in_shardings=(diloco_shardings, (batch_sharding, batch_sharding), None),
          out_shardings=(diloco_shardings, None),
          donate_argnums=0,
      )

      inputs = jax.device_put(jnp.ones((_NUM_REPLICAS, 2, 2), dtype=jnp.float32), batch_sharding)
      labels = jax.device_put(jnp.zeros((_NUM_REPLICAS, 2, 1), dtype=jnp.float32), batch_sharding)

      init_treedef = jax.tree_util.tree_structure(diloco_state)
      state = diloco_state
      for expected_step in range(1, 4):
        state, _ = p_train_step(state, (inputs, labels), None)
        self.assertEqual(int(state.step), expected_step)
        self.assertEqual(jax.tree_util.tree_structure(state), init_treedef)
      self.assertEqual(trace_count, 1)

  def test_build_diloco_state_unwraps_step_and_avoids_step1_recompilation(self):
    """`build_diloco_state` must unwrap `nnx.OptState` so jitted training compiles once."""
    mesh = _make_diloco_mesh()
    config = _make_state_config(streaming=False)
    replicated = NamedSharding(mesh, P())
    batch_sharding = NamedSharding(mesh, P("diloco"))

    with jax.set_mesh(mesh):
      train_state = _make_train_state_nnx()
      graphdef, pure_state = nnx.split(train_state)
      diloco_state, _ = diloco.build_diloco_state(config, lambda: pure_state, mesh=mesh)
      self.assertNotIsInstance(diloco_state.step, nnx.Variable)
      self.assertIsInstance(diloco_state.step, jax.Array)
      self.assertEqual(diloco_state.step.dtype, jnp.uint32)
      self.assertEqual(diloco_state.step.sharding, replicated)

      raw_step = diloco.build_diloco_train_step(config, _make_inner_step(graphdef), mesh=mesh)
      trace_count = 0

      def counted_step(state, batch, prng_key):
        nonlocal trace_count
        trace_count += 1
        return raw_step(state, batch, prng_key)

      p_train_step = jax.jit(counted_step, donate_argnums=0)
      inputs = jax.device_put(jnp.ones((_NUM_REPLICAS, 2, 2), dtype=jnp.float32), batch_sharding)
      labels = jax.device_put(jnp.zeros((_NUM_REPLICAS, 2, 1), dtype=jnp.float32), batch_sharding)

      init_treedef = jax.tree_util.tree_structure(diloco_state)
      state = diloco_state
      for expected_step in range(1, 3):
        state, _ = p_train_step(state, (inputs, labels), None)
        self.assertEqual(int(state.step), expected_step)
        self.assertEqual(jax.tree_util.tree_structure(state), init_treedef)
      self.assertEqual(trace_count, 1)

  def test_build_abstract_diloco_state_matches_runtime_step_dtype_and_sharding(self):
    """Abstract DiLoCo state must match runtime `step` PyTreeDef, `uint32` dtype, and sharding."""
    mesh = _make_diloco_mesh()
    config = _make_state_config(streaming=False)
    replicated = NamedSharding(mesh, P())

    with jax.set_mesh(mesh):
      abs_train_state = nnx.eval_shape(_make_train_state_nnx)
      _, abs_pure_state = nnx.split(abs_train_state)
      state_mesh_shardings = jax.tree.map(lambda _: replicated, abs_pure_state)

      abstract_diloco, diloco_shardings, _ = diloco.build_abstract_diloco_state(
          config, abs_pure_state, state_mesh_shardings, mesh
      )
      self.assertIsInstance(abstract_diloco.step, jax.ShapeDtypeStruct)
      self.assertEqual(
          (abstract_diloco.step.shape, abstract_diloco.step.dtype, abstract_diloco.step.sharding),
          ((), jnp.uint32, replicated),
      )

      concrete_train_state = _make_train_state_nnx()
      _, concrete_pure_state = nnx.split(concrete_train_state)
      concrete_pure_state = jax.tree.map(lambda x: jax.device_put(x, replicated), concrete_pure_state)
      concrete_diloco = spmd_diloco_sync.setup_diloco_initial_state(
          state=concrete_pure_state,
          config=config,
          mesh=mesh,
          state_mesh_shardings=state_mesh_shardings,
      )
      chex.assert_trees_all_equal_shapes_and_dtypes(abstract_diloco, concrete_diloco)
      self.assertEqual(jax.tree.map(lambda x: x.sharding, concrete_diloco), diloco_shardings)

  def test_setup_diloco_initial_state_fallback_step_without_optimizer(self):
    """When state has no optimizer attribute, fallback step is a bare uint32 zero array."""
    mesh = _make_diloco_mesh()
    config = _make_state_config(streaming=False)
    replicated = NamedSharding(mesh, P())
    params = {"w": jax.device_put(jnp.ones((2, 2), dtype=jnp.float32), replicated)}
    shardings = {"w": replicated}
    diloco_state = spmd_diloco_sync.setup_diloco_initial_state(
        state=params,
        config=config,
        mesh=mesh,
        state_mesh_shardings=shardings,
    )
    self.assertIsInstance(diloco_state.step, jax.Array)
    self.assertEqual(diloco_state.step.dtype, jnp.uint32)
    self.assertEqual(int(diloco_state.step), 0)

  def test_setup_diloco_initial_state_normalizes_restored_diloco_state_step(self):
    """Restored `DiLoCoTrainState` with legacy `int32` / wrapped / single-device `step` must be normalized."""
    mesh = _make_diloco_mesh()
    config = _make_state_config(streaming=False)
    replicated = NamedSharding(mesh, P())

    with jax.set_mesh(mesh):
      train_state = _make_train_state_nnx()
      _, pure_state = nnx.split(train_state)
      device_state = jax.tree.map(lambda x: jax.device_put(x, replicated), pure_state)
      single_replica_shardings = jax.tree.map(lambda _: replicated, device_state)
      base_state = spmd_diloco_sync.setup_diloco_initial_state(
          state=device_state,
          config=config,
          mesh=mesh,
          state_mesh_shardings=single_replica_shardings,
      )
      legacy_step = nnx.OptState(jnp.array(3, dtype=jnp.int32))
      restored_state = base_state.replace(step=legacy_step)

      normalized = spmd_diloco_sync.setup_diloco_initial_state(
          state=restored_state,
          config=config,
          mesh=mesh,
          state_mesh_shardings=single_replica_shardings,
      )
      self.assertNotIsInstance(normalized.step, nnx.Variable)
      self.assertIsInstance(normalized.step, jax.Array)
      self.assertEqual(normalized.step.dtype, jnp.uint32)
      self.assertEqual(int(normalized.step), 3)
      self.assertEqual(normalized.step.sharding, replicated)

      # Already-normalized DiLoCoTrainState passes through without reallocating `step`.
      unchanged = spmd_diloco_sync.setup_diloco_initial_state(
          state=normalized,
          config=config,
          mesh=mesh,
          state_mesh_shardings=single_replica_shardings,
      )
      self.assertIs(unchanged.step, normalized.step)


class SpmdDilocoCheckpointingTest(parameterized.TestCase):
  """Tests SPMD DiLoCo checkpoint dict construction and restore replica handling."""

  def _make_2d_mesh(self, *, num_replicas: int = _NUM_REPLICAS) -> Mesh:
    """Returns a `(diloco, fsdp)` mesh sized for available CPU/TPU devices."""
    devices = jax.devices()
    if len(devices) < num_replicas:
      raise absltest.SkipTest(f"Test requires >= {num_replicas} devices, got {len(devices)}.")
    fsdp_size = max(1, len(devices) // num_replicas)
    total = num_replicas * fsdp_size
    return Mesh(np.array(devices[:total]).reshape(num_replicas, fsdp_size), ("diloco", "fsdp"))

  def test_spmd_diloco_checkpointing_preserves_memory_kind_and_sharding(self):
    """Abstract checkpoint targets and concrete broadcasts must preserve `memory_kind` and `diloco` sharding."""
    mesh = self._make_2d_mesh()
    fsdp_size = mesh.shape["fsdp"]
    config = initialize_pydantic(
        [
            "",
            get_test_config_path(),
            "enable_diloco=true",
            f"ici_diloco_parallelism={_NUM_REPLICAS}",
            f"ici_fsdp_parallelism={fsdp_size}",
            "ici_data_parallelism=1",
            "dcn_diloco_parallelism=1",
            "dcn_data_parallelism=1",
            "diloco_sync_period=4",
            "skip_jax_distributed_system=true",
        ]
    )
    host_sharding = NamedSharding(mesh, P("fsdp"), memory_kind="pinned_host")
    expected_diloco_host = NamedSharding(mesh, P("diloco", "fsdp"), memory_kind="pinned_host")
    abstract_state = nnx.State(
        {
            "model": {"w": nnx.Param(jax.ShapeDtypeStruct((2, 2), jnp.float32, sharding=host_sharding))},
            "optimizer": {
                "step": nnx.OptState(jax.ShapeDtypeStruct((), jnp.uint32, sharding=NamedSharding(mesh, P()))),
                "opt_state": {
                    "mu": nnx.OptState(jax.ShapeDtypeStruct((2, 2), jnp.float32, sharding=host_sharding)),
                },
            },
        }
    )
    ckpt_dict = spmd_diloco_checkpointing.to_diloco_checkpoint_dict(abstract_state, config=config)

    self.assertEqual(
        jax.tree.map(
            lambda leaf: (type(leaf), leaf.shape, leaf.dtype, leaf.sharding),
            {
                "inner_params": ckpt_dict["inner_state"]["params"]["params"],
                "inner_opt": ckpt_dict["inner_state"]["opt_state"],
                "outer_trace": ckpt_dict["outer_opt_state"][0].trace,
            },
        ),
        {
            "inner_params": {"w": (jax.ShapeDtypeStruct, (_NUM_REPLICAS, 2, 2), jnp.float32, expected_diloco_host)},
            "inner_opt": {"mu": (jax.ShapeDtypeStruct, (_NUM_REPLICAS, 2, 2), jnp.float32, expected_diloco_host)},
            "outer_trace": {"w": (jax.ShapeDtypeStruct, (2, 2), jnp.float32, host_sharding)},
        },
    )

    # Legacy concrete restore must preserve `memory_kind="pinned_host"` and leading `diloco`
    # sharding on both broadcasted inner params and initialized `outer_opt_state`.
    with jax.set_mesh(mesh):
      concrete_w = jax.device_put(jnp.ones((2, 2), dtype=jnp.float32), host_sharding)
      restored_legacy = spmd_diloco_checkpointing.from_diloco_checkpoint_dict(
          {"params": {"params": {"w": concrete_w}}, "step": jnp.array(1, dtype=jnp.uint32)},
          abstract_state,
          config=config,
      )
    self.assertEqual(restored_legacy.inner_state["model"]["w"].get_value().sharding, expected_diloco_host)
    self.assertEqual(restored_legacy.outer_opt_state[0].trace["w"].sharding, host_sharding)
    self.assertEqual(
        restored_legacy.inner_state["optimizer"]["opt_state"]["mu"].get_value().sharding, expected_diloco_host
    )

  @parameterized.named_parameters(
      ("ici_diloco_2_dcn_1", 2, 1),
      ("dcn_diloco_2_ici_1", 1, 2),
      ("ici_diloco_2_dcn_2", 2, 2),
  )
  def test_spmd_diloco_checkpointing_uses_num_diloco_replicas_for_restore(self, ici_diloco, dcn_diloco):
    """`to_diloco_checkpoint_dict` and `from_diloco_checkpoint_dict` must use `num_diloco_replicas`."""
    expected_replicas = ici_diloco * dcn_diloco
    mesh = self._make_2d_mesh(num_replicas=expected_replicas)
    fsdp_size = mesh.shape["fsdp"]

    config = initialize_pydantic(
        [
            "",
            get_test_config_path(),
            "enable_diloco=true",
            f"ici_diloco_parallelism={ici_diloco}",
            f"dcn_diloco_parallelism={dcn_diloco}",
            f"ici_fsdp_parallelism={fsdp_size}",
            "ici_data_parallelism=1",
            "dcn_data_parallelism=1",
            "diloco_sync_period=4",
            "skip_jax_distributed_system=true",
        ]
    )
    self.assertEqual(config.num_diloco_replicas, expected_replicas)

    model = _TinyLinearModel(rngs=nnx.Rngs(params=jax.random.key(0)))
    optimizer = nnx.Optimizer(model, optax.adamw(1e-2), wrt=nnx.Param)
    train_state = TrainStateNNX(model, optimizer)
    single_replica_state = nnx.state(train_state)
    abstract_single_replica = nnx.eval_shape(lambda: nnx.state(train_state))

    # 1. Abstract restore target construction from single-replica nnx.State.
    restore_target = spmd_diloco_checkpointing.to_diloco_checkpoint_dict(abstract_single_replica, config=config)
    self.assertEqual(
        jax.tree.map(lambda leaf: leaf.shape, restore_target["inner_state"]["params"]["params"]),
        {"dense": {"bias": (expected_replicas, 1), "kernel": (expected_replicas, 2, 1)}},
    )

    # 2. Full DiLoCo checkpoint restore into single-replica abstract nnx.State.
    with jax.set_mesh(mesh):
      replicated = NamedSharding(mesh, P())
      device_state = jax.device_put(single_replica_state, replicated)
      single_replica_shardings = jax.tree.map(lambda _: replicated, single_replica_state)
      diloco_state = spmd_diloco_sync.setup_diloco_initial_state(
          state=device_state,
          config=config,
          mesh=mesh,
          state_mesh_shardings=single_replica_shardings,
      )
    saved_dict = spmd_diloco_checkpointing.to_diloco_checkpoint_dict(diloco_state, config=config)
    restored_full = spmd_diloco_checkpointing.from_diloco_checkpoint_dict(
        saved_dict, abstract_single_replica, config=config
    )
    expected_inner_params = {
        "dense": {
            "bias": np.zeros((expected_replicas, 1), dtype=np.float32),
            "kernel": np.ones((expected_replicas, 2, 1), dtype=np.float32),
        }
    }
    chex.assert_trees_all_close(
        jax.device_get(nnx.State(restored_full.inner_state["model"]).to_pure_dict()),
        expected_inner_params,
    )

    # 3. Legacy params-only checkpoint restore into single-replica nnx.State.
    _, raw_params, _ = nnx.split(single_replica_state.model, nnx.Param, ...)
    legacy_dict = {
        "params": {"params": raw_params.to_pure_dict()},
        "step": jnp.array(3, dtype=jnp.int32),
    }
    restored_legacy = spmd_diloco_checkpointing.from_diloco_checkpoint_dict(
        legacy_dict, abstract_single_replica, config=config
    )
    chex.assert_trees_all_close(
        jax.device_get(nnx.State(restored_legacy.inner_state["model"]).to_pure_dict()),
        expected_inner_params,
    )

  @parameterized.named_parameters(
      ("none_config", None),
      ("missing_attr", SimpleNamespace()),
      ("zero_replicas", SimpleNamespace(num_diloco_replicas=0)),
      ("negative_replicas", SimpleNamespace(num_diloco_replicas=-2)),
      ("bool_replicas", SimpleNamespace(num_diloco_replicas=True)),
  )
  def test_spmd_diloco_checkpointing_requires_num_diloco_replicas_for_single_replica_state(self, bad_config):
    """Expanding a single-replica state without a positive int `num_diloco_replicas` must fail fast."""
    abstract_state = nnx.State({"model": {"w": nnx.Param(jax.ShapeDtypeStruct((2, 2), jnp.float32))}})
    with self.assertRaisesRegex(ValueError, "num_diloco_replicas"):
      spmd_diloco_checkpointing.to_diloco_checkpoint_dict(abstract_state, config=bad_config)
    with self.assertRaisesRegex(ValueError, "num_diloco_replicas"):
      spmd_diloco_checkpointing.from_diloco_checkpoint_dict(
          {"params": {"w": jnp.ones((2, 2))}}, abstract_state, config=bad_config
      )


if __name__ == "__main__":
  absltest.main()
