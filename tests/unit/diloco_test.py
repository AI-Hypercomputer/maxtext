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

"""Unit tests for SPMD DiLoCo scheduling, state handling, and sharding plumbing."""

from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
import drjax
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import optax

from maxtext.common.common_types import ShardMode
from maxtext.common.train_state_nnx import TrainStateNNX
from maxtext.configs.pyconfig import initialize_pydantic
from maxtext.trainers.diloco import diloco
from maxtext.trainers.diloco.utils import fragmenter
from maxtext.trainers.diloco.utils import spmd_diloco_sync
from maxtext.trainers.pre_train import train
from maxtext.trainers.pre_train import train_compile
from maxtext.utils import diloco_sharding
from maxtext.utils import gradient_accumulation
from maxtext.utils import train_utils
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


def _make_diloco_mesh(*, num_replicas: int = _NUM_REPLICAS, with_fsdp: bool = False) -> Mesh:
  """Returns a `(diloco,)` or `(diloco, fsdp)` mesh sized for available CPU/TPU devices."""
  devices = jax.devices()
  if len(devices) < num_replicas:
    raise absltest.SkipTest(f"Test requires >= {num_replicas} devices, got {len(devices)}.")
  if not with_fsdp:
    return Mesh(np.array(devices[:num_replicas]), ("diloco",))
  fsdp_size = 2 if len(devices) >= num_replicas * 2 else 1
  mesh_devices = np.array(devices[: num_replicas * fsdp_size]).reshape(num_replicas, fsdp_size)
  return Mesh(mesh_devices, ("diloco", "fsdp"))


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


def _make_plumbing_config(mesh: Mesh, *, ga_steps: int = 1):
  """Initializes a tiny MaxText config matching `mesh` with DiLoCo enabled."""
  fsdp_size = mesh.shape["fsdp"]
  return initialize_pydantic(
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
          f"gradient_accumulation_steps={ga_steps}",
          "skip_jax_distributed_system=true",
      ]
  )


def _make_sharded_state(mesh: Mesh, *, memory_kind: str | None = None):
  """Builds graphdef, concrete pure state, and single-replica + DiLoCo shardings."""
  model = _TinyLinearModel(rngs=nnx.Rngs(params=jax.random.key(0)))
  optimizer = nnx.Optimizer(model, optax.adamw(1e-2), wrt=nnx.Param)
  train_state = TrainStateNNX(model, optimizer)
  graphdef, pure_state = nnx.split(train_state)

  replicated = NamedSharding(mesh, P())
  param_sharding = NamedSharding(mesh, P("fsdp"), memory_kind=memory_kind)

  def _assign_sharding(leaf):
    if hasattr(leaf, "shape") and len(leaf.shape) >= 1 and leaf.shape[0] % mesh.shape["fsdp"] == 0:
      return param_sharding
    return NamedSharding(mesh, P(), memory_kind=memory_kind)

  single_replica_shardings = jax.tree.map(_assign_sharding, pure_state)
  device_pure_state = jax.device_put(pure_state, replicated)

  _, outer_params_sharding, _ = nnx.split(single_replica_shardings.model, nnx.Param, ...)
  outer_params_sharding_dict = outer_params_sharding.to_pure_dict()
  diloco_shardings = diloco.DiLoCoTrainState(
      inner_state=diloco_sharding.add_diloco_to_sharding(single_replica_shardings),
      params=outer_params_sharding_dict,
      outer_opt_state=(optax.TraceState(trace=outer_params_sharding_dict), optax.EmptyState()),
      step=replicated,
  )
  return graphdef, device_pure_state, single_replica_shardings, diloco_shardings


class DilocoShardingPlumbingTest(parameterized.TestCase):
  """Tests DiLoCo inner train_step shardings and AOT sharding plumbing."""

  def test_jit_train_and_eval_step_passes_single_replica_nnx_shardings_with_memory_kind(self):
    """`jit_train_and_eval_step` must strip `diloco`, preserve `memory_kind`, and pass `nnx.State`."""
    mesh = _make_diloco_mesh(with_fsdp=True)
    config = _make_plumbing_config(mesh)
    with jax.set_mesh(mesh):
      graphdef, pure_state, single_replica_shardings, diloco_shardings = _make_sharded_state(
          mesh, memory_kind="pinned_host"
      )
      diloco_state = spmd_diloco_sync.setup_diloco_initial_state(
          state=pure_state,
          config=config,
          mesh=mesh,
          state_mesh_shardings=jax.tree.map(lambda s: s.update(memory_kind=None), single_replica_shardings),
      )

      captured = {}

      def inspect_inner_step(model, cfg, inner_state_shardings, inner_params_shardings, state, batch, prng_key):
        del cfg, prng_key  # Unused.
        captured["state_shardings"] = inner_state_shardings
        captured["params_shardings"] = inner_params_shardings
        train_state = nnx.merge(model, state)
        _, next_state = nnx.split(train_state)
        return next_state, jnp.sum(batch["inputs"])

      with mock.patch.object(train_utils, "jit_train_step", side_effect=lambda *args, **kwargs: args[5]):
        wrapped_step, _ = train_utils.jit_train_and_eval_step(
            config,
            graphdef,
            mesh,
            diloco_state,
            diloco_shardings,
            inspect_inner_step,
            params_shardings=None,
        )

      batch = {
          "inputs": jax.device_put(jnp.ones((_NUM_REPLICAS, 2, 2), dtype=jnp.float32), NamedSharding(mesh, P("diloco")))
      }
      wrapped_step(diloco_state, batch, None)

      _, expected_params_shardings, _ = nnx.split(single_replica_shardings.model, nnx.Param, ...)
      self.assertIsInstance(captured["state_shardings"], nnx.State)
      self.assertTrue(hasattr(captured["state_shardings"], "optimizer"))
      self.assertEqual(captured["state_shardings"], single_replica_shardings)
      self.assertIsInstance(captured["params_shardings"], nnx.State)
      self.assertEqual(captured["params_shardings"], expected_params_shardings)

  def test_diloco_gradient_accumulation_runs_with_single_replica_nnx_params_shardings(self):
    """Gradient accumulation inside DiLoCo must succeed without a PyTree structure mismatch."""
    mesh = _make_diloco_mesh(with_fsdp=True)
    config = _make_plumbing_config(mesh, ga_steps=2)
    with jax.set_mesh(mesh):
      graphdef, pure_state, single_replica_shardings, diloco_shardings = _make_sharded_state(mesh)
      diloco_state = spmd_diloco_sync.setup_diloco_initial_state(
          state=pure_state,
          config=config,
          mesh=mesh,
          state_mesh_shardings=single_replica_shardings,
      )
      if isinstance(diloco_state.step, nnx.Variable):
        diloco_state = diloco_state.replace(step=diloco_state.step.get_value())

      ga_cfg = SimpleNamespace(
          gradient_accumulation_steps=2,
          shard_optimizer_over_data=False,
          parameter_memory_host_offload=False,
          shard_mode=ShardMode.AUTO,
          debug_sharding=False,
          use_tunix_gradient_accumulation=False,
          global_batch_size_to_train_on=4,
          max_target_length=2,
          routed_bias=False,
          routed_bias_update_rate=0.0,
          scan_layers=False,
          model_call_mode="train",
          override_model_config=False,
      )

      def toy_loss_fn(model, cfg, data, dropout_rng, params, is_train=True):
        del cfg, dropout_rng, params, is_train  # Unused.
        preds = model(data["inputs"])
        residual = preds - data["targets"]
        xent_sum = jnp.sum(jnp.square(residual))
        total_weights = jnp.asarray(residual.size, dtype=jnp.float32)
        return xent_sum, {
            "xent_sum": xent_sum,
            "total_weights": total_weights,
            "moe_lb_loss": jnp.asarray(0.0, dtype=jnp.float32),
            "indexer_loss": jnp.asarray(0.0, dtype=jnp.float32),
            "mtp_loss": jnp.asarray(0.0, dtype=jnp.float32),
        }

      def ga_inner_step(model, cfg, inner_state_shardings, inner_params_shardings, state, batch, prng_key):
        del cfg, inner_state_shardings, prng_key  # Unused.
        train_state = nnx.merge(model, state)
        loss, _, raw_grads = gradient_accumulation.gradient_accumulation_loss_and_grad(
            toy_loss_fn,
            ga_cfg,
            train_state.model,
            None,
            inner_params_shardings,
            batch,
            None,
        )
        train_state.optimizer.update(train_state.model, raw_grads)
        _, next_state = nnx.split(train_state)
        return next_state, {"scalar": {"learning/loss": loss}}

      # Passing params_shardings=None matches train.py under enable_diloco=True.
      with mock.patch.object(train_utils, "jit_train_step", side_effect=lambda *args, **kwargs: jax.jit(args[5])):
        p_train_step, _ = train_utils.jit_train_and_eval_step(
            config,
            graphdef,
            mesh,
            diloco_state,
            diloco_shardings,
            ga_inner_step,
            params_shardings=None,
        )

      batch_sharding = NamedSharding(mesh, P("diloco"))
      batch = {
          "inputs": jax.device_put(jnp.ones((_NUM_REPLICAS, 4, 2), dtype=jnp.float32), batch_sharding),
          "targets": jax.device_put(jnp.zeros((_NUM_REPLICAS, 4, 1), dtype=jnp.float32), batch_sharding),
      }
      next_state, metrics = p_train_step(diloco_state, batch, None)
      self.assertEqual(int(next_state.step), 1)
      # Initial weights are [[1], [1]] and bias [0], so inputs=[1, 1] -> pred=2.0, squared residual=4.0.
      self.assertAlmostEqual(float(metrics["scalar"]["learning/loss"]), 4.0, places=4)

  def test_train_compile_passes_single_replica_shardings_to_inner_train_step(self):
    """`train_compile.main` must pass single-replica shardings (no leading `diloco`) to inner `train_step`."""
    mesh = _make_diloco_mesh(with_fsdp=True)
    config = _make_plumbing_config(mesh)
    with jax.set_mesh(mesh):
      graphdef, pure_state, single_replica_shardings, _ = _make_sharded_state(mesh, memory_kind="pinned_host")
      abstract_state = jax.tree.map(
          lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s),
          pure_state,
          single_replica_shardings,
      )
      shaped_batch = {"inputs": jax.ShapeDtypeStruct((_NUM_REPLICAS, 2, 2), jnp.int32)}
      captured = {}

      def fake_build_diloco_train_step(cfg, train_step_partial, outer_params_shardings=None):
        del cfg, outer_params_shardings  # Unused.
        captured["partial_args"] = train_step_partial.args
        return lambda state, batch, prng: (state, {})

      with (
          mock.patch.object(train_compile.pyconfig, "initialize", return_value=config),
          mock.patch.object(train_compile, "validate_config"),
          mock.patch.object(train_compile, "get_topology_mesh", return_value=mesh),
          mock.patch.object(train_compile.max_utils, "print_system_information"),
          mock.patch.object(
              train_compile,
              "get_shaped_inputs",
              return_value=((abstract_state, shaped_batch), {}, single_replica_shardings, None, graphdef),
          ),
          mock.patch.object(train_compile.diloco, "build_diloco_train_step", side_effect=fake_build_diloco_train_step),
          mock.patch.object(
              train_compile,
              "jit_and_compile",
              return_value=SimpleNamespace(cost_analysis=lambda: None, memory_analysis=lambda: None),
          ),
          mock.patch.object(train_compile, "save_compiled"),
      ):
        train_compile.main(["", get_test_config_path()])

      _, expected_params_shardings, _ = nnx.split(single_replica_shardings.model, nnx.Param, ...)
      # train.train_step partial args are (model, config, state_mesh_shardings, params_shardings).
      inner_state_shd = captured["partial_args"][2]
      inner_params_shd = captured["partial_args"][3]
      self.assertIsInstance(inner_state_shd, nnx.State)
      self.assertEqual(inner_state_shd, single_replica_shardings)
      self.assertIsInstance(inner_params_shd, nnx.State)
      self.assertEqual(inner_params_shd, expected_params_shardings)

  def test_train_step_lowers_under_diloco_with_host_offload_and_ga(self):
    """Real `train.train_step` must lower inside `drjax.map_fn` with host offload and GA=2."""
    mesh = _make_diloco_mesh(with_fsdp=True)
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
            "gradient_accumulation_steps=2",
            "parameter_memory_host_offload=true",
            "optimizer_memory_host_offload=true",
            "skip_jax_distributed_system=true",
        ]
    )
    with jax.set_mesh(mesh):
      graphdef, pure_state, single_replica_shardings, _ = _make_sharded_state(mesh, memory_kind="pinned_host")
      abstract_single_replica = jax.tree.map(
          lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s),
          pure_state,
          single_replica_shardings,
      )
      abstract_diloco_state, diloco_shardings, _ = diloco.build_abstract_diloco_state(
          config, abstract_single_replica, single_replica_shardings, mesh
      )

      def toy_loss_fn(model, cfg, data, dropout_rng, params, is_train=True):
        del cfg, dropout_rng, params, is_train  # Unused.
        preds = model(data["inputs"])
        residual = preds - data["targets"]
        xent_sum = jnp.sum(jnp.square(residual))
        total_weights = jnp.asarray(residual.size, dtype=jnp.float32)
        return xent_sum, {
            "intermediate_outputs": {},
            "xent_sum": xent_sum,
            "total_weights": total_weights,
            "moe_lb_loss": jnp.asarray(0.0, dtype=jnp.float32),
            "indexer_loss": jnp.asarray(0.0, dtype=jnp.float32),
            "mtp_loss": jnp.asarray(0.0, dtype=jnp.float32),
        }

      with mock.patch.object(train, "loss_fn", new=toy_loss_fn):
        p_train_step, _ = train_utils.jit_train_and_eval_step(
            config,
            graphdef,
            mesh,
            abstract_diloco_state,
            diloco_shardings,
            train.train_step,
            params_shardings=None,
        )
        batch_sharding = NamedSharding(mesh, P("diloco", "fsdp", None))
        shaped_batch = {
            "inputs": jax.ShapeDtypeStruct((_NUM_REPLICAS, 4, 2), jnp.float32, sharding=batch_sharding),
            "targets": jax.ShapeDtypeStruct((_NUM_REPLICAS, 4, 1), jnp.float32, sharding=batch_sharding),
        }
        shaped_rng = jax.ShapeDtypeStruct(
            jax.random.key(0).shape, jax.random.key(0).dtype, sharding=NamedSharding(mesh, P())
        )
        lowered = p_train_step.lower(abstract_diloco_state, shaped_batch, shaped_rng)
        self.assertIsNotNone(lowered)

  def test_streaming_train_step_lowers_under_diloco_with_host_offload(self):
    """Streaming DiLoCo with `parameter_memory_host_offload=True` and `alpha=0.5` must lower cleanly."""
    mesh = _make_diloco_mesh(with_fsdp=True)
    fsdp_size = mesh.shape["fsdp"]
    config = initialize_pydantic(
        [
            "",
            get_test_config_path(),
            "enable_diloco=true",
            "enable_streaming_diloco=true",
            "scan_layers=true",
            "base_num_decoder_layers=2",
            "num_diloco_fragments=3",
            "diloco_sync_period=3",
            "num_communication_overlapping_steps=1",
            "communication_overlapping_alpha=0.5",
            f"ici_diloco_parallelism={_NUM_REPLICAS}",
            f"ici_fsdp_parallelism={fsdp_size}",
            "ici_data_parallelism=1",
            "dcn_diloco_parallelism=1",
            "dcn_data_parallelism=1",
            "parameter_memory_host_offload=true",
            "optimizer_memory_host_offload=true",
            "gradient_accumulation_steps=1",
            "skip_jax_distributed_system=true",
        ]
    )

    class _TinyScannedDecoder(nnx.Module):
      """Minimal scanned decoder container for lowering tests."""

      def __init__(self):
        self.layers = nnx.Param(jnp.ones((_NUM_LAYERS, 2, 2), dtype=jnp.float32))

    class _TinyStreamingModel(nnx.Module):
      """Minimal model with one scanned layer tensor and one non-scanned tensor."""

      def __init__(self):
        self.decoder = _TinyScannedDecoder()
        self.token_embedder = nnx.Param(jnp.ones((2, 2), dtype=jnp.float32))

      def __call__(self, inputs):
        # Scan over decoder layers so scanned gradients get `vmap` batch_dim 1 while
        # non-scanned gradients keep batch_dim 0, matching `scan_layers=True` models.
        def _layer_fn(hidden, layer_weight):
          return jnp.matmul(hidden, layer_weight), None

        final_hidden, _ = jax.lax.scan(_layer_fn, inputs, self.decoder.layers[...])
        return jnp.sum(final_hidden, axis=-1, keepdims=True) + jnp.mean(self.token_embedder[...])

    with jax.set_mesh(mesh):
      model = _TinyStreamingModel()
      optimizer = nnx.Optimizer(model, optax.adamw(1e-2), wrt=nnx.Param)
      train_state = TrainStateNNX(model, optimizer)
      graphdef, pure_state = nnx.split(train_state)

      host_fsdp = NamedSharding(mesh, P("fsdp"), memory_kind="pinned_host")
      host_replicated = NamedSharding(mesh, P(), memory_kind="pinned_host")

      def _assign_host_sharding(leaf):
        if hasattr(leaf, "shape") and len(leaf.shape) >= 1 and leaf.shape[0] % fsdp_size == 0:
          return host_fsdp
        return host_replicated

      single_replica_shardings = jax.tree.map(_assign_host_sharding, pure_state)
      abstract_single_replica = jax.tree.map(
          lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s),
          pure_state,
          single_replica_shardings,
      )
      abstract_diloco_state, diloco_shardings, _ = diloco.build_abstract_diloco_state(
          config, abstract_single_replica, single_replica_shardings, mesh
      )

      def toy_loss_fn(inner_model, cfg, data, dropout_rng, params, is_train=True):
        del cfg, dropout_rng, params, is_train  # Unused.
        preds = inner_model(data["inputs"])
        residual = preds - data["targets"]
        xent_sum = jnp.sum(jnp.square(residual))
        total_weights = jnp.asarray(residual.size, dtype=jnp.float32)
        return xent_sum, {
            "intermediate_outputs": {},
            "xent_sum": xent_sum,
            "total_weights": total_weights,
            "moe_lb_loss": jnp.asarray(0.0, dtype=jnp.float32),
            "indexer_loss": jnp.asarray(0.0, dtype=jnp.float32),
            "mtp_loss": jnp.asarray(0.0, dtype=jnp.float32),
        }

      with mock.patch.object(train, "loss_fn", new=toy_loss_fn):
        p_train_step, _ = train_utils.jit_train_and_eval_step(
            config,
            graphdef,
            mesh,
            abstract_diloco_state,
            diloco_shardings,
            train.train_step,
            params_shardings=None,
        )
        batch_sharding = NamedSharding(mesh, P("diloco", "fsdp", None))
        shaped_batch = {
            "inputs": jax.ShapeDtypeStruct((_NUM_REPLICAS, 4, 2), jnp.float32, sharding=batch_sharding),
            "targets": jax.ShapeDtypeStruct((_NUM_REPLICAS, 4, 1), jnp.float32, sharding=batch_sharding),
        }
        shaped_rng = jax.ShapeDtypeStruct(
            jax.random.key(0).shape, jax.random.key(0).dtype, sharding=NamedSharding(mesh, P())
        )
        lowered = p_train_step.lower(abstract_diloco_state, shaped_batch, shaped_rng)
        self.assertIsNotNone(lowered)

  def test_streaming_sync_and_apply_stage_host_trees_before_slicing(self):
    """Streaming sync/apply must stage host-offloaded trees on device before `get_flat_fragment`."""
    mesh = _make_diloco_mesh(with_fsdp=True)
    fsdp_size = mesh.shape["fsdp"]
    config = initialize_pydantic(
        [
            "",
            get_test_config_path(),
            "enable_diloco=true",
            "enable_streaming_diloco=true",
            "scan_layers=true",
            "base_num_decoder_layers=2",
            "num_diloco_fragments=3",
            "diloco_sync_period=3",
            "num_communication_overlapping_steps=1",
            "communication_overlapping_alpha=0.5",
            f"ici_diloco_parallelism={_NUM_REPLICAS}",
            f"ici_fsdp_parallelism={fsdp_size}",
            "ici_data_parallelism=1",
            "dcn_diloco_parallelism=1",
            "dcn_data_parallelism=1",
            "parameter_memory_host_offload=true",
            "optimizer_memory_host_offload=true",
            "skip_jax_distributed_system=true",
        ]
    )

    class _TinyScannedDecoder(nnx.Module):
      """Minimal scanned decoder container for fragmenter tests."""

      def __init__(self):
        self.layers = nnx.Param(jnp.ones((_NUM_LAYERS, 2, 2), dtype=jnp.float32))

    class _TinyStreamingModel(nnx.Module):
      """Minimal model with one scanned tensor and one non-scanned tensor."""

      def __init__(self):
        self.decoder = _TinyScannedDecoder()
        self.token_embedder = nnx.Param(jnp.ones((2, 2), dtype=jnp.float32))

    with jax.set_mesh(mesh):
      model = _TinyStreamingModel()
      optimizer = nnx.Optimizer(model, optax.adamw(1e-2), wrt=nnx.Param)
      train_state = TrainStateNNX(model, optimizer)
      _, pure_state = nnx.split(train_state)

      host_fsdp = NamedSharding(mesh, P("fsdp"), memory_kind="pinned_host")
      host_replicated = NamedSharding(mesh, P(), memory_kind="pinned_host")

      def _assign_host_sharding(leaf):
        if hasattr(leaf, "shape") and len(leaf.shape) >= 1 and leaf.shape[0] % fsdp_size == 0:
          return host_fsdp
        return host_replicated

      single_replica_shardings = jax.tree.map(_assign_host_sharding, pure_state)
      abstract_single_replica = jax.tree.map(
          lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s),
          pure_state,
          single_replica_shardings,
      )
      abstract_diloco_state, diloco_shardings, _ = diloco.build_abstract_diloco_state(
          config, abstract_single_replica, single_replica_shardings, mesh
      )
      manipulator = fragmenter.FragmentedTreeManipulator.create(abstract_diloco_state.params, config)
      outer_opt = optax.sgd(config.diloco_outer_lr, momentum=config.diloco_outer_momentum, nesterov=True)

      original_get_flat_fragment = manipulator.get_flat_fragment
      observed = []

      def _recording_get_flat_fragment(tree, fragment_idx, has_replica_dim=False):
        for keypath, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
          aval = getattr(leaf, "aval", None)
          if aval is not None and hasattr(aval, "memory_space"):
            observed.append((fragment_idx, has_replica_dim, jax.tree_util.keystr(keypath), aval.memory_space))
        return original_get_flat_fragment(tree, fragment_idx, has_replica_dim=has_replica_dim)

      def _make_sync_and_apply(target_frag_idx):
        @drjax.program(placements={"diloco": config.num_diloco_replicas})
        def _sync_and_apply(state):
          synced = spmd_diloco_sync.synchronize_fragment_state(state, manipulator, target_frag_idx, outer_opt, mesh=mesh)
          return spmd_diloco_sync.apply_fragment_to_inner_state(
              synced, manipulator, target_frag_idx, alpha=0.5, mesh=mesh
          )

        return _sync_and_apply

      with mock.patch.object(manipulator, "get_flat_fragment", side_effect=_recording_get_flat_fragment):
        for frag_idx in (0, 1):
          lowered = jax.jit(_make_sync_and_apply(frag_idx), in_shardings=(diloco_shardings,)).lower(abstract_diloco_state)
          self.assertIsNotNone(lowered)

      self.assertNotEmpty(observed)
      for frag_idx, has_replica_dim, keystr, space in observed:
        is_scanned = "layers" in keystr
        expected = jax.memory.Space.Device if (is_scanned == (frag_idx > 0)) else jax.memory.Space.Host
        self.assertEqual(
            space,
            expected,
            msg=f"frag={frag_idx} rep={has_replica_dim} key={keystr} space={space}",
        )


if __name__ == "__main__":
  absltest.main()
