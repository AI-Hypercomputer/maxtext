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

"""Tests for the minimal m3 training loop."""

import glob
import math
import os
import re
from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax
import jax.extend as jex
import jax.numpy as jnp
import numpy as np

from maxtext.common.common_types import UntrainableParam
from maxtext.configs import pyconfig
from maxtext.m3.configs.pyconfig_bridge import from_pyconfig, to_pyconfig
from maxtext.m3.configs.training_config import MeshConfig, TrainingConfig, TransformConfig
from maxtext.m3.core.data import Batch
from maxtext.m3.core.interfaces import CausalLMOutput
from maxtext.m3.core.sharding import DefaultSharding, create_mesh, project_spec_to_mesh
from maxtext.m3.infra import quantization
from maxtext.m3.infra import transforms as m3_transforms
from maxtext.m3.models.granitemoe import modeling_granitemoe
from maxtext.m3.models.qwen3.qwen3_config import Qwen3Config
from maxtext.m3.train import loop
from tests.utils import m3_test_utils
from tests.utils.test_helpers import get_test_config_path


def _tiny_config(output_dir: str, **overrides):
  """A 2-layer qwen3-0.6b variant small enough to train on CPU in seconds.

  The `base_*` keys are what the model YAML sets; overriding the derived names
  (`emb_dim`, `mlp_dim`, ...) is silently ignored.
  """
  args = {
      "model_name": "qwen3-0.6b",
      "use_m3_model": "true",
      "scan_layers": "false",
      "override_model_config": "true",
      "base_num_decoder_layers": "2",
      "base_emb_dim": "64",
      "base_mlp_dim": "128",
      "base_num_query_heads": "4",
      "base_num_kv_heads": "2",
      "head_dim": "16",
      "vocab_size": "256",
      "per_device_batch_size": "2",
      "max_target_length": "16",
      "steps": "3",
      "enable_checkpointing": "false",
      "base_output_directory": output_dir,
      "run_name": "m3_loop_test",
  }
  args.update({k: str(v) for k, v in overrides.items()})
  return pyconfig.initialize(["", get_test_config_path()] + [f"{k}={v}" for k, v in args.items()])


class TrainLoopTest(absltest.TestCase):
  """Runs the loop end to end on a tiny model."""

  def setUp(self):
    super().setUp()
    self.output_dir = self.create_tempdir().full_path

  def test_tiny_config_takes_effect(self):
    """Guards the `base_*` overrides; a full-size model here would make the suite slow."""
    config = _tiny_config(self.output_dir)
    self.assertEqual(config.emb_dim, 64)
    self.assertEqual(config.num_decoder_layers, 2)

  def test_synthetic_batch_targets_are_shifted_inputs(self):
    config = _tiny_config(self.output_dir)
    batch = loop.make_synthetic_batch(config, create_mesh(), loop.batch_spec(DefaultSharding()), jax.random.key(0))
    self.assertIsInstance(batch, Batch)
    expected_shape = (config.global_batch_size_to_train_on, config.max_target_length)
    inputs, targets = np.asarray(batch.inputs), np.asarray(batch.targets)
    self.assertEqual(inputs.shape, expected_shape)
    np.testing.assert_array_equal(inputs[:, 1:], targets[:, :-1])
    self.assertEqual(batch.segment_ids.dtype, jnp.int32)
    self.assertEqual(batch.weights.dtype, jnp.float32)
    np.testing.assert_array_equal(np.asarray(batch.segment_ids), np.ones(expected_shape, dtype=jnp.int32))
    np.testing.assert_array_equal(np.asarray(batch.weights), np.ones(expected_shape, dtype=jnp.float32))
    self.assertIsNone(batch.extras)

  def test_synthetic_batch_preserves_auto_and_explicit_sharding(self):
    if jax.device_count() < 4:
      self.skipTest(f"needs at least 4 devices, found {jax.device_count()}")
    config = _tiny_config(self.output_dir, per_device_batch_size=1, max_target_length=8)
    spec = loop.batch_spec(DefaultSharding())
    for explicit in (False, True):
      with self.subTest(explicit=explicit):
        mesh = create_mesh(ici={"fsdp": 2, "context": 2}, devices=jax.devices()[:4], explicit=explicit)
        expected = jax.sharding.NamedSharding(mesh, project_spec_to_mesh(spec, mesh))
        batch = loop.make_synthetic_batch(config, mesh, spec, jax.random.key(0))
        self.assertIsNone(batch.extras)
        for field in ("inputs", "targets", "positions", "segment_ids", "weights"):
          arr = getattr(batch, field)
          self.assertTrue(arr.sharding.is_equivalent_to(expected, arr.ndim), (field, arr.sharding, expected))

  def test_train_loop_returns_finite_loss(self):
    loss = loop.train_loop(_tiny_config(self.output_dir))
    self.assertTrue(math.isfinite(loss), f"loss={loss}")

  def test_setup_model_builds_the_optimizer_with_the_model(self):
    config = _tiny_config(self.output_dir)
    mesh = create_mesh()

    with mock.patch.object(loop.optimizers, "get_optimizer", wraps=loop.optimizers.get_optimizer) as get_optimizer:
      with jax.set_mesh(mesh):
        model, _ = loop.setup_model(config, mesh)

    get_optimizer.assert_called_once_with(config, config.learning_rate, model, mesh=mesh)
    sub_args = {"ici_fsdp_parallelism": 2, "ici_tensor_parallelism": 1, "opt_type": "muon", "muon_type": "maxtext_muon"}
    sub_cfg = _tiny_config(self.output_dir, **sub_args)
    sub_mesh = create_mesh(ici={"fsdp": 2}, devices=jax.devices()[:2])
    with jax.set_mesh(sub_mesh):
      loop.setup_model(sub_cfg, sub_mesh)

  def test_optimizer_leaves_untrainable_weights_alone(self):
    config = _tiny_config(self.output_dir, opt_type="adamw", adam_weight_decay=0.5, learning_rate=1.0)
    model = nnx.Dict(kernel=nnx.Param(jnp.ones(2)), fixed=UntrainableParam(jnp.ones(2)))

    optimizer = nnx.Optimizer(model, loop.make_optimizer(config, model), wrt=nnx.Param)
    optimizer.update(model, jax.tree.map(jnp.zeros_like, nnx.state(model, nnx.Param)))

    np.testing.assert_array_equal(model.fixed[...], jnp.ones(2))
    self.assertFalse(jnp.array_equal(model.kernel[...], jnp.ones(2)))

  def test_train_loop_with_host_offload_matches_baseline_and_avoids_per_step_traversal(self):
    base_loss = loop.train_loop(_tiny_config(self.output_dir, dtype="float32", weight_dtype="float32", steps=3))
    with (
        mock.patch.object(nnx, "state", wraps=nnx.state) as state_spy,
        mock.patch.object(nnx.graphlib, "flatten", wraps=nnx.graphlib.flatten) as flatten_spy,
    ):
      offload_loss_2 = loop.train_loop(
          _tiny_config(
              self.output_dir,
              dtype="float32",
              weight_dtype="float32",
              steps=2,
              optimizer_memory_host_offload="true",
              parameter_memory_host_offload="true",
          )
      )
      state_calls_2, flatten_calls_2 = state_spy.call_count, flatten_spy.call_count

      state_spy.reset_mock()
      flatten_spy.reset_mock()
      offload_loss_3 = loop.train_loop(
          _tiny_config(
              self.output_dir,
              dtype="float32",
              weight_dtype="float32",
              steps=3,
              optimizer_memory_host_offload="true",
              parameter_memory_host_offload="true",
          )
      )
      state_calls_3, flatten_calls_3 = state_spy.call_count, flatten_spy.call_count

    self.assertTrue(math.isfinite(offload_loss_2))
    self.assertAlmostEqual(offload_loss_3, base_loss, places=5)
    self.assertEqual(state_calls_2, state_calls_3)
    self.assertEqual(flatten_calls_2, flatten_calls_3)

  def test_train_loop_writes_xplane_profile(self):
    config = _tiny_config(self.output_dir, profiler="xplane", skip_first_n_steps_for_profiler=1, profiler_steps=1)
    loop.train_loop(config)
    traces = glob.glob(os.path.join(config.tensorboard_dir, "**", "*.xplane.pb"), recursive=True)
    self.assertNotEmpty(traces, f"no .xplane.pb under {config.tensorboard_dir}")

  def test_train_step_ops_carry_named_scopes(self):
    for overrides in ({}, {"quantization": "int8", "use_qwix_quantization": "true"}):
      with self.subTest(**overrides):
        config = _tiny_config(self.output_dir, **overrides)
        mesh = create_mesh()
        with jax.set_mesh(mesh):
          model, optimizer = loop.setup_model(config, mesh)
          batch = loop.make_synthetic_batch(config, mesh, loop.batch_spec(DefaultSharding()), jax.random.key(0))
          hlo = loop.train_step.lower(model, optimizer, batch).compile().as_text()
          if overrides:
            # Scopes go on after qwix; its matmuls must stay quantized.
            example = quantization.example_inputs(config)
            self.assertGreater(quantization.quantized_matmuls(model, jnp.int8, *example), 0)
        # Scopes entered under `value_and_grad` read `jvp(decoder)/...`; drop the transform wrappers.
        names = {re.sub(r"\w+\(|\)", "", n) for n in re.findall(r'op_name="([^"]*)"', hlo)}
        for scope in ("decoder/layers/0/mlp/wi_0/", "cross_entropy/", "optimizer/"):
          self.assertTrue(any(scope in n for n in names), f"no op under {scope}")

  def test_train_loop_avoids_per_step_graph_traversal(self):
    with (
        mock.patch.object(nnx, "state", wraps=nnx.state) as state_spy,
        mock.patch.object(nnx.graphlib, "flatten", wraps=nnx.graphlib.flatten) as flatten_spy,
    ):
      loop.train_loop(_tiny_config(self.output_dir, steps=2))
      state_calls_2, flatten_calls_2 = state_spy.call_count, flatten_spy.call_count

      state_spy.reset_mock()
      flatten_spy.reset_mock()
      loop.train_loop(_tiny_config(self.output_dir, steps=5))
      state_calls_5, flatten_calls_5 = state_spy.call_count, flatten_spy.call_count

    self.assertEqual(state_calls_2, state_calls_5)
    self.assertEqual(flatten_calls_2, flatten_calls_5)

  def test_matmul_precision_reaches_the_step(self):
    """`matmul_precision` is baked into every `dot_general` of the step at trace time."""
    seen = {}
    original = nnx.cached_partial

    def precisions(jaxpr):
      for eqn in jaxpr.eqns:
        if eqn.primitive.name == "dot_general":
          yield str(eqn.params["precision"])
        for value in eqn.params.values():
          if isinstance(value, jex.core.ClosedJaxpr):
            yield from precisions(value.jaxpr)

    def spy(fn, model, optimizer):
      # Trace the forward pass functionally (the cached step mutates state in place, which a bare
      # `make_jaxpr` rejects); it runs inside the loop's `default_matmul_precision` like the step does.
      graphdef, state = nnx.split(model)
      step_fn = original(fn, model, optimizer)

      def forward(state, batch):
        return loop.loss_fn(nnx.merge(graphdef, state), batch)

      def traced(batch):
        seen["precisions"] = set(precisions(jax.make_jaxpr(forward)(state, batch).jaxpr))
        return step_fn(batch)

      return traced

    for setting, expected in (("highest", "HIGHEST"), ("default", "DEFAULT")):
      with mock.patch.object(nnx, "cached_partial", spy):
        loop.train_loop(_tiny_config(self.output_dir, dtype="float32", matmul_precision=setting, steps=1))
      self.assertNotEmpty(seen["precisions"])
      self.assertTrue(all(expected in p for p in seen["precisions"]), (setting, seen["precisions"]))

  def test_rejects_grad_dtype_other_than_float32(self):
    with self.assertRaisesRegex(ValueError, "grad_dtype=bfloat16"):
      loop.train_loop(_tiny_config(self.output_dir, grad_dtype="bfloat16"))

  def test_rejects_gradient_accumulation(self):
    with self.assertRaisesRegex(ValueError, "gradient_accumulation_steps=2"):
      loop.train_loop(_tiny_config(self.output_dir, gradient_accumulation_steps=2))

  def test_rejects_batch_that_does_not_split_over_mesh(self):
    """`per_device_batch_size=0.5` never splits: batch 0 on one device, n // 2 on n devices."""
    with self.assertRaisesRegex(ValueError, "does not split over"):
      loop.train_loop(_tiny_config(self.output_dir, per_device_batch_size=0.5))

  def _tiny_typed_configs(self, **train_overrides) -> tuple[Qwen3Config, TrainingConfig]:
    """A tiny typed `(Qwen3Config, TrainingConfig)` pair for CPU tests; `train_overrides` are `TrainingConfig` fields."""
    model_cfg = m3_test_utils.tiny_model_config("qwen3-0.6b", float32_logits=False)
    train_kwargs = {
        "run_name": "m3_loop_typed_test",
        "base_output_directory": self.output_dir,
        "per_device_batch_size": 2.0,
        "max_target_length": 16,
        "steps": 3,
        "transforms": TransformConfig(scan_layers=False),
        **train_overrides,
    }
    return model_cfg, TrainingConfig(**train_kwargs)

  def test_typed_train_loop_matches_pyconfig_loss(self):
    legacy_cfg = _tiny_config(self.output_dir, steps=2)
    bridged = from_pyconfig(legacy_cfg)
    legacy_loss = loop.train_loop(legacy_cfg)
    typed_loss = loop.train_loop(bridged)
    self.assertTrue(math.isfinite(typed_loss))
    self.assertAlmostEqual(typed_loss, legacy_loss, places=6)

    # Non-Qwen3 dense families (`llama3`) execute cleanly with zero-YAML typed configs.
    llama_cfg = m3_test_utils.tiny_model_config("llama3.1-8b")
    self.assertTrue(math.isfinite(loop.train_loop((llama_cfg, self._tiny_typed_configs(steps=1)[1]))))

  def test_setup_model_named_scopes_toggle(self):
    model_cfg, tx_on = self._tiny_typed_configs(transforms=TransformConfig(scan_layers=False, named_scopes=True))
    _, tx_off = self._tiny_typed_configs(transforms=TransformConfig(scan_layers=False, named_scopes=False))
    mesh = create_mesh()
    with jax.set_mesh(mesh):
      rt = to_pyconfig(model_cfg, tx_on)
      batch = jax.eval_shape(
          lambda k: loop.make_synthetic_batch(rt, mesh, loop.batch_spec(DefaultSharding()), k),
          jax.random.key(0),
      )
      model_on, opt_on = nnx.eval_shape(lambda: loop.setup_model(rt, mesh, named_scopes=tx_on.transforms.named_scopes))
      mlir_on = re.sub(r"\w+\(|\)", "", loop.train_step.lower(model_on, opt_on, batch).as_text(debug_info=True))
      self.assertIn("decoder/layers/0/mlp/wi_0/", mlir_on)

      model_off, opt_off = nnx.eval_shape(
          lambda: loop.setup_model(to_pyconfig(model_cfg, tx_off), mesh, named_scopes=tx_off.transforms.named_scopes)
      )
      mlir_off = re.sub(r"\w+\(|\)", "", loop.train_step.lower(model_off, opt_off, batch).as_text(debug_info=True))
      self.assertNotIn("decoder/layers/0/mlp/wi_0/", mlir_off)

  def test_typed_validation_errors(self):
    model_cfg, train_cfg = self._tiny_typed_configs()
    with self.assertRaisesRegex(TypeError, "1-tuple"):
      loop.train_loop((model_cfg,))
    # Models on the shared MoE executor need backend settings `to_pyconfig` does not translate yet.
    with self.assertRaisesRegex(NotImplementedError, "MoE executor"):
      loop.train_loop((m3_test_utils.tiny_model_config("granite-3.0-1b-a400m"), train_cfg))
    if jax.device_count() >= 2:
      bad_kv_cfg = m3_test_utils.tiny_model_config("qwen3-0.6b", num_key_value_heads=1)
      with self.assertRaisesRegex(ValueError, "num_key_value_heads"):
        loop.train_loop((bad_kv_cfg, self._tiny_typed_configs(mesh=MeshConfig(ici={"tensor": 2}))[1]))
      cp_mesh = loop.mesh_from_config(
          to_pyconfig(model_cfg, self._tiny_typed_configs(mesh=MeshConfig(ici={"context": 2}))[1])
      )
      self.assertEqual(cp_mesh.shape["context"], 2)

  def test_main_dispatches_zero_yaml_and_yaml_command_lines(self):
    with mock.patch.object(loop, "train_loop") as train_loop:
      loop.main(["loop.py", "--model_name=qwen3-0.6b", "--transforms.scan_layers=false", "--steps=1"])
    ((model_cfg, train_cfg),), _ = train_loop.call_args
    self.assertIsInstance(model_cfg, Qwen3Config)
    self.assertFalse(train_cfg.transforms.scan_layers)
    self.assertEqual(train_cfg.steps, 1)

    # Legacy `base.yml` and bare `key=value` CLIs stay on `pyconfig`, keeping every setting `TrainingConfig` lacks.
    for prefix in ([get_test_config_path()], []):
      with mock.patch.object(loop, "train_loop") as train_loop:
        loop.main(["loop.py", *prefix, "model_name=qwen3-0.6b", "steps=1", "skip_jax_distributed_system=true"])
      (yml_cfg,), _ = train_loop.call_args
      self.assertIsInstance(yml_cfg, pyconfig.HyperParameters)
      self.assertEqual((yml_cfg.model_name, yml_cfg.steps), ("qwen3-0.6b", 1))

  def test_moe_aux_loss_and_router_grads_and_missing_aux_fail_fast(self):
    gm_args = {"model_name": "granite-3.0-1b-a400m", "base_emb_dim": 32, "base_mlp_dim": 64, "base_moe_mlp_dim": 64}
    gm_args |= {"num_experts": 4, "num_experts_per_tok": 2, "per_device_batch_size": 1, "max_target_length": 8}
    cfg = _tiny_config(self.output_dir, **gm_args, load_balance_loss_weight=0.5, dtype="float32", weight_dtype="float32")
    mesh = create_mesh()
    with jax.set_mesh(mesh):
      model, _ = loop.setup_model(cfg, mesh)
      batch = loop.make_synthetic_batch(cfg, mesh, loop.batch_spec(DefaultSharding()), jax.random.key(1))
      ref_loss, _ = nnx.jit(
          lambda m, b: modeling_granitemoe.compute_granitemoe_loss(
              model=m, tokens=b.inputs, decoder_target_tokens=b.targets, decoder_positions=b.positions
          )
      )(model, batch)
      loss, grads = nnx.jit(nnx.value_and_grad(loop.loss_fn))(model, batch)
    np.testing.assert_allclose(float(loss), float(ref_loss), rtol=1e-5, atol=1e-5)
    self.assertGreater(float(jnp.linalg.norm(grads.layers.block_sparse_moe.router.weight[...])), 0.0)

    class _RouterSeqModel(nnx.Module):
      """Toy router sequence module returning `(logits, [router_aux])` on `return_aux=True`."""

      def __init__(self):
        self.config = SimpleNamespace(num_experts=2, router_aux_loss_coef=0.0, load_balance_loss_weight=0.5)
        self.gate = nnx.Param(jnp.array([1.0, -1.0], dtype=jnp.float32))

      def __call__(self, inputs, positions, *, return_aux=False):
        del positions
        probs = jax.nn.softmax(jnp.broadcast_to(self.gate[...], (inputs.size, 2)), axis=-1)
        logits = jnp.zeros(inputs.shape + (4,), dtype=jnp.float32)
        aux = [{"router_probs": probs, "router_indices": jnp.argmax(probs, axis=-1, keepdims=True)}]
        return (logits, aux) if return_aux else logits

    seq_m = _RouterSeqModel()
    zeros_t = jnp.zeros((batch.inputs.shape[0], 2), jnp.int32)
    seq_b = Batch(
        inputs=batch.inputs[:, :2],
        targets=zeros_t,
        positions=batch.positions[:, :2],
        segment_ids=jnp.ones_like(zeros_t),
        weights=jnp.ones(zeros_t.shape, jnp.float32),
    )
    seq_loss, seq_g = nnx.jit(nnx.value_and_grad(loop.loss_fn))(seq_m, seq_b)
    np.testing.assert_allclose(float(seq_loss), np.log(4.0) + 0.5 * 2.0 / (1.0 + np.exp(-2.0)), rtol=1e-6)
    with (
        mock.patch.object(type(seq_m), "__call__", return_value=jnp.zeros(seq_b.inputs.shape + (4,), jnp.float32)),
        self.assertRaisesRegex(ValueError, "return.*logits, aux"),
    ):
      loop.loss_fn(seq_m, seq_b)
    seq_m.config = SimpleNamespace(num_experts=2, router_aux_loss_coef=0.0, load_balance_loss_weight=-0.1)
    with self.assertRaisesRegex(ValueError, "Negative MoE"):
      loop.loss_fn(seq_m, seq_b)
    self.assertGreater(float(jnp.linalg.norm(seq_g.gate[...])), 0.0)

    class _TwoArgMoE(nnx.Module):
      config = SimpleNamespace(num_experts=4, load_balance_loss_weight=0.5)
      causal = True

      def __call__(self, inputs, _pos):
        logits = jnp.zeros(inputs.shape + (4,), jnp.float32)
        return CausalLMOutput(logits=logits, aux_loss=jnp.float32(0.25)) if self.causal else logits

    class _KwargsMoE(_TwoArgMoE):

      def __call__(self, inputs, _pos, **_kw):
        return super().__call__(inputs, _pos)

    for moe_mod in (_TwoArgMoE(), _KwargsMoE()):
      np.testing.assert_allclose(float(loop.loss_fn(moe_mod, seq_b)), np.log(4.0) + 0.25, rtol=1e-6)
    raw_m = _TwoArgMoE()
    raw_m.causal = False
    with self.assertRaisesRegex(ValueError, "return_aux=True.*CausalLMOutput"):
      loop.loss_fn(raw_m, seq_b)

  def test_loss_fn_rejects_extras_for_non_causal_lm(self):
    class _PlainModel(nnx.Module):

      def __call__(self, inputs, _positions):
        return jnp.zeros(inputs.shape + (4,), dtype=jnp.float32)

    tokens = jnp.ones((1, 4), dtype=jnp.int32)
    batch = Batch(
        inputs=tokens,
        targets=tokens,
        positions=jnp.arange(4, dtype=jnp.int32)[None, :],
        segment_ids=jnp.ones((1, 4), dtype=jnp.int32),
        weights=jnp.ones((1, 4), dtype=jnp.float32),
        extras={"images": jnp.zeros((1, 2, 4), dtype=jnp.float32)},
    )
    with self.assertRaisesRegex(NotImplementedError, r"Batch\.extras"):
      loop.loss_fn(_PlainModel(), batch)

  def test_apply_model_transforms_uses_model_sharding_for_remat_tag_check(self):
    config = _tiny_config(self.output_dir, remat_policy="none")
    mesh = create_mesh()
    custom_sharding = DefaultSharding()
    model = SimpleNamespace(sharding=custom_sharding)
    with (
        mock.patch.object(m3_transforms.m3_pipeline, "maybe_apply_pipeline", side_effect=lambda m, *_, **__: m) as pipe_m,
        mock.patch.object(m3_transforms.m3_remat, "check_model_tags") as check_tags_m,
        mock.patch.object(m3_transforms, "sharding_from_config", side_effect=AssertionError("unexpected fallback")),
    ):
      out = m3_transforms.apply_model_transforms(model, config, mesh, sharding=None, named_scopes=False)
    self.assertIs(out, model)
    self.assertIs(pipe_m.call_args.kwargs["sharding"], custom_sharding)
    self.assertIs(check_tags_m.call_args.kwargs["sharding"], custom_sharding)


if __name__ == "__main__":
  absltest.main()
