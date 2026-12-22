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

"""Minimal m3 training loop, intended for collecting profiles.

Deliberately bare: synthetic data, AdamW at a constant learning rate, plain
next-token cross entropy, no checkpointing, no eval, no metrics writer. It
exists so an m3 model can be stepped end to end and traced; it is not a
replacement for `maxtext.trainers.pre_train.train`.

Configuration is a typed `(ModelConfig, TrainingConfig)` pair, from the
zero-YAML CLI (`maxtext.m3.configs.cli_parser.parse_args`) or built in code.
The legacy form, a `pyconfig` object (`MaxTextConfig` / `HyperParameters`) from
a `base.yml key=value` command line, is still accepted, and still needed for
the cases listed below. The typed pair is translated into a `MaxTextConfig`
(`pyconfig_bridge.to_pyconfig`), so both run the code below. The
`pyconfig` fields read here are `steps`,
`per_device_batch_size`, `max_target_length`, `learning_rate`, the optimizer
fields consumed by `maxtext.optimizers.optimizers.get_optimizer`,
`gradient_clipping_threshold`, `init_weights_seed`, the precision fields
`matmul_precision` and `quantization`, the mesh and sharding fields consumed
by `maxtext.m3.core.sharding.mesh_from_config` and `sharding_from_config`
(`ici_*_parallelism`, `dcn_*_parallelism`, `shard_mode`), the pipeline fields
consumed by `maxtext.m3.infra.pipeline.schedule_from_config` when the mesh has
more than one `stage` (`num_pipeline_microbatches`, `num_pipeline_repeats`, ...),
and the profiler fields consumed by `maxtext.common.profiler.Profiler`
(`profiler`, `skip_first_n_steps_for_profiler`, `profiler_steps`, ...). The
trace is written under `config.tensorboard_dir`. `gradient_accumulation_steps > 1`,
`grad_dtype` other than float32, and batch or sequence sizes that do not split
over the mesh are rejected rather than emulated.

`TrainingConfig` does not carry pipeline (`stage`) settings yet, and
`to_pyconfig` does not translate `TrainingConfig.moe` yet, so a typed run has
one pipeline stage and rejects models that use the shared MoE executor
(`MODEL_MOE_EXECUTOR_SUPPORT`); use the legacy `base.yml` form for those.
Typed runs also skip `max_utils.maybe_initialize_jax_distributed_system` (Cloud
TPU auto-initializes multi-host; use the legacy `base.yml` form or call
`jax.distributed.initialize()` first for multi-host GPU).

`setup_model` is where infrastructure is composed, in the order every m3
driver follows:

    construct -> pipeline -> scan -> remat -> quantize -> named scopes -> host offload -> optimizer

Each transform is a function from `maxtext.m3.infra`. Named scopes apply unless
`TrainingConfig.transforms.named_scopes` is False (always, for `pyconfig`); the
others read one config field (the mesh's `stage` axis, for the pipeline) and are
a no-op when that field is off. Models never see any of it.

Precision follows legacy MaxText: `weight_dtype` (float32 master weights)
and `dtype` (bfloat16 compute) are applied by the model at construction;
the optimizer keeps its moments in `weight_dtype`; the loss is computed in
float32; and `matmul_precision` is applied here, by running setup and every
step under `jax.default_matmul_precision`. It only affects float32 matmul
operands -- on TPU, `default` is one bfloat16 pass and `highest` is full
float32 -- so with bfloat16 compute it is a no-op, as in legacy.

Parameters are sharded by the model at construction from its own `Sharding`
strategy (`DefaultSharding` for Qwen3: FSDP over the model dimension, tensor
parallelism over heads and MLP width, optional sequence parallelism over norms
and residuals, and batch over the data axes). `train_loop` resolves
`sharding_from_config(config)` to lay out the input batch and logs the fraction
of parameters each device holds, so replication is visible.

Examples (CPU or TPU)::

    # Zero-YAML CLI:
    python3 -m maxtext.m3.train.loop \\
      --model_name=qwen3-0.6b --transforms.scan_layers=false \\
      --per_device_batch_size=1 --max_target_length=256 --steps=8 \\
      --profiling.profiler=xplane --profiling.skip_first_n_steps_for_profiler=3 \\
      --profiling.profiler_steps=3 --base_output_directory=/tmp/m3 \\
      --run_name=qwen3_profile

    # Legacy base.yml form (only for cases above not yet in typed configs):
    python3 -m maxtext.m3.train.loop src/maxtext/configs/base.yml \\
      model_name=qwen3-0.6b use_m3_model=true scan_layers=false \\
      per_device_batch_size=1 max_target_length=256 steps=8 \\
      profiler=xplane skip_first_n_steps_for_profiler=3 profiler_steps=3 \\
      base_output_directory=/tmp/m3 run_name=qwen3_profile \\
      enable_checkpointing=false
"""

from collections.abc import Sequence
import enum
import functools
from typing import Any
import math
import time

from absl import app
from absl import flags
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
import optax

from maxtext.common import profiler
from maxtext.configs import pyconfig
from maxtext.m3 import models as m3_models
from maxtext.m3.configs import cli_parser
from maxtext.m3.configs.pyconfig_bridge import to_pyconfig
from maxtext.m3.configs.training_config import validate_training_config
from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.core.interfaces import CausalLM, CausalLMOutput
from maxtext.m3.core.sharding import (
    Sharding,
    TensorType,
    ambient_mesh_is_explicit,
    mesh_from_config,
    project_spec_to_mesh,
    sharding_from_config,
)
from maxtext.m3.infra import offload as m3_offload
from maxtext.m3.infra import pipeline as m3_pipeline
from maxtext.m3.infra import quantization
from maxtext.m3.infra import remat as m3_remat
from maxtext.m3.infra import scan as m3_scan
from maxtext.m3.infra.named_scopes import add_named_scopes
from maxtext.optimizers import optimizers
from maxtext.utils import max_logging
from maxtext.utils import max_utils


def make_optimizer(config, model=None) -> optax.GradientTransformation:
  """`optimizers.get_optimizer` plus global-norm clipping, which it leaves to the caller."""
  tx = optimizers.get_optimizer(config, config.learning_rate, model)
  if config.gradient_clipping_threshold > 0:
    return optax.chain(optax.clip_by_global_norm(config.gradient_clipping_threshold), tx)
  return tx


def setup_model(
    config,
    mesh: Mesh,
    sharding: Sharding | None = None,
    *,
    named_scopes: bool = True,
) -> tuple[nnx.Module, nnx.Optimizer]:
  """Builds the model and optimizer with every transform applied, in the fixed order.

  `config` is a `pyconfig` object (for a typed run, `to_pyconfig(model_cfg, train_cfg)`).

  Must run inside `jax.set_mesh(mesh)`. The model places its parameters from
  `sharding` (or its own default strategy when `sharding` is `None`) as it is
  constructed. The pipeline comes first: it groups the layers into stages,
  scanning each stage's layers itself when `scan_layers` is set, so scan has
  nothing left to do after it. Scan and remat come before quantization, which
  records module paths and so must see the final structure; quantization traces
  one forward pass of the training shape. Named scopes come after all of them:
  they only label ops, and pipeline and scan need identical layer classes. The
  optimizer comes last, as it must see the final model.
  """
  create_kw = {"sharding": sharding} if sharding is not None else {}
  model = m3_models.create_model(config, mesh, rngs=nnx.Rngs(config.init_weights_seed), **create_kw)
  model = m3_pipeline.maybe_apply_pipeline(model, config, mesh, sharding=getattr(model, "sharding", None) or sharding)
  model = m3_scan.maybe_apply_scan(model, config)
  model = m3_remat.maybe_apply_remat(model, config)
  sharding_obj = sharding or sharding_from_config(config)
  m3_remat.check_model_tags(model, config, mesh=mesh, sharding=sharding_obj)
  if getattr(config, "quantization", "") and ambient_mesh_is_explicit():
    raise ValueError(
        "quantization is not supported with shard_mode='explicit' yet: qwix drops out_sharding on quantized matmuls. "
        "Use shard_mode='auto'."
    )
  model = quantization.maybe_quantize(model, config, *quantization.example_inputs(config))
  if named_scopes:
    model = add_named_scopes(model)
  model = m3_offload.maybe_offload_parameters(model, config)
  if m3_offload.is_selective_host_offload_enabled(config):
    # Global-norm clipping must span device and row-sparse host gradients together.
    tx = optimizers.get_optimizer(config, config.learning_rate, model)
    clip_thresh = float(getattr(config, "gradient_clipping_threshold", 0.0) or 0.0)  # jmp-waiver: SILENT_CONFIG_FALLBACK
    optimizer = m3_offload.make_optimizer(model, tx, config, clip_max_norm=clip_thresh)
  else:
    optimizer = m3_offload.make_optimizer(model, make_optimizer(config, model), config)
  return model, optimizer


def batch_spec(sharding: Sharding) -> P:
  """How a `(batch, length)` token array is laid out: the strategy's activation rule for `batch`."""
  return sharding("input_tokens", ("batch", "length"), TensorType.ACTIVATION)


def _axis_shards(mesh: Mesh, spec: P, dim: int) -> int:
  """Number of ways `spec` splits dimension `dim` on `mesh`."""
  projected = project_spec_to_mesh(spec, mesh)
  axes = projected[dim] if len(projected) > dim else None
  axes = () if axes is None else ((axes,) if isinstance(axes, str) else tuple(axes))
  return math.prod(mesh.shape[axis] for axis in axes)


def _batch_shards(mesh: Mesh, spec: P) -> int:
  """Number of ways `spec` splits the batch dimension on `mesh`."""
  return _axis_shards(mesh, spec, 0)


def params_held_per_device(model: nnx.Module) -> float:
  """Fraction of the parameter elements each device holds: 1.0 means fully replicated."""
  params = nnx.state(model, nnx.Param)
  if not jax.tree.leaves(params):
    return 1.0
  return float(max_utils.calculate_total_params_per_chip(params) / max_utils.calculate_num_params_from_pytree(params))


@functools.lru_cache(maxsize=32)
def _synthetic_batch_fn(batch_size: int, seq_len: int, vocab_size: int, mesh: Mesh, spec: P):
  """Jitted batch generator for one shape, with output laid out as `spec`.

  One asynchronously dispatched program instead of several eager ops plus a
  `device_put`. This avoids idle time at the start of each step. `out_shardings`
  (rather than `with_sharding_constraint`) keeps the exact spec instead of
  letting XLA drop size-1 axes.
  """

  def body(key: jax.Array) -> dict[str, jax.Array]:
    tokens = jax.random.randint(key, (batch_size, seq_len + 1), 0, vocab_size, dtype=jnp.int32)
    positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch_size, seq_len))
    return {"inputs": tokens[:, :-1], "targets": tokens[:, 1:], "positions": positions}

  return jax.jit(body, out_shardings=NamedSharding(mesh, project_spec_to_mesh(spec, mesh)))


def make_synthetic_batch(config, mesh: Mesh, spec: P | Sharding, key: jax.Array) -> dict[str, jax.Array]:
  """Random token batch, laid out as `spec` (`batch_spec` of the strategy).

  Targets are the inputs shifted left by one, so the loss is ordinary
  next-token prediction rather than a constant.
  """
  spec_p = batch_spec(spec) if isinstance(spec, Sharding) else spec
  fn = _synthetic_batch_fn(
      config.global_batch_size_to_train_on, config.max_target_length, config.vocab_size, mesh, spec_p
  )
  return fn(key)


def loss_fn(model: nnx.Module, batch: dict[str, jax.Array]) -> jax.Array:
  """Mean next-token cross entropy (plus optional `CausalLMOutput.aux_loss`), computed in float32."""
  if isinstance(model, CausalLM):
    segment_ids = batch.get("segment_ids")
    if segment_ids is None:
      segment_ids = batch.get("inputs_segmentation")
    out = model(
        batch["inputs"],
        batch["positions"],
        segment_ids,
        targets=batch.get("targets"),
        deterministic=False,
    )
    is_causal_out = True
    logits = out.logits
  else:
    out = model(batch["inputs"], batch["positions"])
    is_causal_out = isinstance(out, CausalLMOutput)
    logits = out.logits if is_causal_out else out
  with jax.named_scope("cross_entropy"):
    logits_fp32 = logits.astype(jnp.float32)
    if not jax.sharding.get_abstract_mesh().empty and ambient_mesh_is_explicit():
      target_sharding = jax.typeof(batch["targets"]).sharding
      target_spec = target_sharding.spec if hasattr(target_sharding, "spec") else P()
      losses = jax.sharding.auto_axes(
          optax.softmax_cross_entropy_with_integer_labels,
          out_sharding=target_spec,
      )(logits_fp32, batch["targets"])
    else:
      losses = optax.softmax_cross_entropy_with_integer_labels(logits_fp32, batch["targets"])
    loss = jnp.mean(losses)
  if is_causal_out and out.aux_loss is not None:
    loss = loss + jnp.asarray(out.aux_loss, jnp.float32)
  return loss


@nnx.jit(donate_argnums=(0, 1))
def train_step(model: nnx.Module, optimizer: nnx.Optimizer, batch: dict[str, jax.Array]) -> jax.Array:
  """One forward/backward/update. Mutates `model` and `optimizer` in place."""
  if m3_offload.has_selective_host_offload(model):
    loss, grads = m3_offload.value_and_grad(
        loss_fn,
        model,
        batch,
        input_tokens=batch.get("inputs"),
        segment_ids=batch.get("inputs_segmentation"),
    )
  else:
    loss, grads = nnx.value_and_grad(loss_fn)(model, batch)
  with jax.named_scope("optimizer"):
    optimizer.update(model, grads)
  return loss


get_device_hbm_stats = m3_offload.get_device_hbm_stats


def _log_step(
    step: int,
    loss: jax.Array,
    last_done: float,
    tokens_per_step: int,
    *,
    device: Any = None,
) -> tuple[float, float]:
  """Blocks until `step` finishes, logs it (with TPU HBM stats when available), and returns `(loss, done)`."""
  loss = float(loss)
  done = time.perf_counter()
  step_time = done - last_done
  hbm = get_device_hbm_stats(device)
  hbm_suffix = (
      f", hbm_allocated_gib={hbm['hbm_allocated_gib']:.2f}"
      f", hbm_peak_in_use_gib={hbm['hbm_peak_in_use_gib']:.2f}"
      f", hbm_peak_allocated_gib={hbm['hbm_peak_allocated_gib']:.2f}"
      if hbm is not None
      else ""
  )
  max_logging.log(
      f"step {step}: loss {loss:.4f}, {step_time:.3f}s, {tokens_per_step / step_time:,.0f} tokens/s{hbm_suffix}"
  )
  return loss, done


def train_loop(config) -> float:
  """Builds the model and optimizer, runs `steps` steps, and returns the last loss.

  Takes either a `pyconfig` object or a `(ModelConfig, TrainingConfig)` pair.
  """
  model_cfg, train_cfg, named_scopes = None, None, True
  if isinstance(config, tuple):
    if len(config) != 2:
      raise TypeError(f"Expected a `(ModelConfig, TrainingConfig)` pair; got a {len(config)}-tuple.")
    model_cfg, train_cfg = config
    config = to_pyconfig(model_cfg, train_cfg)  # Raises `TypeError` unless both are typed.
    if model_cfg.model_name in m3_models.MODEL_MOE_EXECUTOR_SUPPORT:
      raise NotImplementedError(
          f"m3 loop cannot train {model_cfg.model_name!r} from a `ModelConfig` yet: its MoE executor reads backend "
          "settings (`megablox`, `use_tokamax_gmm`, ...) that `to_pyconfig` does not translate from "
          "`TrainingConfig.moe` yet. Use the `base.yml key=value` form."
      )
    named_scopes = train_cfg.transforms.named_scopes
  m3_models.validate_model_moe_config(config)
  mesh = mesh_from_config(config)
  if model_cfg is not None and train_cfg is not None:
    validate_training_config(model_cfg, train_cfg, mesh_shape=dict(mesh.shape))
  m3_models.validate_model_moe_config(config, mesh=mesh)
  m3_kernels.validate_attention_config(config, mesh=mesh)
  # Lays out the input batch; `setup_model` lets the model resolve its own
  # parameter strategy from `config`.
  sharding = sharding_from_config(config)
  explicit = all(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types)
  max_logging.log(
      f"m3 loop: mesh {dict(mesh.shape)} over {len(jax.devices())} device(s), "
      f"{'explicit' if explicit else 'auto'} sharding"
  )

  # `global_batch_size_to_train_on` already includes gradient accumulation, and
  # the loop does none, so GA > 1 would silently run one GA-times-larger step.
  if config.gradient_accumulation_steps > 1:
    raise ValueError(
        "m3 loop does not accumulate gradients yet; "
        f"got gradient_accumulation_steps={config.gradient_accumulation_steps}."
    )
  # Legacy casts gradients to `grad_dtype` before the optimizer; this loop keeps
  # them in float32, so any other setting would be ignored rather than applied.
  if jnp.dtype(config.grad_dtype) != jnp.float32:
    raise ValueError(f"m3 loop keeps gradients in float32; got grad_dtype={jnp.dtype(config.grad_dtype).name}.")
  batch_size = config.global_batch_size_to_train_on
  spec = batch_spec(sharding)
  batch_shards = _batch_shards(mesh, spec)
  if batch_size == 0 or batch_size % batch_shards:
    raise ValueError(
        f"per_device_batch_size={config.per_device_batch_size} gives a global batch of {batch_size}, which does not "
        f"split over the {batch_shards} shards of {spec}."
    )
  norm_seq_spec = sharding("decoder_layer_input", ("batch", "norm_length", "embed"), TensorType.ACTIVATION)
  seq_shards = _axis_shards(mesh, norm_seq_spec, 1)
  if config.max_target_length % seq_shards:
    raise ValueError(
        f"max_target_length={config.max_target_length} is not divisible by the {seq_shards} sequence shards of "
        f"{norm_seq_spec}."
    )

  # Same strings as legacy (`default` / `high` / `highest`); pyconfig hands over a `str` Enum.
  matmul_precision = getattr(config.matmul_precision, "value", config.matmul_precision)
  with jax.set_mesh(mesh), jax.default_matmul_precision(matmul_precision):
    model, optimizer = setup_model(config, mesh, named_scopes=named_scopes)

    num_params = sum(x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param)))
    tokens_per_step = config.global_batch_size_to_train_on * config.max_target_length
    quant_val = config.quantization.value if isinstance(config.quantization, enum.Enum) else config.quantization
    max_logging.log(
        f"m3 loop: {config.model_name}, {num_params / 1e9:.3f}B params, "
        f"{params_held_per_device(model):.1%} of them per device, "
        f"batch {config.global_batch_size_to_train_on} x {config.max_target_length} tokens, "
        f"matmul_precision={matmul_precision}, "
        f"quantization={quant_val or 'none'}, "
        f"optimizer_offload={bool(config.optimizer_memory_host_offload)}, "
        f"param_offload={bool(config.parameter_memory_host_offload)}"
    )

    prof = profiler.Profiler(config, offset_step=0)
    data_key = jax.random.key(config.init_weights_seed)
    loss = float("nan")
    # Walk the model and optimizer graphs once before the loop so `nnx.jit`
    # does not split and merge them on every step.
    step_fn = nnx.cached_partial(train_step, model, optimizer)
    # Steps are logged one iteration late. Reading a loss blocks until its step
    # finishes, so doing it right after dispatch would leave the device idle
    # while the host prepares the next step. Reading step N-1's loss after
    # dispatching step N keeps one step queued. Step time is the interval
    # between consecutive completions, so step 0's includes compilation.
    pending = None  # (step, loss) dispatched but not yet logged.
    last_done = time.perf_counter()
    for step in range(config.steps):
      batch = make_synthetic_batch(config, mesh, spec, jax.random.fold_in(data_key, step))
      prof.maybe_activate_profiler(step, pending)
      with jax.profiler.StepTraceAnnotation("train", step_num=step):
        step_loss = step_fn(batch)
      if pending is not None:
        loss, last_done = _log_step(*pending, last_done, tokens_per_step)
      pending = (step, step_loss)
      prof.maybe_deactivate_profiler(step, pending)
    if pending is not None:
      loss, last_done = _log_step(*pending, last_done, tokens_per_step)

    if config.profiler:
      max_logging.log(f"m3 loop: profile written under {config.tensorboard_dir}")
    return loss


def main(argv: Sequence[str]) -> None:
  """Runs `--flag` command lines through `cli_parser`, and legacy `base.yml` / `key=value` ones through `pyconfig`.

  Unlike `pyconfig.initialize`, the `--flag` path does not call
  `max_utils.maybe_initialize_jax_distributed_system` (`TrainingConfig` does not carry `hardware` or
  distributed-init flags yet). Cloud TPU auto-initializes multi-host; for multi-host GPU, use the `base.yml` form
  or call `jax.distributed.initialize()` before `train_loop()`.
  """
  if len(argv) > 1 and not argv[1].startswith("--"):
    train_loop(pyconfig.initialize(argv))
  else:
    train_loop(cli_parser.parse_args(argv[1:]))


if __name__ == "__main__":
  # `known_only`: the zero-YAML flags (`--model_name`, ...) are parsed by `cli_parser`, not absl.
  app.run(main, flags_parser=functools.partial(flags.FLAGS, known_only=True))
