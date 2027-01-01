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

"""Unit tests for `TrainingConfig` schemas, validators, and `base.yml` parity."""

import json
import os
import types as pytypes

from absl.testing import absltest
from maxtext.configs import types as config_types
from maxtext.m3.configs.moe_config import kernel_pyconfig_flags, resolve_moe_kernel
from maxtext.m3.configs.training_config import (
    MESH_AXES,
    AOTConfig,
    CheckpointConfig,
    DataPipelineConfig,
    DcnMeshAxes,
    IciMeshAxes,
    MeshAxes,
    MeshConfig,
    MoEConfig,
    OptimizerConfig,
    ProfilingConfig,
    TrainingConfig,
    TransformConfig,
    validate_training_config,
)
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.model_config import ModelConfig
from maxtext.utils import globals as maxtext_globals
from pydantic import ValidationError
import yaml


class _StubDenseConfig(ModelConfig):
  """Minimal dense `ModelConfig` subclass for cross-config divisibility tests."""

  model_type: str = "stub_dense"
  vocab_size: int = 256
  hidden_size: int = 64
  num_hidden_layers: int = 2
  num_attention_heads: int = 4
  num_key_value_heads: int = 2

  def mesh_divisibility_constraints(self) -> dict[str, dict[str, int]]:
    return {"tensor": {"num_attention_heads": self.num_attention_heads, "num_key_value_heads": self.num_key_value_heads}}


class _StubMoeConfig(ModelConfig):
  """Minimal MoE `ModelConfig` subclass for EP divisibility tests."""

  model_type: str = "stub_moe"
  vocab_size: int = 256
  hidden_size: int = 64
  num_hidden_layers: int = 2
  num_experts: int = 8

  def mesh_divisibility_constraints(self) -> dict[str, dict[str, int]]:
    return {"expert": {"num_experts": self.num_experts}}


class _StubRaggedDotMoeConfig(_StubMoeConfig):
  """MoE stub whose family default is unsharded `ragged_dot`."""

  def default_moe_kernel(self):
    return "ragged_dot"

  def num_routed_experts(self) -> int:
    return self.num_experts


class TrainingConfigTest(absltest.TestCase):
  """Tests `TrainingConfig` sub-configs, validation, serialization, and `base.yml` parity."""

  def test_mesh_config_rejects_unknown_axes_and_invalid_sizes(self):
    cfg = MeshConfig(ici={"fsdp": -1, "tensor": 2}, dcn={"data": -1})
    self.assertEqual(
        cfg.ici.model_dump(),
        {"data": 1, "fsdp": -1, "fsdp_transpose": 1, "context": 1, "tensor": 2, "tensor_sequence": 1, "expert": 1},
    )

    # Axes m3 does not shard over are rejected; `stage` is held at 1 until a pipeline transform exists.
    for axis in ("stage", "sequence", "pipeline"):
      with self.assertRaisesRegex(ValidationError, rf"{axis}\s+Extra inputs are not permitted"):
        MeshConfig(ici={axis: 2})
    with self.assertRaisesRegex(ValidationError, "at most one -1"):
      MeshConfig(ici={"data": -1, "fsdp": -1})
    with self.assertRaisesRegex(ValidationError, "positive integer"):
      MeshConfig(ici={"fsdp": 0})
    with self.assertRaisesRegex(ValidationError, "valid integer"):
      MeshConfig(ici={"fsdp": True})

  def test_mesh_matches_m3_sharding_axes_and_layout_flags(self):
    # Must stay in sync with the axes `m3/core/sharding.py` builds and shards over.
    self.assertEqual(tuple(MeshAxes.model_fields), m3_sharding.DEFAULT_SHARDING_AXES)
    self.assertEqual(MESH_AXES, m3_sharding.DEFAULT_SHARDING_AXES)
    self.assertEqual(frozenset(MESH_AXES), ModelConfig.supported_mesh_axes(_StubDenseConfig()))

    cfg = MeshConfig(
        ici={"fsdp": 4, "fsdp_transpose": 2, "context": 2, "tensor_sequence": 2},
        custom_mesh="hybrid_ring_64x4",
        allow_split_physical_axes=True,
        optimize_mesh_for_tpu_v6e=True,
    )
    self.assertEqual((cfg.ici.fsdp_transpose, cfg.ici.context, cfg.ici.tensor_sequence), (2, 2, 2))
    self.assertEqual(cfg.custom_mesh, "hybrid_ring_64x4")
    snake_cfg = MeshConfig(ici={"fsdp": 2, "expert": 8}, custom_mesh="single_tc_snake_y_xz")
    self.assertEqual(snake_cfg.custom_mesh, "single_tc_snake_y_xz")
    self.assertEqual(TrainingConfig(mesh=snake_cfg).mesh.custom_mesh, "single_tc_snake_y_xz")
    with self.assertRaises(ValidationError):
      MeshConfig(custom_mesh="hybrid_ring_16x16")

  def test_families_reject_mesh_axes_they_do_not_support(self):
    class _FourAxisConfig(_StubDenseConfig):

      def supported_mesh_axes(self) -> frozenset[str]:
        return frozenset({"data", "fsdp", "tensor", "expert"})

    train = TrainingConfig(mesh=MeshConfig(ici={"fsdp": -1, "context": 2}))
    validate_training_config(_StubDenseConfig(), train)  # Base default supports every m3 axis.
    with self.assertRaisesRegex(ValueError, r"does not support mesh axes \{'ici.context': 2\}"):
      validate_training_config(_FourAxisConfig(), train)
    # An unsupported `-1` auto-fill axis is active too.
    auto = TrainingConfig(mesh=MeshConfig(ici={"fsdp": 1, "tensor_sequence": -1}))
    with self.assertRaisesRegex(ValueError, "ici.tensor_sequence"):
      validate_training_config(_FourAxisConfig(), auto)
    validate_training_config(_FourAxisConfig(), TrainingConfig())  # Defaults (ici.fsdp=-1, dcn.data=-1) are fine.

  def test_partial_mesh_dicts_keep_base_yml_auto_axes(self):
    cfg = MeshConfig(ici={"tensor": 4}, dcn={"fsdp": 2})
    self.assertEqual(cfg.ici.model_dump()["fsdp"], -1)
    self.assertEqual(cfg.ici.model_dump()["tensor"], 4)
    self.assertEqual(cfg.dcn.model_dump()["data"], -1)
    self.assertEqual(cfg.dcn.model_dump()["fsdp"], 2)
    # Moving the auto axis requires pinning the default one, matching `base.yml`'s single -1 rule.
    with self.assertRaisesRegex(ValidationError, "at most one -1"):
      MeshConfig(ici={"data": -1})
    self.assertEqual(MeshConfig(ici={"data": -1, "fsdp": 1}).ici.data, -1)

  def test_mesh_config_accepts_mesh_axes_instances(self):
    cfg = MeshConfig(ici=MeshAxes(data=-1), dcn=MeshAxes(fsdp=-1))
    self.assertIsInstance(cfg.ici, IciMeshAxes)
    self.assertIsInstance(cfg.dcn, DcnMeshAxes)
    self.assertEqual((cfg.ici.data, cfg.ici.fsdp), (-1, 1))
    self.assertEqual((cfg.dcn.data, cfg.dcn.fsdp), (1, -1))
    equiv = MeshConfig(ici={"data": -1, "fsdp": 1}, dcn={"data": 1, "fsdp": -1})
    self.assertEqual(cfg, equiv)
    self.assertEqual(hash(cfg), hash(equiv))

    # Base `MeshAxes` carries explicit defaults (all 1s), while subclass instances retain their auto axes.
    explicit = MeshConfig(ici=MeshAxes(tensor=4))
    self.assertEqual((explicit.ici.fsdp, explicit.ici.tensor), (1, 4))
    sub = MeshConfig(ici=IciMeshAxes(tensor=4), dcn=DcnMeshAxes(fsdp=2))
    self.assertEqual((sub.ici.fsdp, sub.ici.tensor), (-1, 4))
    self.assertEqual((sub.dcn.data, sub.dcn.fsdp), (-1, 2))

  def test_training_config_is_deeply_frozen_and_hashable(self):
    cfg = TrainingConfig()
    self.assertEqual(hash(cfg), hash(TrainingConfig()))
    with self.assertRaises(ValidationError):
      cfg.mesh.ici.fsdp = 8  # type: ignore[misc]
    with self.assertRaises(ValidationError):
      cfg.aot.compile_topology = "v5p-8"  # type: ignore[misc]
    # Typos inside reused `types.py` leaf configs fail fast instead of being silently ignored.
    with self.assertRaises(ValidationError):
      TrainingConfig(aot={"compile_topologyy": "v5p-8"})

  def test_accepts_base_yml_sentinel_values(self):
    # `None` replaces base.yml's -1 sentinel for step horizons.
    default = TrainingConfig()
    self.assertEqual(default.steps, 150001)
    self.assertIsNone(default.eval_interval)
    self.assertIsNone(default.eval_steps)
    self.assertIsNone(default.optimizer.learning_rate_schedule_steps)
    inherit = TrainingConfig(steps=None, optimizer=OptimizerConfig(learning_rate_schedule_steps=10))
    self.assertIsNone(inherit.steps)
    self.assertEqual(inherit.optimizer.learning_rate_schedule_steps, 10)
    with self.assertRaisesRegex(ValidationError, "cannot both be None"):
      TrainingConfig(steps=None)
    # Only `None` or `> 0` are valid: `0` and the old `-1` sentinel are rejected (the CLI bridge maps -1 -> None).
    for bad in (0, -1):
      for case in (
          lambda v: TrainingConfig(steps=v),
          lambda v: TrainingConfig(eval_interval=v),
          lambda v: TrainingConfig(eval_steps=v),
          lambda v: OptimizerConfig(learning_rate_schedule_steps=v),
      ):
        with self.assertRaisesRegex(ValidationError, "greater than 0"):
          case(bad)
    cfg = TrainingConfig(eval_interval=100, eval_steps=10, optimizer=OptimizerConfig(learning_rate_schedule_steps=5))
    self.assertEqual((cfg.eval_interval, cfg.eval_steps, cfg.optimizer.learning_rate_schedule_steps), (100, 10, 5))
    data = DataPipelineConfig(grain_worker_count=-1, grain_packing_type="concat_then_split")
    self.assertEqual(data.grain_worker_count, -1)
    self.assertEqual(OptimizerConfig().mu_dtype, "")

  def test_optimizer_reuses_adamw_and_supports_wsd(self):
    opt = OptimizerConfig(mu_dtype=config_types.DType.BFLOAT16, adamw_mask=["bias", ".*norm"])
    self.assertIsInstance(opt, config_types.AdamW)
    self.assertEqual(opt.mu_dtype, "bfloat16")
    self.assertEqual(opt.adamw_mask, ("bias", ".*norm"))
    hash(opt)  # tuple `adamw_mask` keeps the frozen config hashable.
    with self.assertRaisesRegex(ValidationError, "mu_dtype"):
      OptimizerConfig(mu_dtype="float64")
    with self.assertRaisesRegex(ValidationError, r"\[0, 1\)"):
      OptimizerConfig(adam_b1=1.0)
    with self.assertRaisesRegex(ValidationError, "adam_eps"):
      OptimizerConfig(adam_eps=0.0)

    wsd = OptimizerConfig(lr_schedule_type="wsd", wsd_decay_steps_fraction=0.2, wsd_decay_style="cosine")
    self.assertEqual(wsd.wsd_decay_style, config_types.WsdDecayStyle.COSINE)
    with self.assertRaisesRegex(ValidationError, "must not exceed 1.0"):
      OptimizerConfig(lr_schedule_type="wsd", warmup_steps_fraction=0.6, wsd_decay_steps_fraction=0.5)

  def test_checkpoint_and_optimizer_validators(self):
    with self.assertRaisesRegex(ValidationError, "At most one"):
      CheckpointConfig(load_full_state_path="gs://a", load_parameters_path="gs://b")
    with self.assertRaisesRegex(ValidationError, "enable_checkpointing=True"):
      CheckpointConfig(enable_checkpointing=False, load_full_state_path="gs://a")
    # Weights-only warm start remains legal with checkpoint saving turned off, matching `types.py`.
    warm_start = CheckpointConfig(enable_checkpointing=False, load_parameters_path="gs://b")
    self.assertEqual(warm_start.load_parameters_path, "gs://b")
    with self.assertRaisesRegex(ValidationError, "safetensors_dynamic"):
      CheckpointConfig(load_full_state_path="gs://a", source_checkpoint_layout="safetensors_dynamic")
    opt = OptimizerConfig(opt_type=config_types.OptimizerType.ADAMW)
    self.assertEqual(opt.opt_type, "adamw")
    for bad_gib in (-0.1, float("nan"), float("inf")):
      with self.assertRaises(ValidationError):
        OptimizerConfig(optimizer_device_resident_gib=bad_gib)
    with self.assertRaisesRegex(ValidationError, "optimizer_memory_host_offload=True"):
      TrainingConfig(optimizer=OptimizerConfig(optimizer_device_resident_gib=2.0))
    offload_cfg = TrainingConfig(
        transforms=TransformConfig(optimizer_memory_host_offload=True),
        optimizer=OptimizerConfig(optimizer_device_resident_gib=2.0),
    )
    self.assertEqual(offload_cfg.optimizer.optimizer_device_resident_gib, 2.0)
    for bad_devices in (-1, 0):
      with self.assertRaisesRegex(ValidationError, "internal_compile_num_devices"):
        AOTConfig(internal_compile=True, internal_compile_num_devices=bad_devices)

  def test_scoped_subconfigs_and_extra_forbid(self):
    self.assertFalse(TrainingConfig().use_tokamax_linear_ce)
    cfg = TrainingConfig(
        base_output_directory="gs://bucket/run",
        steps=10,
        max_target_length=128,
        num_vocab_tiling=4,
        use_tokamax_linear_ce=True,
        transforms=TransformConfig(scan_layers=False),
        optimizer=OptimizerConfig(learning_rate=1e-3),
        checkpoint=CheckpointConfig(enable_checkpointing=False),
        profiling=ProfilingConfig(profiler="xplane"),
    )
    self.assertEqual(cfg.base_output_directory, "gs://bucket/run")
    self.assertEqual(cfg.steps, 10)
    self.assertEqual(cfg.max_target_length, 128)
    self.assertEqual(cfg.num_vocab_tiling, 4)
    self.assertTrue(cfg.use_tokamax_linear_ce)
    self.assertFalse(cfg.transforms.scan_layers)
    self.assertEqual(cfg.optimizer.learning_rate, 1e-3)
    self.assertFalse(cfg.checkpoint.enable_checkpointing)
    self.assertEqual(cfg.profiling.profiler, config_types.ProfilerType.XPLANE)

    # Extra/unknown and un-scoped top-level keys are rejected via `extra='forbid'`.
    with self.assertRaises(ValidationError):
      TrainingConfig(nonexistent_knob=True)
    with self.assertRaises(ValidationError):
      TrainingConfig(scan_layers=False)

  def test_secret_str_redacted_in_json(self):
    cfg = TrainingConfig(data=DataPipelineConfig(hf_access_token="hf_super_secret_token"))
    serialized = cfg.model_dump_json(indent=2)
    self.assertNotIn("hf_super_secret_token", serialized)
    payload = json.loads(serialized)
    self.assertEqual(payload["data"]["hf_access_token"], "**********")

  def test_moe_config_validators(self):
    self.assertEqual(TrainingConfig().moe, MoEConfig())
    self.assertIsNone(MoEConfig().kernel)
    MoEConfig(kernel="gmm_v2", use_ragged_sort=True, dropless_buffer_factor=0.0, capacity_factor=1.25)
    for bad, pattern in (
        ({"kernel": "megablox"}, "kernel"),
        ({"capacity_factor": 0.0}, "greater than 0"),
        ({"capacity_factor": float("nan")}, "finite"),
        ({"capacity_factor": float("inf")}, "finite"),
        ({"capacity_factor": float("-inf")}, "finite"),
        ({"ragged_buffer_factor": -1.0}, "greater than 0"),
        ({"ragged_buffer_factor": float("inf")}, "finite"),
        ({"ragged_buffer_factor": float("-inf")}, "finite"),
        ({"dropless_buffer_factor": -1.0}, "greater than or equal to 0"),
        ({"dropless_buffer_factor": float("inf")}, "finite"),
        ({"dropless_buffer_factor": float("-inf")}, "finite"),
        ({"dropless_buffer_factor": True}, "bool"),
        ({"capacity_factor": 1.0, "dropless_buffer_factor": 2.0}, "capacity_factor"),
        ({"ragged_buffer_factor": 1.0, "dropless_buffer_factor": 2.0}, "ragged_buffer_factor"),
        ({"kernel": "ragged_dot", "use_ragged_sort": True}, "use_ragged_sort"),
        ({"kernel": "dense", "use_ragged_sort": True}, "use_ragged_sort"),
    ):
      with self.subTest(bad=bad), self.assertRaisesRegex(ValidationError, pattern):
        MoEConfig(**bad)

  def test_moe_config_from_pyconfig_follows_legacy_precedence(self):
    # `base.yml`'s values for every field `from_pyconfig` reads.
    base_yml = {name: config_types.MaxTextConfig.model_fields[name].default for name in MoEConfig.PYCONFIG_FIELDS}

    def read(**fields):
      return MoEConfig.from_pyconfig(pytypes.SimpleNamespace(**{**base_yml, **fields}))

    def kernel(**flags):
      return read(**flags).kernel

    base = {"sparse_matmul": True, "megablox": True, "use_tokamax_gmm": False, "use_gmm_v2": False}
    self.assertEqual({k: base_yml[k] for k in base}, base)
    self.assertIsNone(kernel(**base))  # `base.yml`: legacy Megablox, which m3 does not run.
    self.assertEqual(kernel(**{**base, "megablox": False}), "ragged_dot")
    self.assertEqual(kernel(**{**base, "use_tokamax_gmm": True}), "tokamax")
    self.assertEqual(kernel(**{**base, "use_tokamax_gmm": True, "use_gmm_v2": True}), "gmm_v2")
    self.assertEqual(kernel(**{**base, "sparse_matmul": False, "use_tokamax_gmm": True, "use_gmm_v2": True}), "dense")
    for k in ("gmm_v2", "tokamax", "ragged_dot", "dense"):
      flags = kernel_pyconfig_flags(k)
      self.assertEqual(set(flags), set(base))
      self.assertEqual(resolve_moe_kernel(**flags), k)
    with self.assertRaisesRegex(ValueError, "use_gmm_v2=True requires use_tokamax_gmm=True"):
      kernel(**{**base, "use_gmm_v2": True})

    moe = read(capacity_factor=-1.0, ragged_buffer_factor=1.5, moe_dropless_buffer_factor=-1.0)
    self.assertEqual((moe.capacity_factor, moe.ragged_buffer_factor, moe.dropless_buffer_factor), (None, 1.5, None))
    self.assertEqual(read(moe_dropless_buffer_factor=0.0).dropless_buffer_factor, 0.0)
    with self.assertRaisesRegex(ValidationError, "bool"):
      read(moe_dropless_buffer_factor=True)
    for bad_factor in (
        {"capacity_factor": float("-inf")},
        {"capacity_factor": float("inf")},
        {"ragged_buffer_factor": float("-inf")},
        {"ragged_buffer_factor": float("inf")},
        {"moe_dropless_buffer_factor": float("-inf")},
        {"moe_dropless_buffer_factor": float("inf")},
    ):
      with self.subTest(bad_factor=bad_factor), self.assertRaisesRegex(ValidationError, "finite"):
        read(**bad_factor)
    # Every field is read directly: a config missing one fails instead of falling back to a default.
    with self.assertRaises(AttributeError):
      MoEConfig.from_pyconfig(pytypes.SimpleNamespace(**{k: v for k, v in base_yml.items() if k != "megablox"}))

  def test_moe_kernel_validation(self):
    moe = _StubRaggedDotMoeConfig()
    ep2 = MeshConfig(ici={"fsdp": -1, "expert": 2})
    validate_training_config(moe, TrainingConfig())
    validate_training_config(moe, TrainingConfig(mesh=ep2, moe=MoEConfig(kernel="gmm_v2")))
    with self.assertRaisesRegex(ValueError, r"kernel='ragged_dot'.*ici.expert"):
      validate_training_config(moe, TrainingConfig(mesh=ep2))
    with self.assertRaisesRegex(ValueError, r"kernel='ragged_dot'.*ici.tensor"):
      validate_training_config(moe, TrainingConfig(mesh=MeshConfig(ici={"fsdp": -1, "tensor": 2})))
    for axis in ("expert", "tensor", "tensor_sequence"):
      with self.subTest(mesh_axis=axis), self.assertRaisesRegex(ValueError, rf"kernel='ragged_dot'.*mesh\.{axis}"):
        validate_training_config(moe, TrainingConfig(), mesh_shape={axis: 2})
    validate_training_config(moe, TrainingConfig(moe=MoEConfig(kernel="gmm_v2")), mesh_shape={"expert": 2})
    with self.assertRaisesRegex(ValueError, "use_ragged_sort"):
      validate_training_config(moe, TrainingConfig(moe=MoEConfig(use_ragged_sort=True)))
    validate_training_config(moe, TrainingConfig(moe=MoEConfig(kernel="tokamax", use_ragged_sort=True)))
    # Dense families reject non-default MoE settings; families with their own `shard_map` accept sharded `ragged_dot`.
    validate_training_config(_StubDenseConfig(), TrainingConfig(mesh=ep2))
    for bad_moe in (
        MoEConfig(kernel="gmm_v2"),
        MoEConfig(use_ragged_sort=True),
        MoEConfig(capacity_factor=1.5),
    ):
      with self.subTest(bad_moe=bad_moe), self.assertRaisesRegex(ValueError, "Dense model"):
        validate_training_config(_StubDenseConfig(), TrainingConfig(moe=bad_moe))

    class _ShardedRaggedDot(_StubRaggedDotMoeConfig):

      def supports_sharded_ragged_dot(self) -> bool:
        return True

    validate_training_config(_ShardedRaggedDot(), TrainingConfig(mesh=ep2))
    validate_training_config(_ShardedRaggedDot(), TrainingConfig(), mesh_shape={"expert": 2})

    class _MissingDefaultKernelMoe(_StubMoeConfig):

      def num_routed_experts(self) -> int:
        return self.num_experts

    with self.assertRaisesRegex(ValueError, "default_moe_kernel"):
      validate_training_config(_MissingDefaultKernelMoe(), TrainingConfig())
    validate_training_config(_MissingDefaultKernelMoe(), TrainingConfig(moe=MoEConfig(kernel="gmm_v2")))

  def test_cross_config_validation(self):
    dense = _StubDenseConfig()
    valid_train = TrainingConfig(per_device_batch_size=1.0, max_target_length=16, num_vocab_tiling=4)
    validate_training_config(dense, valid_train, mesh_shape={"data": 1, "fsdp": 2, "tensor": 2, "expert": 1})

    frac_train = TrainingConfig(per_device_batch_size=0.5, max_target_length=16, num_vocab_tiling=4)
    validate_training_config(dense, frac_train)

    bad_tiling = TrainingConfig(per_device_batch_size=1.0, max_target_length=10, num_vocab_tiling=4)
    with self.assertRaisesRegex(ValueError, "num_vocab_tiling"):
      validate_training_config(dense, bad_tiling)

    with self.assertRaisesRegex(ValueError, "num_key_value_heads"):
      validate_training_config(dense, valid_train, mesh_shape={"tensor": 4})

    moe = _StubMoeConfig()
    with self.assertRaisesRegex(ValueError, "num_experts"):
      validate_training_config(moe, valid_train, mesh_shape={"expert": 3})

    class _NoPackOrRburConfig(_StubDenseConfig):

      def supports_packing(self) -> bool:
        return False

      def supports_routed_bias_update(self) -> bool:
        return False

    with self.assertRaisesRegex(ValueError, "sequence packing"):
      validate_training_config(_NoPackOrRburConfig(), TrainingConfig(data={"packing": True}))
    with self.assertRaisesRegex(ValueError, "routed_bias_update_rate"):
      validate_training_config(
          _NoPackOrRburConfig(), TrainingConfig(data={"packing": False}, routed_bias_update_rate=0.01)
      )
    validate_training_config(_NoPackOrRburConfig(), TrainingConfig(data={"packing": False}))

  def test_defaults_match_base_yml(self):
    with open(os.path.join(maxtext_globals.MAXTEXT_CONFIGS_DIR, "base.yml"), encoding="utf-8") as f:
      base = yaml.safe_load(f)

    # Fields where TrainingConfig uses None for base.yml's -1 ("unset"); compared as -1 below.
    none_for_minus_one = {
        "steps",
        "eval_interval",
        "eval_steps",
        "learning_rate_schedule_steps",
        "capacity_factor",
        "ragged_buffer_factor",
    }
    # m3-only fields with no `base.yml` counterpart; any other unmatched field fails the test.
    expected_missing = {
        "aux_loss_weight",
        "bwd_wgrad_overlap",  # `moe_bwd_wgrad_overlap` in `base.yml`.
        "dropless_buffer_factor",  # `moe_dropless_buffer_factor` in `base.yml`.
        "enable_pathways_persistence",
        "ep_allgather_tc",  # `moe_ep_allgather_tc` in `base.yml`.
        "ep_combine_mode",  # `moe_ep_combine_mode` in `base.yml`.
        "fp8",  # `moe_fp8` in `base.yml`.
        "kernel",  # The four `base.yml` kernel booleans.
        "named_scopes",
        "pad_id",
        "remat_save_names",
        "row_scale_placement",  # `moe_row_scale_placement` in `base.yml`.
        "skip_step_on_nan",
        "tc_ragged_3d_gmm",  # `moe_tc_ragged_3d_gmm` in `base.yml`.
        "tc_ragged_flatten_block_size",  # `moe_tc_ragged_flatten_block_size` in `base.yml`.
    }
    missing = set()
    tc = TrainingConfig()
    sections = [
        tc,
        tc.mesh,
        tc.transforms,
        tc.optimizer,
        tc.checkpoint,
        tc.metrics,
        tc.data,
        tc.aot,
        tc.orbax_storage,
        tc.profiling,
        tc.moe,
    ]
    for obj in sections:
      for name in type(obj).model_fields:
        val = getattr(obj, name)
        if hasattr(type(val), "model_fields"):
          continue
        if name not in base:
          missing.add(name)
          continue
        actual = getattr(val, "value", val)
        expected = base[name]
        if isinstance(actual, tuple) and isinstance(expected, list):
          actual = list(actual)
        # Match resolved semantics for YAML `"None"` / empty `""` optional sentinels.
        if actual is None and expected in ("None", ""):
          continue
        if actual is None and name in none_for_minus_one:
          actual = -1
        self.assertEqual(actual, expected, f"Default mismatch for {name!r}")

    self.assertEqual(missing, expected_missing)
    # `param_scan_axis` describes a family's checkpoint layout, so its default lives on `ModelConfig`.
    self.assertEqual(_StubDenseConfig().param_scan_axis, base["param_scan_axis"])
    for axis, size in tc.mesh.ici.model_dump().items():
      self.assertEqual(size, base[f"ici_{axis}_parallelism"], axis)
    for axis, size in tc.mesh.dcn.model_dump().items():
      self.assertEqual(size, base[f"dcn_{axis}_parallelism"], axis)


if __name__ == "__main__":
  absltest.main()
