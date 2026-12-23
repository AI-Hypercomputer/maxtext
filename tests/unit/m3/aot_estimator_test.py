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

"""Unit tests for abstract sharding verifier and virtual-TPU AOT HBM estimator."""

import gc
import math
import os
import tracemalloc
from types import SimpleNamespace
from unittest import mock
from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np

from maxtext.configs import pyconfig
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.train import aot_estimator
from maxtext.m3.train import loop
from tests.utils.sharding_golden import verify_sharding_golden
from tests.utils.test_helpers import get_test_config_path

_BASE_KW = {
    "enable_single_controller": True,
    "override_model_config": True,
    "per_device_batch_size": 1.0,
    "max_target_length": 64,
    "remat_policy": "none",
    "scan_layers": False,
    "enable_checkpointing": False,
    "skip_jax_distributed_system": True,
}


def _cpu_mesh(*, fsdp: int = 2, context: int = 1, tensor: int = 2, expert: int = 1) -> Mesh:
  devs = np.array(jax.devices()[: fsdp * context * tensor * expert]).reshape((1, 1, fsdp, 1, context, tensor, 1, expert))
  return Mesh(devs, m3_sharding.MESH_AXIS_NAMES)


def _concrete_state_bytes(cfg, mesh: Mesh) -> tuple[int, int]:
  """Computes concrete per-device and host shard bytes for (model, opt)."""
  with jax.set_mesh(mesh):
    model, opt = loop.setup_model(cfg, mesh)
  dev, host = 0, 0
  for leaf in jax.tree.leaves((nnx.state(model), nnx.state(opt))):
    if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
      sh = getattr(leaf, "sharding", None)
      nbytes = math.prod(sh.shard_shape(leaf.shape) if sh is not None else leaf.shape) * leaf.dtype.itemsize
      if getattr(sh, "memory_kind", None) in ("pinned_host", "unpinned_host"):
        host += nbytes
      else:
        dev += nbytes
  return dev, host


def _init_config(model_name: str, **overrides):
  return pyconfig.initialize(
      ["train.py", get_test_config_path("base.yml")], model_name=model_name, **(_BASE_KW | overrides)
  )


def _virt(m: str, topo: str, fsdp: int, tp: int, ep: int = 1, **kw):
  extra = {"compile_topology": topo} if topo else {}
  return _init_config(m, ici_fsdp_parallelism=fsdp, ici_tensor_parallelism=tp, ici_expert_parallelism=ep, **extra, **kw)


def _big_cpu_arr_ids() -> set[int]:
  return {id(a) for a in jax.live_arrays("cpu") if np.issubdtype(a.dtype, np.floating) and a.nbytes >= 1024 * 1024}


class AOTEstimatorUnitTest(absltest.TestCase):
  """Tests abstract sharding, AbstractMesh/explicit setup, virtual-TPU AOT HBM, and validation controls."""

  def test_trace_abstract_sharding_and_capabilities(self):
    if len(jax.devices()) < 4:
      self.skipTest("Requires at least 4 host CPU devices.")
    st = aot_estimator.CapabilityStatus
    rep = aot_estimator.trace_abstract_sharding(
        _init_config("qwen3-0.6b", base_num_decoder_layers=2), mesh=_cpu_mesh(), include_optimizer=False
    )
    fsdp_ax, tensor_ax = ("fsdp", "fsdp_transpose", "context", "expert"), ("tensor", "tensor_sequence")
    self.assertEqual(rep.param_specs["token_embedder.embedding"], P(tensor_ax, fsdp_ax))
    self.assertEqual(rep.param_specs["decoder.layers.layers.0.self_attention.query.kernel"], P(fsdp_ax, tensor_ax, None))
    self.assertEqual(rep.param_specs["decoder.layers.layers.0.mlp.wo.kernel"], P(tensor_ax, fsdp_ax))
    self.assertEqual(
        rep.model_capabilities, {"expert_parallelism": st.NOT_APPLICABLE, "sequence_parallel_capable": st.SUPPORTED}
    )
    self.assertEqual(rep.active_features["sequence_parallel"], st.NOT_APPLICABLE)
    cp_cfg = _init_config(
        "qwen3-0.6b",
        base_num_decoder_layers=1,
        ici_fsdp_parallelism=2,
        ici_context_parallelism=2,
        context_parallel_load_balance=False,
    )
    rep_cp = aot_estimator.trace_abstract_sharding(
        cp_cfg, mesh=_cpu_mesh(fsdp=2, context=2, tensor=1), include_optimizer=False
    )
    self.assertEqual(
        (rep_cp.active_features["context_parallelism"], rep_cp.active_features["sequence_parallel"]),
        (st.SUPPORTED, st.SUPPORTED),
    )
    rep_moe = aot_estimator.trace_abstract_sharding(
        _init_config("granite-3.0-1b-a400m", base_num_decoder_layers=1),
        mesh=_cpu_mesh(fsdp=2, tensor=1, expert=2),
        include_optimizer=False,
    )
    self.assertEqual(rep_moe.model_capabilities["expert_parallelism"], st.SUPPORTED)
    q30_cfg = _init_config(
        "qwen3-30b-a3b",
        base_num_decoder_layers=1,
        base_emb_dim=32,
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=64,
        megablox=False,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        ici_fsdp_parallelism=2,
        ici_tensor_parallelism=1,
        ici_expert_parallelism=2,
    )
    rep_q30 = aot_estimator.trace_abstract_sharding(
        q30_cfg, mesh=_cpu_mesh(fsdp=2, tensor=1, expert=2), include_optimizer=False
    )
    self.assertIn("expert", rep_q30.param_specs["decoder.layers.layers.0.moe_block.wi_0"])
    self.assertEqual(rep_q30.model_capabilities["expert_parallelism"], st.SUPPORTED)
    self.assertEqual(
        aot_estimator.detect_model_capabilities({"layer.w": P("expert_embed", None)})["expert_parallelism"],
        st.NOT_APPLICABLE,
    )
    dmc, tr = aot_estimator.detect_model_capabilities, aot_estimator.trace_abstract_sharding
    self.assertEqual(dmc({"conv.k": P(("fsdp", "expert"))})["expert_parallelism"], st.NOT_APPLICABLE)
    self.assertEqual(dmc({"moe_block.wi": P(("fsdp", "expert"))})["expert_parallelism"], st.SUPPORTED)
    self.assertEqual(dmc({"experts.wi": P(("fsdp", "expert"), "context")})["expert_parallelism"], st.SUPPORTED)
    self.assertEqual(dmc({"moe.gate": P(("fsdp", "context", "expert"))})["expert_parallelism"], st.NOT_APPLICABLE)
    q_cp1 = _init_config("qwen3-0.6b", base_num_decoder_layers=1, context_parallel_load_balance=False)
    cp_tsp_kw = {"base_num_decoder_layers": 1, "ici_context_parallelism": 2, "ici_tensor_sequence_parallelism": 2}
    cp_tsp_cfg = _init_config("qwen3-0.6b", context_parallel_load_balance=False, **cp_tsp_kw)
    abs_m, ax8, ax4 = jax.sharding.AbstractMesh, m3_sharding.MESH_AXIS_NAMES, ("data", "fsdp", "tensor", "expert")
    for cfg_i, m_i, exp in (
        (q_cp1, abs_m((1, 1, 2, 1, 2, 1, 1, 1), ax8), (st.SUPPORTED, st.NOT_APPLICABLE)),
        (q_cp1, abs_m((1, 1, 2, 1, 1, 1, 2, 1), ax8), (st.NOT_APPLICABLE, st.SUPPORTED)),
        (cp_cfg, _cpu_mesh(), (st.NOT_APPLICABLE, st.NOT_APPLICABLE)),
        (cp_tsp_cfg, abs_m((1, 2, 2, 1), ax4), (st.NOT_APPLICABLE, st.NOT_APPLICABLE)),
    ):
      af = tr(cfg_i, mesh=m_i, include_optimizer=False).active_features
      self.assertEqual((af["context_parallelism"], af["tensor_sequence_parallelism"]), exp)

  def test_maxtext_muon_and_abstract_mesh_explicit_mode(self):
    if len(jax.devices()) < 4:
      self.skipTest("Requires at least 4 host CPU devices.")
    mesh = _cpu_mesh()
    muon_cfg = _init_config("qwen3-0.6b", base_num_decoder_layers=1, opt_type="muon", muon_type="maxtext_muon")
    exp_muon = _concrete_state_bytes(muon_cfg, mesh)
    with jax.set_mesh(mesh):
      rep = aot_estimator.trace_abstract_sharding(muon_cfg, mesh=mesh, include_optimizer=True)
    self.assertEqual((rep.device_arg_bytes, rep.host_arg_bytes), exp_muon)
    for shard_mode, axis_types in (("auto", (AxisType.Auto,) * 8), ("explicit", (AxisType.Explicit,) * 8)):
      abs_mesh = jax.sharding.AbstractMesh((1, 1, 2, 1, 1, 2, 1, 1), m3_sharding.MESH_AXIS_NAMES, axis_types=axis_types)
      rep_abs = aot_estimator.trace_abstract_sharding(
          _init_config(
              "qwen3-0.6b", base_num_decoder_layers=1, opt_type="muon", muon_type="maxtext_muon", shard_mode=shard_mode
          ),
          mesh=abs_mesh,
          include_optimizer=True,
      )
      self.assertEqual((rep_abs.device_arg_bytes, rep_abs.host_arg_bytes), exp_muon)
      self.assertEqual(rep_abs.param_shardings["token_embedder.embedding"].mesh.axis_types, axis_types)
    off_cfg = _init_config("qwen3-0.6b", base_num_decoder_layers=1, opt_type="adamw", optimizer_memory_host_offload=True)
    exp_off = _concrete_state_bytes(off_cfg, mesh)
    self.assertGreater(exp_off[1], 0)
    with jax.set_mesh(mesh):
      rep_off = aot_estimator.trace_abstract_sharding(off_cfg, mesh=mesh, include_optimizer=True)
    self.assertEqual((rep_off.device_arg_bytes, rep_off.host_arg_bytes), exp_off)
    host_box = nnx.Dict(
        w=nnx.Param(
            jax.ShapeDtypeStruct((4, 4), jnp.float32, sharding=NamedSharding(abs_mesh, P(), memory_kind="pinned_host"))
        )
    )
    getattr(aot_estimator, "_bind_abstract_shardings")(host_box, mesh)
    self.assertEqual(host_box.w.get_raw_value().sharding.memory_kind, "pinned_host")
    abs_default = jax.sharding.AbstractMesh((1, 1, 2, 1, 1, 2, 1, 1), m3_sharding.MESH_AXIS_NAMES)
    rep_def = aot_estimator.trace_abstract_sharding(
        _init_config("qwen3-0.6b", base_num_decoder_layers=1, shard_mode="auto"),
        mesh=abs_default,
        include_optimizer=False,
    )
    self.assertEqual(rep_def.param_shardings["token_embedder.embedding"].mesh.axis_types, (AxisType.Auto,) * 8)
    c_devs = np.array(jax.devices()[:4]).reshape((1, 1, 1, 1, 1, 4, 1, 1))
    caller_m = Mesh(c_devs, m3_sharding.MESH_AXIS_NAMES, axis_types=(AxisType.Explicit,) * 8)
    cfg_iso, orig_s = _init_config("qwen3-0.6b", base_num_decoder_layers=1), aot_estimator.m3_setup.setup_model_only
    with mock.patch.object(aot_estimator.m3_setup, "setup_model_only", wraps=orig_s) as sp:
      aot_estimator.trace_abstract_sharding(cfg_iso, mesh=mesh, include_optimizer=False)
      with jax.set_mesh(caller_m):
        aot_estimator.trace_abstract_sharding(cfg_iso, mesh=mesh, include_optimizer=False)
    s0, s1 = (c.kwargs["quant_inputs"][0].sharding for c in sp.call_args_list)
    self.assertEqual(s0, s1)
    self.assertIn("fsdp", s1.spec[0])

  def test_negative_controls_moe_and_mesh_validation(self):
    if len(jax.devices()) < 4:
      self.skipTest("Requires at least 4 host CPU devices.")
    mesh = _cpu_mesh()
    bad_moe = _init_config("qwen3-0.6b", num_experts=4, base_mlp_dim=64, base_moe_mlp_dim=64, use_tokamax_gmm=True)
    with self.assertRaisesRegex(ValueError, "MoEExecutor"):
      aot_estimator.trace_abstract_sharding(bad_moe, mesh=mesh, include_optimizer=False)
    bad_ep = _init_config(
        "deepseek3-tiny",
        ici_fsdp_parallelism=1,
        ici_tensor_parallelism=1,
        ici_expert_parallelism=1,
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=False,
    )
    with (
        mock.patch.object(aot_estimator, "_trace_abstract_model_and_optimizer", side_effect=AssertionError("early exit")),
        self.assertRaisesRegex(ValueError, "sparse_matmul=True"),
    ):
      aot_estimator.trace_abstract_sharding(bad_ep, mesh=_cpu_mesh(fsdp=2, tensor=1, expert=2), include_optimizer=False)
    with self.assertRaisesRegex(ValueError, "requires a TPU mesh/device"):
      aot_estimator.trace_abstract_sharding(
          _init_config("qwen3-0.6b", base_num_decoder_layers=1, max_target_length=128, attention="splash"),
          mesh=mesh,
          include_optimizer=False,
      )

  def test_topology_capacity_collectives_and_virtual_probes(self):
    cap_fn, devs_fn = aot_estimator.get_topology_hbm_capacity_bytes, aot_estimator.get_virtual_topology_devices
    for topo in ("tpu7x-8", "TPU7X-128"):
      self.assertEqual(cap_fn(topo), 101_724_450_816)
    for topo, g in (("v5p-8", 95), ("v6e-8", 32), ("v5e-16", 16), ("v4-8", 32), ("cpu", 95)):
      self.assertEqual(cap_fn(topo), g * (1024**3))
    for bad in ("unknown-999", "", "   ", "tpu7x:2x2x1"):
      with self.assertRaisesRegex(ValueError, "Unsupported topology"):
        cap_fn(bad)
      if bad != "unknown-999":
        with self.assertRaises(ValueError):
          devs_fn(bad)
    with self.assertRaisesRegex(ValueError, "num_slices must be >= 1"):
      devs_fn("tpu7x-8", num_slices=0)
    with self.assertRaisesRegex(ValueError, "topology or config.compile_topology"):
      aot_estimator.get_virtual_topology_mesh(_init_config("qwen3-0.6b", base_num_decoder_layers=1), topology="")
    self.assertFalse(hasattr(aot_estimator.has_libtpu_topology_support, "cache_info"))
    po, top, util = mock.patch.object, aot_estimator.topologies, aot_estimator.importlib.util
    no_pjrt = po(top, "get_topology_desc", side_effect=AssertionError("no PJRT init"))
    with mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}, clear=False), no_pjrt:
      self.assertFalse(aot_estimator.has_libtpu_topology_support())
    with mock.patch.dict(os.environ, {"JAX_PLATFORMS": "cpu"}, clear=False):
      with po(util, "find_spec", return_value=object()), no_pjrt:
        self.assertTrue(aot_estimator.has_libtpu_topology_support())
      for pkw, exp_ok in (({"return_value": SimpleNamespace(devices=[1])}, True), ({"side_effect": RuntimeError}, False)):
        with po(util, "find_spec", return_value=None), po(top, "get_topology_desc", **pkw):
          self.assertEqual(aot_estimator.has_libtpu_topology_support(), exp_ok)
    hlo = (
        "HloModule m\nENTRY e {\n  ROOT %a = bf16[8] all-gather(%p0)\n"
        "  %b = (bf16[4], bf16[8]) all-gather-start(\n    %p1)\n  %c = bf16[8] all-gather-done(%b)\n"
        "  %d = bf16[4] reduce-scatter(%p2)\n  %e = (f32[]) all-reduce(%p3)\n"
        "  %a2a = bf16[8] all-to-all(%p4)\n  %f = bf16[8] ragged-all-to-all(%p4)\n"
        '  %g = bf16[8] custom-call(%p4), custom_call_target="tpu_ragged_all_to_all"\n'
        '  %u = bf16[8] custom-call(%p4), custom_call_target="other", metadata={op_name="ragged_all_to_all"}\n'
        "  %p = bf16[8] collective-permute-start(%p0)\n}"
    )
    c_hlo = aot_estimator.count_hlo_collectives
    self.assertEqual(c_hlo(hlo), dict(zip(aot_estimator.COLLECTIVE_KINDS, (2, 1, 1, 1, 2, 1))))

  def test_cpu_mesh_offload_and_live_tpu_hbm_gates(self):
    if len(jax.devices()) < 4:
      self.skipTest("Requires at least 4 host CPU devices.")
    mesh, st, est_fn = _cpu_mesh(fsdp=2, tensor=2), aot_estimator.CapabilityStatus, aot_estimator.compile_aot_hbm_estimate
    cfg_base = _init_config("qwen3-0.6b", base_num_decoder_layers=2, optimizer_memory_host_offload=False)
    eb = est_fn(cfg_base, mesh=mesh)
    self.assertEqual(eb.resident_peak_bytes, eb.argument_bytes + eb.output_bytes - eb.alias_bytes + eb.temp_bytes)
    cap_o = eb.capabilities["optimizer_offload"]
    self.assertEqual((eb.fits_in_hbm, eb.host_arg_bytes, cap_o), (True, 0, st.NOT_APPLICABLE))
    self.assertTrue(eb.collective_counts["all-gather"] > 0 and eb.collective_counts["all-reduce"] > 0)
    off_kw = {"base_num_decoder_layers": 2, "optimizer_memory_host_offload": True, "parameter_memory_host_offload": True}
    cfg_off = _init_config("qwen3-0.6b", **off_kw)
    eo = est_fn(cfg_off, mesh=mesh, hbm_capacity_bytes=eb.resident_peak_bytes - 1024)
    self.assertTrue(eo.host_arg_bytes > 0 and eo.device_arg_bytes < eb.device_arg_bytes and eo.fits_in_hbm)
    self.assertLess(eo.resident_peak_bytes, eb.resident_peak_bytes)
    self.assertLess(est_fn(cfg_base, mesh=mesh, include_optimizer=False).argument_bytes, eb.argument_bytes)
    self.assertFalse(est_fn(cfg_base, mesh=mesh, hbm_capacity_bytes=1024, include_optimizer=False).fits_in_hbm)
    pat = "(?:^|/)ple_embedding/ngram_embedding/embedding$"
    sk = {"selective_host_offload": True, "gradient_clipping_threshold": 1.0, "host_offload_param_patterns": [pat]}
    es = est_fn(_init_config("qwen3.8-flash-next-mini", **sk), mesh=mesh)
    self.assertTrue(es.fits_in_hbm and es.host_arg_bytes > 0 and es.resident_peak_bytes > 0)
    with jax.set_mesh(mesh):
      cfg_m = _init_config("qwen3-0.6b", base_num_decoder_layers=1, opt_type="muon", muon_type="maxtext_muon")
      self.assertGreater(est_fn(cfg_m, mesh=mesh).resident_peak_bytes, 0)
    res_cap, po = getattr(aot_estimator, "_resolve_hbm_capacity_bytes"), mock.patch.object

    def _tpu_m(dk, sd=None):
      ms = (lambda: sd) if sd else mock.Mock(side_effect=NotImplementedError)
      dev = SimpleNamespace(platform="tpu", device_kind=dk, memory_stats=ms)
      return SimpleNamespace(devices=np.array([dev]), shape={})

    self.assertEqual(res_cap(_tpu_m("TPU7x", {"bytes_limit": 88_000_000_000}), "tpu", None), (88_000_000_000, "tpu7x"))
    self.assertEqual(res_cap(_tpu_m("TPU v6 lite"), "tpu", None), (32 * (1024**3), "v6e"))
    m_keys = ("argument", "output", "alias", "temp", "host_argument", "host_output", "host_temp")
    fmem = SimpleNamespace(**{f"{k}_size_in_bytes": v for k, v in zip(m_keys, (1024, 1024, 0, 1024, 4096, 0, 0))})
    fmem.peak_memory_in_bytes = 101_724_450_817
    fcmp = SimpleNamespace(memory_analysis=lambda: fmem, as_text=lambda: "")
    with (
        po(aot_estimator, "_mesh_platform", return_value="tpu"),
        po(aot_estimator.jax, "default_backend", return_value="tpu"),
        po(aot_estimator.m3_setup.train_step, "lower", return_value=SimpleNamespace(compile=lambda **_: fcmp)),
    ):
      est_tpu = est_fn(cfg_off, mesh=mesh, topology="tpu7x-8")
    self.assertEqual((est_tpu.hbm_capacity_bytes, est_tpu.fits_in_hbm), (101_724_450_816, False))

  def test_virtual_tpu7x_single_and_128_tracemalloc(self):
    if not aot_estimator.has_libtpu_topology_support():
      self.skipTest("Requires libtpu virtual topology support.")
    self.assertLen(aot_estimator.get_virtual_topology_devices("TPU7X-8"), 8)
    gc.collect()
    base_ids, est_fn = _big_cpu_arr_ids(), aot_estimator.compile_aot_hbm_estimate
    okw = {"base_num_decoder_layers": 1, "optimizer_memory_host_offload": True}
    e8 = est_fn(_virt("qwen3-0.6b", "tpu7x-8", 4, 2, **okw))
    g8 = (e8.topology, e8.num_slices, e8.hbm_capacity_bytes, e8.fits_in_hbm)
    self.assertEqual(g8, ("tpu7x-8", 1, 101_724_450_816, True))
    was_t = tracemalloc.is_tracing()
    (tracemalloc.reset_peak if was_t else tracemalloc.start)()
    base_py = tracemalloc.get_traced_memory()[0]
    try:
      e128 = est_fn(_virt("qwen3-0.6b", "tpu7x-128", 64, 2, **okw))
      peak_py = tracemalloc.get_traced_memory()[1] - base_py
    finally:
      if not was_t:
        tracemalloc.stop()
    self.assertTrue(e128.fits_in_hbm and e128.device_arg_bytes * 8 < e8.device_arg_bytes)
    self.assertLess(e128.host_arg_bytes * 8, e8.host_arg_bytes)
    self.assertLess(peak_py, ((e128.device_arg_bytes + e128.host_arg_bytes) * 128) // 4)
    gc.collect()
    self.assertEqual(_big_cpu_arr_ids() - base_ids, set())

  def test_virtual_tpu_v6e_multislice_and_splash(self):
    if not aot_estimator.has_libtpu_topology_support():
      self.skipTest("Requires libtpu virtual topology support.")
    est_fn = aot_estimator.compile_aot_hbm_estimate
    v_kw = {"compile_topology_num_slices": 2, "base_num_decoder_layers": 1, "dcn_data_parallelism": 2}
    ev = est_fn(_virt("granite-3.0-1b-a400m", "v6e-8", 2, 2, 2, **v_kw))
    gv = (ev.hbm_capacity_bytes, ev.num_slices, ev.mesh_shape["data"], ev.fits_in_hbm)
    self.assertEqual(gv, (32 * (1024**3), 2, 2, True))
    v_m = aot_estimator.get_virtual_topology_mesh(_virt("qwen3-0.6b", "", 4, 2), topology="tpu7x-8")
    self.assertLen(v_m.devices.flat, 8)
    sp_kw = {"hardware": "cpu", "base_num_decoder_layers": 1, "max_target_length": 128, "attention": "splash"}
    cfg_sp = _virt("qwen3-0.6b", "", -1, 2, **sp_kw)
    self.assertTrue(est_fn(cfg_sp, topology="tpu7x-8", include_optimizer=False).fits_in_hbm)

  def test_virtual_tpu_qwen3_8_collectives(self):
    if not aot_estimator.has_libtpu_topology_support():
      self.skipTest("Requires libtpu virtual topology support.")
    fn = aot_estimator.compile_aot_hbm_estimate
    est_q38 = fn(_virt("qwen3.8-flash-next-mini", "tpu7x-8", 2, 2, 2, scan_layers=True), include_optimizer=False)
    for kind in aot_estimator.COLLECTIVE_KINDS:
      self.assertGreater(est_q38.collective_counts[kind], 0, f"Missing collective {kind}")

  def test_sharding_goldens_granite_qwen_and_negative_controls(self):
    if len(jax.devices()) < 4:
      self.skipTest("Requires at least 4 host CPU devices.")
    st = aot_estimator.CapabilityStatus
    fsdp_ax, tensor_ax = ("fsdp", "fsdp_transpose", "context", "expert"), ("tensor", "tensor_sequence")
    rep_q = aot_estimator.trace_abstract_sharding(
        _init_config("qwen3-0.6b", base_num_decoder_layers=2), mesh=_cpu_mesh(), include_optimizer=False
    )
    verify_sharding_golden(
        rep_q,
        {
            "token_embedder.embedding": P(tensor_ax, fsdp_ax),
            "decoder.decoder_norm.scale": P(None),
            "decoder.layers.layers.0.self_attention.query.kernel": P(fsdp_ax, tensor_ax, None),
            "decoder.layers.layers.0.mlp.wi_0.kernel": P(fsdp_ax, tensor_ax),
            "decoder.layers.layers.0.mlp.wo.kernel": P(tensor_ax, fsdp_ax),
            "expert_parallelism": st.NOT_APPLICABLE,
        },
        check_divisibility=True,
        check_unsharded_2d_weights=True,
    )
    with self.assertRaisesRegex(AssertionError, "fully replicated"):
      verify_sharding_golden(
          {"bad.weight": P(None, None)},
          {},
          mesh=_cpu_mesh(),
          param_shapes={"bad.weight": (8, 8)},
          check_unsharded_2d_weights=True,
      )
    with self.assertRaisesRegex(ValueError, "param_shapes"):
      verify_sharding_golden({"bad.weight": P(None, None)}, {}, mesh=_cpu_mesh(), check_unsharded_2d_weights=True)
    with self.assertRaisesRegex(AssertionError, "token_embedder.embedding"):
      verify_sharding_golden(rep_q, {"token_embedder.embedding": P()})
    with self.assertRaisesRegex(AssertionError, "not divisible by"):
      verify_sharding_golden(
          rep_q,
          {"token_embedder.embedding": P(tensor_ax, fsdp_ax)},
          mesh=_cpu_mesh(),
          param_shapes={"token_embedder.embedding": (3, 3)},
      )

    mesh_ep, fsdp_exp = _cpu_mesh(fsdp=2, tensor=1, expert=2), ("fsdp", "expert")
    rep_gm = aot_estimator.trace_abstract_sharding(
        _init_config("granite-3.0-1b-a400m", base_num_decoder_layers=2), mesh=mesh_ep, include_optimizer=False
    )
    verify_sharding_golden(
        rep_gm,
        {
            "embed_tokens.embedding": P(None, fsdp_exp),
            "layers.self_attn.q_proj.kernel": P(None, fsdp_exp, "tensor"),
            "layers.block_sparse_moe.router.weight": P(None, fsdp_exp, None),
            "layers.block_sparse_moe.experts.gate_up_proj": P(None, fsdp_exp, None, None, "tensor"),
            "layers.block_sparse_moe.experts.down_proj": P(None, fsdp_exp, "tensor", None),
            "expert_parallelism": st.SUPPORTED,
        },
        check_divisibility=True,
        check_unsharded_2d_weights=True,
        unsharded_allowlist=("layernorm", "norm"),
    )

    rep_q38 = aot_estimator.trace_abstract_sharding(
        _init_config("qwen3.8-flash-next-mini"), mesh=mesh_ep, include_optimizer=False
    )
    ep_fsdp, ep_t = ("fsdp", "fsdp_transpose", "context"), ("tensor", "tensor_sequence")
    self.assertEqual(
        verify_sharding_golden(
            rep_q38,
            {
                "decoder.first_cycle.gdn_0.mlp.experts.gate_up_proj": P("expert", ep_fsdp, None, ep_t),
                "decoder.first_cycle.gdn_0.mlp.experts.down_proj": P("expert", ep_t, ep_fsdp),
                "decoder.first_cycle.qsa_3.mlp.experts.gate_up_proj": P("expert", ep_fsdp, None, ep_t),
                "mtp.layers_0.mlp.experts.gate_up_proj": P("expert", ep_fsdp, None, ep_t),
                "expert_parallelism": st.SUPPORTED,
            },
            check_divisibility=True,
        )["expert_parallelism"],
        st.SUPPORTED,
    )
    moe_map = {"decoder.first_cycle.gdn_0.mlp.experts.gate_up_proj": P("expert", "fsdp", None, "tensor")}
    with self.assertRaisesRegex(AssertionError, "expected NOT_APPLICABLE, got SUPPORTED"):
      verify_sharding_golden(moe_map, {"expert_parallelism": st.NOT_APPLICABLE}, mesh=mesh_ep)
    for bad_key, pat in (("expert_paralellism", "Unknown capability key"), ("remat", "Active-feature capability")):
      with self.assertRaisesRegex(AssertionError, pat):
        verify_sharding_golden(moe_map, {bad_key: st.NOT_APPLICABLE}, mesh=mesh_ep)


if __name__ == "__main__":
  absltest.main()
