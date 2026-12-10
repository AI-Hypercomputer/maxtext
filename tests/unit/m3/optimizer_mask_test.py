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

"""Unit tests for AdamW weight-decay mask and Muon dimension numbers across m3 transforms (`M4E-12`)."""

from types import SimpleNamespace
from typing import Any
from absl.testing import absltest, parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.m3.configs import glm5_3_flash_config
from maxtext.m3.core.sharding import mesh_from_config
from maxtext.m3.infra import offload as m3_offload
from maxtext.m3.infra import remat as m3_remat
from maxtext.m3.infra import scan as m3_scan
from maxtext.m3 import models as m3_models
from maxtext.m3.models.glm5_3_flash import modeling_glm5_3_flash
from maxtext.optimizers import optimizers
from maxtext.utils import maxtext_muon_utils
from maxtext.utils import model_creation_utils
from maxtext.utils import muon_utils
from tests.utils.test_helpers import get_test_config_path

_DEFAULT_ADAMW_MASK = ["bias", "scale", "embedding", "embed_tokens"]


_QWEN3_DEFAULTS = (
    "run_name=m3_optimizer_mask_test",
    "model_name=qwen3-0.6b",
    "use_m3_model=true",
    "override_model_config=true",
    "base_emb_dim=64",
    "base_mlp_dim=128",
    "base_num_decoder_layers=2",
    "base_num_query_heads=4",
    "base_num_kv_heads=2",
    "head_dim=16",
    "vocab_size=256",
    "ici_fsdp_parallelism=2",
    "ici_tensor_parallelism=2",
    "dtype=float32",
    "weight_dtype=float32",
    f"adamw_mask={_DEFAULT_ADAMW_MASK!r}",
    "enable_checkpointing=false",
    "use_weight_converter=false",
    "skip_jax_distributed_system=true",
)


def _make_qwen3_cfg(output_dir: str, **overrides: Any):
  """Builds a small 4-CPU m3 Qwen3 config for optimizer mask tests."""
  argv = ["", get_test_config_path("base.yml"), f"base_output_directory={output_dir}", *_QWEN3_DEFAULTS]
  argv.extend(f"{key}={value}" for key, value in overrides.items())
  return pyconfig.initialize(argv)


def _normalize_layer_path(path: tuple[Any, ...]) -> tuple[Any, ...]:
  """Collapses unscanned `('decoder', 'layers', 'layers', i, ...)` to `('decoder', 'layers', ...)`."""
  if path[:3] == ("decoder", "layers", "layers") and isinstance(path[3], int):
    return path[:2] + path[4:]
  if path[:2] == ("layers", "layers") and isinstance(path[2], int):
    return ("layers",) + path[3:]
  return path


def _unwrap_var(node: Any) -> Any:
  return node.get_value() if isinstance(node, nnx.Variable) else node


def _extract_optimizer_resolution(
    model: nnx.Module, cfg: Any, mesh: jax.sharding.Mesh
) -> dict[tuple[Any, ...], dict[str, Any]]:
  """Extracts per-parameter AdamW mask, Muon feature-axis sizes, mdn, and physical sharding spec."""
  params = nnx.state(model, nnx.Param)
  mask_fn = optimizers.get_adamw_mask(cfg)
  assert mask_fn is not None
  mask_tree = mask_fn(params)
  mdn_tree = muon_utils.get_muon_weight_dimension_numbers(model, cfg)
  smdn_tree = maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers(model, cfg, mesh=mesh)

  summary: dict[tuple[Any, ...], dict[str, Any]] = {}
  for (path, var), (_, mask_node), (_, mdn_node), (_, smdn_node) in zip(
      nnx.to_flat_state(params),
      nnx.to_flat_state(mask_tree),
      nnx.to_flat_state(mdn_tree),
      nnx.to_flat_state(smdn_tree),
  ):
    norm_path = _normalize_layer_path(path)
    shape = var.get_raw_value().shape
    mask_val = bool(_unwrap_var(mask_node))
    mdn_val = _unwrap_var(mdn_node)
    smdn_val = _unwrap_var(smdn_node)
    if mdn_val is None:
      red_sizes = None
      out_sizes = None
    else:
      red_sizes = tuple(shape[axis] for axis in mdn_val.reduction_axis)
      out_sizes = tuple(shape[axis] for axis in mdn_val.output_axis)
    entry = {
        "mask": mask_val,
        "red_sizes": red_sizes,
        "out_sizes": out_sizes,
        "mdn": mdn_val,
        "smdn_spec": smdn_val.sharding.spec if smdn_val is not None else None,
        "ndim": len(shape),
    }
    if norm_path in summary:
      assert summary[norm_path] == entry, f"Layer disagreement at {path}: {summary[norm_path]} vs {entry}"
    summary[norm_path] = entry
  return summary


class _BiasedBlockLayer(nnx.Module):
  """Toy decoder block with 2D kernel, 1D bias, and 1D RMSNorm scale."""

  def __init__(self, emb_dim: int, mlp_dim: int, mesh: jax.sharding.Mesh, rngs: nnx.Rngs):
    P = jax.sharding.PartitionSpec
    put = jax.device_put
    ns = jax.sharding.NamedSharding
    self.proj_kernel = nnx.Param(
        put(rngs.params.normal((emb_dim, mlp_dim), jnp.float32), ns(mesh, P("fsdp", "tensor"))),
        out_sharding=P("fsdp", "tensor"),
    )
    self.proj_bias = nnx.Param(put(jnp.zeros((mlp_dim,), jnp.float32), ns(mesh, P("tensor"))), out_sharding=P("tensor"))
    self.norm_scale = nnx.Param(put(jnp.ones((emb_dim,), jnp.float32), ns(mesh, P(None))), out_sharding=P(None))


class _BiasedToyModel(nnx.Module):
  """Toy m3-style model containing embedding and `nnx.Sequential` layers with bias and scale."""

  def __init__(self, num_layers: int, emb_dim: int, mlp_dim: int, mesh: jax.sharding.Mesh):
    P = jax.sharding.PartitionSpec
    rngs = nnx.Rngs(0)
    emb = jax.device_put(
        rngs.params.normal((64, emb_dim), jnp.float32), jax.sharding.NamedSharding(mesh, P("tensor", "fsdp"))
    )
    self.token_embedder = nnx.Dict(embedding=nnx.Param(emb, out_sharding=P("tensor", "fsdp")))
    self.layers = nnx.Sequential(*[_BiasedBlockLayer(emb_dim, mlp_dim, mesh, rngs) for _ in range(num_layers)])


class OptimizerMaskTest(parameterized.TestCase):
  """Verifies `adamw_mask` and Muon dimension numbers across unscanned, scan, remat, and offload."""

  def test_qwen3_adamw_mask_and_muon_mdn_match_across_unscanned_scan0_remat_and_offload(self):
    out_dir = self.create_tempdir().full_path
    cfg_unscanned = _make_qwen3_cfg(out_dir, scan_layers="false")
    cfg_scan0 = _make_qwen3_cfg(out_dir, scan_layers="true", param_scan_axis="0")
    cfg_scan1 = _make_qwen3_cfg(out_dir, scan_layers="true", param_scan_axis="1")
    cfg_remat = _make_qwen3_cfg(out_dir, scan_layers="true", param_scan_axis="0", remat_policy="full")
    cfg_offload = _make_qwen3_cfg(
        out_dir,
        scan_layers="true",
        param_scan_axis="0",
        remat_policy="full",
        parameter_memory_host_offload="true",
    )
    mesh = mesh_from_config(cfg_unscanned)
    with jax.set_mesh(mesh):
      m_unscanned = model_creation_utils.create_model(cfg_unscanned, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      m_scan0 = model_creation_utils.create_model(cfg_scan0, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      m_scan1 = model_creation_utils.create_model(cfg_scan1, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      m_remat = model_creation_utils.create_model(cfg_remat, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      m_offload = model_creation_utils.create_model(cfg_offload, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))

    res_unscanned = _extract_optimizer_resolution(m_unscanned, cfg_unscanned, mesh)
    res_scan0 = _extract_optimizer_resolution(m_scan0, cfg_scan0, mesh)
    res_scan1 = _extract_optimizer_resolution(m_scan1, cfg_scan1, mesh)
    res_remat = _extract_optimizer_resolution(m_remat, cfg_remat, mesh)
    res_offload = _extract_optimizer_resolution(m_offload, cfg_offload, mesh)

    self.assertEqual(set(res_unscanned.keys()), set(res_scan0.keys()))
    self.assertEqual(res_scan0, res_remat)
    self.assertEqual(res_scan0, res_offload)

    for path, u_info in res_unscanned.items():
      s0_info = res_scan0[path]
      s1_info = res_scan1[path]
      self.assertEqual(u_info["mask"], s0_info["mask"], f"AdamW mask mismatch at {path}")
      self.assertEqual(u_info["mask"], s1_info["mask"], f"AdamW mask mismatch at {path}")
      self.assertEqual(u_info["red_sizes"], s0_info["red_sizes"], f"Muon reduction sizes mismatch at {path}")
      self.assertEqual(u_info["out_sizes"], s0_info["out_sizes"], f"Muon output sizes mismatch at {path}")
      self.assertEqual(u_info["red_sizes"], s1_info["red_sizes"], f"Muon reduction sizes mismatch at {path}")
      self.assertEqual(u_info["out_sizes"], s1_info["out_sizes"], f"Muon output sizes mismatch at {path}")
      if "scale" in path or "embedding" in path:
        self.assertFalse(s0_info["mask"], f"Expected weight decay excluded for {path}")
        self.assertIsNone(s0_info["mdn"], f"Expected Muon excluded for {path}")
      else:
        self.assertTrue(s0_info["mask"], f"Expected weight decay enabled for {path}")
        self.assertIsNotNone(s0_info["mdn"], f"Expected Muon enabled for {path}")
        self.assertEqual(s0_info["mdn"].reduction_axis[0], 1, f"Expected feature axis 1 at {path}")

  def test_biases_stacked_scales_and_prefused_moe_wi_on_sequential_containers(self):
    out_dir = self.create_tempdir().full_path
    cfg = _make_qwen3_cfg(out_dir)
    mesh = mesh_from_config(cfg)
    with jax.set_mesh(mesh):
      unscanned = _BiasedToyModel(num_layers=3, emb_dim=16, mlp_dim=32, mesh=mesh)
      remat_offload = _BiasedToyModel(num_layers=3, emb_dim=16, mlp_dim=32, mesh=mesh)
      m3_scan.apply_scan(remat_offload, param_scan_axis=0)
      remat_offload = m3_remat.maybe_apply_remat(
          remat_offload, SimpleNamespace(remat_policy="full"), model_mode=MODEL_MODE_TRAIN
      )
      remat_offload = m3_offload.maybe_offload_parameters(
          remat_offload, SimpleNamespace(parameter_memory_host_offload=True)
      )

    res_u = _extract_optimizer_resolution(unscanned, cfg, mesh)
    res_ro = _extract_optimizer_resolution(remat_offload, cfg, mesh)
    for path, u_entry in res_u.items():
      self.assertEqual(u_entry["mask"], res_ro[path]["mask"])
      self.assertEqual(u_entry["red_sizes"], res_ro[path]["red_sizes"])
      self.assertEqual(u_entry["out_sizes"], res_ro[path]["out_sizes"])

    for key in (("layers", "proj_bias"), ("layers", "norm_scale"), ("token_embedder", "embedding")):
      self.assertFalse(res_ro[key]["mask"])
      self.assertIsNone(res_ro[key]["mdn"])
    self.assertTrue(res_ro[("layers", "proj_kernel")]["mask"])
    self.assertEqual(res_ro[("layers", "proj_kernel")]["red_sizes"], (16,))
    self.assertEqual(res_ro[("layers", "proj_kernel")]["out_sizes"], (32,))

    # Unscanned nnx.Sequential containers produce integer DictKey segments and must work in get_prefused_moe_wi_mask.
    class _SeqMoeLayer(nnx.Module):

      def __init__(self):
        self.MoeBlock_0 = nnx.Dict(
            wi=nnx.Param(jnp.zeros((4, 8, 16), dtype=jnp.float32)),
            wo=nnx.Param(jnp.zeros((4, 8, 8), dtype=jnp.float32)),
        )

    seq_moe = nnx.Sequential(_SeqMoeLayer())
    prefused_mask = nnx.to_pure_dict(
        muon_utils.get_prefused_moe_wi_mask(seq_moe, config=SimpleNamespace(prefuse_moe_weights=True))
    )
    self.assertTrue(prefused_mask["layers"][0]["MoeBlock_0"]["wi"])
    self.assertFalse(prefused_mask["layers"][0]["MoeBlock_0"]["wo"])

  def test_negative_control_missing_scan_metadata_or_incomplete_mask_is_caught(self):
    out_dir = self.create_tempdir().full_path
    cfg = _make_qwen3_cfg(out_dir, scan_layers="true", param_scan_axis="0")
    mesh = mesh_from_config(cfg)
    with jax.set_mesh(mesh):
      model = model_creation_utils.create_model(cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))

    # Negative control 1: test stripped scan metadata directly through get_muon_weight_dimension_numbers.
    wi0_var = model.decoder.layers.mlp.wi_0.kernel
    stripped_var = nnx.Param(wi0_var.get_raw_value(), out_sharding=wi0_var.get_metadata()["out_sharding"])
    stripped_mod = nnx.Dict(layers=nnx.Dict(mlp=nnx.Dict(wi_0=nnx.Dict(kernel=stripped_var))))
    bad_mdn = nnx.to_pure_dict(muon_utils.get_muon_weight_dimension_numbers(stripped_mod))["layers"]["mlp"]["wi_0"][
        "kernel"
    ]
    self.assertEqual(bad_mdn, muon_utils.mdn((0,), (-1,)))
    self.assertEqual(stripped_var.shape[bad_mdn.reduction_axis[0]], 2)
    self.assertNotEqual(stripped_var.shape[bad_mdn.reduction_axis[0]], 64)

    # Negative control 2: omitting "scale" from `adamw_mask` allows 2D stacked norm scales to decay.
    bad_cfg = _make_qwen3_cfg(
        out_dir,
        scan_layers="true",
        param_scan_axis="0",
        adamw_mask="['bias','embedding','embed_tokens']",
    )
    bad_res = _extract_optimizer_resolution(model, bad_cfg, mesh)
    self.assertTrue(bad_res[("decoder", "layers", "pre_self_attention_layer_norm", "scale")]["mask"])

  def test_m3_model_stamps_moe_routers_and_vision_muon_dimension_numbers(self):
    """Verifies scan stamps on granitemoe/qwen3_8/glm5 plus MoE experts, stacked 1D norms, routers, and ViT rules."""
    mdn = muon_utils.mdn
    out_dir = self.create_tempdir().full_path

    # 1. GraniteMoE & Qwen3.8-Flash-Next stamp PARTITION_NAME="layers", param_scan_axis=0 without path guessing.
    g_cfg = _make_qwen3_cfg(
        out_dir,
        model_name="granite-3.0-1b-a400m",
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
        num_experts=4,
        num_experts_per_tok=2,
        scan_layers="true",
        ici_fsdp_parallelism=2,
        ici_tensor_parallelism=1,
        ici_expert_parallelism=2,
    )
    g_mesh = mesh_from_config(g_cfg)
    g_model = nnx.eval_shape(lambda: m3_models.create_model(g_cfg, g_mesh, rngs=nnx.Rngs(0)))
    self.assertEqual(g_model.layers.self_attn.q_proj.kernel.get_metadata(nnx.PARTITION_NAME), "layers")
    self.assertEqual(g_model.layers.self_attn.q_proj.kernel.get_metadata("param_scan_axis"), 0)
    g_dims = nnx.to_pure_dict(muon_utils.get_muon_weight_dimension_numbers(g_model, g_cfg))
    self.assertEqual(g_dims["layers"]["self_attn"]["q_proj"]["kernel"], mdn((1,), (-1,)))
    self.assertEqual(g_dims["layers"]["block_sparse_moe"]["experts"]["gate_up_proj"], mdn((-3,), (-1,)))
    self.assertEqual(g_dims["layers"]["block_sparse_moe"]["experts"]["down_proj"], mdn((-2,), (-1,)))
    self.assertIsNone(g_dims["layers"]["input_layernorm"]["weight"])

    q38_cfg = pyconfig.initialize(
        [
            "",
            get_test_config_path("base.yml"),
            f"base_output_directory={out_dir}",
            "run_name=m3_opt_qwen38",
            "model_name=qwen3.8-flash-next-mini",
            "use_m3_model=true",
            "scan_layers=true",
            "ici_fsdp_parallelism=2",
            "ici_tensor_parallelism=1",
            "ici_expert_parallelism=2",
            "enable_checkpointing=false",
            "skip_jax_distributed_system=true",
        ]
    )
    q38_mesh = mesh_from_config(q38_cfg)
    q38_model = nnx.eval_shape(lambda: m3_models.create_model(q38_cfg, q38_mesh, rngs=nnx.Rngs(0)))
    self.assertEqual(q38_model.decoder.cycles.gdn_0.mlp.experts.down_proj.get_metadata(nnx.PARTITION_NAME), "layers")
    self.assertEqual(q38_model.decoder.cycles.gdn_0.mlp.experts.down_proj.get_metadata("param_scan_axis"), 0)
    q38_dims = nnx.to_pure_dict(muon_utils.get_muon_weight_dimension_numbers(q38_model, q38_cfg))
    self.assertEqual(q38_dims["decoder"]["cycles"]["gdn_0"]["mlp"]["experts"]["gate_up_proj"], mdn((-3,), (-1,)))
    self.assertEqual(q38_dims["decoder"]["cycles"]["gdn_0"]["mlp"]["experts"]["down_proj"], mdn((-2,), (-1,)))
    self.assertIsNone(q38_dims["decoder"]["cycles"]["gdn_0"]["linear_attn"]["norm"]["scale"])
    self.assertIsNone(muon_utils.transform_logic(("lm_head", "kernel")))
    self.assertIsNone(q38_dims["lm_head"]["kernel"])
    q38_smdn = nnx.to_pure_dict(
        maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers(q38_model, q38_cfg, mesh=q38_mesh)
    )
    self.assertIsNone(q38_smdn["lm_head"]["kernel"])
    self.assertEqual(q38_dims["decoder"]["cycles"]["qsa_3"]["mlp"]["gate"]["linear"]["kernel"], mdn((1,), (-1,)))
    q38_no_r = nnx.to_pure_dict(
        muon_utils.get_muon_weight_dimension_numbers(q38_model, SimpleNamespace(muon_include_routers=False))
    )
    self.assertIsNone(q38_no_r["decoder"]["cycles"]["qsa_3"]["mlp"]["gate"]["linear"]["kernel"])

    # 2. GLM-5.3-Flash stacked super_block stamps metadata, excludes _ape & norms, and keeps 2D indexer.wq_b flat.
    glm_kw = {
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 11,
        "first_k_dense_replace": 3,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 32,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 16,
        "v_head_dim": 16,
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_topk": 64,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
    }
    glm_cfg = glm5_3_flash_config.Glm5Config.mini_config(**glm_kw)
    glm_super = nnx.eval_shape(
        lambda: modeling_glm5_3_flash.create_stacked_super_block(glm_cfg, 2, rngs=nnx.Rngs(0), place_on_devices=False)
    )
    self.assertEqual(glm_super.slot_0.self_attn.indexer.wq_b.kernel.get_metadata(nnx.PARTITION_NAME), "layers")
    self.assertEqual(glm_super.slot_0.self_attn.indexer.wq_b.kernel.get_metadata("param_scan_axis"), 0)
    glm_dims = nnx.to_pure_dict(muon_utils.get_muon_weight_dimension_numbers(glm_super))
    self.assertIsNone(glm_dims["slot_0"]["self_attn"]["indexer"]["index_kpool_compress_ape"])
    self.assertIsNone(glm_dims["slot_0"]["input_layernorm"]["weight"])
    self.assertEqual(glm_dims["slot_0"]["self_attn"]["indexer"]["wq_b"]["kernel"], mdn((1,), (-1,)))
    self.assertEqual(glm_dims["slot_0"]["mlp"]["experts"]["gate_up_proj"], mdn((-3,), (-1,)))
    self.assertEqual(glm_dims["slot_0"]["mlp"]["gate"]["weight"], mdn((1,), (-1,)))
    glm_no_r = nnx.to_pure_dict(
        muon_utils.get_muon_weight_dimension_numbers(glm_super, SimpleNamespace(muon_include_routers=False))
    )
    self.assertIsNone(glm_no_r["slot_0"]["mlp"]["gate"]["weight"])

    # 3. Multimodal ViT pos_embed / patch_embed excluded; 3D ViT attn.out reduces (0, -2) -> (-1,).
    vit_mod = nnx.Dict(
        vision=nnx.Dict(
            pos_embed_interpolate=nnx.Dict(pos_embed=nnx.Param(jnp.zeros((2304, 1024)))),
            patch_embed=nnx.Dict(proj=nnx.Dict(kernel=nnx.Param(jnp.zeros((2, 16, 16, 3, 1024))))),
        ),
        vision_encoder=nnx.Dict(
            blocks=nnx.Dict({"0": nnx.Dict(attn=nnx.Dict(out=nnx.Dict(kernel=nnx.Param(jnp.zeros((16, 64, 1024))))))})
        ),
    )
    vit_dims = nnx.to_pure_dict(muon_utils.get_muon_weight_dimension_numbers(vit_mod))
    self.assertIsNone(vit_dims["vision"]["pos_embed_interpolate"]["pos_embed"])
    self.assertIsNone(vit_dims["vision"]["patch_embed"]["proj"]["kernel"])
    self.assertEqual(vit_dims["vision_encoder"]["blocks"]["0"]["attn"]["out"]["kernel"], mdn((0, -2), (-1,)))


if __name__ == "__main__":
  absltest.main()
