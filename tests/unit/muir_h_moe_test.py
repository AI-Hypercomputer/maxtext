# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for Muir-H-MoE 36B-A3B config, hybrid scan, Muon, and Bagz Grain."""

import json
import os
import pickle
from unittest import mock

from absl.testing import absltest

try:
  import bagz  # pylint: disable=g-import-not-at-top
except ImportError:
  bagz = None
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.common.common_types import DecoderBlockType
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.input_pipeline import grain_data_processing
from maxtext.input_pipeline import input_pipeline_utils
from maxtext.input_pipeline.protos import example_pb2
from maxtext.input_pipeline.protos import feature_pb2
from maxtext.optimizers import optimizers
from maxtext.utils import maxtext_muon_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from tests.utils import test_helpers


def _make_example_bytes(key: str, text: str) -> bytes:
  ex = example_pb2.Example(
      features=feature_pb2.Features(
          feature={key: feature_pb2.Feature(bytes_list=feature_pb2.BytesList(value=[text.encode("utf-8")]))}
      )
  )
  return ex.SerializeToString()


class MuirHMoETest(absltest.TestCase):
  """Verifies Muir-H-MoE 36B-A3B config, scanned MoE fwd/bwd, Muon, and Bagz."""

  def test_muir_h_36b_a3b_config_and_tflops(self):
    cfg = pyconfig.initialize(
        [
            None,
            test_helpers.get_test_config_path(),
            "model_name=muir-h-36b-a3b",
            "run_name=muir_h_36b_config_test",
            "per_device_batch_size=1",
            "max_target_length=4096",
            "skip_jax_distributed_system=True",
        ]
    )
    self.assertEqual(cfg.decoder_block, DecoderBlockType.MUIR_H)
    self.assertEqual(cfg.emb_dim, 2048)
    self.assertEqual(cfg.num_decoder_layers, 40)
    self.assertEqual(cfg.inhomogeneous_layer_cycle_interval, 4)
    self.assertEqual(cfg.muir_num_heads, 32)
    self.assertEqual(cfg.muir_head_dim, 128)
    self.assertEqual(cfg.num_query_heads, 16)
    self.assertEqual(cfg.num_kv_heads, 2)
    self.assertEqual(cfg.head_dim, 256)
    self.assertEqual(cfg.num_experts, 256)
    self.assertEqual(cfg.num_experts_per_tok, 8)
    self.assertEqual(cfg.shared_experts, 1)
    self.assertAlmostEqual(cfg.partial_rotary_factor, 0.25)

    total_tflops, weight_tflops, attn_tflops = maxtext_utils.calculate_tflops_training_per_device(cfg, log=False)
    self.assertGreater(weight_tflops, 0.0)
    self.assertGreater(attn_tflops, 0.0)
    self.assertAlmostEqual(total_tflops, weight_tflops + attn_tflops, places=5)

  def test_scanned_muir_h_moe_forward_backward_and_muon_step(self):
    devices = jax.devices()
    cfg = pyconfig.initialize(
        [
            None,
            test_helpers.get_test_config_path(),
            "model_name=muir-h-36b-a3b",
            "override_model_config=True",
            "run_name=muir_h_toy_muon",
            "base_emb_dim=128",
            "base_num_decoder_layers=4",
            "inhomogeneous_layer_cycle_interval=4",
            "base_num_query_heads=2",
            "base_num_kv_heads=1",
            "head_dim=64",
            "muir_num_heads=2",
            "muir_head_dim=64",
            "muir_chunk_size=16",
            "muir_rank_fb=16",
            "muir_rank_gwq=32",
            "muir_backend=jax_chunkwise",
            "base_mlp_dim=64",
            "base_moe_mlp_dim=64",
            "num_experts=4",
            "num_experts_per_tok=2",
            "shared_experts=1",
            "sparse_matmul=False",
            "megablox=False",
            "vocab_size=256",
            "max_target_length=32",
            "per_device_batch_size=1",
            "scan_layers=True",
            "dtype=bfloat16",
            "weight_dtype=float32",
            "opt_type=muon",
            "muon_type=maxtext_muon",
            "learning_rate=1.0e-3",
            "steps=10",
            "warmup_steps_fraction=0.1",
            "skip_jax_distributed_system=True",
        ]
    )
    model = model_creation_utils.from_config(cfg, devices=devices[:1], model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
    graphdef, params, other_vars = nnx.split(model, nnx.Param, ...)

    # Verify Muon dimension numbers handle nested-scanned MuirAttention + MoE.
    dim_nums = maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers(model, config=cfg, mesh=model.mesh)
    flat_dn = jax.tree_util.tree_leaves_with_path(nnx.to_pure_dict(dim_nums), is_leaf=lambda x: not isinstance(x, dict))
    found_qkv = False
    found_gate_up = False
    found_out_proj = False
    found_excluded_conv = False
    for path, dn in flat_dn:
      names = tuple(str(getattr(k, "key", k)) for k in path)
      if "in_proj_qkv" in names:
        found_qkv = True
        self.assertIsNotNone(dn)
      if "gate_up_f" in names:
        found_gate_up = True
        self.assertIsNotNone(dn)
      if "out_proj" in names and "local_layers" in names:
        found_out_proj = True
        self.assertIsNotNone(dn)
      if "w_conv" in names:
        found_excluded_conv = True
        self.assertIsNone(dn)
    self.assertTrue(found_qkv)
    self.assertTrue(found_gate_up)
    self.assertTrue(found_out_proj)
    self.assertTrue(found_excluded_conv)

    # Full forward + backward + sharded MaxText Muon optimizer update.
    learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(cfg)
    tx = optimizers.get_optimizer(cfg, learning_rate_schedule, model=model, mesh=model.mesh)
    raw_params = nnx.pure(params)
    opt_state = tx.init(raw_params)

    tokens = (jnp.arange(64, dtype=jnp.int32).reshape(2, 32) % 250) + 1
    positions = jnp.broadcast_to(jnp.arange(32, dtype=jnp.int32), (2, 32))
    seg_ids = jnp.concatenate(
        [
            jnp.ones((2, 16), dtype=jnp.int32),
            jnp.full((2, 16), 2, dtype=jnp.int32),
        ],
        axis=1,
    )

    def loss_fn(p):
      m = nnx.merge(graphdef, p, other_vars)
      logits = m(
          tokens,
          positions,
          decoder_segment_ids=seg_ids,
          model_mode=MODEL_MODE_TRAIN,
          enable_dropout=False,
      )
      return jnp.mean(logits.astype(jnp.float32) ** 2)

    loss_val, grads = jax.value_and_grad(loss_fn)(params)
    self.assertTrue(bool(jnp.isfinite(loss_val)))
    raw_grads = nnx.pure(grads)
    updates, _ = tx.update(raw_grads, opt_state, raw_params)
    for u, w in zip(jax.tree.leaves(updates), jax.tree.leaves(raw_params)):
      self.assertEqual(u.shape, w.shape)
      self.assertTrue(bool(jnp.all(jnp.isfinite(u))))

  def test_hybrid_arrayrecord_and_bagz_grain_mixture_and_text_aliases(self):
    if bagz is None:
      self.skipTest("bagz is not installed")
    tmpdir = self.create_tempdir().full_path
    ar_path = os.path.join(tmpdir, "comp_a.array_record-00000-of-00001")
    bag_path = os.path.join(tmpdir, "comp_b.bagz-00000-of-00001")

    ar_records = [_make_example_bytes("text", f"array record doc {i}") for i in range(6)]
    with open(ar_path, "wb") as f:
      f.write(b"placeholder")

    with bagz.BagWriter(bag_path) as bwriter:
      for i in range(6):
        bwriter.write(_make_example_bytes("cosmopedia-v2/text", f"bagz textbook doc {i}"))

    mix_path = os.path.join(tmpdir, "mixture.json")
    with open(mix_path, "w", encoding="utf-8") as f:
      json.dump(
          {
              "web_ar": {"path": ar_path, "weight": 0.5},
              "stem_bagz": {"path": bag_path, "weight": 0.5},
          },
          f,
      )

    grain_data_processing._clear_arrayrecord_metadata_cache()
    with mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource", return_value=ar_records):
      self.assertEqual(grain_data_processing._count_arrayrecord_file(ar_path), 6)
      self.assertEqual(grain_data_processing._count_arrayrecord_file(bag_path), 6)

      ds = grain_data_processing.get_datasets(
          data_file_pattern="",
          data_file_type="arrayrecord",
          shuffle=False,
          shuffle_seed=0,
          shuffle_buffer_size=8,
          num_epoch=1,
          dataloading_host_index=0,
          dataloading_host_count=1,
          grain_worker_count=0,
          grain_num_threads=2,
          grain_prefetch_buffer_size=4,
          grain_data_source_max_workers=2,
          mixture_config_path=mix_path,
      )
      parser = input_pipeline_utils.ParseFeatures(["text"], tokenize=True)
      it = iter(ds)
      seen = []
      for _ in range(8):
        raw = next(it)
        parsed = parser.map(raw)
        seen.append(parsed["text"][0].decode("utf-8"))
      self.assertTrue(any("array record doc" in s for s in seen))
      self.assertTrue(any("bagz textbook doc" in s for s in seen))

  def test_log_complement_cross_entropy_preserves_high_margin_gradients(self):
    # At margin = 30.0 (>> 15.94 fp32 log-roundoff cliff), naive softmax rounds
    # exp(30) / (exp(30) + 1023) to 1.0 in float32 and collapses target grad
    # (1.0 - 1.0) to exact 0.0. Log-complement evaluation keeps target grad
    # strictly negative and preserves exact zero-sum gradient conservation.
    from maxtext.utils import max_utils  # pylint: disable=g-import-not-at-top

    vocab = 1024
    logits = jnp.zeros((2, 3, vocab), dtype=jnp.float32)
    labels = jnp.array([[5, 17, -1], [0, 511, 1023]], dtype=jnp.int32)
    oh = jax.nn.one_hot(labels, vocab, dtype=jnp.float32)
    logits = logits + 30.0 * oh

    loss_oh, z_oh = max_utils.cross_entropy_with_logits(logits, oh, z_loss=1e-4)
    loss_int, z_int = max_utils.cross_entropy_with_integer_labels(logits, labels, z_loss=1e-4)
    self.assertTrue(bool(jnp.allclose(loss_oh, loss_int, atol=1e-6)))
    self.assertTrue(bool(jnp.allclose(z_oh, z_int, atol=1e-6)))

    g_oh = jax.grad(lambda z: jnp.sum(max_utils.cross_entropy_with_logits(z, oh)[0]))(logits)
    g_int = jax.grad(lambda z: jnp.sum(max_utils.cross_entropy_with_integer_labels(z, labels)[0]))(logits)
    expected_target_grad = -(vocab - 1) * float(jnp.exp(jnp.float32(-30.0)))
    self.assertLess(float(g_oh[0, 0, 5]), 0.0)
    self.assertAlmostEqual(float(g_oh[0, 0, 5]), expected_target_grad, delta=1e-12)
    self.assertAlmostEqual(float(g_int[0, 0, 5]), expected_target_grad, delta=1e-12)
    # Zero-sum gradient conservation across vocabulary axis.
    self.assertLess(float(jnp.max(jnp.abs(jnp.sum(g_int, axis=-1)))), 1e-17)
    # Out-of-bounds label (-1) produces exact zero xent gradient.
    self.assertEqual(float(jnp.max(jnp.abs(g_int[0, 2]))), 0.0)

  def test_split_qkv_and_cautious_weight_decay_protect_idle_experts(self):
    from maxtext.optimizers import muon as maxtext_muon_mod  # pylint: disable=g-import-not-at-top

    cfg = pyconfig.initialize(
        [
            None,
            test_helpers.get_test_config_path(),
            "model_name=muir-h-36b-a3b",
            "override_model_config=True",
            "base_emb_dim=128",
            "base_num_decoder_layers=4",
            "inhomogeneous_layer_cycle_interval=4",
            "base_num_query_heads=4",
            "base_num_kv_heads=2",
            "head_dim=32",
            "muir_num_heads=4",
            "muir_head_dim=32",
            "muir_chunk_size=128",
            "muir_rank_fb=16",
            "muir_rank_gwq=32",
            "base_mlp_dim=64",
            "base_moe_mlp_dim=64",
            "num_experts=4",
            "num_experts_per_tok=2",
            "vocab_size=256",
            "scan_layers=True",
            "attention=dot_product",
            "hardware=cpu",
            "skip_jax_distributed_system=True",
        ]
    )
    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = jax.sharding.Mesh(devices_array, cfg.mesh_axes)
    _, abs_model = model_creation_utils.create_nnx_abstract_model(cfg, mesh)
    dim_nums = maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers(abs_model, config=cfg, mesh=mesh)
    flat_dn = jax.tree_util.tree_leaves_with_path(nnx.to_pure_dict(dim_nums), is_leaf=lambda x: not isinstance(x, dict))
    for path, dn in flat_dn:
      names = tuple(str(getattr(k, "key", k)) for k in path)
      if "in_proj_qkv" in names:
        # 3-way (Q, K, V) axis is kept in batch dims; only (num_heads, head_dim)
        # are flattened into output_axis.
        self.assertLen(dn.output_axis, 2)
      if "gate" in names and "routed_experts" in names:
        # Routers excluded from Muon when muon_include_routers=False.
        self.assertIsNone(dn)

    # Verify idle expert 0 gets 0.0 WD while active expert 1 gets rescaled WD.
    tx_cwd = maxtext_muon_mod.add_cautious_decayed_weights(
        weight_decay=0.1,
        weight_dimension_numbers={
            "wi": maxtext_muon_mod.ShardedMuonDimensionNumbers(reduction_axis=(-2,), output_axis=(-1,))
        },
    )
    params = {"wi": jnp.ones((2, 8, 8), dtype=jnp.float32)}
    # Expert 0 is idle (zeros); Expert 1 has half +1, half -1 updates.
    e1 = jnp.concatenate([jnp.ones((4, 8)), -jnp.ones((4, 8))], axis=0).astype(jnp.float32)
    updates = {"wi": jnp.stack([jnp.zeros((8, 8), dtype=jnp.float32), e1])}
    state = tx_cwd.init(params)
    out_u, _ = tx_cwd.update(updates, state, params)
    # Idle expert 0 remains strictly 0.0.
    self.assertEqual(float(jnp.max(jnp.abs(out_u["wi"][0]))), 0.0)
    # Active expert 1: positive half gets +1 + 0.1 * (1 / 0.5) * 1 = 1.2,
    # negative half gets -1 + 0.0 = -1.0 (zero directional conflict!).
    self.assertTrue(bool(jnp.allclose(out_u["wi"][1, :4], 1.2, atol=1e-6)))
    self.assertTrue(bool(jnp.allclose(out_u["wi"][1, 4:], -1.0, atol=1e-6)))

  def test_grain_multihost_file_sharding_and_tokenize_trim_cap(self):
    from maxtext.input_pipeline import grain_tokenizer  # pylint: disable=g-import-not-at-top
    from maxtext.input_pipeline import tokenizer as maxtext_tokenizer  # pylint: disable=g-import-not-at-top

    # Verify SentencePieceTokenizer is picklable (required for Grain mp_prefetch).
    fake_sp = mock.MagicMock()
    fake_sp.serialized_model_proto.return_value = b"proto-bytes"
    fake_sp.pad_id.return_value = 0
    fake_sp.unk_id.return_value = 1
    fake_sp.bos_id.return_value = 2
    fake_sp.eos_id.return_value = 3
    sp_tok = object.__new__(maxtext_tokenizer.SentencePieceTokenizer)
    sp_tok._tokenizer_model = fake_sp
    sp_tok.add_bos = True
    sp_tok.add_eos = True
    with mock.patch.object(maxtext_tokenizer, "SentencePieceProcessor", return_value=fake_sp):
      restored = pickle.loads(pickle.dumps(sp_tok))
      fake_sp.LoadFromSerializedProto.assert_called_once_with(b"proto-bytes")
      self.assertEqual((restored.bos_id, restored.eos_id, restored.add_bos, restored.add_eos), (2, 3, True, True))

    seen_lengths = []

    class _RecTokenizer:

      def encode(self, text: str) -> list[int]:
        seen_lengths.append(len(text))
        return [1] * min(len(text), 20)

    trim_op = grain_tokenizer.TokenizeAndTrim(feature_names="text", sequence_length=16, tokenizer=_RecTokenizer())
    out = trim_op.map({"text": "x" * 50000})
    self.assertEqual(seen_lengths, [4096])
    self.assertLen(out["text"], 16)

    all_files = [f"shard-{i:02d}.arrayrecord" for i in range(6)]
    opened_files = []

    def _fake_ds(files, **_kwargs):
      opened_files.append(list(files))
      return [f"{f}_rec" for f in files]

    with (
        mock.patch.object(grain_data_processing, "find_data_files", return_value=all_files),
        mock.patch.object(
            grain_data_processing.grain,
            "ArrayRecordDataSource",
            side_effect=_fake_ds,
        ),
    ):
      ds_h0 = grain_data_processing.get_datasets(
          "shard-*.arrayrecord",
          "arrayrecord",
          shuffle=False,
          shuffle_seed=42,
          shuffle_buffer_size=1,
          num_epoch=1,
          dataloading_host_index=0,
          dataloading_host_count=3,
          grain_worker_count=0,
          grain_num_threads=1,
          grain_prefetch_buffer_size=2,
          grain_data_source_max_workers=1,
      )
      ds_h2 = grain_data_processing.get_datasets(
          "shard-*.arrayrecord",
          "arrayrecord",
          shuffle=False,
          shuffle_seed=42,
          shuffle_buffer_size=1,
          num_epoch=1,
          dataloading_host_index=2,
          dataloading_host_count=3,
          grain_worker_count=0,
          grain_num_threads=1,
          grain_prefetch_buffer_size=2,
          grain_data_source_max_workers=1,
      )
      self.assertEqual(
          opened_files,
          [
              ["shard-00.arrayrecord", "shard-03.arrayrecord"],
              ["shard-02.arrayrecord", "shard-05.arrayrecord"],
          ],
      )
      self.assertEqual(
          list(ds_h0),
          ["shard-00.arrayrecord_rec", "shard-03.arrayrecord_rec"],
      )
      self.assertEqual(
          list(ds_h2),
          ["shard-02.arrayrecord_rec", "shard-05.arrayrecord_rec"],
      )


if __name__ == "__main__":
  absltest.main()
