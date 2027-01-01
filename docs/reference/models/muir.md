<!--
 Copyright 2023–2027 Google LLC

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

      https://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

(muir)=

# Muir

MaxText supports the **Muir** linear-attention architecture from [**Muir: Linear Attention with Sensitivity-Allocated Gating and Matched-Filter Readout**](https://arxiv.org/abs/2611.08376) (Gangavarapu, Tabak, and Schaefer, 2026) via `DecoderBlockType.MUIR` (`decoder_block: "muir"`) and the `muir-1.3b` configuration (`src/maxtext/configs/models/muir-1.3b.yml`).

Muir delegates all recurrence kernel execution to **Tokamax** (`tokamax.ops.experimental.muir_attention` and `tokamax.ops.experimental.tpu.MuirAttention`), which runs a VMEM-fused boundary-pivoted Pallas/Mosaic TPU kernel (`mosaic_tpu`) by default on TPU and falls back to the pure-JAX chunkwise solver (`xla_chunked`) or sequential reference (`xla`) on other devices.

## Architecture highlights

| Parameter / Feature                  | Muir-1.3B (`muir-1.3b`)                                                                         |
| :----------------------------------- | :---------------------------------------------------------------------------------------------- |
| **Decoder Block**                    | `muir` (`src/maxtext/models/muir.py`)                                                           |
| **Token Mixer**                      | `MuirAttention` (`src/maxtext/layers/attention_muir.py`)                                        |
| **Recurrence Kernel**                | Tokamax `tokamax.ops.experimental.muir_attention` (`mosaic_tpu`, `xla_chunked`, `xla`)          |
| **Decoder Layers**                   | `24`                                                                                            |
| **Hidden / FFN Dim**                 | `2048` / `7680` (GELU)                                                                          |
| **Attention Heads / Head Dim**       | `16` heads × `128` (`d_k = d_v = 128`)                                                          |
| **Sensitivity-Allocated Gate Ranks** | `(r_f, r_b, r_g, r_w, r_q) = (64, 64, 128, 128, 128)` (`R_tot = 512`, two `256`-wide MXU tiles) |
| **Short Convolution**                | Causal depthwise 1D convolution (`muir_conv_kernel_size: 4`) on fused QKV                       |
| **Matched-Filter Readout**           | Factored static + dynamic query gain `gamma_t = gamma_stat * 2 * sigmoid(z_q)`                  |
| **Contractive Erasure**              | Symmetrized rank-1 erasure `sqrt(1.95 * sigmoid(z_b)) * k_norm`                                 |
| **Vocabulary Size**                  | `32,000` (untied embeddings, `fp32` logits)                                                     |

Key implementation details in MaxText:

- **Fused Low-Rank Gating & FFN Reallocation:** Replaces full-rank erase/write gate matrices with a single MXU-aligned down-projection (`R_tot = 512`) and five per-gate up-projections (`gate_up_f/b/g/w/q`, rank `64` for `(f, b)` and rank `128` for `(g, w, q)`), widening `base_mlp_dim` to `7680` at iso-parameter `12d^2` per layer.
- **Packed-Document Boundary Resets:** Supports packed training sequences (`packing=true`) by zeroing retention at segment boundaries inside `MuirAttention` while keeping gradients finite via Tokamax's `jnp.where` clamping.
- **VMEM-Fused Output Epilogue:** Passes `rms_scale` and `out_gate` directly into `tokamax.ops.experimental.muir_attention` so per-head `RMSNorm(o) * SiLU(z_g)` executes inside TPU VMEM without extra HBM round-trips.
- **Weight Decay Masking:** `muir-1.3b.yml` sets `adamw_mask` to exempt norms, biases, gate biases (`c_f`, `c_b`, `c_g`, `c_w`, `c_q`), `a_log`, `gamma_stat`, and `w_rms` from weight decay.

## Quickstart

### Pretraining `muir-1.3b`

```bash
python3 -m maxtext.trainers.pre_train.train \
  src/maxtext/configs/base.yml \
  model_name=muir-1.3b \
  run_name=muir_1p3b_run \
  base_output_directory=/path/to/output \
  dataset_type=synthetic \
  steps=100
```

### Configuration flags

Defined in `src/maxtext/configs/base.yml` and `src/maxtext/configs/types.py`:

| Flag                           | Default    | Description                                                                                                                        |
| :----------------------------- | :--------- | :--------------------------------------------------------------------------------------------------------------------------------- |
| `decoder_block`                | `"llama2"` | Set to `"muir"` (as in `muir-1.3b.yml`) to select `MuirDecoderLayer` (`src/maxtext/models/muir.py`).                               |
| `muir_chunk_size`              | `256`      | Chunk length $C$ for chunkwise recurrence (`128` or `256` on TPU to align with MXU tile dimensions).                               |
| `muir_conv_kernel_size`        | `4`        | Causal depthwise 1D short-convolution window on fused QKV.                                                                         |
| `muir_rank_fb`                 | `64`       | Low-rank bottleneck dimension for decay (`f`) and erase (`b`) gates.                                                               |
| `muir_rank_gwq`                | `128`      | Low-rank bottleneck dimension for output (`g`), write (`w`), and query-gain (`q`) gates.                                           |
| `muir_backend`                 | `"auto"`   | Tokamax backend: `"auto"` (selects `"mosaic_tpu"` on TPU, `"xla_chunked"` otherwise), `"mosaic_tpu"`, `"xla_chunked"`, or `"xla"`. |
| `muir_rematerialize_in_kernel` | `false`    | Enables backward rematerialization of intra-chunk operators in Tokamax `MuirAttentionConfig` to reduce HBM activation memory.      |

## Performance and quality benchmarks

### End-to-end 1.34B training throughput (8x TPU7x, `524,288` tokens/step)

Median (`p50`) throughput in `K tokens/s` across sequence lengths $T \in \{2\text{K}, 4\text{K}, 8\text{K}, 16\text{K}, 32\text{K}\}$ comparing Tokamax VMEM-fused Pallas (`mosaic_tpu`), pure-JAX chunkwise (`xla_chunked`), and Transformer with [JAX Pallas Splash Attention](https://github.com/jax-ml/jax/tree/main/jax/experimental/pallas/ops/tpu/splash_attention) (`block_q = block_kv = 512`, `block_kv_compute = 128`):

| Model (`1.34B`, `d_ffn`)             |  `T = 2K` |  `T = 4K` |  `T = 8K` | `T = 16K` | `T = 32K` | `32K` vs. Transformer |
| :----------------------------------- | --------: | --------: | --------: | --------: | --------: | --------------------: |
| Transformer (Splash, `8,192`)        | **556.8** | **420.2** |     283.2 |     173.6 |      98.3 |                 1.00x |
| GDN-2 (`mosaic_tpu`, `5,888`)        |     365.7 |     361.1 |     349.3 |     352.7 |     354.9 |                 3.61x |
| **Muir (`mosaic_tpu`, iso `7,680`)** |     353.0 |     352.2 | **347.5** | **348.8** | **344.7** |             **3.51x** |
| Muir (`xla_chunked`, iso `7,680`)    |     179.5 |     179.4 |     175.6 |     268.5 |     256.1 |                 2.61x |

With the Tokamax Pallas kernel, Muir cuts HBM traffic by `3.6x` at 4K relative to `xla_chunked`, crosses over Transformer Splash Attention at `T ≈ 5.7K`, and trains `1.23x`, `2.01x`, and `3.51x` faster at 8K, 16K, and 32K.

### Pretraining and downstream quality (`1.34B`, 100B FineWeb-Edu tokens)

Measured on the `muir-1.3b` architecture trained for 100B FineWeb-Edu tokens (`190,735` steps at `524,288` tokens/step, replacing `dataset_type=synthetic steps=100` in the quickstart smoke command above):

| Model (`1.34B`)        | FW-Edu NLL ↓ | Wiki. ppl ↓ | LMB. ppl ↓ | Commonsense Avg (8) ↑ | Wino. (5s) ↑ | TriviaQA (5s) ↑ |
| :--------------------- | -----------: | ----------: | ---------: | --------------------: | -----------: | --------------: |
| Transformer (Splash)   |       2.0335 |       17.17 |      10.30 |                 52.05 |        57.77 |           14.56 |
| GDN-2                  |       2.0177 |       16.80 |      10.38 |                 52.46 |        59.91 |           16.48 |
| Muir (no $\gamma$)     |       2.0006 |       16.46 |      10.26 |                 53.79 |        60.14 |           16.52 |
| Muir (static $\gamma$) |       1.9994 |   **16.35** |      10.15 |                 53.40 |        58.48 |           17.71 |
| **Muir**               |   **1.9973** |       16.41 |  **10.00** |             **53.84** |    **60.69** |       **19.32** |

## Files and tests

- `src/maxtext/layers/attention_muir.py`: `MuirAttention` layer invoking Tokamax `tokamax.ops.experimental.muir_attention` / `tokamax.ops.experimental.tpu.MuirAttention`
- `src/maxtext/models/muir.py`: `MuirDecoderLayer`
- `src/maxtext/configs/models/muir-1.3b.yml`: 1.34B model configuration
- `tests/unit/muir_model_test.py`: forward/backward backend parity, random-cotangent gradients, explicit-sharding packed prefill parity, and autoregressive/unfused guards
- Tokamax kernel design doc: [`docs/ops/muir/muir_attention_design_doc.md`](https://github.com/openxla/tokamax/blob/main/docs/ops/muir/muir_attention_design_doc.md)

```bash
pytest tests/unit/muir_model_test.py
```

## Citation

```bibtex
@article{gangavarapu2026muir,
  title   = {Muir: Linear Attention with Sensitivity-Allocated Gating and Matched-Filter Readout},
  author  = {Gangavarapu, Tushaar and Tabak, Gil and Schaefer, Clemens JS},
  journal = {arXiv preprint arXiv:2611.08376},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.08376}
}
```
