<!--
 Copyright 2026 Google LLC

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

# Muir Linear Attention & Pallas TPU Kernels

JAX and Pallas TPU implementation of [**Muir: Linear Attention with Sensitivity-Allocated Gating and Matched-Filter Readout**](https://arxiv.org/abs/2611.08376) (Gangavarapu, Tabak, and Schaefer, 2026) in MaxText.

## Overview

Muir is a linear-time sequence model built on the channel-wise gated delta rule:

$$
\mathbf{S}_t = \big(\mathbf{I} - \mathbf{k}_t^\top (\mathbf{b}_t \odot \mathbf{k}_t)\big)\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \mathbf{k}_t^\top (\mathbf{w}_t \odot \mathbf{v}_t), \qquad \mathbf{o}_t = (\boldsymbol{\gamma}_t \odot \mathbf{q}_t)\mathbf{S}_t,
$$

for unit-norm $\mathbf{q}_t, \mathbf{k}_t \in \mathbb{S}^{d_k - 1}$ and recurrent state $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$. It combines three co-designed components:

- **Sensitivity-Allocated Low-Rank Gating:** Fuses all five channel-wise gates into one MXU-aligned bottleneck with ranks $(r_f, r_b, r_g, r_w, r_q) = (64, 64, 128, 128, 128)$ ($R_{\mathrm{tot}} = 512$, two `256`-wide MXU tiles), reallocating saved gate parameters to widen the FFN ($d_{\mathrm{ffn}} = 7{,}680$ at $d = 2{,}048$).
- **Matched-Filter Query Readout:** Calibrates multi-timescale row energies at query time via $\boldsymbol{\gamma}_t = \boldsymbol{\gamma}^{\mathrm{stat}} \odot 2\sigma(\mathbf{z}^q_t)$, reducing write-time erasure and adapting channel weights across retrieval lags.
- **Boundary-Pivoted Chunkwise Pallas Kernel (`pl_chunkwise`):** Factors within-chunk retention across binary split boundaries without prefix division (eliminating `float32` overflow at $C = 256$), inverts $8 \times 8$ leaves and merges $(\mathbf{I}_C + \mathbf{L}_{\mathrm{strict}})^{-1}$ via $2 \times 2$ block matrix multiplications on MXUs, and keeps $\mathbf{S}$ / $\mathrm{d}\mathbf{S}$ on chip in VMEM.

## Quickstart

### Pretraining `muir-1.3b` in MaxText

```bash
python3 -m maxtext.trainers.pre_train.train \
  src/maxtext/configs/base.yml \
  model_name=muir-1.3b \
  run_name=muir_1p3b_run \
  base_output_directory=/path/to/output \
  dataset_type=synthetic \
  steps=100
```

Key Muir configuration flags (defined in `src/maxtext/configs/base.yml` and `src/maxtext/configs/models/muir-1.3b.yml`):

| Flag | Default | Description |
| :--- | :--- | :--- |
| `decoder_block` | `"muir"` | Selects `MuirDecoderLayer` (`src/maxtext/models/muir.py`). |
| `muir_chunk_size` | `256` | Chunk length $C$ for chunkwise recurrence (`128` or `256` on Pallas TPU). |
| `muir_conv_kernel_size` | `4` | Causal depthwise 1D short-convolution window on fused QKV. |
| `muir_rank_fb` | `64` | Low-rank bottleneck dimension for retention ($f$) and erase ($b$) gates. |
| `muir_rank_gwq` | `128` | Low-rank bottleneck dimension for output ($g$), write ($w$), and query-gain ($q$) gates. |
| `muir_backend` | `"auto"` | `"auto"` selects `pl_chunkwise` on TPU and `jax_chunkwise` on CPU/GPU; also accepts `"pl_chunkwise"`, `"jax_chunkwise"`, or `"jax_sequential"`. |
| `muir_rematerialize_in_kernel` | `false` | Recomputes intra-chunk inverse blocks and carries in backward to save HBM residuals. |

### Standalone Recurrence API

`dispatch.py` exposes `muir_attention` (raw `q, k, v` and gates) and `muir_chunkwise` (premerged inputs). Both default to zero-copy head-major `[B, H, T, D]` layout (`head_major=True`) and support `head_major=False` (`[B, T, H, D]`), streaming state carry (`init_state`, `output_final_state=True`), and fused `RMSNorm(o) * SiLU(z_g)` readout gating:

```python
from maxtext.kernels.muir import muir_attention

out, final_state = muir_attention(
    q,
    k,
    v,
    log_alpha,
    beta,
    write_gate=w,
    gamma=gamma,
    rms_scale=w_rms,
    out_gate=z_g,
    output_final_state=True,
)
```

### Backends

| Backend | Module | Target Hardware | Description |
| :--- | :--- | :--- | :--- |
| `"pl_chunkwise"` | `pl_chunkwise.py` | **TPU** *(default on TPU)* | VMEM-fused Pallas forward and reverse-chunk backward kernels (`muir_pl_chunkwise`). Supports CPU `interpret=True`. |
| `"jax_chunkwise"` | `jax_chunkwise.py` | **CPU / GPU / TPU** *(default on CPU/GPU)* | Pure-JAX boundary-pivoted chunkwise solver with analytic `jax.custom_vjp` (`muir_jax_chunkwise`). |
| `"jax_sequential"` | `jax_sequential.py` | **Reference Oracle** | Exact `float32`/`float64` (`Precision.HIGHEST`) token-sequential recurrence (`muir_jax_sequential`). |

## Pallas TPU Kernel Architecture

`muir_pl_chunkwise` launches a 2D Pallas grid `(NG, NC)` over the 5D layout `[NG, MB, NC, C, D]` aligned to TPU `(8, 128)` vector registers and `256 x 256` MXUs (`head_major=True` enters and exits Pallas via zero-copy reshapes when `T` and `D` are tile-aligned):

- **VMEM State Pipeline:** Pins $\mathbf{S} \in \mathbb{R}^{\mathrm{MB} \times d_k \times d_v}$ (and reverse-time $\mathrm{d}\mathbf{S}$, $\mathrm{d}\mathbf{w}_{\mathrm{rms}}$) in `pltpu.VMEM` across all `NC` chunks with double-buffered DMA overlap.
- **State-Adjusted Readout:** Evaluates $[\mathbf{Y};\, \hat{\mathbf{Q}}_{\odot\pi}]\mathbf{S}_0$ then $[\mathbf{M};\, \tilde{\mathbf{K}}^\top]\tilde{\mathbf{V}}$ directly against VMEM state, omitting $\mathbf{M}\mathbf{Y}$ and $\tilde{\mathbf{K}}^\top\mathbf{Y}$ propagators (33% fewer cross-chunk MXU FLOPs).
- **Clamped Base-2 Decay:** Scales `log_alpha` by $\log_2 e$ to use single-instruction VPU `exp2` clamped above the IEEE-754 normal floor.
- **Two-Limb Prefix and State Operators:** Splits `float32` prefix/pivot masks, cross-chunk state $\mathbf{S}_0$, and reverse-time cotangents into `(hi, lo)` `bfloat16` limbs across `128 -> 256` MXU columns (~16-bit accuracy in 1–2 MXU passes instead of 6 `float32` passes).
- **VMEM-Fused Epilogue:** Computes `RMSNorm(o) * SiLU(z_g)` and its analytic VJP in `float32` inside VMEM with power-of-two row prescaling.

## Efficiency & Accuracy Benchmarks

### Kernel Latency (TPU v6e)

XPlane device execution time (`TRACE_ONLY_XLA`) on a single TPU v6e TensorCore (`31.24 GB` HBM, `B = 2, H = 16, d_k = d_v = 128, C = 256, bfloat16`), comparing head-major **`pl`** (`head_major=True`), token-major **`pl_tm`** (`head_major=False`), **`jax`** (`jax_chunkwise`), and uncheckpointed **`seq`** (`jax_sequential`):

| `T` | `seq` Fwd (us) | `jax` Fwd (us) | **`pl` Fwd (us)** | `jax` Fwd+Bwd (us) | `pl_tm` Fwd+Bwd (us) | **`pl` Fwd+Bwd (us)** | `jax` (`us/tok`) | **`pl` (`us/tok`)** | **`pl` vs. `jax` (Fwd+Bwd)** |
| ----: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 2,987.7 | 329.1 | **286.3** | 2,019.0 | 632.9 | **582.1** | 1.97 | **0.57** | **3.47x** |
| 1,024 | 5,912.1 | 783.1 | **568.7** | 5,272.5 | 1,318.8 | **1,155.4** | 2.57 | **0.56** | **4.56x** |
| 2,048 | 14,830.1 | 2,034.3 | **1,134.6** | 11,330.5 | 2,710.6 | **2,381.4** | 2.77 | **0.58** | **4.76x** |
| 4,096 | 30,123.0 | 4,963.5 | **2,266.6** | 25,462.6 | 5,388.0 | **4,721.1** | 3.11 | **0.58** | **5.39x** |
| 8,192 | 61,232.0 | 14,343.0 | **4,529.8** | 49,279.0 | 10,760.8 | **9,357.2** | 3.01 | **0.57** | **5.27x** |
| 16,384 | OOM | 89,464.5 | **9,059.2** | 218,817.8 | 21,664.3 | **18,740.9** | 6.68 | **0.57** | **11.68x** |
| 32,768 | OOM | 44,231.9 | **18,109.8** | 150,191.5 | 43,188.0 | **37,378.7** | 2.29 | **0.57** | **4.02x** |

`pl` holds a flat `0.56`–`0.58 us/tok` from `T = 512` to `T = 32,768` (`3.47x`–`11.68x` faster than `jax_chunkwise`, and `10%`–`16%` faster than token-major `pl_tm`).

### Numerical Accuracy vs. `float32` Sequential Oracle (TPU v6e, `bfloat16`)

Measured at `B = 2, H = 16, d_k = d_v = 128, C = 256, head_major=True` against `jax_sequential` (`Precision.HIGHEST`):

| `T` | Kernel | `out` Max Abs | `out` Rel L2 | `out` `1 - cos` | `dq_hat` Rel L2 | `dk` Rel L2 | `dv_hat` Rel L2 | `d_log_alpha` Rel L2 |
| ----: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | `jax_chunkwise` | `3.91e-3` | `3.52e-3` | `6.19e-6` | `3.69e-3` | `3.72e-3` | `3.56e-3` | `2.69e-3` |
| 512 | **`pl`** | `3.91e-3` | `3.79e-3` | `7.18e-6` | `3.48e-3` | `3.61e-3` | `3.31e-3` | `2.81e-3` |
| 4,096 | `jax_chunkwise` | `7.81e-3` | `3.52e-3` | `6.19e-6` | `3.70e-3` | `3.74e-3` | `3.57e-3` | `2.78e-3` |
| 4,096 | **`pl`** | `7.81e-3` | `3.81e-3` | `7.25e-6` | `3.50e-3` | `3.66e-3` | `3.32e-3` | `2.93e-3` |
| 32,768 | `jax_chunkwise` | `7.81e-3` | `3.52e-3` | `6.19e-6` | `3.70e-3` | `3.74e-3` | `3.57e-3` | `2.79e-3` |
| 32,768 | **`pl`** | `7.81e-3` | `3.81e-3` | `7.25e-6` | `3.50e-3` | `3.66e-3` | `3.32e-3` | `2.94e-3` |

### End-to-End 1.34B Training Throughput & Quality

End-to-end training throughput at 1.34B parameters (`L = 24, d = 2048, H = 16, d_k = d_v = 128`, `32,768` tokens/step per TensorCore):

| Hardware & Batch | Model (`1.34B`) | `T = 4,096` | `T = 8,192` | `T = 16,384` | `T = 32,768` | `32K` vs. Transformer |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **8x TPU7x (`524K` tok/step, `Kt/s`)** | Transformer (Splash) | **396.9** | **267.9** | 163.6 | 93.6 | 1.00x |
| **8x TPU7x (`524K` tok/step, `Kt/s`)** | GDN-2 (`jax_chunkwise`) | 179.3 | 179.1 | 264.3 | 253.5 | 2.71x |
| **8x TPU7x (`524K` tok/step, `Kt/s`)** | **Muir (`jax_chunkwise`)** | 179.4 | 175.6 | **268.5** | **256.1** | **2.74x** |
| **1x TPU v6e TC (`32K` tok/step, `tok/s/TC`)** | Transformer (Splash) | **18,839** | 15,433 | 10,198 | 6,183 | 1.00x |
| **1x TPU v6e TC (`32K` tok/step, `tok/s/TC`)** | **Muir (`pl` Pallas VMEM)** | 15,858 | **16,518** | **16,636** | **16,798** | **2.72x** |

Pretraining & downstream quality at 1.34B parameters (`100B` FineWeb-Edu tokens, iso-parameter `12d^2` per layer):

| Model (`1.34B`) | FW-Edu NLL ↓ | Wiki. ppl ↓ | LMB. ppl ↓ | Commonsense Avg (8) ↑ | Wino. (5s) ↑ | TriviaQA (5s) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer (Splash) | 2.0335 | 17.17 | 10.30 | 52.05 | 57.77 | 14.56 |
| GDN-2 | 2.0177 | 16.80 | 10.38 | 52.46 | 59.91 | 16.48 |
| Muir (no $\gamma$) | 2.0006 | 16.46 | 10.26 | 53.79 | 60.14 | 16.52 |
| Muir (static $\gamma$) | 1.9994 | **16.35** | 10.15 | 53.40 | 58.48 | 17.71 |
| **Muir** | **1.9973** | 16.41 | **10.00** | **53.84** | **60.69** | **19.32** |

Pretrained on 4K-token windows alone, Muir maintains flat `8.11` streaming perplexity (`7.95` after a short 64K cooldown) out to 10M continuous tokens inside a constant `25 MB` `float32` recurrent state.

## Files & Tests

- `src/maxtext/kernels/muir/`: `pl_chunkwise.py`, `jax_chunkwise.py`, `jax_sequential.py`, `dispatch.py`
- `src/maxtext/layers/attention_muir.py`: `MuirAttention` token mixer (fused QKV + causal ShortConv + sensitivity-allocated low-rank gates + matched-filter readout)
- `src/maxtext/models/muir.py`: `MuirDecoderLayer`
- `src/maxtext/configs/models/muir-1.3b.yml`: 1.34B model config
- `tests/unit/muir_kernel_test.py` and `tests/unit/muir_model_test.py`: forward/backward, `bfloat16` two-limb, packed-document reset, streaming carry, and `auto`/`explicit` sharding parity tests

```bash
pytest tests/unit/muir_kernel_test.py tests/unit/muir_model_test.py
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
