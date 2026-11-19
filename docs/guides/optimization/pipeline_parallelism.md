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

# Pipeline Parallelism Schedules

MaxText implements SPMD pipeline parallelism over the `"stage"` mesh axis (`ici_pipeline_parallelism` and `dcn_pipeline_parallelism`) and selects the microbatch execution schedule with the `pipeline_schedule` configuration flag:

```yaml
pipeline_schedule: "gpipe"  # "gpipe" | "1f1b_v" | "zb_v" | "dualpipe_v"
```

## Schedule Overview

| `pipeline_schedule`           | Layer Layout (`S` = stages, `R` = repeats) | Execution Order                     | Saved Activations per Stage            | Weight-Gradient (`W`) Handling     | Stage `collective-permute` Pattern            |
| :---------------------------- | :----------------------------------------- | :---------------------------------- | :------------------------------------- | :--------------------------------- | :-------------------------------------------- |
| `"gpipe"` (`R == 1`)          | Contiguous (`s` holds block `s`)           | All `F`, then all `B+W`             | $O(M)$                                 | Coupled `B+W`                      | Unidirectional `s -> s + 1`                   |
| `"gpipe"` (`R > 1`, Circular) | Interleaved (`s` holds `r * S + s`)        | All `F`, then all `B+W`             | $O(R \cdot M)$                         | Coupled `B+W`                      | Unidirectional + wrap-around `S - 1 -> 0`     |
| `"1f1b_v"` (`R == 2`)         | V-folded (`s` holds `s` and `2S - 1 - s`)  | Interleaved 1F1B                    | $O(S)$ (`2S + 1` slots)                | Coupled `B+W`                      | Bidirectional nearest-neighbor `s <-> s +- 1` |
| `"zb_v"` (`R == 2`)           | V-folded (`s` holds `s` and `2S - 1 - s`)  | Interleaved 1F1B + deferred `W`     | $O(S)$ + $\lceil S/2 \rceil + 1$ tapes | Split `B` and `W` (FIFO)           | Bidirectional nearest-neighbor `s <-> s +- 1` |
| `"dualpipe_v"` (`R == 2`)     | V-folded (`s` holds `s` and `2S - 1 - s`)  | Interleaved 1F1B + core fused `B+W` | $O(S)$ + $\lceil S/2 \rceil + 1$ tapes | Fused in core, split at fill/drain | Bidirectional nearest-neighbor `s <-> s +- 1` |

## How V-Shaped Schedules Work

When `pipeline_schedule` is set to `"1f1b_v"`, `"zb_v"`, or `"dualpipe_v"`, MaxText folds `2 * S` pipeline blocks across `S` physical stages (`num_pipeline_repeats: 2`):

1. **Bidirectional V-folding:** Stage `s` owns forward chunk `0` (layer `s`) and return chunk `1` (layer `2 * S - 1 - s`), stored in a parity-swizzled `[2, S, ...]` parameter layout (`k = (c + s) mod 2`) so every pipeline tick addresses a single static weight slot across all stages without dynamic weight copies.
2. **Nearest-neighbor communication and overlap:** Microbatches enter at stage `0`, step forward `0 -> 1 -> ... -> S - 1`, turn around locally in HBM on stage `S - 1`, and step back `S - 1 -> ... -> 0`. Every activation (`F`) and cotangent (`B`) transfer is a single-hop nearest-neighbor `collective-permute` overlapped behind independent `F` / `B` compute inside 2-tick `(even, odd)` macro-steps.
3. **Token-sharded per-microbatch output head and loss:** As soon as chunk `1` of microbatch `m` finishes on stage `0`, its hidden states are scattered across all `S` stages along the sequence dimension (`[S * mb, L / S, D]`), the output norm, vocabulary head, and masked cross-entropy loss run in data/token-parallel across all stages, and the resulting input cotangent is gathered back to stage `0` to launch `B` for microbatch `m` immediately.
4. **Zero-redundancy `B` / `W` split (`zb_v` and `dualpipe_v`):** Linear projections (`DenseGeneral`) and unquantized routed Mixture-of-Experts grouped matrix multiplications (`RoutedMoE`) split backward into input-gradient compute (`B`) and deferred weight-gradient compute (`W`). During `W`, MoE layers bypass token routing and `ragged_all_to_all` collectives entirely, executing only local weight-gradient matrix multiplications from recorded `(lhs, dy)` tapes.

## Configuration Requirements for V Schedules

When using `pipeline_schedule` in `{"1f1b_v", "zb_v", "dualpipe_v"}`:

- **Stages and repeats:** `num_stages >= 2` (both even and odd stage counts are supported) and `num_pipeline_repeats == 2` (`pipeline_parallel_layers == 2 * num_stages * num_layers_per_pipeline_stage`).
- **Batch and sequence divisibility:**
  - `num_pipeline_microbatches % num_stages == 0`
  - `max_target_length % num_stages == 0` (for token-sharded output head redistribution across stages)
  - `per_device_batch_size` must be a multiple of `num_pipeline_microbatches / num_stages` so each microbatch divides evenly across intra-stage data/FSDP/expert shards.
- **FSDP weight gathering:** Set `pipeline_fsdp_ag_per_repeat=False`. When combining PP with FSDP (`ici_fsdp_parallelism > 1`), enable `pipeline_fsdp_ag_once=True` to gather stage weights once per step and reduce-scatter accumulated gradients once at step exit. Routed expert weights (`MoeBlock_0`, `moe_block`, `routed_experts`) automatically retain their `"expert"` sharding during FSDP gathers.
- **Rematerialization and sharding:** `set_remat_policy_on_pipeline_iterations=True`, `pipeline_delay_activation_forwarding=False`, `shard_mode="auto"`, and `quantization=""`.
- **Separable microbatch loss:** `training_objective="causal_lm"`, `mtp_num_layers=0`, `num_vocab_tiling=1`, `use_multimodal=False`, and `indexer_loss_scaling_factor=0.0`. Both auxiliary-loss-free routed bias updates (`routed_bias=True`) and Switch/sequence load-balancing losses (`load_balance_loss_weight > 0`) are supported.
- **Additional `zb_v` / `dualpipe_v` constraints:** `scan_layers_per_stage=False`, `moe_dropless_fallback != "layer"`, `use_ring_of_experts=False`, and `use_te_grouped_gemm=False`.
- **Reproducible cross-schedule weight initialization:** Return-half layers (`l >= S`) reside on stage `2S - 1 - l` in V-schedules versus `l - S` in Circular GPipe (`R == 2`). When comparing random initializations (`init_weights_seed`) directly across `"gpipe"` and V-schedules, set `prng_impl="threefry2x32"` so PRNG draws are invariant to stage placement.

## Example Command (MoE with PP + EP + FSDP)

```bash
python3 -m maxtext.trainers.pre_train.train \
  src/maxtext/configs/base.yml \
  model_name=qwen3-480b-a35b \
  override_model_config=True \
  base_num_decoder_layers=8 \
  ici_pipeline_parallelism=4 \
  ici_expert_parallelism=8 \
  ici_fsdp_parallelism=4 \
  num_layers_per_pipeline_stage=1 \
  num_pipeline_repeats=2 \
  num_pipeline_microbatches=16 \
  per_device_batch_size=4 \
  max_target_length=4096 \
  pipeline_schedule=dualpipe_v \
  pipeline_fsdp_ag_once=True \
  scan_layers=False \
  remat_policy=full \
  sparse_matmul=True \
  megablox=True \
  capacity_factor=-1 \
  ragged_buffer_factor=2.0
```
