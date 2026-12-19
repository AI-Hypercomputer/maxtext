# Kimi Delta Attention with context parallelism

The generic NNX decoder can run Kimi Delta Attention (KDA) across contiguous
sequence shards. Each layer projects Q, K and V, runs a causal depthwise
convolution and SiLU, normalizes Q and K, and uses Tokamax for the recurrent
Delta Rule. The result passes through a per-head RMSNorm, a sigmoid gate and
the output projection.

## Choose the decoder

- `decoder_block=default`, `attention_type=kda` selects
  `layers/attention_kda_generic.py`. It uses full-rank gate projections, supports
  training and prefill, and returns no cache. Set `scan_layers=false`.
  Autoregressive decoding, initial/final recurrent state and `use_kda_lora=true`
  are unsupported on this path.
- `decoder_block=kimi_linear` selects the Kimi-K3 hybrid model. Its KDA layers
  use `layers/attention_kda.py`, with the checkpoint's factorized gate,
  convolution layout, state API and JAX or Tokamax core. The model has its
  own scan layout and packing checks. Kimi-K3 still requires CP=1.

The two parameter trees are different. Loading Kimi-K3 weights requires the
Kimi-K3 model and conversion mappings.

## Run the generic decoder

These overrides apply to `src/maxtext/configs/base.yml`. For a small synthetic
training run on four TPU v6e or newer chips, use two FSDP ranks and two CP
ranks. Run from the repository root with MaxText available on the Python path.

```bash
python -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
  run_name=kda-cp2 base_output_directory=/tmp/maxtext steps=10 enable_checkpointing=false dataset_type=synthetic \
  decoder_block=default attention_type=kda scan_layers=false \
  base_num_decoder_layers=2 base_emb_dim=256 base_mlp_dim=512 \
  base_num_query_heads=2 base_num_kv_heads=2 head_dim=128 \
  max_target_length=256 max_prefill_predict_length=64 per_device_batch_size=1 \
  ici_fsdp_parallelism=2 ici_context_parallelism=2 context_parallel_load_balance=false \
  packing=false use_kda_safe_gate=true kda_lower_bound=-5.0
```

For packed training, replace `packing=false` with `packing=true max_segments_per_seq=4`
and ensure the packer enforces that limit. To use the expert axis for CP,
replace `ici_context_parallelism=2` with
`context_sharding=expert ici_expert_parallelism=2`. Leave the dedicated
context axis at size one in this case.

## Sharding and sequence boundaries

`context_sharding` names the axis that partitions time. KDA needs contiguous
tokens in causal order. When the axis has more than one rank,
`context_parallel_load_balance=false` is required because the load-balancing
permutation breaks the recurrence.

The layer resolves the batch and head axes once, removes the CP axis from
those entries and assigns it to time. For example, on a mesh with
`fsdp=2, expert=2`, a batch rule containing `('fsdp', 'expert')` gives
`P('fsdp', 'expert', None, None)` for Q/K/V and
`P('fsdp', 'expert')` for segment IDs. This preserves FSDP and assigns each
physical axis to only one tensor dimension. Head channels stay together.

Two operations exchange information across ranks:

1. **Short convolution.** A separate `shard_map` uses `lax.ppermute` to
   fetch the previous rank's last `linear_conv_kernel_dim - 1` activations
   and segment IDs. Rank zero receives zeros. Each tap checks segment equality,
   so the halo can carry a document across a split without mixing documents
   that meet at the split. The halo must fit on one local shard. A kernel
   width of zero disables convolution.
2. **Recurrent state.** MaxText passes `ContextParallelMetadata(mesh, axis_name)`
   and rank-local segments to `tokamax.ops.kimi_delta_attention`. The Mosaic
   backend combines rank-local state and transition summaries to propagate the
   recurrence and its gradients. The XLA reference gathers the sequence for
   correctness checks. Both receive head-first tensors from the adapter and
   return batch-first activations to the decoder.

The layer pads the global tail to a multiple of `64 * CP` before sharding and
slices the output back to the input length. This keeps each local length
chunk-aligned, including with Tokamax 0.0.19. For example, 128 tokens at CP=4
are padded to 256, giving each rank 64 positions. Additional positions have
segment ID zero. Padding between ranks would change the convolution history.

## Segments and gates

- **Unpacked.** The training pipeline may supply an all-ones segment tensor
  with zeros for padding. One state slot per row suffices even when
  `max_segments_per_seq=-1`. With CP and no supplied IDs, the layer creates
  one document per row before padding.
- **Packed.** Use contiguous 1-based document IDs within each row, preserve
  them across shard boundaries and use zero for padding. Set
  `max_segments_per_seq` to a positive upper bound. The kernel can discard
  IDs above this limit. TFDS and C4 MLPerf packing do not enforce the limit
  and are rejected. Use an appropriately bounded packer or disable packing.
- **Decay gate.** The default softplus path computes FP32 log decay before
  the kernel. `use_kda_safe_gate=true` uses Tokamax's fused bounded sigmoid
  with an explicit `kda_lower_bound` in `[-5, 0)`. This option is separate
  from Kimi-K3's `kda_gate_lower_bound`. Both paths normalize Q and K once,
  outside the kernel.

## Backend and validation

The generic decoder defaults to `kda_kernel=tokamax` and
`kda_tokamax_implementation=mosaic`. Mosaic requires TPU v6 or later,
BF16 or FP32 Q/K/V and a key dimension at most 256. With CP, key and value
dimensions must be multiples of 128. Set `kda_tokamax_implementation=xla`
explicitly for small reference runs. Automatic fallback is disabled.

The TPU requirements include Tokamax 0.0.18 or newer. The adapter loads the
public op on demand. CP metadata has no public constructor in these releases,
so KDA and GDN share a lazy lookup. Older decoupled environments can import
the decoder without KDA. Using KDA without its op or CP without its metadata
raises an import error. The two attention shard maps use `check_vma=False`
for the Pallas and CP metadata paths. As for Kimi-K3,
`kda_tokamax_remat_safe=true` disables Tokamax's effectful debug beta check
process-wide so that full rematerialization can recompute the kernel.

Run the CPU tests with four logical devices and a build containing the KDA op:

```bash
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=4 python -m pytest -q -m cpu_only \
  tests/unit/kda_attention_test.py tests/unit/kda_decoder_integration_test.py \
  tests/unit/kimi_k3_kda_tokamax_test.py
```

They cover the CP halo, expert-as-context at CP=2/4, padded and unpacked
inputs, packed decoder logits and gradients, and Kimi-K3 state and remat
behavior. On a TPU host with four chips, run the Mosaic cases separately:

```bash
python -m pytest -q -m tpu_only \
  tests/unit/kda_attention_test.py tests/unit/kda_decoder_integration_test.py
```

The TPU suite checks real kernel forward and backward passes, Mosaic versus
XLA, packed segments on both CP axes and delayed-copy training.
