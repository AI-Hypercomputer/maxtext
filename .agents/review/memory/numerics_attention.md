# Review Memory: Numerics, Precision, Attention, & Context Parallelism

<!-- Auto-selected by path for MaxText PR reviews. Keep platform-neutral and OSS-safe. -->

**Scope:** Applies to `src/maxtext/models/`, `src/maxtext/layers/`, `src/maxtext/kernels/`, `src/maxtext/m3/models/`, and `src/maxtext/m3/core/{kernels,rope}.py`.

- **Keep `float32` Operands Through `sigmoid` Under `float32_gate_logits`
  (PR #6248)**: When `config.float32_gate_logits` is `True` (e.g., in
  `layers/moe.py` or shared-expert gating in `models/qwen3.py`), evaluate
  `jax.nn.sigmoid` in `float32` before casting back to the activation dtype.
  Casting gate logits to `bfloat16` first lowers to packed-bf16 `hlo.logistic`
  on TPU, which zeroes inputs `<= -6.94` and loses precision below `0.25`.
- **Set `Precision.HIGHEST` for Non-`bf16` `dot_general` Inputs (PR #5529)**:
  In `layers/embeddings.py` (e.g., `YarnRotaryEmbedding`) and custom
  projections, `jax.lax.dot_general(precision=None)` rounds `float32` inputs
  to `bfloat16` on the TPU MXU even when `preferred_element_type=jnp.float32`
  is passed. Explicitly set `precision=jax.lax.Precision.HIGHEST` when
  operands are not `bfloat16` while leaving `bfloat16` inputs on the default
  single-pass path.
- **Scanned Prefill & Decode Carry Shapes (PR #6168)**: In `scan_layers=True`
  prefill/decode, derive scan carry sequence dimensions from actual
  prompt/cache length (`x_in.shape[1]`), never from static
  `max_prefill_predict_length`.
- **Do Not Synthesize Causal Masks from Grid Indices in Pallas Kernels
  (PR #5079)**: Pallas attention/indexer kernels must never synthesize causal
  masks from grid indices, which breaks whenever packed sequences reset
  `position_ids` mid-sequence. Mask from `position_ids`/`segment_ids`, or
  leave masking to the caller as `kernels/attention/csa_streamindex.py`
  deliberately does (its caller applies the `future_mask` it already builds).
  Gate training-only Pallas kernels in `layers/attention_compressed.py` on
  `model_mode == MODEL_MODE_TRAIN`.
- **Order `seq_len == 1` Before Flash Bypass & Pad KV for `HCAStaticMask`
  (PR #4924)**: In `layers/attention_compressed.py`, evaluate
  `seq_len == 1 or compressed_len == 0` before skipping dense causal mask
  generation so non-TPU autoregressive fallback receives the zero mask. For
  `HCAStaticMask` in `layers/attention_op.py`, ensure `pad_kv_total > 0`
  whenever queries are block-padded (`pad_q > 0`), or padded query rows
  (`q_seg == -1`) produce all-`False` masks and `NaN`s.
- **Reset `GatedDeltaNet` Recurrent State at Packed-Segment Boundaries**: In
  `GatedDeltaNet` linear-attention layers (`models/qwen3.py`), pass full
  `decoder_segment_ids` into the delta-rule scan (via
  `kernels/attention/gdn_packing.py` helpers such as
  `prepare_jax_gdn_segment_masks`) to reset recurrent state whenever segment
  IDs change. Collapsing `decoder_segment_ids` to `!= 0` treats it only as a
  padding mask and leaks hidden state across packed sequences in SFT and GRPO
  rollouts.
- **Use Call-Time `model_mode` and `halo_size > 0` for CP Load Balancing
  (PR #5992)**: Components that un-permute load-balanced context-parallel
  sequences (e.g., `DeepSeekGenericLayer.engram_op` in `models/deepseek.py`
  and `ShortConv` in `layers/engram.py`) must check call-time
  `model_mode == MODEL_MODE_TRAIN` (not construction-time `self.model_mode`)
  and `self.halo_size > 0` (width-1 kernels have `halo_size == 0`, turning
  `first[:, -halo:]` into a full slice).
- **Reject CP Load Balancing with Linear Attention & Prefer `lax.axis_size`
  (PR #4968)**: In `configs/types.py`, disallow
  `context_parallel_load_balance=True` when context parallelism `> 1` on
  linear-attention models (`GatedDeltaNet`) because dual-chunk swap violates
  causal recurrence. Inside CP kernels (`kernels/attention/gdn_cp.py`),
  compute CP rank/size via `jax.lax.axis_index` and `jax.lax.axis_size` rather
  than an `all-gather`.
- **Sequence Packing Alignment with Block Compression**: When a model uses
  `compress_ratio > 1` or fixed-grid `select_candidate_blocks`, verify whether
  packed multi-document sequences (`decoder_segment_ids`) require segment
  lengths padded to `lcm(compress_ratio, candidate_block_size)`.
- **NNX Model Layer Sharding, Remat, & MoE Aux-Loss Tuples in `models/`
  (PR #5716)**: NNX decoder layers and norms in `models/` (e.g.,
  `models/gemma4.py`, `models/gemma4_small.py`, `models/gpt3.py`) must set
  `out_sharding=None` and annotate outputs via `with_sharding_constraint` so
  `nnx.scan` does not reject mismatched sharding metadata; in scannable model
  blocks (`models/deepseek4.py`, `models/gemma4.py`) verify remat boundaries
  match layer outputs; and in MoE decoders (`models/deepseek.py`), return and
  sow the full `(output, load_balance_loss, moe_bias_updates)` tuple.
