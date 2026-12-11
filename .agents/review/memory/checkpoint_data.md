# Review Memory: Checkpointing, HF Conversion, Multimodal, & Input Pipeline

<!-- Auto-selected by path for MaxText PR reviews. Keep platform-neutral and OSS-safe. -->

**Scope:** Applies to `checkpoint_conversion/`, `input_pipeline/`, `multimodal/`, and checkpointing modules
(`common/*checkpoint*.py`, `training_engine/checkpointing.py`, `m3/core/checkpoint.py`, and `utils/{gcs_utils,elastic_utils,checkpoint_dtype_utils,generate_param_only_checkpoint,standalone_checkpointer,model_creation_utils}.py`).

- **Checkpoint Conversion & Dtype Retention (PR #6168)**: When adding
  full-precision (float32) parameter retention rules in
  `utils/checkpoint_dtype_utils.py` (e.g., for `MoEBiasVar` or indexer
  `k_norm`/`weights_proj`), verify every checkpoint entrypoint picks them up
  through that shared module: `to_maxtext.py` (`_param_save_dtype`),
  `checkpoint_conversion/utils/utils.py` (`process_maxtext_param`, used by
  `to_huggingface.py`), and `generate_param_only_checkpoint.py`
  (`should_keep_full_precision_nnx`).

- **Preserve Custom Vision Projector Weights When Freeing Device Memory Before
  Load (PR #5705)**: When freeing initial model weights via
  `_free_device_memory` in `model_creation_utils.py` before restoring from
  Orbax or `safetensors_dynamic`, skip transient variables (`nnx.RngState`,
  `nnx.Cache`, `nnx.Intermediate`, `nnx.BatchStat`) and `custom_linear` nodes.
  Deleting `custom_linear` arrays wipes newly attached vision projector
  weights that checkpoints do not contain.

- **Raise `RuntimeError` Rather Than `StopTraining` on Fatal Checkpoint Errors
  (PR #4927)**: Inside `common/checkpointing.py`, `_checkpoint_error_handler`
  passed to `checkpoint_exception_guard` must raise `RuntimeError` instead of
  `exceptions.StopTraining`. `train.py` treats `StopTraining` as graceful
  completion (`_job_completed_gracefully = True`), which silently masks fatal
  checkpoint I/O failures.

- **Prefix-Bound GCS Globs, Skip `exists()` on GCS `mkdir`, & Gate Elastic
  Cleanup to `gs://` (PR #6113, PR #5230)**: In `utils/gcs_utils.py`, pass the
  literal prefix before wildcards to
  `list_blobs(..., prefix=literal_prefix, match_glob=...)` in
  `gcs_glob_pattern` to avoid multi-hour full-bucket scans, and skip
  `path.exists()` for `gs://` paths in `mkdir_and_check_permissions`; in
  `utils/elastic_utils.py`, restrict `clean_up_incomplete_checkpoints` to
  `gs://` paths.

- **Preserve `fp32` Router Bias & `int64` `tid2eid` and Scope DeepSeek-V4
  SwiGLU Clamp (PR #5676)**: During checkpoint conversion
  (`deepseek_dequantize.py`, `to_maxtext.py` `_param_save_dtype`,
  `to_huggingface.py`) and MoE init (`layers/moe.py`
  `GateLogit(..., bias_dtype=...)`), keep router biases
  (`e_score_correction_bias`, `gate.bias`, `bias_vl`, `MoEBiasVar`) in `fp32`
  and `tid2eid`/`Tid2EidVar` in `int64` rather than downcasting to `bfloat16`,
  and restrict shared-expert SwiGLU clamping (`clamp_shared`) to
  `DecoderBlockType.DEEPSEEK4`.

- **Avoid Strided Reads & Host Timeouts in Multi-Process `safetensors_dynamic`
  Loads (PR #5828)**: In `checkpoint_conversion/utils/load_dynamic.py`
  (`load_sharded_hf_state`), shard tensors along their leading axis across
  host groups with `SafetensorsOptions(max_over_read_ratio=1.0)` and disable
  `gcsfs` read-ahead (`_no_gcs_read_ahead`) on multi-process runs.

- **Cast Single-Key Weights to Target Leaf Dtype in `get_hf_loading_function`
  (PR #5610)**: In `checkpoint_conversion/utils/tensor_handling.py`,
  `get_hf_loading_function`'s single-key loader branch must cast the loaded
  array to `leaf.dtype` before `_device_put`, matching the stacked branches.

- **Map or Reject `layers_remainder` Across Hybrid Checkpoint Conversion &
  vLLM Rollout (PR #5009)**: When adding or modifying hybrid/scanned decoders
  whose layer count is not a multiple of `inhomogeneous_layer_cycle_interval`,
  explicitly handle `layers_remainder` in
  `checkpoint_conversion/utils/param_mapping.py` and
  `integration/vllm/maxtext_vllm_rollout.py` (or raise an error if
  unsupported).

- **`hf_model_configs.py` Missing `eos_token_id` / `pad_token_id` /
  `vision_config` Keys**: When exporting a MaxText checkpoint back to
  HuggingFace (`to_huggingface.py`), `hf_model_configs.py` dicts are passed
  into the HF `PretrainedConfig` constructor. Omitting `"eos_token_id"` or
  `"pad_token_id"` silently writes generic HF defaults (`1` / `None`).

- **Bidirectional Hook Symmetry (`saving_to_hf=True` vs `False`)**: Any
  parameter hook in `param_mapping.py` (such as row padding
  `pad_rows_to_target` or transpose/reshape hooks) must handle both HF ->
  MaxText (`target_shape > current_shape`) and MaxText -> HF
  (`target_shape < current_shape`).

- **Remap DeepSeek `pad_token` When `pad_token_id == eos_token_id` in SFT
  (PR #5853)**: Both Grain and HF SFT pipelines (`grain_data_processing.py`,
  `hf_data_processing.py`) must call
  `input_pipeline_utils.fix_pad_token_if_needed` and sync `pad_id` and
  `base_tokenizer_model.pad_id` when it returns `True` so `SFTPromptMasking`
  does not mask completion EOS tokens out of the loss.

- **Disable Per-Chunk BOS/EOS in Grain SFT & Exclude Reasoning-Dropped Turns
  from Loss (PR #5883)**: Build Grain SFT tokenizers with
  `get_tokenizer_and_pad_id(config, add_bos=False, add_eos=False)` because
  chat-template formatting already emits BOS/EOS and `transformers` 5.x
  prepends BOS on every `encode()` call. For multi-turn thinking SFT
  (`_format_conversations_dsv4`), keep prior assistant turns whose reasoning
  was stripped (`drop_thinking=True`) inside the prompt mask.

- **Identify Custom Chat Encoders by Model or Tokenizer Name Instead of
  `get_vocab()` (PR #5883)**: Do not detect model-specific chat encodings
  (`_is_deepseek_v4`) by checking `get_vocab()` for special tokens, because
  related models like DeepSeek-V3.2 share the same special tokens without a
  chat template and calling `get_vocab()` per example degrades preprocessing
  throughput.

- **Scope Colocated Iterator Cleanup to `RemoteIterator` & True Orphan PIDs
  (PR #4983)**: In `input_pipeline/multihost_dataloading.py`, restrict
  `SINGLETON_OBJECT_STORE` eviction to `RemoteIterator` instances so
  Multi-Tier Checkpointing objects are preserved, and restrict `/proc` orphan
  cleanup to processes with `ppid == 1` (`current_pid != 1`).

- **Multimodal `get_dummy_image_shape_for_init`, `FoldImagesIntoBatch`, &
  Vision Sharding (PR #5903)**: Ensure `multimodal/processor.py`
  (`_get_vision_block`) returns `None` rather than `"none"` when no vision
  tower exists, verify `FoldImagesIntoBatch` passes `config=config` to
  `get_dummy_image_shape_for_init`, guard `self.vision_encoder is not None` in
  `models/models.py`, and specify explicit `kernel_axes` on encoder attention,
  MLP, and projector weights instead of `()`.

- **Use `[gate | up]` Concatenation Instead of Per-Shard Interleaving for
  Prefused EP MoE (PR #5988)**: In `_fuse_moe_weights`
  (`utils/model_creation_utils.py`), check
  `_fused_moe_kernel_uses_ep(config, wi_sharding.mesh)` before fusing `wi_0`
  and `wi_1` into `wi`: TP fused MoE expects per-shard interleaved
  `[g0|u0|g1|u1|...]`, whereas EP fused MoE splits the unsharded fused axis in
  half (`[gate | up]`).
