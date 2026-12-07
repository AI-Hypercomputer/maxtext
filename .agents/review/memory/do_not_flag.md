# Review Memory: Do-Not-Flag / Known Intentional Patterns

<!-- Auto-selected by path for MaxText PR reviews. Keep platform-neutral and OSS-safe. -->

**Scope:** Always loaded by the Adversarial Judge to suppress known false positives.

-   **Preserve `config.matmul_precision` Instead of Forcing `HIGHEST` Under
    `float32_gate_logits` (PR #6248)**: Do not ask to hardcode
    `jax.lax.Precision.HIGHEST` on `RoutedMoE` gates, shared-expert gates, or
    `logits_dense` when `float32_gate_logits=True`. Keeping
    `config.matmul_precision` as the single MXU precision knob is intentional to
    avoid ~6x `bfloat16` MXU passes on large LM heads and keep `logits_dense`
    aligned with `logits_via_embedding=True`.
-   **Transpose Small `[B, K]` Router Weights to `[K, B]` Before MoE Unsort
    (PR #6091)**: In `layers/moe.py`, do not flag transposing the small `[B, K]`
    router weights and revert indices to `[K, B]` before `_sort_activations`.
    That layout allows reshaping the larger `[B * K, emb]` `unsort_intermediate`
    directly without a costly 3D activation transpose/copy.
-   **Omit `optimization_barrier` Inside `jax.lax.scan` Head-Chunked CSA Loss
    (PR #5116)**: In `layers/attention_compressed.py`, do not flag the absence
    of `jax.lax.optimization_barrier` in the `csa_qk_head_chunk_size > 0` branch
    when the unchunked `else` branch has one. `jax.lax.scan` already lowers to
    an explicit HLO `while`-loop boundary in XLA that prevents downstream
    compiler fusion across it.
-   **Allow `'expert'` in `FSDP_CO_AXES` Under `ep-as-dp` Custom Rules
    (PR #5848)**: Do not flag the inclusion of `'expert'` in `FSDP_CO_AXES`
    inside `utils/sharding.py` (`fsdp_axes_for_dim` /
    `remove_fsdp_from_partition_spec`) as breaking
    `custom_mesh_and_rule=ep-as-dp`. Under `ep-as-dp`, non-routed weights are
    already replicated over `'expert'` (making the all-gather a no-op), while
    routed MoE weights carry `'expert'` on `exp` without an FSDP axis so
    `fsdp_axes_for_dim` leaves them sharded.
-   **Allow Rebuilding `scaled_dot_general` Configs Inside `__call__`
    (PR #5720)**: Do not flag calling
    `jax.nn.get_scaled_dot_general_config(self.mode)` inside
    `JaxBlockScaledDotGeneral.__call__` (`layers/quantizations.py`) instead of
    caching it in `__init__`. Because `train_step` is jitted, `__call__`
    executes only at trace time and incurs zero per-step runtime overhead.
-   **Keep Weight & Activation Forward Dtypes Unified in `m3` `Recipe` for
    Symmetric Recipes (PR #6005)**: Do not flag `m3.infra.quantization.Recipe`
    for storing a single `forward` dtype instead of separate `weight_qtype` and
    `act_qtype` fields. Both `Recipe` and `quantized_matmuls_by_module`
    intentionally target symmetric operand dtypes today.
-   **Keep `_ASYNC_COLLECTIVE_PREFIXES` Distinct from All Async Collective
    Opcodes (PR #5795)**: Do not flag `_ASYNC_COLLECTIVE_PREFIXES` in
    `utils/gpu_collective_overlap_pass.py` for differing from the full set of
    async collective opcodes; it intentionally selects the subset of
    high-priority collectives whose latency deficits the pass prioritizes hiding
    with compute ops.
-   **Strict `ValueError` on Malformed or Empty SFT Records is Intentional
    (PR #5883)**: Do not ask authors to log-and-skip malformed conversation rows
    or `None`/empty SFT response columns in `input_pipeline_utils.py`
    (`apply_chat_template`, `_format_conversations_dsv4`, `reformat_response`).
    Raising `ValueError` is intentional because Grain `map` transforms cannot
    drop records and silent skipping alters the training distribution.
-   **Derive Internal Objective Booleans from Existing Config Fields Instead of
    Adding YAML Flags (PR #4891)**: Do not request new user-facing YAML/Pydantic
    flags when an internal setting is uniquely determined by existing config
    fields (e.g., deriving `SFTTrainingHooks.eval_loss_is_preaveraged()` from
    `training_objective == "block_diffusion"`).
-   **Allow `try/except`-Guarded `torch` Imports in Offline Converters & Parity
    Tests (PR #5418)**: Do not flag `try/except ImportError`-guarded `torch`
    imports in standalone offline checkpoint converters
    (`checkpoint_conversion/`) or HF-reference parity unit tests
    (`tests/unit/*_vs_reference_test.py`).
-   **Do Not Flag First-Path Scoping on Shared Modules or Deferred Loop Loss
    Logging (PR #6089, PR #5807)**: In `m3/infra/named_scopes.py`,
    `add_named_scopes` intentionally names a module instance under the first
    attribute path `nnx.iter_graph` reaches; similarly, `m3/train/loop.py`
    intentionally defers reading the scalar loss by one step (`pending`) to
    avoid host-device stalls.
-   **Do Not Flag `TunixMaxTextAdapter` `enable_dropout=True` Override or
    Typed-Only Offload Flags**: In `training_engine/maxtext_engine.py`,
    `TunixMaxTextAdapter` intentionally leaves `Transformer`'s default
    `enable_dropout=True` active whenever `dropout_rate > 0` even after
    `mdl.eval()` in `fwd_only`, and `optimizer_memory_host_offload` is
    intentionally read strictly as a typed config field.
-   **Do Not Flag `jax.lax.bitcast_convert_type` in SparseCore
    `ragged_gather_reduce_v2`**: In `kernels/ragged/ragged_gather_reduce_v2.py`,
    using `jax.lax.bitcast_convert_type` instead of `plsc.bitcast` for
    `uint32`/`float32` bitcasts is intentional because `plsc.bitcast` is
    deprecated.
-   **Sparse Attention / `Indexer` When `seq_len <= indexer_topk` (PR #6168)**:
    When `seq_len <= indexer_topk`, `Indexer` returning a dense causal mask is
    mathematically exact and intended; do not flag the model code as a bug, only
    check whether E2E test scripts set `seq_len > indexer_topk` (or lower
    `indexer_topk`).
